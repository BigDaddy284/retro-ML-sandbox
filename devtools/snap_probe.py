"""What snaps back when a value falls? A developer's probe (4 Dec).

    python snap_probe.py --emuhawk C:\\BizHawk\\EmuHawk.exe --rom C:\\roms\\game.nes \\
        --out out\\snap_kungfu --bytes ram:92,ram:913

It starts EmuHawk with the app's bridge script and the ROM, gets the game going
with the app's own wake-up search, saves that spot, and plays from it a few times
with random buttons (held a while, as the AI holds), four frames a step, reading
the whole of the game's memory every step. Then, for every byte that looks like a
life count (few values, falls by one, changes rarely) and every byte asked about,
it counts at each of its falls how many bytes that were away from where the run
began come back there within 40 steps: a real life lost puts the player back, and
much of memory with it. Ordinary moments are counted the same way for comparison.

``report.txt`` and ``run.log`` go in --out. Nothing is sent anywhere.
``--console fake`` runs it on the built-in practice console, to check the tool.
"""

from __future__ import annotations

import argparse
import logging
import random
import statistics
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pc_test import launch

FRAMES = 4  # a step, as the app plays
WINDOW = 40  # steps after a fall in which a byte may come back
BEFORE = 5  # steps before a fall at which a byte must be away from the start
FEW = 10  # at most this many values seen, for a byte that looks like a life count


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--console", default="bizhawk", choices=["bizhawk", "fake"])
    ap.add_argument("--emuhawk", type=Path)
    ap.add_argument("--rom", type=Path)
    ap.add_argument("--bytes", default="", help="region:offset,... always reported")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--runs", type=int, default=4)
    ap.add_argument(
        "--then",
        default="",
        help="after waking: button,frames,... pressed in turn, each followed by a wait",
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(out / "run.log", mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.getLogger().addHandler(handler)
    logging.getLogger("retro_ai_lab").setLevel(logging.INFO)

    from retro_ai_lab.emulator.bizhawk import DEFAULT_PORT, SCRIPT_PATH
    from retro_ai_lab.ui.context import AppContext
    from retro_ai_lab.understanding import wakeup

    asked: list[tuple[str, int]] = []
    for part in args.bytes.split(","):
        if part.strip():
            region, _, offset = part.strip().partition(":")
            asked.append((region, int(offset)))

    lines: list[str] = []

    def say(text: str = "") -> None:
        print(text, flush=True)
        lines.append(text)

    process = None
    ctx = None
    try:
        if args.console == "bizhawk":
            if args.emuhawk is None or args.rom is None:
                raise SystemExit("--emuhawk and --rom are needed for BizHawk.")
            process = launch(args.emuhawk, args.rom, DEFAULT_PORT, Path(SCRIPT_PATH))
        ctx = AppContext(data_dir=out / "data")
        ctx.connection.connect(args.console)
        conn = ctx.connection
        buttons = {b.name: b for b in conn.call(lambda a: a.buttons())}
        playing = tuple(n for n in buttons if n not in ("start", "select"))
        regions = [(r.name, r.size) for r in conn.call(lambda a: a.memory_regions())]
        reads = [(name, 0, size) for name, size in regions]
        say(f"Memory read every step: {', '.join(f'{n} ({s} bytes)' for n, s in regions)}")

        found = None
        for _ in range(4):
            if wakeup.inputs_matter(conn, playing):
                found = "nothing needed"
                break
            found = wakeup.find_wake_button(conn, tuple(buttons), playing)
            if found is not None:
                break
            conn.call(lambda a: a.step(300))
        say(f"Getting the game going: {found or 'no button worked; played from where it was'}")
        parts = [p.strip() for p in args.then.split(",") if p.strip()]
        for button, wait in zip(parts[::2], parts[1::2], strict=False):
            conn.call(lambda a, b=buttons[button]: a.step(8, pressed=(b,)))
            conn.call(lambda a, w=int(wait): a.step(w))
            say(f"Then pressed {button} and waited {wait} frames.")
        conn.call(lambda a: a.set_input(()))
        conn.call(lambda a: a.save_state("snap_probe_start"))

        moves: list[tuple[str, ...]] = [()]
        moves += [(b,) for b in playing]
        moves += [(a, b) for i, a in enumerate(playing) for b in playing[i + 1 :]]

        # Per byte, over all runs: the counts at its falls; and at ordinary moments.
        at_falls: dict[tuple[str, int], list[int]] = {}
        ordinary: list[int] = []
        looks: dict[tuple[str, int], tuple[int, int, int, int]] = {}  # values, falls1, ups, changes
        for seed in range(args.runs):
            rng = random.Random(seed)
            plan: list[tuple[str, ...]] = []
            while len(plan) < args.steps:
                plan += [rng.choice(moves)] * rng.randint(1, 8)
            conn.call(lambda a: a.load_state("snap_probe_start"))
            frames: list[bytes] = []
            for held in plan[: args.steps]:
                pressed = tuple(buttons[n] for n in held)
                got = conn.call(lambda a, p=pressed: a.step(FRAMES, pressed=p, reads=reads))
                frames.append(b"".join(got.reads))
            conn.call(lambda a: a.set_input(()))
            mem = np.frombuffer(b"".join(frames), dtype=np.uint8).reshape(len(frames), -1)
            home = mem[0]
            names = [(name, o) for name, sz in regions for o in range(sz)]
            steps = len(frames)
            at_home = mem == home  # steps x bytes
            cache: dict[int, int] = {}

            def back_after(
                t: int,
                at_home: np.ndarray = at_home,
                cache: dict[int, int] = cache,
                steps: int = steps,
            ) -> int:
                """Bytes away from the start BEFORE steps before t, back at it within WINDOW."""
                if t not in cache:
                    away = ~at_home[max(t - BEFORE, 0)]
                    came = at_home[t : min(t + WINDOW, steps)].any(axis=0)
                    cache[t] = int((away & came).sum())
                return cache[t]

            for t in range(60, steps - WINDOW, 97):
                ordinary.append(back_after(t))
            d = np.diff(mem.astype(np.int16), axis=0)
            changes = (d != 0).sum(axis=0)
            falls1 = (d == -1).sum(axis=0)
            ups = (d > 0).sum(axis=0)
            for i in np.nonzero(changes)[0]:
                key = names[i]
                values = len(np.unique(mem[:, i]))
                v0, f0, u0, c0 = looks.get(key, (0, 0, 0, 0))
                looks[key] = (
                    max(v0, values),
                    f0 + int(falls1[i]),
                    u0 + int(ups[i]),
                    c0 + int(changes[i]),
                )
                lifelike = (
                    falls1[i] >= 1
                    and changes[i] <= steps / 10
                    and values <= FEW
                    and falls1[i] >= ups[i]
                )
                if lifelike or key in asked:
                    for t in np.nonzero(d[:, i] < 0)[0] + 1:
                        if t < steps - WINDOW:
                            at_falls.setdefault(key, []).append(back_after(int(t)))
            say(f"Run {seed + 1} of {args.runs}: {steps} steps played.")

        say()
        base = statistics.median(ordinary) if ordinary else 0
        top = sorted(ordinary)[int(len(ordinary) * 0.9)] if ordinary else 0
        say(f"Ordinary moments ({len(ordinary)}): median {base}, 90th percentile {top} bytes back.")
        say(
            "Bytes that fell, most snapped back first "
            "(median at its falls; values, falls by one, ups, changes):"
        )
        ranked = sorted(at_falls.items(), key=lambda kv: -statistics.median(kv[1]))
        for (region, offset), counts in ranked[:40]:
            v, f1, u, c = looks[(region, offset)]
            mark = " (asked)" if (region, offset) in asked else ""
            say(
                f"  {region}[{offset}]{mark}: median {statistics.median(counts)} "
                f"over {len(counts)} falls {counts[:10]}; "
                f"values {v}, falls by one {f1}, ups {u}, changes {c}"
            )
        for key in asked:
            if key not in dict(ranked[:40]):
                counts = at_falls.get(key, [])
                v, f1, u, c = looks.get(key, (0, 0, 0, 0))
                med = statistics.median(counts) if counts else "-"
                say(
                    f"  {key[0]}[{key[1]}] (asked): median {med} over {len(counts)} "
                    f"falls {counts[:10]}; values {v}, falls by one {f1}, ups {u}, changes {c}"
                )
        return 0
    except SystemExit as exc:
        say(f"STOPPED: {exc}")
        return 2
    except Exception:
        say("FAILED with an error:")
        say(traceback.format_exc())
        return 1
    finally:
        try:
            if ctx is not None and ctx.connection.is_connected:
                ctx.connection.disconnect()
        except Exception:
            pass
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(15)
            except Exception:
                process.kill()
        (out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        logging.getLogger().removeHandler(handler)
        handler.close()


if __name__ == "__main__":
    sys.exit(main())
