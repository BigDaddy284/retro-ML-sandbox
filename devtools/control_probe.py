"""Does the player lose control just before a value falls? A developer's probe (4 Dec).

    python control_probe.py --emuhawk C:\\BizHawk\\EmuHawk.exe --rom C:\\roms\\game.nes \\
        --out out\\control_kungfu --bytes ram:92,ram:913

When a life is lost the game takes the controls away for a moment (the player
falls, explodes, the screen fades) and gives them back when the next life starts.
A clock, ammunition or an enemy's energy falls while the player still has control.

It starts EmuHawk with the app's bridge script and the ROM, gets the game going with
the app's own wake-up search, and plays from there with random buttons (held a while,
as the AI holds), four frames a step, saving the game every few steps. Then, for the
bytes asked about and the bytes that look most like a life count (few values, falls
by one, changes rarely), it goes back to the saves around each fall and asks the
app's own question at each: "do the buttons change anything from here?" Ordinary
moments are asked the same way for comparison.

``report.txt`` and ``run.log`` go in --out. Nothing is sent anywhere.
``--console fake`` runs it on the built-in practice console, to check the tool.
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pc_test import launch

FRAMES = 4  # a step, as the app plays
EVERY = 4  # steps between saves
OFFSETS = (-16, -8, 8, 16, 32, 64, 128, 192)  # steps from a fall at which control is asked about
PER_BUTTON = 5  # frames each button is held, as the app's own question holds it
SETTLE = 10  # idle frames after, as the app's own question waits
FEW = 10  # at most this many values seen, for a byte that looks like a life count
LIKELY = 15  # how many of the bytes that look most like a life count are asked about
FALLS = 6  # falls asked about for each byte, at most


def pattern(controls: list[int | None]) -> str:
    """How many bytes the buttons drove at each point; ? where not known."""
    return "/".join("?" if c is None else str(c) for c in controls)


def kind(controls: list[int | None]) -> str:
    """lost-then-back: no control before, control after. lost: none before or after."""
    before = [c for o, c in zip(OFFSETS, controls, strict=True) if o < 0 and c is not None]
    after = [c for o, c in zip(OFFSETS, controls, strict=True) if o > 0 and c is not None]
    if not before or not after:
        return "unknown"
    if not any(before):
        return "lost-then-back" if any(after) else "lost"
    return "control"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--console", default="bizhawk", choices=["bizhawk", "fake"])
    ap.add_argument("--emuhawk", type=Path)
    ap.add_argument("--rom", type=Path)
    ap.add_argument("--bytes", default="", help="region:offset,... always asked about")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--runs", type=int, default=2)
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
        regions = [
            (r.name, r.size)
            for r in conn.call(lambda a: a.memory_regions())
            if r.name in ("ram", "wram") or args.console == "fake"
        ]
        reads = [(name, 0, size) for name, size in regions]
        names = [(name, o) for name, sz in regions for o in range(sz)]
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
        conn.call(lambda a: a.save_state("control_probe_start"))

        moves: list[tuple[str, ...]] = [()]
        moves += [(b,) for b in playing]
        moves += [(a, b) for i, a in enumerate(playing) for b in playing[i + 1 :]]

        idle_frames = PER_BUTTON * len(playing) + SETTLE

        def read_after(slot: str, plan: list[tuple[tuple[str, ...], int]]) -> np.ndarray:
            conn.call(lambda a: a.load_state(slot))
            got = None
            for i, (held, count) in enumerate(plan):
                pressed = tuple(buttons[n] for n in held)
                last = i == len(plan) - 1
                got = conn.call(
                    lambda a, p=pressed, c=count, r=last: a.step(
                        c, pressed=p, reads=reads if r else []
                    )
                )
            conn.call(lambda a: a.set_input(()))
            assert got is not None
            return np.frombuffer(b"".join(got.reads), dtype=np.uint8)

        def drives(slot: str) -> set[int]:
            """The app's question, by bytes: what do the buttons change from here?
            Bytes that differ between two idle runs are left out; where all the
            buttons in turn change nothing, each is asked alone (one may undo another)."""
            idle = read_after(slot, [((), idle_frames)])
            unstable = set(np.nonzero(idle != read_after(slot, [((), idle_frames)]))[0])
            busy = read_after(slot, [*(((b,), PER_BUTTON) for b in playing), ((), SETTLE)])
            driven = set(np.nonzero(idle != busy)[0]) - unstable
            if not driven:
                alone = read_after(slot, [((), PER_BUTTON + SETTLE)])
                for b in playing:
                    held = read_after(slot, [((b,), PER_BUTTON), ((), SETTLE)])
                    driven |= set(np.nonzero(alone != held)[0]) - unstable
            return driven

        tally: dict[tuple[str, int], dict[str, int]] = {}
        shown: dict[tuple[str, int], list[str]] = {}
        looks: dict[tuple[str, int], str] = {}
        ordinary: dict[str, int] = {}
        for seed in range(args.runs):
            rng = random.Random(seed)
            plan: list[tuple[str, ...]] = []
            while len(plan) < args.steps:
                plan += [rng.choice(moves)] * rng.randint(1, 8)
            conn.call(lambda a: a.load_state("control_probe_start"))
            frames: list[bytes] = []
            for t, held in enumerate(plan[: args.steps]):
                if t % EVERY == 0:
                    conn.call(lambda a, s=f"control_probe_{t}": a.save_state(s))
                pressed = tuple(buttons[n] for n in held)
                got = conn.call(lambda a, p=pressed: a.step(FRAMES, pressed=p, reads=reads))
                frames.append(b"".join(got.reads))
            conn.call(lambda a: a.set_input(()))
            steps = len(frames)
            mem = np.frombuffer(b"".join(frames), dtype=np.uint8).reshape(steps, -1)
            say(f"Run {seed + 1} of {args.runs}: {steps} steps played; asking about control.")

            asked_at: dict[int, int] = {}

            def control(
                t: int, asked_at: dict[int, int] = asked_at, steps: int = steps
            ) -> int | None:
                """How many bytes do the buttons drive from the save nearest before step t?"""
                saved = (t // EVERY) * EVERY
                if saved < 0 or saved >= steps:
                    return None
                if saved not in asked_at:
                    asked_at[saved] = len(drives(f"control_probe_{saved}"))
                return asked_at[saved]

            # frames[t] is memory after step t; a fall at t happened during step t.
            d = np.diff(mem.astype(np.int16), axis=0)
            changes = (d != 0).sum(axis=0)
            falls1 = (d == -1).sum(axis=0)
            ups = (d > 0).sum(axis=0)
            likely: list[tuple[int, int]] = []
            for i in np.nonzero(changes)[0]:
                values = len(np.unique(mem[:, i]))
                if (
                    falls1[i] >= 1
                    and changes[i] <= steps / 10
                    and values <= FEW
                    and falls1[i] >= ups[i]
                ):
                    likely.append((int(changes[i]), int(i)))
            chosen = [i for _, i in sorted(likely)[:LIKELY]]
            chosen += [names.index(k) for k in asked if k in names and names.index(k) not in chosen]
            for i in chosen:
                key = names[i]
                values = len(np.unique(mem[:, i]))
                looks[key] = (
                    f"values {values}, falls by one {int(falls1[i])}, ups {int(ups[i])}, "
                    f"changes {int(changes[i])}"
                )
                for t in (np.nonzero(d[:, i] < 0)[0] + 1)[:FALLS]:
                    got = [control(int(t) + o) for o in OFFSETS]
                    tally.setdefault(key, {})
                    tally[key][kind(got)] = tally[key].get(kind(got), 0) + 1
                    shown.setdefault(key, []).append(pattern(got))
            for t in range(40, steps - 200, 53):
                got = [control(t + o) for o in OFFSETS]
                ordinary[kind(got)] = ordinary.get(kind(got), 0) + 1

        say()
        say(
            f"Control asked at {OFFSETS} steps from each fall: how many bytes the "
            "buttons drove there (0: no control), ? not known."
        )
        say("lost-then-back: no control before the fall, control again after it.")
        say(f"Ordinary moments, asked the same way: {dict(sorted(ordinary.items()))}")
        say("Bytes, most falls lost-then-back first:")

        def order(key: tuple[str, int]) -> tuple[float, int]:
            got = tally[key]
            total = sum(got.values())
            return (-got.get("lost-then-back", 0) / max(total, 1), -total)

        for key in sorted(tally, key=order):
            mark = " (asked)" if key in asked else ""
            say(
                f"  {key[0]}[{key[1]}]{mark}: {dict(sorted(tally[key].items()))} "
                f"{' '.join(shown[key][:8])}; {looks[key]}"
            )
        for key in asked:
            if key not in tally:
                say(f"  {key[0]}[{key[1]}] (asked): never fell")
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
