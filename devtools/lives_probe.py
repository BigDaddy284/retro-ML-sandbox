"""Is a value the AI took for lives lost by play, or by the clock? A developer's probe.

    python lives_probe.py --emuhawk C:\\BizHawk\\EmuHawk.exe --rom C:\\roms\\game.nes \\
        --bytes ram:238,ram:1394 --out out\\lives

It starts EmuHawk with the app's bridge script and the ROM, gets the game going
with the app's own wake-up search, saves that spot, and plays from it several
times: holding nothing, holding each direction, and random buttons with
different seeds, four frames a step as the app plays. For each run it writes
down every change of the bytes asked about (step, old value, new value) and takes
a picture of the screen at the first changes. A byte that falls at the same step
whatever is played is the game's clock, not lives lost by play.

``report.txt``, ``run.log`` and the pictures go in --out. Nothing is sent anywhere.
``--console fake`` runs it on the built-in practice console, to check the tool.
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pc_test import launch

FRAMES = 4  # a step, as the app plays
SHOTS = 6  # pictures of the first changes of each run


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--console", default="bizhawk", choices=["bizhawk", "fake"])
    ap.add_argument("--emuhawk", type=Path)
    ap.add_argument("--rom", type=Path)
    ap.add_argument("--bytes", required=True, help="region:offset,... e.g. ram:238,wram:7138")
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument(
        "--then",
        default="",
        help="after waking: button,frames,... pressed in turn, each followed by a wait "
        "of that many frames (e.g. start,300 to leave a menu)",
    )
    ap.add_argument("--random-runs", type=int, default=6)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    shots = out / "screens"
    shots.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(out / "run.log", mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.getLogger().addHandler(handler)
    logging.getLogger("retro_ai_lab").setLevel(logging.INFO)

    from retro_ai_lab.emulator.bizhawk import DEFAULT_PORT, SCRIPT_PATH
    from retro_ai_lab.emulator.bizhawk.image import encode_png
    from retro_ai_lab.ui.context import AppContext
    from retro_ai_lab.understanding import wakeup

    watched: list[tuple[str, int]] = []
    for part in args.bytes.split(","):
        region, _, offset = part.strip().partition(":")
        watched.append((region, int(offset)))
    reads = [(region, offset, 1) for region, offset in watched]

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
        say(f"Bytes watched: {', '.join(f'{r}[{o}]' for r, o in watched)}")

        def values() -> tuple[int, ...]:
            got = conn.call(lambda a: a.read_many(reads))
            return tuple(chunk[0] for chunk in got)

        def shot(name: str) -> None:
            try:
                frame = conn.call(lambda a: a.capture_frame())
                (shots / f"{name}.png").write_bytes(encode_png(frame))
            except Exception as exc:
                say(f"  (no picture {name}: {exc})")

        # Get the game going as the app does: from power-on, then a few seconds on.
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
        conn.call(lambda a: a.save_state("lives_probe_start"))
        shot("0_start")
        say(f"At the start: {values()}")
        say()

        def plan_for(name: str, seed: int | None) -> list[tuple[str, ...]]:
            if seed is None:
                return [() if name == "nothing" else (name,)] * args.steps
            rng = random.Random(seed)
            moves: list[tuple[str, ...]] = [()]
            moves += [(b,) for b in playing]
            moves += [(a, b) for i, a in enumerate(playing) for b in playing[i + 1 :]]
            plan: list[tuple[str, ...]] = []
            while len(plan) < args.steps:
                plan += [rng.choice(moves)] * rng.randint(1, 8)  # held a while, as the AI holds
            return plan[: args.steps]

        runs: list[tuple[str, int | None]] = [("nothing", None)]
        runs += [(d, None) for d in ("left", "right", "up", "down") if d in buttons]
        runs += [(f"random {seed}", seed) for seed in range(args.random_runs)]
        for name, seed in runs:
            conn.call(lambda a: a.load_state("lives_probe_start"))
            last = values()
            changes: list[str] = []
            taken = 0
            for step, held in enumerate(plan_for(name, seed), start=1):
                pressed = tuple(buttons[n] for n in held)
                conn.call(lambda a, p=pressed: a.step(FRAMES, pressed=p))
                now = values()
                if now != last:
                    moved = [
                        f"{r}[{o}] {a}->{b}"
                        for (r, o), a, b in zip(watched, last, now, strict=True)
                        if a != b
                    ]
                    changes.append(f"{step}: " + ", ".join(moved))
                    if taken < SHOTS:
                        shot(f"{name.replace(' ', '_')}_step_{step:04d}")
                        taken += 1
                    last = now
            conn.call(lambda a: a.set_input(()))
            say(f"{name}: {len(changes)} changes; ends at {last}")
            for change in changes[:40]:
                say(f"   {change}")
            if len(changes) > 40:
                say(f"   ... {len(changes) - 40} more")
        say()
        say(f"Pictures: {shots}")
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
