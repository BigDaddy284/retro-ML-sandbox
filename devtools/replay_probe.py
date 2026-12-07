"""Does a game play the same moves the same way twice? A developer's probe (7 Dec).

    python replay_probe.py --emuhawk C:\\BizHawk\\EmuHawk.exe --rom C:\\roms\\game.md \\
        --out out\\replay_smashtv

The AI remembers the best way it played and begins each go by playing those moves
again from the same saved spot. That only works if the game, given the same moves
from the same save, does the same thing. During a go the AI also stops now and
then to ask the game questions, off the record: it saves where the game is, plays
something else, and puts the game back. If putting it back is not exact, the go
goes on differently from a straight replay.

It starts EmuHawk with the app's bridge script and the ROM, gets the game going with
the app's own wake-up search (and --then presses), saves that spot, and plays one
list of random moves from it, four frames a step, reading the whole of memory every
step:

- straight, twice: does the same list give the same memory every step?
- with interruptions: at --at steps the game is saved, 12 other steps are played,
  and the game is put back, as the AI's questions do; then the list goes on.
- with interruptions done twice over (put back, then put back again).

For each, the first step whose memory differs from the first straight play, and how
many bytes differ there and at the end, are reported. ``report.txt`` and
``run.log`` go in --out. Nothing is sent anywhere. ``--console fake`` runs it on
the built-in practice console, to check the tool.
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
ASIDE = 12  # steps played off the record at each interruption


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--console", default="bizhawk", choices=["bizhawk", "fake"])
    ap.add_argument("--emuhawk", type=Path)
    ap.add_argument("--rom", type=Path)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--at", default="60,140,250,400", help="steps to interrupt at")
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

    stops = sorted({int(s) for s in args.at.split(",") if s.strip()})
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
        names = [f"{n}[{o}]" for n, size in regions for o in range(size)]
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
        conn.call(lambda a: a.save_state("replay_probe_start"))

        moves: list[tuple[str, ...]] = [()]
        moves += [(b,) for b in playing]
        moves += [(a, b) for i, a in enumerate(playing) for b in playing[i + 1 :]]
        rng = random.Random(0)
        plan: list[tuple[str, ...]] = []
        while len(plan) < args.steps:
            plan += [rng.choice(moves)] * rng.randint(1, 8)
        plan = plan[: args.steps]
        aside = [rng.choice(moves) for _ in range(ASIDE)]

        def step(held: tuple[str, ...], look: bool) -> bytes:
            pressed = tuple(buttons[n] for n in held)
            got = conn.call(
                lambda a, p=pressed: a.step(FRAMES, pressed=p, reads=reads if look else ())
            )
            return b"".join(got.reads) if look else b""

        def play(times: int) -> np.ndarray:
            """The plan from the saved spot, put aside ``times`` times over at each stop."""
            conn.call(lambda a: a.load_state("replay_probe_start"))
            frames: list[bytes] = []
            for at, held in enumerate(plan, start=1):
                frames.append(step(held, True))
                if at in stops:
                    for _ in range(times):
                        conn.call(lambda a: a.save_state("replay_probe_now"))
                        for other in aside:
                            step(other, False)
                        conn.call(lambda a: a.set_input(()))
                        conn.call(lambda a: a.load_state("replay_probe_now"))
            conn.call(lambda a: a.set_input(()))
            return np.frombuffer(b"".join(frames), dtype=np.uint8).reshape(len(frames), -1)

        def compare(label: str, base: np.ndarray, other: np.ndarray) -> None:
            differ = (base != other).any(axis=1)
            if not differ.any():
                say(f"{label}: the same at every one of {len(base)} steps.")
                return
            first = int(np.argmax(differ))
            at_first = np.nonzero(base[first] != other[first])[0]
            at_end = int((base[-1] != other[-1]).sum())
            shown = ", ".join(
                f"{names[i]} {base[first][i]}->{other[first][i]}" for i in at_first[:12]
            )
            say(
                f"{label}: first differs at step {first + 1} ({len(at_first)} bytes: {shown}); "
                f"{int(differ.sum())} of {len(base)} steps differ; {at_end} bytes differ at "
                "the end."
            )

        say(f"Plan: {len(plan)} steps of random moves; interruptions at steps {stops}.")
        first = play(0)
        compare("Straight, played again", first, play(0))
        compare("With interruptions", first, play(1))
        compare("With interruptions twice over", first, play(2))
        compare("Straight, a third time", first, play(0))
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
