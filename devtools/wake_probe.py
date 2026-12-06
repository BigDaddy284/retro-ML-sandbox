"""Why does no button get a game going? A developer's probe; not part of the app.

    python wake_probe.py --emuhawk C:\\BizHawk\\EmuHawk.exe --rom C:\\roms\\game.nes --out out\\wake

It starts EmuHawk with the app's bridge script and the ROM, connects as the app
does, and asks the app's own wake-up questions at many moments, writing down what
each answer was and taking a picture of the screen at each:

1. Holding nothing from power-on: at each moment, do the playing buttons matter?
2. From several moments, Start pressed once: after each wait, do they matter, and
   did the press change anything lasting (against holding nothing as long)?
3. The same, with Start pressed a second time.
4. The app's own search (``find_wake_button``) from several moments, with its
   debug log.

``report.txt`` and the pictures go in --out. Nothing is sent anywhere.
``--console fake`` runs it on the built-in practice console, to check the tool.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pc_test import launch

MOMENTS = (0, 60, 120, 180, 300, 600, 900, 1200, 1800, 2400)  # frames from power-on
PRESS_FROM = (0, 120, 300, 600, 1200)  # Start is pressed at these moments
WAITS = (60, 120, 300, 600, 900, 1500, 2400)  # frames after the press to look again
SEARCH_FROM = (0, 300, 600, 1200)  # the app's own search starts at these moments
HOLD = 8  # frames Start is held, as the app holds it


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--console", default="bizhawk", choices=["bizhawk", "fake"])
    ap.add_argument("--emuhawk", type=Path)
    ap.add_argument("--rom", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    shots = out / "screens"
    shots.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(out / "run.log", mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.getLogger().addHandler(handler)
    logging.getLogger("retro_ai_lab").setLevel(logging.INFO)
    logging.getLogger("retro_ai_lab.understanding.wakeup").setLevel(logging.DEBUG)

    from retro_ai_lab.emulator.bizhawk import DEFAULT_PORT, SCRIPT_PATH
    from retro_ai_lab.emulator.bizhawk.image import encode_png
    from retro_ai_lab.observation.memory import MemoryCapture
    from retro_ai_lab.ui.context import AppContext
    from retro_ai_lab.understanding import wakeup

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
        start = buttons.get("start")
        playing = tuple(n for n in buttons if n not in ("start", "select"))
        say(f"Game: {ctx.discovery.knowledge.title if ctx.discovery.knowledge else '?'}")
        say(f"Buttons: {', '.join(buttons)}; asked as playing: {', '.join(playing)}")
        if start is None:
            raise SystemExit("This console has no button named start.")
        capture = MemoryCapture(conn)

        def run(frames: int, held: tuple[object, ...] = ()) -> None:
            if frames > 0:
                conn.call(lambda a: a.step(frames, pressed=held))
            conn.call(lambda a: a.set_input(()))

        def shot(name: str) -> None:
            try:
                frame = conn.call(lambda a: a.capture_frame())
                (shots / f"{name}.png").write_bytes(encode_png(frame))
            except Exception as exc:
                say(f"  (no picture {name}: {exc})")

        def matters() -> str:
            here = "probe_here"
            conn.call(lambda a: a.save_state(here))
            try:
                return "LISTENS" if wakeup.inputs_matter(conn, playing) else "deaf"
            finally:
                conn.call(lambda a: a.load_state(here))

        def changed(slot_a: str, slot_b: str) -> int:
            conn.call(lambda a: a.load_state(slot_a))
            first = capture.capture(0)
            conn.call(lambda a: a.load_state(slot_b))
            second = capture.capture(0)
            return len(wakeup._differences(first, second))

        conn.call(lambda a: a.save_state("boot"))
        say()
        say("1. Holding nothing from power-on (frames from the moment the app connected):")
        at = 0
        for moment in MOMENTS:
            run(moment - at)
            at = moment
            conn.call(lambda a, m=moment: a.save_state(f"idle_{m}"))
            shot(f"1_idle_{moment:05d}")
            say(f"   frame {moment:>5}: {matters()}")
        say()
        say("2. Start pressed once at a moment, then looked at after a wait:")
        for begin in PRESS_FROM:
            row = []
            conn.call(lambda a, b=begin: a.load_state(f"idle_{b}"))
            run(HOLD, (start,))
            waited = 0
            for wait in WAITS:
                run(wait - waited)
                waited = wait
                conn.call(lambda a: a.save_state("pressed_here"))
                # The same moment holding nothing, for "did the press change anything".
                conn.call(lambda a, b=begin: a.load_state(f"idle_{b}"))
                run(HOLD + wait)
                conn.call(lambda a: a.save_state("not_pressed_here"))
                diff = changed("pressed_here", "not_pressed_here")
                conn.call(lambda a: a.load_state("pressed_here"))
                shot(f"2_start_at_{begin:05d}_after_{wait:05d}")
                row.append(f"+{wait}: {matters()} ({diff} bytes differ from not pressing)")
                conn.call(lambda a: a.load_state("pressed_here"))
            say(f"   Start at {begin:>5}: " + "; ".join(row))
        say()
        say("3. Start pressed at a moment, again 300 frames later, then looked at:")
        for begin in PRESS_FROM:
            row = []
            conn.call(lambda a, b=begin: a.load_state(f"idle_{b}"))
            run(HOLD, (start,))
            run(300)
            run(HOLD, (start,))
            waited = 0
            for wait in (60, 300, 900):
                run(wait - waited)
                waited = wait
                shot(f"3_start_twice_at_{begin:05d}_after_{wait:05d}")
                row.append(f"+{wait}: {matters()}")
            say(f"   Start at {begin:>5} and {begin + HOLD + 300}: " + "; ".join(row))
        say()
        say("4. The app's own search, from a moment (its debug lines are in run.log):")
        for begin in SEARCH_FROM:
            conn.call(lambda a, b=begin: a.load_state(f"idle_{b}"))
            names = tuple(buttons)
            began = time.monotonic()
            found = wakeup.find_wake_button(conn, names, playing)
            shot(f"4_search_from_{begin:05d}")
            say(
                f"   from frame {begin:>5}: {found or 'nothing found'} "
                f"({time.monotonic() - began:.1f} s); then: {matters()}"
            )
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
