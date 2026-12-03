"""Train Retro AI Lab's AI on one game for a set time, with no window, and write down
what happened. A test tool for a developer; it is not part of the app.

    python pc_test.py --emuhawk C:\\BizHawk\\EmuHawk.exe --rom C:\\roms\\game.nes --minutes 15 --out out\\game

It starts EmuHawk with the app's own bridge script and the ROM, builds the same
services the app's window builds (a fresh, empty memory under --out), presses what
the window's "On its own" and "Practise fast" press, and lets the AI train. At the
end it writes ``summary.txt`` (every go, and what the AI believes about the game)
next to ``run.log`` (the app's whole log). Nothing is sent anywhere.

``--console fake`` runs the same thing on the built-in practice console, with no
emulator, to check the tool itself.
"""

from __future__ import annotations

import argparse
import logging
import os
import socket
import subprocess
import sys
import time
import traceback
from collections import Counter
from pathlib import Path


def port_open(port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(0.2)
        try:
            probe.connect(("127.0.0.1", port))
        except OSError:
            return False
        return True


def launch(
    exe: Path, rom: Path, port: int, script: Path, wait_s: float = 120.0
) -> subprocess.Popen:
    if port_open(port):
        raise SystemExit(f"Something already listens on port {port}: close EmuHawk first.")
    env = {**os.environ, "RETRO_AI_LAB_PORT": str(port)}
    process = subprocess.Popen([str(exe), f"--lua={script}", str(rom)], cwd=exe.parent, env=env)
    deadline = time.monotonic() + wait_s
    while not port_open(port):
        if process.poll() is not None:
            raise SystemExit(
                f"EmuHawk exited with code {process.returncode} before the script was up."
            )
        if time.monotonic() > deadline:
            process.kill()
            raise SystemExit(f"EmuHawk did not open port {port} within {wait_s:g} seconds.")
        time.sleep(0.5)
    return process


def describe(v: object) -> str:
    conf = getattr(getattr(v, "confidence", None), "name", "?")
    mark = " confirmed" if getattr(v, "confirmed", False) else ""
    enc = getattr(getattr(v, "encoding", None), "name", "")
    return f"{v.kind.value} at {v.region}[{v.offset}] {enc} ({conf.lower()}{mark})"  # type: ignore[attr-defined]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--console", default="bizhawk", choices=["bizhawk", "fake"])
    ap.add_argument("--emuhawk", type=Path)
    ap.add_argument("--rom", type=Path)
    ap.add_argument("--minutes", type=float, default=15.0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(out / "run.log", mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.getLogger().addHandler(handler)
    logging.getLogger("retro_ai_lab").setLevel(logging.INFO)

    from retro_ai_lab.training import Mode, Speed
    from retro_ai_lab.ui.context import AppContext

    process = None
    lines: list[str] = []

    def say(text: str = "") -> None:
        print(text, flush=True)
        lines.append(text)

    ctx = None
    try:
        kw: dict[str, object] = {}
        if args.console == "bizhawk":
            from retro_ai_lab.emulator.bizhawk import DEFAULT_PORT, SCRIPT_PATH

            port = args.port or DEFAULT_PORT
            if args.emuhawk is None or args.rom is None:
                raise SystemExit("--emuhawk and --rom are needed for BizHawk.")
            if not args.emuhawk.is_file() or not args.rom.is_file():
                raise SystemExit("EmuHawk.exe or the ROM was not found at the path given.")
            process = launch(args.emuhawk, args.rom, port, Path(SCRIPT_PATH))
            if args.port:
                kw["port"] = port
        ctx = AppContext(data_dir=out / "data")
        ctx.connection.connect(args.console, **kw)
        title = getattr(ctx.discovery.knowledge, "title", None) or "?"
        say(f"Game: {title}   console: {args.console}   minutes: {args.minutes:g}")
        training = ctx.training
        training.set_speed(Speed.FAST)
        training.start(Mode.INDEPENDENT)
        began = time.monotonic()
        limit = began + args.minutes * 60
        told = began
        steps = 0
        while time.monotonic() < limit:
            if training.step() is False:
                break
            steps += 1
            now = time.monotonic()
            if now - told >= 60:
                told = now
                print(
                    f"  {int((now - began) / 60)} min: {training.episodes} goes, {steps} steps. "
                    f"{ctx.discovery.summary()}",
                    flush=True,
                )
        wall = time.monotonic() - began
        try:
            training.stop()
        except Exception:  # noqa: BLE001 - already stopped
            pass

        history = list(training.history)
        say(
            f"Trained for {wall / 60:.1f} minutes: {training.episodes} goes ended, {steps} steps. "
            f"The table below has the last {len(history)} of them."
        )
        say()
        say(
            "go  steps  frames  points  lives-lost  first-lost-at  went-back  kept  began-with  ended-by"
        )
        for n, record in enumerate(history, start=1):
            if len(history) > 40 and 20 < n <= len(history) - 20:
                if n == 21:
                    say(
                        f"... ({len(history) - 40} goes left out here; the app's log has them all) ..."
                    )
                continue
            r = record.result
            say(
                f"{n:<3} {r.steps:<6} {r.frames:<7} {r.reward:<7.1f} {r.setbacks:<11} "
                f"{r.first_setback_step if r.first_setback_step is not None else '-':<14} "
                f"{r.ways_sought:<10} {r.ways_found:<5} {r.remembered:<11} {r.ended_by}"
            )
        say()
        if history:
            third = max(1, len(history) // 3)
            for name, part in (("first", history[:third]), ("last", history[-third:])):
                results = [rec.result for rec in part]
                lost = sum(r.setbacks for r in results)
                frames = sum(r.frames for r in results)
                say(
                    f"The {name} {len(results)} goes: {sum(r.reward for r in results):.1f} points by the "
                    f"app's own rewards, {lost} lives lost by its own count, {frames} frames; "
                    f"{frames / max(1, lost):.0f} frames a life."
                )
            paid: Counter[str] = Counter()
            for rec in history:
                for earning in rec.result.earned:
                    paid[getattr(earning, "label", str(earning))] += 1
            say(
                "What paid, by how many goes it paid in: "
                + "; ".join(f"{k} ({v})" for k, v in paid.most_common(12))
            )
        say()
        say(ctx.discovery.summary())
        k = ctx.discovery.knowledge
        if k is not None:
            kinds = Counter(v.kind.value for v in k if not v.rejected)
            say("Guesses by kind: " + ", ".join(f"{kind} {n}" for kind, n in kinds.most_common()))
            acted = [v for v in k.believed() if not v.rejected]
            by_kind: dict[str, list[object]] = {}
            for v in acted:
                by_kind.setdefault(v.kind.value, []).append(v)
            for kind in ("score", "lives", "health", "position", "progress"):
                best = by_kind.get(kind, [])[:4]
                if best:
                    say(f"  acts on as {kind}: " + "; ".join(describe(v) for v in best))
            if k.player is not None:
                say(
                    f"  itself on the screen: found near {k.player.start}, confidence {k.player.confidence.name.lower()}"
                )
            else:
                say("  itself on the screen: not found")
        agent = training.agent
        if agent is not None:
            say("The brain: " + agent.stats())
        say()
        say(
            "The app's own log lines that matter most are in run.log; these are the ones about lives, score and restarts:"
        )
        wanted = (
            "Lost a life",
            "kept the life",
            "remembers",
            "game over",
            "Game over",
            "restart",
            "not listening",
            "gets the game going",
            "life count",
            "score",
        )
        shown = 0
        for line in (out / "run.log").read_text(encoding="utf-8", errors="replace").splitlines():
            if any(w in line for w in wanted) and "DEBUG" not in line:
                say("  " + line[24:260])
                shown += 1
                if shown >= 60:
                    say("  (more in run.log)")
                    break
        return 0
    except SystemExit as exc:
        say(f"STOPPED: {exc}")
        return 2
    except Exception:  # noqa: BLE001 - everything goes in the report
        say("FAILED with an error:")
        say(traceback.format_exc())
        return 1
    finally:
        try:
            if ctx is not None and ctx.connection.is_connected:
                ctx.connection.disconnect()
        except Exception:  # noqa: BLE001
            pass
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(15)
            except subprocess.TimeoutExpired:
                process.kill()
        (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        logging.getLogger().removeHandler(handler)
        handler.close()


if __name__ == "__main__":
    sys.exit(main())
