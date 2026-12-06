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


def write_png(path: Path, width: int, height: int, channels: int, pixels: bytes) -> None:
    """A plain PNG (grey, RGB or RGBA), written with nothing but the standard library."""
    import struct
    import zlib

    colour = {1: 0, 3: 2, 4: 6}[channels]
    row = width * channels
    raw = b"".join(b"\x00" + pixels[y * row : (y + 1) * row] for y in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    head = struct.pack(">IIBBBBB", width, height, 8, colour, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", head)
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )


class Shots:
    """Keeps the last few screens of play (one every EVERY steps) and, when the AI's
    best life count falls, saves them with the screen at the fall: what the AI was
    doing when it counted a life lost. Developer's tool only."""

    EVERY = 4
    KEPT = 10

    def __init__(self, ctx: object, folder: Path, most: int) -> None:
        from retro_ai_lab.services import DiscoveryUpdated
        from retro_ai_lab.understanding import VariableKind
        from retro_ai_lab.understanding.events import EventKind

        self.ctx = ctx
        self.folder = folder
        self.most = most
        self.saved = 0
        self.stuck_saved = 0
        self.step = 0
        self.next_start = False
        self.ring: list[tuple[int, object]] = []
        self.fell: list[str] = []
        self.kind = VariableKind.LIVES
        self.falls = (EventKind.SETBACK, EventKind.DOWN)
        folder.mkdir(parents=True, exist_ok=True)
        ctx.bus.subscribe(DiscoveryUpdated, self.heard)  # type: ignore[attr-defined]

    def heard(self, update: object) -> None:
        k = self.ctx.discovery.knowledge  # type: ignore[attr-defined]
        best = k.best(self.kind) if k is not None else None
        if best is None:
            return
        for e in update.events:  # type: ignore[attr-defined]
            if e.variable_id == best.id and e.before is not None:
                logging.getLogger("pc_test.lives").info(
                    "Lives: %s%s %s to %s (%s) at run step %d.",
                    best.region,
                    best.offset,
                    e.before,
                    e.after,
                    getattr(e.kind, "name", e.kind),
                    self.step,
                )
            if e.kind in self.falls and e.variable_id == best.id and e.before is not None:
                self.fell.append(f"{best.region}{best.offset}_{e.before}to{e.after}")

    def screen(self) -> object | None:
        try:
            return self.ctx.connection.call(lambda a: a.capture_frame())  # type: ignore[attr-defined]
        except Exception:
            return None

    def save_ring(self, label: str, step: int) -> None:
        """Save the kept screens and the screen now, named by ``label``."""
        now = self.screen()
        for i, (at, frame) in enumerate([*self.ring, (step, now)]):
            if frame is None:
                continue
            write_png(
                self.folder / f"{label}_{i:02d}_step{at}.png",
                frame.width,  # type: ignore[attr-defined]
                frame.height,  # type: ignore[attr-defined]
                frame.channels,  # type: ignore[attr-defined]
                frame.pixels,  # type: ignore[attr-defined]
            )

    def go_ended(self, step: int, goes: int, ended_by: str, go_steps: int) -> None:
        """A go just ended: where it ended "stuck" (the first ``most`` times), save the
        last screens before it, and the first screen of the next go."""
        if ended_by == "stuck" and self.stuck_saved < self.most:
            self.stuck_saved += 1
            self.save_ring(f"stuck{self.stuck_saved:02d}_go{goes}_after{go_steps}steps", step)
            self.next_start = True
        self.ring.clear()

    def after_step(self, step: int, goes: int) -> None:
        self.step = step + 1  # what is heard next comes with the next step
        if self.next_start:
            self.next_start = False
            frame = self.screen()
            if frame is not None:
                write_png(
                    self.folder / f"start_go{goes + 1}_step{step}.png",
                    frame.width,  # type: ignore[attr-defined]
                    frame.height,  # type: ignore[attr-defined]
                    frame.channels,  # type: ignore[attr-defined]
                    frame.pixels,  # type: ignore[attr-defined]
                )
        if self.saved >= self.most:
            self.fell.clear()
            if self.stuck_saved < self.most and step % self.EVERY == 0:
                self.ring.append((step, self.screen()))
                del self.ring[: -self.KEPT]
            return
        if self.fell:
            what = self.fell[0]
            self.fell.clear()
            self.saved += 1
            now = self.screen()
            shots = [*self.ring, (step, now)]
            for i, (at, frame) in enumerate(shots):
                if frame is None:
                    continue
                name = f"loss{self.saved:02d}_go{goes + 1}_{what}_{i:02d}_step{at}.png"
                write_png(
                    self.folder / name,
                    frame.width,  # type: ignore[attr-defined]
                    frame.height,  # type: ignore[attr-defined]
                    frame.channels,  # type: ignore[attr-defined]
                    frame.pixels,  # type: ignore[attr-defined]
                )
            self.ring.clear()
            return
        if step % self.EVERY == 0:
            self.ring.append((step, self.screen()))
            del self.ring[: -self.KEPT]


TIMED = (
    "_ask_rises",
    "_ask_held",
    "_ask_control",
    "_ask_falls",
    "_look_for_play",
    "_seek",
    "_settled",
    "_way_back",
    "_look_ahead",
    "_stands_still",
    "_press_on",
)


class Timing:
    """Where each go's time goes: the runner's searches and askings (inclusive: _settled
    and _way_back run inside _seek), the whole of each step, and the app's own timings
    (``app_work``, which holds the discovery's work too). One "Time:" line a go."""

    def __init__(self) -> None:
        from retro_ai_lab.training.episode import EpisodeRunner

        self.go: dict[str, list[float]] = {}
        self.all: dict[str, list[float]] = {}
        self.step_s = 0.0
        self.all_step_s = 0.0
        self.steps = 0
        for name in TIMED:
            real = getattr(EpisodeRunner, name, None)
            if real is None:
                continue
            setattr(EpisodeRunner, name, self._wrap(name, real))

    def _wrap(self, name: str, real: object) -> object:
        def timed(*a: object, **kw: object) -> object:
            began = time.perf_counter()
            try:
                return real(*a, **kw)  # type: ignore[operator]
            finally:
                took = time.perf_counter() - began
                for book in (self.go, self.all):
                    entry = book.setdefault(name, [0, 0.0])
                    entry[0] += 1
                    entry[1] += took

        return timed

    def stepped(self, took: float) -> None:
        self.step_s += took
        self.all_step_s += took
        self.steps += 1

    @staticmethod
    def _line(book: dict[str, list[float]]) -> str:
        parts = sorted(book.items(), key=lambda kv: -kv[1][1])
        return ", ".join(f"{n.strip('_')} {t:.1f} s ({int(c)})" for n, (c, t) in parts) or "none"

    def go_ended(self, goes: int, go_steps: int) -> None:
        from retro_ai_lab.core.worklog import app_work

        _, work = app_work.take_window(quiet_under_s=0.2)
        logging.getLogger("pc_test.time").info(
            "Time: go %d, %d steps, %.1f s in its steps: %s. App work: %s",
            goes,
            go_steps,
            self.step_s,
            self._line(self.go),
            work,
        )
        self.go = {}
        self.step_s = 0.0

    def summary(self) -> str:
        return f"{self.all_step_s:.1f} s in {self.steps} steps: {self._line(self.all)}"


def watch_the_way() -> None:
    """Log, as "Way:" lines, where each go's story (what it remembers of itself) ends
    and why, and what the remembered way is at each go's start and end."""
    from retro_ai_lab.training.route import Route

    way = logging.getLogger("pc_test.way")
    begin, did, lost, end = Route.begin, Route.did, Route.lost, Route.end
    woke, failed = Route.woke, Route.failed

    def woke_(self: Route, paid: float, by: object = ()) -> None:
        live = self._live
        woke(self, paid, by)  # type: ignore[arg-type]
        if live:
            way.info(
                "Way: a wake press at story step %d is kept, to be pressed again there.",
                len(self._story),
            )

    def failed_(self: Route, lead: int) -> bool:
        had = len(self._moves)
        cut = failed(self, lead)
        if cut:
            way.info(
                "Way: a life went while playing the way: it is cut from %d to %d steps.",
                had,
                len(self._moves),
            )
        return cut

    def begin_(self: Route, start: object) -> tuple[int, ...]:
        moves = begin(self, start)
        if start is None:
            way.info("Way: the go did not start from the saved spot, so it remembers nothing.")
        else:
            way.info(
                "Way: the go starts from the saved spot and plays %d remembered steps.", len(moves)
            )
        return moves

    def did_(self: Route, move: int | None, paid: float, by: object = ()) -> None:
        live = self._live
        did(self, move, paid, by)  # type: ignore[arg-type]
        if live and move is None:
            way.info(
                "Way: the story ends after %d steps: a step that can't be played again "
                "(a press to get past a screen that stopped changing, or someone else's).",
                len(self._story),
            )

    def lost_(self: Route, lead: int) -> None:
        live, had = self._live, len(self._story)
        lost(self, lead)
        if live:
            way.info(
                "Way: the story ends: a lost life stood at story step %d, cut %d steps back to %d.",
                had,
                lead,
                len(self._story),
            )

    def end_(self: Route) -> bool:
        story, paid, live = len(self._story), list(self._story_paid), self._live
        worth = self.paid
        took = end(self)
        best = max(paid) if paid else 0.0
        way.info(
            "Way: go over. Story %d steps (%s), paid at most %.1f; the way remembered "
            "was worth %.1f. %s Now remembers %d steps.",
            story,
            "still going" if live else "ended earlier",
            best,
            worth,
            "It took this go's story." if took else "It kept what it had.",
            len(self._moves),
        )
        return took

    Route.begin = begin_  # type: ignore[method-assign]
    Route.did = did_  # type: ignore[method-assign]
    Route.lost = lost_  # type: ignore[method-assign]
    Route.end = end_  # type: ignore[method-assign]
    Route.woke = woke_  # type: ignore[method-assign]
    Route.failed = failed_  # type: ignore[method-assign]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--console", default="bizhawk", choices=["bizhawk", "fake"])
    ap.add_argument("--emuhawk", type=Path)
    ap.add_argument("--rom", type=Path)
    ap.add_argument("--minutes", type=float, default=15.0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument(
        "--shots",
        type=int,
        default=0,
        help="save the screens before and at this many lives lost (on the AI's best life count)",
    )
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(out / "run.log", mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.getLogger().addHandler(handler)
    logging.getLogger("retro_ai_lab").setLevel(logging.INFO)
    logging.getLogger("pc_test").setLevel(logging.INFO)
    watch_the_way()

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
        shots = Shots(ctx, out / "shots", args.shots) if args.shots > 0 else None
        goes_seen = training.episodes
        timing = Timing()
        timed_goes = training.episodes
        while time.monotonic() < limit:
            stepped = time.perf_counter()
            if training.step() is False:
                break
            timing.stepped(time.perf_counter() - stepped)
            steps += 1
            if training.episodes != timed_goes:
                timed_goes = training.episodes
                done = list(training.history)[-1] if training.history else None
                timing.go_ended(timed_goes, int(done.result.steps) if done is not None else 0)
            if shots is not None:
                if training.episodes != goes_seen:
                    goes_seen = training.episodes
                    last = list(training.history)[-1] if training.history else None
                    if last is not None:
                        shots.go_ended(
                            steps, goes_seen, str(last.result.ended_by), int(last.result.steps)
                        )
                shots.after_step(steps, training.episodes)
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
        except Exception:
            pass

        history = list(training.history)
        say(
            f"Trained for {wall / 60:.1f} minutes: {training.episodes} goes ended, {steps} steps. "
            f"The table below has the last {len(history)} of them."
        )
        say(f"Where the time went (searches and askings inclusive): {timing.summary()}")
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
            except subprocess.TimeoutExpired:
                process.kill()
        (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        logging.getLogger().removeHandler(handler)
        handler.close()


if __name__ == "__main__":
    sys.exit(main())
