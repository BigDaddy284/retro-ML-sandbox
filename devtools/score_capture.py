"""Check by eye whether the AI reads the game's real score. A developer's test tool,
not part of the app.

    python score_capture.py --emuhawk C:\\BizHawk\\EmuHawk.exe --rom C:\\roms\\game.nes --minutes 5 --out out\\capture

It trains the AI on the game the same way ``pc_test.py`` does, and every ``--every``
steps saves a picture of the screen. Next to each picture it writes down every
value the AI currently guesses is the score: where it is, how it reads the bytes,
the number that gives, and the raw bytes themselves (with their two halves, for a
score held one decimal digit per half byte). It also writes down the AI's own
reward for the go so far, which is the AI's tally and not the game's score.

Nothing here names a game or an address: it reads whatever the AI believes at the
moment of each picture, so the same tool checks any game.

At the end, ``index.html`` in ``--out`` shows each picture beside its readings, so
the score on the screen can be compared with what the AI read. ``readings.csv``
holds the same readings, one row per guess per picture.
"""

from __future__ import annotations

import argparse
import csv
import html
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from pc_test import launch, write_png

AROUND = 2  # bytes shown either side of a guess, to spot a score that runs wider


@dataclass
class Reading:
    address: str
    held_as: str
    value: int | None
    raw: str
    nearby: str
    watched: bool
    confirmed: bool
    confidence: str


@dataclass
class Capture:
    step: int
    go: int
    go_step: int
    reward: float
    picture: str
    readings: list[Reading] = field(default_factory=list)


def hex_bytes(raw: bytes) -> str:
    return " ".join(f"{b:02X}" for b in raw)


def read_guesses(ctx: object) -> list[Reading]:
    """Every score guess the AI has not been told is wrong, the one a go watches for
    its reward first, read from the emulator now."""
    from retro_ai_lab.understanding import VariableKind
    from retro_ai_lab.understanding.knowledge import decode

    knowledge = ctx.discovery.knowledge  # type: ignore[attr-defined]
    if knowledge is None:
        return []
    watched = knowledge.best(VariableKind.SCORE)
    guesses = sorted(
        knowledge.by_kind(VariableKind.SCORE),
        key=lambda v: (watched is None or v.id != watched.id, v.region, v.offset),
    )
    out: list[Reading] = []
    for v in guesses:
        start = max(0, v.offset - AROUND)
        try:
            span = ctx.connection.call(  # type: ignore[attr-defined]
                lambda a, r=v.region, s=start, n=v.offset - start + v.width + AROUND: a.read_memory(
                    r, s, n
                )
            )
        except Exception as exc:  # a region that shrank, or a dropped link
            out.append(
                Reading(v.address, v.held_as, None, f"unreadable: {exc}", "", False, False, "")
            )
            continue
        lead = v.offset - start
        raw = span[lead : lead + v.width]
        try:
            value: int | None = decode(raw, v.encoding)
        except Exception:
            value = None
        out.append(
            Reading(
                address=v.address,
                held_as=v.held_as,
                value=value,
                raw=hex_bytes(raw),
                nearby=f"{hex_bytes(span[:lead])} [{hex_bytes(raw)}] {hex_bytes(span[lead + len(raw) :])}".strip(),
                watched=watched is not None and v.id == watched.id,
                confirmed=v.confirmed,
                confidence=v.confidence.name.lower(),
            )
        )
    return out


def write_csv(path: Path, captures: list[Capture]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "picture",
                "run step",
                "go",
                "step in go",
                "AI reward this go",
                "score guess",
                "held as",
                "reads as",
                "raw bytes",
                "bytes around it",
                "watched for reward",
                "confirmed by a person",
                "confidence",
            ]
        )
        for c in captures:
            rows = c.readings or [None]
            for r in rows:
                w.writerow(
                    [c.picture, c.step, c.go, c.go_step, f"{c.reward:.1f}"]
                    + (
                        ["(no score guess yet)"] + [""] * 7
                        if r is None
                        else [
                            r.address,
                            r.held_as,
                            "" if r.value is None else r.value,
                            r.raw,
                            r.nearby,
                            "yes" if r.watched else "",
                            "yes" if r.confirmed else "",
                            r.confidence,
                        ]
                    )
                )


def write_html(path: Path, title: str, captures: list[Capture]) -> None:
    e = html.escape
    parts = [
        "<!doctype html><meta charset='utf-8'>",
        f"<title>Score check: {e(title)}</title>",
        "<style>body{font:14px system-ui,sans-serif;margin:16px;background:#fff;color:#111}"
        "figure{display:flex;gap:16px;align-items:flex-start;margin:0 0 20px;flex-wrap:wrap}"
        "img{image-rendering:pixelated;width:512px;max-width:100%;border:1px solid #888}"
        "table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:3px 6px;text-align:left}"
        ".w{font-weight:bold;background:#fff4c2}code{font-size:13px}</style>",
        f"<h1>Score check: {e(title)}</h1>",
        "<p>Each picture is the game's screen. Beside it are the values the AI guesses "
        "are the score, read at that moment. The highlighted row is the one the AI is "
        "rewarded on. Compare its number with the score on the screen. The AI's reward "
        "is its own tally, not the game's score.</p>",
    ]
    for c in captures:
        rows = "".join(
            f"<tr class='{'w' if r.watched else ''}'><td><code>{e(r.address)}</code></td>"
            f"<td>{e(r.held_as)}</td><td>{'' if r.value is None else r.value}</td>"
            f"<td><code>{e(r.nearby)}</code></td><td>{e(r.confidence)}"
            f"{' (confirmed)' if r.confirmed else ''}</td></tr>"
            for r in c.readings
        )
        table = (
            "<table><tr><th>Score guess</th><th>Held as</th><th>Reads as</th>"
            f"<th>Bytes [guess]</th><th>Confidence</th></tr>{rows}</table>"
            if c.readings
            else "<p>No score guess yet.</p>"
        )
        parts.append(
            f"<figure><img src='{e(c.picture)}' alt='screen at step {c.step}'>"
            f"<div><p><b>Go {c.go}, step {c.go_step}</b> (run step {c.step}). "
            f"AI reward this go so far: {c.reward:.1f}</p>{table}</div></figure>"
        )
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--console", default="bizhawk", choices=["bizhawk", "fake"])
    ap.add_argument("--emuhawk", type=Path)
    ap.add_argument("--rom", type=Path)
    ap.add_argument("--minutes", type=float, default=5.0)
    ap.add_argument("--every", type=int, default=30, help="save a picture every this many steps")
    ap.add_argument("--most", type=int, default=400, help="stop saving pictures after this many")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args()
    if args.every < 1 or args.most < 1 or args.minutes <= 0:
        raise SystemExit("--every and --most must be at least 1, and --minutes above 0.")

    out = args.out.resolve()
    shots = out / "pictures"
    shots.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(out / "run.log", mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.getLogger().addHandler(handler)
    logging.getLogger("retro_ai_lab").setLevel(logging.INFO)

    from retro_ai_lab.training import Mode, Speed
    from retro_ai_lab.ui.context import AppContext

    process = None
    ctx = None
    captures: list[Capture] = []
    title = "?"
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
        title = getattr(ctx.discovery.knowledge, "title", None) or args.console
        print(f"Game: {title}   minutes: {args.minutes:g}   a picture every {args.every} steps")
        training = ctx.training
        training.set_speed(Speed.FAST)
        training.start(Mode.INDEPENDENT)
        began = time.monotonic()
        limit = began + args.minutes * 60
        steps = 0
        while time.monotonic() < limit:
            if training.step() is False:
                break
            steps += 1
            if steps % args.every or len(captures) >= args.most:
                continue
            runner = training.episode
            go = training.episodes + 1
            go_step = runner.steps if runner is not None else 0
            reward = runner.reward if runner is not None else 0.0
            try:
                frame = ctx.connection.call(lambda a: a.capture_frame())
            except Exception:
                frame = None
            name = f"go{go:03d}_step{go_step:05d}_run{steps:06d}.png"
            if frame is not None:
                write_png(shots / name, frame.width, frame.height, frame.channels, frame.pixels)
            captures.append(
                Capture(
                    step=steps,
                    go=go,
                    go_step=go_step,
                    reward=reward,
                    picture=f"pictures/{name}" if frame is not None else "",
                    readings=read_guesses(ctx),
                )
            )
        try:
            training.stop()
        except Exception:
            pass
        print(f"Played {steps} steps over {training.episodes} finished goes.")
    finally:
        write_csv(out / "readings.csv", captures)
        write_html(out / "index.html", str(title), captures)
        print(f"Saved {len(captures)} pictures. Open {out / 'index.html'} to check them.")
        if ctx is not None:
            try:
                ctx.connection.disconnect()
            except Exception:
                pass
        if process is not None:
            process.terminate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
