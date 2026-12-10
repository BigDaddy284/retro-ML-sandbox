"""Why the AI does or does not take a run of decimal digits for the score (T-1136).
A developer's test tool, not part of the app.

    python digit_probe.py --emuhawk C:\\BizHawk\\EmuHawk.exe --rom C:\\roms\\game.nes --minutes 10 --near ram:396-416 --out out\\digits

It trains the AI on the game the same way ``score_capture.py`` does. Every
``--every`` steps, and at the end, it writes down what the change tracker knows
about runs of bytes that each hold one decimal digit: how many such runs memory
holds now, how many the tracker reads, and, for the bytes in ``--near`` (a place a
person found the score at), each byte's least and most value and how often it
changed, the runs that touch those bytes, how each run's number behaved and which
of the score's tests it passes or fails. Nothing here names a game: ``--near`` is
the person's own finding.

``report.txt`` in ``--out`` holds it all; ``runs.json`` holds every run read at the
end with its numbers.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from pc_test import launch


def parse_near(text: str) -> tuple[str, int, int]:
    try:
        region, span = text.split(":")
        first, last = (int(x, 0) for x in span.split("-"))
    except ValueError as exc:
        raise SystemExit(f"--near must look like ram:396-416, not {text!r}.") from exc
    if last < first:
        raise SystemExit("--near must go from a lower address to a higher one.")
    return region, first, last


def verdicts(stats: object) -> list[str]:
    """Each of the score's tests (``digit_score``) the run's number fails, in words."""
    from retro_ai_lab.understanding import variables as v

    s = stats
    out = []
    if s.ups < v.ROUND_LEAST:  # type: ignore[attr-defined]
        out.append(f"rose {s.ups} times, fewer than {v.ROUND_LEAST}")  # type: ignore[attr-defined]
    if len(s.distinct) < v.DIGIT_VALUES:  # type: ignore[attr-defined]
        out.append(f"held {len(s.distinct)} values, fewer than {v.DIGIT_VALUES}")  # type: ignore[attr-defined]
    if s.broken:  # type: ignore[attr-defined]
        out.append(f"a byte held no digit at {s.broken} looks")  # type: ignore[attr-defined]
    if 2 * s.downs > s.ups:  # type: ignore[attr-defined]
        out.append(f"fell {s.downs} times for {s.ups} rises")  # type: ignore[attr-defined]
    if s.stray_falls > max(1, s.downs // v.STRAY_SHARE):  # type: ignore[attr-defined]
        out.append(f"{s.stray_falls} of its {s.downs} falls were not to nought")  # type: ignore[attr-defined]
    if 2 * s.rises_in_a_row > s.ups:  # type: ignore[attr-defined]
        out.append(f"{s.rises_in_a_row} of its {s.ups} rises came straight after another")  # type: ignore[attr-defined]
    return out


def report(ctx: object, near: tuple[str, int, int], step: int) -> tuple[str, list[dict]]:
    from retro_ai_lab.observation.digits import MOST_WATCHED, runs_in

    tracker = ctx.observation.tracker  # type: ignore[attr-defined]
    region_name, first, last = near
    lines = [f"=== run step {step}"]
    regions = tracker._regions  # the tracker's own arrays: a probe may look inside
    found = []
    for name, stats in regions.items():
        found.extend(runs_in(name, stats.changes, stats.maximum, stats.minimum))
    watched = tracker.digit_numbers()
    lines.append(
        f"Runs of digits in memory now: {len(found)} (both ways round). Read by the "
        f"tracker: {len(watched)} (it reads {MOST_WATCHED} at most)."
    )
    stats = regions.get(region_name)
    if stats is None:
        lines.append(f"No region called {region_name}: there are {', '.join(regions)}.")
    else:
        lines.append(f"Bytes {region_name}[{first}..{last}]: least, most, changes")
        for at in range(first, min(last, stats.size - 1) + 1):
            lines.append(
                f"  {region_name}[{at}]: {int(stats.minimum[at])}, {int(stats.maximum[at])}, "
                f"{int(stats.changes[at])}"
            )
    touching = [
        r
        for r in found
        if r.region == region_name and r.start <= last and r.start + r.length > first
    ]
    lines.append(f"Runs in memory that touch those bytes: {len(touching)}")
    for r in touching:
        lines.append(f"  {r}")
    rows = []
    for run, s in watched:
        near_it = run.region == region_name and run.start <= last and run.start + run.length > first
        fails = verdicts(s)
        rows.append(
            {
                "region": run.region,
                "start": run.start,
                "length": run.length,
                "high_first": run.high_first,
                "near": near_it,
                "samples": s.samples,
                "ups": s.ups,
                "downs": s.downs,
                "stray_falls": s.stray_falls,
                "round_rises": s.round_rises,
                "rises_in_a_row": s.rises_in_a_row,
                "broken": s.broken,
                "values": len(s.distinct),
                "last": s.last,
                "fails": fails,
            }
        )
        if near_it:
            lines.append(
                f"  read: {run} samples {s.samples}, rises {s.ups}, falls {s.downs} "
                f"(not to nought {s.stray_falls}), round rises {s.round_rises}, rises in a row "
                f"{s.rises_in_a_row}, broken {s.broken}, values {len(s.distinct)}, now {s.last}: "
                + ("passes every test" if not fails else "fails: " + "; ".join(fails))
            )
    if not any(r["near"] for r in rows):
        lines.append("  None of the runs read touches those bytes.")
    return "\n".join(lines), rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--console", default="bizhawk", choices=["bizhawk", "fake"])
    ap.add_argument("--emuhawk", type=Path)
    ap.add_argument("--rom", type=Path)
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--every", type=int, default=300, help="report every this many steps")
    ap.add_argument("--near", required=True, help="where the score is, e.g. ram:396-416")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args()
    near = parse_near(args.near)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(out / "run.log", mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.getLogger().addHandler(handler)
    logging.getLogger("retro_ai_lab").setLevel(logging.INFO)

    from retro_ai_lab.training import Mode, Speed
    from retro_ai_lab.ui.context import AppContext

    process = None
    ctx = None
    parts: list[str] = []
    rows: list[dict] = []
    try:
        kw: dict[str, object] = {}
        if args.console == "bizhawk":
            from retro_ai_lab.emulator.bizhawk import DEFAULT_PORT, SCRIPT_PATH

            port = args.port or DEFAULT_PORT
            if args.emuhawk is None or args.rom is None:
                raise SystemExit("--emuhawk and --rom are needed for BizHawk.")
            process = launch(args.emuhawk, args.rom, port, Path(SCRIPT_PATH))
            if args.port:
                kw["port"] = port
        ctx = AppContext(data_dir=out / "data")
        ctx.connection.connect(args.console, **kw)
        training = ctx.training
        training.set_speed(Speed.FAST)
        training.start(Mode.INDEPENDENT)
        limit = time.monotonic() + args.minutes * 60
        steps = 0
        while time.monotonic() < limit:
            if training.step() is False:
                break
            steps += 1
            if steps % args.every == 0:
                text, rows = report(ctx, near, steps)
                parts.append(text)
                print(text.splitlines()[1])
        try:
            training.stop()
        except Exception:
            pass
        text, rows = report(ctx, near, steps)
        parts.append(text)
        print(text)
    finally:
        (out / "report.txt").write_text("\n\n".join(parts), encoding="utf-8")
        (out / "runs.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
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
