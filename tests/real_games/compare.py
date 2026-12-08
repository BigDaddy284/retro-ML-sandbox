"""The compare (T-1132): whether two builds differ by more than the bench's own spread.

``python -m tests.real_games.compare --before DIR --after DIR`` reads the files the
real-game bench writes with ``--json`` (one a run, a directory of them a build) and
says, for each measure, what each build came to, the change, a 90% range for the
change and a verdict.

Why it exists: the same code on the same seed plays the same, but any change to
the AI sends the goes otherwise from early on, so one seed's two runs are two draws,
not a pair, and the spread from seed to seed is as large as the changes being
judged (T-1131). Adding up a handful of seeds by eye cannot tell a real change from
luck; this says how sure the seeds can be.

How: each measure is a ratio of sums over a build's runs (all the points over all
the lives lost, and so on), so a run that lost one life does not weigh as much as
one that lost twelve. The range comes from drawing the runs again, with repeats,
``RESAMPLES`` times with a fixed dice, so the same files always say the same: the
middle 90% of the changes so drawn. Where both builds ran the same seeds, a seed's
two runs are drawn together; otherwise each build is drawn on its own. "Better" is
a range wholly above no change, "worse" one wholly below; anything else is "can't
tell".

The measures are the ones the same code, run on 24 seeds and split in two, did not
call better or worse more often than the range allows (T-1132). Points a life over
the last third, and points a game, are not among them: the goes win back lives
lost and so rarely end the game that most runs lose no life and end no game in
their last third. The points the kept play scored over its frames is the headline.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from retro_ai_lab.core import ConfigurationError
from tests.real_games.bench import REPORT_KIND

PROG = "python -m tests.real_games.compare"
RESAMPLES = 2000
DICE = 1132  # the fixed dice of the resampling
SHARE = 0.95  # of the resampled changes the range holds (at 0.90 the same code was called
# better or worse in 5 to 10 of 40 splits of 24 seeds, T-1132)
FIELDS = ("goes", "points", "lost", "frames", "games")


@dataclass(frozen=True, slots=True)
class Tally:
    """What a stretch of play came to, as a report file has it."""

    goes: int = 0
    points: int = 0
    lost: int = 0
    frames: int = 0
    games: int = 0

    def __add__(self, other: Tally) -> Tally:
        return Tally(*(getattr(self, f) + getattr(other, f) for f in FIELDS))


@dataclass(frozen=True, slots=True)
class Run:
    """One run of the bench, read from its file."""

    source: str
    game: str
    minutes: float
    seed: int
    thirds: tuple[Tally, Tally, Tally]
    ai: Tally
    random: Tally

    @property
    def whole(self) -> Tally:
        return self.thirds[0] + self.thirds[1] + self.thirds[2]

    @property
    def last(self) -> Tally:
        return self.thirds[2]


@dataclass(frozen=True, slots=True)
class Measure:
    name: str
    part: Callable[[Run], Tally]
    top: str  # a field of Tally
    bottom: str
    scale: float = 1.0

    def of(self, runs: Sequence[Run]) -> float | None:
        """The ratio of sums over ``runs``; None where the bottom sums to nought."""
        top = sum(getattr(self.part(r), self.top) for r in runs)
        bottom = sum(getattr(self.part(r), self.bottom) for r in runs)
        return None if bottom == 0 else self.scale * top / bottom


MEASURES = (
    Measure("points per 1000 frames, whole run", lambda r: r.whole, "points", "frames", 1000.0),
    Measure("points per 1000 frames, last third", lambda r: r.last, "points", "frames", 1000.0),
    Measure("points a life, whole run", lambda r: r.whole, "points", "lost"),
    Measure("its best move: points a life", lambda r: r.ai, "points", "lost"),
    Measure("random buttons: points a life", lambda r: r.random, "points", "lost"),
)
HEADLINE = MEASURES[0]


def _tally(data: Any) -> Tally:
    if not isinstance(data, dict):
        raise TypeError
    values = [data[f] for f in FIELDS]
    if not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in values):
        raise TypeError
    return Tally(*values)


def read_run(path: Path) -> Run:
    """One report file; anything that is not one is said plainly."""
    not_one = f"{path} is not a real-game bench report (python -m tests.real_games.bench --json)."
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigurationError(f"There is no file {path}.") from exc
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConfigurationError(not_one) from exc
    try:
        if data["bench"] != REPORT_KIND or len(data["thirds"]) != 3:
            raise TypeError
        seed, minutes, game = data["seed"], data["minutes"], data["game"]
        if not isinstance(seed, int) or not isinstance(game, str):
            raise TypeError
        if not isinstance(minutes, (int, float)) or isinstance(minutes, bool):
            raise TypeError
        a, b, c = (_tally(t) for t in data["thirds"])
        return Run(
            str(path),
            game,
            float(minutes),
            seed,
            (a, b, c),
            _tally(data["ai"]),
            _tally(data["random"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigurationError(not_one) from exc


def read_set(paths: Sequence[Path], name: str) -> tuple[Run, ...]:
    """A build's runs: every ``.json`` file of a directory, or the files named."""
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            found = sorted(path.glob("*.json"))
            if not found:
                raise ConfigurationError(f"There are no bench reports (.json) in {path}.")
            files.extend(found)
        else:
            files.append(path)
    if not files:
        raise ConfigurationError(f"The {name} build has no bench reports.")
    runs = tuple(read_run(f) for f in files)
    seen: dict[int, Run] = {}
    for run in runs:
        if run.seed in seen:
            raise ConfigurationError(
                f"{seen[run.seed].source} and {run.source} are both seed {run.seed} "
                f"of the {name} build: a seed is run once a build."
            )
        seen[run.seed] = run
    return tuple(sorted(runs, key=lambda r: r.seed))


def check_alike(before: Sequence[Run], after: Sequence[Run]) -> None:
    kinds = {(r.game, r.minutes) for r in (*before, *after)}
    if len(kinds) > 1:
        said = ", ".join(f"{g} for {m:g} minutes" for g, m in sorted(kinds))
        raise ConfigurationError(
            f"The runs are of different games or lengths ({said}): compare like with like."
        )


@dataclass(frozen=True, slots=True)
class Compared:
    measure: Measure
    before: float | None
    after: float | None
    change: float | None  # after / before - 1
    low: float | None  # the range of the change
    high: float | None

    @property
    def verdict(self) -> str:
        if self.change is None or self.low is None or self.high is None:
            return "no verdict"
        if self.low > 0:
            return "better"
        if self.high < 0:
            return "worse"
        return "can't tell"


def _change(measure: Measure, before: Sequence[Run], after: Sequence[Run]) -> float | None:
    b, a = measure.of(before), measure.of(after)
    if b is None or a is None or b == 0:
        return None
    return a / b - 1


def paired(before: Sequence[Run], after: Sequence[Run]) -> bool:
    """Both builds ran the same seeds: a seed's two runs are drawn together."""
    return {r.seed for r in before} == {r.seed for r in after}


def draws(
    before: Sequence[Run], after: Sequence[Run], times: int = RESAMPLES, dice: int = DICE
) -> list[tuple[tuple[Run, ...], tuple[Run, ...]]]:
    """The builds' runs drawn again with repeats, ``times`` over, the same every time."""
    pick = random.Random(dice)
    together = paired(before, after)
    by_seed = {r.seed: r for r in after}
    out = []
    for _ in range(times):
        b = tuple(pick.choice(before) for _ in before)
        if together:
            a = tuple(by_seed[r.seed] for r in b)
        else:
            a = tuple(pick.choice(after) for _ in after)
        out.append((b, a))
    return out


def compare(
    before: Sequence[Run], after: Sequence[Run], *, times: int = RESAMPLES, dice: int = DICE
) -> tuple[Compared, ...]:
    if not before or not after:
        raise ConfigurationError("Each build needs one run at least.")
    drawn = draws(before, after, times, dice)
    out = []
    for measure in MEASURES:
        change = _change(measure, before, after)
        low = high = None
        if change is not None:
            changes = sorted(c for c in (_change(measure, b, a) for b, a in drawn) if c is not None)
            if changes:
                tail = (1 - SHARE) / 2
                low = changes[int(tail * (len(changes) - 1))]
                high = changes[round((1 - tail) * (len(changes) - 1))]
        out.append(Compared(measure, measure.of(before), measure.of(after), change, low, high))
    return tuple(out)


def seed_words(runs: Sequence[Run]) -> str:
    """``seeds 0 to 11, 14``: the seeds of a build, runs of them joined."""
    seeds = sorted(r.seed for r in runs)
    parts: list[str] = []
    start = prev = seeds[0]
    for s in [*seeds[1:], None]:
        if s is not None and s == prev + 1:
            prev = s
            continue
        parts.append(str(start) if start == prev else f"{start} to {prev}")
        if s is not None:
            start = prev = s
    return ("seed " if len(seeds) == 1 else "seeds ") + ", ".join(parts)


def _number(x: float | None) -> str:
    return "none" if x is None else f"{x:.1f}"


def _share(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:+.1f}%"


def text(before: Sequence[Run], after: Sequence[Run], results: Sequence[Compared]) -> str:
    how = "a seed's two runs drawn together" if paired(before, after) else "each build drawn alone"
    lines = [
        f"{before[0].game}, {before[0].minutes:g} minutes of the console's clock.",
        f"Before: {len(before)} runs ({seed_words(before)}). "
        f"After: {len(after)} runs ({seed_words(after)}).",
        f"The {SHARE:.0%} range is from {RESAMPLES} draws of the runs, {how}.",
        "",
        f"{'measure':<36} {'before':>9} {'after':>9} {'change':>8}   {'range':<20} verdict",
    ]
    for r in results:
        span = "-" if r.low is None or r.high is None else f"{_share(r.low)} to {_share(r.high)}"
        verdict = r.verdict
        if r.change is None:
            verdict = "no verdict: nought to divide by"
        lines.append(
            f"{r.measure.name:<36} {_number(r.before):>9} {_number(r.after):>9} "
            f"{_share(r.change):>8}   {span:<20} {verdict}"
        )
    head = next(r for r in results if r.measure is HEADLINE)
    lines.append("")
    if head.low is None or head.high is None:
        lines.append(f"These runs cannot say how big a change they could tell in {HEADLINE.name}.")
    elif head.low == head.high == 0:
        lines.append("The two builds played the same, run for run.")
    else:
        half = (head.high - head.low) / 2
        lines.append(
            f"These runs could tell a change of about {100 * half:.0f}% either way in "
            f"{HEADLINE.name}; a smaller one is within their spread."
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="Say whether two builds differ on the real-game bench by more than its spread.",
    )
    parser.add_argument(
        "--before", nargs="+", type=Path, required=True, help="report files or directories"
    )
    parser.add_argument(
        "--after", nargs="+", type=Path, required=True, help="report files or directories"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        before = read_set(args.before, "before")
        after = read_set(args.after, "after")
        check_alike(before, after)
        results = compare(before, after)
    except ConfigurationError as exc:
        print(exc, file=sys.stderr)
        return 2
    print(text(before, after, results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
