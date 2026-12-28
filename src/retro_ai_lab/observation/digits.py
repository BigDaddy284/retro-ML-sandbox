"""Numbers held as decimal digits, one digit a byte, found in play (T-1136).

Many games keep the score as the digits the screen shows, one byte each:
Boss's Smash T.V. holds its score in eight bytes, highest digit first (the
screen's 00047070 is 0, 0, 0, 4, 7, 0, 7, 0). Judged a byte at a time, each
digit is a small number that climbs and drops back to nought, and none of them
looks like a score; the AI took a timer, a constant and a count of shots for
the score instead, and the real one was never a guess (9 Dec, Boss's PC).

So the change tracker also looks for *runs* of neighbouring bytes that have
only ever held 0 to 9, at least two of which have changed, and from then on
reads each run as a number both ways round (highest digit first, as most games
and the screen have it, and lowest first) at every counted transition, with
the statistics a score is judged by: how often it rose and fell, by round
amounts or not, and straight after a rise or not.

A run is the bytes from the first that changed to the last, with what lies
round them taken in as a number shows on screen: one byte past the lowest digit
that has always been nought (many games show a score with a last 0 that never
changes, as Smash T.V. does), then the bytes beyond the highest digit that have
always held nought, up to eight digits in all (leading noughts; T-1149: not other
digits that never changed). Nothing
about any game is named here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from retro_ai_lab.understanding.knowledge import Encoding

DIGIT_MOST = 9  # a byte that holds one decimal digit holds 0 to 9
MAX_DIGITS = 8  # the most digits a score holds, as the knowledge has it (``knowledge.MAX_DIGITS``)
LEAST_MOVED = 2  # bytes of a run that changed: one alone is no number of digits
MOST_WATCHED = 512  # runs read at every transition, at most (T-1138: it was 64)
ROUND = 10  # points come in round sums (T-1130)
# Looks a game may take to write the points of one sum (T-1154, T-1156): on Boss's PC
# one game wrote each sum in two parts a look apart, another in three. Only the rises
# of a longer run count as straight after another.
WRITTEN_OVER = 3
# A score rises in jumps while fewer than one rise in IN_A_ROW_ONE_IN is straight after
# another (T-1156: it was one in two). A score written in parts has no rise in a longer
# run; a count of time or way gone runs on longer now and then, and a third of its
# rises in such runs gives it away (the practice racer early in its first go).
IN_A_ROW_ONE_IN = 3
TRAILING_ZEROS = 1  # always-nought bytes taken in past the lowest digit that changed


@dataclass(frozen=True, slots=True)
class DigitRun:
    """Neighbouring bytes read as one number, one decimal digit a byte."""

    region: str
    start: int
    length: int
    high_first: bool  # the lowest address holds the highest digit
    # Its lowest digit is a byte that has always held nought, taken in past the lowest
    # digit that changed: the last 0 a score shows on screen, stored (T-1146).
    nought: bool = field(default=False, compare=False)
    # The first and last byte of it that changed (T-1147): the digits it was found by.
    # Read the other way round, the same digits are its twin; None where not known.
    moved: tuple[int, int] | None = field(default=None, compare=False)

    def twin_of(self, other: DigitRun) -> bool:
        """Are ``other`` and this run the same digits read the other way round (T-1147)?"""
        if other.region != self.region or other.high_first is self.high_first:
            return False
        a = self.moved or (self.start, self.start + self.length - 1)
        b = other.moved or (other.start, other.start + other.length - 1)
        return a[0] <= b[1] and b[0] <= a[1]

    @property
    def encoding(self) -> Encoding:
        # Imported here: the understanding package imports this one's change tracker.
        from retro_ai_lab.understanding.knowledge import Encoding

        return Encoding.DIGITS_BE if self.high_first else Encoding.DIGITS_LE

    def read(self, data: bytes) -> int | None:
        """The number the run holds in ``data``; None where a byte is no digit."""
        digits = data[self.start : self.start + self.length]
        if len(digits) != self.length or max(digits) > DIGIT_MOST:
            return None
        ordered = digits if self.high_first else digits[::-1]
        value = 0
        for d in ordered:
            value = value * 10 + d
        return value


@dataclass(slots=True)
class NumberStats:
    """How a run's number behaved over the counted transitions."""

    samples: int = 0
    changes: int = 0
    ups: int = 0
    downs: int = 0
    stray_falls: int = 0  # falls to anything but nought: a score falls only to a new game's 0
    round_rises: int = 0
    # Rises of a run of more than ``WRITTEN_OVER`` rises running (T-1154, ``in_a_run``):
    # a game may write its points in two parts a look apart; a third rise in a row is
    # counting, and so was the run it ends.
    rises_in_a_row: int = 0
    # Of ``ups``, the rises over steps nobody looked at (T-1281): they tell neither that
    # it goes up in jumps nor that it goes up step after step.
    ups_unseen: int = 0
    broken: int = 0  # transitions at which a byte of the run held no digit
    # Rises no sum makes (T-1150): a digit went down and the one above it stayed.
    uncarried: int = 0
    last: int | None = None
    rose: bool = False
    running: int = 0  # looks running at which it rose, up to the last
    distinct: set[int] = field(default_factory=set)

    def count(self, value: int | None, *, unseen: bool = False) -> None:
        """Count the look at ``value``. ``unseen``: steps went by that nobody looked at
        since the look before (T-1281)."""
        self.samples += 1
        if value is None:
            self.broken += 1
            self.last, self.rose = None, False  # the next look is no rise: the run ends
            return
        if len(self.distinct) < 64:
            self.distinct.add(value)
        before, self.last = self.last, value
        rose = before is not None and value > before
        if before is not None and value != before:
            self.changes += 1
            if rose:
                self.ups += 1
                self.round_rises += (value - before) % ROUND == 0
                if unseen:  # several sums may have been added
                    self.ups_unseen += 1
                else:
                    self.rises_in_a_row += in_a_run(self.running)
                    self.uncarried += not carried(before, value)
            else:
                self.downs += 1
                self.stray_falls += value != 0
        self.rose = rose
        self.running = self.running + 1 if rose and not unseen else 0

    def move_on(self, value: int | None) -> None:
        """Take the value without counting a transition (a restore or a load)."""
        self.last, self.rose, self.running = value, False, 0
        if value is not None and len(self.distinct) < 64:
            self.distinct.add(value)


def in_a_run(running: int) -> int:
    """What a rise after ``running`` rises running adds to the rises counted as straight
    after another (T-1154): nothing while the run is a sum written in parts; at the
    rise that makes it longer than that, the whole run; one for each rise after."""
    if running < WRITTEN_OVER:
        return 0
    return WRITTEN_OVER + 1 if running == WRITTEN_OVER else 1


def carried(before: int, after: int) -> bool:
    """Could adding points to ``before`` make ``after`` (T-1150)? A sum makes a digit
    go down only as it wraps past nine, and then the digit above it takes the carry
    and changes (a nine that takes a carry wraps too, and passes it on). So every
    digit that went down has a changed one above it. Bytes that only lie side by
    side, read as one number (a row of a map, a few counters), break this often."""
    while before or after:
        low_before, low_after = before % 10, after % 10
        before, after = before // 10, after // 10
        if low_after < low_before and before % 10 == after % 10:
            return False
    return True


def runs_in(
    region: str, changes: np.ndarray, maximum: np.ndarray, minimum: np.ndarray
) -> list[DigitRun]:
    """The runs of digit bytes in one region's statistics, both ways round.

    ``changes``, ``maximum`` and ``minimum`` are the tracker's arrays for the
    region: how often each byte changed, and the most and least it has held.
    """
    digit = maximum <= DIGIT_MOST
    moved = digit & (changes > 0)
    still_zero = (changes == 0) & (maximum == 0) & (minimum == 0)
    size = len(changes)
    out: list[DigitRun] = []
    offsets = np.flatnonzero(moved).tolist()
    i = 0
    while i < len(offsets):
        first = last = offsets[i]
        count = 1
        i += 1
        # A run's bytes are all digits; those between two that changed may not have.
        while (
            i < len(offsets)
            and offsets[i] - first < MAX_DIGITS
            and all(digit[first : offsets[i] + 1])
        ):
            last = offsets[i]
            count += 1
            i += 1
        if count < LEAST_MOVED or last - first + 1 > MAX_DIGITS:
            continue
        for high_first in (True, False):
            lo, hi = first, last
            nought = False
            # Past the lowest digit: an always-nought last digit (higher addresses when
            # the highest digit comes first).
            for _ in range(TRAILING_ZEROS):
                if hi - lo + 1 >= MAX_DIGITS:
                    break  # no room: a score is at most eight digits (T-1182)
                if high_first and hi + 1 < size and still_zero[hi + 1]:
                    hi += 1
                    nought = True
                elif not high_first and lo > 0 and still_zero[lo - 1]:
                    lo -= 1
                    nought = True
            # Beyond the highest digit: the noughts in front, up to eight digits. Only
            # noughts (T-1149): a score counts up from nought, and a digit in front of
            # it that never changed and is not one belongs to something else (on Boss's
            # PC a 2 in front of Arkanoid's score read it as 2,000,160).
            while hi - lo + 1 < MAX_DIGITS:
                if high_first and lo > 0 and still_zero[lo - 1]:
                    lo -= 1
                elif not high_first and hi + 1 < size and still_zero[hi + 1]:
                    hi += 1
                else:
                    break
            out.append(DigitRun(region, lo, hi - lo + 1, high_first, nought, (first, last)))
    return out


class DigitWatch:
    """The runs of digits the tracker reads at every transition."""

    def __init__(self) -> None:
        self._runs: dict[DigitRun, NumberStats] = {}

    def __len__(self) -> int:
        return len(self._runs)

    def clear(self) -> None:
        self._runs.clear()

    def watch(
        self,
        runs: list[DigitRun],
        regions: Mapping[str, bytes] | None = None,
        moved: Mapping[DigitRun, int] | None = None,
    ) -> None:
        """Read exactly these runs from now on: the runs memory holds now (T-1138).

        A run read before and still there keeps its statistics; one no longer there
        (a byte of it went above 9, or it grew into a longer run) is read no more; a
        new one is read from the value it holds in ``regions``. Where there are more
        than ``MOST_WATCHED``, the runs whose bytes changed most (``moved``) are read.

        Before T-1138 the first 64 runs given were read for good: on Boss's Smash
        T.V. memory held 64 to 72, those at the lowest addresses came first, and the
        score's run was left out; where it got in, it got in before its last digit's
        byte counted, and was read as the score over ten.
        """
        chosen = list(dict.fromkeys(runs))
        if len(chosen) > MOST_WATCHED:
            weight = moved or {}
            chosen = sorted(chosen, key=lambda r: -weight.get(r, 0))[:MOST_WATCHED]
        kept: dict[DigitRun, NumberStats] = {}
        for run in chosen:
            stats = self._runs.get(run)
            if stats is None:
                stats = NumberStats()
                data = None if regions is None else regions.get(run.region)
                if data is not None:
                    stats.move_on(run.read(data))
            kept[run] = stats
        self._runs = kept

    def count(self, regions: Mapping[str, bytes], *, unseen: bool = False) -> None:
        for run, stats in self._runs.items():
            data = regions.get(run.region)
            stats.count(None if data is None else run.read(data), unseen=unseen)

    def move_on(self, regions: Mapping[str, bytes]) -> None:
        for run, stats in self._runs.items():
            data = regions.get(run.region)
            stats.move_on(None if data is None else run.read(data))

    def items(self) -> list[tuple[DigitRun, NumberStats]]:
        return list(self._runs.items())


__all__ = [
    "DIGIT_MOST",
    "IN_A_ROW_ONE_IN",
    "LEAST_MOVED",
    "MOST_WATCHED",
    "TRAILING_ZEROS",
    "WRITTEN_OVER",
    "DigitRun",
    "DigitWatch",
    "NumberStats",
    "carried",
    "in_a_run",
    "runs_in",
]
