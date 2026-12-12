"""T-1150: a rise no sum makes is no rise of a score.

On Boss's PC (12 Dec) the runs of digits the AI took for Bomberman's score were not
its score: small counters and a row of the map side by side, read as one number
(1,121,310, then 11,121,110, 21,232,140 ...). Adding points makes a digit go down
only as it wraps past nine, and then the digit above it changes too; those runs
broke that at rise after rise. The real scores read on the PC never did.
"""

from __future__ import annotations

import pytest

from retro_ai_lab.observation.diff import ChangeTracker
from retro_ai_lab.observation.digits import NumberStats, carried
from retro_ai_lab.observation.memory import MemorySnapshot
from retro_ai_lab.understanding.variables import (
    ROUND_LEAST,
    UNCARRIED_SHARE,
    digit_candidates,
    digit_score,
)

RAM = "ram"
SIZE = 64
AT = 10  # four digits, highest first, the last a stored nought


# ------------------------------------------------------------ criterion 1


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (240, 290),  # one digit up
        (290, 340),  # a carry
        (980, 1130),  # a sum of two digits, carried twice
        (9990, 10000),  # a carry through every nine
        (0, 500),
        (1040, 2590),  # the PC's Bubble Bobble values: several digits up at once
        (420, 920),
    ],
)
def test_what_a_sum_makes(before: int, after: int) -> None:
    assert carried(before, after)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (1121310, 11121110),  # the PC's Bomberman run: 3 went to 1, the 1 above stayed
        (120, 1110),
        (1220, 2210),
    ],
)
def test_what_no_sum_makes(before: int, after: int) -> None:
    assert not carried(before, after)


def test_the_number_counts_its_rises_no_sum_makes() -> None:
    s = NumberStats()
    for value in (0, 120, 1110, 1220, 2210, 0, 50):
        s.count(value)
    assert (s.ups, s.uncarried) == (5, 2)


# ------------------------------------------------------------ criterion 2


def score_like(*, ups: int, uncarried: int) -> NumberStats:
    s = NumberStats()
    s.ups, s.round_rises, s.uncarried = ups, ups, uncarried
    s.distinct = {50 * i for i in range(20)}
    return s


def test_one_rise_in_eight_may_be_caught_mid_write() -> None:
    assert UNCARRIED_SHARE == 8
    assert digit_score(score_like(ups=UNCARRIED_SHARE, uncarried=1)) is not None
    assert digit_score(score_like(ups=UNCARRIED_SHARE - 1, uncarried=1)) is None
    assert digit_score(score_like(ups=UNCARRIED_SHARE, uncarried=2)) is None
    assert digit_score(score_like(ups=ROUND_LEAST, uncarried=0)) is not None


# ------------------------------------------------------------ criterion 3


def memory(digits: tuple[int, int, int]) -> bytes:
    ram = bytearray(SIZE)
    ram[AT - 1] = 0x40  # no digit
    ram[AT : AT + 3] = bytes(digits)
    ram[AT + 3] = 0  # always nought
    ram[AT + 4] = 0x40
    return bytes(ram)


def fed(goes: list[tuple[int, int, int]]) -> ChangeTracker:
    t = ChangeTracker()
    step = 0
    for go in range(2):
        if go:
            t.watch_digits()
            t.expect_jump()
        for digits in goes:
            for _ in range(2):  # no rise straight after another
                t.observe(MemorySnapshot(step, {RAM: memory(digits)}))
                step += 1
    return t


def test_counters_side_by_side_are_not_taken() -> None:
    # Three small counters side by side, each going up and back: read as one number
    # they rise in round sums (0, 120, 1110, 1220, 2210, 2320, 3310, 3420), never fall
    # but at the go's start, and every other rise is one no sum makes.
    rows = [(0, 0, 0), (0, 1, 2), (1, 1, 1), (1, 2, 2), (2, 2, 1), (2, 3, 2), (3, 3, 1), (3, 4, 2)]
    assert digit_candidates(fed(rows)) == ()


def test_a_score_is_still_taken() -> None:
    values = (0, 50, 120, 170, 240, 290, 340, 410)
    rows = [((v // 1000) % 10, (v // 100) % 10, (v // 10) % 10) for v in values]
    assert [c.offset for c in digit_candidates(fed(rows))] == [AT]
