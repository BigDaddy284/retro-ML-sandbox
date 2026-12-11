"""T-1146: a score held as digits is taken after a few values where every rise is round.

On 11 Dec Boss's PC found the score of Arkanoid, Balloon Fight and Bubble Bobble in
memory: one digit a byte, the nought the screen always shows last stored as a 0 byte
(Balloon Fight's lowest digit first). The goes start from the same spot, so the score
passes the same few values go after go; T-1136 asked for 16, and where the AI scored
seldom the score was never taken. A run whose lowest digit is that stored nought, and
whose every rise was round, is now taken at five values. The first version asked only
that every rise be round, and on the practice platformer took bytes side by side that
happen to hold digits (its score's high byte, two flags and a progress byte) for the
score: their lowest byte changes, and is no stored nought.
"""

from __future__ import annotations

import numpy as np
import pytest

from retro_ai_lab.observation.diff import ChangeTracker
from retro_ai_lab.observation.digits import NumberStats, runs_in
from retro_ai_lab.observation.memory import MemorySnapshot
from retro_ai_lab.understanding import Encoding, VariableKind
from retro_ai_lab.understanding.variables import (
    DIGIT_VALUES,
    ROUND_LEAST,
    ROUND_VALUES,
    digit_candidates,
    digit_score,
)

RAM = "ram"
SIZE = 64
SCORE_AT = 2  # six digits, lowest first, the ones digit always nought (as Balloon Fight's)


def stats(values: int, *, ups: int = 12, round_rises: int | None = None) -> NumberStats:
    s = NumberStats()
    s.ups = ups
    s.round_rises = ups if round_rises is None else round_rises
    s.distinct = {500 * i for i in range(values)}
    return s


# ------------------------------------------------------------ criterion 1


def test_every_rise_round_over_a_stored_nought_is_a_score_at_round_values() -> None:
    assert ROUND_VALUES < DIGIT_VALUES
    assert digit_score(stats(ROUND_VALUES), nought=True) is not None
    assert digit_score(stats(ROUND_VALUES - 1), nought=True) is None
    # The other asks stand: too few rises is no score however round.
    assert digit_score(stats(ROUND_VALUES, ups=ROUND_LEAST - 1), nought=True) is None


@pytest.mark.parametrize("values", [ROUND_VALUES, DIGIT_VALUES - 1])
def test_without_a_stored_nought_it_still_needs_digit_values(values: int) -> None:
    assert digit_score(stats(values)) is None
    assert digit_score(stats(DIGIT_VALUES)) is not None


def test_a_run_says_whether_its_lowest_digit_is_a_stored_nought() -> None:
    changes = np.zeros(16, dtype=np.int64)
    maximum = np.full(16, 200, dtype=np.int64)
    minimum = np.full(16, 200, dtype=np.int64)
    for at in (4, 5):  # two digits that changed
        changes[at], maximum[at], minimum[at] = 3, 9, 0
    changes[6], maximum[6], minimum[6] = 0, 0, 0  # after them, always nought
    changes[3], maximum[3], minimum[3] = 0, 2, 2  # before them, always 2
    runs = {
        (r.start, r.length, r.high_first): r.nought for r in runs_in(RAM, changes, maximum, minimum)
    }
    # Read lowest digit first, the nought is past its highest digit: a leading nought.
    assert runs == {(3, 4, True): True, (4, 3, False): False}


# ------------------------------------------------------------ criterion 2


@pytest.mark.parametrize("values", [ROUND_VALUES, DIGIT_VALUES - 1])
def test_one_rise_not_round_still_needs_digit_values(values: int) -> None:
    assert digit_score(stats(values, round_rises=11), nought=True) is None
    assert digit_score(stats(DIGIT_VALUES, round_rises=11), nought=True) is not None


# ------------------------------------------------------------ criterion 3


def memory(score: int) -> bytes:
    ram = bytearray(SIZE)
    for i, c in enumerate(reversed(f"{score:06d}")):
        ram[SCORE_AT + i] = int(c)
    ram[40] = 0x90  # what lies beside it, no digit
    ram[41] = 0x1E
    return bytes(ram)


def test_goes_from_the_same_spot_through_five_values_are_enough() -> None:
    t = ChangeTracker()
    step = 0
    for go in range(4):
        if go:
            t.expect_jump()  # the go starts again from the same spot
        for score in (0, 0, 500, 500, 1000, 1500, 1500, 2000, 2000):
            t.observe(MemorySnapshot(step, {RAM: memory(score)}))
            step += 1
        if go == 0:
            t.watch_digits()
    found = digit_candidates(t)
    # Its tens never moved either (every sum is hundreds): one always-nought byte is
    # taken in past the lowest digit that changed (T-1136), so it reads over ten.
    assert [(c.offset, c.encoding) for c in found] == [(SCORE_AT + 1, Encoding.DIGITS_LE)]
    (c,) = found
    assert c.kind is VariableKind.SCORE


def test_with_four_values_it_waits() -> None:
    t = ChangeTracker()
    step = 0
    for go in range(6):
        if go:
            t.expect_jump()
        for score in (0, 0, 500, 1000, 1000, 1500):
            t.observe(MemorySnapshot(step, {RAM: memory(score)}))
            step += 1
        if go == 0:
            t.watch_digits()
    assert digit_candidates(t) == ()
