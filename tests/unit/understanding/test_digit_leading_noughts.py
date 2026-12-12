"""T-1149: in front of a score's highest digit, only noughts are taken in.

On the panel on T-1147 (11 Dec) the AI took Arkanoid's score highest digit first,
the right way round, but over ram[878..885]: the bytes in front of the score hold
0, 2, 0, 0 and never change, and T-1136 took in every byte in front that had always
held one digit, so the score read 2,000,160 where the screen showed 160. A score
counts up from nought: what lies in front of it, never changing and not a nought,
belongs to something else.
"""

from __future__ import annotations

import numpy as np
import pytest

from retro_ai_lab.observation.diff import ChangeTracker
from retro_ai_lab.observation.digits import MAX_DIGITS, DigitRun, runs_in
from retro_ai_lab.observation.memory import MemorySnapshot
from retro_ai_lab.understanding import Encoding
from retro_ai_lab.understanding.variables import digit_candidates

RAM = "ram"
SIZE = 64
SCORE_AT = 20  # six digits, highest first, the last a stored nought: 20..25


def stats(size: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    changes = np.zeros(size, dtype=np.int64)
    maximum = np.full(size, 200, dtype=np.int64)  # no digit
    minimum = np.full(size, 200, dtype=np.int64)
    return changes, maximum, minimum


def still(arrays: tuple[np.ndarray, np.ndarray, np.ndarray], at: int, value: int) -> None:
    changes, maximum, minimum = arrays
    changes[at], maximum[at], minimum[at] = 0, value, value


def moving(arrays: tuple[np.ndarray, np.ndarray, np.ndarray], at: int) -> None:
    changes, maximum, minimum = arrays
    changes[at], maximum[at], minimum[at] = 5, 9, 0


def runs(arrays: tuple[np.ndarray, np.ndarray, np.ndarray]) -> dict[bool, tuple[int, int]]:
    return {r.high_first: (r.start, r.length) for r in runs_in(RAM, *arrays)}


# ------------------------------------------------------------ criterion 1


@pytest.mark.parametrize("front", [1, 2, 9])
def test_a_still_digit_in_front_is_not_taken_in_highest_first(front: int) -> None:
    a = stats()
    for at in (10, 11):
        still(a, at, 0)  # leading noughts
    still(a, 9, front)  # and in front of them, a digit that never changed
    moving(a, 12)
    moving(a, 13)
    still(a, 14, 0)  # the stored nought
    assert runs(a)[True] == (10, 5)


@pytest.mark.parametrize("front", [1, 2, 9])
def test_a_still_digit_in_front_is_not_taken_in_lowest_first(front: int) -> None:
    a = stats()
    still(a, 9, 0)  # the stored nought, lowest first
    moving(a, 10)
    moving(a, 11)
    for at in (12, 13):
        still(a, at, 0)
    still(a, 14, front)
    assert runs(a)[False] == (9, 5)


def test_noughts_in_front_are_taken_in_up_to_eight_digits() -> None:
    a = stats()
    for at in range(0, 12):
        still(a, at, 0)
    moving(a, 12)
    moving(a, 13)
    still(a, 14, 0)
    assert runs(a)[True] == (15 - MAX_DIGITS, MAX_DIGITS)


# ------------------------------------------------------------ criterion 2


def memory(score: int) -> bytes:
    ram = bytearray(SIZE)
    ram[SCORE_AT - 3] = 0x40  # no digit
    ram[SCORE_AT - 2] = 0
    ram[SCORE_AT - 1] = 2  # a 2 that never changes, as in front of Arkanoid's score
    for i, c in enumerate(f"{score:06d}"):
        ram[SCORE_AT + i] = int(c)
    ram[SCORE_AT + 6] = 0x40
    return bytes(ram)


def test_through_the_tracker_the_score_reads_as_the_screen_shows() -> None:
    t = ChangeTracker()
    step = 0
    scores = (0, 0, 50, 50, 120, 120, 200, 200, 270, 270, 350, 350, 410, 410, 500)
    for go in range(2):
        if go:
            t.watch_digits()
            t.expect_jump()
        for score in scores:
            t.observe(MemorySnapshot(step, {RAM: memory(score)}))
            step += 1
    found = digit_candidates(t)
    assert [(c.offset, c.length, c.encoding) for c in found] == [(SCORE_AT, 6, Encoding.DIGITS_BE)]
    run = DigitRun(RAM, SCORE_AT, 6, True)
    assert run.read(memory(160)) == 160
