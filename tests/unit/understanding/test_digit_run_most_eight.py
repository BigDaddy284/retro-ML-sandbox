"""T-1182: a run of digits is never longer than a score may be.

On Boss's PC (19 Dec, the one-hour baseline) the review of the AI's guesses failed
5,011 times in Smash T.V. and 18,642 times in Bubble Bobble with "A digits_le value
takes 1 to 8 bytes, not 9". Eight neighbouring bytes had changed and held only digits
(``MAX_DIGITS`` allows that), and the stored nought past the lowest of them (T-1146)
was taken in on top: nine bytes, which no score guess may have. The leading noughts
already stop at eight; the stored nought now does too.
"""

from __future__ import annotations

import random

from retro_ai_lab.observation.diff import ChangeTracker
from retro_ai_lab.observation.digits import MAX_DIGITS, runs_in
from retro_ai_lab.observation.memory import MemorySnapshot
from retro_ai_lab.understanding import Knowledge
from retro_ai_lab.understanding.variables import adopt_digit_scores, digit_candidates
from tests.unit.understanding.test_digit_leading_noughts import RAM, moving, stats, still


def test_eight_digits_that_moved_take_in_no_stored_nought() -> None:
    a = stats()
    still(a, 9, 0)  # a nought below the lowest digit, read lowest first
    for at in range(10, 18):
        moving(a, at)
    still(a, 18, 0)  # and one past it, read highest first
    found = runs_in(RAM, *a)
    assert {r.high_first: (r.start, r.length, r.nought) for r in found} == {
        True: (10, MAX_DIGITS, False),
        False: (10, MAX_DIGITS, False),
    }


def test_seven_that_moved_still_take_in_the_stored_nought() -> None:
    a = stats()
    for at in range(10, 17):
        moving(a, at)
    still(a, 17, 0)
    still(a, 9, 0)
    found = {r.high_first: (r.start, r.length, r.nought) for r in runs_in(RAM, *a)}
    assert found[True] == (10, MAX_DIGITS, True)
    assert found[False] == (9, MAX_DIGITS, True)


def test_a_score_of_eight_moving_digits_and_a_stored_nought_is_adopted() -> None:
    """The whole way, from snapshots to a guess: no error, and eight bytes."""
    rng = random.Random(1)
    values, score = [], 0
    for step in range(1500):
        if step and step % 300 == 0:
            score = 0  # a game over, and a new game
        elif rng.random() < 0.08:
            score += rng.choice((5, 10, 500, 1000, 10**5, 10**6, 10**7))  # every digit moves
        values.append(min(score, 10**8 - 10))
    tracker = ChangeTracker()

    def feed(part: list[int], start: int) -> None:
        for step, value in enumerate(part, start=start):
            ram = bytearray(64)
            ram[10:18] = bytes(int(c) for c in f"{value:08d}")  # ram[18] stays nought
            ram[40] = rng.randrange(256)
            tracker.observe(MemorySnapshot(step, {RAM: bytes(ram)}))

    feed(values[:200], 0)
    tracker.watch_digits()
    feed(values[200:], 200)
    candidates = digit_candidates(tracker)
    assert [(c.offset, c.length) for c in candidates] == [(10, MAX_DIGITS)]
    knowledge = Knowledge("game")
    added, _ = adopt_digit_scores(knowledge, candidates)
    assert [(v.offset, v.length) for v in added] == [(10, MAX_DIGITS)]
