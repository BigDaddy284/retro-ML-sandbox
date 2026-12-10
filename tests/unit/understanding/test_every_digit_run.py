"""T-1138: every run of digits memory holds is read, at its full length.

On Boss's PC (10 Dec) Smash T.V.'s memory held 64 to 72 runs of bytes that each hold
one decimal digit, and the tracker read the first 64 it was given, lowest addresses
first, for good. In a 30-minute run the score's run (``ram[400..407]``) was left out
and never taken for the score. In a probe's run it got in, but before its last
digit's byte counted as part of it: it was read as ``ram[400..406]``, the score over
ten, and the eight-digit run it grew into found no room.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from retro_ai_lab.observation import digits as digits_module
from retro_ai_lab.observation.diff import ChangeTracker
from retro_ai_lab.observation.digits import MOST_WATCHED, DigitRun
from retro_ai_lab.observation.memory import MemorySnapshot
from retro_ai_lab.understanding import Encoding, Knowledge, VariableKind
from retro_ai_lab.understanding.knowledge import decode
from retro_ai_lab.understanding.variables import adopt_digit_scores, digit_candidates
from tests.unit.understanding.test_digit_score import SCORE_AT, digits_of, scores

RAM = "ram"
SIZE = 2048
NO_DIGIT = 200  # a byte between two counters, so that each is a run of its own
ROWS = Path(__file__).with_name("smashtv_score_rows.txt")


def counters(step: int, rng: random.Random, pairs: int, every: int = 1) -> dict[int, int]:
    """``pairs`` two-digit counters below the score, each a run of its own, that change
    at random every ``every`` steps (and fail a score's tests: they fall to anything)."""
    out: dict[int, int] = {}
    for i in range(pairs):
        at = 4 * i
        if step % every == 0:
            out[at], out[at + 1] = rng.randrange(10), rng.randrange(10)
        out[at + 2] = NO_DIGIT
    return out


def memory(score: int, held: dict[int, int]) -> bytes:
    ram = bytearray(SIZE)
    for at, value in held.items():
        ram[at] = value
    ram[SCORE_AT - 1] = NO_DIGIT
    ram[SCORE_AT : SCORE_AT + 8] = bytes(digits_of(score))
    ram[SCORE_AT + 8] = NO_DIGIT
    return bytes(ram)


def reviewed(tracker: ChangeTracker, looks: list[bytes], every: int = 100) -> None:
    """Feed the looks, and look for runs of digits as the discovery's review does."""
    for step, data in enumerate(looks):
        tracker.observe(MemorySnapshot(step, {RAM: data}))
        if step % every == every - 1:
            tracker.watch_digits()


# ------------------------------------------------------------ criterion 1


def test_more_runs_than_the_old_most_and_the_score_is_still_read() -> None:
    pairs = 50  # 100 runs below the score, both ways round
    assert 2 * pairs > 64
    rng = random.Random(4)
    held: dict[int, int] = {}
    looks = []
    for step, score in enumerate(scores(1500)):
        held.update(counters(step, rng, pairs))
        looks.append(memory(score, held))
    t = ChangeTracker()
    reviewed(t, looks)
    read = {run for run, _ in t.digit_numbers()}
    assert DigitRun(RAM, SCORE_AT, 8, True) in read
    assert len(read) > 64
    found = digit_candidates(t)
    assert [(c.offset, c.encoding, c.length) for c in found] == [(SCORE_AT, Encoding.DIGITS_BE, 8)]


# ------------------------------------------------------------ criterion 2


def smashtv_looks() -> list[bytes]:
    """Boss's PC's dumps of Smash T.V. (10 Dec), ``ram[396..416]`` every 25 steps of
    random play, each held for the 25 steps (the score is read at every step; between
    two dumps it changed at most a few times, and the dumps show it at their ends)."""
    looks = []
    for line in ROWS.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        _step, *values = line.split()
        ram = bytearray(SIZE)
        ram[396 : 396 + len(values)] = bytes(int(v, 16) for v in values)
        looks.extend([bytes(ram)] * 25)
    return looks


def test_smash_tvs_score_is_read_at_its_full_length() -> None:
    looks = smashtv_looks()
    t = ChangeTracker()
    k = Knowledge("Smash T.V.")
    for step, data in enumerate(looks):
        t.observe(MemorySnapshot(step, {RAM: data}))
        if step % 25 == 24:  # a review after each dump, as often as the app's
            t.watch_digits()
            adopt_digit_scores(k, digit_candidates(t))
    best = k.best(VariableKind.SCORE)
    assert best is not None
    assert (best.region, best.offset, best.encoding, best.width) == (
        RAM,
        400,
        Encoding.DIGITS_BE,
        8,
    )
    # It reads what the screen showed: 47,070 at the end (the PC read it at game over).
    assert decode(looks[-1][400:408], best.encoding) == 47070
    # And at the dumps the PC read off the screen: 7,510, 16,020, 42,560.
    rows = [line.split()[0] for line in ROWS.read_text().splitlines() if line[:1].isdigit()]
    for at, screen in (("0300", 7510), ("0500", 16020), ("0900", 42560)):
        look = looks[25 * rows.index(at)]
        assert decode(look[400:408], best.encoding) == screen
    # The seven-digit run it was first read as is read no more.
    assert DigitRun(RAM, 400, 7, True) not in {run for run, _ in t.digit_numbers()}


# ------------------------------------------------------------ criterion 3


def test_a_run_no_longer_in_memory_is_read_no_more_and_one_still_there_keeps_its_numbers() -> None:
    t = ChangeTracker()
    looks = [memory(s, {0: (s // 10) % 10, 1: (s // 100) % 10}) for s in range(0, 600, 10)]
    reviewed(t, looks, every=20)
    before = dict(t.digit_numbers())
    run = DigitRun(RAM, SCORE_AT, 8, True)
    assert run in before
    assert [r for r in before if r.region == RAM and r.start <= 1 < r.start + r.length]
    samples = before[run].samples
    # Byte 1 goes above 9: the runs over it are no longer in memory.
    later = [memory(600 + 10 * i, {0: i % 10, 1: 12}) for i in range(20)]
    for step, data in enumerate(later, start=len(looks)):
        t.observe(MemorySnapshot(step, {RAM: data}))
    t.watch_digits()
    now = dict(t.digit_numbers())
    assert not [r for r in now if r.region == RAM and r.start <= 1 < r.start + r.length]
    assert now[run] is before[run] and now[run].samples == samples + len(later)


# ------------------------------------------------------------ criterion 4


def test_over_the_most_the_runs_that_changed_most_are_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(digits_module, "MOST_WATCHED", 4)
    rng = random.Random(5)
    t = ChangeTracker()
    held: dict[int, int] = {}
    looks = []
    for step in range(400):
        held.update(counters(step, rng, 2, every=7))  # at 0 and 4: change now and then
        quick = {100: rng.randrange(10), 101: rng.randrange(10), 102: NO_DIGIT}
        quick.update({104: rng.randrange(10), 105: rng.randrange(10), 106: NO_DIGIT})
        held.update(quick)  # at 100 and 104: change at every look
        looks.append(memory(0, held))
    reviewed(t, looks)
    read = [run for run, _ in t.digit_numbers()]
    assert len(read) == 4
    # Each holds one of the counters that change at every look (with the noughts round
    # it), and none the slow ones at the lowest addresses.
    quick = ({100, 101}, {104, 105})
    assert all(any(q <= set(range(r.start, r.start + r.length)) for q in quick) for r in read)
    assert all(r.start > 10 for r in read)
    assert MOST_WATCHED == 512
