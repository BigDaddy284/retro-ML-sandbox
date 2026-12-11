"""T-1147: a score held as digits keeps its seat, and is read the right way round.

On the panel of nine games (11 Dec, T-1146) the AI found Balloon Fight's real score,
held one decimal digit a byte, and gave its seat 97 seconds later to a byte whose
evidence had grown go by go (7.0 against 8.5); it took Arkanoid's score read the
wrong way round, lowest digit first. Read the wrong way round a score falls at every
carry; in Balloon Fight's memory dumps the wrong way fell twice where the right way
never did. Nothing about any game is named in the code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from retro_ai_lab.observation.diff import ChangeTracker
from retro_ai_lab.observation.digits import DigitRun, NumberStats, runs_in
from retro_ai_lab.observation.memory import MemorySnapshot
from retro_ai_lab.understanding import Encoding, Knowledge, VariableKind
from retro_ai_lab.understanding.knowledge import INPUT_LINKED, Evidence, belief_rank
from retro_ai_lab.understanding.variables import digit_candidates

RAM = "ram"
SCORE = VariableKind.SCORE
SIZE = 64
SCORE_AT = 2  # six digits, lowest first, the ones digit a stored nought


def ev(kind: str, weight: float) -> Evidence:
    return Evidence(kind, kind, weight)


# ------------------------------------------------------------ the seat


def digits_and_byte(*, byte_extra: float = 0.0) -> tuple[Knowledge, str, str]:
    """A score held as digits as the finder takes it, and a byte's score guess whose
    evidence grew go after go to outweigh it (as on the panel: 7.0 against 8.5)."""
    k = Knowledge("game")
    digits = k.propose(
        RAM,
        SCORE_AT,
        encoding=Encoding.DIGITS_LE,
        kind=SCORE,
        length=8,
        evidence=[
            ev("digits", 3.0),
            ev("mostly-up", 1.5),
            ev("in-jumps", 1.0),
            ev("round-rises", 1.0),
            ev("played", 0.5),
        ],
    )
    byte = k.propose(
        RAM,
        40,
        kind=SCORE,
        evidence=[
            ev("round-rises", 3.0),
            ev("mostly-up", 1.5),
            ev("third-value", 1.5),
            ev("same-places", 1.0),
            ev("played", 0.5),
            ev("played", 0.5),
            ev("played", 0.5 + byte_extra),
        ],
    )
    return k, digits.id, byte.id


def test_a_score_held_as_digits_is_seated_before_a_heavier_byte() -> None:
    k, digits, byte = digits_and_byte()
    assert sum(e.weight for e in k.get(byte).evidence) > sum(
        e.weight for e in k.get(digits).evidence
    )
    assert [v.id for v in sorted(k.by_kind(SCORE), key=belief_rank)] == [digits, byte]
    assert k.best(SCORE).id == digits
    assert [v.id for v in k.offered() if v.kind is SCORE] == [digits]


def test_however_much_the_byte_gathers() -> None:
    k, digits, _ = digits_and_byte(byte_extra=50.0)
    assert [v.id for v in k.offered() if v.kind is SCORE] == [digits]


def test_a_person_s_yes_still_comes_first() -> None:
    k, digits, byte = digits_and_byte()
    k.confirm(byte)
    assert [v.id for v in sorted(k.by_kind(SCORE), key=belief_rank)] == [byte, digits]


def test_a_shooter_s_digits_moved_by_the_fire_button_still_come_first() -> None:
    k, digits, byte = digits_and_byte()
    k.support(digits, ev(INPUT_LINKED, 1.0))
    assert [v.id for v in sorted(k.by_kind(SCORE), key=belief_rank)] == [digits, byte]


def test_among_byte_guesses_the_order_is_as_before() -> None:
    k = Knowledge("game")
    light = k.propose(RAM, 10, kind=SCORE, evidence=[ev("mostly-up", 1.5)])
    heavy = k.propose(RAM, 20, kind=SCORE, evidence=[ev("round-rises", 3.0)])
    linked = k.propose(
        RAM, 30, kind=SCORE, evidence=[ev("round-rises", 3.0), ev(INPUT_LINKED, 1.0)]
    )
    ranked = [v.id for v in sorted(k.by_kind(SCORE), key=belief_rank)]
    assert ranked == [heavy.id, light.id, linked.id]


def test_other_kinds_are_not_touched() -> None:
    k = Knowledge("game")
    a = k.propose(RAM, 10, kind=VariableKind.PROGRESS, evidence=[ev("x", 1.5)])
    b = k.propose(
        RAM,
        20,
        encoding=Encoding.DIGITS_BE,
        kind=VariableKind.PROGRESS,
        length=3,
        evidence=[ev("x", 1.0)],
    )
    assert [v.id for v in sorted(k.by_kind(VariableKind.PROGRESS), key=belief_rank)] == [
        a.id,
        b.id,
    ]


# ------------------------------------------------------------ the right way round


def memory(score: int) -> bytes:
    ram = bytearray(SIZE)
    ram[SCORE_AT - 1] = 0x90  # no digit before it
    for i, c in enumerate(reversed(f"{score:06d}")):
        ram[SCORE_AT + i] = int(c)
    ram[40] = 0x90
    return bytes(ram)


def tracker_fed(scores: tuple[int, ...]) -> ChangeTracker:
    """A go that moves the score's bytes, so the runs are found, then a go from the
    same start, read: every value held for two looks (no rise straight after another)."""
    t = ChangeTracker()
    step = 0
    for go in range(2):
        if go:
            t.watch_digits()
            t.expect_jump()  # the go starts again from the same spot
        for score in scores:
            for _ in range(2):
                t.observe(MemorySnapshot(step, {RAM: memory(score)}))
                step += 1
    return t


# One carry (50 and 50 is 100): read highest digit first, these bytes fall once.
CARRIED = (0, 0, 50, 100, 110, 120, 130, 140)


def test_a_score_is_read_the_way_round_it_never_fell() -> None:
    t = tracker_fed(CARRIED)
    read = {(run.start, run.high_first): s for run, s in t.digit_numbers()}
    wrong = read[(SCORE_AT, True)]
    right = read[(SCORE_AT, False)]
    assert (wrong.downs, right.downs) == (1, 0)  # the carry, read the wrong way
    found = digit_candidates(t)
    assert [(c.offset, c.encoding) for c in found] == [(SCORE_AT, Encoding.DIGITS_LE)]


@dataclass
class Numbers:
    """A stand-in tracker: the runs it reads and how each behaved."""

    numbers: list[tuple[DigitRun, NumberStats]]

    def digit_numbers(self) -> list[tuple[DigitRun, NumberStats]]:
        return self.numbers


def score_like(*, downs: int = 0, broken: int = 0, in_a_row: int = 0) -> NumberStats:
    s = NumberStats()
    s.ups, s.round_rises, s.downs, s.stray_falls, s.broken = 12, 12, downs, downs, broken
    s.rises_in_a_row = in_a_row
    s.distinct = {50 * i for i in range(20)}
    return s


HIGH = DigitRun(RAM, 10, 8, True, True, (14, 16))
LOW = DigitRun(RAM, 13, 8, False, True, (14, 16))


def test_the_wrong_way_is_not_taken_though_the_right_way_is_not_yet_a_score() -> None:
    # The right way round rose straight after a rise too often to be taken yet.
    found = digit_candidates(Numbers([(HIGH, score_like(in_a_row=7)), (LOW, score_like(downs=1))]))
    assert found == ()


def test_a_twin_that_was_no_number_says_nothing() -> None:
    found = digit_candidates(Numbers([(HIGH, score_like(broken=1)), (LOW, score_like(downs=1))]))
    assert [(c.offset, c.encoding) for c in found] == [(13, Encoding.DIGITS_LE)]


def test_where_both_fell_as_often_highest_first_is_taken_as_before() -> None:
    found = digit_candidates(Numbers([(LOW, score_like(downs=1)), (HIGH, score_like(downs=1))]))
    assert [(c.offset, c.encoding) for c in found] == [(10, Encoding.DIGITS_BE)]


def test_other_digits_beside_it_are_no_twin() -> None:
    # Steadier, and over some of the same bytes, but not the same digits: no veto.
    beside = DigitRun(RAM, 18, 4, True, False, (18, 19))
    found = digit_candidates(Numbers([(LOW, score_like(downs=1)), (beside, score_like())]))
    assert [(c.offset, c.encoding) for c in found] == [(13, Encoding.DIGITS_LE)]


def test_runs_say_which_bytes_moved() -> None:
    changes = np.zeros(16, dtype=np.int64)
    maximum = np.zeros(16, dtype=np.int64)
    minimum = np.zeros(16, dtype=np.int64)
    maximum[0] = minimum[0] = 200
    for at in (4, 5):
        changes[at], maximum[at] = 3, 9
    runs = runs_in(RAM, changes, maximum, minimum)
    assert {r.moved for r in runs} == {(4, 5)}
    high = next(r for r in runs if r.high_first)
    low = next(r for r in runs if not r.high_first)
    assert high.twin_of(low) and low.twin_of(high)
    assert not high.twin_of(high)
    assert not DigitRun(RAM, 7, 2, False, False, (7, 8)).twin_of(high)
    assert not DigitRun("other", 4, 2, False, False, (4, 5)).twin_of(high)
