"""T-1131: a guess whose bytes stop counting together, or start to, is thought again.

The AI's own guesses are thought again at every review (T-916, T-917), but only
against a verdict at the same address and the same width. A two-byte guess whose
bytes stopped counting together kept a stale "only goes up" and its seat; a one-byte
score never became the two-byte number it grows into.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import pytest

from retro_ai_lab.observation import ChangeTracker, MemorySnapshot
from retro_ai_lab.understanding import (
    Candidate,
    Encoding,
    Evidence,
    Knowledge,
    VariableKind,
    find_candidates,
    propose_candidates,
    rethink_candidates,
)
from retro_ai_lab.understanding.knowledge import INPUT_LINKED
from retro_ai_lab.understanding.variables import ROUND_RISES

PLAYED = Evidence("played", "Moved while the AI played.", 0.5)
UP = (Evidence("monotonic", "Only ever goes up.", 2.0), Evidence("irregular", "By bits.", 1.0))
PAIR = Evidence("16-bit", "Two bytes count together as one number.", 1.0)
SWINGS = (Evidence("changes", "Changes sometimes, in no clear pattern yet.", 1.0),)


def single(
    offset: int, kind: VariableKind, evidence: tuple[Evidence, ...], changes: int
) -> Candidate:
    return Candidate("ram", offset, Encoding.U8, kind, evidence, changes)


def pair(
    offset: int, kind: VariableKind, evidence: tuple[Evidence, ...], changes: int
) -> Candidate:
    return Candidate("ram", offset, Encoding.U16LE, kind, evidence, changes)


def stale_pair(k: Knowledge, offset: int = 4, judged: int = 20) -> str:
    v = k.propose(
        "ram",
        offset,
        encoding=Encoding.U16LE,
        kind=VariableKind.SCORE,
        evidence=(*UP, PAIR, PLAYED, Evidence(INPUT_LINKED, "Moves with b.", 1.0)),
        judged=judged,
    )
    return v.id


# ------------------------------------------------------------ criterion 1


def test_a_pair_whose_low_byte_is_judged_alone_takes_the_one_byte_verdict() -> None:
    k = Knowledge("g")
    var_id = stale_pair(k)
    assert rethink_candidates(k, (single(4, VariableKind.UNKNOWN, SWINGS, 39),)) == ()
    assert k.get(var_id).encoding is Encoding.U16LE  # not before its changes have doubled
    (changed,) = rethink_candidates(k, (single(4, VariableKind.UNKNOWN, SWINGS, 40),))
    assert changed.id == var_id and changed.encoding is Encoding.U8 and changed.width == 1
    assert changed.kind is VariableKind.UNKNOWN and changed.judged == 40
    assert [e.kind for e in changed.evidence] == ["changes", "played", INPUT_LINKED]
    assert k.at("ram", 4) == changed


def test_the_same_width_is_rethought_as_before() -> None:
    k = Knowledge("g")
    var_id = stale_pair(k)
    (changed,) = rethink_candidates(k, (pair(4, VariableKind.UNKNOWN, (*SWINGS, PAIR), 40),))
    assert changed.id == var_id and changed.encoding is Encoding.U16LE
    assert changed.kind is VariableKind.UNKNOWN


# ------------------------------------------------------------ criterion 2


ROUND = (
    Evidence(ROUND_RISES, "Goes up only by round amounts.", 3.0),
    Evidence("mostly-up", "Goes up, and falls only now and then.", 1.5),
)
PROGRESS = (
    Evidence("rare", "Hardly ever changes.", 0.5),
    Evidence("few-values", "Only 3 different values seen.", 1.0),
    Evidence("mostly-up", "Nearly always goes up.", 1.0),
)


def test_a_one_byte_score_judged_as_a_pairs_low_byte_grows() -> None:
    """The later task this test waited for (T-1163): the score byte alone paid every
    rise but a roll-over and none after it. The guess grows, the AI's guess on the byte
    above gives way, and the event detector keeps the watch (the tests of T-1163)."""
    k = Knowledge("g")
    low = k.propose("ram", 6, kind=VariableKind.SCORE, evidence=(*ROUND, PLAYED), judged=10)
    k.propose("ram", 7, kind=VariableKind.PROGRESS, evidence=PROGRESS, judged=3)
    (changed,) = rethink_candidates(k, (pair(6, VariableKind.SCORE, (*ROUND, PAIR), 99),))
    assert changed.id == low.id and changed.encoding is Encoding.U16LE
    assert k.at("ram", 7) is None


def test_a_one_byte_guess_that_is_no_score_does_not_grow() -> None:
    k = Knowledge("g")
    low = k.propose("ram", 6, kind=VariableKind.PROGRESS, evidence=PROGRESS, judged=3)
    assert rethink_candidates(k, (pair(6, VariableKind.SCORE, (*ROUND, PAIR), 99),)) == ()
    assert k.get(low.id) == low


# ------------------------------------------------------------ criterion 3


@pytest.mark.parametrize("how", ["confirmed", "named", "told", "restarts", "input-linked position"])
def test_a_persons_guess_keeps_its_width(how: str) -> None:
    k = Knowledge("g")
    kind = VariableKind.POSITION if how == "input-linked position" else VariableKind.SCORE
    evidence: tuple[Evidence, ...] = (*UP, PAIR)
    if how in ("told", "restarts"):
        evidence = (*evidence, Evidence(how, "Placed so.", 0.0))
    if how == "input-linked position":
        evidence = (*evidence, Evidence(INPUT_LINKED, "Moves with the stick.", 1.0))
    v = k.propose(
        "ram",
        4,
        encoding=Encoding.U16LE,
        kind=kind,
        evidence=evidence,
        name="Points" if how == "named" else "",
        judged=5,
    )
    if how == "confirmed":
        k.confirm(v.id)
    before = k.get(v.id)
    assert rethink_candidates(k, (single(4, VariableKind.UNKNOWN, SWINGS, 99),)) == ()
    assert k.get(v.id) == before


def test_a_sized_guess_keeps_its_width() -> None:
    k = Knowledge("g")
    v = k.propose("ram", 4, encoding=Encoding.BCD_BE, kind=VariableKind.SCORE, length=3, judged=1)
    assert rethink_candidates(k, (single(4, VariableKind.UNKNOWN, SWINGS, 99),)) == ()
    assert rethink_candidates(k, (pair(4, VariableKind.SCORE, (*ROUND, PAIR), 99),)) == ()
    assert k.get(v.id).encoding is Encoding.BCD_BE


# ------------------------------------------------------------ criterion 4


def track(rows: Iterable[Sequence[int]], t: ChangeTracker | None = None) -> ChangeTracker:
    t = t or ChangeTracker()
    start = t.observed
    for i, row in enumerate(rows):
        t.observe(MemorySnapshot(start + i, {"ram": bytes([*row, 0, 0, 0])}))
    return t


def review(t: ChangeTracker, k: Knowledge) -> None:
    """What a review does with the guesses (T-916): propose, then think again."""
    candidates = find_candidates(t)
    propose_candidates(k, candidates)
    rethink_candidates(k, candidates)


def test_through_the_tracker_a_number_that_stops_counting_together_is_thought_again() -> None:
    # Bytes 0-1: a number rising by 3 to 9 a step for 300 steps, rolling its low byte over;
    # byte 2: points, 20 at a time, now and then, set back at every game over.
    rows: list[list[int]] = []
    s = 0
    for i in range(300):
        s += 3 + i % 7
        points = (i // 20 % 4) * 20
        rows.append([s & 0xFF, (s >> 8) & 0xFF, points])
    t = track(rows)
    k = Knowledge("g")
    review(t, k)
    stale = k.at("ram", 0)
    assert stale is not None and stale.encoding is Encoding.U16LE
    assert stale.kind is VariableKind.SCORE
    round_one = k.at("ram", 2)
    assert round_one is not None and round_one.kind is VariableKind.SCORE
    # What other findings attach put the stale one first, as on the real game. (There
    # it was an input link; a score guess a button moves is now seated last, T-1135, so
    # the extra weight here is of another finding, by Boss's word, 10 Dec.)
    k.support(stale.id, PLAYED, Evidence("test", "Planted.", 1.0))
    assert k.best(VariableKind.SCORE) == k.get(stale.id)
    # Then the low byte goes both ways, as much as before and more, the high byte by itself.
    swings = []
    low = 128
    for i in range(2400):
        if i % 4 == 0:  # now and then, up or down by a jump
            low = (low + (37 if i % 8 else -53)) % 200 + 20
        points = (i // 20 % 4) * 20
        swings.append([low, (i // 97) & 0xFF, points])
    track(swings, t)
    review(t, k)
    now = k.get(stale.id)
    assert now.encoding is Encoding.U8 and now.kind is not VariableKind.SCORE
    best = k.best(VariableKind.SCORE)
    assert best is not None and best.offset == 2


# ------------------------------------------------- only where points are in it


def test_a_pair_that_is_no_score_keeps_its_width_when_its_low_byte_is_judged_alone() -> None:
    """A position's page byte stops carrying whenever the player walks back."""
    k = Knowledge("g")
    v = k.propose(
        "ram", 2, encoding=Encoding.U16LE, kind=VariableKind.POSITION, evidence=(PAIR,), judged=5
    )
    moves = (Evidence("mover", "Moves in small steps, often.", 1.5),)
    assert rethink_candidates(k, (single(2, VariableKind.POSITION, moves, 99),)) == ()
    assert k.get(v.id).encoding is Encoding.U16LE
