"""T-1259: after a restart a guess is judged again on as much as it was made on.

The change statistics start from nothing at every connection (T-926). On the free
console shooter the score the AI was paid by had been found on 25 rises, and was judged
again on three after the game was connected anew: three values, by jumps, "unknown", and
one byte of the two it takes.
"""

from __future__ import annotations

import pytest

from retro_ai_lab.observation.diff import ChangeTracker
from retro_ai_lab.observation.memory import MemorySnapshot
from retro_ai_lab.understanding import Encoding, Evidence, Knowledge, Variable, VariableKind
from retro_ai_lab.understanding.knowledge import AI
from retro_ai_lab.understanding.variables import (
    EARLIER_AT_MOST,
    find_candidates,
    propose_candidates,
    rethink_candidates,
)

EVERY = 30  # looks between two changes
# Points in uneven sums, some of them large: 20 rises, and more values than a few.
UNEVEN = [0, 3, 15, 16, 28, 33, 45, 50, 63, 70, 72, 85, 99, 103, 115, 120, 134, 139, 151, 158, 170]


class Session:
    """One connection's statistics, of a number of two bytes that takes the values given."""

    def __init__(self) -> None:
        self.tracker = ChangeTracker()
        self._frame = 0

    def sees(self, *values: int) -> None:
        for value in values:
            for _ in range(EVERY):
                ticking = (self._frame // 4) % 256  # something else moves every look
                ram = bytes([value % 256, value // 256, 0, ticking])
                self.tracker.observe(MemorySnapshot(self._frame, {"ram": ram}))
                self._frame += 4

    def review(self, knowledge: Knowledge) -> list[str]:
        """As the discovery service does at a review. The ids rethought at the number."""
        candidates = find_candidates(self.tracker)
        propose_candidates(knowledge, candidates)
        return [v.id for v in rethink_candidates(knowledge, candidates) if v.offset == 0]


def _made(kind: VariableKind, judged: int) -> tuple[Knowledge, Variable]:
    """A guess judged on ``judged`` changes, in a session that is over."""
    knowledge = Knowledge("game")
    made = knowledge.propose(
        "ram", 0, kind=kind, evidence=[Evidence("monotonic", "Up.", 2.0)], judged=judged
    )
    knowledge.forget_judged()
    return knowledge, knowledge.get(made.id)


def test_what_it_was_judged_on_is_kept_when_a_game_connects() -> None:
    knowledge = Knowledge("game")
    a = knowledge.propose("ram", 0, kind=VariableKind.SCORE, judged=25)
    b = knowledge.propose("ram", 1, kind=VariableKind.FLAG)
    assert a.earlier == 0
    assert knowledge.forget_judged() == 1
    assert (knowledge.get(a.id).judged, knowledge.get(a.id).earlier) == (0, 25)
    assert (knowledge.get(b.id).judged, knowledge.get(b.id).earlier) == (0, 0)
    # Not judged again in the session after: it stands on what it stood on.
    version = knowledge.version
    assert knowledge.forget_judged() == 0 and knowledge.version == version
    assert knowledge.get(a.id).earlier == 25
    # Judged again there: on that.
    knowledge.update(a.id, judged=7)
    knowledge.forget_judged()
    assert (knowledge.get(a.id).judged, knowledge.get(a.id).earlier) == (0, 7)


def test_it_is_saved_and_an_older_file_has_none() -> None:
    _, made = _made(VariableKind.SCORE, 25)
    data = made.to_dict()
    assert data["earlier"] == 25 and Variable.from_dict(data) == made
    del data["earlier"]
    assert Variable.from_dict(data).earlier == 0


def test_a_score_of_two_bytes_outlives_the_restart() -> None:
    knowledge = Knowledge("game")
    points = [20 * n for n in range(26)]  # past 255, so that the upper byte moves too
    before = Session()
    before.sees(*points)
    before.review(knowledge)
    score = knowledge.at("ram", 0)
    assert score is not None
    assert (score.kind, score.encoding) == (VariableKind.SCORE, Encoding.U16LE)

    knowledge.forget_judged()
    now = Session()
    now.sees(points[0])
    for n, value in enumerate(points[1:], start=1):
        now.sees(value)
        now.review(knowledge)
        after = knowledge.get(score.id)
        assert (after.kind, after.encoding) == (score.kind, score.encoding), f"after {n} rises"


@pytest.mark.parametrize("earlier", [5, 12, EARLIER_AT_MOST - 1])
def test_it_waits_for_as_many_changes_as_it_was_made_on(earlier: int) -> None:
    knowledge, made = _made(VariableKind.SCORE, earlier)
    now = Session()
    now.sees(*(n % 3 for n in range(earlier)))  # as many values: one change short
    assert now.tracker.stats("ram", 0).changes == earlier - 1
    assert now.review(knowledge) == [] and knowledge.get(made.id) == made
    now.sees(earlier % 3)
    assert now.review(knowledge) == [made.id]
    after = knowledge.get(made.id)
    assert after.kind is not VariableKind.SCORE
    assert (after.judged, after.earlier) == (earlier, 0)


def test_it_never_waits_for_more_than_thirty() -> None:
    # T-926: judged wrongly on 60,000 changes, it is put right in the next session.
    assert EARLIER_AT_MOST == 30
    knowledge, made = _made(VariableKind.SCORE, 60_000)
    now = Session()
    now.sees(*(n % 3 for n in range(EARLIER_AT_MOST)))
    assert now.review(knowledge) == [] and knowledge.get(made.id) == made
    now.sees(EARLIER_AT_MOST % 3)
    assert now.review(knowledge) == [made.id]


def test_uneven_points_outlive_the_restart() -> None:
    knowledge = Knowledge("game")
    before = Session()
    for value in UNEVEN:
        before.sees(value)
        before.review(knowledge)
    score = knowledge.at("ram", 0)
    assert score is not None and score.kind is VariableKind.SCORE and score.judged == 16
    knowledge.forget_judged()
    now = Session()
    for value in UNEVEN:
        now.sees(value)
        now.review(knowledge)
        assert knowledge.get(score.id).kind is VariableKind.SCORE


def test_a_dropped_guess_does_not_come_back_early() -> None:
    knowledge, made = _made(VariableKind.LIVES, 8)
    dropped = knowledge.reject(made.id, by=AI)
    now = Session()
    now.sees(0, 1, 2, 3, 4)
    assert now.review(knowledge) == [] and knowledge.get(made.id) == dropped
    now.sees(5, 6, 7, 8)
    assert now.review(knowledge) == [made.id]
    assert knowledge.get(made.id).kind is VariableKind.PROGRESS


def test_a_guess_without_a_record_is_judged_at_once_as_before() -> None:
    knowledge, made = _made(VariableKind.LIVES, 0)
    now = Session()
    now.sees(0, 1, 2)
    assert now.review(knowledge) == [made.id]


def test_judged_again_it_goes_by_the_doubling_of_its_new_count() -> None:
    knowledge, made = _made(VariableKind.SCORE, 4)
    now = Session()
    now.sees(0, 1, 2, 3, 4)
    assert now.review(knowledge) == [made.id]
    assert knowledge.get(made.id).kind is VariableKind.PROGRESS
    now.sees(30, 70, 90)  # by jumps now, but seven changes: fewer than twice four
    assert now.review(knowledge) == []
    now.sees(120)
    assert now.review(knowledge) == [made.id]
    assert knowledge.get(made.id).kind is not VariableKind.PROGRESS


def test_a_score_of_one_byte_still_grows_at_once() -> None:
    # T-1163: the byte above takes what it carries, and nothing is waited for.
    knowledge, made = _made(VariableKind.SCORE, 29)
    now = Session()
    now.sees(*(40 * n for n in range(20)))
    assert now.tracker.stats("ram", 0).changes < 29
    assert now.review(knowledge) == [made.id]
    after = knowledge.get(made.id)
    assert (after.kind, after.encoding) == (VariableKind.SCORE, Encoding.U16LE)
    assert after.earlier == 0
