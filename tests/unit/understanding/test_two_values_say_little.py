"""T-1258: two values seen this session don't make a flag of what was more before.

On Boss's PC the AI had counted lives on the real count for hours, and the game had
said six times of six that it was right. The next session counts every byte's changes
from nothing (T-926), so at the first life lost there the count had shown two values,
4 and 3. "Only ever two different values" is a flag, and the count became one: the AI
went on counting lives on something else.
"""

from __future__ import annotations

import pytest

from retro_ai_lab.observation.diff import ChangeTracker
from retro_ai_lab.observation.memory import MemorySnapshot
from retro_ai_lab.understanding import Evidence, Knowledge, Variable, VariableKind
from retro_ai_lab.understanding.knowledge import AI, COUNTED_ON, LOST_CONTROL
from retro_ai_lab.understanding.variables import (
    find_candidates,
    propose_candidates,
    rethink_candidates,
)

EVERY = 30  # looks between two changes: seldom, as a flag or a life count changes
NOT_FLAGS = (
    VariableKind.LIVES,
    VariableKind.HEALTH,
    VariableKind.SCORE,
    VariableKind.PROGRESS,
    VariableKind.SPEED,
    VariableKind.POSITION,
    VariableKind.COUNTER,
)


class Session:
    """One connection's statistics, of a byte that takes the values it is given."""

    def __init__(self) -> None:
        self.tracker = ChangeTracker()
        self._frame = 0

    def sees(self, *values: int) -> None:
        for value in values:
            for _ in range(EVERY):
                ticking = (self._frame // 4) % 256  # something else moves every look
                ram = bytes([value, ticking, 0, 0])
                self.tracker.observe(MemorySnapshot(self._frame, {"ram": ram}))
                self._frame += 4

    def review(self, knowledge: Knowledge) -> tuple[Variable, ...]:
        """As the discovery service does at a review."""
        candidates = find_candidates(self.tracker)
        propose_candidates(knowledge, candidates)
        return rethink_candidates(knowledge, candidates)


def _guess(kind: VariableKind) -> tuple[Knowledge, Variable]:
    """A guess of the AI's own from an earlier session."""
    knowledge = Knowledge("game")
    made = knowledge.propose(
        "ram",
        0,
        kind=kind,
        evidence=[
            Evidence("few-values", "Only 5 different values seen.", 1.0),
            Evidence(LOST_CONTROL, "Fell as the controls went.", 0.0),
        ],
    )
    return knowledge, made


def test_the_real_count_stays_at_the_first_life_lost_of_a_session() -> None:
    knowledge = Knowledge("game")
    before = Session()
    before.sees(4, 3, 2, 1, 0)
    before.review(knowledge)
    count = knowledge.at("ram", 0)
    assert count is not None and count.kind is VariableKind.LIVES
    knowledge.count_on(count.id)
    knowledge.support(count.id, Evidence(LOST_CONTROL, "Fell as the controls went.", 0.0))
    held = knowledge.get(count.id).evidence

    knowledge.forget_judged()  # the next session (T-926)
    now = Session()
    now.sees(4, 3)
    assert now.review(knowledge) == ()
    after = knowledge.get(count.id)
    assert after.kind is VariableKind.LIVES and after.evidence == held
    assert COUNTED_ON in {e.kind for e in after.evidence}
    assert knowledge.best(VariableKind.LIVES) == after

    now.sees(2, 1, 0, 4, 3)
    assert all(v.id != count.id for v in now.review(knowledge))
    assert knowledge.get(count.id).kind is VariableKind.LIVES


@pytest.mark.parametrize("kind", NOT_FLAGS)
@pytest.mark.parametrize("values", [(4, 3), (3, 4), (4, 3, 4, 3)])
def test_no_guess_of_another_kind_becomes_a_flag(
    kind: VariableKind, values: tuple[int, ...]
) -> None:
    knowledge, made = _guess(kind)
    now = Session()
    now.sees(*values)
    seen = {c.offset: c.kind for c in find_candidates(now.tracker)}
    assert seen[0] is VariableKind.FLAG  # what the classifier says of it, on its own
    version = knowledge.version
    assert rethink_candidates(knowledge, find_candidates(now.tracker)) == ()
    assert knowledge.get(made.id) == made and knowledge.version == version


def test_what_the_ai_has_no_kind_for_may_become_a_flag() -> None:
    knowledge, made = _guess(VariableKind.UNKNOWN)
    now = Session()
    now.sees(4, 3)
    (changed,) = now.review(knowledge)
    assert changed.id == made.id and changed.kind is VariableKind.FLAG


def test_a_guess_the_ai_dropped_stays_dropped() -> None:
    knowledge, made = _guess(VariableKind.LIVES)
    dropped = knowledge.reject(made.id, by=AI)
    now = Session()
    now.sees(4, 3)
    assert now.review(knowledge) == ()
    assert knowledge.get(made.id) == dropped and dropped.rejected


def test_with_a_third_value_it_is_judged_again() -> None:
    knowledge, made = _guess(VariableKind.LIVES)
    now = Session()
    now.sees(1, 2)
    assert now.review(knowledge) == ()
    now.sees(3, 4, 5)  # it only goes up, one at a time: a level, say
    (changed,) = now.review(knowledge)
    assert changed.id == made.id and changed.kind is VariableKind.PROGRESS


def test_a_new_byte_of_two_values_is_still_a_flag() -> None:
    knowledge = Knowledge("game")
    now = Session()
    now.sees(0, 1, 0)
    now.review(knowledge)
    flag = knowledge.at("ram", 0)
    assert flag is not None and flag.kind is VariableKind.FLAG
    now.sees(4, 3, 2, 1, 0)  # and what shows more is one no longer
    (changed,) = now.review(knowledge)
    assert changed.id == flag.id and changed.kind is not VariableKind.FLAG


def test_a_flag_is_judged_again_on_other_grounds() -> None:
    # The same kind for other reasons is another verdict (T-922), for a flag as well.
    knowledge = Knowledge("game")
    made = knowledge.propose(
        "ram", 0, kind=VariableKind.FLAG, evidence=[Evidence("mostly-up", "Went up.", 1.0)]
    )
    now = Session()
    now.sees(0, 1)
    (changed,) = now.review(knowledge)
    assert changed.id == made.id and changed.kind is VariableKind.FLAG
    assert "two-values" in {e.kind for e in changed.evidence}
