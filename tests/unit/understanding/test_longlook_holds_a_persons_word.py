"""T-1102: the long look does not change the kind of a guess a person confirmed.

The long look (T-709) sets a flag or a "position" right when it finds it counting:
a third value, a step up at the same few places, a step each time the track starts
over. It did so whoever had said what the value was, so a guess a person had
confirmed became "progress" under them. The rethink (T-916) and the input link
(T-303) both leave a confirmed guess alone; the long look, written before either
rule was said aloud, did not.

What it finds is still noted on the value. The kind is the person's.
"""

from __future__ import annotations

from retro_ai_lab.understanding import Evidence, Knowledge, VariableKind
from retro_ai_lab.understanding.knowledge import INPUT_LINKED
from retro_ai_lab.understanding.longlook import COUNTS_ROUNDS, SAME_PLACES, THIRD_VALUE
from tests.unit.understanding.test_longlook import (
    CHECKPOINT,
    FLAG,
    LAP,
    frames,
    kinds,
    knowledge,
    look_at,
    var,
)

HELD_LEFT = Evidence(INPUT_LINKED, "Changes when Left is held.", 1.0)


def _taken_for_a_position(k: Knowledge, *more: Evidence) -> str:
    """The checkpoint, first taken for a position (as the long look's own test has it)."""
    at = var(k, CHECKPOINT)
    k.update(at.id, kind=VariableKind.POSITION, evidence=(*at.evidence, *more))
    return at.id


def test_a_confirmed_flag_stays_a_flag_whatever_it_is_seen_to_do() -> None:
    k = knowledge()
    k.confirm(var(k, FLAG).id)
    k.confirm(var(k, LAP).id)
    look = look_at(k, frames(200))
    changed = look.review()
    for offset in (FLAG, LAP):
        held = var(k, offset)
        assert held.kind is VariableKind.FLAG and held.confirmed and not held.rejected
        assert held in changed  # what was seen is noted on it
    assert THIRD_VALUE in kinds(k, FLAG)
    assert {THIRD_VALUE, COUNTS_ROUNDS} <= kinds(k, LAP)
    assert look.review() == ()  # and said once
    # The same values with nobody's word on them are set right, as before.
    k = knowledge()
    look_at(k, frames(200)).review()
    assert var(k, FLAG).kind is VariableKind.PROGRESS and var(k, LAP).kind is VariableKind.PROGRESS


def test_a_confirmed_position_is_not_made_progress() -> None:
    k = knowledge()
    at = _taken_for_a_position(k)
    k.confirm(at)
    look = look_at(k, frames(200))
    (noted,) = [v for v in look.review() if v.id == at]
    assert noted.kind is VariableKind.POSITION and noted.confirmed
    assert SAME_PLACES in kinds(k, CHECKPOINT)
    assert look.review() == ()


def test_what_a_person_corrected_holds() -> None:
    # "No, that is a flag": the correction is the person's word, as a confirmation is.
    k = knowledge()
    at = var(k, CHECKPOINT).id
    k.correct(at, kind=VariableKind.FLAG, by="you")
    look_at(k, frames(200)).review()
    assert k.get(at).kind is VariableKind.FLAG and k.get(at).confirmed
    assert SAME_PLACES in kinds(k, CHECKPOINT)
    # However often it looks again.
    for _ in range(3):
        assert look_at(k, frames(200)).review() == ()
    assert k.get(at).kind is VariableKind.FLAG


def test_a_position_the_buttons_move_is_set_right_as_before() -> None:
    # The input link takes a slow number that moves when a direction is held for a
    # position (T-303), and on the practice racer that is the checkpoint. The long
    # look sets it right, link or no link: T-709's order, pinned by its own tests.
    k = knowledge()
    at = _taken_for_a_position(k, HELD_LEFT)
    look_at(k, frames(200)).review()
    assert k.get(at).kind is VariableKind.PROGRESS
    assert {INPUT_LINKED, SAME_PLACES} <= kinds(k, CHECKPOINT)
