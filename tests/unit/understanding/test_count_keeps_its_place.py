"""T-1174: the value lives are counted on keeps its place against a guess no better.

On Boss's PC 11 of 24 changes of the value lives lost are counted on were made by the
last tie-breaks of the AI's order between guesses otherwise alike: the address alone,
and how often the value moved in play (5.0 against 4.1 times in 1000 steps). Two
values gave way and came back that way; each change throws away the go's count.
"""

from __future__ import annotations

import pytest

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.understanding.knowledge import (
    COUNTED_ON,
    COUNTED_ON_WORDS,
    INPUT_LINKED,
    LOST_CONTROL,
    Evidence,
    Knowledge,
    Variable,
    VariableKind,
    belief_rank,
    counted_on,
    lost_control_words,
    played_words,
    why_ahead,
)

LIVES, HEALTH = VariableKind.LIVES, VariableKind.HEALTH
MARK = Evidence(COUNTED_ON, COUNTED_ON_WORDS, 0.0)
LOST = Evidence(LOST_CONTROL, lost_control_words(8), 0.0)


def moved(times: int, steps: int = 1000) -> Evidence:
    return Evidence("played", played_words(times, steps), 0.0)


def guess(offset: int, *evidence: Evidence, weight: float = 3.0, **kw: object) -> Variable:
    return Variable(
        id=f"v{offset}",
        region="ram",
        offset=offset,
        kind=kw.pop("kind", LIVES),  # type: ignore[arg-type]
        evidence=(Evidence("test", "", weight), *evidence),
        **kw,  # type: ignore[arg-type]
    )


def first(*guesses: Variable) -> Variable:
    return min(guesses, key=belief_rank)


# ------------------------------------------------------------------ the order


def test_the_address_alone_does_not_move_it() -> None:
    held, rival = guess(9, MARK), guess(5)
    assert first(held, rival) is held
    assert first(guess(9), rival) is rival  # unmarked, the address decides as before
    assert why_ahead(held, rival) == (
        "it is the one counted on already, and the two are otherwise alike"
    )
    health, other = guess(9, MARK, kind=HEALTH), guess(5, kind=HEALTH)
    assert first(health, other) is health


def test_a_guess_that_moved_a_little_less_often_does_not_move_it() -> None:
    held = guess(9, MARK, moved(10))
    for times in (9, 6):  # less often, not less than half as often
        rival = guess(5, moved(times))
        assert first(held, rival) is held
        assert why_ahead(held, rival) == (
            "lives are counted on it already, and the other did not move less than half as "
            f"often (10.0 times in 1000 steps against {times}.0 times in 1000 steps)"
        )
    assert first(guess(9, moved(10)), guess(5, moved(9))).offset == 5  # as before, unmarked


def test_a_guess_that_moved_less_than_half_as_often_takes_its_place() -> None:
    held, rival = guess(5, MARK, moved(10)), guess(9, moved(4))
    assert first(held, rival) is rival
    assert why_ahead(rival, held) == (
        "it moved less than half as often as the one counted on (4.0 times in 1000 steps "
        "against 10.0 times in 1000 steps)"
    )
    # Exactly half as often: alike there, and the mark keeps it.
    assert first(held, guess(9, moved(5))) is held
    assert first(held, guess(1, moved(5))) is held


def test_one_never_seen_to_move_gives_way_to_one_seen_to() -> None:
    held, rival = guess(5, MARK), guess(9, moved(30))
    assert first(held, rival) is rival
    assert first(guess(5, MARK), guess(9)).offset == 5  # neither seen to move: the mark


@pytest.mark.parametrize(
    "rival",
    [
        guess(9, LOST),  # the game said more for it
        guess(9, weight=6.5),  # surer
        guess(9, weight=3.25),  # more evidence
        guess(9, confirmed=True),  # the person's word
    ],
    ids=["controls", "surer", "evidence", "confirmed"],
)
def test_what_was_found_out_still_moves_it(rival: Variable) -> None:
    held = guess(5, MARK, moved(1))
    assert first(held, rival) is rival
    assert "counted on" not in why_ahead(rival, held)


def test_a_marked_guess_a_button_moves_gives_way() -> None:
    held, rival = guess(5, MARK, Evidence(INPUT_LINKED, "", 0.0), weight=9.0), guess(9)
    assert first(held, rival) is rival


def test_other_kinds_sort_as_before() -> None:
    for kind in (VariableKind.SCORE, VariableKind.PROGRESS, VariableKind.COUNTER):
        plain, marked = guess(5, kind=kind), guess(5, MARK, kind=kind)
        assert belief_rank(plain) == belief_rank(marked)
        assert not counted_on(marked)
        assert first(guess(9, MARK, kind=kind), plain) is plain  # the address, as before
    assert counted_on(guess(5, MARK)) and counted_on(guess(5, MARK, kind=HEALTH))
    assert not counted_on(guess(5))


# ------------------------------------------------------------------ the mark


def knowing() -> tuple[Knowledge, Variable, Variable, Variable]:
    k = Knowledge("game")
    a = k.propose("ram", 5, kind=LIVES, evidence=[Evidence("t", "", 3.0)])
    b = k.propose("ram", 9, kind=LIVES, evidence=[Evidence("t", "", 3.0)])
    h = k.propose("ram", 7, kind=HEALTH, evidence=[Evidence("t", "", 3.0)])
    return k, a, b, h


def marked(k: Knowledge) -> set[str]:
    return {v.id for v in k if any(e.kind == COUNTED_ON for e in v.evidence)}


def test_count_on_marks_one_guess_of_a_kind() -> None:
    k, a, b, h = knowing()
    assert k.best(LIVES) == a
    got = k.count_on(b.id)
    assert got == k.get(b.id) and counted_on(got)
    assert got.evidence[-1] == MARK and got.confidence is b.confidence
    assert marked(k) == {b.id} and k.best(LIVES).id == b.id  # it keeps its place
    k.count_on(h.id)
    assert marked(k) == {b.id, h.id}  # a life count and a health guess, each marked
    k.count_on(a.id)
    assert marked(k) == {a.id, h.id}
    assert all(e.kind != COUNTED_ON for e in k.get(b.id).evidence)
    assert len(k.get(a.id).evidence) == 2  # marked once


def test_count_on_changes_nothing_where_it_alone_has_the_mark() -> None:
    k, a, _b, h = knowing()
    k.count_on(a.id)
    k.count_on(h.id)
    version = k.version
    assert k.count_on(a.id) == k.get(a.id) and k.count_on(h.id) == k.get(h.id)
    assert k.version == version and len(k.get(a.id).evidence) == 2


def test_the_mark_leaves_a_guess_taken_for_another_kind() -> None:
    k, a, b, _h = knowing()
    k.count_on(a.id)
    k.update(a.id, kind=VariableKind.UNKNOWN)  # rethought, with its mark
    assert not counted_on(k.get(a.id))
    k.count_on(b.id)
    assert marked(k) == {b.id}
    k.update(a.id, kind=LIVES)  # and back: it does not come back marked
    assert k.best(LIVES).id == b.id


def test_count_on_refuses_what_it_does_not_know() -> None:
    k, *_ = knowing()
    with pytest.raises(ConfigurationError):
        k.count_on("nothing")
    assert marked(k) == set()


def test_the_mark_is_kept_through_saving() -> None:
    k, _a, b, _h = knowing()
    k.count_on(b.id)
    again = Knowledge.from_dict(k.to_dict())
    assert marked(again) == {b.id} and again.best(LIVES).id == b.id
