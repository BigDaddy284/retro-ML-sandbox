"""T-1176: the value lives are counted on holds its place until the game clearly says
more for another.

The game's answers about the controls come one at a time, and a bare majority of them
put one lives guess before another. On Boss's PC Bomberman's life count gave way 12
times in six goes as a rival's answers went 1 of 1, 1 of 2, 3 of 6 against its own
0 of 1 and 2 of 6, and came back each time; in three more games one answer moved the
count to a guess dropped soon after. Each change throws away the go's count.
"""

from __future__ import annotations

import pytest

from retro_ai_lab.understanding.knowledge import (
    CONTROL_CLEAR,
    COUNTED_ON,
    COUNTED_ON_WORDS,
    LOST_CONTROL,
    PLAYED_ON,
    PLAYED_ON_WORDS,
    Evidence,
    Knowledge,
    Variable,
    VariableKind,
    belief_rank,
    control_place,
    control_rank,
    lost_control_words,
    played_words,
    rank_among,
    why_ahead,
)

LIVES, HEALTH = VariableKind.LIVES, VariableKind.HEALTH
MARK = Evidence(COUNTED_ON, COUNTED_ON_WORDS, 0.0)
LOST = Evidence(LOST_CONTROL, lost_control_words(8), 0.0)
ON = Evidence(PLAYED_ON, PLAYED_ON_WORDS, 0.0)


def said(lost: int, asked: int) -> tuple[Evidence, ...]:
    """``lost`` of ``asked`` falls came as the controls went, the rest in play."""
    return (LOST,) * lost + (ON,) * (asked - lost)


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
    return min(guesses, key=rank_among(guesses))


def test_the_margin_is_three_answers() -> None:
    assert CONTROL_CLEAR == 3


# ------------------------------------------------- 1: it holds against no finding


@pytest.mark.parametrize("own", [(0, 0), (0, 1), (2, 6), (0, 2), (1, 1), (2, 4)])
@pytest.mark.parametrize("rival", [(1, 1), (2, 3), (1, 2), (3, 6), (0, 0), (2, 2), (3, 4)])
def test_it_holds_against_a_bare_majority(own: tuple[int, int], rival: tuple[int, int]) -> None:
    # Alike in all else, and the rival comes first by address: the mark holds it,
    # whatever the answers short of a clear verdict.
    held = guess(9, MARK, *said(*own))
    other = guess(5, *said(*rival))
    assert first(held, other) is held
    assert control_place(held) == 1
    assert control_place(other) == 1


@pytest.mark.parametrize("rival", [(1, 1), (2, 3), (2, 2)])
def test_a_bare_majority_for_a_rival_moved_it_before(rival: tuple[int, int]) -> None:
    held, other = guess(9, MARK, *said(0, 1)), guess(5, *said(*rival))
    assert min(held, other, key=belief_rank) is other  # the old reading
    assert first(held, other) is held


def test_what_else_was_found_out_still_moves_it() -> None:
    held = guess(5, MARK, *said(2, 6))
    assert first(held, guess(9, weight=6.5)).offset == 9  # surer
    assert first(held, guess(9, weight=3.25)).offset == 9  # more evidence
    assert first(held, guess(9, confirmed=True)).offset == 9  # your word
    slow = Evidence("played", played_words(10, 1000), 0.0)
    fast = Evidence("played", played_words(30, 1000), 0.0)
    assert first(guess(5, MARK, fast), guess(9, slow)).offset == 9  # moved under half as often


# ------------------------------------------------- 2: it gives way to a clear verdict


@pytest.mark.parametrize("own", [(0, 0), (0, 1), (2, 6), (1, 1), (2, 2)])
@pytest.mark.parametrize("rival", [(3, 3), (4, 5), (6, 9)])
def test_it_gives_way_to_a_clear_verdict(own: tuple[int, int], rival: tuple[int, int]) -> None:
    held = guess(5, MARK, *said(*own), weight=20.0)
    other = guess(9, *said(*rival))
    assert first(held, other) is other


def test_a_clear_verdict_of_its_own_keeps_it_level_with_another() -> None:
    held, other = guess(9, MARK, *said(3, 3)), guess(5, *said(5, 5))
    assert control_place(held) == control_place(other) == 0
    assert first(held, other) is held  # alike in the rest: the mark
    assert first(held, guess(5, *said(2, 2), weight=20.0)) is held


# ------------------------------------------------- 3: clearly against


@pytest.mark.parametrize("own", [(0, 3), (1, 5), (2, 7)])
def test_clearly_against_it_falls_behind(own: tuple[int, int]) -> None:
    held = guess(5, MARK, *said(*own), weight=20.0)
    assert control_place(held) == 2
    assert first(held, guess(9)).offset == 9  # one not asked about
    assert first(held, guess(9, *said(1, 2))).offset == 9  # a tie
    assert first(held, guess(9, LOST)).offset == 9  # a bare majority for
    # A majority against the other too: the rest of the order decides.
    assert first(held, guess(9, ON)) is held
    assert first(guess(5, MARK, *said(*own)), guess(9, ON, weight=3.5)).offset == 9


@pytest.mark.parametrize(("own", "place"), [((0, 2), 1), ((2, 6), 1), ((0, 3), 2), ((2, 7), 2)])
def test_the_edge_against(own: tuple[int, int], place: int) -> None:
    assert control_place(guess(9, MARK, *said(*own))) == place


@pytest.mark.parametrize(("own", "place"), [((2, 2), 1), ((3, 4), 1), ((3, 3), 0), ((4, 5), 0)])
@pytest.mark.parametrize("mark", [(), (MARK,)], ids=["rival", "count"])
def test_the_edge_for(own: tuple[int, int], place: int, mark: tuple[Evidence, ...]) -> None:
    assert control_place(guess(9, *mark, *said(*own))) == place


# ------------------------------------------------- 4: where nothing is counted on


@pytest.mark.parametrize(
    ("answers", "place", "rank"),
    [
        ((3, 3), 0, 0),
        ((2, 2), 1, 0),
        ((1, 1), 1, 0),
        ((0, 0), 1, 1),
        ((2, 4), 1, 1),
        ((0, 1), 2, 2),
        ((2, 6), 2, 2),
    ],
)
def test_an_unmarked_guess_read_both_ways(answers: tuple[int, int], place: int, rank: int) -> None:
    v = guess(5, *said(*answers))
    assert control_place(v) == place
    assert control_rank(v) == rank  # the old reading is as it was
    assert belief_rank(v)[3] == rank
    assert belief_rank(v, True)[3] == place


def test_with_nothing_counted_on_one_answer_decides_as_before() -> None:
    bare = guess(9, LOST)
    none = guess(7, weight=20.0)
    tie = guess(6, *said(1, 2), weight=20.0)
    against = guess(5, ON, weight=30.0)
    together = [against, tie, none, bare]
    assert sorted(together, key=rank_among(together)) == [bare, tie, none, against]
    assert sorted(together, key=belief_rank) == [bare, tie, none, against]
    assert why_ahead(bare, none).startswith("the game said more for it when asked")


def test_rank_among_looks_for_a_lives_count_only() -> None:
    health = guess(1, MARK, kind=HEALTH)
    bare, none = guess(9, LOST), guess(7, weight=20.0)
    assert rank_among([health, bare, none])(bare) == belief_rank(bare)
    assert rank_among([guess(1, MARK), bare])(bare) == belief_rank(bare, True)
    assert rank_among(v for v in (guess(1, MARK), bare))(bare)[3] == 1  # any iterable


# ------------------------------------------------- 5: the answers seen on the PC


def test_the_answers_at_bombermans_falls_do_not_move_the_count() -> None:
    k = Knowledge("any")
    moved = Evidence("played", played_words(5, 1000), 0.0)
    often = Evidence("played", played_words(32, 1000), 0.0)
    count = k.propose("ram", 104, kind=LIVES, evidence=[Evidence("test", "", 3.0), moved])
    rival = k.propose("ram", 1413, kind=LIVES, evidence=[Evidence("test", "", 3.0), often])
    late = k.propose("ram", 57, kind=LIVES, evidence=[Evidence("test", "", 3.0), often])
    k.count_on(count.id)
    seen = [
        (rival, LOST),  # 1 of 1 against 0 of 0
        (count, ON),  # 0 of 1
        (rival, ON),  # 1 of 2
        (rival, LOST),
        (rival, ON),
        (rival, LOST),
        (rival, ON),  # 3 of 6
        (count, LOST),
        (count, ON),
        (count, LOST),
        (count, ON),
        (count, ON),  # 2 of 6
        (late, LOST),
        (late, LOST),
        (late, ON),
        (late, ON),
        (late, LOST),
        (late, ON),  # 3 of 6
    ]
    for whose, answer in seen:
        k.support(whose.id, answer)
        assert k.best(LIVES).id == count.id
    # Without the mark the same answers leave another first.
    bare = Knowledge("any")
    for v in (count, rival, late):
        got = k.get(v.id)
        bare.propose(
            v.region,
            v.offset,
            kind=LIVES,
            evidence=[e for e in got.evidence if e.kind != COUNTED_ON],
        )
    assert bare.best(LIVES).offset != 104


def test_three_more_for_a_rival_take_the_count_in_the_services() -> None:
    k = Knowledge("any")
    count = k.propose("ram", 9, kind=LIVES, evidence=[Evidence("test", "", 3.0)])
    rival = k.propose("ram", 5, kind=LIVES, evidence=[Evidence("test", "", 3.0)])
    k.count_on(count.id)
    k.support(rival.id, LOST)
    k.support(rival.id, LOST)
    assert k.best(LIVES).id == count.id
    k.support(rival.id, LOST)
    assert k.best(LIVES).id == rival.id


# ------------------------------------------------- 6: the words


def test_the_words_for_a_clear_verdict_against_the_count() -> None:
    held, other = guess(5, MARK, ON, weight=20.0), guess(9, *said(3, 3))
    assert why_ahead(other, held) == (
        "the game clearly said more for it than for the one counted on when asked about "
        "the controls: 3 of 3 of its falls asked about came as the controls went, against "
        "0 of 1"
    )
    assert why_ahead(held, other) == ""


def test_the_words_where_the_game_clearly_said_against_the_count() -> None:
    held, other = guess(5, MARK, *said(0, 3), weight=20.0), guess(9, LOST)
    assert why_ahead(other, held) == (
        "the game clearly said against the one counted on when asked about the controls: "
        "1 of 1 of its falls asked about came as the controls went, against 0 of 3"
    )


def test_no_reason_from_one_answer_against_a_count() -> None:
    held, other = guess(9, MARK, *said(2, 6)), guess(5, *said(3, 6))
    assert why_ahead(other, held) == ""
    assert why_ahead(held, other) == (
        "it is the one counted on already, and the two are otherwise alike"
    )
    # The count before one the game said against keeps the plain words.
    assert why_ahead(held, guess(5, ON, weight=20.0)).startswith(
        "the game said more for it when asked about the controls: 2 of 6"
    )


# ------------------------------------------------- 7: other kinds, and the services


def test_health_and_other_kinds_are_not_read() -> None:
    for answers in ((3, 3), (0, 3), (1, 1), (0, 0)):
        for mark in ((), (MARK,)):
            health = guess(5, *mark, *said(*answers), kind=HEALTH)
            assert belief_rank(health)[3] == belief_rank(health, True)[3] == 1
    score = guess(5, *said(3, 3), kind=VariableKind.SCORE)
    assert belief_rank(score, True)[3] == 1
    held = guess(5, MARK, *said(3, 3), kind=HEALTH)
    assert first(held, guess(9, kind=HEALTH, weight=3.5)).offset == 9


def test_a_confirmed_guess_is_first_whatever_the_game_said() -> None:
    yours = guess(9, *said(0, 5), confirmed=True)
    assert first(yours, guess(5, MARK, *said(5, 5), weight=20.0)) is yours


def test_the_seats_follow_the_count() -> None:
    k = Knowledge("any")
    count = k.propose("ram", 9, kind=LIVES, evidence=[Evidence("test", "", 3.0)])
    rival = k.propose("ram", 5, kind=LIVES, evidence=[Evidence("test", "", 3.0), LOST])
    assert k.believed(per_kind=1)[0].id == rival.id  # nothing counted on: one answer
    k.count_on(count.id)
    assert k.best(LIVES).id == count.id
    assert [v.id for v in k.believed(per_kind=1) if v.kind is LIVES] == [count.id]
    order = sorted(k.believed(), key=rank_among(k.believed()))
    assert next(v.id for v in order if v.kind is LIVES) == count.id


def test_the_brains_slots_follow_the_count() -> None:
    from retro_ai_lab.learning.state import _choose

    count, rival = guess(9, MARK), guess(5, LOST)
    score = guess(1, kind=VariableKind.SCORE)
    assert [v.offset for v in _choose([rival, count, score], 2)] == [9, 1]
    assert [v.offset for v in _choose([rival, guess(9), score], 2)] == [5, 1]
