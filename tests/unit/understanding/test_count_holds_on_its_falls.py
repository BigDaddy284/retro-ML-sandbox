"""T-1190: the value lives are counted on keeps its place against a quieter rival while
the game has said more for it at its falls.

On Boss's PC (19 Dec) Balloon Fight's real life count, ram[65], had fallen twice as the
controls went and came back, and never while the player could still play. It gave its
place to ram[60], which moved once a go and which the game had said nothing of,
because "it moved less than half as often as the one counted on (0.4 times in 1000
steps against 2.5 times in 1000 steps)". Bubble Bobble's ram[46] gave way the same way.
Most goes after that played on through a game over without seeing it.
"""

from __future__ import annotations

import pytest

from retro_ai_lab.understanding.knowledge import (
    COUNTED_ON,
    COUNTED_ON_WORDS,
    LOST_CONTROL,
    PLAYED,
    PLAYED_ON,
    PLAYED_ON_WORDS,
    Evidence,
    Knowledge,
    Variable,
    VariableKind,
    lost_control_words,
    played_words,
    rank_among,
    why_ahead,
)

LIVES = VariableKind.LIVES
MARK = Evidence(COUNTED_ON, COUNTED_ON_WORDS, 0.0)
LOST = Evidence(LOST_CONTROL, lost_control_words(8), 0.0)
ON = Evidence(PLAYED_ON, PLAYED_ON_WORDS, 0.0)


def said(lost: int, asked: int) -> tuple[Evidence, ...]:
    """``lost`` of ``asked`` falls came as the controls went, the rest in play."""
    return (LOST,) * lost + (ON,) * (asked - lost)


def moved(times: int, steps: int) -> Evidence:
    return Evidence(PLAYED, played_words(times, steps), 0.0)


def guess(offset: int, *evidence: Evidence, weight: float = 5.5, **kw: object) -> Variable:
    return Variable(
        id=f"v{offset}",
        region="ram",
        offset=offset,
        kind=LIVES,
        evidence=(Evidence("test", "", weight), *evidence),
        **kw,  # type: ignore[arg-type]
    )


def first(*guesses: Variable) -> Variable:
    return min(guesses, key=rank_among(guesses))


# ------------------------------------------------------------ criterion 1


def test_balloon_fights_count_stays_before_a_value_that_hardly_moves() -> None:
    count = guess(65, MARK, *said(2, 2), moved(5, 2000))  # 2.5 in 1000 steps
    quiet = guess(60, moved(1, 2500))  # 0.4 in 1000 steps, nothing asked
    assert first(count, quiet) is count
    reason = why_ahead(count, quiet)
    assert "controls" in reason and "2 of 2" in reason
    assert why_ahead(quiet, count) == ""


# ------------------------------------------------------------ criterion 2


def test_bubble_bobbles_count_stays_before_a_rival_with_one_answer() -> None:
    # At the time ram[46] had fewer answers than the 5 it ended with: 2 of 2.
    count = guess(46, MARK, *said(2, 2), moved(15, 3500))  # 4.3 in 1000 steps
    rival = guess(1358, *said(1, 1), moved(4, 2700))  # 1.5 in 1000 steps
    assert first(count, rival) is count


# ------------------------------------------------------------ criterion 3


@pytest.mark.parametrize("answers", [(0, 0), (1, 2), (0, 1), (2, 4)])
def test_without_a_majority_for_it_the_quieter_one_still_comes_first(
    answers: tuple[int, int],
) -> None:
    count = guess(9, MARK, *said(*answers), moved(30, 1000))
    quiet = guess(5, moved(10, 1000))
    assert first(count, quiet) is quiet


# ------------------------------------------------------------ criterion 4


def test_what_comes_before_still_moves_it() -> None:
    count = guess(65, MARK, *said(2, 2), moved(5, 2000))
    assert first(count, guess(60, *said(3, 3), moved(1, 2500))).offset == 60  # clear verdict
    assert first(count, guess(60, moved(1, 2500), confirmed=True)).offset == 60  # your word
    assert first(count, guess(60, moved(1, 2500), weight=9.0)).offset == 60  # more evidence


# ------------------------------------------------------------ criterion 5


def test_through_the_knowledge_the_count_stays_best() -> None:
    k = Knowledge("game")
    base = Evidence("t", "", 5.5)
    k.propose("ram", 60, kind=LIVES, name="Lives", evidence=[base, moved(1, 2500)])
    k.propose(
        "ram", 65, kind=LIVES, name="Lives", evidence=[base, MARK, *said(2, 2), moved(5, 2000)]
    )
    best = k.best(LIVES)
    assert best is not None and best.offset == 65
