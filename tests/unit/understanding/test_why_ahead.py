"""T-1173: why one guess comes before another, in plain words.

On Boss's PC the value lives lost are counted on changed 37 times in six games' runs,
and no line of the log said which part of the order (``belief_rank``) moved it.
"""

from __future__ import annotations

import itertools
from dataclasses import replace

from retro_ai_lab.understanding.knowledge import (
    COUNTED_ON,
    FELL_AT_ONCE,
    INPUT_LINKED,
    LOST_CONTROL,
    PLAYED,
    PLAYED_ON,
    Encoding,
    Evidence,
    Variable,
    VariableKind,
    lost_control_words,
    played_words,
    rank_among,
    why_ahead,
)

LIVES = VariableKind.LIVES


def guess(offset: int = 5, *evidence: Evidence, weight: float = 3.0, **kw: object) -> Variable:
    return Variable(
        id=f"v{offset}",
        region="ram",
        offset=offset,
        kind=kw.pop("kind", LIVES),  # type: ignore[arg-type]
        evidence=(Evidence("test", "", weight), *evidence),
        **kw,  # type: ignore[arg-type]
    )


LOST = Evidence(LOST_CONTROL, lost_control_words(8), 0.0)
ON = Evidence(PLAYED_ON, "", 0.0)
BUTTON = Evidence(INPUT_LINKED, "", 0.0)
COUNTED = Evidence(COUNTED_ON, "", 0.0)  # lives are counted on it (T-1174)
JUMP = Evidence(FELL_AT_ONCE, "", 0.0)  # it fell by more than one at once in a go (T-1202)


def moved(times: int, steps: int) -> Evidence:
    return Evidence(PLAYED, played_words(times, steps), 0.0)


def test_confirmed_by_the_person() -> None:
    assert why_ahead(guess(9, confirmed=True), guess(5, weight=20.0)) == "you confirmed it"


def test_a_score_held_as_digits() -> None:
    digits = guess(9, kind=VariableKind.SCORE, encoding=Encoding.DIGITS_BE, length=4)
    byte = guess(5, kind=VariableKind.SCORE, weight=20.0)
    assert why_ahead(digits, byte) == "it is held as decimal digits, as a score is shown"


def test_a_button_moves_the_other() -> None:
    assert why_ahead(guess(9), guess(5, BUTTON, LOST, weight=20.0)) == (
        "a button moves the other when it is held, and does not move this one"
    )


def test_what_the_game_said_of_the_controls() -> None:
    first = guess(9, LOST, LOST, ON)
    second = guess(5, ON, ON, weight=20.0)
    assert why_ahead(first, second) == (
        "the game said more for it when asked about the controls: 2 of 3 of its falls "
        "asked about came as the controls went, against 0 of 2"
    )
    # Not asked about comes before mostly played on, and after mostly lost.
    assert why_ahead(guess(9), second).endswith(
        "0 of 0 of its falls asked about came as the controls went, against 0 of 2"
    )
    assert why_ahead(first, guess(5, weight=20.0)).endswith("against 0 of 0")


def test_how_sure_the_ai_is() -> None:
    first, second = guess(9, weight=6.0), guess(5, weight=1.0)
    assert first.confidence is not second.confidence
    assert why_ahead(first, second) == (
        f"the AI is surer of it ({first.confidence.label} against {second.confidence.label})"
    )


def test_how_much_evidence() -> None:
    first, second = guess(9, weight=3.5), guess(5, weight=3.25)
    assert first.confidence is second.confidence
    assert why_ahead(first, second) == "it has more evidence (3.5 against 3.2)"


def test_how_often_it_moved_in_play() -> None:
    seldom, often, never = guess(9, moved(2, 1000)), guess(5, moved(9, 600)), guess(1)
    assert why_ahead(seldom, often) == (
        "it moved less often while the AI played (2.0 times in 1000 steps against "
        "15.0 times in 1000 steps)"
    )
    still = guess(3, moved(0, 500))  # played, and it did not move: not "never seen"
    assert why_ahead(still, seldom) == (
        "it moved less often while the AI played (0.0 times in 1000 steps against "
        "2.0 times in 1000 steps)"
    )
    assert why_ahead(often, never) == (
        "it moved less often while the AI played (15.0 times in 1000 steps against "
        "never seen to move)"
    )


def test_the_address_last() -> None:
    assert why_ahead(guess(5), guess(9)) == (
        "the two are alike, and it comes first in the game's memory"
    )
    assert why_ahead(guess(5), replace(guess(5), region="wram")) == (
        "the two are alike, and it comes first in the game's memory"
    )


def test_nothing_where_it_does_not_come_first() -> None:
    a, b = guess(5), guess(9, LOST)
    assert why_ahead(a, a) == ""
    assert why_ahead(a, b) == "" and why_ahead(b, a) != ""


WORDS = (
    "you confirmed it",
    "it is held as decimal digits",
    "a button moves the other",
    "the other fell by more than one at once",  # T-1202: the key has this part since
    ("the game said more for it", "the game clearly said"),  # T-1176: by clear verdicts
    "the AI is surer of it",
    "it has more evidence",
    "lives are counted on it, and the game said more",  # T-1190: the key has this part since
    ("it moved less often", "it moved less than half", "lives are counted on it already"),
    "it is the one counted on already",  # T-1174: the key has this part since
    "the two are alike",
    "the two are alike",
)


def test_it_reads_the_same_order_as_the_rank() -> None:
    """Over many pairs of made-up guesses: the part named is the first in which the
    two keys differ, and there is a reason exactly where one comes before the other."""
    made = [
        guess(offset, *extra, weight=weight, confirmed=confirmed)
        for (offset, weight), extra, confirmed in itertools.product(
            ((3, 1.0), (4, 3.0), (6, 3.0), (7, 6.5)),
            (
                (),
                (BUTTON,),
                (LOST,),
                (ON,),
                (LOST, ON, ON),
                (moved(1, 500),),
                (moved(7, 500), LOST),
                (COUNTED,),
                (COUNTED, moved(3, 500)),
                (LOST, LOST, LOST),
                (COUNTED, ON, ON, ON),
                (COUNTED, LOST, moved(3, 500)),  # T-1190
                (LOST, LOST, LOST, JUMP, JUMP),  # T-1202
            ),
            (False, True),
        )
    ]
    made += [
        guess(8, kind=VariableKind.SCORE, encoding=Encoding.DIGITS_BE, length=4),
        guess(2, BUTTON, kind=VariableKind.SCORE, weight=9.0),
        guess(1, kind=VariableKind.SCORE, weight=9.0),
    ]
    seen = set()
    for first, second in itertools.permutations(made, 2):
        rank = rank_among((first, second))  # T-1176: read as the two stand together
        a, b = rank(first), rank(second)
        why = why_ahead(first, second)
        if a >= b:
            assert why == ""
            continue
        part = next(i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y)
        assert why.startswith(WORDS[part]), (part, why)
        seen.add(part)
    assert seen == {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11}  # every part but the region: all are in one
