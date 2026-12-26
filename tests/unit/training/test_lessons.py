"""T-1244: a lesson: each of some moves from the same moment, and what it came to."""

from __future__ import annotations

from collections.abc import Sequence
from random import Random
from typing import Any

import pytest

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.emulator.fake import toy_hopper
from retro_ai_lab.emulator.fake.toy_hopper import LAYOUT
from retro_ai_lab.learning.actions import ActionSpace
from retro_ai_lab.training import lessons
from retro_ai_lab.training.lessons import AFTER, HOLD, LIFE, MOVES_A_LESSON, lesson, moves_to_try
from retro_ai_lab.training.trial import Outcome
from retro_ai_lab.understanding.knowledge import Encoding, Variable, VariableKind
from tests.unit.training.test_trial import FRAMES, LIVES, SPOT, Hopper, hopper

__all__ = ["hopper"]

SCORE = Variable("score", "ram", LAYOUT.score, encoding=Encoding.U16LE, kind=VariableKind.SCORE)


def score_byte(address: int) -> Variable:
    return Variable("other", "ram", address, kind=VariableKind.SCORE)


# ------------------------------------------------------- a try that counts the rises


def to_the_first_coin(hopper: Hopper) -> list[int]:
    """Moves that take one coin and lose no life, from past the first gap (the save is
    made there)."""
    hopper.game._ram[LAYOUT.x_low] = 15 * toy_hopper.TILE
    hopper.adapter.save_state(SPOT)
    right, jump = hopper.move("right"), hopper.move("a", "right")
    for at in range(1, 30):
        moves = [right] * at + [jump] * 8
        out = hopper.play(moves)
        if not out.lost and hopper.game.state.score == toy_hopper.COIN_SCORE:
            return moves
    raise AssertionError("no coin in reach")


def test_a_try_counts_the_rises_of_the_score(hopper: Hopper) -> None:
    moves = to_the_first_coin(hopper)
    out = hopper.play(moves, score=SCORE)
    assert (out.rises, out.lost, out.steps) == (1, False, len(moves))
    assert hopper.play(moves[:3], score=SCORE).rises == 0
    # Not told what the score is, it counts none and is the same try.
    plain = hopper.play(moves)
    assert plain.rises == 0 and plain == out


def test_each_step_it_rises_in_counts_once(hopper: Hopper) -> None:
    # The low byte of the frame count rises at every step of 4 frames until it is full.
    still = hopper.move()
    assert hopper.play([still] * 20, score=score_byte(LAYOUT.timer)).rises == 20


def test_only_a_rise_past_the_best_of_the_try_counts(hopper: Hopper) -> None:
    # The byte of the buttons pressed: 8 with right held, 0 with none.
    right, still = hopper.move("right"), hopper.move()
    pad = score_byte(LAYOUT.input)
    assert hopper.play([right, still] * 6, score=pad).rises == 1


def test_what_the_score_stands_at_is_no_rise(hopper: Hopper) -> None:
    still = hopper.move()
    assert hopper.play([still] * 5, score=score_byte(LAYOUT.lives)).rises == 0


def test_a_life_lost_is_still_told_with_a_score_to_read(hopper: Hopper) -> None:
    right = hopper.move("right")
    out = hopper.play([right] * 200, score=SCORE)
    assert out.lost and out == hopper.play([right] * 200)
    assert not hopper.play([right] * 200, score=SCORE, lives=[]).lost


def test_a_rise_in_the_step_the_life_goes_counts_too(hopper: Hopper) -> None:
    right = hopper.move("right")
    out = hopper.play([right] * 200, score=score_byte(LAYOUT.timer))
    assert out.lost
    assert out.rises == min(out.steps, 63)  # full at 255, 4 a step


def test_the_score_must_be_a_variable(hopper: Hopper) -> None:
    with pytest.raises(ConfigurationError, match="score"):
        hopper.play([0], score="score")


# ---------------------------------------------------------------- what a lesson asks


class Plays:
    """Stands in for the plays: notes each and answers by its first move."""

    def __init__(self, answers: dict[int, Outcome] | None = None) -> None:
        self.answers = answers or {}
        self.asked: list[tuple[str, tuple[int, ...], dict[str, Any]]] = []

    def __call__(
        self, connection: object, slot: str, moves: Sequence[int], space: ActionSpace, **kw: Any
    ) -> Outcome:
        self.asked.append((slot, tuple(moves), kw))
        return self.answers.get(moves[0], Outcome(len(moves), False, 0))


def ask(hopper: Hopper, moves: Sequence[int], seed: int = 1, **kw: Any) -> dict[int, float]:
    kw = {"frames_per_step": FRAMES, "score": SCORE, "lives": [LIVES]} | kw
    return lesson(hopper.connection, SPOT, hopper.space, moves=moves, dice=Random(seed), **kw)


def test_each_move_is_held_and_followed_by_the_same_moves(
    hopper: Hopper, monkeypatch: pytest.MonkeyPatch
) -> None:
    plays = Plays()
    monkeypatch.setattr(lessons, "play", plays)
    ask(hopper, [4, 0, 7])
    assert [slot for slot, _, _ in plays.asked] == [SPOT] * 3
    assert [moves[:HOLD] for _, moves, _ in plays.asked] == [(m,) * HOLD for m in (4, 0, 7)]
    after = {moves[HOLD:] for _, moves, _ in plays.asked}
    assert len(after) == 1 and len(next(iter(after))) == AFTER
    assert len(set(next(iter(after)))) > 3  # drawn afresh for each step
    for _, _, kw in plays.asked:
        assert kw == {"frames_per_step": FRAMES, "score": SCORE, "lives": [LIVES]}
    # Another lesson draws other moves to follow.
    ask(hopper, [4], seed=2)
    assert plays.asked[-1][1][HOLD:] not in after
    assert (HOLD, AFTER) == (8, 16)


def test_the_moves_that_follow_hold_no_idle_button(
    hopper: Hopper, monkeypatch: pytest.MonkeyPatch
) -> None:
    plays = Plays()
    monkeypatch.setattr(lessons, "play", plays)
    hopper.space.rest(["b"])
    for seed in range(20):
        ask(hopper, [0], seed=seed)
    followed = {m for _, moves, _ in plays.asked for m in moves[HOLD:]}
    assert followed == set(hopper.space.live)


def test_a_move_is_worth_its_rises_less_a_life(
    hopper: Hopper, monkeypatch: pytest.MonkeyPatch
) -> None:
    answers = {
        1: Outcome(24, False, 0, rises=2),
        2: Outcome(9, True, 0, rises=1),
        3: Outcome(24, False, 0),
        5: Outcome(3, True, 0),
    }
    monkeypatch.setattr(lessons, "play", Plays(answers))
    assert LIFE == 3
    assert ask(hopper, [1, 2, 3, 5]) == {1: 2.0, 2: -2.0, 3: 0.0, 5: -3.0}


def test_a_lesson_needs_moves(hopper: Hopper) -> None:
    with pytest.raises(ConfigurationError, match="move"):
        ask(hopper, [])


def test_a_lesson_on_the_practice_game(hopper: Hopper) -> None:
    # Two steps short of the first coin: the jump gets it, standing still does not.
    way = to_the_first_coin(hopper)
    right, jump, still = hopper.move("right"), hopper.move("a", "right"), hopper.move()
    hopper.play(way[:-8])
    hopper.adapter.save_state(SPOT)
    events = len(hopper.events)
    told = ask(hopper, [still, right, jump])
    assert set(told) == {still, right, jump}
    assert told[jump] >= 1 and told[jump] > told[still]
    assert len(hopper.events) == events  # off the record
    assert told == ask(hopper, [still, right, jump])  # the same moment, the same dice


# ---------------------------------------------------------------- which moves are tried


def test_all_moves_are_tried_where_there_are_few(hopper: Hopper) -> None:
    hopper.space.rest(["b"])
    live = hopper.space.live
    assert moves_to_try(hopper.space, Random(1), most=len(live)) == live
    assert moves_to_try(hopper.space, Random(1), most=len(live) + 5) == live


def test_some_are_drawn_where_there_are_many(hopper: Hopper) -> None:
    hopper.space.rest(["b"])
    live = hopper.space.live
    seen: set[int] = set()
    assert MOVES_A_LESSON == 9 < len(live)
    for seed in range(60):
        drawn = moves_to_try(hopper.space, Random(seed))
        assert len(drawn) == MOVES_A_LESSON == len(set(drawn))
        assert set(drawn) <= set(live)
        seen |= set(drawn)
    assert seen == set(live)


@pytest.mark.parametrize("most", [0, -1, 1, True, 2.5])
def test_a_lesson_compares_two_moves_at_least(hopper: Hopper, most: Any) -> None:
    with pytest.raises(ConfigurationError, match="2 or more"):
        moves_to_try(hopper.space, Random(1), most=most)
