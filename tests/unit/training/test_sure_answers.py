"""T-1217 and T-1218: a way is asked about until the answer is sure, and a shot that
flies the way of two directions held together shows that the game uses diagonals."""

from __future__ import annotations

import logging
from collections.abc import Callable

import pytest

from retro_ai_lab.learning.actions import ActionSpace
from retro_ai_lab.learning.qlearning import QLearningAgent
from retro_ai_lab.learning.state import State
from retro_ai_lab.training.diagonals import Crossed
from retro_ai_lab.training.records import Mode
from retro_ai_lab.training.shooting import ENOUGH, MOST, SURE, FireAnswers, Fired
from tests.unit.training import test_diagonal_moves as moves
from tests.unit.training.test_fire_answers import PAD, PAIRS, SINGLES, Said, shot

lab = moves.lab  # the training service with its stores (pytest fixture)

E, NE, N, NW, WEST, SW, S, SE = range(8)
FLIES = dict(zip([*SINGLES, *PAIRS], (E, WEST, N, S, NE, NW, SE, SW), strict=True))
Way = tuple[str, ...]


def ask(told: FireAnswers, space: ActionSpace, say: Callable[[Way], Said]) -> list[Way]:
    """Ask until nothing is left to ask: the ways asked about."""
    asked: list[Way] = []
    while (way := told.next_way(space)) is not None:
        asked.append(way)
        told.told(way, say(way))
        assert len(asked) <= MOST
    return asked


# ------------------------------------------------------------ until sure (T-1217)


def test_a_way_seen_once_is_asked_about_until_it_is_seen_twice() -> None:
    told = FireAnswers()
    across = ActionSpace.from_buttons(["left", "right", "b"])
    for _ in range(ENOUGH):
        told.told(("right",), {"b": (shot(E),)})
    told.told(("left",), {"b": (shot(WEST),)})
    told.told(("left",), {"b": ()})
    told.told(("left",), {"b": ()})
    assert told.lines == {E}
    # As saved with the game before this, too.
    told = FireAnswers.from_dict(told.to_dict())
    for _ in range(2):
        assert told.next_way(across) == ("left",)
        told.told(("left",), {"b": ()})
    assert told.next_way(across) == ("left",)
    told.told(("left",), {"b": (shot(WEST),)})
    assert told.lines == {E, WEST}
    assert told.next_way(across) is None


def test_a_way_that_never_shows_its_own_shot_is_left_in_the_end() -> None:
    assert SURE == 10
    told = FireAnswers()
    # Fires where the player faces: up and down held say nothing of up and down.
    cross = ActionSpace.from_buttons(["left", "right", "up", "b"])
    asked = ask(told, cross, lambda way: {"b": (shot(WEST if "left" in way else E),)})
    assert asked.count(("right",)) == asked.count(("left",)) == ENOUGH
    assert asked.count(("up",)) == SURE
    assert told.lines == {E, WEST}


def test_a_way_known_from_another_is_still_read_enough() -> None:
    told = FireAnswers()
    for _ in range(2):
        told.told(("up",), {"b": (shot(E),)})
    assert told.lines == {E}
    across = ActionSpace.from_buttons(["right", "b"])
    assert ask(told, across, lambda way: {"b": ()}) == [("right",)] * ENOUGH


def test_a_game_that_fires_nothing_is_left_as_soon_as_before() -> None:
    assert ask(FireAnswers(), PAD, lambda way: {"b": ()}) == SINGLES * ENOUGH


def test_the_askings_have_an_end() -> None:
    # One shot was seen, and nothing after it: every way stays in doubt.
    told = FireAnswers()
    told.told(("right",), {"b": (shot(E),)})
    assert len(ask(told, PAD, lambda way: {"b": ()})) == MOST - 1
    told = FireAnswers()
    told.told(("right",), {"b": (shot(E),)})
    assert len(ask(told, PAD, lambda way: {})) == MOST - 1


# ------------------------------------------------------------ two held (T-1218)


def test_a_game_that_fires_is_asked_about_two_directions_held() -> None:
    told = FireAnswers()
    assert not PAD.has_diagonals
    asked = ask(told, PAD, lambda way: {"b": (shot(FLIES[way]),)})
    assert sorted(asked) == sorted([*SINGLES, *PAIRS] * ENOUGH)
    assert told.lines == set(range(8)) and told.crosses


def test_only_the_pairs_the_moves_could_hold_are_asked_about() -> None:
    def fires(way: Way) -> Said:
        return {"b": (shot(FLIES[way]),)}

    across = ActionSpace.from_buttons(["left", "right", "b"])
    assert set(ask(FireAnswers(), across, fires)) == {("right",), ("left",)}
    no_down = ActionSpace.from_buttons(["up", "right", "b"])
    asked = ask(FireAnswers(), no_down, fires)
    assert set(asked) == {("right",), ("up",), ("up", "right")}


NE_SHOT: tuple[Fired, ...] = (shot(NE),)


@pytest.mark.parametrize(
    ("answers", "crosses"),
    [
        ([(("up", "right"), {"b": NE_SHOT})] * 2, True),
        ([(("right", "up"), {"b": NE_SHOT})] * 2, True),
        ([(("up", "right"), {"b": NE_SHOT})], False),
        # Two in a row from one press are one asking's.
        ([(("up", "right"), {"b": NE_SHOT * 2})], False),
        # Two buttons at one moment: what passed by there may be neither's.
        ([(("up", "right"), {"a": NE_SHOT, "b": NE_SHOT})], False),
        # Once with each of two pairs.
        ([(("up", "right"), {"b": NE_SHOT}), (("up", "left"), {"b": (shot(NW),)})], False),
        # Diagonal, but not the way held; and straight with two held.
        ([(("up", "left"), {"b": NE_SHOT})] * 2, False),
        ([(("up", "right"), {"b": (shot(E),)})] * 2, False),
        # A diagonal shot from one direction alone: the weapon sprays.
        ([(("right",), {"b": NE_SHOT})] * 2, False),
        ([(("up", "right"), {"b": NE_SHOT})] * 2 + [(("right",), {"b": NE_SHOT})], False),
        # Another button's spray says nothing of this one.
        ([(("up", "right"), {"b": NE_SHOT})] * 2 + [(("right",), {"a": NE_SHOT})], True),
    ],
)
def test_what_shows_that_two_directions_make_a_diagonal(
    answers: list[tuple[Way, Said]], crosses: bool
) -> None:
    told = FireAnswers()
    for held, said in answers:
        told.told(held, said)
    assert told.crosses is crosses
    assert FireAnswers.from_dict(told.to_dict()).crosses is crosses


def lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if "diagonals" in r.getMessage()]


@pytest.mark.parametrize("walk", [None, False])
def test_a_diagonal_shot_gives_the_ai_the_diagonals_at_the_goes_end(
    lab: moves.Lab, caplog: pytest.LogCaptureFixture, walk: bool | None
) -> None:
    k = moves.first_connect(lab)
    k.diagonals = walk
    t = lab.training
    t.start(Mode.INDEPENDENT)
    assert t.step()
    agent = t.agent
    assert isinstance(agent, QLearningAgent)
    agent.table.row(State((("x", 0),)))[4] = 3.0
    caplog.set_level(logging.INFO, logger=moves.SERVICE)
    t.shooting.told(("up", "right"), {"b": NE_SHOT})
    t.shooting.told(("up", "right"), {"b": NE_SHOT})
    assert t.step()
    assert t.agent is not None and len(t.agent.space) == 15  # not in the middle of a go
    moves.play_to_the_end_of_a_go(t, 0)
    wide = t.agent
    assert isinstance(wide, QLearningAgent) and len(wide.space) == 27
    assert wide.table.value(State((("x", 0),)), 4) == 3.0
    said = [
        "With two directions held together a shot flew both ways at once, so the AI can "
        "now press diagonals (12 more moves)."
    ]
    assert lines(caplog) == said
    assert k.diagonals is True
    assert lab.knowledge is not None
    assert lab.knowledge.load(k.game_id).diagonals is True
    moves.play_to_the_end_of_a_go(t, 1)
    assert t.agent is wide and lines(caplog) == said  # once
    t.stop()


def test_one_diagonal_shot_settles_nothing(lab: moves.Lab) -> None:
    k = moves.first_connect(lab)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    assert t.step()
    t.shooting.told(("up", "right"), {"b": NE_SHOT})
    moves.play_to_the_end_of_a_go(t, 0)
    assert k.diagonals is None and t.agent is not None and len(t.agent.space) == 15
    t.stop()


def test_a_shot_outweighs_a_walk_that_says_no_at_the_same_goes_end(lab: moves.Lab) -> None:
    k = moves.first_connect(lab)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    assert t.step()
    moves.told(t, Crossed.ONE, 2)
    t.shooting.told(("up", "right"), {"b": NE_SHOT})
    t.shooting.told(("up", "right"), {"b": NE_SHOT})
    moves.play_to_the_end_of_a_go(t, 0)
    assert k.diagonals is True and t.agent is not None and len(t.agent.space) == 27
    t.stop()


def test_a_walk_that_said_no_stands_where_no_shot_says_otherwise(lab: moves.Lab) -> None:
    k = moves.first_connect(lab)
    k.diagonals = False
    t = lab.training
    t.start(Mode.INDEPENDENT)
    assert t.step()
    moves.told(t, Crossed.BOTH, 3)
    t.shooting.told(("right",), {"b": (shot(E),)})
    moves.play_to_the_end_of_a_go(t, 0)
    assert k.diagonals is False and t.agent is not None and len(t.agent.space) == 15
    t.stop()


def test_a_yes_is_not_taken_back(lab: moves.Lab) -> None:
    k = moves.first_connect(lab)
    k.diagonals = True
    t = lab.training
    t.start(Mode.INDEPENDENT)
    assert t.step()
    moves.told(t, Crossed.ONE, 2)
    moves.play_to_the_end_of_a_go(t, 0)
    assert k.diagonals is True
    t.stop()
