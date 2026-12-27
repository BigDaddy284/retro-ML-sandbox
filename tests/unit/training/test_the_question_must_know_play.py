"""T-1275: a question that does not know play when it sees it does not end a go.

On Boss's Smash T.V. the game was asked after each life lost whether its buttons still did
what they do where the go began, and said no 319 times in 324 goes: 309 of them had lives
left. What the buttons change there is never as at the start, in play or out of it.
"""

from __future__ import annotations

from typing import Any

import pytest

from retro_ai_lab.core import EmulatorError
from retro_ai_lab.services.experiments import ExperimentHarness
from retro_ai_lab.training import EpisodeRunner, episode
from retro_ai_lab.training.episode import OVER_ASK_EVERY, OVER_NOES, PLAY_ASKS, WHOLE_EVERY
from tests.unit.training import test_going_back as going_back
from tests.unit.training import test_practice_ends_with_the_game as ends
from tests.unit.training.test_a_game_that_pays_is_not_over import score, to_the_end
from tests.unit.training.test_going_back import Lab, steps
from tests.unit.training.test_light_steps import a_go
from tests.unit.training.test_practice_ends_with_the_game import ELSE, START, lose

lab = going_back.lab  # the practice game behind the real services (pytest fixture)
asked = ends.asked  # what the game answers, and the steps it was asked at


def rises(lab: Lab, r: EpisodeRunner, times: int, *, first: int = 100) -> None:
    """The score rises every ``OVER_ASK_EVERY`` steps, so many times."""
    for i in range(times):
        steps(r, OVER_ASK_EVERY - 1)
        score(lab, r, first + 10 * i)


def again(r: EpisodeRunner) -> None:
    r.finish()
    r.begin()


@pytest.mark.parametrize("light", [True, False])
def test_a_no_in_the_middle_of_play_and_it_ends_no_go(lab: Lab, asked: Any, light: bool) -> None:
    r, _ = a_go(lab, lab.move(), light=light)
    asked.runner = r
    rises(lab, r, 1)
    steps(r, 1)
    assert asked == [OVER_ASK_EVERY]  # right after the rise
    lose(lab, r)
    steps(r, 400)
    assert len(asked) == 1


def test_it_is_ignored_in_the_goes_after_too(lab: Lab, asked: Any) -> None:
    r, _ = a_go(lab, lab.move())
    asked.runner = r
    rises(lab, r, 2)
    steps(r, 1)  # once it has failed it is not tried out again
    again(r)
    lose(lab, r)
    steps(r, 300)
    assert len(asked) == 1


def test_a_start_elsewhere_is_asked_about_afresh(lab: Lab, asked: Any) -> None:
    harness = ExperimentHarness(lab.connection, slot="spot")
    harness.checkpoint()
    r, _ = a_go(lab, lab.move(), harness=harness)
    asked.runner = r
    rises(lab, r, 2)
    harness.checkpoint()
    again(r)
    steps(r, 5)  # the memory settles after the save is loaded
    lose(lab, r)
    to_the_end(r)
    assert len(asked) == 1 + OVER_NOES


def test_one_no_among_yeses_is_enough(lab: Lab, asked: Any) -> None:
    asked.answers = (START, ELSE)
    r, _ = a_go(lab, lab.move())
    asked.runner = r
    rises(lab, r, 2)
    lose(lab, r)
    steps(r, 300)
    assert len(asked) == 2


def test_where_it_knows_play_the_go_ends_as_before(lab: Lab, asked: Any) -> None:
    asked.answers = (START,) * PLAY_ASKS + (ELSE,)
    r, _ = a_go(lab, lab.move())
    asked.runner = r
    rises(lab, r, PLAY_ASKS + 3)
    assert len(asked) == PLAY_ASKS  # and it is asked no oftener than that
    lost = lose(lab, r)
    assert to_the_end(r) < lost + OVER_NOES * (OVER_ASK_EVERY + WHOLE_EVERY)


def test_rises_close_together_are_one_moment(lab: Lab, asked: Any) -> None:
    asked.answers = (START,)
    r, _ = a_go(lab, lab.move())
    asked.runner = r
    score(lab, r, 10)  # where the go has just begun it is as at the start, of course
    steps(r, OVER_ASK_EVERY - 2)
    for points in (20, 30, 40):
        score(lab, r, points)
    steps(r, OVER_ASK_EVERY - 5)
    assert asked == [OVER_ASK_EVERY]
    rises(lab, r, 1, first=50)
    steps(r, 1)
    assert len(asked) == 2


def test_after_a_life_lost_a_rise_is_no_proof_of_play(lab: Lab, asked: Any) -> None:
    r, _ = a_go(lab, lab.move())
    asked.runner = r
    steps(r, OVER_ASK_EVERY)
    lose(lab, r)
    score(lab, r, 100)
    to_the_end(r)
    assert len(asked) == OVER_NOES


def test_with_no_start_to_hold_it_against_nothing_is_asked(lab: Lab, asked: Any) -> None:
    asked.start = frozenset()
    r, _ = a_go(lab, lab.move())
    asked.runner = r
    rises(lab, r, 3)
    steps(r, 1)
    assert asked == []


def test_each_go_counts_its_own_steps(lab: Lab, asked: Any) -> None:
    asked.answers = (START,)
    r, _ = a_go(lab, lab.move())
    asked.runner = r
    for points in (100, 200):
        rises(lab, r, 1, first=points)
        steps(r, 1)
        again(r)
    assert asked == [OVER_ASK_EVERY] * 2


def test_a_rise_from_before_practice_stopped_is_none(lab: Lab, asked: Any) -> None:
    r, _ = a_go(lab, lab.move())
    asked.runner = r
    rises(lab, r, 1)
    r._practises = r._light = False  # a screen came that could not be shown to it
    lab.agent.walk = lab.move()
    steps(r, 50)
    assert asked == []


def test_a_go_that_is_not_practice_is_asked_nothing(lab: Lab, asked: Any) -> None:
    r, _ = a_go(lab, lab.move())
    r._practises = r._light = False
    asked.runner = r
    lab.agent.walk = lab.move()
    rises(lab, r, 2)
    assert asked == []


def test_a_link_that_drops_while_it_asks_ends_the_go(
    lab: Lab, asked: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    r, _ = a_go(lab, lab.move())
    asked.runner = r
    rises(lab, r, 1)

    def gone(*a: Any) -> None:
        raise EmulatorError("gone")

    monkeypatch.setattr(episode, "moves_here", gone)
    assert not r.step()
    assert r.finish().ended_by == "disconnected"
