"""T-1272: a game that still pays after a lost life is not over.

On Boss's Smash T.V. every go of practice ended about 120 steps after a life lost, most
of them the first of four: what the buttons change there depends on what is on the
screen, and it was not as at the go's start. The score went on rising all the while.
"""

from __future__ import annotations

from typing import Any

import pytest

from retro_ai_lab.emulator.fake.toy_hopper import LAYOUT
from retro_ai_lab.training import EpisodeRunner
from retro_ai_lab.training.episode import OVER_ASK_EVERY, OVER_NOES, WHOLE_EVERY
from tests.unit.training import test_going_back as going_back
from tests.unit.training import test_practice_ends_with_the_game as ends
from tests.unit.training.test_going_back import Lab, steps
from tests.unit.training.test_light_steps import a_go
from tests.unit.training.test_practice_ends_with_the_game import lose
from tests.unit.training.test_practice_in_a_go import Hand, Told, screen_now

lab = going_back.lab  # the practice game behind the real services (pytest fixture)
asked = ends.asked  # the game answers "not as at the start", every time


def score(lab: Lab, r: EpisodeRunner, points: int) -> None:
    """The score is ``points`` after the next step."""
    lab.game._set_u16(LAYOUT.score, points)
    steps(r, 1)


def to_the_end(r: EpisodeRunner) -> int:
    while r.step():
        assert r.steps < 1000
    assert r.finish().ended_by == "game_over"
    return r.steps


@pytest.mark.parametrize("light", [True, False])
def test_a_rise_some_time_after_the_life_ends_the_asking(lab: Lab, asked: Any, light: bool) -> None:
    r, _ = a_go(lab, lab.move(), light=light)
    asked.runner = r
    steps(r, 5)
    lose(lab, r)
    steps(r, 2 * OVER_ASK_EVERY + WHOLE_EVERY)
    assert len(asked) == 2  # one more would have ended the go
    score(lab, r, 300)
    steps(r, 300)
    assert len(asked) == 2
    lost = lose(lab, r)  # the next life is asked about afresh
    assert to_the_end(r) >= lost + OVER_NOES * OVER_ASK_EVERY
    assert len(asked) == 2 + OVER_NOES


@pytest.mark.parametrize("light", [True, False])
def test_a_rise_soon_after_the_life_says_nothing(lab: Lab, asked: Any, light: bool) -> None:
    r, _ = a_go(lab, lab.move(), light=light)
    asked.runner = r
    lost = lose(lab, r)
    steps(r, OVER_ASK_EVERY - 2)
    score(lab, r, 300)
    assert r.steps == lost + OVER_ASK_EVERY - 1
    to_the_end(r)
    assert len(asked) == OVER_NOES


def test_from_the_fortieth_step_it_does(lab: Lab, asked: Any) -> None:
    r, _ = a_go(lab, lab.move(), light=False)
    asked.runner = r
    lose(lab, r)
    steps(r, OVER_ASK_EVERY - 1)
    score(lab, r, 300)
    steps(r, 200)
    assert asked == []


def test_a_score_that_only_stands_or_falls_says_nothing(lab: Lab, asked: Any) -> None:
    lab.game._set_u16(LAYOUT.score, 100)
    r, _ = a_go(lab, lab.move())
    asked.runner = r
    score(lab, r, 300)
    lose(lab, r)
    steps(r, OVER_ASK_EVERY + 5)
    score(lab, r, 200)  # points taken off, and won back: past the best of the go it is not
    score(lab, r, 300)
    to_the_end(r)
    assert len(asked) == OVER_NOES


def test_practice_tells_of_the_last_step_alone(lab: Lab) -> None:
    practice = Told(Hand(screen_now(lab).shape, 0))
    assert not practice.rose
    told = []
    for points in (0, 20, 20, 40, None):
        practice.shown(lab.connection.call(lambda a: a.capture_frame()))
        practice.settled(points, lost=False)
        told.append(practice.rose)
    assert told == [False, True, False, True, False]
