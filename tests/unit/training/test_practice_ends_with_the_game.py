"""T-1266: a go of practice ends soon after the game is over."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from retro_ai_lab.core import EmulatorError
from retro_ai_lab.emulator.fake.toy_hopper import LAYOUT
from retro_ai_lab.training import EpisodeRunner, episode
from retro_ai_lab.training.episode import OVER_ASK_EVERY, OVER_NOES, WHOLE_EVERY
from retro_ai_lab.training.practice import Practice
from retro_ai_lab.understanding.knowledge import Encoding, Variable
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import Lab, steps
from tests.unit.training.test_light_steps import a_go
from tests.unit.training.test_practice_in_a_go import SCORE, Hand, Told, screen_now

lab = going_back.lab  # the practice game behind the real services (pytest fixture)

START = frozenset({("ram", 1), ("ram", 2)})
ELSE = frozenset({("ram", 9)})


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The steps the game was asked at; ``answers`` on it say what it answered, the last
    one again and again."""

    class Asked(list[int]):
        answers: tuple[frozenset[tuple[str, int]], ...] = (ELSE,)
        start = START
        runner: EpisodeRunner

    out = Asked()

    def moves_here(*a: Any) -> frozenset[tuple[str, int]]:
        out.append(out.runner.steps)
        answer, *later = out.answers
        out.answers = tuple(later) or (answer,)
        return answer

    monkeypatch.setattr(episode, "moves_here", moves_here)
    monkeypatch.setattr(EpisodeRunner, "_start_noted_late", lambda self: out.start)
    return out


def lose(lab: Lab, r: EpisodeRunner) -> int:
    """One life goes on the next step; the step it went on."""
    lab.game._ram[LAYOUT.lives] -= 1
    steps(r, 1)
    assert r._setbacks >= 1
    return r.steps


@pytest.mark.parametrize("light", [True, False])
def test_a_go_ends_when_the_buttons_no_longer_do_what_they_did(
    lab: Lab, asked: Any, light: bool
) -> None:
    r, practice = a_go(lab, lab.move(), light=light)
    asked.runner = r
    steps(r, 5)
    lost = lose(lab, r)
    while r.step():
        assert r.steps < 300
    assert r.finish().ended_by == "game_over"
    assert len(asked) == OVER_NOES
    for i, step in enumerate(asked, 1):
        assert 0 <= step - (lost + i * OVER_ASK_EVERY) < (WHOLE_EVERY if light else 1)
    assert practice.waiting == asked[-1]  # what it had played is kept to learn from


def test_a_life_that_is_not_the_last_is_asked_about_once(lab: Lab, asked: Any) -> None:
    asked.answers = (ELSE, START, ELSE)
    r, _ = a_go(lab, lab.move())
    asked.runner = r
    lose(lab, r)
    steps(r, 200)
    assert len(asked) == 2  # no, then yes: it is played on
    lose(lab, r)
    while r.step():
        assert r.steps < 500
    assert len(asked) == 2 + OVER_NOES
    assert r.finish().ended_by == "game_over"


def test_another_life_lost_begins_the_asking_again(lab: Lab, asked: Any) -> None:
    r, _ = a_go(lab, lab.move())
    asked.runner = r
    lose(lab, r)
    steps(r, 2 * OVER_ASK_EVERY + WHOLE_EVERY)
    assert len(asked) == 2
    lost = lose(lab, r)
    while r.step():
        pass
    assert len(asked) == 2 + OVER_NOES and asked[2] >= lost + OVER_ASK_EVERY


def test_nothing_is_asked_without_a_life_lost_or_a_start_to_hold_it_against(
    lab: Lab, asked: Any
) -> None:
    r, _ = a_go(lab, lab.move())
    asked.runner = r
    steps(r, 100)
    asked.start = frozenset()
    lose(lab, r)
    steps(r, 200)
    assert asked == []


def test_the_next_go_is_not_asked_about_the_last_one_s_life(lab: Lab, asked: Any) -> None:
    r, _ = a_go(lab, lab.move(), max_steps=20)
    asked.runner = r
    lose(lab, r)
    while r.step():
        pass
    r.finish()
    r._max_steps = 200
    r.begin()
    steps(r, 150)
    assert asked == []


def test_a_new_game_ends_the_go(lab: Lab, asked: Any) -> None:
    lab.game._set_u16(LAYOUT.score, 50)
    r, practice = a_go(lab, lab.move())
    steps(r, 2)
    lab.game._set_u16(LAYOUT.score, 300)
    steps(r, 1)
    lab.game._set_u16(LAYOUT.score, 100)  # points taken off are no new game
    steps(r, 1)
    lab.game._set_u16(LAYOUT.score, 0)
    assert not r.step()
    assert r.steps == 5 and r.finish().ended_by == "game_over"
    assert practice.heard[-1] == (False, False)


def test_a_score_that_never_rose_is_no_new_game(lab: Lab, asked: Any) -> None:
    lab.game._set_u16(LAYOUT.score, 50)
    r, _ = a_go(lab, lab.move())
    steps(r, 2)
    lab.game._set_u16(LAYOUT.score, 0)
    steps(r, 20)


def test_a_new_game_is_told_of_the_last_step_alone(lab: Lab) -> None:
    practice = Practice(Hand(screen_now(lab).shape, 0))
    told = []
    for points in (0, 20, 0, None, 5):
        practice.shown(lab.connection.call(lambda a: a.capture_frame()))
        practice.settled(points, lost=False)
        told.append(practice.new_game)
    assert told == [False, False, True, False, False]


@pytest.mark.parametrize(
    "other", [replace(SCORE, offset=SCORE.offset + 2), replace(SCORE, encoding=Encoding.U8)]
)
def test_another_value_for_the_score_counts_from_where_it_is(lab: Lab, other: Variable) -> None:
    """T-1268: the app changes its mind in the middle of a go about what the score is."""
    paying = [SCORE]
    practice = Told(Hand(screen_now(lab).shape, 0))
    practice._score = lambda: paying[0]
    ended = []
    for score, points in (
        (SCORE, 10),
        (SCORE, 50),
        (other, 5),  # not a new game
        (other, 6),
        (SCORE, 90),  # nor has the first one risen by the time it is taken again
        (SCORE, 91),
        (SCORE, 90),
    ):
        paying[0] = score
        practice.shown(lab.connection.call(lambda a: a.capture_frame()))
        practice.settled(points, lost=False)
        ended.append(practice.new_game)
    assert [rose for rose, _ in practice.heard] == [False, True, False, True, False, True, False]
    assert ended == [False] * 6 + [True]


def test_a_go_that_is_not_practice_is_as_before(lab: Lab, asked: Any) -> None:
    r, _ = a_go(lab, lab.move())
    r._practises = r._light = False
    asked.runner = r
    lab.agent.walk = lab.move()
    lab.game._set_u16(LAYOUT.score, 300)
    steps(r, 1)
    lose(lab, r)
    lab.game._set_u16(LAYOUT.score, 0)
    steps(r, 200)
    assert asked == []


def test_a_link_that_drops_while_it_asks_ends_the_go(
    lab: Lab, asked: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    r, _ = a_go(lab, lab.move())
    asked.runner = r
    lose(lab, r)

    def gone(*a: Any) -> None:
        raise EmulatorError("gone")

    monkeypatch.setattr(episode, "moves_here", gone)
    while r.step():
        assert r.steps < 100
    assert r.finish().ended_by == "disconnected"
