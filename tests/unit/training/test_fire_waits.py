"""T-1220: after an asking that shows no shot, the next one waits twice as long."""

from __future__ import annotations

import pytest

from retro_ai_lab.training import episode
from retro_ai_lab.training.episode import FIRE_EVERY, FIRE_WAIT_MOST, HELD_AT, EpisodeRunner
from retro_ai_lab.training.shooting import FireAnswers
from tests.unit.training import test_fire_answers as answers
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_diagonals_asked import seen
from tests.unit.training.test_fire_answers import Asked, Said, shot
from tests.unit.training.test_held_asked import go, play

lab = going_back.lab  # the practice game behind the real services (pytest fixture)
watched = answers.watched  # the same, taught its game (pytest fixture)

E = 0
NOTHING: Said = {"a": (), "b": ()}
SHOT: Said = {"a": (), "b": (shot(E),)}
UNREAD: Said = {}


class Scripted(Asked):
    """Answers each asking in turn, and with the last answer from there on."""

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, lab: going_back.Lab, script: list[Said]
    ) -> None:
        super().__init__(monkeypatch, lab, None)
        self.script = list(script)

    def __call__(
        self, connection: object, slot: str, buttons: object, toward: object, **kw: object
    ) -> object:
        self.answer = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        return super().__call__(connection, slot, buttons, toward, **kw)


def fires() -> FireAnswers:
    """A game that was seen to fire, once."""
    told = FireAnswers()
    told.told(("right",), SHOT)
    assert told.any
    return told


def standing(lab: going_back.Lab, told: FireAnswers, steps: int) -> EpisodeRunner:
    """A go of up to ``steps`` whose player stands where it starts."""
    r = go(lab, None, watch=seen(lab), shooting=told, max_steps=steps)
    stand(lab, steps)
    return r


def stand(lab: going_back.Lab, steps: int) -> None:
    lab.agent.script.clear()
    lab.agent.script.extend([lab.move()] * steps)


def asked_at(r: EpisodeRunner, lab: going_back.Lab, asked: Asked, steps: int) -> list[int]:
    """The steps of the next ``steps`` before which the game was asked."""
    at = []
    for i in range(steps):
        was = len(asked.calls)
        play(r, lab, 1)
        if len(asked.calls) != was:
            at.append(i)
    return at


def test_askings_that_see_nothing_come_further_and_further_apart(
    watched: going_back.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab = watched
    assert (HELD_AT, FIRE_EVERY, FIRE_WAIT_MOST) == (60, 60, 960)
    asked = Scripted(monkeypatch, lab, [NOTHING])
    r = standing(lab, fires(), 1000)
    assert asked_at(r, lab, asked, 910) == [60, 180, 420, 900]


def test_the_wait_has_an_end(watched: going_back.Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    lab = watched
    monkeypatch.setattr(episode, "FIRE_WAIT_MOST", 240)
    asked = Scripted(monkeypatch, lab, [NOTHING])
    r = standing(lab, fires(), 1000)
    assert asked_at(r, lab, asked, 910) == [60, 180, 420, 660, 900]


def test_an_asking_that_could_not_be_read_counts_as_seeing_nothing(
    watched: going_back.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab = watched
    asked = Scripted(monkeypatch, lab, [UNREAD])
    r = standing(lab, fires(), 500)
    assert asked_at(r, lab, asked, 430) == [60, 180, 420]


def test_an_asking_that_sees_a_shot_puts_the_wait_back(
    watched: going_back.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab = watched
    asked = Scripted(monkeypatch, lab, [NOTHING, NOTHING, SHOT, NOTHING, SHOT, SHOT, NOTHING])
    r = standing(lab, fires(), 800)
    #       nothing, nothing, shot, nothing, shot, shot, nothing, nothing
    assert asked_at(r, lab, asked, 790) == [60, 180, 420, 480, 600, 660, 720]


def test_a_new_go_asks_at_its_step_sixty_again(
    watched: going_back.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab = watched
    asked = Scripted(monkeypatch, lab, [NOTHING])
    r = standing(lab, fires(), 500)
    assert asked_at(r, lab, asked, 200) == [60, 180]
    r.finish()
    lab.game.reset()
    stand(lab, 500)
    r.begin()
    assert asked_at(r, lab, asked, 200) == [60, 180]


def test_a_game_that_has_shown_no_shot_is_asked_every_sixty_steps(
    watched: going_back.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab = watched
    asked = Scripted(monkeypatch, lab, [NOTHING, UNREAD, NOTHING, SHOT, NOTHING, NOTHING])
    r = standing(lab, FireAnswers(), 500)
    # Every 60 until the first shot is seen, and from it on as in a game that fires.
    assert asked_at(r, lab, asked, 490) == [60, 120, 180, 240, 300, 420]
