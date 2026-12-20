"""T-1201: a go is never handed over at or past the step where the way ends the game.

On Boss's PC (20 Dec, stage 3d) Balloon Fight's way was 3,850 steps long and, played
under the real life count, ended the game at step 464. Handovers drawn along all of
it mostly lay past 464: 19 of 21 handed-over goes reached the game over still on the
way, and the AI never played. A go that played only the way and ended by the game
starting over says where the way ends the game; handovers are drawn before that.
"""

from __future__ import annotations

import dataclasses
import logging

import pytest

from retro_ai_lab.training import TrainingService
from retro_ai_lab.training.episode import EpisodeResult
from retro_ai_lab.training.route import Route
from retro_ai_lab.training.service import OWN_EVERY
from tests.unit.training import test_going_back_in_training as in_training
from tests.unit.training.test_going_back_in_training import Lab, walking_right
from tests.unit.training.test_handover_in_training import stale_from
from tests.unit.training.test_remembered_way_in_training import goes

lab = in_training.lab  # the practice game behind the real services (pytest fixture)

SERVICE = "retro_ai_lab.training.service"


class Dice:
    """Throws the top of the range asked for, and notes each range."""

    def __init__(self) -> None:
        self.asked: list[tuple[int, int]] = []

    def randint(self, a: int, b: int) -> int:
        self.asked.append((a, b))
        return b


def with_a_way(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> tuple[TrainingService, Dice]:
    t = lab.training(own_every=OWN_EVERY)
    lab.connect()
    walking_right(t, monkeypatch)
    stale_from(monkeypatch, t, 0)
    goes(t, 1)
    assert t.remembered >= 20
    dice = Dice()
    monkeypatch.setattr(t, "_handover_dice", dice)
    return t, dice


def ended(t: TrainingService, steps: int, by: str = "game_over") -> EpisodeResult:
    return dataclasses.replace(t.history[-1].result, steps=steps, ended_by=by)


def test_a_way_that_ends_the_game_is_handed_over_before_it(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    t, dice = with_a_way(lab, monkeypatch)
    way = t.remembered
    assert t._next_handover("handover") == way - 1
    caplog.set_level(logging.INFO, logger=SERVICE)
    t._note_way_over(ended(t, 12), own_steps=0)
    assert t._next_handover("handover") == 11
    assert t._next_handover("handover") == 11
    assert dice.asked == [(1, way - 1), (1, 11), (1, 11)]
    assert t._next_handover("route") == 0 and t._next_handover("own") == 0
    said = [r.getMessage() for r in caplog.records if "ends the game" in r.getMessage()]
    assert said == [
        "The way the AI remembers ends the game at step 12, so goes are handed over before it."
    ]
    t._note_way_over(ended(t, 12), own_steps=0)  # the same again: said once
    assert len([r for r in caplog.records if "ends the game" in r.getMessage()]) == 1
    t.stop()


def test_a_reset_counts_and_other_endings_do_not(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    t, _ = with_a_way(lab, monkeypatch)
    way = t.remembered
    for by in ("no_gain", "max_steps", "stopped", "stuck"):
        t._note_way_over(ended(t, 9, by), own_steps=0)
    t._note_way_over(ended(t, 9), own_steps=3)  # the brain played: the way did not end it
    assert t._next_handover("handover") == way - 1
    t._note_way_over(ended(t, 9, "reset"), own_steps=0)
    assert t._next_handover("handover") == 8
    t.stop()


def test_a_changed_way_drops_the_note(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    t, _ = with_a_way(lab, monkeypatch)
    t._note_way_over(ended(t, 9), own_steps=0)
    assert t._next_handover("handover") == 8
    longer = (*t._route.moves, 0, 0)
    monkeypatch.setattr(Route, "moves", property(lambda self: longer))
    assert t._next_handover("handover") == len(longer) - 1
    t.stop()


def test_a_game_over_at_once_hands_over_at_the_first_step(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    t, _ = with_a_way(lab, monkeypatch)
    for at in (1, 2):
        t._note_way_over(ended(t, at), own_steps=0)
        assert t._next_handover("handover") == 1
    t.stop()


def test_a_real_go_that_ends_on_the_way_is_noted(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    """Through the end of a go: the service hands each go's end to the note."""
    t, _ = with_a_way(lab, monkeypatch)
    noted: list[tuple[str, int]] = []
    real = TrainingService._note_way_over

    def noting(self: TrainingService, result: EpisodeResult, *, own_steps: int) -> None:
        noted.append((result.ended_by, own_steps))
        real(self, result, own_steps=own_steps)

    monkeypatch.setattr(TrainingService, "_note_way_over", noting)
    goes(t, 1)
    assert len(noted) == 1
    assert noted[0][0] == t.history[-1].result.ended_by
    t.stop()
