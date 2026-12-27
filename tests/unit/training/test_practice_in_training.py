"""T-1263: the app's training practises wherever a score pays for every rise."""

from __future__ import annotations

import logging
from typing import Any

import pytest

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.emulator.base import Capabilities
from retro_ai_lab.rewards.score_rises import SCORE_RISES_ID
from retro_ai_lab.training import TrainingService
from retro_ai_lab.training.practice import Practice, grey
from retro_ai_lab.ui.context import AppContext
from tests.unit.training import test_going_back_in_training as in_training
from tests.unit.training.test_going_back_in_training import Lab, walking_right
from tests.unit.training.test_lessons_in_training import a_go, the_score_pays

lab = in_training.lab  # the practice game behind the real services (pytest fixture)

SERVICE = "retro_ai_lab.training.service"


def practising(lab: Lab, monkeypatch: pytest.MonkeyPatch, **kw: Any) -> TrainingService:
    """Training that practises, on a game whose score pays."""
    kw.setdefault("max_steps", 30)
    t = lab.training(practise=True, **kw)
    lab.connect()
    the_score_pays(lab)
    walking_right(t, monkeypatch)
    return t


def test_goes_are_practice_while_the_score_row_pays(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    t = lab.training(max_steps=30, practise=True)
    lab.connect()
    walking_right(t, monkeypatch)
    with caplog.at_level(logging.INFO, logger=SERVICE):
        a_go(t)
        assert t.practice is None and not t.history[-1].result.own
        the_score_pays(lab)
        a_go(t)
        practice = t.practice
        assert isinstance(practice, Practice)
        paid = practice._score()
        assert paid is not None and paid.name == "Points"  # the app's own finding pays
        assert practice.waiting == t.history[-1].result.steps == 30
        assert t.history[-1].result.own
        a_go(t)
        assert t.practice is practice and practice.waiting == 60  # one round over the goes
        lab.rewards.dismiss(SCORE_RISES_ID)
        a_go(t)
        assert practice.waiting == 60 and not t.history[-1].result.own
    t.stop()
    lines = [r.getMessage() for r in caplog.records if r.name == SERVICE]
    assert sum("practises" in line for line in lines) == 1
    after = [line for line in lines if line.startswith("Practice after go")]
    assert after == [
        "Practice after go 2: 0 steps studied, 30 waiting for the next round.",
        "Practice after go 3: 0 steps studied, 60 waiting for the next round.",
    ]


def test_the_network_fits_the_screen_and_the_moves(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = practising(lab, monkeypatch)
    a_go(t)
    assert t.practice is not None and t.agent is not None
    policy = t.practice.policy
    screen = grey(lab.connection.call(lambda a: a.capture_frame()))
    assert (policy.shape, policy.moves) == (screen.shape, len(t.agent.space))
    t.stop()


def test_nothing_of_the_old_way_is_in_a_go_of_practice(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = practising(lab, monkeypatch, max_steps=120)
    assert t.agent is not None
    learned: list[object] = []
    monkeypatch.setattr(t.agent, "learn", lambda *a, **kw: learned.append(a))
    monkeypatch.setattr(t.agent, "choose", lambda state: pytest.fail("the old brain chose"))
    for _ in range(3):
        a_go(t)
        result = t.history[-1].result
        assert result.lessons == result.taught_steps == result.ways_sought == 0
        assert result.own and not result.handover
    assert learned == []
    runner = t._runner
    assert runner is not None and runner._way_out is not None  # that search still runs
    t.stop()


def test_a_handover_is_not_practised(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    t = practising(lab, monkeypatch, own_every=2)
    monkeypatch.setattr(t, "_way_is_stale", lambda: True)
    for _ in range(4):
        a_go(t)
    assert [(r.result.own, r.result.handover) for r in t.history] == [(True, 0)] * 4
    t.stop()


def test_off_or_without_a_screen_goes_are_as_before(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = lab.training(max_steps=20)
    lab.connect()
    the_score_pays(lab)
    walking_right(t, monkeypatch)
    a_go(t)
    assert t.practice is None and not t.history[-1].result.own
    t.stop()


def test_without_a_screen_it_does_not_practise(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    t = lab.training(max_steps=20, practise=True)
    lab.connect(
        capabilities=Capabilities(
            memory_read=True, input=True, frame_advance=True, save_states=True
        )
    )
    the_score_pays(lab)
    walking_right(t, monkeypatch)
    a_go(t)
    assert t.practice is None and not t.history[-1].result.own
    t.stop()


def test_it_practises_where_going_back_is_off(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    t = practising(lab, monkeypatch, ways_per_go=0)
    a_go(t)
    assert t.practice is not None and t.practice.waiting == 30
    t.stop()


def test_a_start_from_scratch_forgets_it(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    t = practising(lab, monkeypatch)
    a_go(t)
    was = t.practice
    t.stop()
    t.forget()
    assert t.practice is None
    walking_right(t, monkeypatch)
    a_go(t)
    assert t.practice is not None and t.practice is not was
    t.stop()


def test_new_moves_begin_a_new_network(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    t = practising(lab, monkeypatch)
    a_go(t)
    assert t.agent is not None and t.practice is not None
    was, wide = t.practice, t.agent.space.with_diagonals()
    assert len(wide) > len(t.agent.space)
    t._widen(wide)
    with caplog.at_level(logging.INFO, logger=SERVICE):
        a_go(t)
    assert t.practice is not None and t.practice is not was
    assert t.practice.policy.moves == len(wide)
    assert any("other moves" in r.getMessage() for r in caplog.records)
    t.stop()


def test_another_game_begins_without_it(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    t = practising(lab, monkeypatch)
    a_go(t)
    t.stop()
    lab.connection.disconnect()
    lab.connect()
    assert t.practice is None


def test_the_app_asks_for_it_and_a_plain_service_does_not(lab: Lab) -> None:
    assert lab.training().practises is False
    assert AppContext().training.practises is True
    with pytest.raises(ConfigurationError, match="practise must be True or False"):
        lab.training(practise=1)


def test_practice_is_set_between_goes(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    t = practising(lab, monkeypatch)
    assert t.step()
    assert t.episode is not None
    with pytest.raises(ConfigurationError, match="between goes"):
        t.episode.set_practice(None)
    t.stop()
