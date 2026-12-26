"""T-1247: the app's training has lessons, keeps what they taught and races with it."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from random import Random

import numpy as np
import pytest

from retro_ai_lab.emulator.fake.toy_hopper import LAYOUT
from retro_ai_lab.learning import QLearningAgent, Settings
from retro_ai_lab.learning.actions import ActionSpace
from retro_ai_lab.learning.pupil import Pupil
from retro_ai_lab.rewards.score_rises import SCORE_RISES_ID, score_rises_behaviour
from retro_ai_lab.storage.brains import BrainStore
from retro_ai_lab.training import Brain, TrainingService, episode
from retro_ai_lab.training.brain import saved_pupil
from retro_ai_lab.training.taught import Taught
from retro_ai_lab.understanding.knowledge import VariableKind
from tests.unit.training import test_going_back_in_training as in_training
from tests.unit.training.test_going_back_in_training import SURE, Lab, walking_right
from tests.unit.training.test_taught import sure

lab = in_training.lab  # the practice game behind the real services (pytest fixture)

LOG = "retro_ai_lab.training"


def with_lessons(p: Pupil, count: int = 40) -> Pupil:
    """``p`` once it has had some."""
    dice = np.random.default_rng(0)
    for _ in range(count):
        p.told(dice.random(p.inputs), {0: 1.0, 1: 0.0}, 0)
    p.study()
    return p


def the_score_pays(lab: Lab) -> None:
    """A score the AI knows of, and the row that pays every rise of it."""
    k = lab.discovery.knowledge
    assert k is not None and lab.rewards.profile is not None
    score = k.propose("ram", LAYOUT.score, kind=VariableKind.SCORE, name="Points", evidence=SURE)
    lab.rewards.profile.add(score_rises_behaviour(score, "Points"))


def standing(t: TrainingService, monkeypatch: pytest.MonkeyPatch) -> None:
    """Start training with a brain that does nothing: no life goes, no way is played."""
    walking_right(t, monkeypatch)
    monkeypatch.setattr(t.agent, "choose", lambda state: 0)


def a_go(t: TrainingService) -> None:
    gone = t.episodes
    while t.episodes == gone:
        assert t.step()


def asked(monkeypatch: pytest.MonkeyPatch, *, tells: bool = True) -> list[dict[str, object]]:
    """Every lesson asked from here on, answered without playing: that the first move
    tried was the best, or with ``tells`` off that they all came to the same."""
    out: list[dict[str, object]] = []

    def lesson(connection: object, slot: str, space: ActionSpace, **kw: object) -> dict[int, float]:
        out.append(kw)
        return {m: float(tells and m == kw["moves"][0]) for m in kw["moves"]}  # type: ignore[index]

    monkeypatch.setattr(episode, "lesson", lesson)
    return out


def test_goes_have_lessons_while_the_score_row_pays(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    lessons = asked(monkeypatch)
    t = lab.training(max_steps=60)
    lab.connect()
    walking_right(t, monkeypatch)
    a_go(t)
    assert lessons == []  # no row, no lessons
    the_score_pays(lab)
    with caplog.at_level(logging.INFO, logger=LOG):
        a_go(t)
    assert lessons and lessons[0]["score"].name == "Points"  # type: ignore[attr-defined]
    had = t.history[-1].result.lessons
    assert had == len(lessons) and t.pupil is not None and t.pupil.lessons == had
    assert any(f", had {had} lesson" in r.getMessage() for r in caplog.records)
    assert f"Lessons after go 2: {t.pupil.describe()}" in [r.getMessage() for r in caplog.records]
    assert lab.rewards.profile is not None
    lab.rewards.dismiss(SCORE_RISES_ID)  # the person takes it away
    lessons.clear()
    a_go(t)
    assert lessons == []
    t.stop()


def test_no_lessons_where_going_back_is_off(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    lessons = asked(monkeypatch)
    t = lab.training(max_steps=40, ways_per_go=0)
    lab.connect()
    the_score_pays(lab)
    walking_right(t, monkeypatch)
    a_go(t)
    assert lessons == []
    t.stop()


def test_a_trusted_learner_plays_and_the_log_says_when_it_begins_and_stops(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    asked(monkeypatch, tells=False)
    t = lab.training(max_steps=40)
    lab.connect()
    the_score_pays(lab)
    standing(t, monkeypatch)
    pupil = t.pupil
    assert pupil is not None
    monkeypatch.setattr(pupil, "study", lambda: None)
    monkeypatch.setattr(pupil, "choose", lambda row: 0)
    said = []
    for trusted in (False, True, True, False, False):
        pupil._trusted = trusted
        caplog.clear()
        with caplog.at_level(logging.INFO, logger=LOG):
            a_go(t)
        text = " ".join(r.getMessage() for r in caplog.records)
        said.append(("has proved better" in text, "no longer does better" in text))
        assert (t.history[-1].result.taught_steps > 0) == trusted
    nothing = (False, False)
    assert said == [nothing, (True, False), nothing, (False, True), nothing]
    t.stop()


# ---------------------------------------------------------------- kept with the AI


def test_what_lessons_taught_is_saved_and_picked_up(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = BrainStore(tmp_path / "b")
    t = lab.training(store=store)
    lab.connect()
    brain = t.brain()
    assert brain is not None and "lessons" not in brain.to_dict()  # none had yet
    assert t.pupil is not None
    with_lessons(t.pupil)
    t.pupil._trusted = True
    values = t.pupil.values(np.zeros(t.pupil.inputs))
    assert t.save() is not None
    lab.connection.disconnect()
    lab.connect()
    again = t.pupil
    assert again.lessons == 40 and again.trusted and t.agent is not None
    assert again.values(np.zeros(again.inputs)) == pytest.approx(values, abs=1e-4)
    # It led before the app was closed: nothing new to say.
    with caplog.at_level(logging.INFO, logger=LOG):
        monkeypatch.setattr(again, "study", lambda: None)
        asked(monkeypatch, tells=False)
        the_score_pays(lab)
        walking_right(t, monkeypatch)
        a_go(t)
    assert t.history[-1].result.taught_steps
    assert not any("has proved better" in r.getMessage() for r in caplog.records)
    t.stop()
    # From scratch is from scratch.
    t.forget()
    assert t.pupil.lessons == 0 and not t.pupil.trusted
    assert t.pupil.space is t.agent.space


def test_a_record_that_can_t_be_used_is_left_out(caplog: pytest.LogCaptureFixture) -> None:
    space = ActionSpace.from_buttons(episode_buttons())
    agent = QLearningAgent(space, Settings(), seed=1)
    pupil = with_lessons(Pupil(space, seed=1), 3)
    data = json.loads(json.dumps(Brain("g", agent, pupil=pupil).to_dict()))
    kept = Brain.from_dict(data, space=space)
    assert kept.pupil is not None and kept.pupil.lessons == 3
    assert caplog.records == []
    for bad in ({**data["lessons"], "rows": "?"}, "lessons", [1]):
        caplog.clear()
        brain = Brain.from_dict({**data, "lessons": bad}, space=space)
        assert brain.pupil is None and brain.agent.space == space
        assert ["from lessons" in r.getMessage() for r in caplog.records] == [True]
    caplog.clear()
    del data["lessons"]  # saved before there were any
    assert saved_pupil(data, space) is None and caplog.records == []


def episode_buttons() -> list[object]:
    from retro_ai_lab.emulator.fake.toy_hopper import BUTTONS

    return list(BUTTONS)


def test_new_moves_keep_the_lessons(lab: Lab) -> None:
    t = lab.training()
    lab.connect()
    assert t.pupil is not None and t.space is not None
    with_lessons(t.pupil)
    t.pupil._trusted = True
    wide = t.space.with_diagonals()
    assert len(wide) > len(t.space)
    t._widen(wide)
    assert t.pupil.lessons == 40 and t.pupil.space == wide
    assert not t.pupil.trusted and not t._lessons_lead


# ---------------------------------------------------------------- races


def test_in_a_race_each_plays_by_its_own_lessons(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    lessons = asked(monkeypatch)
    t = lab.training(max_steps=60)
    lab.connect()
    the_score_pays(lab)
    walking_right(t, monkeypatch)
    a_go(t)  # it finds itself on the screen
    t.stop()
    lessons.clear()
    assert t.space is not None and t.pupil is not None
    jump = t.space.index_of(["a"])
    entrants = [(n, QLearningAgent(t.space, Settings(), seed=1)) for n in ("A", "B")]
    pupil = sure(Pupil(ActionSpace.from_buttons(episode_buttons())), jump)  # type: ignore[arg-type]
    before = (t.pupil.lessons, t.pupil)
    results = t.compete(entrants, goes=2, max_steps=20, pupils={"A": pupil})
    assert [r.taught_steps for r in results["A"]] == [19, 19]
    assert [r.taught_steps for r in results["B"]] == [0, 0]
    assert lessons == [] and pupil.lessons == 0
    assert pupil.space is entrants[0][1].space  # which knows the buttons that do nothing
    assert (t.pupil.lessons, t.pupil) == before


def test_the_moves_it_leaves_out_are_those_of_the_ai_s_own_space(lab: Lab) -> None:
    t = lab.training()
    lab.connect()
    assert t.pupil is not None and t.agent is not None
    t._use_pupil(Pupil(ActionSpace.from_buttons(episode_buttons()), seed=1))  # type: ignore[arg-type]
    taught = t._taught()
    assert isinstance(taught, Taught) and t.pupil.space is t.agent.space
    t.agent.space.rest(["b"])
    dice = Random(1)
    assert all(
        t.pupil.choose(np.array([dice.random() for _ in range(t.pupil.inputs)]))
        in t.agent.space.live
        for _ in range(30)
    )
