"""T-1264: what practice learned is saved with the AI, picked up again and raced."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.emulator.fake.toy_hopper import BUTTONS, LAYOUT
from retro_ai_lab.learning import QLearningAgent, Settings
from retro_ai_lab.learning.actions import ActionSpace
from retro_ai_lab.learning.policy import Policy
from retro_ai_lab.storage.brains import BrainStore
from retro_ai_lab.training import Brain, TrainingService, practice
from retro_ai_lab.training.brain import saved_network
from retro_ai_lab.understanding.knowledge import VariableKind
from tests.unit.training import test_going_back_in_training as in_training
from tests.unit.training.test_going_back_in_training import SURE, Lab, walking_right
from tests.unit.training.test_lessons_in_training import a_go
from tests.unit.training.test_practice_in_training import practising

lab = in_training.lab  # the practice game behind the real services (pytest fixture)

LOG = "retro_ai_lab.training"
SPACE = ActionSpace.from_buttons(list(BUTTONS))


def leaning(network: Policy, move: int) -> Policy:
    """``network`` once it is all but sure of one move."""
    twin = Policy.from_dict(network.to_dict())
    twin.weights["moves"][...] = 0
    twin.weights["moves_0"][...] = 0
    twin.weights["moves_0"][move] = 30
    return twin


def studied(shape: tuple[int, int] = (40, 40), moves: int = len(SPACE)) -> Policy:
    network = Policy(shape, moves, seed=3)
    network._steps = 1024
    return network


def chances(network: Any) -> Any:
    rows, columns = network.shape
    pictures = np.arange(4 * rows * columns, dtype=np.uint8).reshape(1, 4, rows, columns)
    return network.look(pictures)[0]


def practised(lab: Lab, monkeypatch: pytest.MonkeyPatch, **kw: Any) -> TrainingService:
    """Training that has studied one short round."""
    monkeypatch.setattr(practice, "ROUND", 256)
    t = practising(lab, monkeypatch, max_steps=150, **kw)
    for _ in range(2):
        a_go(t)
    assert t.practice is not None and t.practice.policy.steps == 256
    return t


def test_it_goes_on_where_it_stopped(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    t = practised(lab, monkeypatch, store=BrainStore(tmp_path / "b"))
    was = chances(t.practice.policy)  # type: ignore[union-attr]
    t.stop()
    lab.connection.disconnect()
    lab.connect()
    assert t.practice is not None and t.practice.policy.steps == 256
    assert t.practice.waiting == 0
    assert np.array_equal(chances(t.practice.policy), was)
    kept = t.practice
    walking_right(t, monkeypatch)
    assert lab.rewards.paid_score() is None
    assert lab.discovery.knowledge is not None
    lab.discovery.knowledge.propose(
        "ram", LAYOUT.score, kind=VariableKind.SCORE, name="Points", evidence=SURE
    )
    a_go(t)
    assert t.practice is kept and kept.waiting == 150
    assert kept._score() is not None
    t.stop()
    t.forget()
    lab.connection.disconnect()
    lab.connect()
    assert t.practice is None  # from scratch is from scratch


def test_a_brain_without_study_is_saved_as_before(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = practising(lab, monkeypatch)
    a_go(t)
    brain = t.brain()
    assert brain is not None and brain.network is None and "network" not in brain.to_dict()
    t.stop()


def test_a_network_that_can_t_be_used_is_left_out(caplog: pytest.LogCaptureFixture) -> None:
    agent = QLearningAgent(SPACE, Settings(), seed=1)
    data = json.loads(json.dumps(Brain("g", agent, network=studied()).to_dict()))
    kept = Brain.from_dict(data, space=SPACE).network
    assert kept is not None and kept.steps == 1024
    assert np.array_equal(chances(kept), chances(studied()))
    assert caplog.records == []
    other = studied(moves=len(SPACE) + 1).to_dict()
    for bad in ({**data["network"], "weights": {}}, "network", [1], other):
        caplog.clear()
        brain = Brain.from_dict({**data, "network": bad}, space=SPACE)
        assert brain.network is None and brain.agent.space == SPACE
        assert ["from practice" in r.getMessage() for r in caplog.records] == [True]
    caplog.clear()
    del data["network"]
    assert saved_network(data, SPACE) is None and caplog.records == []


def test_a_loaded_ai_brings_its_own(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    t = practised(lab, monkeypatch)
    brain = t.brain()
    assert brain is not None
    with_network = brain.to_dict()
    without = {k: v for k, v in with_network.items() if k != "network"}
    t.stop()
    t.replace_brain(without)
    assert t.practice is None
    t.replace_brain(with_network)
    assert t.practice is not None and t.practice.policy.steps == 256


def test_in_a_race_each_plays_by_its_own_network(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    t = practised(lab, monkeypatch)
    t.stop()
    assert t.practice is not None and t.space is not None
    jump, stand = t.space.index_of(["a"]), t.space.index_of([])
    mine = t.practice
    before = (mine.waiting, copy.deepcopy(mine.policy.weights))
    assert isinstance(mine.policy, Policy)
    network = leaning(mine.policy, jump)
    weights = copy.deepcopy(network.weights)
    entrants = [(n, QLearningAgent(t.space, Settings(), seed=1)) for n in ("A", "B")]
    played: dict[int, int] = {}
    real = lab.connection.adapter.step  # type: ignore[union-attr]

    def step(frames: int, *a: Any, pressed: Any = None, **kw: Any) -> Any:
        move = t.space.index_of([b.name for b in pressed or ()])  # type: ignore[union-attr]
        played[move] = played.get(move, 0) + 1
        return real(frames, *a, pressed=pressed, **kw)

    monkeypatch.setattr(lab.connection.adapter, "step", step)
    results = t.compete(entrants[:1], goes=2, max_steps=20, networks={"A": network})
    assert [r.steps for r in results["A"]] == [20, 20]
    assert played.get(jump, 0) >= 38 and network.steps == 256
    assert all(np.array_equal(weights[k], network.weights[k]) for k in weights)
    played.clear()
    t.compete(entrants[1:], goes=1, max_steps=20, networks={"A": network})
    assert played.get(jump, 0) < 5 and stand is not None  # the table's own play
    assert t.practice is mine and mine.waiting == before[0]
    assert all(np.array_equal(before[1][k], mine.policy.weights[k]) for k in before[1])


def test_a_race_with_a_network_for_other_moves_is_refused(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = practised(lab, monkeypatch)
    t.stop()
    assert t.space is not None
    entrant = ("A", QLearningAgent(t.space, Settings(), seed=1))
    with pytest.raises(ConfigurationError, match="moves"):
        t.compete([entrant], goes=1, networks={"A": studied(moves=len(t.space) + 1)})
