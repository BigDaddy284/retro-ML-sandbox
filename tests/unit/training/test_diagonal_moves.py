"""T-1194: diagonal moves for the games that use them.

T-1193 asks the game whether two directions held together move the player both
ways at once. Where it says so, the moves gain the diagonals after the old ones,
the finding is kept with the knowledge, and the brain is widened, keeping what it
learned. Old move numbers keep their meaning.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pytest

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.core.events import EventBus
from retro_ai_lab.emulator.registry import default_registry
from retro_ai_lab.learning.actions import ActionSpace
from retro_ai_lab.learning.qlearning import QLearningAgent, QTable, Settings
from retro_ai_lab.learning.state import State
from retro_ai_lab.services import ConnectionService, ObservationService
from retro_ai_lab.services.discovery import DiscoveryService
from retro_ai_lab.services.rewards import RewardService
from retro_ai_lab.storage.brains import BrainStore
from retro_ai_lab.storage.knowledge import KnowledgeStore
from retro_ai_lab.storage.rewards import RewardStore
from retro_ai_lab.training.diagonals import Crossed
from retro_ai_lab.training.records import Mode
from retro_ai_lab.training.service import TrainingService
from retro_ai_lab.understanding import Knowledge
from tests.unit.training.test_service import teach

SERVICE = "retro_ai_lab.training.service"
SIX = ["up", "down", "left", "right", "a", "b"]
NEW = [
    "up + left",
    "up + right",
    "down + left",
    "down + right",
    "up + left + a",
    "up + left + b",
    "up + right + a",
    "up + right + b",
    "down + left + a",
    "down + left + b",
    "down + right + a",
    "down + right + b",
]


def test_diagonals_are_appended_after_every_old_move() -> None:
    space = ActionSpace.from_buttons(SIX)
    assert len(space) == 15 and not space.has_diagonals
    space.tap(["a"])
    wide = space.with_diagonals()
    assert len(wide) == 27 and wide.has_diagonals
    assert wide.labels[:15] == space.labels
    assert list(wide.labels[15:]) == NEW
    assert wide.tapped == frozenset({"a"})
    assert wide.with_diagonals() is wide  # nothing more to add


def test_only_the_directions_the_moves_hold_are_crossed() -> None:
    across = ActionSpace.from_buttons(["left", "right", "a"])
    assert across.with_diagonals() is across  # no up or down: no diagonal
    up_only = ActionSpace.from_buttons(["up", "left", "right", "a"]).with_diagonals()
    added = ["up + left", "up + right", "up + left + a", "up + right + a"]
    assert list(up_only.labels[-4:]) == added


def state(key: str) -> State:
    return State(((key, 0),))


def test_a_widened_table_keeps_what_it_learned() -> None:
    table = QTable(15)
    row = table.row(state("x"))
    row[3] = 2.5
    row[14] = -1.0
    table.widen(27)
    assert table.actions == 27
    values = table.values(state("x"))
    assert values[:15] == tuple(row[:15]) and values[3] == 2.5 and values[14] == -1.0
    assert values[15:] == (0.0,) * 12
    assert table.values(state("unseen")) == (0.0,) * 27
    with pytest.raises(ConfigurationError):
        table.widen(10)


def test_a_widened_agent_keeps_its_table_and_takes_the_new_moves() -> None:
    space = ActionSpace.from_buttons(SIX)
    agent = QLearningAgent(space, Settings(epsilon=0.5), seed=1)
    agent.table.row(state("x"))[2] = 1.5
    wide = space.with_diagonals()
    agent.widen(wide)
    assert agent.space is wide and agent.table.actions == 27
    assert agent.table.value(state("x"), 2) == 1.5
    with pytest.raises(ConfigurationError, match="begin"):
        agent.widen(ActionSpace.from_buttons(["a", "b"]))
    again = QLearningAgent.from_dict(agent.to_dict(), space=wide)
    assert again.table.value(state("x"), 2) == 1.5


def test_the_finding_is_saved_and_read_back() -> None:
    k = Knowledge("game")
    assert k.diagonals is None
    for value in (True, False, None):
        k.diagonals = value
        data = k.to_dict()
        assert data["diagonals"] is value
        assert Knowledge.from_dict(data).diagonals is value
    data.pop("diagonals")
    assert Knowledge.from_dict(data).diagonals is None
    data["diagonals"] = "yes"
    with pytest.raises(ConfigurationError, match="diagonals"):
        Knowledge.from_dict(data)


@dataclass
class Lab:
    bus: EventBus
    connection: ConnectionService
    discovery: DiscoveryService
    training: TrainingService
    knowledge: KnowledgeStore | None = None


@pytest.fixture
def lab(tmp_path: Path) -> Lab:
    bus = EventBus(on_error=lambda exc, event, handler: (_ for _ in ()).throw(exc))
    connection = ConnectionService(default_registry(), bus)
    observation = ObservationService(connection, bus)
    known = KnowledgeStore(tmp_path / "k")
    discovery = DiscoveryService(connection, observation, bus, experiment_every=None, store=known)
    rewards = RewardService(connection, discovery, bus, store=RewardStore(tmp_path / "r"))
    training = TrainingService(
        connection,
        observation,
        discovery,
        bus,
        frames_per_step=4,
        max_steps=50,
        settings=Settings(epsilon=0.5),
        seed=1,
        store=BrainStore(tmp_path / "b"),
        lookahead=1,
        rewards=rewards,
    )
    return Lab(bus, connection, discovery, training, known)


def first_connect(lab: Lab) -> Knowledge:
    lab.connection.connect("fake", seed=3)
    return teach(lab)  # type: ignore[arg-type]


def told(t: TrainingService, answer: Crossed, times: int) -> None:
    for _ in range(times):
        t.diagonals.told(answer)


def play_to_the_end_of_a_go(t: TrainingService, finished_before: int) -> None:
    while t.episodes == finished_before:
        assert t.step()


def test_a_saved_brain_from_before_is_widened_not_dropped(
    lab: Lab, caplog: pytest.LogCaptureFixture
) -> None:
    k = first_connect(lab)
    t = lab.training
    t.train(1)
    agent = t.agent
    assert isinstance(agent, QLearningAgent) and len(agent.space) == 15
    table = agent.table
    rows = {key: list(table.values(State.from_key(key))) for key in table.known_states()}
    assert rows
    k.diagonals = True
    lab.discovery.save()
    lab.connection.disconnect()
    caplog.set_level(logging.INFO, logger=SERVICE)
    lab.connection.connect("fake", seed=3)
    again = t.agent
    assert isinstance(again, QLearningAgent) and len(again.space) == 27
    assert list(again.space.labels[15:]) == NEW
    for key, values in rows.items():
        now = again.table.values(State.from_key(key))
        assert list(now[:15]) == values and now[15:] == (0.0,) * 12
    assert t.fresh_start == "" and "Couldn't use the saved brain" not in caplog.text
    assert "Picked up the saved brain" in caplog.text


def test_the_service_widens_between_goes_once_the_game_says_so(
    lab: Lab, caplog: pytest.LogCaptureFixture
) -> None:
    k = first_connect(lab)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    assert t.step()
    agent = t.agent
    assert isinstance(agent, QLearningAgent)
    agent.table.row(State((("x", 0),)))[4] = 3.0
    caplog.set_level(logging.INFO, logger=SERVICE)
    told(t, Crossed.BOTH, 3)
    assert t.step()
    assert t.agent is not None and len(t.agent.space) == 15  # not in the middle of a go
    play_to_the_end_of_a_go(t, 0)
    wide = t.agent
    assert isinstance(wide, QLearningAgent) and len(wide.space) == 27
    assert wide.table.value(State((("x", 0),)), 4) == 3.0
    lines = [r.getMessage() for r in caplog.records if "diagonals" in r.getMessage()]
    assert lines == [
        "Holding two directions together moves the player both ways at once, so the AI "
        "can now press diagonals (12 more moves)."
    ]
    assert k.diagonals is True
    assert lab.knowledge is not None
    assert lab.knowledge.load(k.game_id).diagonals is True
    # The next go plays on the wider moves.
    assert t.step()
    assert t.agent is wide and len(t.agent.space) == 27
    t.stop()


def test_a_game_that_says_one_keeps_its_moves(lab: Lab) -> None:
    k = first_connect(lab)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    assert t.step()
    told(t, Crossed.ONE, 2)
    play_to_the_end_of_a_go(t, 0)
    assert t.agent is not None and len(t.agent.space) == 15
    assert k.diagonals is False
    assert not t.diagonals.worth_asking()
    t.stop()


def test_another_learner_is_made_anew_and_says_so(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    bus = EventBus(on_error=lambda exc, event, handler: (_ for _ in ()).throw(exc))
    connection = ConnectionService(default_registry(), bus)
    observation = ObservationService(connection, bus)
    discovery = DiscoveryService(connection, observation, bus, experiment_every=None)
    t = TrainingService(
        connection,
        observation,
        discovery,
        bus,
        frames_per_step=4,
        max_steps=50,
        seed=1,
        algorithm="skills",
    )
    lab = Lab(bus, connection, discovery, t)
    first_connect(lab)
    t.start(Mode.INDEPENDENT)
    assert t.step()
    before = t.agent
    caplog.set_level(logging.INFO, logger=SERVICE)
    told(t, Crossed.BOTH, 3)
    play_to_the_end_of_a_go(t, 0)
    assert t.agent is not before and t.agent is not None and len(t.agent.space) == 27
    assert t.agent.algorithm == "skills"
    assert "starts afresh on the new moves" in caplog.text
    t.stop()
