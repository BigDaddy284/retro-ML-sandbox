"""T-1100: the game is asked whether it listens before anything is pressed to wake it.

That a game ignores the AI was worked out from the goes alone: one in which nothing
the AI sees changed from its first step, or two that ran alike. On the real game of
the bench the first go was such a go (an AI that believes nothing yet sees nothing
change), the search "to get the game going" pressed buttons from where that go had
left the game, and the spot it ended at became the start of every go after: 21
steps before a crash. One life in three was lost there.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

import retro_ai_lab.training.service as module
from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.core.events import EventBus
from retro_ai_lab.emulator.registry import default_registry
from retro_ai_lab.learning import ActionSpace, QLearningAgent, Settings, StateEncoder
from retro_ai_lab.learning.state import State
from retro_ai_lab.services import (
    ConnectionService,
    DiscoveryService,
    GoalService,
    GoStarted,
    ObservationService,
    RewardService,
)
from retro_ai_lab.storage import BrainStore, GoalStore, RewardStore
from retro_ai_lab.training import (
    EpisodeFinished,
    EpisodeRunner,
    TrainingService,
    TrainingStateChanged,
)
from retro_ai_lab.training.episode import DEFAULT_UNSTICK_AFTER
from retro_ai_lab.training.records import Mode
from retro_ai_lab.understanding.knowledge import Knowledge
from retro_ai_lab.understanding.wakeup import InputProbe
from tests.unit.training import test_service as the_service
from tests.unit.training.test_service import Lab, _drive_to_game_over

as_before = the_service.lab  # a service made without saying so (pytest fixture)


@pytest.fixture
def lab(tmp_path: Path) -> Lab:
    """The practice racer behind a training service made as ``test_service`` makes
    its own, and asked to ask the game before waking it, as the app asks."""
    bus = EventBus(on_error=lambda exc, event, handler: (_ for _ in ()).throw(exc))
    connection = ConnectionService(default_registry(), bus)
    observation = ObservationService(connection, bus)
    discovery = DiscoveryService(connection, observation, bus, experiment_every=None)
    rewards = RewardService(connection, discovery, bus, store=RewardStore(tmp_path / "r"))
    goals = GoalService(connection, discovery, bus, store=GoalStore(tmp_path / "g"))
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
        ask_before_waking=True,
    )
    finished: list[EpisodeFinished] = []
    changes: list[TrainingStateChanged] = []
    bus.subscribe(EpisodeFinished, finished.append)
    bus.subscribe(TrainingStateChanged, changes.append)
    return Lab(bus, connection, observation, discovery, rewards, goals, training, finished, changes)


SAYS = (
    "The last go looked as if the game were ignoring the AI. Asked at the spot the goes "
    "start from, the game does listen there, so nothing is pressed to get it going and "
    "the start stays where it is."
)


class Asked(list[bool]):
    """What the game answered each time it was asked, and the frame it was asked at."""

    def __init__(self) -> None:
        super().__init__()
        self.at: list[int] = []


@pytest.fixture
def asked(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> Asked:
    """Every time the game is asked whether it listens: where, and what it answered."""
    answers = Asked()
    ask = module.inputs_matter

    def asking(*args: object, **kw: object) -> bool:
        answers.at.append(lab.adapter().game.state.frame)
        answers.append(ask(*args, **kw))  # type: ignore[arg-type]
        return answers[-1]

    monkeypatch.setattr(module, "inputs_matter", asking)
    return answers


@pytest.fixture
def no_search(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        module, "find_wake_button", lambda *args, **kw: pytest.fail("pressed buttons to wake it")
    )


def a_go_that_saw_nothing(lab: Lab) -> tuple[int, int]:
    """Connect the racer with nothing known of it, start and play one go: the AI sees
    nothing change, so the go ends as on a dead screen. Returns where the goes start
    (the game's frame there) and where that go left the game."""
    lab.connection.connect("fake", seed=3)
    game = lab.adapter().game
    t = lab.training
    t.start(Mode.INDEPENDENT)
    start = game.state.frame
    while t.episodes < 1:
        assert t.step()
    assert t.last is not None and t.last.result.ended_by == "stuck"
    assert t.last.result.steps == DEFAULT_UNSTICK_AFTER
    return start, game.state.frame


def test_a_start_that_listens_is_not_woken_and_stays_where_it_is(
    lab: Lab, asked: Asked, no_search: None, caplog: pytest.LogCaptureFixture
) -> None:
    start, left = a_go_that_saw_nothing(lab)
    assert left > start and asked == []
    t = lab.training
    game = lab.adapter().game
    began: list[int] = []
    lab.bus.subscribe(GoStarted, lambda event: began.append(game.state.frame))
    with caplog.at_level(logging.INFO, logger="retro_ai_lab.training.service"):
        assert t.step()  # the next go starts by asking the game
    assert asked == [True] and t.wake_button is None
    assert asked.at == [start]  # asked at the start itself, not where the go left the game
    assert began == [start]  # the go began at the spot the goes started from before
    said = [rec.getMessage() for rec in caplog.records]
    assert sum(line.startswith(SAYS) for line in said) == 1
    assert not any("trying each button" in line for line in said)
    knowledge = lab.discovery.knowledge
    assert knowledge is not None and knowledge.wake_button is None
    # Such a go is not ended for seeing nothing change, nor is the game asked again.
    while t.episodes < 2:
        assert t.step()
    assert t.last is not None and t.last.result.ended_by != "stuck"
    assert t.last.result.steps > DEFAULT_UNSTICK_AFTER
    assert t.step() and asked == [True] and began == [start, start]
    t.stop()


def test_a_go_made_anew_is_told_that_the_start_listens(
    lab: Lab, asked: Asked, no_search: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    a_go_that_saw_nothing(lab)
    t = lab.training
    assert t.step() and asked == [True]
    first = t._runner
    assert first is not None
    # A table that has grown is moved to a network when a go ends, and the next go
    # is made anew for it. That go starts at the same spot, which has been asked.
    monkeypatch.setattr(t, "_promote_at", 0)
    while t.episodes < 2:
        assert t.step()
    assert t._runner is None
    while t.episodes < 3:
        assert t.step()
    assert t._runner is not None and t._runner is not first
    assert t.last is not None and t.last.result.ended_by != "stuck"
    assert t.last.result.steps > DEFAULT_UNSTICK_AFTER and asked == [True]
    t.stop()


def test_a_start_that_does_not_listen_is_woken_from_where_the_go_left_it(
    lab: Lab, asked: Asked, monkeypatch: pytest.MonkeyPatch
) -> None:
    # T-844's case, with the T-848 probe out of the way as its own test has it.
    monkeypatch.setattr(module, "probe_inputs", lambda *args, **kw: InputProbe(True, frozenset()))
    lab.connect()
    _drive_to_game_over(lab)
    game = lab.adapter().game
    t = lab.training
    t.start(Mode.INDEPENDENT)  # the checkpoint is the game-over screen
    while t.episodes < 1:
        assert t.step()
    left = game.state.frame
    search = module.find_wake_button
    at: list[int] = []

    def searching(*args: object, **kw: object) -> str | None:
        at.append(game.state.frame)
        return search(*args, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(module, "find_wake_button", searching)
    assert t.step()
    assert asked == [False]
    assert at == [left]  # asked at the start, then put back: the search ran from here
    assert t.wake_button == "start" and not game.state.game_over
    t.stop()


def test_two_goes_alike_at_a_start_that_listens_keep_the_start(
    lab: Lab, asked: Asked, no_search: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(EpisodeRunner, "fingerprint", property(lambda self: ("same",) * 8))
    monkeypatch.setattr(EpisodeRunner, "actions_varied", property(lambda self: True))
    lab.connect()
    game = lab.adapter().game
    t = lab.training
    t.start(Mode.INDEPENDENT)
    start = game.state.frame
    began: list[int] = []
    lab.bus.subscribe(GoStarted, lambda event: began.append(game.state.frame))
    while t.episodes < 2:
        assert t.step()
    assert asked == []  # two goes alike: the next begins by asking
    assert t.step() and asked == [True] and t.wake_button is None
    while t.episodes < 4:  # and two more alike ask nothing again
        assert t.step()
    assert t.step() and asked == [True]
    assert set(began) == {start}
    t.stop()
    # A start saved anew is another spot: there the game is asked again.
    lab.play([], 12)
    t.start(Mode.INDEPENDENT)
    again = game.state.frame
    assert again != start
    while t.episodes < 6:
        assert t.step()
    assert asked == [True]
    assert t.step() and asked == [True, True] and began[-1] == again
    t.stop()


def test_where_the_game_cannot_be_asked_it_is_woken_as_before(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def cannot(*args: object, **kw: object) -> bool:
        raise ConfigurationError("no buttons to ask with")

    monkeypatch.setattr(module, "inputs_matter", cannot)
    searched: list[int] = []
    monkeypatch.setattr(
        module, "find_wake_button", lambda *args, **kw: searched.append(1) or "start"
    )
    a_go_that_saw_nothing(lab)
    with caplog.at_level(logging.INFO, logger="retro_ai_lab.training.service"):
        assert lab.training.step()
    assert searched == [1] and lab.training.wake_button == "start"
    assert "Could not ask the game whether it listens where the goes start" in caplog.text
    lab.training.stop()


class Blind(QLearningAgent):
    """A learner for a runner that sees nothing: it holds nothing, every step."""

    def choose(self, state: object) -> int:  # type: ignore[override]
        return 0


def test_a_go_that_sees_nothing_plays_on_only_where_the_start_listens(lab: Lab) -> None:
    lab.connection.connect("fake", seed=3)
    adapter = lab.adapter()
    space = ActionSpace.from_buttons(adapter.buttons())

    def runner() -> EpisodeRunner:
        return EpisodeRunner(
            lab.connection,
            lab.observation,
            lab.bus,
            Blind(space, Settings(epsilon=0.5), seed=1),
            StateEncoder(Knowledge("nothing known")),  # every state is the same
            frames_per_step=4,
            max_steps=3 * DEFAULT_UNSTICK_AFTER,
        )

    as_before = runner()
    as_before.begin(restore=False)
    for _ in range(DEFAULT_UNSTICK_AFTER):
        assert as_before.step()
    assert not as_before.step() and as_before.stuck_from_start
    assert as_before.finish().ended_by == "stuck"

    told = runner()
    told.set_start_listens(True)
    told.begin(restore=False)
    for _ in range(3 * DEFAULT_UNSTICK_AFTER - 1):
        assert told.step()
    assert not told.step()
    assert told.finish().ended_by == "max_steps"


class SawOneChange(StateEncoder):
    """An encoder for a go that sees one thing change, at its third look, and no more."""

    def __init__(self, knowledge: Knowledge) -> None:
        super().__init__(knowledge)
        self.looks = 0

    def encode(self, snapshot: object) -> State:  # type: ignore[override]
        self.looks += 1
        return State((("seen", 0 if self.looks < 3 else 1),))


def test_a_screen_that_dies_later_still_ends_the_go_at_a_start_that_listens(lab: Lab) -> None:
    lab.connection.connect("fake", seed=3)
    space = ActionSpace.from_buttons(lab.adapter().buttons())
    runner = EpisodeRunner(
        lab.connection,
        lab.observation,
        lab.bus,
        Blind(space, Settings(epsilon=0.5), seed=1),
        SawOneChange(Knowledge("one thing known")),
        frames_per_step=4,
        max_steps=3 * DEFAULT_UNSTICK_AFTER,
    )
    runner.set_start_listens(True)
    runner.begin(restore=False)
    steps = 0
    while runner.step():
        steps += 1
    # It saw a change and then none for as long as ends a go: that is a dead screen
    # reached in play (a game over), which asking at the start says nothing about.
    assert runner.finish().ended_by == "stuck" and not runner.stuck_from_start
    assert steps < 3 * DEFAULT_UNSTICK_AFTER - 1


def test_a_service_made_without_it_wakes_the_game_as_before(
    as_before: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = as_before.training
    assert t.ask_before_waking is False
    asked: list[int] = []
    monkeypatch.setattr(module, "inputs_matter", lambda *args, **kw: asked.append(1) or True)
    searched: list[int] = []
    monkeypatch.setattr(
        module, "find_wake_button", lambda *args, **kw: searched.append(1) or "start"
    )
    a_go_that_saw_nothing(as_before)
    assert t.step()
    assert asked == [] and searched == [1] and t.wake_button == "start"
    t.stop()


def test_the_app_and_the_benches_ask_for_it(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    from retro_ai_lab.tools import practice_bench
    from retro_ai_lab.ui.context import AppContext
    from tests.real_games import bench
    from tests.real_games.test_bench import StubCore

    assert lab.training.ask_before_waking is True
    assert AppContext().training.ask_before_waking is True
    for wrong in (1, "yes", None):
        with pytest.raises(ConfigurationError, match="ask_before_waking must be True or False"):
            TrainingService(
                lab.connection,
                lab.observation,
                lab.discovery,
                lab.bus,
                ask_before_waking=wrong,  # type: ignore[arg-type]
            )
    asked: list[object] = []
    made = module.TrainingService.__init__

    def making(self: TrainingService, *args: object, **kw: object) -> None:
        asked.append(kw.get("ask_before_waking", False))
        made(self, *args, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(module.TrainingService, "__init__", making)
    practice_bench.run(seed=0, goes=1, max_steps=20, look_ahead=True)  # as the app
    practice_bench.run(seed=0, goes=1, max_steps=20)  # its older measures: without
    assert asked == [True, False]
    bench.run(StubCore, game="stub", minutes=0.05, seed=1, eval_goes=1, eval_steps=20)
    assert asked == [True, False, True]
