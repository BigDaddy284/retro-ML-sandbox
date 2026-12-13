"""T-1164: the service has its goes ask about a still screen where it asks before waking."""

from __future__ import annotations

from dataclasses import replace

import pytest

from retro_ai_lab.core import Capabilities, ConfigurationError
from retro_ai_lab.learning import ActionSpace, QLearningAgent, StateEncoder
from retro_ai_lab.training import EpisodeRunner
from retro_ai_lab.training.records import Mode
from tests.unit.training import test_a_start_that_listens_is_not_woken as asking
from tests.unit.training import test_service as the_service
from tests.unit.training.test_service import Lab

lab = asking.lab  # a service asked to ask before waking, as the app asks (pytest fixture)
as_before = the_service.lab  # a service made without saying so (pytest fixture)


def _runner_of(lab: Lab, **kw: object) -> EpisodeRunner:
    lab.connect(**kw)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    assert t.step()
    assert t._runner is not None
    return t._runner


def test_a_service_that_asks_before_waking_has_its_goes_ask(lab: Lab) -> None:
    assert lab.training.ask_before_waking
    assert _runner_of(lab).ask_still
    lab.training.stop()


def test_a_service_made_as_before_does_not(as_before: Lab) -> None:
    assert not as_before.training.ask_before_waking
    assert not _runner_of(as_before).ask_still
    as_before.training.stop()


def test_nothing_is_asked_on_a_console_without_save_states(lab: Lab) -> None:
    # The question tries a press and puts the game back: that needs a save.
    without = replace(Capabilities.all(), save_states=False)
    assert not _runner_of(lab, capabilities=without).ask_still
    lab.training.stop()


@pytest.mark.parametrize("wrong", [None, 1, "yes"])
def test_the_runner_refuses_an_answer_that_is_not_true_or_false(lab: Lab, wrong: object) -> None:
    knowledge = lab.connect()
    space = ActionSpace.from_buttons(lab.adapter().buttons())
    with pytest.raises(ConfigurationError):
        EpisodeRunner(
            lab.connection,
            lab.observation,
            lab.bus,
            QLearningAgent(space),
            StateEncoder(knowledge),
            ask_still=wrong,  # type: ignore[arg-type]
        )
