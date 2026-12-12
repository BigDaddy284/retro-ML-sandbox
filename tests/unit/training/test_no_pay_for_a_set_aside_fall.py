"""T-1155: a fall that tells no life lost costs nothing.

On Boss's PC (12 Dec) Bubble Bobble's first go was paid -1,785 for two countdowns the
AI took for its life count: each fell by two at its first fall, which set it aside as
no count of lives for the rest of the go (T-1125), and yet each of its 119 falls was
paid the "Losing a life" row's penalty. The signals now take no payment for the falls
of a guess set aside. The fall that set it aside is still paid: on the practice racer
a fall of two was two lives going in one step.
"""

from __future__ import annotations

import logging
from itertools import pairwise

import pytest

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.services import DiscoveryUpdated, RewardEarned
from retro_ai_lab.training.episode import EpisodeSignals
from retro_ai_lab.understanding import VariableKind
from retro_ai_lab.understanding.events import EventKind, GameEvent
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import Lab
from tests.unit.training.test_jumping_life_count import (
    GUESS,
    HEALTH,
    SET_ASIDE,
    a_go,
    change,
    said,
)

lab = going_back.lab  # the practice hopper behind the real services (pytest fixture)

PENALTY = -7.5
ROW = "setback:lives"


@pytest.fixture
def bus() -> EventBus:
    return EventBus(on_error=lambda exc, event, handler: (_ for _ in ()).throw(exc))


def falls(bus: EventBus, value: str, *values: int) -> None:
    """The value reads each of ``values`` in turn; each change is paid as the reward
    service pays it, before the update that tells it is read."""
    for before, after in pairwise(values):
        event = change(value, before, after)
        amount = PENALTY if after < before else 1.0
        bus.publish(RewardEarned(event.frame, amount, (ROW,), event, ("Losing a life",)))
        bus.publish(DiscoveryUpdated((), (), (event,), ()))


def taken(signals: EpisodeSignals) -> float:
    reward, _ = signals.take()
    return reward


# ------------------------------------------------------------ criterion 1


def test_every_fall_after_a_fall_of_two_costs_nothing(
    bus: EventBus, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    signals = a_go(bus)
    falls(bus, GUESS, 244, 242)
    assert taken(signals) == PENALTY  # the fall that sets it aside is paid
    falls(bus, GUESS, 242, 241, 239, 238)
    assert taken(signals) == 0.0
    assert [(e.id, e.count) for e in signals.earned] == [(ROW, 1)]
    assert signals.set_aside == (GUESS,)
    assert len(said(caplog)) == 1 and SET_ASIDE in said(caplog)[0]


# ------------------------------------------------------------ criterion 2


def test_a_fall_of_one_before_it_is_paid(bus: EventBus) -> None:
    signals = a_go(bus)
    falls(bus, GUESS, 4, 3)
    assert taken(signals) == PENALTY
    falls(bus, GUESS, 3, 1, 0)  # by two (paid), then by one (not)
    assert taken(signals) == PENALTY
    assert [(e.id, e.count) for e in signals.earned] == [(ROW, 2)]


def test_a_persons_value_is_paid_for_a_fall_of_two(bus: EventBus) -> None:
    signals = a_go(bus, guessed=False)
    falls(bus, GUESS, 5, 3)
    assert taken(signals) == PENALTY


def test_health_and_a_rise_are_paid(bus: EventBus) -> None:
    signals = a_go(bus)
    falls(bus, HEALTH, 8, 5)
    assert taken(signals) == PENALTY
    falls(bus, GUESS, 3, 6)
    assert taken(signals) == 1.0


def test_the_next_go_pays_again(bus: EventBus) -> None:
    signals = a_go(bus)
    falls(bus, GUESS, 9, 4, 3)
    assert taken(signals) == PENALTY
    signals.start()
    falls(bus, GUESS, 4, 3)
    assert taken(signals) == PENALTY


# ------------------------------------------------------------ criterion 3


def _lives_falling(lab: Lab, *values: int) -> float:
    """A go on the practice game whose life count guess reads ``values`` in turn, told
    as the detector tells it: what the go was paid for it."""
    if lab.knowledge.best(VariableKind.LIVES) is None:
        lab.teach()
    lives = lab.knowledge.best(VariableKind.LIVES)
    assert lives is not None
    r = lab.runner(unstick_after=None)
    lab.agent.script.extend([lab.move()] * 4)
    r.begin()
    assert r.step()
    signals = r._signals  # type: ignore[attr-defined]
    signals.take()
    for before, after in pairwise(values):
        event = GameEvent(EventKind.SETBACK, 7, lives.id, "", before, after)
        lab.bus.publish(DiscoveryUpdated((), (), (event,), ()))
    reward, _ = signals.take()
    return float(reward)


def test_through_the_services_a_set_aside_guess_costs_only_its_first_fall(lab: Lab) -> None:
    one = _lives_falling(lab, 3, 2)
    assert one < 0.0  # a life lost costs
    assert _lives_falling(lab, 244, 242, 241, 240, 239) == one  # the first fall only
