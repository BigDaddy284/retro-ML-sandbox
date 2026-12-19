"""T-1189: a life count guess set aside as no count of lives is paid nothing for its
rises either.

On Boss's PC (19 Dec) Balloon Fight's go 1 set ram[184], a countdown that falls by one
about every 32 steps and jumps back up, aside 17 seconds in: it fell at the same steps
whatever was played, so it was no count of lives (T-1128). Its falls cost nothing from
then on (T-1155), but each of its 88 rises was paid "Gaining a life", +330 in all. The
way that go left was held to be worth 560.5, no later go beat it, and every go that
began with it played into a game over. The signals now take no payment for the rises
of a guess set aside either.
"""

from __future__ import annotations

from itertools import pairwise

import pytest

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.services import DiscoveryUpdated, RewardEarned
from retro_ai_lab.training.episode import EpisodeSignals
from retro_ai_lab.understanding import VariableKind
from retro_ai_lab.understanding.events import EventKind, GameEvent
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import Lab
from tests.unit.training.test_jumping_life_count import GUESS, HEALTH, a_go, change
from tests.unit.training.test_remembered_way import remembering

lab = going_back.lab  # the practice hopper behind the real services (pytest fixture)

PENALTY, GAIN = -7.5, 3.75
LOSING, GAINING = "setback:lives", "recovery:lives"


@pytest.fixture
def bus() -> EventBus:
    return EventBus(on_error=lambda exc, event, handler: (_ for _ in ()).throw(exc))


def reads(bus: EventBus, value: str, *values: int) -> None:
    """The value reads each of ``values`` in turn; each change is paid as the reward
    service pays it (a fall the penalty, a rise the gain), before the update that
    tells it is read."""
    for before, after in pairwise(values):
        event = change(value, before, after)
        if after < before:
            paid = RewardEarned(event.frame, PENALTY, (LOSING,), event, ("Losing a life",))
        else:
            paid = RewardEarned(event.frame, GAIN, (GAINING,), event, ("Gaining a life",))
        bus.publish(paid)
        bus.publish(DiscoveryUpdated((), (), (event,), ()))


def taken(signals: EpisodeSignals) -> float:
    reward, _ = signals.take()
    return reward


def earned(signals: EpisodeSignals) -> dict[str, int]:
    return {e.id: e.count for e in signals.earned}


# ------------------------------------------------------------ criterion 1


def test_after_a_fall_of_two_its_rises_pay_nothing(bus: EventBus) -> None:
    signals = a_go(bus)
    reads(bus, GUESS, 244, 242)  # sets it aside; that fall is paid (T-1155)
    assert taken(signals) == PENALTY
    reads(bus, GUESS, 242, 241, 250, 249, 255)  # two rises among the falls
    assert taken(signals) == 0.0
    assert earned(signals) == {LOSING: 1}


# ------------------------------------------------------------ criterion 2


def test_after_the_game_said_it_falls_whatever_is_played_its_rises_pay_nothing(
    bus: EventBus,
) -> None:
    signals = a_go(bus)
    assert signals.put_aside(GUESS, "fell at the same steps whatever was played")
    reads(bus, GUESS, 1, 5, 15)  # the countdown filled up again
    assert taken(signals) == 0.0
    assert earned(signals) == {}


# ------------------------------------------------------------ criterion 3


def test_a_rise_before_it_is_set_aside_is_paid(bus: EventBus) -> None:
    signals = a_go(bus)
    reads(bus, GUESS, 3, 4)
    assert taken(signals) == GAIN
    reads(bus, GUESS, 4, 2, 9)  # by two (paid, and sets it aside), then a rise (not)
    assert taken(signals) == PENALTY
    assert earned(signals) == {GAINING: 1, LOSING: 1}


def test_health_rises_are_paid_beside_a_set_aside_guess(bus: EventBus) -> None:
    signals = a_go(bus)
    reads(bus, GUESS, 9, 4)
    taken(signals)
    reads(bus, HEALTH, 5, 8)
    assert taken(signals) == GAIN


def test_a_persons_value_is_paid_for_its_rises(bus: EventBus) -> None:
    signals = a_go(bus, guessed=False)
    reads(bus, GUESS, 5, 3, 6)  # a person's value is never set aside
    assert taken(signals) == PENALTY + GAIN
    assert not signals.put_aside(GUESS, "fell whatever was played")


def test_the_next_go_pays_its_rises_again(bus: EventBus) -> None:
    signals = a_go(bus)
    reads(bus, GUESS, 9, 4, 6)
    assert taken(signals) == PENALTY
    signals.start()
    reads(bus, GUESS, 4, 6)
    assert taken(signals) == GAIN


# ------------------------------------------------------------ criterion 4


def test_through_the_services_the_way_is_not_paid_for_a_set_aside_rise(lab: Lab) -> None:
    r, route, _ = remembering(lab, ways_per_go=0, unstick_after=None)
    lives = lab.knowledge.best(VariableKind.LIVES)
    assert lives is not None
    lab.agent.script.extend([lab.move()] * 8)
    r.begin()
    assert r.step()
    signals = r._signals  # type: ignore[attr-defined]
    rises: list[RewardEarned] = []
    lab.bus.subscribe(
        RewardEarned, lambda e: rises.append(e) if e.event.kind is EventKind.RECOVERY else None
    )

    def told(before: int, after: int) -> None:
        kind = EventKind.SETBACK if after < before else EventKind.RECOVERY
        event = GameEvent(kind, 7, lives.id, "", before, after)
        lab.bus.publish(DiscoveryUpdated((), (), (event,), ()))

    told(244, 242)  # a fall of two: no count of lives for the rest of this go
    assert r.step()
    counted = route.counted
    told(242, 250)  # it fills up again
    assert rises and rises[-1].amount > 0  # the reward service did pay the rise
    assert signals.set_aside == (lives.id,)
    assert r.step()
    assert route.counted == counted  # the story was paid nothing for it
