"""T-1092: a score that goes round pays again from where it is.

Boss's log of 1 Dec (night, Smash T.V.): the "Your score goes up" row came at go
47 (T-1089), but paid twice a go. Its score guess rose 653 times in the goes
before, so it is most likely one digit or byte of the score: it goes round, and
after that no rise is past the go's best. A score falls in play only where it
carries or the game starts it again, so a fall now puts the row's best where
the score is. A going back raises no event, so a rise paid before it is not
paid twice.
"""

from __future__ import annotations

import pytest

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.emulator.fake.toy_racer import LAYOUT
from retro_ai_lab.rewards.score_rises import SCORE_RISES_ID
from retro_ai_lab.services import (
    ConnectionService,
    DiscoveryService,
    DiscoveryUpdated,
    GoStarted,
    MomentSaved,
    PaidAgain,
    RewardEarned,
    RewardService,
    WentBack,
)
from retro_ai_lab.understanding import EventKind, GameEvent
from tests.unit.services import test_rewards as base
from tests.unit.services.test_rewards import RAM, teach

bus = base.bus  # the real services on the practice racer (pytest fixtures)
connection = base.connection
discovery = base.discovery
store = base.store
rewards = base.rewards
earned = base.earned


def _move(bus: EventBus, kind: EventKind, frame: int, var_id: str, before: int, after: int) -> None:
    event = GameEvent(kind, frame, var_id, "", before, after)
    bus.publish(DiscoveryUpdated((), (), (event,), ()))


@pytest.fixture
def score_id(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
) -> str:
    connection.connect("fake", seed=3)
    k = teach(discovery, bus)
    score = k.at(RAM, LAYOUT.score)
    assert score is not None
    monkeypatch.setattr(discovery, "score_rises", lambda variable_id: (12, 0))
    bus.publish(GoStarted(0))
    bus.publish(GoStarted(100))  # the row comes (T-1089)
    assert rewards.profile is not None and rewards.profile.find(SCORE_RISES_ID) is not None
    return score.id


def _paid(earned: list[RewardEarned]) -> list[int]:
    out = [e.frame for e in earned if SCORE_RISES_ID in e.behaviour_ids]
    earned.clear()
    return out


def test_a_digit_going_round_pays_every_rise(
    bus: EventBus, earned: list[RewardEarned], score_id: str
) -> None:
    earned.clear()
    frame = 100
    value = 7
    for _ in range(8):  # 7 8 9 0 1 2 3 4 5: round once
        frame += 10
        after = (value + 1) % 10
        if after < value:
            _move(bus, EventKind.DOWN, frame, score_id, value, after)
        else:
            _move(bus, EventKind.UP, frame, score_id, value, after)
        value = after
    # 7->8, 8->9 paid; 9->0 is the fall; 0->1 ... 4->5 paid again.
    assert _paid(earned) == [110, 120, 140, 150, 160, 170, 180]


def test_without_a_fall_a_climb_back_still_is_not_paid(
    bus: EventBus, earned: list[RewardEarned], score_id: str
) -> None:
    earned.clear()
    _move(bus, EventKind.UP, 110, score_id, 0, 300)
    _move(bus, EventKind.UP, 120, score_id, 50, 100)  # no fall was seen: not past 300
    assert _paid(earned) == [110]
    _move(bus, EventKind.DOWN, 130, score_id, 100, 50)
    _move(bus, EventKind.UP, 140, score_id, 50, 60)
    assert _paid(earned) == [140]


def test_a_going_back_is_not_paid_twice(
    bus: EventBus, earned: list[RewardEarned], score_id: str
) -> None:
    again: list[PaidAgain] = []
    bus.subscribe(PaidAgain, again.append)
    earned.clear()
    _move(bus, EventKind.UP, 110, score_id, 0, 1)
    bus.publish(MomentSaved(5))
    _move(bus, EventKind.UP, 120, score_id, 1, 2)
    _move(bus, EventKind.UP, 130, score_id, 2, 3)
    assert _paid(earned) == [110, 120, 130]
    # Put back to step 5 (score 1): the detector raises nothing for the jump, so the
    # best stays 3; the rises played again are the story's, told and not paid.
    bus.publish(WentBack(5))
    _move(bus, EventKind.UP, 160, score_id, 1, 2)
    assert _paid(earned) == []
    assert [a.frame for a in again if SCORE_RISES_ID in a.behaviour_ids] == [160]
    # Then it carries: from there every rise pays.
    _move(bus, EventKind.UP, 170, score_id, 2, 9)
    _move(bus, EventKind.DOWN, 180, score_id, 9, 0)
    _move(bus, EventKind.UP, 190, score_id, 0, 1)
    assert _paid(earned) == [170, 190]


def test_a_fall_of_another_value_leaves_the_best(
    bus: EventBus, earned: list[RewardEarned], score_id: str, discovery: DiscoveryService
) -> None:
    k = discovery.knowledge
    assert k is not None
    lives = k.at(RAM, LAYOUT.lives)
    assert lives is not None
    earned.clear()
    _move(bus, EventKind.UP, 110, score_id, 0, 300)
    _move(bus, EventKind.DOWN, 120, lives.id, 3, 2)
    _move(bus, EventKind.UP, 130, score_id, 50, 100)
    assert _paid(earned) == [110]


def test_the_storys_best_goes_round_too(
    bus: EventBus, earned: list[RewardEarned], score_id: str
) -> None:
    again: list[PaidAgain] = []
    bus.subscribe(PaidAgain, again.append)
    earned.clear()
    _move(bus, EventKind.UP, 110, score_id, 0, 9)
    _move(bus, EventKind.DOWN, 120, score_id, 9, 0)
    _move(bus, EventKind.UP, 130, score_id, 0, 2)
    bus.publish(MomentSaved(8))  # the story's best there: 2
    _move(bus, EventKind.UP, 140, score_id, 2, 4)
    assert _paid(earned) == [110, 130, 140]
    bus.publish(WentBack(8))
    _move(bus, EventKind.UP, 150, score_id, 2, 3)  # the go had 4: told, not paid
    assert _paid(earned) == []
    assert [a.frame for a in again if SCORE_RISES_ID in a.behaviour_ids] == [150]
