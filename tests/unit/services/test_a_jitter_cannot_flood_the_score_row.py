"""T-1094: a value that jitters cannot flood the score row.

Boss's log of 2 Dec (night, Smash T.V.): with T-1092, a fall of the row's value
started its best again, and the value the row followed is not the score but
something that goes up and down all the time. Go 50 was paid "Your score goes
up +39,575.0 (7915 times)" in 27,000 steps, so it was never paid nothing: it
never ended at a game over and ran its 30-minute cap through 74 lost lives.
T-1092 is withdrawn. A rise pays past the go's best and a fall changes nothing,
so a value is paid no more often than it reaches a new best.
"""

from __future__ import annotations

import numpy as np
import pytest

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.emulator.fake.toy_racer import LAYOUT
from retro_ai_lab.rewards.score_rises import SCORE_RISES_ID
from retro_ai_lab.services import (
    ConnectionService,
    DiscoveryService,
    DiscoveryUpdated,
    GoStarted,
    RewardEarned,
    RewardService,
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


def _move(bus: EventBus, frame: int, var_id: str, before: int, after: int) -> None:
    kind = EventKind.UP if after > before else EventKind.DOWN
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


def _paid(earned: list[RewardEarned]) -> list[RewardEarned]:
    out = [e for e in earned if SCORE_RISES_ID in e.behaviour_ids]
    earned.clear()
    return out


def _jitter(moves: int, seed: int = 0) -> list[tuple[int, int]]:
    """Up and down among 32 values (0, 2 ... 62), nine rises to a fall, as the
    census of Boss's log has the value the row followed ("32 values ... up 6211
    down 708")."""
    rng = np.random.default_rng(seed)
    value = 0
    out: list[tuple[int, int]] = []
    while len(out) < moves:
        if value == 62 or (value > 0 and rng.random() < 0.1):
            after = int(rng.integers(0, value // 2 + 1)) * 2 if value > 2 else 0
            if after == value:
                after = 0
        else:
            after = min(62, value + 2 * int(rng.integers(1, 3)))
        out.append((value, after))
        value = after
    return out


def test_a_jittering_value_is_paid_only_at_a_new_best(
    bus: EventBus, earned: list[RewardEarned], score_id: str
) -> None:
    earned.clear()
    moves = _jitter(2000)
    rises = sum(after > before for before, after in moves)
    falls = len(moves) - rises
    assert rises > 1500 and falls > 150  # the shape of the log's value
    best = 0
    new_bests = []
    for n, (before, after) in enumerate(moves):
        _move(bus, 100 + n, score_id, before, after)
        if after > best:
            best = after
            new_bests.append(100 + n)
    paid = _paid(earned)
    assert [e.frame for e in paid] == new_bests
    assert len(paid) <= 31  # 32 values: at most 31 new bests, not 7,915


def test_at_its_top_it_is_paid_nothing_more(
    bus: EventBus, earned: list[RewardEarned], score_id: str
) -> None:
    earned.clear()
    moves = _jitter(2000, seed=1)
    top_at = next(n for n, (_, after) in enumerate(moves) if after == 62)
    assert top_at < 200
    for n, (before, after) in enumerate(moves):
        _move(bus, 100 + n, score_id, before, after)
    paid = [e.frame for e in _paid(earned)]
    assert paid and max(paid) == 100 + top_at
    # The rest of the go, 1,800 moves and more, pays nothing: a go that lasts until
    # the game is over can end for it (T-1044).
    assert len(moves) - top_at > 1800


def test_a_fall_and_a_climb_back_is_not_paid(
    bus: EventBus, earned: list[RewardEarned], score_id: str
) -> None:
    earned.clear()
    _move(bus, 110, score_id, 0, 30)
    _move(bus, 120, score_id, 30, 4)
    _move(bus, 130, score_id, 4, 10)
    _move(bus, 140, score_id, 10, 30)  # back at the best: not past it
    assert [e.frame for e in _paid(earned)] == [110]
    _move(bus, 150, score_id, 30, 32)
    assert [e.frame for e in _paid(earned)] == [150]


def test_a_digit_going_round_is_paid_up_to_nine(
    bus: EventBus, earned: list[RewardEarned], score_id: str
) -> None:
    """T-1092's case, as it was before it: a limit, written down. Paying a score's
    digit every time round needs the whole score found, not a guess at what a fall
    means."""
    earned.clear()
    frame, value = 100, 7
    for _ in range(8):  # 7 8 9 0 1 2 3 4 5
        frame += 10
        after = (value + 1) % 10
        _move(bus, frame, score_id, value, after)
        value = after
    assert [e.frame for e in _paid(earned)] == [110, 120]
