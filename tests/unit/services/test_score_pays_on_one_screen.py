"""T-1144: a score found pays its every rise in a game played on one screen.

T-1089 adds the row that pays each rise of a score that jumps only after a whole go
with no new ground. On a screen that never scrolls, new ground is where the player
walks (T-993), so in a one-screen game where the AI sees itself, a few steps held the
row back for good: on the panel of nine games on Boss's PC, Bubble Bobble's score was
found on two builds and never paid. Now only ground on a screen seen to scroll holds
it back; the ground row is paid as before either way.
"""

from __future__ import annotations

import pytest

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.rewards import GROUND_ID
from retro_ai_lab.rewards.score_rises import SCORE_RISES_ID
from retro_ai_lab.services import (
    ConnectionService,
    DiscoveryService,
    GoStarted,
    GroundCovered,
    RewardEarned,
    RewardService,
)
from retro_ai_lab.training.vision import ScreenWatch
from tests.unit.services import test_every_score_rise_pays as rises
from tests.unit.services import test_rewards as base
from tests.unit.services.test_rewards import teach
from tests.unit.training import test_episode as episodes
from tests.unit.training.test_vision import hero_found

bus = base.bus  # the real services on the practice racer (pytest fixtures)
connection = base.connection
discovery = base.discovery
store = base.store
rewards = base.rewards
earned = base.earned
lab = episodes.lab


def _row(rewards: RewardService) -> bool:
    profile = rewards.profile
    assert profile is not None
    return profile.find(SCORE_RISES_ID) is not None


# ------------------------------------------------------------ criteria 1 and 3


def test_ground_walked_on_one_screen_does_not_hold_the_score_back(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    earned: list[RewardEarned],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection.connect("fake", seed=3)
    teach(discovery, bus)
    rises._jumping(discovery, monkeypatch, (12, 0))
    bus.publish(GoStarted(0))
    bus.publish(GroundCovered(10, 2))  # walked about the one screen
    bus.publish(GroundCovered(20, 1, scrolls=False))
    bus.publish(GoStarted(100))  # after a whole go: the row comes
    assert _row(rewards)
    # The ground on the one screen was paid as before.
    paid = [e for e in earned if GROUND_ID in e.behaviour_ids]
    assert [(e.frame, e.amount) for e in paid] == [(10, 1.0), (10, 1.0), (20, 1.0)]


# ------------------------------------------------------------ criterion 2


def test_ground_on_a_screen_that_scrolls_holds_it_back(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection.connect("fake", seed=3)
    teach(discovery, bus)
    rises._jumping(discovery, monkeypatch, (12, 0))
    bus.publish(GoStarted(0))
    bus.publish(GroundCovered(10, 2))  # the screen had not scrolled yet
    bus.publish(GroundCovered(20, 1, scrolls=True))  # and now it has
    for frame in (100, 200, 300):
        bus.publish(GoStarted(frame))
        assert not _row(rewards)
    # A step of ground with no new ground (only some covered again) says nothing.
    connection.disconnect()
    connection.connect("fake", seed=3)
    teach(discovery, bus)
    bus.publish(GoStarted(0))
    bus.publish(GroundCovered(10, 0, 0, scrolls=True))
    bus.publish(GoStarted(100))
    assert _row(rewards)


# ------------------------------------------------------------ criterion 4


class _ScrollingWatch(episodes._SpyWatch):
    scrolls = True


@pytest.mark.parametrize("watch", [episodes._SpyWatch, _ScrollingWatch])
def test_the_runner_says_whether_its_screen_scrolled(
    watch: type[episodes._SpyWatch], lab: episodes.Lab
) -> None:
    lab.connection.connect("fake", seed=3)
    episodes.teach(lab)
    spy = watch({2: 3, 3: 1})  # looks come on steps 1, 3 and 5
    r = episodes.runner(lab, frames_per_step=4, max_steps=6, watch=spy)
    found: list[GroundCovered] = []
    lab.bus.subscribe(GroundCovered, found.append)
    r.begin()
    while r.step():
        pass
    r.finish()
    assert [(g.steps, g.scrolls) for g in found] == [(3, spy.scrolls), (1, spy.scrolls)]


def test_the_screen_watch_says_its_screen_scrolled_once_the_camera_moved() -> None:
    watch = ScreenWatch(hero_found())
    assert not watch.scrolls
    watch.ground.look((0, 0), (40, 40), 16)  # the player walked; the camera stood
    assert not watch.scrolls
    watch.ground.look((3, 0), (40, 40), 16)
    assert watch.scrolls
    watch.begin_go()  # kept from go to go, as the ground keeps it
    assert watch.scrolls
