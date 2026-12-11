"""T-1145: no pay for every rise of a score while the goes start on a title.

On the panel of nine games on Boss's PC (T-1144's build, 11 Dec), Excitebike's goes
all started on its title menu, where a counter rose 43 times a go; T-1089 took it for
the score after a whole go with no ground and paid it every go. Blaster Master, which
never got past its title and intro, was paid on another. Now only goes that start
where the AI plays count towards the row: not those that look for play as they go
(T-1124).
"""

from __future__ import annotations

import pytest

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.rewards.score_rises import SCORE_RISES_ID
from retro_ai_lab.services import (
    ConnectionService,
    DiscoveryService,
    GoStarted,
    RewardService,
)
from tests.unit.services import test_every_score_rise_pays as rises
from tests.unit.services import test_rewards as base
from tests.unit.services.test_rewards import teach
from tests.unit.training import test_episode as episodes

bus = base.bus  # the real services on the practice racer (pytest fixtures)
connection = base.connection
discovery = base.discovery
store = base.store
rewards = base.rewards
lab = episodes.lab


def _row(rewards: RewardService) -> bool:
    profile = rewards.profile
    assert profile is not None
    return profile.find(SCORE_RISES_ID) is not None


# ------------------------------------------------------------ criteria 1 and 2


def test_goes_on_a_title_do_not_add_the_row_and_goes_in_play_do(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection.connect("fake", seed=3)
    teach(discovery, bus)
    rises._jumping(discovery, monkeypatch, (48, 8))  # it rose, in jumps, on the menu
    for frame in range(0, 1000, 100):
        bus.publish(GoStarted(frame, in_play=False))
        assert not _row(rewards)
    # Play is found: the first go in play is a whole go to judge by, and the row comes
    # at the start of the second.
    bus.publish(GoStarted(1000, in_play=True))
    assert not _row(rewards)
    bus.publish(GoStarted(1100, in_play=False))  # a go off play between counts for nothing
    assert not _row(rewards)
    bus.publish(GoStarted(1200, in_play=True))
    assert _row(rewards)


def test_a_go_off_play_after_goes_in_play_does_not_add_it(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The row is added at the start of a go in play only, as the goes are judged."""
    connection.connect("fake", seed=3)
    teach(discovery, bus)
    rises._jumping(discovery, monkeypatch, (9, 0))  # too few rises to tell yet
    bus.publish(GoStarted(0, in_play=True))
    bus.publish(GoStarted(100, in_play=True))
    assert not _row(rewards)
    rises._jumping(discovery, monkeypatch, (48, 8))  # the rest came off play
    bus.publish(GoStarted(200, in_play=False))
    assert not _row(rewards)
    bus.publish(GoStarted(300, in_play=True))
    assert _row(rewards)


# ------------------------------------------------------------ criterion 3


def test_a_go_said_nothing_of_starts_in_play(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert GoStarted(0).in_play
    connection.connect("fake", seed=3)
    teach(discovery, bus)
    rises._jumping(discovery, monkeypatch, (12, 0))
    bus.publish(GoStarted(0))
    assert not _row(rewards)
    bus.publish(GoStarted(100))
    assert _row(rewards)


# ------------------------------------------------------------ criterion 4


@pytest.mark.parametrize("seeking", [False, True])
def test_the_runner_says_whether_the_go_starts_in_play(seeking: bool, lab: episodes.Lab) -> None:
    lab.connection.connect("fake", seed=3)
    episodes.teach(lab)
    r = episodes.runner(lab, frames_per_step=4, max_steps=3)
    r.set_play_seeker((lambda: False) if seeking else None)
    started: list[GoStarted] = []
    lab.bus.subscribe(GoStarted, started.append)
    r.begin()
    while r.step():
        pass
    r.finish()
    assert [g.in_play for g in started] == [not seeking]
