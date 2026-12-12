"""T-1152: where the screen has stood still for a good while, the ground covered on it
once does not hold the score's row back.

On the panel on T-1151's build (12 Dec) Bubble Bobble's new round slid in at the
start of the first go, the board scrolling up while the player floated in a bubble
and could not be steered: 14 looks of a real camera move. Ground counted on that
scroll marked the game as one that scrolls, and the row that pays every rise of the
score (T-1089) was held back for all five goes, the real score found (digits at
ram[56..62]) and rising in jumps. The screen then stood still for the rest of each
go. A go that starts with the screen still for a good while (``Ground.still``, 150
looks running) now says so, and the reward service takes it that there is no ground
to be had: the score is how to tell, as on a game of one screen.
"""

from __future__ import annotations

import pytest

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.observation.ground import STILL_LOOKS
from retro_ai_lab.rewards.score_rises import RISES_SEEN
from retro_ai_lab.services import ConnectionService, DiscoveryService, GoStarted, RewardService
from retro_ai_lab.services.observer import GroundCovered
from tests.unit.services import test_found_score_pays_now as found_now
from tests.unit.services.test_found_score_pays_now import (
    Rises,
    _find_digits,
    _row,
    _started,
    _told,
)
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import Lab

bus = found_now.bus  # the real services on the practice racer (pytest fixtures)
connection = found_now.connection
discovery = found_now.discovery
store = found_now.store
rewards = found_now.rewards
lab = going_back.lab  # the practice platformer behind the real services


def _scrolled(bus: EventBus, frame: int) -> None:
    bus.publish(GroundCovered(frame, 1, scrolls=True))


# ------------------------------------------------------------ the reward service


def test_a_go_begun_on_a_still_screen_adds_the_row(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = Rises(discovery, monkeypatch)
    k = _started(connection, discovery, bus, goes=1)
    _scrolled(bus, 50)  # the new round slid in
    found = _find_digits(k, bus)
    seen.seen[found.id] = (RISES_SEEN, 0)
    bus.publish(GoStarted(100))
    assert _row(rewards) is None  # as before: ground on a screen that scrolls
    bus.publish(GoStarted(200, still=True))
    assert _row(rewards) == found.id


def test_found_later_it_is_added_in_the_go(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The go began still with the score not yet risen enough: the row comes in the go,
    as soon as it has (T-1148)."""
    seen = Rises(discovery, monkeypatch)
    k = _started(connection, discovery, bus, goes=1)
    _scrolled(bus, 50)
    bus.publish(GoStarted(100, still=True))
    found = _find_digits(k, bus)
    seen.seen[found.id] = (RISES_SEEN - 1, 0)
    _told(bus, found)
    assert _row(rewards) is None
    seen.seen[found.id] = (RISES_SEEN, 0)
    _told(bus, found)
    assert _row(rewards) == found.id


def test_ground_on_a_scroll_after_the_still_start_holds_it_back_again(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = Rises(discovery, monkeypatch)
    k = _started(connection, discovery, bus, goes=1)
    bus.publish(GoStarted(100, still=True))
    _scrolled(bus, 150)  # the screen moves on in this go
    found = _find_digits(k, bus)
    seen.seen[found.id] = (RISES_SEEN, 0)
    _told(bus, found)
    assert _row(rewards) is None
    bus.publish(GoStarted(200))
    assert _row(rewards) is None


def test_still_does_not_count_a_go_begun_off_play(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = Rises(discovery, monkeypatch)
    k = _started(connection, discovery, bus, goes=1)
    found = _find_digits(k, bus)
    seen.seen[found.id] = (RISES_SEEN, 0)
    bus.publish(GoStarted(100, in_play=False, still=True))
    assert _row(rewards) is None  # one go in play so far, and this one is not


# ------------------------------------------------------------ the episode runner


def _starts(lab: Lab, looks_still: int) -> GoStarted:
    seen: list[GoStarted] = []
    lab.bus.subscribe(GoStarted, seen.append)
    watch = lab.watch()
    for _ in range(looks_still):
        watch.ground.look((0, 0))
    lab.runner(watch=watch).begin()
    (started,) = seen
    return started


def test_the_runner_says_the_screen_stood_still(lab: Lab) -> None:
    assert _starts(lab, STILL_LOOKS).still


def test_not_one_look_short(lab: Lab) -> None:
    assert not _starts(lab, STILL_LOOKS - 1).still


def test_not_without_a_watch(lab: Lab) -> None:
    seen: list[GoStarted] = []
    lab.bus.subscribe(GoStarted, seen.append)
    lab.runner().begin()
    assert [s.still for s in seen] == [False]
