"""T-1148: a score guess that has risen in jumps pays from then on, not from the next go.

On the panel of nine games on T-1147's build (11 Dec), Bubble Bobble's real score
(digits at ram[56..62]) and Arkanoid's (digits ending at ram[885]) were found and
never paid: the row that pays each rise of the score (T-1089) was added only at the
start of a go, once the score had risen ten times while watched; a score found late
waited for the next go, and Arkanoid played two goes in ten minutes. The row is now
added as soon as the knowledge changes, in a go begun in play after a whole go begun
in play with no ground on a screen that scrolls.
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.rewards.score_rises import RISES_SEEN, SCORE_RISES_ID
from retro_ai_lab.services import (
    ConnectionService,
    DiscoveryService,
    DiscoveryUpdated,
    GoStarted,
    RewardService,
)
from retro_ai_lab.services.observer import GroundCovered
from retro_ai_lab.understanding import Encoding, Evidence, Knowledge, VariableKind
from retro_ai_lab.understanding.knowledge import Variable
from retro_ai_lab.understanding.variables import DIGITS
from tests.unit.services import test_rewards as base
from tests.unit.services.test_rewards import teach

bus = base.bus  # the real services on the practice racer (pytest fixtures)
connection = base.connection
discovery = base.discovery
store = base.store
rewards = base.rewards

RAM = "ram"
DIGITS_AT = 200  # bytes the practice racer does not use

FOUND = [
    Evidence(DIGITS, "Held as decimal digits, one a byte, as a score shows on screen.", 3.0),
    Evidence("mostly-up", "Goes up, and down only when a game starts again.", 1.5),
    Evidence("in-jumps", "Goes up a sum at a time, not step after step.", 1.0),
]


class Rises:
    """What the event detector has seen each value rise (rises, straight after one)."""

    def __init__(self, discovery: DiscoveryService, monkeypatch: pytest.MonkeyPatch) -> None:
        self.seen: dict[str, tuple[int, int]] = {}
        monkeypatch.setattr(discovery, "score_rises", lambda vid: self.seen.get(vid, (0, 0)))


def _row(rewards: RewardService) -> str | None:
    """What the score row pays for, or None where there is none."""
    profile = rewards.profile
    assert profile is not None
    row = profile.find(SCORE_RISES_ID)
    return None if row is None else row.trigger.variable_id


def _find_digits(k: Knowledge, bus: EventBus) -> Variable:
    """The digits finder takes a run for the score, as a review does (T-1136)."""
    v = k.propose(
        RAM,
        DIGITS_AT,
        encoding=Encoding.DIGITS_BE,
        kind=VariableKind.SCORE,
        length=6,
        evidence=FOUND,
    )
    bus.publish(DiscoveryUpdated((v,), (), (), ()))
    return v


def _told(bus: EventBus, v: Variable) -> None:
    """A review changed something: the knowledge is announced again."""
    bus.publish(DiscoveryUpdated((), (v,), (), ()))


def _started(
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    goes: int,
) -> Knowledge:
    connection.connect("fake", seed=3)
    k = teach(discovery, bus)
    for go in range(goes):
        bus.publish(GoStarted(100 * go))
    return k


# ------------------------------------------------------------ criterion 1


def test_a_score_found_in_the_second_go_pays_once_it_has_risen_in_jumps(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    seen = Rises(discovery, monkeypatch)
    k = _started(connection, discovery, bus, goes=2)
    found = _find_digits(k, bus)
    assert _row(rewards) is None  # not one rise seen since it was found
    seen.seen[found.id] = (RISES_SEEN - 1, 0)
    _told(bus, found)
    assert _row(rewards) is None  # one rise short
    seen.seen[found.id] = (RISES_SEEN, 0)
    with caplog.at_level(logging.INFO, logger="retro_ai_lab.services.rewards"):
        _told(bus, found)
    assert _row(rewards) == found.id  # in the go, not at the next one's start
    assert any("each rise of it pays" in r.getMessage() for r in caplog.records)


def test_rising_step_after_step_it_still_does_not(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = Rises(discovery, monkeypatch)
    k = _started(connection, discovery, bus, goes=2)
    found = _find_digits(k, bus)
    seen.seen[found.id] = (RISES_SEEN, RISES_SEEN // 2)
    _told(bus, found)
    assert _row(rewards) is None


def test_in_the_first_go_it_waits_for_the_second(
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
    _told(bus, found)
    assert _row(rewards) is None  # no whole go to judge by yet
    bus.publish(GoStarted(100))
    assert _row(rewards) == found.id


# ------------------------------------------------------------ criterion 2


def test_not_in_a_go_begun_off_play(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = Rises(discovery, monkeypatch)
    k = _started(connection, discovery, bus, goes=2)
    bus.publish(GoStarted(200, in_play=False))
    found = _find_digits(k, bus)
    seen.seen[found.id] = (RISES_SEEN, 0)
    _told(bus, found)
    assert _row(rewards) is None
    bus.publish(GoStarted(300))
    assert _row(rewards) == found.id


def test_not_where_ground_was_covered_on_a_screen_that_scrolls(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = Rises(discovery, monkeypatch)
    k = _started(connection, discovery, bus, goes=2)
    bus.publish(GroundCovered(150, 1, scrolls=True))
    found = _find_digits(k, bus)
    seen.seen[found.id] = (RISES_SEEN, 0)
    _told(bus, found)
    assert _row(rewards) is None
    bus.publish(GoStarted(200))
    assert _row(rewards) is None


def test_not_where_a_person_removed_the_row(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    seen = Rises(discovery, monkeypatch)
    k = _started(connection, discovery, bus, goes=2)
    found = _find_digits(k, bus)
    seen.seen[found.id] = (RISES_SEEN, 0)
    _told(bus, found)
    assert _row(rewards) == found.id
    assert rewards.dismiss(SCORE_RISES_ID) == SCORE_RISES_ID
    assert _row(rewards) is None
    with caplog.at_level(logging.INFO, logger="retro_ai_lab.services.rewards"):
        _told(bus, found)
        bus.publish(GoStarted(200))
    assert _row(rewards) is None
    assert not any("each rise of it pays" in r.getMessage() for r in caplog.records)
