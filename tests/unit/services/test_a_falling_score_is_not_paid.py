"""T-1157: a score guess that falls in play is not paid as the score.

On the panel on T-1156 (12 Dec) the row that pays each rise of the score paid
counters in five of nine games: a count of enemies by 100,000s in Smash T.V. (49
rises, 83 falls) while the real score sat a seat lower, a timer in Batman (which
shows no score), a countdown in Bomberman, animation bytes in Balloon Fight. Traced
look by look on Boss's PC, the real scores never fell within a go but for the app's
own put-backs; every counter fell again and again. The row pays the first score
guess in seat order that a person confirmed or that seldom falls in play.
"""

from __future__ import annotations

import pytest

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.observation.memory import MemorySnapshot
from retro_ai_lab.rewards.score_rises import FALLS_ONE_IN, RISES_SEEN, seldom_falls
from retro_ai_lab.services import ConnectionService, DiscoveryService, RewardService
from retro_ai_lab.understanding import Encoding, Knowledge, VariableKind
from retro_ai_lab.understanding.events import EventDetector
from tests.unit.services import test_found_score_pays_now as found_now
from tests.unit.services.test_found_score_pays_now import (
    Rises,
    _find_digits,
    _row,
    _started,
    _told,
)
from tests.unit.services.test_rewards import RAM, SURE

bus = found_now.bus  # the real services on the practice racer (pytest fixtures)
connection = found_now.connection
discovery = found_now.discovery
store = found_now.store
rewards = found_now.rewards


class Falls:
    """What the event detector has seen each value fall in play."""

    def __init__(self, discovery: DiscoveryService, monkeypatch: pytest.MonkeyPatch) -> None:
        self.seen: dict[str, int] = {}
        self.others = 0  # for a value not in ``seen``
        monkeypatch.setattr(discovery, "score_falls", lambda vid: self.seen.get(vid, self.others))


# ------------------------------------------------------------ criterion 1


def _snapshot(frame: int, score: int, lives: int = 3) -> MemorySnapshot:
    ram = bytearray(16)
    ram[4:6] = score.to_bytes(2, "little")
    ram[8] = lives
    return MemorySnapshot(frame, {RAM: bytes(ram)})


def _detector() -> tuple[EventDetector, str, str]:
    k = Knowledge("game")
    score = k.propose(
        RAM, 4, encoding=Encoding.U16LE, kind=VariableKind.SCORE, name="Score", evidence=SURE
    )
    lives = k.propose(RAM, 8, kind=VariableKind.LIVES, name="Lives", evidence=SURE)
    return EventDetector(k), score.id, lives.id


def test_falls_of_a_score_in_play_are_counted() -> None:
    detector, score, _ = _detector()
    for frame, value in enumerate((0, 10, 5, 20, 15, 15, 30)):
        detector.observe(_snapshot(frame, value))
    assert detector.falls(score) == 2
    assert detector.rises(score) == (3, 0)


def test_not_at_a_put_back_or_from_one_go_to_the_next() -> None:
    detector, score, _ = _detector()
    for frame, value in enumerate((0, 10, 20)):
        detector.observe(_snapshot(frame, value))
    detector.rebase(_snapshot(3, 5))  # the app put the game back
    detector.observe(_snapshot(4, 15))
    detector.reset()  # a new go
    detector.observe(_snapshot(5, 0))
    detector.observe(_snapshot(6, 10))
    assert detector.falls(score) == 0
    assert detector.rises(score) == (4, 0)


def test_not_of_a_value_not_watched_as_a_score() -> None:
    detector, score, lives = _detector()
    for frame, value in enumerate((3, 2, 1)):
        detector.observe(_snapshot(frame, 0, lives=value))
    assert detector.falls(lives) == 0 and detector.falls(score) == 0
    assert detector.falls("nothing") == 0


# ------------------------------------------------------------ criterion 2


def test_seldom_falls() -> None:
    assert FALLS_ONE_IN == 10
    assert seldom_falls(0, 0) and seldom_falls(500, 0)
    assert seldom_falls(10, 1) and seldom_falls(20, 2)
    assert not seldom_falls(9, 1) and not seldom_falls(19, 2) and not seldom_falls(0, 1)


# ------------------------------------------------------------ criteria 3 and 4


def _two(
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
) -> tuple[Knowledge, str, str]:
    """The practice racer's score taught, then digits found that take the seat."""
    k = _started(connection, discovery, bus, goes=2)
    score = k.best(VariableKind.SCORE)
    assert score is not None
    counter = _find_digits(k, bus)
    best = k.best(VariableKind.SCORE)
    assert best is not None and best.id == counter.id  # digits are seated first
    return k, counter.id, score.id


def test_the_row_passes_over_a_seated_counter_that_falls(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rises, falls = Rises(discovery, monkeypatch), Falls(discovery, monkeypatch)
    k, counter, score = _two(connection, discovery, bus)
    rises.seen[counter] = (2 * RISES_SEEN, 0)
    falls.seen[counter] = RISES_SEEN  # one fall in two rises
    rises.seen[score] = (RISES_SEEN, 0)
    _told(bus, k.get(counter))
    assert _row(rewards) == score


def test_with_only_a_counter_there_is_no_row(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rises, falls = Rises(discovery, monkeypatch), Falls(discovery, monkeypatch)
    k, counter, _ = _two(connection, discovery, bus)
    rises.seen[counter] = (2 * RISES_SEEN, 0)
    falls.seen[counter] = 3  # 3 falls in 20 rises: more than one in ten
    _told(bus, k.get(counter))
    assert _row(rewards) is None  # the racer's own score has not risen at all
    falls.seen[counter] = 2  # one in ten: seldom enough
    _told(bus, k.get(counter))
    assert _row(rewards) == counter


def test_a_confirmed_guess_is_paid_however_it_falls(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rises, falls = Rises(discovery, monkeypatch), Falls(discovery, monkeypatch)
    k, counter, score = _two(connection, discovery, bus)
    rises.seen[counter] = (2 * RISES_SEEN, 0)
    falls.seen[counter] = RISES_SEEN
    rises.seen[score] = (RISES_SEEN, 0)
    _told(bus, k.confirm(counter))
    assert _row(rewards) == counter


def test_with_the_row_on_it_does_not_follow_a_counter(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rises, falls = Rises(discovery, monkeypatch), Falls(discovery, monkeypatch)
    k = _started(connection, discovery, bus, goes=2)
    best = k.best(VariableKind.SCORE)
    assert best is not None
    score = best.id
    rises.seen[score] = (RISES_SEEN, 0)
    falls.seen[score] = 0
    _told(bus, k.get(score))
    assert _row(rewards) == score
    falls.others = 1  # what is found next has fallen once, and not risen
    counter = _find_digits(k, bus)  # takes the seat
    assert _row(rewards) == score
    rises.seen[counter.id] = (2 * RISES_SEEN, 0)
    falls.seen[counter.id] = 3  # more than one in ten
    _told(bus, counter)
    assert _row(rewards) == score
    falls.seen[counter.id] = 0  # one that has risen in jumps and never fell takes it
    _told(bus, counter)
    assert _row(rewards) == counter.id


def test_with_the_row_on_it_waits_for_a_new_guess_to_show_itself(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On the panel on this task's first version the row moved ten times in a game
    with no score, to each counter just watched as a score: none had fallen yet. A
    new guess takes the row as one is added: once it has risen in jumps."""
    rises, _ = Rises(discovery, monkeypatch), Falls(discovery, monkeypatch)
    k = _started(connection, discovery, bus, goes=2)
    best = k.best(VariableKind.SCORE)
    assert best is not None
    score = best.id
    rises.seen[score] = (RISES_SEEN, 0)
    _told(bus, k.get(score))
    assert _row(rewards) == score
    counter = _find_digits(k, bus)  # takes the seat, not yet risen
    assert _row(rewards) == score
    rises.seen[counter.id] = (RISES_SEEN - 1, 0)
    _told(bus, counter)
    assert _row(rewards) == score
    rises.seen[counter.id] = (RISES_SEEN, RISES_SEEN // 2)  # step after step
    _told(bus, counter)
    assert _row(rewards) == score
    rises.seen[counter.id] = (RISES_SEEN, 0)
    _told(bus, counter)
    assert _row(rewards) == counter.id
