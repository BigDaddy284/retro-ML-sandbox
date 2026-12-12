"""T-1159: the score row pays only a number that rises in round sums.

On Boss's PC (12 Dec), with T-1157 in, the row that pays each rise of the score still
paid counters that had not fallen yet: Batman's timers (the game shows no score),
Bomberman's ram[20] while its screen's score stayed 00, Bubble Bobble's ram[1118]
before its digits were found. Traced step by step, those counters rose by 1, 2, 5, 8
and 24: of a hundred rises none to four were a multiple of ten. Every real score rose
by multiples of ten every time. Points come in round sums (T-1130); a guess held as
decimal digits is the number as the screen shows it, and is not asked.
"""

from __future__ import annotations

import pytest

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.rewards.score_rises import ODD_ONE_IN, RISES_SEEN, round_sums
from retro_ai_lab.services import (
    ConnectionService,
    DiscoveryService,
    DiscoveryUpdated,
    RewardService,
)
from retro_ai_lab.understanding import Evidence, Knowledge, VariableKind
from tests.unit.services import test_found_score_pays_now as found_now
from tests.unit.services.test_a_falling_score_is_not_paid import _detector, _snapshot, _two
from tests.unit.services.test_found_score_pays_now import Rises, _row, _started, _told

bus = found_now.bus  # the real services on the practice racer (pytest fixtures)
connection = found_now.connection
discovery = found_now.discovery
store = found_now.store
rewards = found_now.rewards


class Odd:
    """What the event detector has seen each value rise by a sum that is not round."""

    def __init__(self, discovery: DiscoveryService, monkeypatch: pytest.MonkeyPatch) -> None:
        self.seen: dict[str, int] = {}
        monkeypatch.setattr(discovery, "score_odd_rises", lambda vid: self.seen.get(vid, 0))


# ------------------------------------------------------------ criterion 1


def test_rises_that_are_no_multiple_of_ten_are_counted() -> None:
    detector, score, _ = _detector()
    for frame, value in enumerate((0, 10, 15, 115, 1115, 1117, 1117, 1120)):
        detector.observe(_snapshot(frame, value))
    assert detector.rises(score)[0] == 6
    assert detector.odd_rises(score) == 3  # by 5, by 2 and by 3


def test_not_a_fall_a_put_back_a_new_go_or_another_kind() -> None:
    detector, score, lives = _detector()
    detector.observe(_snapshot(0, 20, lives=1))
    detector.observe(_snapshot(1, 13, lives=2))  # a fall; a life count rising by one
    detector.rebase(_snapshot(2, 18))  # the app put the game back
    detector.reset()  # a new go
    detector.observe(_snapshot(3, 5))
    detector.observe(_snapshot(4, 15))
    assert detector.odd_rises(score) == 0 and detector.odd_rises(lives) == 0
    assert detector.odd_rises("nothing") == 0
    # The count is kept from one go to the next, as the rises are.
    detector.observe(_snapshot(5, 16))
    detector.reset()
    detector.observe(_snapshot(6, 0))
    assert detector.odd_rises(score) == 1


# ------------------------------------------------------------ criterion 2


def test_round_sums() -> None:
    assert ODD_ONE_IN == 10
    assert round_sums(0, 0) and round_sums(500, 0)
    assert round_sums(10, 1) and round_sums(20, 2)
    assert not round_sums(9, 1) and not round_sums(19, 2) and not round_sums(464, 464)


# ------------------------------------------------------------ criterion 3


def _plain(
    connection: ConnectionService, discovery: DiscoveryService, bus: EventBus
) -> tuple[Knowledge, str]:
    """The practice racer's score taught: a plain number, two bytes."""
    k = _started(connection, discovery, bus, goes=2)
    score = k.best(VariableKind.SCORE)
    assert score is not None
    return k, score.id


def test_a_plain_number_rising_by_ones_gets_no_row(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rises, odd = Rises(discovery, monkeypatch), Odd(discovery, monkeypatch)
    k, score = _plain(connection, discovery, bus)
    rises.seen[score] = (4 * RISES_SEEN, 0)  # in jumps, never fallen
    odd.seen[score] = 4 * RISES_SEEN  # every rise by one
    _told(bus, k.get(score))
    assert _row(rewards) is None
    odd.seen[score] = 5  # more than one in ten still
    _told(bus, k.get(score))
    assert _row(rewards) is None
    odd.seen[score] = 4  # one in ten: round sums
    _told(bus, k.get(score))
    assert _row(rewards) == score


def test_a_digit_run_is_not_asked(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A game may leave the last nought its screen shows out of memory: 50 points
    are then a rise of five."""
    rises, odd = Rises(discovery, monkeypatch), Odd(discovery, monkeypatch)
    k, digits, _ = _two(connection, discovery, bus)
    rises.seen[digits] = (RISES_SEEN, 0)
    odd.seen[digits] = RISES_SEEN
    _told(bus, k.get(digits))
    assert _row(rewards) == digits


def test_a_confirmed_guess_is_paid_however_it_rises(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rises, odd = Rises(discovery, monkeypatch), Odd(discovery, monkeypatch)
    k, score = _plain(connection, discovery, bus)
    rises.seen[score] = (RISES_SEEN, 0)
    odd.seen[score] = RISES_SEEN
    _told(bus, k.get(score))
    assert _row(rewards) is None
    _told(bus, k.confirm(score))
    assert _row(rewards) == score


def test_the_row_does_not_move_to_a_number_rising_by_ones(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rises, odd = Rises(discovery, monkeypatch), Odd(discovery, monkeypatch)
    k, score = _plain(connection, discovery, bus)
    rises.seen[score] = (RISES_SEEN, 0)
    _told(bus, k.get(score))
    assert _row(rewards) == score
    # A surer guess takes the seat: a timer, rising by ones in jumps, never fallen.
    timer = k.propose("ram", 210, kind=VariableKind.SCORE, evidence=[Evidence("test", "", 9.0)])
    bus.publish(DiscoveryUpdated((timer,), (), (), ()))
    best = k.best(VariableKind.SCORE)
    assert best is not None and best.id == timer.id
    rises.seen[timer.id] = (3 * RISES_SEEN, 0)
    odd.seen[timer.id] = 3 * RISES_SEEN
    _told(bus, timer)
    assert _row(rewards) == score
    odd.seen[timer.id] = 0  # had it risen in round sums, the row would follow it
    _told(bus, timer)
    assert _row(rewards) == timer.id
