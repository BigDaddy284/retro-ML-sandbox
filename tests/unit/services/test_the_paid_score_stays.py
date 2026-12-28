"""T-1282: the score that pays keeps its place against a guess no better than it.

On Boss's PC, 28 Dec, five guesses at Smash T.V.'s score had the same evidence to the
last tenth, and between equals the place in memory decided which was paid.
"""

from __future__ import annotations

import pytest

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.rewards.score_rises import RISES_SEEN
from retro_ai_lab.services import ConnectionService, DiscoveryService, RewardService
from retro_ai_lab.understanding import Encoding, Evidence, Knowledge, Variable, VariableKind
from tests.unit.services import test_found_score_pays_now as found_now
from tests.unit.services.test_a_falling_score_is_not_paid import Falls
from tests.unit.services.test_found_score_pays_now import (
    DIGITS_AT,
    FOUND,
    Rises,
    _find_digits,
    _row,
    _started,
    _told,
)
from tests.unit.services.test_rewards import RAM

bus = found_now.bus  # the real services on the practice racer (pytest fixtures)
connection = found_now.connection
discovery = found_now.discovery
store = found_now.store
rewards = found_now.rewards

BELOW, ABOVE = DIGITS_AT - 20, DIGITS_AT + 20


class Two:
    """A run of digits that is paid as the score, and others that turn up."""

    def __init__(
        self,
        rewards: RewardService,
        connection: ConnectionService,
        discovery: DiscoveryService,
        bus: EventBus,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        self.rises, self.falls = Rises(discovery, monkeypatch), Falls(discovery, monkeypatch)
        self.bus, self.rewards = bus, rewards
        self.k: Knowledge = _started(connection, discovery, bus, goes=2)
        self.paid = _find_digits(self.k, bus)
        self.rises.seen[self.paid.id] = (RISES_SEEN, 0)
        self.look()
        assert self.row == self.paid.id

    def look(self) -> None:
        _told(self.bus, self.k.get(self.paid.id))

    @property
    def row(self) -> str | None:
        return _row(self.rewards)

    def finds(self, at: int, *more: Evidence, region: str = RAM) -> Variable:
        other = self.k.propose(
            region,
            at,
            encoding=Encoding.DIGITS_BE,
            kind=VariableKind.SCORE,
            length=6,
            evidence=[*FOUND, *more],
        )
        self.rises.seen[other.id] = (RISES_SEEN, 0)
        self.look()
        return other


@pytest.fixture
def two(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
) -> Two:
    return Two(rewards, connection, discovery, bus, monkeypatch)


@pytest.mark.parametrize("at", [BELOW, ABOVE])
def test_an_equal_guess_does_not_take_its_place(two: Two, at: int) -> None:
    two.finds(at)
    assert two.row == two.paid.id


def test_nor_does_one_in_a_part_of_the_memory_that_comes_first(two: Two) -> None:
    two.finds(ABOVE, region="a part")
    assert two.row == two.paid.id


def test_a_better_one_does(two: Two) -> None:
    other = two.finds(ABOVE, Evidence("more", "Something more.", 0.5))
    assert two.row == other.id


def test_one_a_person_confirmed_does(two: Two) -> None:
    other = two.finds(ABOVE)
    two.k.confirm(other.id)
    two.look()
    assert two.row == other.id


@pytest.mark.parametrize("why", ["falls", "step after step"])
def test_no_longer_fit_to_be_paid_it_gives_way(two: Two, why: str) -> None:
    other = two.finds(ABOVE)
    if why == "falls":
        two.falls.seen[two.paid.id] = RISES_SEEN
    else:
        two.rises.seen[two.paid.id] = (2 * RISES_SEEN, 2 * RISES_SEEN)
    two.look()
    assert two.row == other.id


def test_rises_over_unseen_steps_count_against_its_falls(
    two: Two, discovery: DiscoveryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T-1281: two falls in ten rises seen and ten more over steps not looked at."""
    other = two.finds(ABOVE)
    apart = {two.paid.id: RISES_SEEN}
    monkeypatch.setattr(discovery, "score_rises_apart", lambda vid: apart.get(vid, 0))
    two.falls.seen[two.paid.id] = 2
    two.look()
    assert two.row == two.paid.id
    apart.clear()
    two.look()
    assert two.row == other.id


def test_one_that_rose_only_over_unseen_steps_is_not_paid(
    two: Two, discovery: DiscoveryService, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = two.finds(ABOVE, Evidence("more", "Something more.", 0.5))
    assert two.row == other.id
    two.rises.seen[other.id] = (0, 0)
    monkeypatch.setattr(discovery, "score_rises_apart", lambda vid: 100)
    two.look()
    assert two.row == two.paid.id
