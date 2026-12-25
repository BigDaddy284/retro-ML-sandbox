"""T-1226: in a game where the AI's buttons fire, every rise of the score pays, new
ground or not.

T-1144 holds the row that pays each rise of the score back for good once the AI covers
ground on a screen that scrolls: there getting further is the game, and a coin is not
worth a detour. In a shooter the background scrolls by itself. On the free console game
the AI covered "new ground" in all of its 11 goes, so its score, found by the second go,
was never paid, and nothing told it that shooting an enemy was any good.
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.rewards import GROUND_ID
from retro_ai_lab.rewards.score_rises import (
    SCORE_FIRES_NOTE,
    SCORE_RISES_ID,
    SCORE_RISES_NOTE,
)
from retro_ai_lab.services import (
    ConnectionService,
    DiscoveryService,
    GoStarted,
    GroundCovered,
    RewardEarned,
    RewardService,
)
from retro_ai_lab.training.shooting import FireAnswers, Fired
from tests.unit.services import test_every_score_rise_pays as rises
from tests.unit.services import test_rewards as base
from tests.unit.services.test_rewards import teach
from tests.unit.training import test_episode as episodes

bus = base.bus  # the real services on the practice racer (pytest fixtures)
connection = base.connection
discovery = base.discovery
store = base.store
rewards = base.rewards
earned = base.earned
lab = episodes.lab

LOG = "retro_ai_lab.services.rewards"


def _row(rewards: RewardService) -> bool:
    assert rewards.profile is not None
    return rewards.profile.find(SCORE_RISES_ID) is not None


@pytest.fixture
def scroller(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
) -> str:
    """A game with a score that jumps, whose first go covered ground on a screen that
    scrolls. The score's id."""
    connection.connect("fake", seed=3)
    k = teach(discovery, bus)
    rises._jumping(discovery, monkeypatch, (12, 0))
    bus.publish(GoStarted(0))
    bus.publish(GroundCovered(10, 3, scrolls=True))
    score = k.at(rises.RAM, rises.LAYOUT.score)
    assert score is not None
    return score.id


# ------------------------------------------------------------ criterion 1


def test_a_score_pays_though_ground_is_covered_once_the_buttons_fire(
    scroller: str,
    rewards: RewardService,
    bus: EventBus,
    earned: list[RewardEarned],
    caplog: pytest.LogCaptureFixture,
) -> None:
    bus.publish(GoStarted(100))  # nothing is known to fire: as before
    assert not _row(rewards)
    with caplog.at_level(logging.INFO, logger=LOG):
        bus.publish(GoStarted(200, fires=True))
    assert _row(rewards)
    (said,) = [r.getMessage() for r in caplog.records]
    assert said.endswith(
        "rose 12 times, 0 of them straight after another, and the AI's buttons fire "
        "shots: from now on each rise of it pays."
    )
    profile = rewards.profile
    assert profile is not None and profile.get(SCORE_RISES_ID).notes == SCORE_FIRES_NOTE
    # Each rise pays, and new ground goes on paying too.
    earned.clear()
    rises._rise(bus, 210, scroller, 0, 20)
    bus.publish(GroundCovered(220, 1, scrolls=True))
    rises._rise(bus, 230, scroller, 20, 40)
    paid = [
        (e.frame, e.behaviour_ids)
        for e in earned
        if {SCORE_RISES_ID, GROUND_ID} & {*e.behaviour_ids}
    ]
    assert paid == [(210, (SCORE_RISES_ID,)), (220, (GROUND_ID,)), (230, (SCORE_RISES_ID,))]


# ------------------------------------------------------------ criterion 2


def test_the_other_conditions_stand(
    scroller: str,
    rewards: RewardService,
    discovery: DiscoveryService,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert scroller
    # A go that starts off play, and a score that counts step after step.
    bus.publish(GoStarted(100, in_play=False, fires=True))
    assert not _row(rewards)
    rises._jumping(discovery, monkeypatch, (500, 450))
    bus.publish(GoStarted(200, fires=True))
    assert not _row(rewards)
    # A row a person took away stays away.
    rises._jumping(discovery, monkeypatch, (12, 0))
    bus.publish(GoStarted(300, fires=True))
    assert _row(rewards)
    rewards.dismiss(SCORE_RISES_ID)
    bus.publish(GoStarted(400, fires=True))
    assert not _row(rewards)


def test_without_ground_the_words_are_as_they_were(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    connection.connect("fake", seed=3)
    teach(discovery, bus)
    rises._jumping(discovery, monkeypatch, (12, 0))
    bus.publish(GoStarted(0, fires=True))
    assert not _row(rewards)  # a whole go is asked for, as before
    with caplog.at_level(logging.INFO, logger=LOG):
        bus.publish(GoStarted(100, fires=True))
    assert any("no new ground was found in a whole go" in r.getMessage() for r in caplog.records)
    profile = rewards.profile
    assert profile is not None and profile.get(SCORE_RISES_ID).notes == SCORE_RISES_NOTE


# ------------------------------------------------------------ criterion 3


@pytest.mark.parametrize("askings", [None, 0, 1, 2])
def test_the_go_s_start_says_whether_the_buttons_fire(
    lab: episodes.Lab, askings: int | None
) -> None:
    lab.connection.connect("fake", seed=3)
    episodes.teach(lab)
    answers = None if askings is None else FireAnswers()
    for _ in range(askings or 0):
        assert answers is not None
        answers.told(["up"], {"a": [Fired(6, (4, 4), 5.0)]})
    starts: list[GoStarted] = []
    lab.bus.subscribe(GoStarted, starts.append)
    r = episodes.runner(lab, frames_per_step=4, max_steps=3, shooting=answers)
    r.begin()
    r.finish()
    # One sighting may be anything that flew by; two are the game's answer (T-1213).
    assert [s.fires for s in starts] == [askings == 2]
