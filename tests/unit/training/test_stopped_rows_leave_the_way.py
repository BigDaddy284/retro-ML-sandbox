"""T-1134: a reward row that stops paying for what it paid leaves the remembered way.

Boss's Smash T.V. (t1133, 9 Dec): the score row paid each rise of a value the fire
buttons move, then followed a new best score guess and paid once a go. The way the
AI remembered kept its worth of 543, which nothing paid any more, and no later go
could match it. A row pointed at another value, or switched off, now counts for the
way as a row removed (T-1027).
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.emulator.fake.toy_racer import LAYOUT as RACER
from retro_ai_lab.rewards.score_rises import SCORE_RISES_ID
from retro_ai_lab.services import (
    ConnectionService,
    DiscoveryService,
    DiscoveryUpdated,
    GoStarted,
    RewardProfileChanged,
    RewardService,
)
from retro_ai_lab.training.episode import EpisodeSignals
from retro_ai_lab.understanding import Encoding, VariableKind
from tests.unit.services import test_rewards as base
from tests.unit.services.test_rewards import RAM, SURE, teach
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import Lab, steps
from tests.unit.training.test_remembered_way import remembering
from tests.unit.training.test_remembered_way_paid_by import EPISODE, said

bus = base.bus  # the real services on the practice racer (pytest fixtures)
connection = base.connection
discovery = base.discovery
store = base.store
rewards = base.rewards
changes = base.changes
lab = going_back.lab  # the practice hopper behind the real services

REWARDS_LOG = "retro_ai_lab.services.rewards"


def _score_row_on(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
) -> str:
    """The racer connected, its score guess taught, and the score row added for it
    (as T-1089 adds it: a whole go with no ground, the score rising in jumps).
    Returns the guess's id."""
    connection.connect("fake", seed=3)
    k = teach(discovery, bus)
    monkeypatch.setattr(discovery, "score_rises", lambda variable_id: (12, 0))
    bus.publish(GoStarted(0))
    bus.publish(GoStarted(100))
    score = k.at(RAM, RACER.score)
    assert score is not None and rewards.profile is not None
    row = rewards.profile.find(SCORE_RISES_ID)
    assert row is not None and row.trigger.variable_id == score.id
    return score.id


# ------------------------------------------------------------ the rewards service


def test_the_score_row_moved_to_another_guess_is_announced_as_stopped(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    changes: list[RewardProfileChanged],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    first = _score_row_on(rewards, connection, discovery, bus, monkeypatch)
    # Added the first time: nothing it paid before, nothing stopped.
    added = [c for c in changes if SCORE_RISES_ID in c.added]
    assert added == [RewardProfileChanged((SCORE_RISES_ID,), (), (), "suggestions")]
    assert added[0].stopped == ()
    # The AI's best score guess changes: the row follows it, and what it paid stops.
    k = discovery.knowledge
    assert k is not None
    old_name = k.get(first).display_name
    k.reject(first)
    other = k.propose(
        RAM,
        RACER.frame,
        encoding=Encoding.U16LE,
        kind=VariableKind.SCORE,
        name="Points",
        evidence=SURE,
    )
    changes.clear()
    with caplog.at_level(logging.INFO, logger=REWARDS_LOG):
        bus.publish(DiscoveryUpdated((other,), (), (), ()))
    assert rewards.profile is not None
    row = rewards.profile.find(SCORE_RISES_ID)
    assert row is not None and row.trigger.variable_id == other.id
    moved = [c for c in changes if SCORE_RISES_ID in c.added]
    assert moved == [
        RewardProfileChanged((SCORE_RISES_ID,), (), (), "suggestions", (SCORE_RISES_ID,))
    ]
    lines = [r.getMessage() for r in caplog.records if r.name == REWARDS_LOG]
    assert (
        f"The AI now takes {other.display_name} for the score, not {old_name}: from now on "
        "each rise of it pays, and what the old guess paid no longer counts."
    ) in lines
    # Nothing new: the row stays where it is, and nothing more is announced as stopped.
    changes.clear()
    bus.publish(DiscoveryUpdated((), (), (), ()))
    assert all(c.stopped == () for c in changes)


def test_a_row_switched_off_is_announced_as_stopped_and_one_switched_on_is_not(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    changes: list[RewardProfileChanged],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _score_row_on(rewards, connection, discovery, bus, monkeypatch)
    changes.clear()
    rewards.set_enabled(SCORE_RISES_ID, False)
    assert changes == [
        RewardProfileChanged((), (SCORE_RISES_ID,), (), "control", (SCORE_RISES_ID,))
    ]
    assert rewards.profile is not None
    assert not rewards.profile.get(SCORE_RISES_ID).enabled
    # Switched off again: it paid nothing since, so nothing stops.
    changes.clear()
    rewards.set_enabled(SCORE_RISES_ID, False)
    assert changes == [RewardProfileChanged((), (SCORE_RISES_ID,), (), "control")]
    # Switched on, or its points changed: it pays as before, nothing stopped.
    changes.clear()
    rewards.set_enabled(SCORE_RISES_ID, True)
    rewards.set_value(SCORE_RISES_ID, 2.0)
    rewards.increase(SCORE_RISES_ID)
    assert [c.stopped for c in changes] == [(), (), ()]
    assert rewards.profile.get(SCORE_RISES_ID).enabled


def test_a_persons_row_the_suggestions_switch_off_is_announced_as_stopped(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    changes: list[RewardProfileChanged],
) -> None:
    connection.connect("fake", seed=3)
    k = teach(discovery, bus)
    profile = rewards.profile
    assert profile is not None
    lives = k.at(RAM, RACER.lives)
    assert lives is not None
    automatic = [b for b in profile if b.trigger.variable_id == lives.id and b.enabled]
    assert automatic, "the racer's lives guess has a suggested row"
    mine = automatic[0].id
    rewards.set_value(mine, -7.0)  # a person set it: it is theirs, and kept
    off_already = {b.id for b in profile if not b.enabled}
    changes.clear()
    k.reject(lives.id)  # the value is no lives count after all
    rewards.refresh_suggestions()
    assert profile.find(mine) is not None and not profile.get(mine).enabled
    announced = [c for c in changes if c.reason == "suggestions"]
    assert len(announced) == 1
    assert mine in announced[0].updated and mine in announced[0].stopped
    # Only rows that were on are stopped; ones removed are in ``removed`` alone.
    assert not set(announced[0].stopped) & off_already
    assert not set(announced[0].stopped) & set(announced[0].removed)


# ------------------------------------------------------------ the signals


def test_the_signals_hand_on_stopped_rows_with_the_removed_ones() -> None:
    bus = EventBus()
    signals = EpisodeSignals(bus)
    bus.publish(RewardProfileChanged(("a",), (), (), "suggestions", ("a",)))
    assert signals.take_gone() == frozenset({"a"})
    bus.publish(RewardProfileChanged((), ("b",), ("c",), "control", ("b",)))
    assert signals.take_gone() == frozenset({"b", "c"})
    bus.publish(RewardProfileChanged(("d",), ("e",), (), "suggestions"))
    assert signals.take_gone() == frozenset()


# ------------------------------------------------------------ the way


def test_a_way_paid_by_the_score_row_is_valued_again_when_the_row_moves(
    lab: Lab, caplog: pytest.LogCaptureFixture
) -> None:
    r, route, harness = remembering(lab, ways_per_go=0)
    walk = lab.move("right")
    lab.agent.script.extend([walk] * 80)
    # A way of 10 steps: each paid 1 by new ground and 9 by the score row.
    route.begin((harness.slot, harness.taken))
    for at in range(10):
        route.did(walk, 10.0 * (at + 1), [("ground", 1.0), (SCORE_RISES_ID, 9.0)])
    assert route.end() and route.paid == 100.0
    # The rewards service's word when the score row follows another guess.
    lab.bus.publish(
        RewardProfileChanged((SCORE_RISES_ID,), (), (), "suggestions", (SCORE_RISES_ID,))
    )
    with caplog.at_level(logging.INFO, logger=EPISODE):
        r.begin()
    assert len(said(caplog)) == 1
    assert said(caplog)[0].endswith(
        "What that paid is taken out of the way the AI remembers: it is worth 10.0 "
        "points now, not 100.0."
    )
    assert r.remembered == 10 and route.paid == 10.0
    steps(r, 3)
    r.finish()
    # Valued at what is left, the way is replaced by another go paid more than that: 12
    # steps paid 1.5 each by new ground (18 points; against the old figure, 100, it
    # was turned down, as below).
    other = lab.move("left")
    route.begin((harness.slot, harness.taken))
    for at in range(12):
        route.did(other, 1.5 * (at + 1), [("ground", 1.5)])
    assert route.end() and route.paid == 18.0 and len(route.moves) == 12


def test_without_the_word_the_way_keeps_a_worth_nothing_pays(lab: Lab) -> None:
    """What happened on Boss's PC: the row moved and nothing was said to the way."""
    r, route, harness = remembering(lab, ways_per_go=0)
    walk = lab.move("right")
    lab.agent.script.extend([walk] * 80)
    route.begin((harness.slot, harness.taken))
    for at in range(10):
        route.did(walk, 10.0 * (at + 1), [("ground", 1.0), (SCORE_RISES_ID, 9.0)])
    assert route.end() and route.paid == 100.0
    lab.bus.publish(RewardProfileChanged((SCORE_RISES_ID,), (), (), "suggestions"))
    r.begin()
    assert route.paid == 100.0
    steps(r, 3)
    r.finish()
    other = lab.move("left")
    route.begin((harness.slot, harness.taken))
    for at in range(12):
        route.did(other, 1.5 * (at + 1), [("ground", 1.5)])
    assert not route.end() and route.paid == 100.0 and len(route.moves) == 10
