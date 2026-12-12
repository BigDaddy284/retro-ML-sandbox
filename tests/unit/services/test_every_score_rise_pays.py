"""T-1089: where the AI covers no ground, every rise of a score that jumps pays.

Boss's Smash T.V. (1 Dec): one arena, so no new ground; the score goes up by the
usual amount for each enemy shot, and the "jumps up" row pays only a rise of at
least three times the usual one, so the AI was paid for 2 or 3 rises a go and
learned nothing from the rest. After a whole go with no ground covered since the
game was connected, where the AI's best score guess rises in separate jumps, a
"<score> goes up" row is added: each rise pays, past the best the go has reached.
A score that rises step after step (the practice racer's counts each unit driven)
counts the way gone, which progress and ground pay, and gets no row.
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.emulator.fake.toy_racer import LAYOUT
from retro_ai_lab.observation.memory import MemorySnapshot
from retro_ai_lab.rewards import RewardProfile
from retro_ai_lab.rewards.score_rises import (
    RISES_IN_A_ROW,
    RISES_SEEN,
    SCORE_RISES_ID,
    SCORE_RISES_POINTS,
    ensure_score_rises_row,
    in_jumps,
)
from retro_ai_lab.services import (
    ConnectionService,
    DiscoveryService,
    DiscoveryUpdated,
    GoStarted,
    GroundCovered,
    RewardEarned,
    RewardProfileChanged,
    RewardService,
)
from retro_ai_lab.understanding import (
    Encoding,
    EventDetector,
    EventKind,
    GameEvent,
    Knowledge,
    VariableKind,
)
from tests.unit.services import test_rewards as base
from tests.unit.services.test_rewards import RAM, SURE, teach
from tests.unit.training import test_service as the_service
from tests.unit.training.test_service import Lab

bus = base.bus  # the real services on the practice racer (pytest fixtures)
connection = base.connection
discovery = base.discovery
store = base.store
rewards = base.rewards
earned = base.earned
changes = base.changes
lab = the_service.lab  # the practice racer behind the training service


# ------------------------------------------------------------- the detector


def _snapshot(frame: int, score: int) -> MemorySnapshot:
    ram = bytearray(16)
    ram[4:6] = score.to_bytes(2, "little")
    return MemorySnapshot(frame, {RAM: bytes(ram)})


def _detector() -> tuple[EventDetector, str]:
    k = Knowledge("game")
    score = k.propose(
        RAM, 4, encoding=Encoding.U16LE, kind=VariableKind.SCORE, name="Score", evidence=SURE
    )
    return EventDetector(k), score.id


def test_a_score_counting_step_after_step_rises_in_a_row() -> None:
    detector, score = _detector()
    for frame in range(21):
        detector.observe(_snapshot(frame, frame))
    # Each rise is one of a run longer than a sum written in two parts (T-1154).
    assert detector.rises(score) == (20, 20)
    assert not in_jumps(*detector.rises(score))


def test_a_score_going_up_for_each_enemy_shot_rises_in_jumps() -> None:
    detector, score = _detector()
    value = 0
    for frame in range(60):
        if frame % 5 == 4:
            value += 100
        detector.observe(_snapshot(frame, value))
    assert detector.rises(score) == (12, 0)
    assert in_jumps(*detector.rises(score))
    # Enemies one step after the other: up to three, as a sum written in parts is
    # (T-1154, T-1156), none in a row; a fourth straight after makes all four in a row.
    detector.observe(_snapshot(60, value))
    detector.observe(_snapshot(61, value + 100))
    detector.observe(_snapshot(62, value + 200))
    detector.observe(_snapshot(63, value + 300))
    assert detector.rises(score) == (15, 0)
    detector.observe(_snapshot(64, value + 400))
    assert detector.rises(score) == (16, 4)


def test_what_does_not_count_as_a_rise() -> None:
    detector, score = _detector()
    detector.observe(_snapshot(0, 50))  # the first look: no rise
    detector.observe(_snapshot(1, 50))
    detector.observe(_snapshot(2, 20))  # a fall
    assert detector.rises(score) == (0, 0)
    detector.observe(_snapshot(3, 30))
    # The app put the game back: a rise after that follows no rise of play.
    detector.rebase(_snapshot(4, 10))
    detector.observe(_snapshot(5, 40))
    assert detector.rises(score) == (2, 0)
    # A new go: the counts are kept, the run is not.
    detector.reset()
    detector.observe(_snapshot(6, 0))
    detector.observe(_snapshot(7, 5))
    assert detector.rises(score) == (3, 0)
    # Nothing for a value that is not a score, or one the knowledge does not hold.
    assert detector.rises("nothing") == (0, 0)


def test_counted_by_place_through_a_new_guess_at_the_same_bytes() -> None:
    k = Knowledge("game")
    score = k.propose(
        RAM, 4, encoding=Encoding.U16LE, kind=VariableKind.SCORE, name="Score", evidence=SURE
    )
    detector = EventDetector(k)
    for frame, value in enumerate((0, 10, 10, 20)):
        detector.observe(_snapshot(frame, value))
    k.support(score.id, *SURE)  # the review sees more: a new watch, the same place
    detector.observe(_snapshot(4, 20))
    detector.observe(_snapshot(5, 30))
    assert detector.rises(score.id) == (3, 0)


def test_in_jumps() -> None:
    assert (RISES_SEEN, RISES_IN_A_ROW) == (10, 3)  # one in three (T-1156: it was 2)
    assert in_jumps(10, 3) and in_jumps(100, 33)
    assert not in_jumps(9, 0)  # too few to tell
    assert not in_jumps(10, 4) and not in_jumps(99, 33) and not in_jumps(0, 0)


# -------------------------------------------------------------- the row


def test_the_row_is_added_once_follows_the_guess_and_not_when_dismissed() -> None:
    k = Knowledge("game")
    one = k.propose(RAM, 4, kind=VariableKind.SCORE, name="Score", evidence=SURE)
    two = k.propose(RAM, 8, kind=VariableKind.SCORE, name="Score", evidence=SURE)
    profile = RewardProfile("game")
    assert ensure_score_rises_row(profile, one, "Score")
    row = profile.find(SCORE_RISES_ID)
    assert row is not None
    assert row.name == "Score goes up" and row.trigger.kind is EventKind.UP
    assert row.trigger.variable_id == one.id
    assert row.suggested == SCORE_RISES_POINTS == 5.0
    assert not ensure_score_rises_row(profile, one, "Score")  # once
    profile.set_value(SCORE_RISES_ID, 2.0)
    assert ensure_score_rises_row(profile, two, "Score (2nd guess)")
    row = profile.find(SCORE_RISES_ID)
    assert row is not None and row.trigger.variable_id == two.id
    assert row.name == "Score (2nd guess) goes up" and row.value == 2.0  # the person's points
    profile.remove(SCORE_RISES_ID)
    profile.dismiss(SCORE_RISES_ID)
    assert not ensure_score_rises_row(profile, one, "Score")
    assert profile.find(SCORE_RISES_ID) is None


# ----------------------------------------------------------- the service


def _jumping(discovery: DiscoveryService, monkeypatch: pytest.MonkeyPatch, counts: object) -> None:
    monkeypatch.setattr(discovery, "score_rises", lambda variable_id: counts)


def _rise(bus: EventBus, frame: int, score_id: str, before: int, value: int) -> None:
    up = GameEvent(EventKind.UP, frame, score_id, "", before, value)
    bus.publish(DiscoveryUpdated((), (), (up,), ()))


def test_after_a_whole_go_with_no_ground_each_rise_of_a_jumping_score_pays(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    earned: list[RewardEarned],
    changes: list[RewardProfileChanged],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    connection.connect("fake", seed=3)
    k = teach(discovery, bus)
    score = k.at(RAM, LAYOUT.score)
    assert score is not None
    _jumping(discovery, monkeypatch, (12, 3))
    bus.publish(GoStarted(0))  # the first go: nothing is known of it yet
    assert rewards.profile is not None and rewards.profile.find(SCORE_RISES_ID) is None
    with caplog.at_level(logging.INFO, logger="retro_ai_lab.services.rewards"):
        bus.publish(GoStarted(100))
    row = rewards.profile.find(SCORE_RISES_ID)
    assert row is not None and row.trigger.variable_id == score.id
    assert changes[-1] == RewardProfileChanged((SCORE_RISES_ID,), (), (), "suggestions")
    assert score.id in discovery.asked  # its every move is asked for
    said = [r.getMessage() for r in caplog.records]
    assert said == [
        f"{score.display_name} rose 12 times, 3 of them straight after another, and no "
        "new ground was found in a whole go: from now on each rise of it pays."
    ]
    # Each rise pays, past the best the go has reached; a fall and a climb back do not.
    earned.clear()
    _rise(bus, 110, score.id, 0, 100)
    _rise(bus, 120, score.id, 100, 200)
    _rise(bus, 130, score.id, 50, 150)  # back up after a fall, not past 200
    _rise(bus, 140, score.id, 150, 300)
    mine = [e for e in earned if SCORE_RISES_ID in e.behaviour_ids]
    assert [(e.frame, e.amount) for e in mine] == [
        (110, row.value),
        (120, row.value),
        (140, row.value),
    ]
    # A new go starts from nothing.
    bus.publish(GoStarted(200))
    earned.clear()
    _rise(bus, 210, score.id, 0, 100)
    assert [e.frame for e in earned if SCORE_RISES_ID in e.behaviour_ids] == [210]
    # It is the person's row: switched off, it pays nothing.
    rewards.set_enabled(SCORE_RISES_ID, False)
    _rise(bus, 220, score.id, 100, 400)
    assert [e.frame for e in earned if SCORE_RISES_ID in e.behaviour_ids] == [210]


def test_no_row_where_ground_is_covered_or_the_score_counts_step_after_step(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection.connect("fake", seed=3)
    teach(discovery, bus)
    # The score counts step after step: no row, go after go.
    _jumping(discovery, monkeypatch, (500, 450))
    for frame in (0, 100, 200):
        bus.publish(GoStarted(frame))
    assert rewards.profile is not None and rewards.profile.find(SCORE_RISES_ID) is None
    # Too few rises to tell.
    _jumping(discovery, monkeypatch, (9, 0))
    bus.publish(GoStarted(300))
    assert rewards.profile.find(SCORE_RISES_ID) is None
    # It jumps, but the AI has covered ground since the game was connected.
    _jumping(discovery, monkeypatch, (12, 0))
    bus.publish(GroundCovered(310, 1, scrolls=True))  # on a screen that scrolls (T-1144)
    bus.publish(GoStarted(400))
    assert rewards.profile.find(SCORE_RISES_ID) is None
    # Connected again: no ground yet, and after a whole go the row comes.
    connection.disconnect()
    connection.connect("fake", seed=3)
    teach(discovery, bus)
    bus.publish(GoStarted(0))
    assert rewards.profile is not None and rewards.profile.find(SCORE_RISES_ID) is None
    bus.publish(GoStarted(100))
    assert rewards.profile.find(SCORE_RISES_ID) is not None


def test_no_row_without_a_score_guess_or_where_a_person_removed_it(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection.connect("fake", seed=3)
    _jumping(discovery, monkeypatch, (12, 0))
    bus.publish(GoStarted(0))
    bus.publish(GoStarted(100))  # no score guess yet
    assert rewards.profile is not None and rewards.profile.find(SCORE_RISES_ID) is None
    teach(discovery, bus)
    bus.publish(GoStarted(200))
    assert rewards.profile.find(SCORE_RISES_ID) is not None
    assert rewards.dismiss(SCORE_RISES_ID) == SCORE_RISES_ID  # a person took it out
    bus.publish(GoStarted(300))
    assert rewards.profile.find(SCORE_RISES_ID) is None
    rewards.suggest_again()  # ... and asked for the suggestions back
    bus.publish(GoStarted(400))
    assert rewards.profile.find(SCORE_RISES_ID) is not None


def test_the_row_follows_the_ais_best_score_guess(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection.connect("fake", seed=3)
    k = teach(discovery, bus)
    _jumping(discovery, monkeypatch, (12, 0))
    bus.publish(GoStarted(0))
    bus.publish(GoStarted(100))
    assert rewards.profile is not None
    first = rewards.profile.find(SCORE_RISES_ID)
    assert first is not None
    score = k.at(RAM, LAYOUT.score)
    assert score is not None and first.trigger.variable_id == score.id
    k.reject(score.id)  # a person says that is no score
    other = k.propose(
        RAM,
        LAYOUT.frame,
        encoding=Encoding.U16LE,
        kind=VariableKind.SCORE,
        name="Points",
        evidence=SURE,
    )
    bus.publish(DiscoveryUpdated((other,), (), (), ()))
    row = rewards.profile.find(SCORE_RISES_ID)
    assert row is not None and row.trigger.variable_id == other.id
    assert other.id in discovery.asked


def test_the_practice_racer_gets_no_row(lab: Lab) -> None:
    """Its score counts each unit driven. With no screen watch there is no ground,
    so only the way its score rises keeps the row out, go after go."""
    k = lab.connect()
    score = k.best(VariableKind.SCORE)
    assert score is not None
    lab.training.set_go_until_over(True)
    lab.training.train(4)
    rises, in_a_row = lab.discovery.score_rises(score.id)
    assert rises >= RISES_SEEN and not in_jumps(rises, in_a_row)
    assert lab.rewards.profile is not None
    assert lab.rewards.profile.find(SCORE_RISES_ID) is None
