"""T-1202: a lives guess seen to fall by more than one at once, in two goes or more,
comes after every lives guess that has not.

On Boss's PC (20 Dec, stage 3d) Bubble Bobble's lives moved from the real count,
ram[46] (every answer "the controls went and came back 8 steps after", 1 of 1 at the
time), to ram[1032] ("3 of 3"). ram[1032] then fell by more than one in one step in
every go from 2 to 12. Each go set it aside for the rest of that go (T-1125), and
each next go counted on it again: the knowledge never heard of it.
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.emulator.registry import default_registry
from retro_ai_lab.services import ConnectionService, DiscoveryUpdated, ObservationService
from retro_ai_lab.services.discovery import DiscoveryService
from retro_ai_lab.training import service as service_module
from retro_ai_lab.training.episode import EpisodeSignals
from retro_ai_lab.training.records import Mode
from retro_ai_lab.understanding.knowledge import (
    COUNTED_ON,
    COUNTED_ON_WORDS,
    FELL_AT_ONCE,
    JUMPS_SAY,
    LOST_CONTROL,
    Evidence,
    Variable,
    VariableKind,
    fell_at_once_words,
    lost_control_words,
    rank_among,
    why_ahead,
)
from tests.unit.training import test_service as service_tests
from tests.unit.training.test_jumping_life_count import GUESS, a_go, reads
from tests.unit.training.test_service import RAM, SURE

lab = service_tests.lab  # the fake game behind the real services (pytest fixture)

LIVES = VariableKind.LIVES
MARK = Evidence(COUNTED_ON, COUNTED_ON_WORDS, 0.0)
LOST = Evidence(LOST_CONTROL, lost_control_words(8), 0.0)
JUMP = Evidence(FELL_AT_ONCE, fell_at_once_words(5, 2), 0.0)


def guess(offset: int, *evidence: Evidence, **kw: object) -> Variable:
    return Variable(
        id=f"v{offset}",
        region="ram",
        offset=offset,
        kind=kw.pop("kind", LIVES),  # type: ignore[arg-type]
        evidence=(Evidence("test", "", 4.5), *evidence),
        **kw,  # type: ignore[arg-type]
    )


def first(*guesses: Variable) -> Variable:
    return min(guesses, key=rank_among(guesses))


def test_bubble_bobbles_count_comes_back_before_a_rival_that_jumps() -> None:
    assert JUMPS_SAY == 2
    count = guess(46, MARK, LOST)  # 1 of 1, counted on
    rival = guess(1032, LOST, LOST, LOST, JUMP, JUMP)  # 3 of 3, fell at once in two goes
    assert first(count, rival) is count
    assert why_ahead(count, rival) == (
        "the other fell by more than one at once in 2 goes, and a count of lives falls by one"
    )
    assert why_ahead(rival, count) == ""
    assert fell_at_once_words(5, 2) == "Fell from 5 to 2 in one step."


def test_one_jump_changes_nothing() -> None:
    count = guess(46, MARK, LOST)
    rival = guess(1032, LOST, LOST, LOST, JUMP)
    assert first(count, rival) is rival
    assert "clearly said more for it" in why_ahead(rival, count)


def test_a_confirmed_guess_and_other_kinds_are_not_moved() -> None:
    sure = guess(1032, JUMP, JUMP, confirmed=True)
    plain = guess(46)
    assert first(sure, plain) is sure
    scores = (guess(9, JUMP, JUMP, kind=VariableKind.SCORE), guess(8, kind=VariableKind.SCORE))
    rank = rank_among(scores)
    assert rank(scores[0])[3] == rank(scores[1])[3]  # the part reads lives guesses only


# ------------------------------------------------------------ the discovery service


@pytest.fixture
def bus() -> EventBus:
    return EventBus(on_error=lambda exc, event, handler: (_ for _ in ()).throw(exc))


def test_the_discovery_service_keeps_the_line(bus: EventBus) -> None:
    connection = ConnectionService(default_registry(), bus)
    observation = ObservationService(connection, bus)
    discovery = DiscoveryService(connection, observation, bus, experiment_every=None)
    connection.connect("fake", seed=3)
    k = discovery.knowledge
    assert k is not None
    lives = k.propose(RAM, 40, kind=LIVES, name="Lives", evidence=SURE)
    score = k.propose(RAM, 41, kind=VariableKind.SCORE, name="Score", evidence=SURE)
    told: list[DiscoveryUpdated] = []
    bus.subscribe(DiscoveryUpdated, told.append)
    after = discovery.fell_at_once(lives.id, 5, 2, frame=99)
    assert after is not None
    lines = [e for e in after.evidence if e.kind == FELL_AT_ONCE]
    assert [(e.detail, e.weight, e.frame) for e in lines] == [
        ("Fell from 5 to 2 in one step.", 0.0, 99)
    ]
    assert told and told[-1].changed[0].id == lives.id
    # Left alone: another kind, an id it does not hold, a confirmed or rejected guess.
    assert discovery.fell_at_once(score.id, 5, 2) is None
    assert discovery.fell_at_once("ram:999", 5, 2) is None
    k.confirm(lives.id)
    assert discovery.fell_at_once(lives.id, 5, 2) is None
    assert sum(e.kind == FELL_AT_ONCE for e in k.get(lives.id).evidence) == 1


# ------------------------------------------------------------ the go tells it


def test_a_go_tells_of_a_fall_at_once_and_only_that(
    bus: EventBus, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    heard: list[tuple[str, int, int]] = []
    signals = a_go(bus)
    signals.tell_falls_at_once(lambda v, before, after: heard.append((v, before, after)))
    reads(bus, GUESS, 6, 5, 2, 1)  # by one, then 5 to 2 at once, then by one
    assert heard == [(GUESS, 5, 2)]
    assert signals.set_aside == (GUESS,)
    quiet: list[tuple[str, int, int]] = []
    other = a_go(bus)
    other.tell_falls_at_once(lambda v, b, a: quiet.append((v, b, a)))
    # Down by one to nought, then the game over's new lives (T-1050): no jump.
    reads(bus, GUESS, 3, 2, 1, 0, 3, 2)
    assert quiet == []
    other.tell_falls_at_once(None)


def test_the_service_hands_each_go_the_discovery_service(
    lab: service_tests.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    made: list[dict[str, object]] = []
    real = service_module.EpisodeRunner

    def building(*args: object, **kw: object) -> object:
        made.append(kw)
        return real(*args, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(service_module, "EpisodeRunner", building)
    lab.connect()
    t = lab.training
    t.start(Mode.INDEPENDENT)
    assert t.step()
    assert made[-1]["fell_at_once"] == lab.discovery.fell_at_once
    t.stop()


def test_signals_without_a_listener_still_set_aside(bus: EventBus) -> None:
    signals: EpisodeSignals = a_go(bus)
    reads(bus, GUESS, 6, 2)
    assert signals.set_aside == (GUESS,)
