"""T-1188: a score is dropped for moving by itself only when it does so from two spots.

On Boss's PC (19 Dec) Smash T.V.'s score rose from the spot goes started from with
nothing pressed, for something under way when the spot was saved. The check runs
from that spot, the game plays the same from it, and the second look dropped the
score the AI was being paid for: one piece of evidence, seen twice.
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.emulator.fake.toy_racer import LAYOUT
from retro_ai_lab.services import ConnectionService, DiscoveryService
from retro_ai_lab.services.discovery import MOVES_ALONE, DiscoveryUpdated
from retro_ai_lab.understanding import Knowledge, VariableKind
from tests.unit.services.test_discovery import bus, connection, discovery, observation

__all__ = ["bus", "connection", "discovery", "observation"]  # the fixtures, used by name

A = (0, 1)  # (slot, checkpoints taken): the spot goes start from
B = (0, 2)  # the spot after a new checkpoint
MOVED = {("ram", LAYOUT.timer)}


def score_guess(
    discovery: DiscoveryService, connection: ConnectionService
) -> tuple[Knowledge, str]:
    connection.connect("fake", seed=5)
    k = discovery.knowledge
    assert k is not None
    return k, k.propose("ram", LAYOUT.timer, kind=VariableKind.SCORE, name="Timer as score").id


def test_a_second_look_from_the_same_spot_is_no_second_piece_of_evidence(
    discovery: DiscoveryService,
    connection: ConnectionService,
    bus: EventBus,
    caplog: pytest.LogCaptureFixture,
) -> None:
    k, vid = score_guess(discovery, connection)
    seen: list[DiscoveryUpdated] = []
    bus.subscribe(DiscoveryUpdated, seen.append)
    caplog.set_level(logging.INFO, logger="retro_ai_lab.services.discovery")
    assert [v.id for v in discovery.doubt_self_moving(MOVED, frame=1, start=A)] == [vid]
    assert not k.get(vid).rejected
    told = (len(seen), caplog.text)
    assert discovery.doubt_self_moving(MOVED, frame=2, start=A) == ()
    assert not k.get(vid).rejected
    assert sum(e.kind == MOVES_ALONE for e in k.get(vid).evidence) == 1
    assert (len(seen), caplog.text) == told  # nothing new was said
    assert [v.id for v in discovery.doubt_self_moving(MOVED, frame=3, start=B)] == [vid]
    assert k.get(vid).rejected  # seen from another spot: dropped, as before
    assert "1 dropped (Timer as score)" in caplog.text


def test_an_older_doubt_needs_two_spots_more(
    discovery: DiscoveryService, connection: ConnectionService
) -> None:
    k, vid = score_guess(discovery, connection)
    discovery.doubt_self_moving(MOVED)  # no spot noted, as an earlier session's doubt
    assert discovery.doubt_self_moving(MOVED, start=A) == ()
    assert not k.get(vid).rejected
    assert discovery.doubt_self_moving(MOVED, start=A) == ()
    discovery.doubt_self_moving(MOVED, start=B)
    assert k.get(vid).rejected


def test_with_no_spot_every_second_look_drops_as_before(
    discovery: DiscoveryService, connection: ConnectionService
) -> None:
    k, vid = score_guess(discovery, connection)
    discovery.doubt_self_moving(MOVED, start=A)
    discovery.doubt_self_moving(MOVED)
    assert k.get(vid).rejected


def test_the_service_says_which_spot_it_looked_from(
    tmp_path: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    from retro_ai_lab.training import Mode
    from tests.unit.training import test_service as in_service

    lab = in_service.lab.__wrapped__(tmp_path)  # type: ignore[attr-defined]
    lab.connect()
    told: list[object] = []
    real = lab.discovery.doubt_self_moving

    def noting(*args: object, **kw: object):  # type: ignore[no-untyped-def]
        told.append(kw.get("start"))
        return real(*args, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(lab.discovery, "doubt_self_moving", noting)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    assert t.step()
    t.stop()
    harness = t._harness
    assert harness is not None and told == [(harness.slot, harness.taken)]


def test_a_knowledge_taken_in_anew_starts_with_no_spots_noted(
    discovery: DiscoveryService, connection: ConnectionService, tmp_path: object
) -> None:
    from pathlib import Path

    k, vid = score_guess(discovery, connection)
    discovery.doubt_self_moving(MOVED, start=A)  # doubted, from A
    shared = Path(str(tmp_path)) / "shared.json"
    discovery.export_to(shared)
    fresh = discovery.import_from(shared)  # the same guesses, the doubt with them
    assert any(e.kind == MOVES_ALONE for e in fresh.get(vid).evidence)
    assert discovery.doubt_self_moving(MOVED, start=B) == ()  # no spot noted for it here
    assert not fresh.get(vid).rejected
