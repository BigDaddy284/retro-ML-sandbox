"""T-1091: the AI's switch guesses that never move in play are dropped.

Boss's Smash T.V. was saved with 67,425 guesses after one load of the game's
memory had made 66,000 of them (T-1090 stops that happening again). Each
review, each save and each new ranking of the guesses went through them all.
Once the game has been played for ``STILL_AFTER`` steps since it was connected,
a review drops every switch guess of the AI's own whose bytes did not move once
in them, unless a person had a say in it or the AI acts on it.
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.emulator.registry import default_registry
from retro_ai_lab.observation.memory import MemorySnapshot
from retro_ai_lab.services import ConnectionService, DiscoveryService, ObservationService
from retro_ai_lab.services.discovery import STILL_AFTER
from retro_ai_lab.understanding import Encoding, Evidence, Knowledge, Variable, VariableKind
from retro_ai_lab.understanding.knowledge import BELIEVED_PER_KIND, Relationship

SIZE = 4096
SURE = [Evidence("test", "", 6.0)]
WEAK = [Evidence("two-values", "Only ever two different values.", 1.5)]


class Lab:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.bus = EventBus(on_error=lambda exc, event, handler: (_ for _ in ()).throw(exc))
        self.connection = ConnectionService(default_registry(), self.bus)
        self.observation = ObservationService(self.connection, self.bus)
        self.discovery = DiscoveryService(
            self.connection, self.observation, self.bus, review_every=10**9, experiment_every=None
        )
        self.ram = bytearray(SIZE)
        self.monkeypatch = monkeypatch
        self.connect()

    def connect(self) -> None:
        if self.connection.is_connected:
            self.connection.disconnect()
        self.connection.connect("fake", seed=1)
        capture = self.observation._capture
        assert capture is not None
        # A memory bigger than the practice racer's, of the test's own.
        self.monkeypatch.setattr(
            capture, "capture", lambda frame: MemorySnapshot(frame, {"ram": bytes(self.ram)})
        )
        self.observation.observe()

    @property
    def k(self) -> Knowledge:
        k = self.discovery.knowledge
        assert k is not None
        return k

    def play(self, steps: int) -> None:
        for _ in range(steps):
            for i in range(3):  # three bytes move every step, as in play
                self.ram[i] = (self.ram[i] + 1 + i) % 256
            self.ram[2101] = (self.ram[2101] + 1) % 256  # and one further on
            self.observation.advance(4)

    def flag(self, offset: int, evidence: list[Evidence] = WEAK, **kw: object) -> Variable:
        return self.k.propose("ram", offset, kind=VariableKind.FLAG, evidence=evidence, **kw)  # type: ignore[arg-type]


@pytest.fixture
def lab(monkeypatch: pytest.MonkeyPatch) -> Lab:
    return Lab(monkeypatch)


def _ids(k: Knowledge) -> set[str]:
    return {v.id for v in k}


def test_still_switches_are_dropped_after_enough_play(
    lab: Lab, caplog: pytest.LogCaptureFixture
) -> None:
    assert STILL_AFTER == 1000
    still = [lab.flag(1000 + i) for i in range(40)]
    moving = lab.flag(1)  # moves every step
    lab.play(STILL_AFTER - 1)
    lab.discovery.review()
    assert _ids(lab.k) >= {v.id for v in still}  # not yet
    lab.play(1)
    with caplog.at_level(logging.INFO, logger="retro_ai_lab.services.discovery"):
        lab.discovery.review()
    left = [v for v in still if v.id in _ids(lab.k)]
    # The ones the AI acts on stay: at most a full set of seats.
    seated = {v.id for v in lab.k.believed()}
    assert {v.id for v in left} <= seated and len(left) <= BELIEVED_PER_KIND
    dropped = len(still) - len(left)
    assert dropped >= len(still) - BELIEVED_PER_KIND
    assert moving.id in _ids(lab.k)
    said = [r.getMessage() for r in caplog.records if "never moved" in r.getMessage()]
    assert len(said) == 1
    assert said[0].startswith(f"{dropped} of the AI's switch guesses never moved in 1,000 steps")
    # Nothing left to drop: the next review says nothing.
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="retro_ai_lab.services.discovery"):
        lab.discovery.review()
    assert not [r for r in caplog.records if "never moved" in r.getMessage()]


def test_what_is_never_dropped(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    k = lab.k
    keep = [
        k.confirm(lab.flag(2000).id),  # a person's yes
        lab.flag(2001, name="Door"),  # a person's name
        k.propose("ram", 2002, kind=VariableKind.UNKNOWN, evidence=WEAK),  # not a switch
        k.propose("ram", 2003, kind=VariableKind.PROGRESS, evidence=WEAK),
        lab.flag(0),  # its byte moves
        k.propose(
            "ram", 2100, encoding=Encoding.U16LE, kind=VariableKind.FLAG, evidence=WEAK
        ),  # its second byte moves
        lab.flag(5000),  # a byte the game's memory does not have: not watched
        lab.flag(2004),  # a reward a person made is on it (below)
        k.propose("vram", 7, kind=VariableKind.FLAG, evidence=WEAK),  # a region not read
    ]
    rejected = lab.flag(2005)
    k.reject(rejected.id)
    lab.discovery.ask_for({keep[7].id})
    # Nothing is seated, so only the rules above keep them.
    monkeypatch.setattr(k, "believed", lambda *a, **kw: ())
    lab.play(STILL_AFTER)
    lab.discovery.review()
    assert {v.id for v in keep} | {rejected.id} <= _ids(k)


def test_a_guess_the_ai_acts_on_is_kept(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    acted = lab.flag(3000, SURE)
    other = lab.flag(3001)
    monkeypatch.setattr(lab.k, "believed", lambda *a, **kw: (acted,))
    lab.play(STILL_AFTER)
    lab.discovery.review()
    assert acted.id in _ids(lab.k) and other.id not in _ids(lab.k)


def test_its_relationships_go_with_it_but_for_those_a_person_judged(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    k = lab.k
    gone = lab.flag(3100)
    stays = lab.flag(1)
    plain = Relationship(f"flag_on:{gone.id}", f"up:{stays.id}", 1, 2, 2, 5)
    judged = Relationship(f"up:{stays.id}", f"flag_on:{gone.id}", 1, 2, 2, 5, confirmed=True)
    elsewhere = Relationship(f"up:{stays.id}", "reset:*", 1, 2, 2, 5)
    for rel in (plain, judged, elsewhere):
        k.set_relationship(rel)
    monkeypatch.setattr(k, "believed", lambda *a, **kw: ())
    lab.play(STILL_AFTER)
    lab.discovery.review()
    assert gone.id not in _ids(k)
    kept = {r.id for r in k.relationships()}
    assert plain.id not in kept and judged.id in kept and elsewhere.id in kept


def test_counted_from_the_connection_and_guessed_again_when_it_moves(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    k = lab.k
    door = lab.flag(3200)
    monkeypatch.setattr(k, "believed", lambda *a, **kw: ())
    lab.play(STILL_AFTER // 2)
    lab.connect()  # a new connection starts the count again
    k = lab.k
    monkeypatch.setattr(k, "believed", lambda *a, **kw: ())
    lab.play(STILL_AFTER // 2 + 10)
    lab.discovery.review()
    assert door.id in _ids(k)
    lab.play(STILL_AFTER // 2)
    lab.discovery.review()
    assert k.at("ram", 3200) is None  # dropped
    # The switch flips in play: it is guessed again.
    lab.ram[3200] = 1
    lab.play(30)
    lab.discovery.review()
    again = k.at("ram", 3200)
    assert again is not None and again.kind is VariableKind.FLAG


def test_the_review_times_it(lab: Lab) -> None:
    from retro_ai_lab.core.worklog import app_work

    app_work.take_window()
    lab.play(10)
    lab.discovery.review()
    assert app_work.stats["review: still"].count == 1
