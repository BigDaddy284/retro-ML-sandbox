"""T-1105: the review keeps a life count that lost two lives between two looks.

The practice racer (seed 0) has obstacles at places 83 and 86 of its right-hand
lane. A car that hits the first is stopped, pulls away and hits the second two
frames later: with the app's look every fourth frame its life count reads 3 and
then 1. Here the real game is driven into both, game after game, through the real
observation service, and the real discovery service reviews what it saw.
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.emulator.fake import FakeEmulatorAdapter
from retro_ai_lab.emulator.fake.toy_racer import LAYOUT
from retro_ai_lab.emulator.registry import default_registry
from retro_ai_lab.observation.diff import ByteStats
from retro_ai_lab.services import ConnectionService, DiscoveryService, ObservationService
from retro_ai_lab.understanding import Knowledge, Variable, VariableKind
from retro_ai_lab.understanding.variables import FALLS_BY_MORE, falls_by_more
from tests.unit.services.test_discovery import BY_NAME

LOOK = 4  # frames a step, as the app plays
FIRST = 83  # the first of the two obstacles; the second is three places on
UP, STOP, START = ("up",), ("b",), ("start",)
WAIT = 40  # looks stood at the start of each game: lives are lost now and then, not all the time


class Racer:
    """The practice racer behind the real services, played a look at a time."""

    def __init__(self) -> None:
        bus = EventBus(on_error=lambda exc, event, handler: (_ for _ in ()).throw(exc))
        self.connection = ConnectionService(default_registry(), bus)
        self.observation = ObservationService(self.connection, bus)
        self.discovery = DiscoveryService(
            self.connection, self.observation, bus, review_every=10**9, experiment_every=None
        )
        self.connection.connect("fake", seed=0)
        adapter = self.connection.adapter
        assert isinstance(adapter, FakeEmulatorAdapter)
        self.game = adapter.game

    def look(self, *frames: tuple[str, ...]) -> int:
        """Four frames, each with its own buttons held, and then the app's one look.
        Returns the life count that look read."""
        moves = frames if len(frames) == LOOK else frames * LOOK
        assert len(moves) == LOOK
        for names in moves:
            held = [BY_NAME[name] for name in names]
            self.connection.call(lambda a, held=held: a.set_input(held))
            self.connection.call(lambda a: a.advance_frames(1))
        self.observation.advance(LOOK)
        return self.game.state.lives

    def a_game(self, *, stop: bool = True) -> list[int]:
        """One game from its start to game over and the start of the next: a wait,
        into the right-hand lane, up to the place before the first obstacle, stopped
        there, and then away. Returns the life count as each look read it, where it
        changed."""
        read = [self.game.state.lives]
        for _ in range(WAIT):
            self.look(STOP)

        def see(lives: int) -> None:
            if lives != read[-1]:
                read.append(lives)

        see(self.look(("up", "right"), UP, UP, UP))
        while self.game.state.position < FIRST - 16:
            see(self.look(UP))
        if stop:
            see(self.look(STOP))
            while self.game.state.position < FIRST - 1:
                see(self.look(UP, STOP, STOP, STOP))  # one place a look
            assert (self.game.state.position, self.game.state.lives) == (FIRST - 1, 3)
        while not self.game.state.game_over:
            see(self.look(UP))
        while self.game.state.game_over:
            see(self.look(START))
        return read

    @property
    def knowledge(self) -> Knowledge:
        k = self.discovery.knowledge
        assert k is not None
        return k

    def lives_guesses(self) -> list[Variable]:
        return [v for v in self.knowledge if v.kind is VariableKind.LIVES and not v.rejected]


def test_the_racer_takes_two_lives_between_two_looks() -> None:
    racer = Racer()
    assert racer.a_game() == [3, 1, 0, 3]  # 3 was never seen at 2
    # Flat out, the car is past the first obstacle's look before it meets the second.
    assert racer.a_game(stop=False) == [3, 2, 1, 0, 3]
    assert racer.a_game() == [3, 1, 0, 3]
    assert racer.a_game(stop=False) == [3, 2, 1, 0, 3]
    lives = racer.observation.tracker.stats("ram", LAYOUT.lives)
    assert (lives.downs, lives.ups, lives.top_rises) == (10, 4, 4)
    # Both falls by two happened inside one look of four frames.
    assert (lives.big_falls, lives.look_falls) == (2, 2)
    assert not falls_by_more(lives)
    # By its falls alone, with no look to hold them, it is no life count (T-1097).
    blind = ByteStats(samples=lives.samples, changes=14, ups=4, downs=10, big_falls=2)
    assert falls_by_more(blind)


def test_the_review_finds_the_racers_life_count_and_keeps_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    racer = Racer()
    caplog.set_level(logging.INFO, logger="retro_ai_lab.services.discovery")
    for looks in range(3):  # three reviews, with more games played before each
        for game in range(6):
            racer.a_game(stop=game % 3 == 0)  # two lives at once in one game of three
        racer.discovery.review()
        guesses = racer.lives_guesses()
        assert [(v.region, v.offset) for v in guesses] == [("ram", LAYOUT.lives)], looks
        assert not any(e.kind == FALLS_BY_MORE for e in guesses[0].evidence), looks
    lives = racer.observation.tracker.stats("ram", LAYOUT.lives)
    assert lives.big_falls == lives.look_falls == 6 and lives.downs == 48
    # Nothing was said against it at any review.
    said = [rec.getMessage() for rec in caplog.records]
    assert not any("Lives at ram[7]" in line and "doubted" in line for line in said)
    assert not any("Lives at ram[7]" in line and "dropped" in line for line in said)
    assert racer.discovery._doubt_bouncing() == ((), ())


def test_falls_deeper_than_their_looks_are_doubted_in_their_own_number() -> None:
    racer = Racer()
    k = racer.knowledge
    real, deep, sworn = (
        k.propose("ram", offset, kind=VariableKind.LIVES, name=name)
        for offset, name in ((40, "Lives"), (41, "Falls far"), (42, "Sworn lives"))
    )
    k.confirm(sworn.id)
    # Ten of its 22 falls by more fitted their look (one fall in four); twelve did not.
    far = ByteStats(
        samples=4911,
        changes=48,
        ups=8,
        downs=40,
        top_rises=8,
        big_falls=22,
        look_falls=10,
        distinct=set(range(10)),
    )
    # Every fall by more of this one was two lives between two looks, one fall in four.
    kept = ByteStats(
        samples=4911,
        changes=48,
        ups=8,
        downs=40,
        top_rises=8,
        big_falls=10,
        look_falls=10,
        distinct={0, 1, 2, 3},
    )
    stats = {("ram", 40): kept, ("ram", 41): far, ("ram", 42): far}

    changed, questioned = racer.discovery._doubt_bouncing(frame=5, stats_of=stats)
    assert [v.id for v in changed] == [deep.id]
    doubt = k.get(deep.id).evidence[-1]
    assert doubt.kind == FALLS_BY_MORE and not k.get(deep.id).rejected
    assert doubt.detail == (
        "Fell by more than one 12 times; a life count is lost one at a time. "
        "Once is a doubt; twice and the AI drops it."
    )
    assert [v.id for v in questioned] == [sworn.id]
    (question,) = racer.discovery.questions
    assert question.reason == FALLS_BY_MORE
    assert "but it fell by more than one 12 times; a life count is lost one at a time" in (
        question.text
    )
    assert not k.get(real.id).evidence

    changed, questioned = racer.discovery._doubt_bouncing(stats_of=stats)
    assert [v.id for v in changed] == [deep.id] and questioned == ()
    assert k.get(deep.id).rejected
    assert not k.get(real.id).rejected and not k.get(real.id).evidence
    assert k.get(sworn.id).confirmed and not k.get(sworn.id).rejected
