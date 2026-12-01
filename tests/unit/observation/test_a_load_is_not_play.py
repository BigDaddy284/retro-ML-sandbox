"""T-1090: the game loading is not the game playing.

Boss's log of 1 Dec (night, Smash T.V.): 20 seconds after he connected, the AI's
guesses went from 1,347 to 67,425, and every review of them then held the AI's
step for about six seconds. One snapshot had half of the game's 128 KB changed
at once (a screen being loaded); every byte of it had then changed once between
two values, and each became a guess. The tracker now passes over a snapshot in
which the game changed far more than it does in a step of play, as it does over
a restore; and the observation service tells it of every saved state loaded
since the last snapshot, whoever loaded it.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.emulator.registry import default_registry
from retro_ai_lab.observation.diff import (
    LOAD_LEAST,
    LOAD_TIMES,
    USUAL_FROM,
    USUAL_OF,
    ChangeTracker,
)
from retro_ai_lab.observation.memory import MemorySnapshot
from retro_ai_lab.services import ConnectionService
from retro_ai_lab.services.observer import ObservationService
from retro_ai_lab.understanding.variables import find_candidates

BIG = 128 * 1024  # a SNES's work memory


class Game:
    """A big memory in which a few bytes move each step, as in play."""

    def __init__(self, size: int = BIG, moving: int = 3) -> None:
        self.ram = bytearray(size)
        self.moving = moving
        self.frame = 0
        self.tracker = ChangeTracker()

    def step(self) -> None:
        for i in range(self.moving):
            self.ram[i] = (self.ram[i] + 1 + i) % 256
        self.look()

    def look(self) -> None:
        self.frame += 4
        self.tracker.observe(MemorySnapshot(self.frame, {"ram": bytes(self.ram)}))

    def rewrite(self, count: int, *, start: int = 1000) -> None:
        """The game changes ``count`` bytes at once."""
        for i in range(start, start + count):
            self.ram[i] = (self.ram[i] + 7) % 256


def test_the_constants() -> None:
    assert (LOAD_LEAST, LOAD_TIMES, USUAL_OF, USUAL_FROM) == (256, 16, 32, 8)


def test_half_the_memory_changed_at_once_is_passed_over() -> None:
    game = Game()
    for _ in range(30):
        game.step()
    before = game.tracker.transitions
    game.rewrite(BIG // 2, start=100)
    game.step()
    assert game.tracker.loads == 1
    assert game.tracker.transitions == before  # not counted
    st = game.tracker.stats("ram", 5000)
    assert (st.changes, st.samples, st.last) == (0, before, 7)  # moved on to the new value
    for _ in range(30):
        game.step()
    assert game.tracker.transitions == before + 30 and game.tracker.loads == 1
    # Nothing it changed is a guess: only the bytes that move in play are.
    assert {c.offset for c in find_candidates(game.tracker)} <= {0, 1, 2}


def test_without_it_every_byte_changed_becomes_a_guess() -> None:
    """What happened on Boss's PC, here with a jump the tracker was told of instead,
    for comparison: the same load counted is tens of thousands of guesses."""
    game = Game()
    for _ in range(30):
        game.step()
    game.rewrite(BIG // 2, start=100)
    for i in range(3):
        game.ram[i] = (game.ram[i] + 1 + i) % 256
    game.tracker._changed.clear()  # no usual yet: the load is counted, as before T-1090
    game.look()
    assert game.tracker.loads == 0
    for _ in range(30):
        game.step()
    assert len(find_candidates(game.tracker)) > BIG // 4


def test_the_edges_of_a_load() -> None:
    # Usual: 3 bytes a step, so a load is at least max(256, 16 x 3) = 256 bytes.
    game = Game()
    for _ in range(USUAL_FROM + 1):
        game.step()
    game.rewrite(LOAD_LEAST - 4)  # with the 3 moving bytes: 255 changed
    game.step()
    assert game.tracker.loads == 0
    game.rewrite(LOAD_LEAST - 3)  # 256
    game.step()
    assert game.tracker.loads == 1
    # A game whose play changes 100 bytes a step: a load is 1,600 or more.
    busy = Game(moving=100)
    for _ in range(USUAL_FROM + 1):
        busy.step()
    busy.rewrite(LOAD_TIMES * 100 - 101, start=2000)  # with its own 100: 1,599
    busy.step()
    assert busy.tracker.loads == 0
    busy.rewrite(LOAD_TIMES * 100 - 100, start=2000)
    busy.step()
    assert busy.tracker.loads == 1


def test_no_load_before_the_usual_is_known_or_on_a_small_memory() -> None:
    game = Game()
    for _ in range(USUAL_FROM - 1):
        game.step()
    game.rewrite(BIG // 2)
    game.step()  # the 8th change seen: not yet enough to say what is usual
    assert game.tracker.loads == 0
    small = Game(size=255, moving=1)  # a whole memory smaller than the least load
    for _ in range(USUAL_FROM + 2):
        small.step()
    small.rewrite(250, start=2)
    small.step()
    assert small.tracker.loads == 0


def test_noise_everywhere_is_play_not_a_load() -> None:
    rng = np.random.default_rng(3)
    tracker = ChangeTracker()
    for frame in range(60):
        data = rng.integers(0, 256, 4096, dtype=np.uint8).tobytes()
        tracker.observe(MemorySnapshot(frame, {"ram": data}))
    assert tracker.loads == 0 and tracker.transitions == 59


def test_a_new_way_of_playing_becomes_the_usual() -> None:
    """A still title screen, then play that changes 400 bytes a step: the first
    steps of play are taken for loads, until they are the usual."""
    game = Game(moving=1)
    for _ in range(USUAL_OF):
        game.step()
    game.moving = 400
    for _ in range(USUAL_OF):
        game.step()
    skipped = game.tracker.loads
    assert 1 <= skipped <= USUAL_OF // 2 + 1
    for _ in range(20):
        game.step()
    assert game.tracker.loads == skipped  # counted from then on


def test_a_restore_is_not_counted_twice_or_taken_for_the_usual() -> None:
    game = Game()
    for _ in range(USUAL_FROM + 1):
        game.step()
    usual = list(game.tracker._changed)
    game.tracker.expect_jump()
    game.rewrite(BIG // 2)
    game.step()
    assert game.tracker.loads == 0  # a restore, not the game's load
    assert list(game.tracker._changed) == usual  # its changes are nobody's play
    game.tracker.reset()
    assert game.tracker.loads == 0 and len(game.tracker._changed) == 0


# ------------------------------------------------------- the observation service


def test_a_saved_state_loaded_by_anyone_is_passed_over(
    caplog: pytest.LogCaptureFixture,
) -> None:
    bus = EventBus()
    connection = ConnectionService(default_registry(), bus)
    observer = ObservationService(connection, bus)
    connection.connect("fake", seed=1)
    observer.observe()
    connection.call(lambda a: a.save_state("t1090"))
    for _ in range(5):
        observer.advance(4)
    counted = observer.tracker.transitions
    connection.call(lambda a: a.load_state("t1090"))  # nobody told the service
    observer.observe()
    assert observer.tracker.transitions == counted  # passed over
    observer.advance(4)
    assert observer.tracker.transitions == counted + 1
    with caplog.at_level(logging.INFO, logger="retro_ai_lab.services.observer"):
        observer.advance(4)
    assert not caplog.records  # no load of the game's own yet


def test_the_log_tells_of_the_game_loading_once_a_connection(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    bus = EventBus()
    connection = ConnectionService(default_registry(), bus)
    observer = ObservationService(connection, bus)
    connection.connect("fake", seed=1)
    capture = observer._capture
    assert capture is not None
    game = Game(size=4096)

    def big(frame: int) -> MemorySnapshot:  # the practice game's memory is too small
        return MemorySnapshot(frame, {"ram": bytes(game.ram)})

    monkeypatch.setattr(capture, "capture", big)

    def play(steps: int) -> None:
        for _ in range(steps):
            for i in range(game.moving):
                game.ram[i] = (game.ram[i] + 1 + i) % 256
            observer.advance(4)

    observer.observe()
    play(USUAL_FROM + 1)
    with caplog.at_level(logging.INFO, logger="retro_ai_lab.services.observer"):
        game.rewrite(2000)
        play(3)
        game.rewrite(2000)  # a second load in the same connection: counted, not told
        play(3)
    assert observer.tracker.loads == 2
    said = [r.getMessage() for r in caplog.records]
    assert said == [
        "The game changed 2,003 bytes of its memory at once, far more than in a step of "
        "play: it is loading something, and that is not counted as the game changing them."
    ]
    # A new connection tells it again.
    connection.disconnect()
    connection.connect("fake", seed=1)
    capture = observer._capture
    assert capture is not None
    monkeypatch.setattr(capture, "capture", big)
    caplog.clear()
    observer.observe()
    play(USUAL_FROM + 1)
    with caplog.at_level(logging.INFO, logger="retro_ai_lab.services.observer"):
        game.rewrite(2000)
        play(1)
    assert len(caplog.records) == 1
