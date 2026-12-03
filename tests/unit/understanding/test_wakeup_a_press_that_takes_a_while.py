"""T-1106: a press that takes a while to take hold still gets the game going.

On Boss's PC (3 Dec) the AI never got Kung Fu going: "No button got the game
going", three searches, and training stopped. A probe of the game at many moments
showed why. One press of Start on the title screen does start the game, but the
floor's banner ("1-PLAYER 1-FLOOR") then stays up for more than the 300 frames the
search waits, and the pad does nothing until it is gone. So the search found the
game still deaf after the press, pressed Start again, saw that second press change
nothing (the banner ignores it too) and moved on to the next button. Waiting as
long again, with nothing pressed, would have found the game in play.

After a press that changed something lasting, and before the button is pressed
again, the search now lets the game run as long again and asks once more.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

import pytest

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.emulator.fake import FakeEmulatorAdapter
from retro_ai_lab.emulator.fake.toy_racer import _BUTTON_BIT, BUTTON_NAMES, LAYOUT, ToyRacer
from retro_ai_lab.emulator.registry import default_registry
from retro_ai_lab.services import ConnectionService
from retro_ai_lab.understanding import find_wake_button, inputs_matter
from tests.unit.understanding.test_wakeup import TwoPressRacer, drive_to_game_over

BANNER_MARK = 0x60  # the lap byte reads this plus the banner's frames left
HOLD, WAIT, PER_BUTTON, SETTLE = 2, 30, 2, 2  # the search's lengths here, in frames
PLAYING = tuple(n for n in BUTTON_NAMES if n != "start")
LOOK = PER_BUTTON * len(PLAYING) + SETTLE  # frames one "does it listen?" probe plays


class BannerRacer(ToyRacer):
    """A Toy Racer whose game-over screen is a title: a fresh press of Start puts up
    a banner for ``banner`` frames, during which nothing pressed counts (Start
    neither), and then the game starts by itself."""

    def __init__(self, seed: int = 0, banner: int = 50) -> None:
        super().__init__(seed)
        assert 0 < banner < 0xFF - BANNER_MARK
        self.banner = banner

    def step(self, pressed: Iterable[str] = ()) -> None:
        held = frozenset(pressed)
        ram = self._ram
        if not ram[LAYOUT.game_over]:
            super().step(held)
            return
        fresh = "start" in held and not ram[LAYOUT.input] & _BUTTON_BIT["start"]
        shown = ram[LAYOUT.lap]
        if shown > BANNER_MARK:  # the banner is up: nothing counts
            ram[LAYOUT.lap] = shown - 1
        elif shown == BANNER_MARK:  # the banner is gone: the game starts by itself
            super().step({"start"})
            return
        elif fresh:
            ram[LAYOUT.lap] = BANNER_MARK + self.banner
        super().step(held - {"start"})  # the pad mirror still records what is held
        ram[LAYOUT.input] = sum(_BUTTON_BIT[n] for n in held)

    @property
    def banner_up(self) -> bool:
        return bool(self._ram[LAYOUT.game_over]) and self._ram[LAYOUT.lap] >= BANNER_MARK


@pytest.fixture
def connection() -> ConnectionService:
    bus = EventBus(on_error=lambda exc, event, handler: (_ for _ in ()).throw(exc))
    connection = ConnectionService(default_registry(), bus)
    connection.connect("fake", seed=3)
    return connection


def at_the_title(connection: ConnectionService, game: ToyRacer) -> ToyRacer:
    adapter = connection.adapter
    assert isinstance(adapter, FakeEmulatorAdapter)
    adapter._game = game
    drive_to_game_over(connection)
    assert game.state.game_over and game.state.lap < BANNER_MARK
    return game


def search(connection: ConnectionService, **kw: int) -> str | None:
    return find_wake_button(
        connection,
        ["start", *PLAYING],
        PLAYING,
        hold=HOLD,
        wait=WAIT,
        per_button=PER_BUTTON,
        settle=SETTLE,
        **kw,
    )


def test_the_banner_racer_is_as_kung_fu_was() -> None:
    """The made-up game behaves as the probe showed Kung Fu does."""
    bus = EventBus()
    connection = ConnectionService(default_registry(), bus)
    connection.connect("fake", seed=3)
    game = at_the_title(connection, BannerRacer(3))
    assert not inputs_matter(connection, PLAYING, per_button=PER_BUTTON, settle=SETTLE)
    game.step(["start"])  # one press: the banner goes up
    assert game.banner_up
    for _ in range(HOLD - 1 + WAIT):
        game.step(["start"] if _ < HOLD - 1 else [])
    # Pressed and waited for as the search waits: the banner is up longer than a look.
    assert game.banner_up and game.banner - HOLD - WAIT > LOOK
    assert not inputs_matter(connection, PLAYING, per_button=PER_BUTTON, settle=SETTLE)
    lap = game._ram[LAYOUT.lap]
    game.step(["start"])  # a press now does nothing but wait
    assert game._ram[LAYOUT.lap] == lap - 1
    for _ in range(game.banner):
        game.step([])
    assert not game.state.game_over  # gone by itself: the game is on
    assert inputs_matter(connection, PLAYING, per_button=PER_BUTTON, settle=SETTLE)


def test_a_press_whose_banner_outlasts_the_wait_is_found(
    connection: ConnectionService, caplog: pytest.LogCaptureFixture
) -> None:
    game = at_the_title(connection, BannerRacer(3))
    caplog.set_level(logging.INFO, logger="retro_ai_lab.understanding.wakeup")
    assert search(connection) == "start"
    # Left in play, where the goes after this one start.
    assert not game.state.game_over
    assert inputs_matter(connection, PLAYING, per_button=PER_BUTTON, settle=SETTLE)
    assert "Pressing Start, and then waiting a while, gets the game going." in caplog.text
    assert "No button got the game going" not in caplog.text


def test_a_banner_longer_than_the_waits_is_not_found_and_the_game_is_left_as_it_was(
    connection: ConnectionService, caplog: pytest.LogCaptureFixture
) -> None:
    game = at_the_title(connection, BannerRacer(3, banner=150))
    before = game.snapshot()
    caplog.set_level(logging.INFO, logger="retro_ai_lab.understanding.wakeup")
    assert search(connection) is None
    assert game.snapshot() == before
    assert "No button got the game going: tried start, up, down" in caplog.text


def test_a_game_that_needs_a_second_press_still_gets_it(
    connection: ConnectionService, caplog: pytest.LogCaptureFixture
) -> None:
    """Waiting is tried first, and does not stand in for the press a title demo needs."""
    game = at_the_title(connection, TwoPressRacer(3))
    caplog.set_level(logging.INFO, logger="retro_ai_lab.understanding.wakeup")
    assert search(connection) == "start"
    assert not game.state.game_over
    assert "Pressing Start 2 times gets the game going." in caplog.text
    assert "waiting" not in caplog.text


def test_the_wait_comes_after_each_press_not_only_the_first(
    connection: ConnectionService, caplog: pytest.LogCaptureFixture
) -> None:
    """A title demo that needs two presses, the second followed by a banner."""

    game = at_the_title(connection, TwoBannerRacer(3))
    caplog.set_level(logging.INFO, logger="retro_ai_lab.understanding.wakeup")
    assert search(connection) == "start"
    assert not game.state.game_over
    assert "Pressing Start 2 times, and then waiting a while, gets the game going." in caplog.text


class TwoBannerRacer(BannerRacer):
    """The first fresh Start on the title only changes the title (a demo ends);
    the second puts up the banner."""

    TITLE_SEEN = 0x50  # the lap byte once the first press has been seen

    def step(self, pressed: Iterable[str] = ()) -> None:
        held = frozenset(pressed)
        ram = self._ram
        if ram[LAYOUT.game_over] and ram[LAYOUT.lap] < self.TITLE_SEEN:
            fresh = "start" in held and not ram[LAYOUT.input] & _BUTTON_BIT["start"]
            if fresh:
                ram[LAYOUT.lap] = self.TITLE_SEEN
            ToyRacer.step(self, held - {"start"})
            ram[LAYOUT.input] = sum(_BUTTON_BIT[n] for n in held)
            return
        if ram[LAYOUT.game_over] and ram[LAYOUT.lap] == self.TITLE_SEEN:
            fresh = "start" in held and not ram[LAYOUT.input] & _BUTTON_BIT["start"]
            if fresh:
                ram[LAYOUT.lap] = BANNER_MARK + self.banner
            ToyRacer.step(self, held - {"start"})
            ram[LAYOUT.input] = sum(_BUTTON_BIT[n] for n in held)
            return
        super().step(held)
