"""T-1161: a button pressed twice a short while apart gets a game going.

On Boss's PC (12 Dec) Balloon Fight, connected while its attract demo played, was
never got going: "No button got the game going", and training stopped. A probe showed
why. Start in the demo brings the title on; the title gives way to the demo again
after about 240 frames; and the search asks whether the game listens 300 frames after
a press, so it always asked the demo. Pressed again from there, Start brought the
title on again, and the demo came back again. A second Start 20 to 200 frames after
the first, while the title shows, begins the game.

Where no button got the game going pressed and waited for, each button whose press
changed something is now pressed twice from the start, a short while apart.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import TypeVar

import pytest

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.core.events import EventBus
from retro_ai_lab.core.types import Button
from retro_ai_lab.emulator.fake import FakeEmulatorAdapter
from retro_ai_lab.emulator.fake.toy_racer import _BUTTON_BIT, BUTTON_NAMES, LAYOUT, ToyRacer
from retro_ai_lab.emulator.registry import default_registry
from retro_ai_lab.services import ConnectionService
from retro_ai_lab.understanding import find_wake_button, inputs_matter
from retro_ai_lab.understanding.wakeup import DEFAULT_WAIT, SOON_SHARES, _gaps
from tests.unit.understanding.test_wakeup import TwoPressRacer, drive_to_game_over

RETURNED = 0x41  # the lap byte in a demo that came back after a title
TITLE_MARK = 0x80  # the lap byte reads this plus the title's frames left
HOLD, WAIT, PER_BUTTON, SETTLE = 2, 30, 2, 2  # the search's lengths here, in frames
SOON = (3, 12)  # the gaps between two presses at this wait: a tenth and four tenths
PLAYING = tuple(n for n in BUTTON_NAMES if n != "start")
G = TypeVar("G", bound=ToyRacer)


class DemoRacer(ToyRacer):
    """A Toy Racer whose game-over screen is an attract demo, as Balloon Fight's is.

    A fresh press of Start in the demo brings a title on for ``title`` frames; then the
    demo comes back (a lasting change: it is not the demo it was). A fresh press of
    Start while the title shows, once it has shown for ``listens_after`` frames, begins
    the game. Nothing else pressed counts. ``pressed`` notes every fresh press made on
    the demo or the title, whatever state was loaded between.
    """

    def __init__(self, seed: int = 0, title: int = 20, listens_after: int = 0) -> None:
        super().__init__(seed)
        assert 0 < title < 0xFF - TITLE_MARK and 0 <= listens_after < title
        self.title, self.listens_after = title, listens_after
        self.pressed: list[str] = []

    def step(self, pressed: Iterable[str] = ()) -> None:
        held = frozenset(pressed)
        ram = self._ram
        if not ram[LAYOUT.game_over]:
            super().step(held)
            return
        fresh = sorted(n for n in held if not ram[LAYOUT.input] & _BUTTON_BIT[n])
        self.pressed.extend(fresh)
        shown = ram[LAYOUT.lap]
        if shown > TITLE_MARK:  # the title is up
            left = shown - TITLE_MARK
            if "start" in fresh and self.title - left >= self.listens_after:
                super().step(held)  # the game begins
                return
            ram[LAYOUT.lap] = TITLE_MARK + left - 1 if left > 1 else RETURNED
        elif "start" in fresh:  # the demo: the title comes on
            ram[LAYOUT.lap] = TITLE_MARK + self.title
        super().step(held - {"start"})  # the pad mirror still records what is held
        ram[LAYOUT.input] = sum(_BUTTON_BIT[n] for n in held)

    @property
    def title_up(self) -> bool:
        return bool(self._ram[LAYOUT.game_over]) and self._ram[LAYOUT.lap] > TITLE_MARK


@pytest.fixture
def connection() -> ConnectionService:
    bus = EventBus(on_error=lambda exc, event, handler: (_ for _ in ()).throw(exc))
    connection = ConnectionService(default_registry(), bus)
    connection.connect("fake", seed=3)
    return connection


def in_the_demo(connection: ConnectionService, game: G) -> G:
    adapter = connection.adapter
    assert isinstance(adapter, FakeEmulatorAdapter)
    adapter._game = game
    drive_to_game_over(connection)
    assert game.state.game_over and game.state.lap < RETURNED
    return game


def search(connection: ConnectionService, **kw: object) -> str | None:
    lengths: dict[str, object] = {
        "hold": HOLD,
        "wait": WAIT,
        "per_button": PER_BUTTON,
        "settle": SETTLE,
    }
    return find_wake_button(
        connection,
        ["start", *PLAYING],
        PLAYING,
        **(lengths | kw),  # type: ignore[arg-type]
    )


def listens(connection: ConnectionService) -> bool:
    return inputs_matter(connection, PLAYING, per_button=PER_BUTTON, settle=SETTLE)


# ------------------------------------------------------------ the stand-in


def test_the_demo_racer_is_as_balloon_fight_was(connection: ConnectionService) -> None:
    """The made-up game behaves as the probe showed Balloon Fight does."""
    game = in_the_demo(connection, DemoRacer(3))
    assert not listens(connection)
    game.step(["start"])  # one press: the title comes on
    assert game.title_up
    for i in range(HOLD - 1 + WAIT):
        game.step(["start"] if i < HOLD - 1 else [])
    # Pressed and waited for as the search waits: the demo is back, and still deaf.
    assert not game.title_up and game.state.game_over and game.state.lap == RETURNED
    assert not listens(connection)
    game.step(["start"])  # the title again
    game.step([])
    assert game.title_up
    game.step(["start"])  # pressed while it shows: the game begins
    assert not game.state.game_over
    assert listens(connection)


# ------------------------------------------------------------ criterion 1


def test_two_presses_a_short_while_apart_get_the_game_going(
    connection: ConnectionService, caplog: pytest.LogCaptureFixture
) -> None:
    game = in_the_demo(connection, DemoRacer(3))
    caplog.set_level(logging.INFO, logger="retro_ai_lab.understanding.wakeup")
    assert search(connection) == "start"
    assert not game.state.game_over and listens(connection)  # left in play
    assert "Pressing Start twice, a short while apart, gets the game going." in caplog.text
    assert "No button got the game going" not in caplog.text


def test_the_usual_wait_has_gaps_of_a_tenth_and_four_tenths() -> None:
    assert SOON_SHARES == (0.1, 0.4)
    assert _gaps(DEFAULT_WAIT, None) == (30, 120)
    assert _gaps(WAIT, None) == SOON
    assert _gaps(1, None) == () and _gaps(0, None) == ()  # too short a wait for a gap
    assert _gaps(WAIT, [5, 7]) == (5, 7)


# ------------------------------------------------------------ criterion 2


def test_a_title_that_takes_the_press_only_after_a_while_is_got_going_by_the_longer_gap(
    connection: ConnectionService, caplog: pytest.LogCaptureFixture
) -> None:
    game = in_the_demo(connection, DemoRacer(3, listens_after=HOLD + SOON[0] + 2))
    caplog.set_level(logging.INFO, logger="retro_ai_lab.understanding.wakeup")
    assert search(connection, soon=SOON[:1]) is None  # the shorter gap alone is too soon
    assert search(connection) == "start"
    assert not game.state.game_over and listens(connection)
    assert "Pressing Start twice, a short while apart, gets the game going." in caplog.text


# ------------------------------------------------------------ criterion 3


def test_a_game_got_going_the_old_way_is_left_where_it_was_left_before(
    connection: ConnectionService, caplog: pytest.LogCaptureFixture
) -> None:
    adapter = connection.adapter
    assert isinstance(adapter, FakeEmulatorAdapter)
    game = in_the_demo(connection, TwoPressRacer(3))
    start = adapter.game.snapshot()
    caplog.set_level(logging.INFO, logger="retro_ai_lab.understanding.wakeup")
    assert search(connection, soon=()) == "start"
    before = game.snapshot()
    game.restore(start)
    assert search(connection) == "start"
    assert game.snapshot() == before
    assert caplog.text.count("Pressing Start 2 times gets the game going.") == 2
    assert "a short while apart" not in caplog.text


def test_with_the_gaps_turned_off_the_search_is_as_it_was(
    connection: ConnectionService, caplog: pytest.LogCaptureFixture
) -> None:
    game = in_the_demo(connection, DemoRacer(3))
    before = game.snapshot()
    caplog.set_level(logging.INFO, logger="retro_ai_lab.understanding.wakeup")
    assert search(connection, soon=()) is None
    assert game.snapshot() == before
    assert "No button got the game going: tried start, up, down" in caplog.text


# ------------------------------------------------------------ criterion 4


def test_only_a_button_whose_press_changed_something_is_pressed_twice(
    connection: ConnectionService, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A title too short for either gap: the search runs to its end. Start changed
    # something lasting and is pressed twice at each gap; no other button is.
    in_the_demo(connection, DemoRacer(3, title=2))
    adapter = connection.adapter
    assert isinstance(adapter, FakeEmulatorAdapter)
    hold = PER_BUTTON + 1  # the search's own presses are told from its probes' by their length
    presses: list[str] = []
    step = adapter.step

    def stepping(frames: int = 1, *, pressed: Iterable[Button] | None = None, **kw: object):  # type: ignore[no-untyped-def]
        if pressed and frames == hold:
            presses.extend(b.name for b in pressed)
        return step(frames, pressed=pressed, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(adapter, "step", stepping)
    assert search(connection, hold=hold, soon=()) is None
    once = list(presses)
    # Start's first press changed something (the demo came back); its second did not.
    assert once == ["start", "start", *PLAYING]
    presses.clear()
    assert search(connection, hold=hold) is None
    assert presses == once + ["start"] * (2 * len(SOON))


def test_where_no_gap_fits_the_game_is_put_back_and_it_says_so(
    connection: ConnectionService, caplog: pytest.LogCaptureFixture
) -> None:
    game = in_the_demo(connection, DemoRacer(3, title=HOLD))
    before = game.snapshot()
    caplog.set_level(logging.INFO, logger="retro_ai_lab.understanding.wakeup")
    assert search(connection) is None
    assert game.snapshot() == before and game.state.game_over
    assert "No button got the game going: tried start, up, down" in caplog.text
    assert "a short while apart" not in caplog.text


def test_one_press_asked_for_is_one_press(connection: ConnectionService) -> None:
    game = in_the_demo(connection, DemoRacer(3))
    before = game.snapshot()
    assert search(connection, presses=1) is None  # two presses are more than was asked
    assert game.snapshot() == before
    assert search(connection, presses=2) == "start"


# ------------------------------------------------------------ criterion 5


@pytest.mark.parametrize("soon", [(0,), (-3,), (3, 0), (1.5,), (True,)])
def test_bad_gaps_are_refused(connection: ConnectionService, soon: tuple[object, ...]) -> None:
    in_the_demo(connection, DemoRacer(3))
    with pytest.raises(ConfigurationError, match="soon must be positive whole numbers"):
        search(connection, soon=soon)
