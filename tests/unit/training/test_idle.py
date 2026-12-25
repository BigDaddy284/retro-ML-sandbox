"""T-1231: asking the game which buttons do nothing.

A pad has more buttons than most games use, and each was in the AI's moves with every
direction: on the free console game 30 of 40 moves were copies of another. The game is
played from a saved moment with a button and without, and the pictures compared.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable

import pytest

from retro_ai_lab.core import ConfigurationError, Frame
from retro_ai_lab.emulator.fake.toy_hopper import _BUTTON_BIT, LAYOUT, ToyHopper
from retro_ai_lab.training.idle import AFTER, HOLD, QUIET, Idle, Shown, shows
from tests.unit.training import test_trial as trial_tests
from tests.unit.training.test_trial import FRAMES, SPOT, Hopper

hopper = trial_tests.hopper  # the practice game behind a real connection (pytest fixture)

DIRS = ("up", "down", "left", "right")


class Pad(ToyHopper):
    """The practice hopper with buttons that act, or do not, in ways of their own."""

    light: Callable[[frozenset[str]], bool] = staticmethod(lambda held: False)
    frozen = False
    stray = False

    def step(self, pressed: Iterable[str] = ()) -> None:
        held = frozenset(pressed)
        if self.frozen:
            return
        super().step(held)
        if self.stray and "b" in held:
            self._ram[LAYOUT.noise] ^= 0xFF

    def render(self) -> Frame:
        frame = super().render()
        held = frozenset(n for n, bit in _BUTTON_BIT.items() if self._ram[LAYOUT.input] & bit)
        if self.light(held):
            return dataclasses.replace(frame, pixels=b"\xff" * 3 + frame.pixels[3:])
        return frame


@pytest.fixture
def pad(hopper: Hopper) -> Pad:
    played = Pad(0)
    hopper.adapter._game = played
    hopper.game = played
    hopper.adapter.save_state(SPOT)
    return played


def ask(h: Hopper, *buttons: str, slot: str = SPOT, **kw: object) -> Shown | None:
    kw.setdefault("directions", DIRS)
    kw.setdefault("frames_per_step", FRAMES)
    return shows(h.connection, slot, buttons, **kw)  # type: ignore[arg-type]


# ------------------------------------------------------------ criteria 1 and 2


def test_jump_shows_and_a_button_with_no_use_does_not(hopper: Hopper) -> None:
    assert (HOLD, AFTER) == (4, 8)
    saved = hopper.game.snapshot()
    hopper.adapter.save_state("kept")
    said = ask(hopper, "a", "b")
    assert said is not None and dict(said.buttons) == {"a": True, "b": False}
    assert hopper.adapter._held == frozenset()
    hopper.adapter.load_state("kept")
    assert hopper.game.snapshot() == saved
    # In the air jump does nothing: this moment, unlike the other, shows neither.
    hopper.play([hopper.move("a")] * 2)
    hopper.adapter.save_state("air")
    air = ask(hopper, "a", "b", slot="air")
    assert air is not None and dict(air.buttons) == {"a": False, "b": False}
    assert air.moment != said.moment and ask(hopper, "b") == Shown(said.moment, {"b": False})


def test_a_moment_that_listens_to_nothing_tells_nothing(hopper: Hopper, pad: Pad) -> None:
    pad.frozen = True
    assert ask(hopper, "a", "b") is None
    pad.frozen = False
    assert ask(hopper, "a", directions=()) is None
    assert ask(hopper, "a", directions=("up",)) is None  # up does nothing here
    assert ask(hopper, "a", directions=("up", "right")) is not None


def test_only_what_shows_counts(hopper: Hopper, pad: Pad) -> None:
    pad.stray = True  # b stirs a byte that nothing shows of
    said = ask(hopper, "b")
    assert said is not None and said.buttons["b"] is False


def test_a_button_that_shows_only_with_a_direction_held(hopper: Hopper, pad: Pad) -> None:
    pad.light = lambda held: {"b", "left"} <= held  # type: ignore[method-assign]
    said = ask(hopper, "b", directions=("left", "right"))
    assert said is not None and said.buttons["b"] is True
    # The direction held is the first of those named that shows.
    said = ask(hopper, "b", directions=("right", "left"))
    assert said is not None and said.buttons["b"] is False


def test_a_button_that_shows_only_alone(hopper: Hopper, pad: Pad) -> None:
    pad.light = lambda held: held == {"b"}  # type: ignore[method-assign]
    said = ask(hopper, "b")
    assert said is not None and said.buttons["b"] is True


def test_out_of_time_the_rest_is_left_out(hopper: Hopper) -> None:
    now = iter((0.0, 1.0, 3.0))
    said = ask(hopper, "b", "a", seconds=2.0, clock=lambda: next(now))
    assert said is not None and dict(said.buttons) == {"b": False}


def test_nonsense(hopper: Hopper) -> None:
    for bad in (
        {"slot": ""},
        {"frames_per_step": 0},
        {"frames_per_step": True},
        {"buttons": "a"},
        {"buttons": ["fly"]},
        {"buttons": ["left"]},
        {"directions": "left"},
        {"directions": ["a"]},
        {"directions": ["fly"]},
    ):
        args = {"slot": SPOT, "buttons": ["a"], "directions": DIRS, "frames_per_step": FRAMES}
        with pytest.raises(ConfigurationError):
            shows(hopper.connection, **{**args, **bad})  # type: ignore[arg-type]


# ------------------------------------------------------------ criterion 3


def seen(moment: int, **buttons: bool) -> Shown:
    return Shown(bytes([moment]), buttons)


def test_six_moments_make_a_button_idle() -> None:
    assert QUIET == 6
    idle = Idle()
    for moment in range(5):
        idle.told(seen(moment, a=False, b=False))
        idle.told(None)
    for _ in range(4):
        idle.told(seen(0, b=False))  # a moment seen before says nothing new
    assert idle.idle == frozenset() and idle.askings == 14
    assert not idle.settled(["b"]) and idle.worth_asking(["b", "a"]) == ("a", "b")
    idle.told(seen(9, b=False))
    assert idle.idle == {"b"} and idle.is_idle("b") and not idle.is_idle("a")
    assert idle.settled(["b"]) and not idle.settled(["a", "b"]) and not idle.settled(["c"])
    # Those asked about least come first: none is starved by a question out of time.
    assert idle.worth_asking(["a", "b", "c"]) == ("c", "a", "b")
    # It goes on being asked about, and once something shows it is back for good.
    assert idle.worth_asking(["b"]) == ("b",)
    idle.told(seen(10, b=True))
    for moment in range(20, 30):
        idle.told(seen(moment, b=False))
    assert idle.idle == frozenset() and idle.worth_asking(["a", "b"]) == ("a",)
    assert idle.settled(["b"])
    with pytest.raises(ConfigurationError):
        idle.told({"a": False})  # type: ignore[arg-type]
