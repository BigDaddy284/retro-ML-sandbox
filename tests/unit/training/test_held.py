"""T-1111: asking the game whether holding a button does more than pressing it once.

On Airstriker fire wants pressing (holding fires once); on the practice hopper jump
wants holding (the longer, the higher). The game is asked; nothing is named.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import pytest

from retro_ai_lab.core import ConfigurationError, EmulatorError
from retro_ai_lab.emulator.fake.toy_hopper import _BUTTON_BIT, LAYOUT, ToyHopper
from retro_ai_lab.training.held import (
    AFTER,
    ASK_UP_TO,
    HOLD,
    TAPS,
    Held,
    Holding,
    held,
)
from tests.unit.training import test_trial as trial_tests
from tests.unit.training.test_trial import FRAMES, SPOT, Hopper

hopper = trial_tests.hopper  # the practice game behind a real connection (pytest fixture)

DIRS = ("up", "down", "left", "right")
SHOTS = LAYOUT.noise + 3  # a byte the made-up game keeps its shots in


class Shooter(ToyHopper):
    """The practice hopper with a gun on ``b``: a shot a press, or with ``auto`` one
    every frame it is held. The pad's byte mirrors what is held, as real games' do."""

    auto = False

    def step(self, pressed: Iterable[str] = ()) -> None:
        held_now = frozenset(pressed)
        fresh = not self._ram[LAYOUT.input] & _BUTTON_BIT["b"]
        super().step(held_now)
        if "b" in held_now and (fresh or self.auto):
            self._ram[SHOTS] = (self._ram[SHOTS] + 1) & 0xFF

    def _write_noise(self) -> None:
        kept = self._ram[SHOTS]
        super()._write_noise()
        self._ram[SHOTS] = kept


def reads(h: Hopper) -> tuple[tuple[str, int, int], ...]:
    return h.observation.snapshot_reads()


def ask(h: Hopper, button: str, slot: str = SPOT, **kw: object) -> Held | None:
    kw.setdefault("frames_per_step", FRAMES)
    kw.setdefault("reads", reads(h))
    return held(h.connection, slot, button, DIRS, **kw)  # type: ignore[arg-type]


@pytest.fixture
def shooter(hopper: Hopper) -> Iterator[Hopper]:
    played = Shooter(0)
    hopper.adapter._game = played
    hopper.game = played
    hopper.adapter.save_state(SPOT)
    yield hopper


def test_on_the_ground_jump_wants_holding(hopper: Hopper) -> None:
    assert (HOLD, AFTER) == (4, 12)
    assert hopper.game.state.on_ground
    saved = hopper.game.snapshot()
    hopper.adapter.save_state("kept")
    assert ask(hopper, "a") is Held.MATTERS  # a held jump goes higher
    assert ask(hopper, "b") is Held.NOTHING  # a button with no use
    # The save is the same, the pad let go; the game is where the last play ended.
    hopper.adapter.load_state("kept")
    assert hopper.game.snapshot() == saved
    assert hopper.adapter._held == frozenset()


def test_in_the_air_the_moment_tells_nothing(hopper: Hopper) -> None:
    jump = hopper.move("a")
    hopper.play([jump, jump])
    assert not hopper.game.state.on_ground
    hopper.adapter.save_state("air")
    assert ask(hopper, "a", "air") is Held.NOTHING


def test_a_gun_that_fires_once_a_press(shooter: Hopper) -> None:
    assert ask(shooter, "b") is Held.ONCE
    Shooter.auto = True
    try:
        assert ask(shooter, "b") is Held.MATTERS  # autofire: holding fires more
    finally:
        Shooter.auto = False


def test_the_pads_byte_alone_says_nothing(shooter: Hopper) -> None:
    # Looking at the pad's byte and nothing else: the plays differ there only while a
    # button is down, and they are never compared then.
    pad = (("ram", LAYOUT.input, 1),)
    assert ask(shooter, "b", reads=pad) is Held.NOTHING
    assert ask(shooter, "a", reads=pad) is Held.NOTHING
    # The shots alone: one press fires what holding fires.
    assert ask(shooter, "b", reads=(("ram", SHOTS, 1),)) is Held.ONCE


def test_only_with_a_direction_held(shooter: Hopper, monkeypatch: pytest.MonkeyPatch) -> None:
    """A run button: holding it does more only while the player walks."""

    class Runner(Shooter):
        def step(self, pressed: Iterable[str] = ()) -> None:
            held_now = frozenset(pressed)
            super().step(held_now)
            if "b" in held_now and "right" in held_now:
                self._ram[SHOTS] = (self._ram[SHOTS] + 1) & 0xFF  # speed builds while held

    played = Runner(0)
    shooter.adapter._game = played
    shooter.adapter.save_state(SPOT)
    assert ask(shooter, "b") is Held.MATTERS
    # Without the direction among those asked with, one press does it all.
    out = held(
        shooter.connection,
        SPOT,
        "b",
        ("left", "sideways"),  # one that is not the controls' is left out
        frames_per_step=FRAMES,
        reads=reads(shooter),
    )
    assert out is Held.ONCE


def test_nonsense_time_and_errors(hopper: Hopper, monkeypatch: pytest.MonkeyPatch) -> None:
    r = reads(hopper)
    for bad in (
        {"slot": ""},
        {"button": "fly"},
        {"button": "left"},
        {"frames_per_step": 0},
        {"hold": 1},
        {"after": 0},
        {"reads": ()},
        {"reads": (("ram", 0),)},
        {"directions": "left"},
    ):
        args = {"slot": SPOT, "button": "a", "directions": DIRS, "frames_per_step": FRAMES}
        args.update(reads=r)
        args.update(bad)
        with pytest.raises(ConfigurationError):
            held(hopper.connection, **args)  # type: ignore[arg-type]
    # Out of time: None, before the next direction.
    ticks = iter(range(100))
    out = held(
        hopper.connection,
        SPOT,
        "b",
        DIRS,
        frames_per_step=FRAMES,
        reads=r,
        seconds=0.5,
        clock=lambda: float(next(ticks)),
    )
    assert out is None
    # An emulator error comes out as it is, the pad let go.
    real = hopper.adapter._do_step
    calls = []

    def failing(*a: object, **kw: object) -> object:
        calls.append(1)
        if len(calls) == 5:
            raise EmulatorError("gone")
        return real(*a, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(hopper.adapter, "_do_step", failing)
    with pytest.raises(EmulatorError):
        ask(hopper, "a")
    assert hopper.adapter._held == frozenset()


def test_the_answers_counted() -> None:
    assert (TAPS, ASK_UP_TO) == (3, 8)
    h = Holding()
    assert h.counts("b") == (0, 0, 0) and h.tapped == frozenset() and h.worth_asking("b")
    for _ in range(2):
        h.told("b", Held.ONCE)
    h.told("a", Held.MATTERS)
    assert h.tapped == frozenset()
    h.told("b", Held.ONCE)
    assert h.tapped == frozenset({"b"}) and not h.worth_asking("b")
    # One "holding does more" among three: tapped. Two: held, and asked no more.
    h.told("c", Held.MATTERS)
    for _ in range(3):
        h.told("c", Held.ONCE)
    assert h.is_tapped("c")
    h.told("a", Held.MATTERS)
    assert not h.worth_asking("a")
    for _ in range(6):
        h.told("a", Held.ONCE)
    assert not h.is_tapped("a") and h.counts("a") == (2, 6, 0)
    # A moment that tells nothing counts as asked, and for nothing else.
    for _ in range(ASK_UP_TO):
        assert h.worth_asking("x")
        h.told("x", Held.NOTHING)
    assert not h.worth_asking("x") and not h.is_tapped("x")
    h.told("y", Held.ONCE)
    for _ in range(ASK_UP_TO - 1):
        h.told("y", Held.NOTHING)
    assert not h.worth_asking("y") and not h.is_tapped("y")
    assert h.tapped == frozenset({"b", "c"})
    with pytest.raises(ConfigurationError):
        h.told("b", "once")  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError):
        h.told("", Held.ONCE)
