"""T-1227: whether a button wants holding is judged by what can be seen.

The question of T-1111 compares the console's memory after a long and a short press.
On the free console game a stray byte or two differed with nothing behind it: the AI
was told twice that holding fire does more, and held a button that fires once a
press. Where the memory says so, the pictures of the two now have the last word.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Iterator

import pytest

from retro_ai_lab.core import Frame, StepResult
from retro_ai_lab.emulator.fake.toy_hopper import _BUTTON_BIT, LAYOUT
from retro_ai_lab.training.episode import HELD_AT
from retro_ai_lab.training.held import AFTER, HOLD, Held, Holding
from tests.unit.training import test_going_back as going_back
from tests.unit.training import test_held as held_tests
from tests.unit.training.test_going_back import Lab
from tests.unit.training.test_held import DIRS, Shooter, ask
from tests.unit.training.test_held_asked import Asked, go
from tests.unit.training.test_trial import SPOT, Hopper

hopper = held_tests.hopper  # the practice game behind a real connection (pytest fixture)
lab = going_back.lab  # the practice game behind the real services (pytest fixture)

STRAY = LAYOUT.noise  # a byte the made-up game keeps its scratch in
WAYS = 1 + len(DIRS)  # nothing else held, then each direction


class Stray(Shooter):
    """The gun that fires once a press, with a byte that keeps for how many frames a
    button was down, and nothing on the screen of it or of the shots."""

    stray = True
    runs = False  # b with right held walks faster: a run button
    shows_pad = False  # a light on the screen while b is down

    def step(self, pressed: Iterable[str] = ()) -> None:
        held_now = frozenset(pressed)
        super().step(held_now)
        if self.stray and held_now & {"a", "b", "start"}:
            self._ram[STRAY] = (self._ram[STRAY] + 1) & 0xFF
        if self.runs and {"b", "right"} <= held_now:
            self._ram[LAYOUT.x_low] += 1

    def _write_noise(self) -> None:
        kept = self._ram[STRAY]
        super()._write_noise()
        self._ram[STRAY] = kept

    def render(self) -> Frame:
        frame = super().render()
        if self.shows_pad and self._ram[LAYOUT.input] & _BUTTON_BIT["b"]:
            return dataclasses.replace(frame, pixels=b"\xff" * 3 + frame.pixels[3:])
        return frame


@pytest.fixture
def game(hopper: Hopper) -> Iterator[Stray]:
    played = Stray(0)
    hopper.adapter._game = played
    hopper.game = played
    hopper.adapter.save_state(SPOT)
    yield played


class Steps:
    """Counts the plays and notes which steps asked for a picture."""

    def __init__(self, h: Hopper, monkeypatch: pytest.MonkeyPatch) -> None:
        self.plays: list[list[bool]] = []
        load, step = h.adapter.load_state, h.adapter.step

        def loaded(slot: str) -> None:
            self.plays.append([])
            load(slot)

        def stepped(frames: int = 1, **kw: object) -> StepResult:
            self.plays[-1].append(bool(kw.get("screenshot", False)))
            return step(frames, **kw)  # type: ignore[arg-type]

        monkeypatch.setattr(h.adapter, "load_state", loaded)
        monkeypatch.setattr(h.adapter, "step", stepped)

    def of(self, h: Hopper, button: str) -> tuple[Held | None, int, int]:
        """The answer, the plays made for it and how many of them looked."""
        self.plays = []
        out = ask(h, button, seen=True)
        return out, len(self.plays), sum(any(p) for p in self.plays)


def test_a_stray_byte_says_nothing_where_nothing_shows(hopper: Hopper, game: Stray) -> None:
    # As it was, and still is where the screen cannot be seen.
    assert ask(hopper, "b") is Held.MATTERS and ask(hopper, "start") is Held.MATTERS
    assert ask(hopper, "b", seen=False) is Held.MATTERS
    assert ask(hopper, "b", seen=True) is Held.ONCE  # it fires once a press
    assert ask(hopper, "start", seen=True) is not Held.MATTERS  # a button with no use


def test_what_shows_counts(hopper: Hopper, game: Stray) -> None:
    for game.stray in (False, True):
        assert ask(hopper, "a", seen=True) is Held.MATTERS  # a held jump goes higher
        game.runs = False
        assert ask(hopper, "b", seen=True) is Held.ONCE
        # Only with right held, the last way but none: the ways before it say nothing.
        game.runs = True
        assert ask(hopper, "b", seen=True) is Held.MATTERS


def test_what_shows_only_while_the_button_is_down_does_not(hopper: Hopper, game: Stray) -> None:
    game.shows_pad = True
    assert ask(hopper, "b", seen=True) is Held.ONCE


def test_only_a_difference_in_memory_has_the_screen_looked_at(
    hopper: Hopper, game: Stray, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps = Steps(hopper, monkeypatch)
    game.stray = False
    # One press does something on the first way: never pressed is played but once.
    assert steps.of(hopper, "b") == (Held.ONCE, 2 * WAYS + 1, 0)
    assert steps.of(hopper, "start") == (Held.NOTHING, 3 * WAYS, 0)
    # The jump, higher on the first way: the two plays, and the two looked at.
    assert steps.of(hopper, "a") == (Held.MATTERS, 4, 2)
    # Only the steps that are compared are looked at: from two after the longer let go.
    looked = [p for p in steps.plays if any(p)]
    assert looked == [[False] * (HOLD + 2) + [True] * (AFTER - 1)] * 2
    # A stray byte in every way: two plays more for each.
    game.stray = True
    assert steps.of(hopper, "b") == (Held.ONCE, 4 * WAYS + 1, 2 * WAYS)


@pytest.mark.parametrize("sees", [True, False])
def test_a_go_says_whether_the_screen_can_be_seen(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, sees: bool
) -> None:
    adapter = lab.connection.adapter
    can = adapter.capabilities()
    assert can.screen_capture
    monkeypatch.setattr(
        adapter, "capabilities", lambda: dataclasses.replace(can, screen_capture=sees)
    )
    asked = Asked(monkeypatch, lab, Held.ONCE)
    r = go(lab, Holding())
    for _ in range(HELD_AT + 1):
        assert r.step()
    assert asked.calls and all(c["seen"] is sees for c in asked.calls)
