"""Which buttons do nothing in this game? The game is asked (T-1231).

A pad has more buttons than most games use, and every one of them is in the AI's moves,
alone and with each direction: on the bench's free console game six of seven do nothing,
and 30 of the 40 moves were copies of another (T-1230). A game played from a save plays
the same every time, so whatever shows on the screen in one play and not in another, the
pad the same but for one button, is that button's doing.

From a saved moment the game is played with nothing held and with one direction held,
and then so with each button pressed too, for ``HOLD`` steps after one with the pad let
go, and ``AFTER`` steps more. A moment at which no direction shows either (a pause, a
death, a loading screen) tells nothing of the buttons.

:class:`Idle` counts what was seen: a button of which nothing showed at ``QUIET`` moments,
each unlike the others, is idle. One that ever showed is not, from then on: a weapon may
be found, a move learned. So the idle ones go on being asked about, now and then.
"""

from __future__ import annotations

import contextlib
import hashlib
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

from retro_ai_lab.core import Button, ConfigurationError, EmulatorError, StepResult
from retro_ai_lab.emulator.base import EmulatorAdapter
from retro_ai_lab.learning.actions import DIRECTIONS
from retro_ai_lab.services.connection import ConnectionService

HOLD = 4  # steps the button is held down
AFTER = 8  # steps looked at after that (a shot, a jump and a swing all show well before)
QUIET = 6  # moments, each unlike the others, at which nothing showed: the button is idle


@dataclass(frozen=True, slots=True)
class Shown:
    """What one asking saw: the moment it was asked at, and of each button asked about
    whether anything showed."""

    moment: bytes
    buttons: Mapping[str, bool]


def shows(
    connection: ConnectionService,
    slot: str,
    buttons: Iterable[str],
    directions: Sequence[str],
    *,
    frames_per_step: int,
    seconds: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> Shown | None:
    """Ask the game, from the save in ``slot``, of which of ``buttons`` anything shows
    (see the module). The first of ``directions`` that shows is the one held; None where
    none does: the moment tells nothing. A button not reached in ``seconds`` is left out.

    The pad is let go at the end. The game is left where the last play ended: putting it
    back is the caller's, and so is an emulator error.
    """
    if not slot or not isinstance(slot, str):
        raise ConfigurationError("The question needs the name of the save to start from.")
    if (
        isinstance(frames_per_step, bool)
        or not isinstance(frames_per_step, int)
        or frames_per_step < 1
    ):
        raise ConfigurationError("frames_per_step must be a whole number, 1 or more.")
    if isinstance(buttons, str) or isinstance(directions, str):
        raise ConfigurationError("Name the buttons one by one, not as one string.")
    asked = list(dict.fromkeys(buttons))
    known = {b.name: b for b in connection.call(lambda a: a.buttons())}
    if any(b not in known or b in DIRECTIONS for b in asked):
        raise ConfigurationError("The question is about buttons of these controls.")
    if any(d not in known or d not in DIRECTIONS for d in directions):
        raise ConfigurationError("The question holds directions of these controls.")
    began = clock()

    def play(held: tuple[str, ...], pressed: str | None, like: list[bytes] | None) -> list[bytes]:
        """The screen after each step; where ``like`` is given, up to the first step it
        differs from that at."""
        connection.call(lambda a: a.load_state(slot))
        base = tuple(known[n] for n in held)
        down = base if pressed is None else (*base, known[pressed])
        seen: list[bytes] = []
        for i, pad in enumerate([(), *[down] * HOLD, *[base] * AFTER]):

            def step(a: EmulatorAdapter, p: tuple[Button, ...] = pad) -> StepResult:
                return a.step(frames_per_step, pressed=p, screenshot=True)

            frame = connection.call(step).frame
            seen.append(frame.pixels if frame is not None else b"")
            if like is not None and seen[i] != like[i]:
                break
        return seen

    try:
        still = play((), None, None)
        for direction in directions:
            if play((direction,), None, still) != still:
                break
        else:
            return None
        ways = {(): still, (direction,): play((direction,), None, None)}
        said: dict[str, bool] = {}
        for button in asked:
            if seconds is not None and clock() - began > seconds:
                break
            said[button] = any(play(held, button, plain) != plain for held, plain in ways.items())
        return Shown(hashlib.sha256(still[0]).digest(), said)
    finally:
        with contextlib.suppress(EmulatorError):
            connection.call(lambda a: a.set_input(()))


class Idle:
    """What a game showed of each button, counted (T-1231)."""

    def __init__(self) -> None:
        self._showed: set[str] = set()
        self._quiet: dict[str, set[bytes]] = {}  # the moments at which nothing showed
        self._askings = 0

    def told(self, said: Shown | None) -> None:
        """One asking; None where the moment told nothing."""
        if said is not None and not isinstance(said, Shown):
            raise ConfigurationError("An answer is what the question gave, or None.")
        self._askings += 1
        if said is None:
            return
        for button, showed in said.buttons.items():
            if showed:
                self._showed.add(button)
            else:
                self._quiet.setdefault(button, set()).add(said.moment)

    @property
    def askings(self) -> int:
        return self._askings

    def is_idle(self, button: str) -> bool:
        return button not in self._showed and len(self._quiet.get(button, ())) >= QUIET

    @property
    def idle(self) -> frozenset[str]:
        """The buttons that do nothing, as far as was seen."""
        return frozenset(b for b in self._quiet if self.is_idle(b))

    @property
    def quiet(self) -> frozenset[str]:
        """The buttons asked about of which nothing has ever shown, idle yet or not."""
        return frozenset(self._quiet) - self._showed

    def worth_asking(self, buttons: Iterable[str]) -> tuple[str, ...]:
        """Those of which nothing has shown yet, the idle ones too. Those asked about at
        the fewest moments come first, so that a question out of time starves none."""
        left = [b for b in sorted(set(buttons)) if b not in self._showed]
        return tuple(sorted(left, key=lambda b: len(self._quiet.get(b, ()))))

    def settled(self, buttons: Iterable[str]) -> bool:
        """Whether each of these is idle or has shown something."""
        return all(b in self._showed or self.is_idle(b) for b in buttons)


__all__ = ["AFTER", "HOLD", "QUIET", "Idle", "Shown", "shows"]
