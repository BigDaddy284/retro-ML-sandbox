"""Does holding a button do more than pressing it once? The game is asked (T-1111).

Many games act once a press: a shot is fired when fire goes down, and holding it
fires no more (Airstriker on the real-game bench: holding fire scores nothing).
Others want a button held: a jump that goes higher the longer it is held, a run
button, an accelerator. No list of games can say which; the game can.

From a saved moment the button is held for ``HOLD`` steps, and again pressed for
one, with nothing else held and then with each direction held throughout, and
what the game's memory went through is compared once both have let go of it, so
a byte that only mirrors the pad reads the same in both: different, holding does
more (``MATTERS``). The same with every direction: one press does all holding
does (``ONCE``), if the one press did anything at all against no press; if it did
not, the moment tells nothing (``NOTHING``: in the air, in a pause, or a button
with no use). Every play starts with a step with nothing pressed, so the press is
a fresh one whatever was held when the save was made.

A console's memory can keep how long a button was held with nothing in the game to
show for it: on Airstriker a stray byte or two passed for "holding fire does more".
So where the memory says more and the screen can be seen, the two are played again
with pictures, and holding does more only where they differ (T-1227).

:class:`Holding` counts the answers for each button: one press doing all of it at
least ``TAPS`` times, with holding doing more once at most, is a button the game
wants pressed again and again (T-1110's ``ActionSpace.tap``). Holding doing more
twice settles it the other way.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Iterable, Sequence
from enum import Enum

from retro_ai_lab.core import Button, ConfigurationError, EmulatorError, StepResult
from retro_ai_lab.emulator.base import EmulatorAdapter
from retro_ai_lab.learning.actions import DIRECTIONS
from retro_ai_lab.services.connection import ConnectionService

HOLD = 4  # steps the button is held down, against one
AFTER = 12  # steps after that, the direction (if any) still held
TAPS = 3  # one press doing all of it this many times or more ...
TWICE = 2  # ... unless holding did more this often: held it stays
ASK_UP_TO = 8  # answers asked for about one button, at most

Reads = Sequence[tuple[str, int, int]]


class Held(Enum):
    MATTERS = "holding does more"
    ONCE = "one press does it all"
    NOTHING = "it tells nothing here"


def _whole(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigurationError(f"{what} must be a whole number, 1 or more.")
    return value


def held(
    connection: ConnectionService,
    slot: str,
    button: str,
    directions: Iterable[str],
    *,
    frames_per_step: int,
    reads: Reads,
    hold: int = HOLD,
    after: int = AFTER,
    seconds: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    unpressed: dict[tuple[object, ...], list[tuple[bytes, ...]]] | None = None,
    seen: bool = False,
) -> Held | None:
    """Ask the game, from the save in ``slot``, whether holding ``button`` does more
    than pressing it once (see the module). ``reads`` are what the app reads of the
    game's memory each step. None if ``seconds`` run out first.

    The pad is let go at the end. The game is left where the last play ended:
    putting it back is the caller's, and so is an emulator error.

    Each play costs time on a real emulator (T-1129: on Boss's PC one asking took 24
    to 31 seconds where the moment told nothing). So the one press is played once
    for both comparisons, and the plays with the button never pressed, which do not
    depend on the button, are kept in ``unpressed`` where the caller hands one in:
    the next button asked about from the same save, with the same reads, plays them
    no more. The answers are the same.

    ``seen`` says the emulator can show its screen: a difference in memory then counts
    only where the pictures differ too (T-1227), for two plays more where there is one.
    """
    if not slot or not isinstance(slot, str):
        raise ConfigurationError("The question needs the name of the save to start from.")
    _whole(frames_per_step, "frames_per_step")
    _whole(hold, "hold")
    _whole(after, "after")
    if hold < 2:
        raise ConfigurationError("Held for one step is pressed once: hold must be 2 or more.")
    if isinstance(directions, str):
        raise ConfigurationError("Name the directions one by one.")
    if not reads or any(
        not (isinstance(r, tuple) and len(r) == 3 and isinstance(r[0], str)) for r in reads
    ):
        raise ConfigurationError("The question needs the reads the app makes of the memory.")
    known = {b.name: b for b in connection.call(lambda a: a.buttons())}
    if button not in known or button in DIRECTIONS:
        raise ConfigurationError(f"{button!r} is not a button of these controls.")
    ways = [(), *((d,) for d in dict.fromkeys(directions) if d in known and d in DIRECTIONS)]
    began = clock()
    steps = hold + after
    wanted = tuple(reads)

    def play(presses: Sequence[tuple[Button, ...]], look_from: int) -> list[tuple[bytes, ...]]:
        """The memory after each step from ``look_from`` on (counted from 1)."""
        connection.call(lambda a: a.load_state(slot))
        seen = []
        for i, pressed in enumerate(presses, 1):
            asked = wanted if i >= look_from else ()

            def step(
                a: EmulatorAdapter, p: tuple[Button, ...] = pressed, r: Reads = asked
            ) -> StepResult:
                return a.step(frames_per_step, pressed=p, reads=r)

            result = connection.call(step)
            if i >= look_from:
                seen.append(tuple(result.reads))
        return seen

    def pictures(presses: Sequence[tuple[Button, ...]], look_from: int) -> list[bytes]:
        """The screen after each step from ``look_from`` on (counted from 1)."""
        connection.call(lambda a: a.load_state(slot))
        shown = []
        for i, pressed in enumerate(presses, 1):

            def step(
                a: EmulatorAdapter, p: tuple[Button, ...] = pressed, look: bool = i >= look_from
            ) -> StepResult:
                return a.step(frames_per_step, pressed=p, screenshot=look)

            frame = connection.call(step).frame
            if frame is not None:
                shown.append(frame.pixels)
        return shown

    did = False
    try:
        for way in ways:
            if seconds is not None and clock() - began > seconds:
                return None
            base = tuple(known[d] for d in way)
            down = (*base, known[button])
            lead: list[tuple[Button, ...]] = [()]  # let go: the press is a fresh one
            once = lead + [down] + [base] * (steps - 1)
            longer = lead + [down] * hold + [base] * (steps - hold)
            # Compared from two steps after the longer press let go: the pad is the same.
            # The one press, from its fourth step on: what holding is compared with from
            # two steps after the longer press let go (step hold + 3), and what no
            # press at all is compared with.
            pressed_once = play(once, 4)
            if play(longer, hold + 3) != pressed_once[hold - 1 :] and not (
                seen and pictures(longer, hold + 3) == pictures(once, hold + 3)
            ):
                return Held.MATTERS
            if not did:
                key = (slot, way, steps, frames_per_step, wanted)
                never = unpressed.get(key) if unpressed is not None else None
                if never is None:
                    never = play(lead + [base] * steps, 4)
                    if unpressed is not None:
                        unpressed[key] = never
                did = pressed_once != never
        return Held.ONCE if did else Held.NOTHING
    finally:
        with contextlib.suppress(EmulatorError):
            connection.call(lambda a: a.set_input(()))


class Holding:
    """The game's answers about holding each button, counted (T-1111)."""

    def __init__(self) -> None:
        self._counts: dict[str, dict[Held, int]] = {}

    def told(self, button: str, answer: Held) -> None:
        if not isinstance(button, str) or not button:
            raise ConfigurationError("An answer is about a button, named.")
        if not isinstance(answer, Held):
            raise ConfigurationError("An answer is one of the three the game gives.")
        counts = self._counts.setdefault(button, dict.fromkeys(Held, 0))
        counts[answer] += 1

    def counts(self, button: str) -> tuple[int, int, int]:
        """How often holding did more, one press did it all, and the moment told nothing."""
        got = self._counts.get(button)
        if got is None:
            return (0, 0, 0)
        return got[Held.MATTERS], got[Held.ONCE], got[Held.NOTHING]

    def is_tapped(self, button: str) -> bool:
        matters, once, _ = self.counts(button)
        return matters < TWICE and once >= TAPS

    @property
    def tapped(self) -> frozenset[str]:
        """The buttons the game wants pressed again and again."""
        return frozenset(b for b in self._counts if self.is_tapped(b))

    def worth_asking(self, button: str) -> bool:
        matters, once, nothing = self.counts(button)
        if self.is_tapped(button) or matters >= TWICE:
            return False
        return matters + once + nothing < ASK_UP_TO


__all__ = [
    "AFTER",
    "ASK_UP_TO",
    "HOLD",
    "TAPS",
    "TWICE",
    "Held",
    "Holding",
    "held",
]
