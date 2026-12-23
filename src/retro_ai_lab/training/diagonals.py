"""Do two directions held together move the player both ways at once? The game is
asked (T-1193).

Many games walk the player up and to the left at once when both are held, and
shoot that way too; others take one of the two and drop the other, and in many the
player falls whatever is held. No list of games can say which; the game can.

From a saved moment, three plays: one step with nothing held (so what was held when
the save was made is let go), then ``HOLD`` steps holding the up-or-down direction,
the left-or-right one, and both. Each step's screen is shown to a fresh watch, and
where the player got to in the level (:attr:`ScreenWatch.spot`, so a scrolling
screen is no move) is measured from its first look to its last. Both held is
measured against each alone: it moves the player both ways at once (``BOTH``) when
it moved at least ``MOVED`` pixels up or down more than the left-or-right one alone
did, and at least ``MOVED`` across more than the up-or-down one alone did. A player
that falls whatever is held moves up or down as much with left alone as with both,
so falling is no diagonal. A play that lost sight of the player, a moment where
neither direction alone moved it, or one where a direction alone did not move it its
own way (up or down, or across) at least ``MOVED`` pixels, tells nothing
(``NOTHING``): a wall there looks just like a game that ignores that direction, and
goes that play the way remembered meet the same wall every time (T-1204). So does a
player that each direction alone moved the same: it drifts, whatever is held (T-1209),
and so does a play that began or ended on a box under half the player's size (T-1211).
Anything else is ``ONE``. The game is put back to the save.

:class:`Diagonals` counts the answers for a game: ``BOTH`` at least ``SAYS`` times,
with ``ONE`` less than ``TWICE``, says the game uses diagonals; ``ONE`` twice says
it does not.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable, Sequence
from enum import Enum

from retro_ai_lab.core import Button, ConfigurationError, EmulatorError, StepResult
from retro_ai_lab.emulator.base import EmulatorAdapter
from retro_ai_lab.services.connection import ConnectionService
from retro_ai_lab.training.vision import ScreenWatch

log = logging.getLogger(__name__)

HOLD = 8  # steps the directions are held for
MOVED = 4  # pixels in the level that count as a move one way
SAYS = 3  # both ways at once this many times or more ...
TWICE = 2  # ... unless one direction alone did it this often
ASK_UP_TO = 24  # answers asked for, at most (24: T-1211)

VERTICAL = ("up", "down")
HORIZONTAL = ("left", "right")
# The pairs asked about, one at a time, in turn.
PAIRS: tuple[tuple[str, str], ...] = tuple((v, h) for v in VERTICAL for h in HORIZONTAL)


class Crossed(Enum):
    BOTH = "moves both ways at once"
    ONE = "moves as one alone does"
    NOTHING = "it tells nothing here"


def crossed(
    connection: ConnectionService,
    slot: str,
    vertical: str,
    horizontal: str,
    *,
    watch: Callable[[], ScreenWatch],
    frames_per_step: int,
    steps: int = HOLD,
) -> Crossed | None:
    """Ask the game, from the save in ``slot``, whether holding ``vertical`` and
    ``horizontal`` together moves the player both ways at once (see the module).
    ``watch`` makes a fresh watch for each play (a :meth:`ScreenWatch.trial`). The
    pad is let go and the game put back to the save at the end. None if the link
    dropped."""
    if not slot or not isinstance(slot, str):
        raise ConfigurationError("The question needs the name of the save to start from.")
    if vertical not in VERTICAL or horizontal not in HORIZONTAL:
        raise ConfigurationError("The question is about one direction of each way.")
    for value, what in ((frames_per_step, "frames_per_step"), (steps, "steps")):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ConfigurationError(f"{what} must be a whole number, 1 or more.")
    try:
        known = {b.name: b for b in connection.call(lambda a: a.buttons())}
        if vertical not in known or horizontal not in known:
            raise ConfigurationError("These controls lack one of the two directions.")

        boxes: list[tuple[int, int]] = []  # the player's box, width and height (T-1206)

        other = False  # a play began or ended on something under half its size (T-1211)

        def play(held: Sequence[str]) -> tuple[int, int] | None:
            """How far the player moved in the level; None if it was lost from sight."""
            nonlocal other
            connection.call(lambda a: a.load_state(slot))
            looking = watch()
            pressed = tuple(known[n] for n in held)
            first: tuple[int, int] | None = None
            for i, p in enumerate([(), *[pressed] * steps]):

                def step(a: EmulatorAdapter, p: tuple[Button, ...] = p) -> StepResult:
                    return a.step(frames_per_step, pressed=p, screenshot=True)

                result = connection.call(step)
                if result.frame is None:
                    return None
                looking.look(result.frame)
                if looking.me is not None:
                    boxes.append((looking.me[2], looking.me[3]))
                if i == 0:
                    if looking.me is None:
                        return None
                    first = looking.spot
                    other = other or not looking.like_itself
            if looking.me is None or first is None:
                return None
            other = other or not looking.like_itself
            x, y = looking.spot
            return (x - first[0], y - first[1])

        alone_v = play((vertical,))
        alone_h = play((horizontal,))
        both = play((vertical, horizontal))
        connection.call(lambda a: a.load_state(slot))
    except EmulatorError:
        return None
    finally:
        with contextlib.suppress(EmulatorError):
            connection.call(lambda a: a.set_input(()))
    if alone_v is None or alone_h is None or both is None:
        return Crossed.NOTHING
    widths, heights = [w for w, _ in boxes], [h for _, h in boxes]
    log.info(
        "Two directions held together, asked: %s alone moved the player %s, %s alone %s, "
        "both %s pixels (across, down); its box was %d to %d wide and %d to %d tall.",
        vertical,
        alone_v,
        horizontal,
        alone_h,
        both,
        min(widths),
        max(widths),
        min(heights),
        max(heights),
    )
    if other:
        return Crossed.NOTHING
    if all(abs(d) < MOVED for d in (*alone_v, *alone_h)):
        return Crossed.NOTHING
    if abs(both[1] - alone_h[1]) >= MOVED and abs(both[0] - alone_v[0]) >= MOVED:
        return Crossed.BOTH
    if all(abs(v - h) < MOVED for v, h in zip(alone_v, alone_h, strict=True)):
        # The same whichever is held (T-1209): a drift, and nothing held mattered.
        return Crossed.NOTHING
    if abs(alone_v[1]) < MOVED or abs(alone_h[0]) < MOVED:
        # A direction alone that moved the player not at all its own way (T-1204): a
        # wall, a floor or a ceiling there looks just like a game that ignores it.
        return Crossed.NOTHING
    return Crossed.ONE


class Diagonals:
    """The game's answers about two directions held together, counted (T-1193)."""

    def __init__(self) -> None:
        self._counts = dict.fromkeys(Crossed, 0)

    def told(self, answer: Crossed) -> None:
        if not isinstance(answer, Crossed):
            raise ConfigurationError("An answer is one of the three the game gives.")
        self._counts[answer] += 1

    @property
    def counts(self) -> tuple[int, int, int]:
        """How often both ways at once, as one alone, and the moment told nothing."""
        return self._counts[Crossed.BOTH], self._counts[Crossed.ONE], self._counts[Crossed.NOTHING]

    @property
    def uses(self) -> bool | None:
        """Whether the game uses diagonals: None until the answers say."""
        both, one, _ = self.counts
        if one >= TWICE:
            return False
        if both >= SAYS:
            return True
        return None

    def worth_asking(self) -> bool:
        return self.uses is None and sum(self.counts) < ASK_UP_TO

    @property
    def next_pair(self) -> tuple[str, str]:
        """The pair to ask about next: each in turn."""
        return PAIRS[sum(self.counts) % len(PAIRS)]


__all__ = [
    "ASK_UP_TO",
    "HOLD",
    "MOVED",
    "PAIRS",
    "SAYS",
    "TWICE",
    "Crossed",
    "Diagonals",
    "crossed",
]
