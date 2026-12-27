"""The exact view: where each thing round the player is, as a row of numbers (T-1243).

What the brain is told of the screen is a few coarse answers ("something that moves:
close, to the left"), which keeps its table small. Measured on the free console shooter
(26 Dec), a network given those picked no better a move, at moments from goes it had
not seen, than one move made always; given where each thing is and how big, it picked
nearly twice as well.

A row is a grid of points round the player, closer together close by, one for each
size of thing and one for the player's own shots. A thing is shared between the four
points round its middle by how near it is to each, so that a step to the side changes
the numbers a little and not all at once. The same grid follows for where each thing
will be ``AHEAD`` steps on, by its own speed on the screen, and then where the player is
across the screen, since a wall is no place to run to.

The numbers name no value of the game's memory and no kind of thing, so they mean the
same in every run and for every AI.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from retro_ai_lab.core import ConfigurationError

# Pixels from the player's middle, across and down alike.
POINTS = (-170, -90, -50, -28, -12, 0, 12, 28, 50, 90, 170)
SIZES = (6, 9, 15, 30)  # a thing's longer side up to so many pixels is of that size
KINDS = len(SIZES) + 1  # ... and its own shots, whatever their size
AHEAD = 8  # steps on that the second grid looks: about half a second
GAP = 12  # steps between two rows past which a thing's speed is not told from them
ACROSS = 8  # points across the screen for the player's own place
_N = len(POINTS)
_GRID = KINDS * _N * _N
SIZE = 2 * _GRID + ACROSS  # numbers in a row

Box = tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class Thing:
    """Something in sight at a look: its track, its box on the screen, and whether it
    is a shot of the player's."""

    id: int
    x: float
    y: float
    width: int
    height: int
    shot: bool = False

    @property
    def middle(self) -> tuple[float, float]:
        return (self.x + self.width / 2, self.y + self.height / 2)


def _kind(thing: Thing) -> int | None:
    if thing.shot:
        return KINDS - 1
    longer = max(thing.width, thing.height)
    return next((i for i, most in enumerate(SIZES) if longer <= most), None)


def _shares(place: float) -> tuple[tuple[int, float], ...]:
    """The points either side of ``place`` and how much of it is each one's."""
    if not POINTS[0] <= place <= POINTS[-1]:
        return ()
    i = min(bisect_right(POINTS, place) - 1, _N - 2)
    part = (place - POINTS[i]) / (POINTS[i + 1] - POINTS[i])
    return ((i, 1.0 - part), (i + 1, part))


def _put(grid: NDArray[np.float32], kind: int, dx: float, dy: float) -> None:
    for j, down in _shares(dy):
        for i, across in _shares(dx):
            grid[kind, j, i] += down * across


def mirrored(rows: NDArray[Any]) -> NDArray[Any]:
    """The rows of the same looks with left and right the other way round (T-1257)."""
    grids = rows[:, : 2 * _GRID].reshape(-1, 2, KINDS, _N, _N)
    across = rows[:, 2 * _GRID :]
    return np.concatenate([grids[..., ::-1].reshape(len(rows), -1), across[:, ::-1]], axis=1)


class Places:
    """Makes the rows of a go, one after another: a thing's speed is told from where it
    was at the row before."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """A go begins: nothing seen before counts."""
        self._step: int | None = None
        self._box: Box | None = None
        self._were: dict[int, tuple[float, float]] = {}

    def row(
        self, step: int, box: Box | None, things: Iterable[Thing], width: int
    ) -> NDArray[np.float32] | None:
        """The numbers for the look at the go's ``step``. ``box`` is where the player is
        (None: not seen now, so where it was last), ``things`` what else is in sight and
        ``width`` the screen's. None where the player has not been seen in the go."""
        if isinstance(width, bool) or not isinstance(width, int) or width < 1:
            raise ConfigurationError("The screen's width must be a whole number, 1 or more.")
        since = None if self._step is None else step - self._step
        if since is not None and since <= 0:  # the game was put back
            self.reset()
        steps = since if since is not None and 0 < since <= GAP else None
        self._step = step
        self._box = box or self._box
        things = tuple(things)
        were, self._were = self._were, {t.id: t.middle for t in things}
        if self._box is None:
            return None
        x, y, w, h = self._box
        mx, my = x + w / 2, y + h / 2
        out = np.zeros(SIZE, dtype=np.float32)
        grids = out[: 2 * _GRID].reshape(2, KINDS, _N, _N)
        for thing in things:
            kind = _kind(thing)
            if kind is None:
                continue
            cx, cy = thing.middle
            _put(grids[0], kind, cx - mx, cy - my)
            was = were.get(thing.id)
            if steps is not None and was is not None:
                cx += (cx - was[0]) / steps * AHEAD
                cy += (cy - was[1]) / steps * AHEAD
            _put(grids[1], kind, cx - mx, cy - my)
        # The points lie in the middle of so many equal parts of the screen.
        place = min(max(mx / width * ACROSS - 0.5, 0.0), ACROSS - 1.0)
        i = min(int(place), ACROSS - 2)
        out[2 * _GRID + i] = 1.0 - (place - i)
        out[2 * _GRID + i + 1] = place - i
        return out


__all__ = [
    "ACROSS",
    "AHEAD",
    "GAP",
    "KINDS",
    "POINTS",
    "SIZE",
    "SIZES",
    "Places",
    "Thing",
    "mirrored",
]
