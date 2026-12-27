"""Practice: what the AI sees and does in play, made into rounds of study (T-1261).

The network of :mod:`retro_ai_lab.learning.policy` lives on steps: it learns from every
one it plays, once, while it is fresh. :class:`Practice` stands between it and a go. It
is shown the screen before each step and chooses the move, is told what came of the
step, and after ``ROUND`` steps has the network study them all.

The pay is the plainest there is: a step in which the game's score rose is worth 1, any
other nothing, and what comes after a lost life is no doing of the moves before it. Set
against the app's many rewards that is little to go by, and with enough steps it is
enough. How far the score rose is left out, or a rare prize would drown everything else.
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from retro_ai_lab.core import ConfigurationError, Frame
from retro_ai_lab.learning.policy import SEEN, Pick, Played

ROUND = 1024  # steps played between two rounds of study
CELLS = 7000  # of the picture it sees, at most: finer costs time and tells little more
RED, GREEN, BLUE = 77, 150, 29  # what each adds to brightness, of 256

Picture = NDArray[np.uint8]


class Learns(Protocol):
    """What practice asks of a network (:class:`~retro_ai_lab.learning.policy.Policy`)."""

    @property
    def shape(self) -> tuple[int, int]: ...

    def choose(self, picture: NDArray[Any], dice: np.random.Generator) -> Pick: ...

    def study(self, played: Played, dice: np.random.Generator) -> None: ...


def grey(frame: Frame) -> Picture:
    """The screen as a small grey picture: each cell the mean brightness of a square of
    it, the smallest squares that make no more than ``CELLS`` cells."""
    side = 1
    while (frame.height // side) * (frame.width // side) > CELLS:
        side += 1
    rows, columns = frame.height // side, frame.width // side
    whole = np.frombuffer(frame.pixels, np.uint8)
    pixels = whole.reshape(frame.height, frame.width, frame.channels)
    pixels = pixels[: rows * side, : columns * side]
    bright: NDArray[Any] = pixels[..., 0]
    if frame.channels >= 3:
        red, green, blue = (pixels[..., i].astype(np.uint16) for i in range(3))
        bright = (red * RED + green * GREEN + blue * BLUE) >> 8
    sums = bright.reshape(rows, side, columns, side).sum(axis=(1, 3), dtype=np.uint32)
    cells: Picture = (sums // (side * side)).astype(np.uint8)
    return cells


class Practice:
    """Plays with ``policy`` and has it learn; with ``learns=False`` it only plays."""

    def __init__(self, policy: Learns, *, seed: int | None = None, learns: bool = True) -> None:
        self._policy = policy
        self._dice = np.random.default_rng(seed)
        self._learns = learns
        self._stack: Picture | None = None  # the last pictures, the latest last
        self._pick: Pick | None = None  # the choice that hasn't been told what came of it
        self._open = False  # a step has been shown and not told yet
        self._seen: list[Picture] = []
        self._picks: list[Pick] = []
        self._pay: list[float] = []
        self._ended: list[bool] = []

    @property
    def waiting(self) -> int:
        """Steps played that have not been studied yet."""
        return len(self._picks)

    def begin_go(self) -> None:
        """A go begins: nothing on the screen follows from what was there before."""
        self._stack, self._pick, self._open = None, None, False
        self._end()

    def shown(self, frame: Frame) -> Picture:
        """The screen before a step that something else chose the move for."""
        picture = grey(frame)
        if picture.shape != self._policy.shape:
            rows, columns = self._policy.shape
            raise ConfigurationError(
                f"This network was made for pictures of {rows} by {columns}, and the "
                f"screen makes one of {picture.shape[0]} by {picture.shape[1]}."
            )
        if self._stack is None:
            self._stack = np.stack([picture] * SEEN)
        else:
            self._stack = np.concatenate([self._stack[1:], picture[None]])
        self._pick, self._open = None, True
        return self._stack

    def choose(self, frame: Frame) -> int:
        """The move for the step that begins at this screen."""
        stack = self.shown(frame)
        pick = self._policy.choose(stack, self._dice)
        if self.waiting >= ROUND:
            self._study(pick.worth)
            pick = self._policy.choose(stack, self._dice)  # with what it has just learned
        self._pick = pick
        return pick.move

    def told(self, *, rose: bool, lost: bool) -> None:
        """What came of the step just shown: whether the score rose, whether a life went."""
        if not self._open or self._stack is None:
            raise ConfigurationError("A step is told once, after its screen was shown.")
        self._open = False
        pick, self._pick = self._pick, None
        if pick is not None and self._learns:
            self._seen.append(self._stack)
            self._picks.append(pick)
            self._pay.append(float(rose))
            self._ended.append(False)
        if lost:
            self._end()

    def _end(self) -> None:
        """Nothing from here on is the doing of the steps before."""
        if self._ended:
            self._ended[-1] = True

    def _study(self, after: float) -> None:
        played = Played(
            pictures=np.stack(self._seen)[None],
            moves=np.array([[p.move for p in self._picks]]),
            chances=np.array([[p.chance for p in self._picks]]),
            worth=np.array([[p.worth for p in self._picks]]),
            pay=np.array([self._pay]),
            ended=np.array([self._ended]),
            after=np.array([after]),
        )
        for steps in (self._seen, self._picks, self._pay, self._ended):
            steps.clear()
        self._policy.study(played, self._dice)


__all__ = ["CELLS", "ROUND", "Learns", "Practice", "grey"]
