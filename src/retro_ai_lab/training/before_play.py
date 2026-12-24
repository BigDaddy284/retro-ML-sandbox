"""What the screens before play look like (T-1216).

Where training begins on a title or a menu, the app presses its way into play and has
the goes start there (T-1124, T-1139, T-1208). When the last life has gone, many games
go back to that same title or menu. It answers its buttons and moves by itself, so
nothing about it says "game over"; but the app has seen it, and can know it again.

A screen is known by what is drawn on it, all but its background: a menu whose cursor
has moved is the same menu, and two screens that are mostly black are not alike for
that. It is known by its outlines too (T-1221): a menu that marks its row by the colour
of the whole row draws the same things in the same places with the cursor on another,
in other colours. On Boss's PC (24 Dec) Smash T.V.'s menu of four rows was 0.501 alike
in colour with its cursor moved and shared 0.855 of its outlines; no other two screens
of the game shared more than 0.136. Nothing here names a game.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import NDArray

from retro_ai_lab.core.types import Frame
from retro_ai_lab.observation.objects import background_colour
from retro_ai_lab.observation.screen import differs, to_array

ALIKE = 0.6  # of what is drawn on either screen, the share that is the same on both
# A screen this much like the one play begins on is play, or the level behind a "ready"
# card: it would be met again in play, and is not noted.
LIKE_PLAY = 0.3
OUTLINES = 0.6  # of the outlines on either screen, the share that is on both (T-1221)
SCREENS = 24  # pictures kept at most


def _pixels(frame: Frame) -> NDArray[np.uint8]:
    """Every second pixel across and down: enough to know a screen by, in a quarter of
    the time."""
    return to_array(frame)[::2, ::2]


Outlines = tuple[NDArray[np.bool_], NDArray[np.bool_]]


def _outlines(pixels: NDArray[np.uint8]) -> Outlines:
    """Where a pixel differs from the one to its right, and from the one below it."""
    across: NDArray[np.bool_] = pixels[:, 1:, 0] != pixels[:, :-1, 0]
    down: NDArray[np.bool_] = pixels[1:, :, 0] != pixels[:-1, :, 0]
    for channel in range(1, pixels.shape[2]):
        across |= pixels[:, 1:, channel] != pixels[:, :-1, channel]
        down |= pixels[1:, :, channel] != pixels[:-1, :, channel]
    return across, down


@dataclass(frozen=True)
class _Screen:
    pixels: NDArray[np.uint8]
    background: tuple[int, ...]

    @classmethod
    def of(cls, frame: Frame) -> _Screen:
        return cls(_pixels(frame), background_colour(frame))

    @cached_property
    def outlines(self) -> Outlines:
        return _outlines(self.pixels)

    @cached_property
    def ground(self) -> NDArray[np.bool_]:
        """Where this screen shows its background."""
        return ~differs(self.pixels, self.background)

    def alike(self, other: NDArray[np.uint8]) -> float:
        """The share of what is drawn on this screen or the other that is the same."""
        if self.pixels.shape != other.shape:
            return 0.0
        drawn = differs(self.pixels, self.background) | differs(other, self.background)
        changed: NDArray[np.bool_] = self.pixels[..., 0] != other[..., 0]
        for channel in range(1, other.shape[2]):
            changed |= self.pixels[..., channel] != other[..., channel]
        count = int(np.count_nonzero(drawn))
        # (What has changed is drawn on one of the two.)
        return 1 - int(np.count_nonzero(changed)) / count if count else 0.0

    def outlined(self, other: NDArray[np.uint8], outlines: Outlines | None = None) -> float:
        """The share of the outlines on this screen or the other that are on both
        (T-1221): the same things in the same places, whatever their colours. None of
        it where the other has not this one's background: under ``OUTLINES`` of what is
        background here has that colour there. The other's ``outlines`` may be handed
        in where they are worked out already."""
        if self.pixels.shape != other.shape:
            return 0.0
        kept = self.ground & ~differs(other, self.background)
        if np.count_nonzero(kept) < OUTLINES * np.count_nonzero(self.ground):
            return 0.0
        across, down = self.outlines
        other_across, other_down = _outlines(other) if outlines is None else outlines
        both = np.count_nonzero(across & other_across) + np.count_nonzero(down & other_down)
        either = np.count_nonzero(across | other_across) + np.count_nonzero(down | other_down)
        return int(both) / int(either) if either else 0.0

    def like(self, other: NDArray[np.uint8], colours: float, outlines: float) -> bool:
        """Whether the other is this screen: so much of what is drawn is the same, or so
        much of the outlines."""
        return self.alike(other) >= colours or self.outlined(other) >= outlines


def _blank(pixels: NDArray[np.uint8]) -> bool:
    return bool((pixels == pixels[0, 0]).all())


class BeforePlay:
    """The screens the way into play led through."""

    def __init__(self) -> None:
        self._screens: list[_Screen] = []

    def __len__(self) -> int:
        return len(self._screens)

    def saw(self, screens: Iterable[Frame], play: Frame | None) -> None:
        """Note the ``screens`` met before ``play``, the picture where play begins, if
        there is one. Left out: a screen of one colour, one like play, one noted."""
        for frame in screens:
            if len(self._screens) >= SCREENS:
                return
            screen = _Screen.of(frame)
            if _blank(screen.pixels):
                continue
            if play is not None and screen.like(_pixels(play), LIKE_PLAY, LIKE_PLAY):
                continue
            if any(np.array_equal(screen.pixels, known.pixels) for known in self._screens):
                continue
            self._screens.append(screen)

    def shows(self, frame: Frame) -> bool | None:
        """Whether this is one of the screens; None for a screen of one colour, which
        a game shows between any two others."""
        pixels = _pixels(frame)
        if _blank(pixels):
            return None
        if any(screen.alike(pixels) >= ALIKE for screen in self._screens):
            return True
        outlines = _outlines(pixels)  # once, for all of them
        return any(screen.outlined(pixels, outlines) >= OUTLINES for screen in self._screens)


__all__ = ["ALIKE", "LIKE_PLAY", "OUTLINES", "SCREENS", "BeforePlay"]
