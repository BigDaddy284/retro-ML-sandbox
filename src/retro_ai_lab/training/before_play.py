"""What the screens before play look like (T-1216).

Where training begins on a title or a menu, the app presses its way into play and has
the goes start there (T-1124, T-1139, T-1208). When the last life has gone, many games
go back to that same title or menu. It answers its buttons and moves by itself, so
nothing about it says "game over"; but the app has seen it, and can know it again.

A screen is known by what is drawn on it, all but its background: a menu whose cursor
has moved is the same menu, and two screens that are mostly black are not alike for
that. Nothing here names a game.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from retro_ai_lab.core.types import Frame
from retro_ai_lab.observation.objects import background_colour
from retro_ai_lab.observation.screen import differs, to_array

ALIKE = 0.6  # of what is drawn on either screen, the share that is the same on both
# A screen this much like the one play begins on is play, or the level behind a "ready"
# card: it would be met again in play, and is not noted.
LIKE_PLAY = 0.3
SCREENS = 24  # pictures kept at most


def _pixels(frame: Frame) -> NDArray[np.uint8]:
    """Every second pixel across and down: enough to know a screen by, in a quarter of
    the time."""
    return to_array(frame)[::2, ::2]


@dataclass(frozen=True)
class _Screen:
    pixels: NDArray[np.uint8]
    background: tuple[int, ...]

    @classmethod
    def of(cls, frame: Frame) -> _Screen:
        return cls(_pixels(frame), background_colour(frame))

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
            if play is not None and screen.alike(_pixels(play)) >= LIKE_PLAY:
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
        return any(screen.alike(pixels) >= ALIKE for screen in self._screens)


__all__ = ["ALIKE", "LIKE_PLAY", "SCREENS", "BeforePlay"]
