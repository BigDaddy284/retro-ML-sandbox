"""Is a dead screen the end of the game? Counted from the goes before (T-1238).

A screen that answers no button and does not come back by itself (T-1164) may be the
game over screen, or a banner that waits for Start with the game going on behind it.
So a go presses the wake button there and looks on, which after a game over takes it
through every screen that follows: a third of each go of Smash T.V. on Boss's PC was
played after the game was over, and learned from.

What came after tells them apart, and the runner tells it here: play went on (a score
rose or a life went), or the go ended with neither. ``SURE`` goes running that ended so
after one screen, and a go that comes to that screen ends there. One go in
``LOOK_AGAIN`` presses on all the same, to see whether it still is the end.

A game has more than one such screen: a map between two rooms is dead for a while too,
and play goes on after it. So each is counted by itself, known by its picture (T-1254).
Counted together, the map had the app unlearn the game over screen in every go; and had
the first room never been cleared before, the map would have been taken for the end.
"""

from __future__ import annotations

from dataclasses import dataclass

from retro_ai_lab.core import Frame
from retro_ai_lab.training.way_out import changed

SURE = 3  # goes running that ended with nothing played after a dead screen
LOOK_AGAIN = 8  # one in so many goes that could end there looks on
SAME = 0.1  # of the picture's blocks may differ: a score in it, a line that blinks
LOOKS = 16  # screens kept of a game


@dataclass(eq=False, slots=True)
class _Look:
    """One dead screen of the game, and what came after it."""

    picture: Frame | None
    over: int = 0  # goes running for which it was the end
    asked: int = 0  # goes that could have ended there since that was settled


class DeadScreens:
    """What came after the dead screens of a game's goes, counted."""

    def __init__(self) -> None:
        self._looks: list[_Look] = []  # the one longest unmet first
        self._met: list[_Look] = []  # by this go, since it was last played
        self._looks_on = False  # this go goes past every screen, to look again

    def begin_go(self) -> None:
        self._met.clear()
        self._looks_on = False

    def _known(self, picture: Frame | None) -> _Look | None:
        for look in reversed(self._looks):
            if picture is None or look.picture is None:
                if picture is look.picture:
                    return look
            elif changed(look.picture, picture) <= SAME:
                return look
        return None

    def meets(self, picture: Frame | None = None) -> None:
        """A go stands on a dead screen and plays on."""
        look = self._known(picture)
        if look is None:
            look = _Look(picture)
        else:
            self._looks.remove(look)
        self._looks.append(look)
        del self._looks[:-LOOKS]
        if look not in self._met:
            self._met.append(look)

    def has_met(self, picture: Frame | None = None) -> bool:
        """Has this go stood on this screen since it was last played?"""
        return self._known(picture) in self._met

    def told(self, *, over: bool) -> None:
        """What came after the screens a go has met since it was last played: nothing
        (``over``), or more play. A go that met none is told of one with no picture."""
        if not self._met:
            self.meets()
        for look in self._met:
            if over:
                look.over += 1
            else:
                look.over = look.asked = 0
        self._met.clear()
        self._looks_on = False

    def ends_a_go(self, picture: Frame | None = None) -> bool:
        """A go stands on a dead screen: does it end here?"""
        look = self._known(picture)
        if look is None or look.over < SURE or self._looks_on:
            return False
        look.asked += 1
        self._looks_on = look.asked % LOOK_AGAIN == 0
        return not self._looks_on


__all__ = ["LOOKS", "LOOK_AGAIN", "SAME", "SURE", "DeadScreens"]
