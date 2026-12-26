"""Is a dead screen the end of the game? Counted from the goes before (T-1238).

A screen that answers no button and does not come back by itself (T-1164) may be the
game over screen, or a banner that waits for Start with the game going on behind it.
So a go presses the wake button there and looks on, which after a game over takes it
through every screen that follows: a third of each go of Smash T.V. on Boss's PC was
played after the game was over, and learned from.

What came after tells them apart, and the runner tells it here: play went on (a score
rose or a life went), or the go ended stuck with neither. ``SURE`` goes running that
ended so, and the first dead screen of a go is taken for the end of it. One go in
``LOOK_AGAIN`` presses on all the same, to see whether it still is.
"""

from __future__ import annotations

SURE = 3  # goes running that ended with nothing played after a dead screen
LOOK_AGAIN = 8  # one in so many goes that could end there looks on


class DeadScreens:
    """What came after the dead screens of a game's goes, counted."""

    def __init__(self) -> None:
        self._over = 0  # goes running for which it was the end
        self._asked = 0  # goes that could have ended there since that was settled

    def told(self, *, over: bool) -> None:
        """What came after a go's dead screen: nothing (``over``), or more play."""
        if over:
            self._over += 1
        else:
            self._over = self._asked = 0

    def ends_a_go(self) -> bool:
        """A go stands on a dead screen: does it end here?"""
        if self._over < SURE:
            return False
        self._asked += 1
        return self._asked % LOOK_AGAIN != 0


__all__ = ["LOOK_AGAIN", "SURE", "DeadScreens"]
