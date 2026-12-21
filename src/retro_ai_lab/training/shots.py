"""The player's own shots, and the lines they fly along (T-1196).

A shot is a small thing that shows by the player soon after a press of a button that
is not a direction, and is further from the player at the next look. Its direction is
the way it moved between those two looks, one of eight. A direction seen ``LINE_SEEN``
times, and holding at least ``LINE_SHARE`` of all the shots seen, is one of the game's
firing lines.

A shot is followed from look to look by where it goes, not by the tracker's id: the
tracker follows a thing at most ``DEFAULT_MAX_JUMP`` pixels a look, and a shot can fly
further. On Boss's PC (20 Dec, T-1195) Smash T.V.'s 5 by 1 dash went 32 pixels a look
and had a new id at nearly every look; Bubble Bobble's 8 by 10 shot went 22 to 23 and
kept its id while it flew.

Nothing here names a game, a button or a sprite: the fire buttons are whichever
presses are followed by shots.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.learning.actions import DIRECTIONS
from retro_ai_lab.observation.tracking import Track

log = logging.getLogger(__name__)

Box = tuple[int, int, int, int]  # x, y, width, height

# From the capture on Boss's PC (T-1195, figures in the project files' stage4/capture.md).
SHOT_AREA = 100  # square pixels a shot covers at most: 8 by 10 and 5 by 1 were seen
REACH = 16  # pixels from the player's box within which a shot first shows (6 to 12 seen)
SOON = 4  # steps after a press within which it shows (the next look, or 3 steps)
AWAY = 8  # pixels further from the player's middle it is at its next sighting (22 to 32)
FLIGHT = 48  # pixels a shot may fly between two looks
LINE_SEEN = 3  # shots in a direction that make it one of the game's firing lines
# ... and the share of all the shots seen that it must hold (T-1204): a few stray things
# one way among many shots in others are no line. A game firing all 8 ways alike has 1/8.
LINE_SHARE = 1 / 20
AIM_FOR = 30  # steps after a shot for which the AI is taken to aim that way

# The eight directions, 0 to 7, anticlockwise from east, on a screen whose y points down.
WAYS: tuple[str, ...] = (
    "right",
    "up and right",
    "up",
    "up and left",
    "left",
    "down and left",
    "down",
    "down and right",
)


def direction_of(dx: float, dy: float) -> int:
    """The direction, 0 to 7 (E, NE, N, NW, W, SW, S, SE), of a move of (dx, dy) on the
    screen, in 45° sectors centred on each direction."""
    angle = math.degrees(math.atan2(-dy, dx)) % 360.0
    return int(((angle + 22.5) % 360.0) // 45.0) % 8


@dataclass(frozen=True)
class Shot:
    """A shot the player fired: the way it went, where its middle first showed, and
    the step it showed at."""

    direction: int
    at: tuple[int, int]
    step: int


def _gap(me: Box, t: Track) -> int:
    """Pixels between the player's box and the thing's: 0 where they meet or overlap."""
    x, y, w, h = me
    across = max(0, x - (t.x + t.width), t.x - (x + w))
    down = max(0, y - (t.y + t.height), t.y - (y + h))
    return max(across, down)


@dataclass(frozen=True)
class _Seen:
    """A sighting the finder waits to see again: where its middle was, how far that
    was from the player's middle, and the step it first showed at."""

    at: tuple[int, int]
    away: float
    step: int
    track: int  # the track it was first seen as


class ShotFinder:
    """Finds the player's shots among the tracks at each look."""

    def __init__(self) -> None:
        self._pressed_at: int | None = None  # the last step a fire button may have been held
        self._in_sight: frozenset[int] = frozenset()  # tracks in sight at the last look
        self._waiting: list[_Seen] = []  # new small things by the player: shots, maybe
        self._flying: list[_Seen] = []  # shots taken, followed
        self._shots: frozenset[int] = frozenset()  # the tracks that are shots at this look
        self._fired: frozenset[int] = frozenset()  # the first sightings this look made shots

    def forget(self) -> None:
        """A go's start, or the game put back: nothing is in flight."""
        self._pressed_at = None
        self._in_sight = frozenset()
        self._waiting = []
        self._flying = []
        self._shots = frozenset()
        self._fired = frozenset()

    @property
    def fired(self) -> frozenset[int]:
        """The tracks, as first seen, of the shots the latest look found: a shot is
        known only at its second sighting, and with a new id there (T-1198)."""
        return self._fired

    def shots(self, track_id: int) -> bool:
        """Whether this track is, at the latest look, a shot being followed."""
        return track_id in self._shots

    def look(
        self,
        me: Box | None,
        tracks: Sequence[Track],
        *,
        step: int,
        pressed: Iterable[str],
    ) -> Shot | None:
        """One look: ``me`` is the player's box (None when it is not seen), ``tracks``
        the tracker's tracks, ``step`` the go's step and ``pressed`` every button held
        since the last look. Returns the shot this look shows was fired, if any."""
        if any(name not in DIRECTIONS for name in pressed):
            self._pressed_at = step
        small = [t for t in tracks if t.missing == 0 and t.width * t.height <= SHOT_AREA]
        in_sight = frozenset(t.id for t in tracks if t.missing == 0)
        if me is None:
            # With the player not seen nothing is measured from it.
            self._in_sight = in_sight
            self._waiting, self._flying, self._shots = [], [], frozenset()
            self._fired = frozenset()
            return None
        mx, my = me[0] + me[2] // 2, me[1] + me[3] // 2

        def away(t: Track) -> float:
            cx, cy = t.centre
            return math.hypot(cx - mx, cy - my)

        taken: set[int] = set()

        def next_of(seen: _Seen) -> Track | None:
            best: tuple[float, Track] | None = None
            for t in small:
                if t.id in taken or away(t) < seen.away + AWAY:
                    continue
                cx, cy = t.centre
                flown = math.hypot(cx - seen.at[0], cy - seen.at[1])
                if flown <= FLIGHT and (best is None or flown < best[0]):
                    best = (flown, t)
            if best is None:
                return None
            taken.add(best[1].id)
            return best[1]

        flying: list[_Seen] = []
        for seen in self._flying:  # the shots in flight first: they are further out
            t = next_of(seen)
            if t is not None:
                flying.append(_Seen(t.centre, away(t), seen.step, t.id))
        shot = None
        made: set[int] = set()  # first sightings made shots at this look
        for seen in self._waiting:
            t = next_of(seen)
            if t is None:
                continue
            cx, cy = t.centre
            shot = Shot(direction_of(cx - seen.at[0], cy - seen.at[1]), seen.at, seen.step)
            flying.append(_Seen(t.centre, away(t), seen.step, t.id))
            made.add(seen.track)
        fired = self._pressed_at is not None and 0 <= step - self._pressed_at <= SOON
        self._waiting = [
            _Seen(t.centre, away(t), step, t.id)
            for t in small
            if fired and t.id not in taken and t.id not in self._in_sight and _gap(me, t) <= REACH
        ]
        self._flying = flying
        self._shots = frozenset(taken)
        self._fired = frozenset(made)
        self._in_sight = in_sight
        return shot


class FiringLines:
    """The directions the player's shots have gone, and the way it last fired."""

    def __init__(self, seen: Sequence[int] = (0,) * 8) -> None:
        self._seen = list(seen)
        self._last: Shot | None = None

    @property
    def seen(self) -> tuple[int, ...]:
        """Shots seen in each direction, 0 to 7."""
        return tuple(self._seen)

    def saw(self, shot: Shot) -> None:
        self._seen[shot.direction] += 1
        self._last = shot

    @property
    def lines(self) -> frozenset[int]:
        """The directions seen at least ``LINE_SEEN`` times and holding at least
        ``LINE_SHARE`` of all the shots seen (T-1204): the game's firing lines."""
        least = LINE_SHARE * sum(self._seen)
        return frozenset(d for d, n in enumerate(self._seen) if n >= LINE_SEEN and n >= least)

    @property
    def shooting(self) -> bool:
        """Whether the game has any firing line."""
        return bool(self.lines)

    def aim(self, step: int) -> int | None:
        """The direction of the last shot while within ``AIM_FOR`` steps of it; None
        before any shot this go or after that."""
        last = self._last
        if last is None or not 0 <= step - last.step <= AIM_FOR:
            return None
        return last.direction

    def forget_aim(self) -> None:
        """A go's start: the last shot was another go's."""
        self._last = None

    def copy(self) -> FiringLines:
        other = FiringLines(self._seen)
        other._last = self._last
        return other

    def to_dict(self) -> dict[str, Any]:
        return {"seen": list(self._seen)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FiringLines:
        seen = data.get("seen") if isinstance(data, Mapping) else None
        if (
            not isinstance(seen, list)
            or len(seen) != 8
            or not all(isinstance(n, int) and not isinstance(n, bool) and n >= 0 for n in seen)
        ):
            raise ConfigurationError("firing lines must be eight counts, 0 or more.")
        return cls(seen)


__all__ = [
    "AIM_FOR",
    "AWAY",
    "FLIGHT",
    "LINE_SEEN",
    "LINE_SHARE",
    "REACH",
    "SHOT_AREA",
    "SOON",
    "WAYS",
    "FiringLines",
    "Shot",
    "ShotFinder",
    "direction_of",
]
