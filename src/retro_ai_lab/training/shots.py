"""The player's own shots, among the things on the screen (T-1196).

A shot is a small thing that shows by the player soon after a press of a button that
is not a direction, and is further from the player at the next look, as the same thing
or one that was not in sight when it showed (T-1205), having flown there itself
(T-1207). Its direction is the way it moved between those two looks, one of eight.

What is found here is left out of the things the player meets (T-1198). In a crowd
other things pass for shots, so once the game has shown what its buttons fire, only
that is taken for one (T-1215), and which ways the player can fire is not read off them:
the game is asked (:mod:`retro_ai_lab.training.shooting`, T-1214).

A shot is followed from look to look by where it goes, not by the tracker's id: the
tracker follows a thing at most ``DEFAULT_MAX_JUMP`` pixels a look, and a shot can fly
further. On Boss's PC (20 Dec, T-1195) Smash T.V.'s 5 by 1 dash went 32 pixels a look
and had a new id at nearly every look; Bubble Bobble's 8 by 10 shot went 22 to 23 and
kept its id while it flew.

Nothing here names a game, a button or a sprite: the fire buttons are whichever
presses are followed by shots.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

from retro_ai_lab.learning.actions import DIRECTIONS
from retro_ai_lab.observation.tracking import Track

Box = tuple[int, int, int, int]  # x, y, width, height

# From the capture on Boss's PC (T-1195, figures in the project files' stage4/capture.md).
SHOT_AREA = 100  # square pixels a shot covers at most: 8 by 10 and 5 by 1 were seen
REACH = 16  # pixels from the player's box within which a shot first shows (6 to 12 seen)
SOON = 4  # steps after a press within which it shows (the next look, or 3 steps)
# Pixels it has flown by its next sighting, and is further from the player's middle by
# (22 to 32 seen).
AWAY = 8
FLIGHT = 48  # pixels a shot may fly between two looks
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
    # Its sort (T-1205): its size as first seen, how far it flew to its next sighting
    # and the buttons, not directions, of the press it followed.
    size: tuple[int, int] = field(default=(0, 0), compare=False)
    flight: float = field(default=0.0, compare=False)
    fire: frozenset[str] = field(default=frozenset(), compare=False)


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
    before: frozenset[int] = frozenset()  # in sight at the look it first showed (T-1205)
    size: tuple[int, int] = (0, 0)  # as first seen
    fire: frozenset[str] = frozenset()  # the buttons of the press it followed


class ShotFinder:
    """Finds the player's shots among the tracks at each look."""

    def __init__(self) -> None:
        self._pressed_at: int | None = None  # the last step a fire button may have been held
        self._fire: frozenset[str] = frozenset()  # the buttons, not directions, held then
        self._in_sight: frozenset[int] = frozenset()  # tracks in sight at the last look
        self._waiting: list[_Seen] = []  # new small things by the player: shots, maybe
        self._flying: list[_Seen] = []  # shots taken, followed
        self._shots: frozenset[int] = frozenset()  # the tracks that are shots at this look
        self._fired: frozenset[int] = frozenset()  # the first sightings this look made shots

    def forget(self) -> None:
        """A go's start, or the game put back: nothing is in flight."""
        self._pressed_at = None
        self._fire = frozenset()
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
        own: Callable[[frozenset[str], int, tuple[int, int]], bool] = lambda *_: True,
    ) -> Shot | None:
        """One look: ``me`` is the player's box (None when it is not seen), ``tracks``
        the tracker's tracks, ``step`` the go's step and ``pressed`` every button held
        since the last look. ``own`` says whether a thing that followed a press of these
        buttons, flew this way and was this big may be a shot of the player's (T-1215).
        Returns the shot this look shows was fired, if any."""
        fire = frozenset(name for name in pressed if name not in DIRECTIONS)
        if fire:
            self._pressed_at = step
            self._fire = fire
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

        def next_of(seen: _Seen, new: bool = False) -> Track | None:
            best: tuple[float, Track] | None = None
            for t in small:
                if t.id in taken or away(t) < seen.away + AWAY:
                    continue
                if t.id != seen.track and t.id in seen.before:
                    continue  # in sight already when the shot showed: not it (T-1205)
                cx, cy = t.centre
                dx, dy = cx - seen.at[0], cy - seen.at[1]
                if new and not own(seen.fire, direction_of(dx, dy), seen.size):
                    continue
                flown = math.hypot(dx, dy)
                # It must have flown itself (T-1207): a thing standing still is further off
                # too when the player, or its box, moves away from it.
                if AWAY <= flown <= FLIGHT and (best is None or flown < best[0]):
                    best = (flown, t)
            if best is None:
                return None
            taken.add(best[1].id)
            return best[1]

        flying: list[_Seen] = []
        for seen in self._flying:  # the shots in flight first: they are further out
            t = next_of(seen)
            if t is not None:
                flying.append(_Seen(t.centre, away(t), seen.step, t.id, seen.before))
        shot = None
        made: set[int] = set()  # first sightings made shots at this look
        for seen in self._waiting:
            t = next_of(seen, new=True)
            if t is None:
                continue
            cx, cy = t.centre
            shot = Shot(
                direction_of(cx - seen.at[0], cy - seen.at[1]),
                seen.at,
                seen.step,
                size=seen.size,
                flight=math.hypot(cx - seen.at[0], cy - seen.at[1]),
                fire=seen.fire,
            )
            flying.append(_Seen(t.centre, away(t), seen.step, t.id, seen.before))
            made.add(seen.track)
        fired = self._pressed_at is not None and 0 <= step - self._pressed_at <= SOON
        self._waiting = [
            _Seen(t.centre, away(t), step, t.id, in_sight, (t.width, t.height), self._fire)
            for t in small
            if fired and t.id not in taken and t.id not in self._in_sight and _gap(me, t) <= REACH
        ]
        self._flying = flying
        self._shots = frozenset(taken)
        self._fired = frozenset(made)
        self._in_sight = in_sight
        return shot


__all__ = [
    "AIM_FOR",
    "AWAY",
    "FLIGHT",
    "REACH",
    "SHOT_AREA",
    "SOON",
    "WAYS",
    "Shot",
    "ShotFinder",
    "direction_of",
]
