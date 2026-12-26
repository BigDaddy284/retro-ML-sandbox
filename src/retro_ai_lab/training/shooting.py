"""What does the fire button send, and which way? The game is asked (T-1212).

Watching play for shots takes other things for them however strict the rules (T-1196,
T-1205, T-1207: on Boss's PC, 23 Dec, Smash T.V.'s crowd made 57 "sorts of shot", and
Bubble Bobble, which fires left and right, was given all 8 ways). A game played from a
save plays the same every time, so it can be asked instead: the same moment is played
twice, the pad the same but for one button, and what is on the screen in one and not in
the other is that button's doing. A crowd passing by is in both, and cancels.

From a saved moment, each play lets the pad go for ``LEAD`` frames (a button held when
the save was made must be let go to be pressed), then holds a direction or two for
``LOOK`` frames, without the button or with it, and every frame is looked at: a shot may
flicker, showing on some frames only. Where the two screens differ, the pieces that
touch the player in either play are the player's own (its arm out, its place where the
button makes it run or jump). A shot is a small piece that

* first shows within ``REACH`` pixels of the player,
* is seen on ``SIGHTINGS`` frames or more, going on the way it went (``STRAY``), at most
  ``BLINK`` frames apart, and
* gets ``FLOWN`` pixels from where it first showed, at ``SPEED`` pixels a frame or more,
  and ``CLEAR`` pixels further from the player than it was then. Part of a player that
  jumps is seen to fly too where the box is round its colours alone, but stays by it.

One that flies back against the way held is left out (T-1234): as the player runs, the
background goes by that way, and a coin that a jump takes is on the screen of one play
only. A button that fires one way whatever is held shows it with the other ways held.

Where a good part of the screen differs (``MUCH``: the button moved the camera, or
opened a menu) or the player is lost from sight, nothing can be read off it.

:class:`FireAnswers` counts a game's answers (T-1213): a way a shot flew in ``TOLD``
askings, each from a moment of its own, is a way the player can fire. :class:`FiringLines`
is what the watch reads: those ways, and which one the player last fired (T-1214).

In some games one button fires the way held and another goes on firing the way the first
last did, so that the player can walk one way and shoot another (T-1239). Its answers
show it: its shots go elsewhere than held where the other's go along
(:attr:`FireAnswers.keeps`).
"""

from __future__ import annotations

import contextlib
import math
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from retro_ai_lab.core import Button, ConfigurationError, EmulatorError, Frame, StepResult
from retro_ai_lab.emulator.base import EmulatorAdapter
from retro_ai_lab.learning.actions import DIRECTIONS, ActionSpace
from retro_ai_lab.observation.objects import ScreenObject, pieces
from retro_ai_lab.observation.screen import to_array
from retro_ai_lab.services.connection import ConnectionService
from retro_ai_lab.training.shots import AIM_FOR, REACH, direction_of

if TYPE_CHECKING:
    from retro_ai_lab.training.vision import ScreenWatch

LEAD = 4  # frames with nothing held before the press
LOOK = 30  # frames looked at after it (Smash T.V.'s shot showed 12 frames after)
SIDE = 16  # pixels a shot covers at most, each way: 8 by 10 and 5 by 1 were seen
SIGHTINGS = 4  # frames a shot is seen on, at least
BLINK = 3  # frames between two sightings, at most
FAST = 12  # pixels a frame a shot flies at most
STRAY = 3  # pixels off the way it was going its next sighting may be
SPEED = 1.5  # pixels a frame a shot flies at least (3 and 4 were seen)
FLOWN = 24  # pixels it must get from where it first showed
CLEAR = 12  # pixels further from the player's box than where it first showed
EDGE = 2  # pixels round the player's box that are still the player
MUCH = 1 / 10  # share of the screen that may differ
TOLD = 2  # askings that saw a shot fly one way before the player is taken to fire so
ENOUGH = 3  # askings that could be read about each way held
SURE = 10  # askings read about a way held whose own shot stays unseen, in a game that fires
MOST = 60  # askings in all
SPARE = 2  # pixels a side by which a shot may be seen bigger than when it was asked about

Box = tuple[int, int, int, int]  # x, y, width, height
Way = tuple[str, ...]  # the directions held together, up or down first

# The ways asked about, in turn.
WAYS_HELD: tuple[Way, ...] = (
    ("right",),
    ("left",),
    ("up",),
    ("down",),
    ("up", "right"),
    ("up", "left"),
    ("down", "right"),
    ("down", "left"),
)
# The direction, 0 to 7, that each of them points.
POINTS: dict[Way, int] = {
    way: direction_of(
        ("right" in way) - ("left" in way),
        ("down" in way) - ("up" in way),
    )
    for way in WAYS_HELD
}


@dataclass(frozen=True)
class Fired:
    """A shot the button sent: the way it flew (0 to 7 as :func:`direction_of`), the
    biggest it was seen, and how many pixels a frame it flew."""

    direction: int
    size: tuple[int, int]
    speed: float


@dataclass
class _Path:
    """A piece followed from frame to frame: where its middle was and when, the biggest
    it was, and how far off the player it was at first and at last."""

    seen: list[tuple[int, int, int]]  # frame, x, y
    size: tuple[int, int]
    first_gap: int
    gap: int

    def off(self, frame: int, x: int, y: int) -> float | None:
        """How far a piece is from where this one would be by now; None if it cannot
        be the same."""
        at, px, py = self.seen[-1]
        gone = frame - at
        if not 0 < gone <= BLINK:
            return None
        if len(self.seen) == 1:
            flown = math.hypot(x - px, y - py)
            return flown if 0 < flown <= FAST * gone else None
        was, wx, wy = self.seen[-2]
        vx, vy = (px - wx) / (at - was), (py - wy) / (at - was)
        off = math.hypot(px + vx * gone - x, py + vy * gone - y)
        return off if off <= STRAY else None

    def shot(self) -> Fired | None:
        """The shot this was, if it flew as one."""
        (first, fx, fy), (last, lx, ly) = self.seen[0], self.seen[-1]
        flown = math.hypot(lx - fx, ly - fy)
        if len(self.seen) < SIGHTINGS or flown < FLOWN or flown < SPEED * (last - first):
            return None
        if self.gap - self.first_gap < CLEAR:
            return None
        return Fired(direction_of(lx - fx, ly - fy), self.size, flown / (last - first))


def _gap(o: ScreenObject, box: Box) -> int:
    """Pixels between a piece and a box: 0 where they meet, less where they overlap."""
    x, y, w, h = box
    return max(o.x - (x + w), x - (o.x + o.width), o.y - (y + h), y - (o.y + o.height))


def _differ(a: Frame, b: Frame) -> NDArray[np.bool_] | None:
    """Where two screens differ; None where they are not the same shape."""
    if (a.width, a.height, a.channels) != (b.width, b.height, b.channels):
        return None
    differ: NDArray[np.bool_] = np.any(to_array(a) != to_array(b), axis=2)
    return differ


def shots_between(
    without: Sequence[tuple[Frame, Box | None]], pressed: Sequence[tuple[Frame, Box | None]]
) -> tuple[Fired, ...] | None:
    """The shots in ``pressed`` and not in ``without``: two plays of the same moment, a
    screen a frame, each with the player's box. None where nothing can be read: the
    player was not seen at the start, or a good part of the screen differs."""
    if len(without) != len(pressed):
        raise ConfigurationError("The two plays must be as long as each other.")
    paths: list[_Path] = []
    mine: tuple[Box, Box] | None = None  # where the player was last seen in each play
    for at, ((plain, me), (now, my)) in enumerate(zip(without, pressed, strict=True)):
        me, my = me or (mine and mine[0]), my or (mine and mine[1])
        if me is None or my is None:
            return None
        mine = (me, my)
        where = _differ(plain, now)
        if where is None or np.count_nonzero(where) > MUCH * where.size:
            return None
        if not where.any():
            continue
        small = [
            o
            for o in pieces(where)
            if o.width <= SIDE and o.height <= SIDE and min(_gap(o, b) for b in mine) >= EDGE
        ]
        # The nearest to where each was going first: of two shots in a row, each its own.
        fits = sorted(
            (off, i, j)
            for i, path in enumerate(paths)
            for j, o in enumerate(small)
            if (off := path.off(at, *o.centre)) is not None
        )
        went: set[int] = set()
        used: set[int] = set()
        for _, i, j in fits:
            if i in went or j in used:
                continue
            went.add(i)
            used.add(j)
            o = small[j]
            paths[i].seen.append((at, *o.centre))
            w, h = paths[i].size
            paths[i].size = (max(w, o.width), max(h, o.height))
            paths[i].gap = min(_gap(o, b) for b in mine)
        for j, o in enumerate(small):
            if j not in used and _gap(o, mine[1]) <= REACH:
                gap = min(_gap(o, b) for b in mine)
                paths.append(_Path([(at, *o.centre)], (o.width, o.height), gap, gap))
    return tuple(shot for path in paths if (shot := path.shot()) is not None)


def _back(way: Way, direction: int) -> bool:
    """Whether a shot that way flies back against the directions held (T-1234)."""
    turned = abs(direction - POINTS[way])
    return min(turned, 8 - turned) > 2


def fired(
    connection: ConnectionService,
    slot: str,
    buttons: Sequence[str],
    toward: Sequence[str],
    *,
    watch: Callable[[], ScreenWatch],
) -> dict[str, tuple[Fired, ...]] | None:
    """Ask the game, from the save in ``slot``, what each of ``buttons`` sends while the
    directions ``toward`` are held (see the module). ``watch`` makes a fresh watch for
    each play (a :meth:`ScreenWatch.trial`). Says for each button the shots seen, none
    for a button that sends none; a button whose play could not be read is left out.
    The pad is let go and the game put back to the save. None if the link dropped."""
    if not slot or not isinstance(slot, str):
        raise ConfigurationError("The question needs the name of the save to start from.")
    if isinstance(buttons, str) or isinstance(toward, str):
        raise ConfigurationError("Name the buttons one by one.")
    if any(d not in DIRECTIONS for d in toward):
        raise ConfigurationError("What is held toward must be directions.")
    if not buttons or any(b in DIRECTIONS for b in buttons):
        raise ConfigurationError("The question is about one button or more, no direction.")
    try:
        known = {b.name: b for b in connection.call(lambda a: a.buttons())}
        if any(name not in known for name in (*buttons, *toward)):
            raise ConfigurationError("These controls lack one of the buttons.")

        def play(held: Sequence[str]) -> list[tuple[Frame, Box | None]] | None:
            connection.call(lambda a: a.load_state(slot))
            looking = watch()
            down = tuple(known[n] for n in held)
            seen: list[tuple[Frame, Box | None]] = []
            for i, p in enumerate([()] * LEAD + [down] * LOOK):

                def step(a: EmulatorAdapter, p: tuple[Button, ...] = p) -> StepResult:
                    return a.step(1, pressed=p, screenshot=True)

                frame = connection.call(step).frame
                if frame is None:
                    return None
                if i >= LEAD - 1:
                    looking.look(frame)
                    seen.append((frame, looking.me))
            return seen

        way = _way(toward)
        said: dict[str, tuple[Fired, ...]] = {}
        plain = play(toward)
        for button in dict.fromkeys(buttons) if plain is not None else ():
            pressed = play((*toward, button))
            shots = shots_between(plain, pressed) if plain and pressed else None
            if shots is not None:
                said[button] = tuple(s for s in shots if way is None or not _back(way, s.direction))
        connection.call(lambda a: a.load_state(slot))
    except EmulatorError:
        return None
    finally:
        with contextlib.suppress(EmulatorError):
            connection.call(lambda a: a.set_input(()))
    return said


def _way(held: Sequence[str]) -> Way | None:
    """The way of :data:`WAYS_HELD` that these directions are; None for any others."""
    return next((way for way in WAYS_HELD if set(way) == set(held)), None)


def buttons_that_fire(space: ActionSpace) -> tuple[str, ...]:
    """The buttons of the moves that may fire: all that are no direction."""
    return tuple(sorted({n for action in space for n in action.buttons} - set(DIRECTIONS)))


class FireAnswers:
    """What a game answered about its buttons' shots, counted (T-1213)."""

    def __init__(self) -> None:
        self._read = dict.fromkeys(WAYS_HELD, 0)  # askings that could be read, by way held
        self._tried = dict.fromkeys(WAYS_HELD, 0)  # askings, by way held
        self._shown = dict.fromkeys(WAYS_HELD, 0)  # askings that saw a shot, by way held
        # Askings in which a button, with a way held, sent a shot in a direction.
        self._shots: Counter[tuple[str, Way, int]] = Counter()
        # The biggest a button's shot was seen, and its speed when last seen.
        self._looks: dict[tuple[str, int], tuple[tuple[int, int], float]] = {}

    def told(self, held: Sequence[str], said: Mapping[str, Sequence[Fired]]) -> None:
        """One asking, with the directions ``held``: what :func:`fired` said. An asking
        that said nothing of any button could not be read."""
        way = _way(held)
        if way is None:
            raise ConfigurationError("An answer is about one direction held, or two that cross.")
        self._tried[way] += 1
        if not said:
            return
        self._read[way] += 1
        self._shown[way] += any(said.values())
        for button, shots in said.items():
            for direction in {shot.direction for shot in shots}:
                self._shots[button, way, direction] += 1
            for shot in shots:
                (w, h), _ = self._looks.get((button, shot.direction), ((0, 0), 0.0))
                size = (max(w, shot.size[0]), max(h, shot.size[1]))
                self._looks[button, shot.direction] = (size, shot.speed)

    @property
    def any(self) -> bool:
        """Whether any asking saw a shot."""
        return bool(self._shots)

    @property
    def lines(self) -> frozenset[int]:
        """The ways the player can fire: those a shot flew in ``TOLD`` askings."""
        seen: Counter[int] = Counter()
        for (_, _, direction), times in self._shots.items():
            seen[direction] += times
        return frozenset(d for d, times in seen.items() if times >= TOLD)

    def sends(self, button: str, held: Sequence[str]) -> frozenset[int]:
        """The ways, of :attr:`lines`, that ``button`` was seen to fire with ``held``."""
        way = _way(held)
        lines = self.lines
        return frozenset(d for b, w, d in self._shots if b == button and w == way and d in lines)

    @property
    def buttons(self) -> frozenset[str]:
        """The buttons seen to fire along one of :attr:`lines`."""
        lines = self.lines
        return frozenset(button for button, _, d in self._shots if d in lines)

    @property
    def keeps(self) -> frozenset[str]:
        """The buttons that fire the way another last did, whatever is held (T-1239):
        their shots went elsewhere than held more often than along it, in ``TOLD``
        askings or more, with ways held that another button was seen to follow. Not one
        that always fires one way, nor any where no button is left that turns."""
        buttons = self.buttons
        # How much more often each one's shots went elsewhere than along each way held.
        stray: dict[tuple[str, Way], int] = {}
        for button in buttons:
            for way in WAYS_HELD:
                went = {d: self._shots[button, way, d] for d in range(8)}
                along = went.pop(POINTS[way])
                if along or any(went.values()):
                    stray[button, way] = max(went.values()) - along
        out: set[str] = set()
        for button in buttons:
            off = sum(
                max(0, times)
                for (b, way), times in stray.items()
                if b == button and any(stray.get((o, way), 0) < 0 for o in buttons)
            )
            if off >= TOLD and len({d for b, _, d in self._shots if b == button}) > 1:
                out.add(button)
        return frozenset(out) if buttons - out else frozenset()

    def looks(self, button: str, direction: int) -> tuple[tuple[int, int], float] | None:
        """The biggest that ``button``'s shot that way was seen, and how many pixels a
        frame it flew; None where none was seen."""
        return self._looks.get((button, direction))

    @property
    def crosses(self) -> bool:
        """Whether two directions held together fire a diagonal (T-1218): in ``TOLD``
        askings a button sent a shot the way of the same pair held. Not a button that
        sent one that way with one direction held too: such a weapon sprays."""
        return any(
            len(way) == 2
            and direction == POINTS[way]
            and times >= TOLD
            and not any(len(w) == 1 and (button, w, direction) in self._shots for w in WAYS_HELD)
            for (button, way, direction), times in self._shots.items()
        )

    def _drop_back(self) -> None:
        """Forget the shots that flew back against the way held, in a record from before
        they were left out (T-1234)."""
        for button, way, direction in list(self._shots):
            if _back(way, direction):
                del self._shots[button, way, direction]
        for way in WAYS_HELD:
            if not any(held == way for _, held, _ in self._shots):
                self._shown[way] = 0
        for button, direction in list(self._looks):
            if not any((b, d) == (button, direction) for b, _, d in self._shots):
                del self._looks[button, direction]

    def _sure(self, way: Way) -> bool:
        """Whether enough was asked with ``way`` held (T-1217): ``ENOUGH`` askings read
        where a shot is known to fly that way, or the game showed none at all. Else
        ``SURE`` askings that showed a shot, going another way: one that showed none
        (no room for it, something in its way) says nothing of where one would go
        (T-1219)."""
        if POINTS[way] in self.lines or not self.any:
            return self._read[way] >= ENOUGH
        return self._shown[way] >= SURE

    def next_way(self, space: ActionSpace) -> Way | None:
        """The way to ask about next: of those the moves can hold, and in a game that
        fires those they could hold with diagonals too (T-1218), the one read least,
        then asked least, then the first. None once enough was read of each, after
        ``MOST`` askings, or where the moves hold no button to ask about."""
        if sum(self._tried.values()) >= MOST or not buttons_that_fire(space):
            return None
        held = [action.buttons for action in (space.with_diagonals() if self.any else space)]
        open_ = [
            way
            for way in WAYS_HELD
            if not self._sure(way) and any(set(way) <= buttons for buttons in held)
        ]
        return min(open_, key=lambda way: (self._read[way], self._tried[way]), default=None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "back": True,  # those that fly back against the way held left out (T-1234)
            "ways": [
                {
                    "held": list(way),
                    "read": self._read[way],
                    "tried": self._tried[way],
                    "shown": self._shown[way],
                }
                for way in WAYS_HELD
                if self._tried[way]
            ],
            "shots": [
                {
                    "button": button,
                    "held": list(way),
                    "way": direction,
                    "times": times,
                    "size": list(self._looks[button, direction][0]),
                    "speed": self._looks[button, direction][1],
                }
                for (button, way, direction), times in sorted(self._shots.items())
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FireAnswers:
        told = cls()
        unsaid: list[Way] = []  # ways saved before what showed was counted (T-1219)
        try:
            for item in data["ways"]:
                way = _way(item["held"])
                read, tried = item["read"], item["tried"]
                if way is None or not (_whole(read) and _whole(tried) and 0 <= read <= tried):
                    raise ValueError("a way held")
                told._read[way], told._tried[way] = read, tried
                if "shown" not in item:
                    unsaid.append(way)
                    continue
                shown = item["shown"]
                if not (_whole(shown) and 0 <= shown <= read):
                    raise ValueError("what showed with a way held")
                told._shown[way] = shown
            for item in data["shots"]:
                way, button, times = _way(item["held"]), item["button"], item["times"]
                direction, (w, h), speed = item["way"], item["size"], float(item["speed"])
                if (
                    way is None
                    or not isinstance(button, str)
                    or not (_whole(times) and times >= 1)
                    or not (_whole(direction) and 0 <= direction < 8)
                    or not (_whole(w) and _whole(h) and w >= 1 and h >= 1)
                ):
                    raise ValueError("a shot")
                told._shots[button, way, direction] = times
                told._looks[button, direction] = ((w, h), speed)
            for way in unsaid:
                # The least its shots allow: the most often one was seen going one way.
                seen = [times for (_, held, _), times in told._shots.items() if held == way]
                told._shown[way] = min(max(seen, default=0), told._read[way])
            if not data.get("back"):
                told._drop_back()
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigurationError(f"Bad record of what the buttons fire: {exc}") from exc
        return told


class FiringLines:
    """The ways the player can fire, as the game answered, and the way it last fired
    (T-1214)."""

    def __init__(self, answers: FireAnswers | None = None) -> None:
        self._answers = FireAnswers() if answers is None else answers
        self._faces: int | None = None  # the way it points, as far as it is known
        self._last: tuple[int, int] | None = None  # the way it last fired, and the step

    @property
    def lines(self) -> frozenset[int]:
        """The ways the player can fire, 0 to 7: the game's firing lines."""
        return self._answers.lines

    @property
    def shooting(self) -> bool:
        """Whether the game has any firing line."""
        return bool(self.lines)

    def look(self, step: int, pressed: Collection[str], held: Collection[str]) -> None:
        """Another look, at the go's ``step``: ``pressed`` is every button held since
        the last one, ``held`` those of the last step alone. It points the way the
        stick does where the game's answers bear that out, and otherwise the way it
        did; it fired that way if a button that fires was pressed. A button that keeps
        its way (T-1239) fires where the last shot went, also with another held."""
        points = self._points([d for d in DIRECTIONS if d in held])
        if points is not None:
            self._faces = points
        fire = self._answers.buttons & set(pressed)
        if self._faces is not None and fire and not fire & self._answers.keeps:
            self._last = (self._faces, step)

    def _points(self, held: Sequence[str]) -> int | None:
        """The way a shot goes with these directions held: of those the game showed, the
        one nearest to where they point, if any goes even partly that way. A shot that
        went another way went the way the player happened to face. None where two are as
        near: either may be it."""
        x, y = ("right" in held) - ("left" in held), ("up" in held) - ("down" in held)

        def along(way: int) -> float:
            angle = math.radians(45 * way)
            return round(x * math.cos(angle) + y * math.sin(angle), 6)

        turning = self._answers.buttons - self._answers.keeps
        ways = {d for button in turning for d in self._answers.sends(button, held)}
        best = max(map(along, ways), default=0.0)
        nearest = [way for way in ways if along(way) == best]
        return nearest[0] if best > 0 and len(nearest) == 1 else None

    def aim(self, step: int) -> int | None:
        """The way it last fired, while within ``AIM_FOR`` steps of that press; None
        before any this go, after that, or where the way was not known. Where a button
        keeps that way (T-1239) it does not run out: the next shot may still go there."""
        if self._last is None:
            return None
        way, fired_at = self._last
        if step < fired_at or (step - fired_at > AIM_FOR and not self._answers.keeps):
            return None
        return way

    def own(self, buttons: Collection[str], direction: int, size: tuple[int, int]) -> bool:
        """Whether a thing of this size that flew this way after a press of ``buttons``
        may be the player's shot (T-1215): one of them fires that way, and its shot was
        seen as big, give or take ``SPARE`` pixels. One that keeps its way (T-1239) fires
        every way the others do. Before the game has shown any line anything may be."""
        lines = self.lines
        if not lines:
            return True
        if self._answers.keeps & set(buttons):
            buttons = self._answers.buttons | set(buttons)
        seen = [self._answers.looks(b, direction) for b in buttons if direction in lines]
        return any(
            look is not None and all(a <= b + SPARE for a, b in zip(size, look[0], strict=True))
            for look in seen
        )

    def forget_aim(self) -> None:
        """A go's start: where it pointed and what it fired was in another go."""
        self._faces = self._last = None

    def copy(self) -> FiringLines:
        """The same answers, with an aim of its own from here on."""
        other = FiringLines(self._answers)
        other._faces, other._last = self._faces, self._last
        return other


def _whole(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


__all__ = [
    "BLINK",
    "CLEAR",
    "EDGE",
    "ENOUGH",
    "FAST",
    "FLOWN",
    "LEAD",
    "LOOK",
    "MOST",
    "MUCH",
    "SIDE",
    "SIGHTINGS",
    "SPARE",
    "SPEED",
    "STRAY",
    "SURE",
    "TOLD",
    "WAYS_HELD",
    "FireAnswers",
    "Fired",
    "FiringLines",
    "buttons_that_fire",
    "fired",
    "shots_between",
]
