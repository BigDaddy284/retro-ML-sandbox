"""The way out of an emptied room (T-1250).

A game of rooms shuts the player in until a room is done with, and then opens a door.
Nothing in the emptied room pays any more, so nothing the AI has learned tells it to
leave: on Boss's PC (26 Dec) it cleared the first room of a game in nearly every go and
walked round it until the go was given up.

So the way out is looked for off the record. From a save each direction is held for a
while, and then, from where that led, each other one: a second leg that leans on a wall
slides along it and falls through an opening in it. A room has been left when the
picture is another one and stays another: walking about changed at most 0.09 of the
picture's blocks there, a life lost 0.03, the next room 0.83. A try in which the score
rises has found what was missing instead (one enemy left in a corner), and ends the
search too.

Some pictures become others by themselves: a map between two rooms, a cut scene, a
background that moves. The same moment is played with nothing held first, and where that
does it, or pays, or loses a life, nothing can be told by a try and there is none.

A search holds a real emulator up for some seconds, so :class:`WayOut` makes it rare
(T-1251): it is due when the score that pays has not risen for ``WAIT`` steps, and after
one that led to no other room only after twice as long, for the goes that follow too. A
game without rooms is searched a few times and then nearly never. A search that tried
nothing leaves the wait as it is: it came at a bad moment, and cost one leg (T-1253).
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from retro_ai_lab.core import Button, ConfigurationError, EmulatorError, Frame
from retro_ai_lab.learning.actions import DIRECTIONS, ActionSpace
from retro_ai_lab.observation.screen import to_array
from retro_ai_lab.services.connection import ConnectionService
from retro_ai_lab.understanding.knowledge import Variable, decode

BLOCK = 8  # pixels: the side of the blocks two pictures are compared by
OF_A_BLOCK = 0.25  # of a block's pixels, the share that must differ for the block to
ANOTHER = 0.5  # of the blocks, the share that must differ for another picture
CHUNK = 10  # steps a move is held for between two pictures
FIRST = 80  # steps of a first leg: across a screen
SECOND = 60  # ... of a second one
STAYS = 2  # pictures more that must be another one too
WAIT = 60  # of the go's own steps without a rise of the score before a search
MOST_WAIT = 480  # ... after searches that led to no other room
# Looks in a row with the camera not seen to move: 8 seconds of play. A map or a scroll
# between two rooms moves it, and the 20 seconds a screen takes to count as still
# (``STILL_LOOKS``) leave a go little time to get out (T-1252).
CAMERA_QUIET = 60
LEG_SLOT = "way_out_{}"  # where each first leg ended
OPPOSITE = {"up": "down", "down": "up", "left": "right", "right": "left"}


@dataclass(frozen=True, slots=True)
class Search:
    """What a search for the way out came to."""

    moves: tuple[int, ...] = ()  # one a step from the save; none where nothing was found
    room: bool = False  # they lead to another picture
    pays: bool = False  # the score rises on them
    tries: int = 0  # legs played, the first ones and the second
    seconds: float = 0.0
    restless: bool = False  # the game went on by itself with nothing held: no tries
    out_of_time: bool = False


class WayOut:
    """When a go looks for the way out, from go to go."""

    def __init__(self, score: Callable[[], Variable | None]) -> None:
        """``score`` gives the value every rise of which pays, None while there is none."""
        if not callable(score):
            raise ConfigurationError("score must give the value that pays when called.")
        self._score = score
        self._wait = WAIT
        self._first: int | None = None
        self.begin_go()

    @property
    def score(self) -> Variable | None:
        return self._score()

    @property
    def wait(self) -> int:
        """Steps without a rise of the score after which the next search is due."""
        return self._wait

    @property
    def first(self) -> int | None:
        """The move that led out of a room last, to be tried first."""
        return self._first

    def begin_go(self) -> None:
        self._best: int | None = None
        self._since = 0  # the step the score last rose at, or a search was made

    def saw(self, step: int, points: int) -> None:
        """What the score stands at after the go's own step ``step``."""
        if self._best is None or points > self._best:
            if self._best is not None:
                self._since = step
            self._best = points

    def is_due(self, step: int) -> bool:
        return step - self._since >= self._wait and self.score is not None

    def told(self, found: Search, step: int) -> None:
        """What the search made at ``step`` came to."""
        self._since = step
        if found.room:
            self._wait, self._first = WAIT, found.moves[0]
        elif not found.restless:
            self._wait = min(2 * self._wait, MOST_WAIT)


def changed(before: Frame, after: Frame) -> float:
    """The share of the picture's blocks that differ, 0 to 1. Pictures of two sizes are
    wholly different. The edges that fill no whole block are left out."""
    a, b = to_array(before), to_array(after)
    if a.shape != b.shape:
        return 1.0
    differ: NDArray[np.bool_] = (a != b).any(axis=2)
    rows, columns = differ.shape[0] // BLOCK, differ.shape[1] // BLOCK
    if not rows or not columns:
        return float(differ.any())
    blocks = differ[: rows * BLOCK, : columns * BLOCK].reshape(rows, BLOCK, columns, BLOCK)
    return float((blocks.mean(axis=(1, 3)) > OF_A_BLOCK).mean())


def _straight_back(one: frozenset[str], other: frozenset[str]) -> bool:
    return frozenset(OPPOSITE[name] for name in one) == other


@dataclass(frozen=True, slots=True)
class _Leg:
    """What holding one move came to."""

    steps: int  # held for, up to where what was found was first seen
    room: bool = False
    pays: bool = False
    lost: bool = False


class _Tries:
    """The plays of one search: holds a move, a picture every ``CHUNK`` steps."""

    def __init__(
        self,
        connection: ConnectionService,
        space: ActionSpace,
        frames_per_step: int,
        lives: Sequence[Variable],
        score: Variable | None,
        known: Callable[[Frame], bool | None] | None,
    ) -> None:
        self._connection = connection
        self._space = space
        self._frames = frames_per_step * CHUNK
        self._told = (*lives, *(() if score is None else (score,)))  # the score last
        self._score = score is not None
        self._reads = tuple((v.region, v.offset, v.width) for v in self._told)
        self._known = known
        self._buttons = {b.name: b for b in connection.call(lambda a: a.buttons())}
        self.room: Frame | None = None  # the picture of the room to be left

    def _pressed(self, move: int | None) -> tuple[Button, ...]:
        if move is None:
            return ()
        return tuple(self._buttons[name] for name in sorted(self._space[move].buttons))

    def _values(self, raw: Sequence[bytes]) -> list[int]:
        return [decode(data, v.encoding) for data, v in zip(raw, self._told, strict=True)]

    def _another(self, frame: Frame | None) -> bool:
        if self.room is None or frame is None or changed(self.room, frame) < ANOTHER:
            return False
        return self._known is None or not self._known(frame)

    def save(self, slot: str) -> None:
        self._connection.call(lambda a: a.save_state(slot))

    def hold(self, slot: str, move: int | None, steps: int) -> _Leg:
        """Load the save in ``slot`` and hold ``move``. The first picture ever seen is
        the room's."""
        pressed = self._pressed(move)
        self._connection.call(lambda a: a.load_state(slot))
        was = self._values(self._connection.call(lambda a: a.read_many(self._reads)))
        played, since = 0, 0  # since: the steps after which another picture was first seen
        while played < steps or since:
            result = self._connection.call(
                lambda a: a.step(self._frames, pressed=pressed, reads=self._reads, screenshot=True)
            )
            played += CHUNK
            now = self._values(result.reads)
            lives = len(now) - self._score
            if any(n < w for n, w in zip(now[:lives], was[:lives], strict=True)):
                return _Leg(played, lost=True)
            if self._score and now[-1] > was[-1]:
                return _Leg(played, pays=True)
            was = now
            if self.room is None:
                self.room = result.frame
            if not self._another(result.frame):
                since = 0
            elif not since:
                since = played
            elif played >= since + STAYS * CHUNK:
                return _Leg(since, room=True)
        return _Leg(played)


def find_way_out(
    connection: ConnectionService,
    slot: str,
    space: ActionSpace,
    *,
    first: int | None = None,
    frames_per_step: int,
    lives: Sequence[Variable],
    score: Variable | None = None,
    known: Callable[[Frame], bool | None] | None = None,
    seconds: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> Search:
    """Look from the save in ``slot`` for moves that lead to another room, or make the
    score rise, and lose none of the ``lives``.

    ``first`` is the move tried before the others: the one that led out last time.
    ``known`` says of a picture that it is a screen from before play, which is no room.
    No new try is begun once ``seconds`` have gone. The game is left where the last try
    ended: putting it back is the caller's, and so is an emulator error.
    """
    if not lives:
        raise ConfigurationError("A way out is told by the lives too: name them.")
    if not isinstance(frames_per_step, int) or frames_per_step < 1:
        raise ConfigurationError("frames_per_step must be a whole number, 1 or more.")
    ways = {
        move: space[move].buttons
        for move in space.live
        if space[move].buttons and space[move].buttons <= frozenset(DIRECTIONS)
    }
    if not ways:
        return Search()
    began = clock()
    tries = _Tries(connection, space, frames_per_step, lives, score, known)
    count = 0

    def done(leg: _Leg, moves: tuple[int, ...]) -> Search:
        return Search(moves, leg.room, leg.pays, count, clock() - began)

    try:
        alone = tries.hold(slot, None, FIRST)
        if alone.lost or alone.pays or alone.room or tries.room is None:
            return Search(seconds=clock() - began, restless=True)
        ended: dict[int, tuple[str, int]] = {}  # first legs to go on from: save, steps
        for move in sorted(ways, key=lambda m: (m != first, m)):
            if seconds is not None and clock() - began >= seconds:
                return Search(tries=count, seconds=clock() - began, out_of_time=True)
            leg = tries.hold(slot, move, FIRST)
            count += 1
            if leg.room or leg.pays:
                return done(leg, (move,) * leg.steps)
            if not leg.lost:
                end = LEG_SLOT.format(len(ended))
                tries.save(end)
                ended[move] = (end, leg.steps)
        for move, (end, steps) in ended.items():
            for then, names in ways.items():
                if then == move or _straight_back(ways[move], names):
                    continue
                if seconds is not None and clock() - began >= seconds:
                    return Search(tries=count, seconds=clock() - began, out_of_time=True)
                leg = tries.hold(end, then, SECOND)
                count += 1
                if leg.room or leg.pays:
                    return done(leg, (move,) * steps + (then,) * leg.steps)
        return Search(tries=count, seconds=clock() - began)
    finally:
        with contextlib.suppress(EmulatorError):
            connection.call(lambda a: a.set_input(()))


__all__ = [
    "ANOTHER",
    "BLOCK",
    "CAMERA_QUIET",
    "CHUNK",
    "FIRST",
    "MOST_WAIT",
    "SECOND",
    "WAIT",
    "Search",
    "WayOut",
    "changed",
    "find_way_out",
]
