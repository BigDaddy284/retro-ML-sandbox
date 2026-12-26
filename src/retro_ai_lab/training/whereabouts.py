"""Where on the screen is the player? The game is asked during play (T-1240).

The AI finds itself once, where the goes start (T-973), and goes by the colours it saw
itself in there (T-987). What turns up later may wear the same: on Boss's PC a room with
no enemy in it gave Smash T.V.'s player a green its enemies are drawn in, and the AI's box
lay on them in four looks of five.

A game played from a save plays the same every time, so it can be asked at any moment:
the same ``HOLD`` frames are played with nothing held, with one way held and with the
opposite way. What is on the last screen of one play and on neither of the others is the
player, where that way took it; a crowd that passes by is on all three. The piece found
in each of the two plays must lie further the way held, by ``MOVED`` pixels or more, no
more than ``OFF`` to the side, and be about as big; of several the biggest, if it is
twice as big as the next. Where more than ``MUCH`` of the screen differs (it slid along)
or no such pieces are found (a wall), the moment tells nothing.

:class:`Whereabouts` keeps the last ``KEPT`` moments that told something, each two
pictures with the player's place in them. Once ``ENOUGH`` are there the colours the AI
goes by are looked for on them, with no word of where. Where they lie on the player on
fewer than ``SURE`` of the pictures, new ones are learned from the pictures
(:meth:`ColourSignature.learn`, which drops a colour found mostly elsewhere, the best of
three ideas of "mostly", ``OWN``), and taken
if they lie on it on that many, and on ``BETTER`` of them more than the old.
"""

from __future__ import annotations

import contextlib
from collections import deque
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from retro_ai_lab.core import ConfigurationError, EmulatorError, Frame
from retro_ai_lab.learning.actions import ActionSpace
from retro_ai_lab.observation.objects import DEFAULT_MAX_SIZE, ScreenObject, pieces
from retro_ai_lab.observation.screen import to_array
from retro_ai_lab.observation.signature import Box, ColourSignature, Sample
from retro_ai_lab.services.connection import ConnectionService

HOLD = 16  # frames a way is held for
MOVED = 4  # pixels further the way held one play's player is than the other's, at least
OFF = 4  # pixels to the side of that, at most
MUCH = 1 / 10  # share of the screen that may differ between two plays
ENOUGH = 6  # moments that told something before the colours are judged
KEPT = 12  # moments kept, the latest
SLACK = 4  # pixels off the player's box its colours' middle may be found
SURE = 3 / 4  # share of the pictures on which colours must lie on the player
BETTER = 1 / 4  # share of them by which new colours must beat the old
# How much of a colour must be the player's own to be learned: each is tried. Where few of
# the pictures show the crowd, half lets through what the crowd wears.
OWN = (0.5, 0.75, 0.9)

Pair = tuple[str, str]  # two opposite ways, the one towards the screen's start first
Answer = tuple[Sample, Sample] | tuple[()]  # nothing where the moment tells nothing

PAIRS: tuple[Pair, ...] = (("left", "right"), ("up", "down"))


def opposites(space: ActionSpace) -> tuple[Pair, ...]:
    """The opposite ways that the moves hold both of."""
    held = {name for action in space for name in action.buttons}
    return tuple(pair for pair in PAIRS if held.issuperset(pair))


def _box(o: ScreenObject) -> Box:
    return (o.x, o.y, o.width, o.height)


def _differ(a: Frame, b: Frame) -> NDArray[np.bool_] | None:
    """Where two screens differ; None where too much does, or their shapes do."""
    if (a.width, a.height, a.channels) != (b.width, b.height, b.channels):
        return None
    where: NDArray[np.bool_] = np.any(to_array(a) != to_array(b), axis=2)
    return None if np.count_nonzero(where) > MUCH * where.size else where


def _alike(a: int, b: int) -> bool:
    return 2 * min(a, b) >= max(a, b)


def located(still: Frame, first: Frame, second: Frame, pair: Pair) -> tuple[Box, Box] | None:
    """Where the player is on ``first`` and on ``second``, the last screens of the plays
    with each way of ``pair`` held; ``still`` is that with nothing held. None where they
    do not tell."""
    a, b, c = _differ(first, still), _differ(second, still), _differ(first, second)
    if a is None or b is None or c is None:
        return None
    across = pair == PAIRS[0]
    found: list[tuple[int, Box, Box]] = []
    others = pieces(b & c)
    for p in pieces(a & c):
        for q in others:
            dx, dy = q.centre[0] - p.centre[0], q.centre[1] - p.centre[1]
            on, off = (dx, dy) if across else (dy, dx)
            if on < MOVED or abs(off) > OFF:
                continue
            if max(p.width, p.height, q.width, q.height) > DEFAULT_MAX_SIZE:
                continue
            if _alike(p.width, q.width) and _alike(p.height, q.height):
                found.append((min(p.pixels, q.pixels), _box(p), _box(q)))
    found.sort(reverse=True)
    if not found or (len(found) > 1 and found[0][0] < 2 * found[1][0]):
        return None
    return found[0][1], found[0][2]


def whereabouts(connection: ConnectionService, slot: str, pair: Pair) -> Answer | None:
    """Ask the game, from the save in ``slot``, where the player is, by holding each way
    of ``pair`` (see the module): the two pictures and its place in each, or nothing. The
    pad is let go and the game put back to the save. None if the link dropped."""
    if not slot or not isinstance(slot, str):
        raise ConfigurationError("The question needs the name of the save to start from.")
    if pair not in PAIRS:
        raise ConfigurationError("The question is about left and right, or up and down.")
    try:
        known = {b.name: b for b in connection.call(lambda a: a.buttons())}
        if not known.keys() >= set(pair):
            raise ConfigurationError("These controls lack one of the two ways.")
        screens: list[Frame] = []
        for held in ((), (known[pair[0]],), (known[pair[1]],)):
            connection.call(lambda a: a.load_state(slot))
            frame = connection.call(
                lambda a, held=held: a.step(HOLD, pressed=held, screenshot=True)  # type: ignore[misc]
            ).frame
            if frame is not None:
                screens.append(frame)
        connection.call(lambda a: a.load_state(slot))
    except EmulatorError:
        return None
    finally:
        with contextlib.suppress(EmulatorError):
            connection.call(lambda a: a.set_input(()))
    if len(screens) < 3:
        return ()
    still, first, second = screens
    places = located(still, first, second, pair)
    return () if places is None else ((first, places[0]), (second, places[1]))


def _on(sign: ColourSignature, frame: Frame, box: Box) -> bool:
    """Whether the colours, looked for on the whole screen, are found on the player."""
    seen = sign.find(frame)
    if seen is None:
        return False
    mx, my = seen[0] + seen[2] // 2, seen[1] + seen[3] // 2
    x, y, w, h = box
    return x - SLACK <= mx < x + w + SLACK and y - SLACK <= my < y + h + SLACK


def _middle(values: list[int]) -> int:
    return sorted(values)[len(values) // 2]


def _learnt(samples: list[Sample], own: float) -> ColourSignature | None:
    """The colours that tell the player apart on these pictures, and how its body lies
    round them; None where none do. ``own``: see ``OWN``."""
    sign = ColourSignature.learn(samples, mostly=own)
    if sign is None:
        return None
    lies: list[Box] = []
    for frame, box in samples:
        if _on(sign, frame, box) and (seen := sign.find(frame)) is not None:
            mx, my = seen[0] + seen[2] // 2, seen[1] + seen[3] // 2
            lies.append((box[0] - mx, box[1] - my, box[2], box[3]))
    if not lies:
        return None
    x, y, w, h = (_middle([lie[i] for lie in lies]) for i in range(4))
    return replace(sign, body=(x, y, w, h))


class Whereabouts:
    """What a game answered about where the player is: the pictures, and its place."""

    def __init__(self) -> None:
        self._moments: deque[tuple[Sample, Sample]] = deque(maxlen=KEPT)
        self._asked = 0
        self._judged = True  # nothing was told since the colours were last judged

    def next_pair(self, space: ActionSpace) -> Pair | None:
        """The ways to ask with next, each pair the moves hold in turn; None for none."""
        pairs = opposites(space)
        return pairs[self._asked % len(pairs)] if pairs else None

    def told(self, answer: Answer) -> None:
        self._asked += 1
        if answer:
            self._moments.append(answer)
            self._judged = False

    @property
    def pictures(self) -> int:
        return 2 * len(self._moments)

    @property
    def enough(self) -> bool:
        return len(self._moments) >= ENOUGH

    def right(self, sign: ColourSignature) -> int:
        """On how many of the pictures these colours are found on the player."""
        return sum(_on(sign, *sample) for moment in self._moments for sample in moment)

    def better(self, known: ColourSignature) -> ColourSignature | None:
        """New looks to go by where ``known`` too often lies elsewhere than on the player
        and they do not; None to keep what it has. Judged once for each new answer."""
        if self._judged or not self.enough:
            return None
        self._judged = True
        had = self.right(known)
        if had >= SURE * self.pictures:
            return None
        samples = [sample for moment in self._moments for sample in moment]
        learnt = [sign for own in OWN if (sign := _learnt(samples, own)) is not None]
        if not learnt:
            return None
        new = max(learnt, key=self.right)  # of equals the one with the most colours
        now = self.right(new)
        good = now >= SURE * self.pictures and now >= had + BETTER * self.pictures
        return new if good else None


__all__ = [
    "BETTER",
    "ENOUGH",
    "HOLD",
    "KEPT",
    "MOVED",
    "MUCH",
    "OFF",
    "OWN",
    "PAIRS",
    "SLACK",
    "SURE",
    "Answer",
    "Pair",
    "Whereabouts",
    "located",
    "opposites",
    "whereabouts",
]
