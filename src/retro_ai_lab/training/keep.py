"""Keeping a life by trying something else, on any game (T-1099).

Going back for a way past a life lost (:mod:`retro_ai_lab.training.search`) is
told that a try got past by the screen: the AI must have found itself on it, and
the try must reach ground the life had not been on. That is a platform game's
answer. On a real shooter the AI was never sure which thing on the screen it was,
so no search ever ran, and it lost every life it had in every go.

This search asks the game the one thing every game with a life count answers:
played from the saved moment with other moves, is the life still there? A try
keeps what the AI did up to a step picked by chance and makes other moves from
there on, each held for a short run, to a little past where the life went. The
first try that loses no life is the way. Nothing about any game is read but the
values the AI takes for lives or health, and nothing of the screen.

The tries are drawn from a seed, so the same search from the same moment makes
the same tries.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from random import Random

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.learning.actions import ActionSpace
from retro_ai_lab.services.connection import ConnectionService
from retro_ai_lab.training.trial import play
from retro_ai_lab.understanding.knowledge import Variable

TRIES = 24  # plays a search may make
RUNS = (1, 2, 4, 8)  # steps a move of a try is held for


@dataclass(frozen=True, slots=True)
class Kept:
    """What a search came to."""

    way: tuple[int, ...] | None  # the moves that kept the life, from the saved moment
    tries: int  # plays made
    seconds: float  # time it took
    at: int = 0  # the step of what it did the way's other moves begin at
    out_of_time: bool = False  # it stopped because of the time a search may take
    furthest: int = 0  # steps the try that lasted longest was played for


def _whole(value: object, what: str, least: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise ConfigurationError(f"{what} must be a whole number, {least} or more.")
    return value


def other_moves(
    trace: Sequence[int], at: int, length: int, size: int, rng: Random
) -> tuple[int, ...]:
    """What it did up to step ``at``, then moves picked by chance, each held for a
    run of steps, ``length`` moves in all."""
    moves = list(trace[:at])
    while len(moves) < length:
        move = rng.randrange(size)
        moves.extend([move] * rng.choice(RUNS))
    return tuple(moves[:length])


def keep_life(
    connection: ConnectionService,
    slot: str,
    trace: Sequence[int],
    space: ActionSpace,
    *,
    frames_per_step: int,
    lives: Sequence[Variable],
    carry_on: int,
    seed: int,
    tries: int = TRIES,
    seconds: float | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> Kept:
    """Play other moves from the save in ``slot`` until a try keeps every life value.

    ``trace`` is what the AI did from that save to the step the life went at. A try
    is as long as that and ``carry_on`` steps more: the game may take a while over
    a life, and a try that only puts the loss off a step is no way. The game is left
    where the last try ended: putting it back is the caller's. An emulator error
    comes out as it is.
    """
    if not trace:
        raise ConfigurationError("There is nothing it did to change.")
    if not lives:
        raise ConfigurationError("A search needs a life or health value to watch.")
    _whole(carry_on, "carry_on", 0)
    _whole(tries, "tries", 1)
    if seconds is not None and not seconds > 0:
        raise ConfigurationError("seconds must be above 0 (or None).")
    live = space.live  # the moves that differ (T-1232)
    rng = Random(seed)
    length = len(trace) + carry_on
    began = clock()
    made = furthest = 0
    for _ in range(tries):
        if seconds is not None and made and clock() - began >= seconds:
            return Kept(None, made, clock() - began, out_of_time=True, furthest=furthest)
        at = rng.randrange(len(trace))
        picked = other_moves(trace, at, length, len(live), rng)
        moves = (*trace[:at], *(live[m] for m in picked[at:]))
        seen = play(connection, slot, moves, space, frames_per_step=frames_per_step, lives=lives)
        made += 1
        furthest = max(furthest, seen.steps)
        if not seen.lost:
            return Kept(moves, made, clock() - began, at=at, furthest=furthest)
    return Kept(None, made, clock() - began, furthest=furthest)


__all__ = ["RUNS", "TRIES", "Kept", "keep_life", "other_moves"]
