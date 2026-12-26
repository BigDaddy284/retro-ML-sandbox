"""Lessons: several moves from the same moment, and what each came to (T-1244).

An AI that learns only from its own play sees what became of the one move it made,
among all else that happened. Which of its moves was the best at that moment is told
only by playing the moment with each of them. From a save each move is held for
``HOLD`` steps and followed by ``AFTER`` moves drawn by chance, the same ones for all;
the moves are then compared by the score's rises, less ``LIFE`` for a life lost.

A move made for a single step tells next to nothing (measured on the free console
shooter, 26 Dec: such a best move was worth 0.10 rises in other tries, one held for 8
steps 0.70). The tries are off the record, as every :func:`~retro_ai_lab.training.trial.play`.
"""

from __future__ import annotations

from collections.abc import Sequence
from random import Random

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.learning.actions import ActionSpace
from retro_ai_lab.services.connection import ConnectionService
from retro_ai_lab.training.trial import play
from retro_ai_lab.understanding.knowledge import Variable

HOLD = 8  # steps each move is held for
AFTER = 16  # moves drawn by chance after it, a step each
LIFE = 3.0  # rises of the score that a life lost takes away
MOVES_A_LESSON = 9  # moves tried in one lesson, at most: each costs a load and 24 steps


def moves_to_try(space: ActionSpace, dice: Random, most: int = MOVES_A_LESSON) -> tuple[int, ...]:
    """Which moves the next lesson tries: all that differ, or ``most`` of them drawn by
    chance, each once."""
    if not isinstance(most, int) or most < 2:
        raise ConfigurationError("A lesson compares a whole number of moves, 2 or more.")
    live = space.live
    return live if len(live) <= most else tuple(dice.sample(live, most))


def lesson(
    connection: ConnectionService,
    slot: str,
    space: ActionSpace,
    *,
    moves: Sequence[int],
    dice: Random,
    frames_per_step: int,
    score: Variable,
    lives: Sequence[Variable],
) -> dict[int, float]:
    """What each of ``moves`` came to from the save in ``slot``: the steps the score
    rose in, less ``LIFE`` where one of the ``lives`` values fell, which ends that try.

    The game is left where the last try ended: putting it back is the caller's, and so
    is an emulator error.
    """
    if not moves:
        raise ConfigurationError("A lesson needs at least one move.")
    after = [dice.choice(space.live) for _ in range(AFTER)]
    worth = {}
    for move in moves:
        out = play(
            connection,
            slot,
            [move] * HOLD + after,
            space,
            frames_per_step=frames_per_step,
            lives=lives,
            score=score,
        )
        worth[move] = out.rises - LIFE * out.lost
    return worth


__all__ = ["AFTER", "HOLD", "LIFE", "MOVES_A_LESSON", "lesson", "moves_to_try"]
