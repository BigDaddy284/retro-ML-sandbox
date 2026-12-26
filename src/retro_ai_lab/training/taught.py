"""Lessons in a go: when one is asked, and when what they taught chooses (T-1246).

The go (:class:`~retro_ai_lab.training.episode.EpisodeRunner`) plays the tries and
the moves. This says when: a choice is due every ``KEEP`` steps, on the step after a
look, from the exact view of what was just seen; at every second choice a lesson is
asked first. Where the learner of lessons is trusted
(:attr:`~retro_ai_lab.learning.pupil.Pupil.trusted`) its choice is held until the next.

Lessons cost the game's time: one of 9 moves takes about as long as six steps of play
on a real emulator. Once there are ``PLENTY`` of them they are asked four times as
seldom, and go on for the learner to be tested by.

All of it only where the score pays for every rise (T-1089, T-1226), since that is all
a lesson looks at besides the lives: where there is ground to get along, the best
moves for the score of the next seconds are not the best moves.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from random import Random

import numpy as np
from numpy.typing import NDArray

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.learning.places import Places
from retro_ai_lab.learning.pupil import Pupil
from retro_ai_lab.training.lessons import MOVES_A_LESSON, moves_to_try
from retro_ai_lab.training.vision import ScreenWatch
from retro_ai_lab.understanding.knowledge import Variable

KEEP = 4  # steps between two choices: a move chosen is held for so long
AT = 1  # ... on the step after a look (the go looks at every second step)
LESSON_EVERY = 2  # choices between two lessons
LATER_EVERY = 8  # ... once there are PLENTY
PLENTY = 3000


class Taught:
    def __init__(
        self,
        pupil: Pupil,
        score: Callable[[], Variable | None],
        *,
        learns: bool = True,
        seed: int | None = None,
    ) -> None:
        """``score`` gives the value every rise of which pays, None while there is none.
        Without ``learns`` no lessons are asked: a race, where it only plays."""
        if not isinstance(pupil, Pupil):
            raise ConfigurationError("pupil must be a Pupil.")
        if not callable(score):
            raise ConfigurationError("score must give the value that pays when called.")
        self._pupil = pupil
        self._score = score
        self._learns = learns
        self.dice = Random(seed)  # what a lesson tries, and the moves that follow
        self._places = Places()
        self.begin_go()

    @property
    def pupil(self) -> Pupil:
        return self._pupil

    @property
    def move(self) -> int | None:
        """The move it holds now; None where the brain chooses."""
        return self._move

    @property
    def score(self) -> Variable | None:
        return self._score()

    @property
    def lessons(self) -> int:
        """Lessons had in this go."""
        return self._lessons

    def begin_go(self) -> None:
        self._lessons = 0
        self._choices = 0
        self.put_back()

    def put_back(self) -> None:
        """The game is somewhere else than a step ago: no speed is told across that."""
        self._places.reset()
        self._row: NDArray[np.float32] | None = None
        self._move: int | None = None

    def let_go(self) -> None:
        """Another way is being played: what was held is over."""
        self._move = None

    def is_due(self, step: int) -> bool:
        return step % KEEP == AT

    def look(self, step: int, watch: ScreenWatch) -> bool:
        """A choice is due: take in what was last seen. Whether a lesson is due too."""
        width = watch.screen_width
        self._move = self._row = None
        if width is not None:
            self._row = self._places.row(step, watch.me, watch.things(), width)
        if self._row is None or self.score is None:
            return False
        every = LATER_EVERY if self._pupil.lessons >= PLENTY else LESSON_EVERY
        self._choices += 1
        return self._learns and self._choices % every == 0

    def to_try(self, brain: int) -> tuple[int, ...]:
        """The moves the lesson tries, the brain's own among them."""
        moves = moves_to_try(self._pupil.space, self.dice, MOVES_A_LESSON)
        return moves if brain in moves else (*moves[:-1], brain)

    def told(self, worth: Mapping[int, float], brain: int) -> None:
        """What the lesson at this look came to."""
        assert self._row is not None
        self._pupil.told(self._row, worth, brain)
        self._lessons += 1

    def choose(self) -> None:
        """Take up the move for this look, where the learner is trusted."""
        if self._row is not None and self._pupil.trusted and self.score is not None:
            self._move = self._pupil.choose(self._row)

    def end_go(self) -> None:
        """What the go taught is learned now."""
        if self._learns:
            self._pupil.study()


__all__ = ["AT", "KEEP", "LATER_EVERY", "LESSON_EVERY", "PLENTY", "Taught"]
