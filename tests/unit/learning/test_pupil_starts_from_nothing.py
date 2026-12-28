"""The learner of lessons starts from nothing, not from chance (T-1274)."""

from __future__ import annotations

from random import Random

import numpy as np
import pytest

from retro_ai_lab.core import Button
from retro_ai_lab.learning.actions import ActionSpace
from retro_ai_lab.learning.places import SIZE
from retro_ai_lab.learning.pupil import Pupil

INPUTS = 6


def space(*names: str) -> ActionSpace:
    return ActionSpace.from_buttons([Button(n, n.title()) for n in names or ("left", "right")])


def view(*places: int, inputs: int = INPUTS) -> np.ndarray:
    row = np.zeros(inputs, np.float32)
    row[list(places)] = 1.0
    return row


def taught(seed: int) -> Pupil:
    """Has had 180 lessons, in which the move numbered as the place seen comes to 2 more."""
    p = Pupil(space(), inputs=INPUTS, seed=seed)
    dice = Random(0)
    for _ in range(180):
        place = dice.randrange(3)
        p.told(view(place), {m: 2.0 * (m == place) + dice.gauss(1, 0.5) for m in range(3)}, 0)
    p.study()
    return p


@pytest.mark.parametrize("inputs", [INPUTS, SIZE])
def test_with_no_lessons_it_says_nothing_of_any_move(inputs: int) -> None:
    p = Pupil(space(), inputs=inputs, seed=3)
    assert set(p.values(view(0, 4, inputs=inputs))) == {0.0}


def test_what_no_lesson_has_shown_changes_nothing() -> None:
    p = taught(1)
    for place in range(3):
        assert p.values(view(place, 5)) == pytest.approx(p.values(view(place)))


def test_every_start_learns_the_lessons_as_well() -> None:
    p = taught(1)
    for seed in (73, 1, 2, 3):  # 73: the start that went wrong
        p._dice = np.random.default_rng(seed)
        grown = p.on(space("up", "left", "right"))
        for place in range(3):
            values = grown.values(view(place))[:3]
            others = [v for move, v in enumerate(values) if move != place]
            assert values[place] - max(others) > 1.0  # 2 more is what the lessons say
