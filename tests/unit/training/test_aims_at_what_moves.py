"""T-1242: what is moving now is aimed at first.

The nearest thing on a firing line that moved between each of its last three
sightings, and is no speck, is the target, whatever its kind. A kind that hurts or
ever cost a life is one only where no such thing is on a line.
"""

from __future__ import annotations

import numpy as np
import pytest

from retro_ai_lab.observation.sprites import SpriteTag
from retro_ai_lab.training.shooting import FireAnswers, Fired, FiringLines
from retro_ai_lab.training.vision import AIM_LEAST, LEVEL, MOVING_LOOKS, PART_REACH, ScreenWatch
from tests.unit.training.test_firing_seats import STEP, a_hunted_watch, lines, met_safely, shoots
from tests.unit.training.test_shots_are_mine import FIRE, NOTHING, fire
from tests.unit.training.test_vision import COIN, DARK, GOLD, HERO, WALKER, screen, sprite
from tests.unit.training.test_vision_threats import HERO_AT, cost_a_life
from tests.unit.training.test_vision_what_cost_a_life import a_watch

HERO_MIDDLE = (HERO_AT + 6, 108)  # of the hero drawn at (HERO_AT, 100)
Thing = tuple[int, int, np.ndarray]


def at(dx: int, dy: int, what: np.ndarray = WALKER) -> Thing:
    """``what``, drawn with its middle this far from the hero's."""
    h, w = what.shape[:2]
    return (HERO_MIDDLE[0] + dx - w // 2, HERO_MIDDLE[1] + dy - h // 2, what)


def block(width: int, height: int) -> np.ndarray:
    """A thing seen at exactly this size."""
    a = np.zeros((height, width, 3), np.uint8)
    a[:] = DARK
    return a


def look(watch: ScreenWatch, *things: Thing) -> int:
    """One look at the hero and these; the line of the target (0: none)."""
    watch.look(screen([(HERO_AT, 100, HERO), *things]), step=STEP)
    assert watch.me is not None
    return dict(watch.parts())["screen:line"]


def a_new_watch(*directions: int) -> ScreenWatch:
    """No life was ever lost to anything; the hero's shots have these lines."""
    watch = a_watch()
    watch.lines = lines(*directions)
    return watch


def test_a_thing_that_keeps_moving_is_aimed_at_though_no_life_was_ever_lost() -> None:
    watch = a_new_watch(0)
    seen = [look(watch, at(100 - 6 * i, 0)) for i in range(5)]
    assert watch.costly() == frozenset()
    assert seen == [0, 0, 1, 1, 1]  # from the third sighting on
    assert MOVING_LOOKS == 3


def test_it_is_told_whether_the_last_shot_went_its_way() -> None:
    watch = a_new_watch(0, 2)
    shoots(watch, 0, STEP - 5)
    for i in range(3):
        look(watch, at(100 - 6 * i, 0))
    assert dict(watch.parts())["screen:aim"] == 2
    shoots(watch, 2, STEP - 5)
    look(watch, at(82, 0))
    assert dict(watch.parts())["screen:aim"] == 1


def test_one_that_stops_is_none_any_more() -> None:
    watch = a_new_watch(0)
    for i in range(4):
        look(watch, at(100 - 6 * i, 0))
    # It moved between the last sighting but one and the one before: that is once.
    assert [look(watch, at(82, 0)) for _ in range(3)] == [0, 0, 0]
    # Moving on, it is one again after two moves running.
    assert [look(watch, at(76 - 6 * i, 0)) for i in range(3)] == [0, 1, 1]


def test_what_only_ever_stood_there_is_none() -> None:
    watch = a_new_watch(0)
    assert [look(watch, at(60, 0)) for _ in range(6)] == [0] * 6


@pytest.mark.parametrize(
    ("width", "height", "line"),
    [
        (AIM_LEAST, AIM_LEAST, 1),
        (AIM_LEAST - 1, 14, 0),
        (14, AIM_LEAST - 1, 0),
    ],
)
def test_a_speck_is_none(width: int, height: int, line: int) -> None:
    watch = a_new_watch(0)
    thing = block(width, height)
    seen = [look(watch, at(100 - 6 * i, 0, thing)) for i in range(5)]
    assert any(t.moves and (t.width, t.height) == (width, height) for t in watch.tracker.tracks())
    assert seen[-1] == line
    assert AIM_LEAST == 6


def test_what_moves_is_taken_before_a_nearer_one_that_stands_still() -> None:
    watch = a_hunted_watch(0, 2)
    # A walker stands close above; the coin, that never cost anything, comes from the right.
    big_coin = sprite(GOLD, 12, 12)
    seen = [look(watch, at(0, -40), at(110 - 6 * i, 0, big_coin)) for i in range(5)]
    assert seen == [3, 3, 1, 1, 1]
    # Once the coin is on no line, the walker standing there is the target again.
    assert look(watch, at(0, -40), at(80, -30, big_coin)) == 3


def test_of_two_that_move_the_nearer() -> None:
    watch = a_new_watch(0, 2)
    for i in range(4):
        line = look(watch, at(100 - 6 * i, 0), at(0, -90 + 6 * i))
    assert line == 3  # 72 up against 82 across


def test_one_that_stands_still_of_a_kind_that_cost_a_life_is_still_aimed_at() -> None:
    watch = a_hunted_watch(0)
    met_safely(watch)
    assert [r.tag for r in watch.roles()] == [SpriteTag.OTHER]
    assert [look(watch, at(60, 0)) for _ in range(4)] == [1] * 4


def test_a_speck_of_a_kind_that_cost_a_life_is_too() -> None:
    watch = a_watch()
    small = block(4, 4)
    watch.look(screen([(HERO_AT, 100, HERO), (120, 106, small)]))
    for _ in range(2):
        watch.look(screen([(109, 100, HERO), (120, 106, small)]))
    watch.look(screen([(109, 100, HERO), (120, 106, small)]), lost=1)
    assert len(watch.costly()) == 1
    for _ in range(4):
        watch.look(screen([(HERO_AT, 100, HERO)]))
    watch.lines = lines(0)
    assert [look(watch, at(90 - 6 * i, 0, small)) for i in range(4)] == [1] * 4


def test_off_every_line_or_out_of_reach_it_is_none() -> None:
    watch = a_new_watch(0)
    seen = [look(watch, at(100 - 6 * i, LEVEL + 12)) for i in range(5)]
    assert seen == [0] * 5
    watch = a_new_watch(0)
    seen = [look(watch, at(PART_REACH + 30 - 6 * i, 0)) for i in range(8)]
    # 158, 152, 146, 140, 134: too far across; 128 is within reach.
    assert seen == [0] * 5 + [1] * 3


def test_the_hero_s_own_shots_are_none() -> None:
    # Two sparks fly, one from the hero to the right and one on no line.
    told = FireAnswers()
    for _ in range(2):
        told.told(("right",), {"b": (Fired(0, (8, 8), 4.0),)})
    for pressed, line in ((FIRE, 0), (NOTHING, 1)):
        watch = a_watch()
        watch.lines = FiringLines(told)
        leaving, _ = fire(watch, pressed)
        assert watch.shots.shots(leaving) is (pressed == FIRE)
        assert dict(watch.parts())["screen:line"] == line


def test_the_other_parts_are_as_they_were() -> None:
    watch = a_watch()
    cost_a_life(watch)
    for lined in (False, True):
        if lined:
            watch.lines = lines(0)
        for i in range(3):
            watch.look(screen([(HERO_AT, 100, HERO), at(90 - 6 * i, 0, COIN)]), step=STEP)
        parts = dict(watch.parts())
        assert parts["screen:mover dx"] == 2
        assert "screen:hurts dx" not in parts  # a coin that moves is not found to hurt
        watch.look(screen([(HERO_AT, 100, HERO)]), step=STEP)
