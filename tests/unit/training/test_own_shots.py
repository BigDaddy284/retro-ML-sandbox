"""T-1215: once the game has shown what its buttons fire, only that is the player's shot.

What passes for a shot is left out of what the AI sees near it (T-1198), so a small
enemy that happens to leave the player's side after a press must not pass for one.
"""

from __future__ import annotations

import pytest

from retro_ai_lab.training.shooting import SPARE, FireAnswers, Fired, FiringLines
from retro_ai_lab.training.shots import Shot, ShotFinder
from tests.unit.training.test_firing_seats import lines
from tests.unit.training.test_shot_sorts import FIRE, ME, NOTHING, thing
from tests.unit.training.test_shots_are_mine import a_spark_hurts
from tests.unit.training.test_shots_are_mine import fire as fire_right

E, NE, N, _, WEST, *_ = range(8)


def test_the_answers_say_what_is_its_own() -> None:
    own = lines(E, N).own  # b, 6 by 4
    assert SPARE == 2
    assert own(FIRE, E, (6, 4)) and own(FIRE | {"a"}, N, (3, 1))
    assert own(FIRE, E, (8, 6))
    assert not own(FIRE, E, (9, 6)) and not own(FIRE, E, (8, 7))
    assert not own(FIRE, WEST, (6, 4))
    assert not own(frozenset({"a"}), E, (6, 4))


def test_with_no_line_shown_anything_may_be_its_own() -> None:
    assert FiringLines().own(frozenset({"a"}), WEST, (10, 10))
    assert lines(E, times=1).own(FIRE, WEST, (10, 10))  # seen once: no line yet


def test_a_stray_is_not_its_own() -> None:
    told = FireAnswers()
    for _ in range(2):
        told.told(("right",), {"b": (Fired(E, (6, 4), 4.0),)})
    told.told(("up",), {"b": (Fired(N, (6, 4), 4.0),)})  # once only
    assert not FiringLines(told).own(FIRE, N, (6, 4))


def next_look(own: FiringLines, *then: tuple[int, int, int]) -> tuple[Shot | None, ShotFinder]:
    """A thing of 6 by 4 shows right of the player after a press; at the next look
    there are these: a track, x and y."""
    finder = ShotFinder()
    finder.look(ME, [], step=0, pressed=FIRE, own=own.own)
    finder.look(ME, [thing(1, 118, 104, 6, 4)], step=2, pressed=NOTHING, own=own.own)
    now = [thing(i, x, y, 6, 4) for i, x, y in then]
    return finder.look(ME, now, step=4, pressed=NOTHING, own=own.own), finder


def test_a_thing_going_another_way_is_no_shot() -> None:
    found, finder = next_look(lines(E), (1, 128, 94))
    assert found is None and not finder.shots(1) and not finder.fired
    found, finder = next_look(lines(E, NE), (1, 128, 94))
    assert found is not None and found.direction == NE and finder.shots(1)


def test_the_shot_is_found_past_a_nearer_thing_that_is_none() -> None:
    found, finder = next_look(lines(E), (2, 128, 94), (3, 142, 104))
    assert found is not None and found.direction == E
    assert finder.shots(3) and not finder.shots(2)


@pytest.mark.parametrize(("way", "a_shot"), [(E, True), (WEST, False)])
def test_what_is_no_shot_of_its_own_is_seen(way: int, a_shot: bool) -> None:
    watch = a_spark_hurts()
    told = FireAnswers()
    for _ in range(2):
        told.told(("right",), {"b": (Fired(way, (8, 8), 9.0),)})
    watch.lines = FiringLines(told)
    leaving, coming = fire_right(watch, FIRE)
    assert watch.shots.shots(leaving) is a_shot
    assert watch.movers() == ((coming,) if a_shot else (leaving, coming))
