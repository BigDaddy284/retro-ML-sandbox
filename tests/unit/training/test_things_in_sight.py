"""T-1243: what is in sight beside the player, for the exact view of it."""

from __future__ import annotations

import numpy as np

from retro_ai_lab.learning.places import Thing
from retro_ai_lab.training.vision import ScreenWatch
from retro_ai_lab.understanding.roles import within
from tests.unit.training.test_shots_are_mine import FIRE, NOTHING, fire
from tests.unit.training.test_vision import DARK, HERO, WALKER, hero_found, screen
from tests.unit.training.test_vision_what_cost_a_life import a_watch

# So thin that right beside the hero its middle counts as in the hero's box.
BAR = np.full((8, 3, 3), DARK, np.uint8)


def big(watch: ScreenWatch) -> list[Thing]:
    """What it gives, without the marks of the made-up screens' upper edge."""
    return [t for t in watch.things() if t.y > 10]


def test_nothing_before_the_first_look() -> None:
    assert a_watch().things() == ()


def test_the_things_in_sight_and_not_the_player() -> None:
    watch = a_watch()
    watch.look(screen([(40, 100, HERO), (120, 60, WALKER)]))
    (walker,) = big(watch)
    track = next(t for t in watch.tracker.tracks() if t.id == walker.id)
    assert (walker.x, walker.y) == (track.x, track.y)
    assert (walker.width, walker.height) == (track.width, track.height)
    assert abs(walker.x - 120) <= 1 and abs(walker.y - 60) <= 1 and not walker.shot
    # It keeps its number from look to look.
    watch.look(screen([(40, 100, HERO), (116, 60, WALKER)]))
    assert [t.id for t in big(watch)] == [walker.id]


def test_what_is_not_seen_now_is_left_out() -> None:
    watch = a_watch()
    watch.look(screen([(40, 100, HERO), (120, 60, WALKER)]))
    watch.look(screen([(40, 100, HERO)]))
    assert any(t.missing for t in watch.tracker.tracks())
    assert big(watch) == []


def test_where_the_player_is_not_seen_the_rest_still_is() -> None:
    watch = a_watch()
    watch.look(screen([(40, 100, HERO), (120, 60, WALKER)]))
    watch.look(screen([(120, 60, WALKER)]))
    assert watch.me is None and len(big(watch)) == 1


def test_its_own_shots_are_marked() -> None:
    for pressed in (FIRE, NOTHING):
        watch = a_watch()
        leaving, coming = fire(watch, pressed)
        assert {t.id: t.shot for t in big(watch)} == {leaving: pressed == FIRE, coming: False}


def test_a_player_followed_by_its_track_is_only_that_track() -> None:
    # No colours to go by: a bar right beside the player is one of the others.
    watch = ScreenWatch(hero_found())
    watch.begin_go()
    for x in (71, 61, 51):
        watch.look(screen([(40, 100, HERO), (x, 104, BAR)]))
    assert watch.player_track is not None and watch.me is not None
    (bar,) = big(watch)
    assert bar.id != watch.player_track
    assert within(next(t for t in watch.tracker.tracks() if t.id == bar.id), watch.me)
