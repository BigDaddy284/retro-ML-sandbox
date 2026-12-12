"""T-1151: a screen of one colour shows no camera move. On Boss's PC a black screen,
and the card shown on it after a life was lost (a line of text along the top, a word
in the middle), was read as the camera moving 23 pixels up: a shift that pushes the
top line past the edge of what is compared leaves little differing. From then on the
game was taken to scroll, for good."""

from __future__ import annotations

import numpy as np
import pytest

from retro_ai_lab.core import Frame
from retro_ai_lab.observation.tracking import ObjectTracker
from retro_ai_lab.training.vision import ScreenWatch
from retro_ai_lab.understanding.knowledge import Confidence
from retro_ai_lab.understanding.player import PlayerFinding
from tests.unit.observation.test_tracking import BLACK, SKY, WHITE, level, strip, view

Colour = tuple[int, int, int]
RED = (248, 56, 0)


def blank(colour: Colour = BLACK) -> np.ndarray:
    a = np.zeros((240, 256, 3), np.uint8)
    a[:] = colour
    return a


def card(colour: Colour = BLACK, ink: Colour = WHITE) -> np.ndarray:
    """The screen of one colour with a line of text along the top (a score, a high
    score) and a word in the middle (the round's number)."""
    a = blank(colour)
    rng = np.random.default_rng(3)
    a[8:16, 24:224][rng.random((8, 200)) < 0.45] = ink
    a[116:124, 100:156][rng.random((8, 56)) < 0.45] = ink
    return a


def frame(a: np.ndarray, number: int) -> Frame:
    return Frame(256, 240, 3, a.tobytes(), number=number)


def moves(screens: list[np.ndarray], **kw: object) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """The camera's move at each look after the first, as taken and as the picture
    alone had it."""
    tracker = ObjectTracker(max_shift=32)
    out = []
    for i, a in enumerate(screens):
        tracker.update(frame(a, i), **kw)  # type: ignore[arg-type]
        if i:
            out.append((tracker.scroll, tracker.sighted))
    assert tracker.camera == (sum(m[0][0] for m in out), sum(m[0][1] for m in out))
    return out


STILL = ((0, 0), (0, 0))


def test_a_card_on_a_black_screen_is_no_camera_move() -> None:
    tracker = ObjectTracker(max_shift=32)
    for i, a in enumerate((blank(), card(), blank(), card())):
        tracker.update(frame(a, i))
        assert (tracker.scroll, tracker.sighted) == STILL, i
        assert tracker.camera == (0, 0)
        if i:
            # What differed is left unexplained, as at any look read as still: the
            # card's pixels, a little over one in a hundred.
            assert 0.01 < tracker.unexplained < 0.02


@pytest.mark.parametrize(("colour", "ink"), [(BLACK, WHITE), (SKY, WHITE), (WHITE, RED)])
def test_one_colour_on_either_side_of_any_colour(colour: Colour, ink: Colour) -> None:
    assert moves([blank(colour), card(colour, ink)]) == [STILL]  # the card comes
    assert moves([card(colour, ink), blank(colour)]) == [STILL]  # ... and goes


def test_only_the_pixels_with_a_say_are_asked() -> None:
    """The player stands on the black screen, left out of the picture: the rest is
    still one colour."""
    screens = [blank(), card(), blank()]
    for a in screens:
        a[200:216, 40:52] = RED
    assert moves(screens, hide=(36, 196, 20, 24)) == [STILL, STILL]


def test_a_level_reads_as_before() -> None:
    w = level()
    assert moves([w[:, c : c + 256] for c in (100, 116, 132)]) == [((16, 0), (16, 0))] * 2
    # With a strip along the top that stands still.
    tracker = ObjectTracker(max_shift=32)
    for i, c in enumerate((100, 116, 132)):
        tracker.update(strip(view(w, c, [], i), 12))
        assert tracker.scroll == ((16, 0) if i else (0, 0))


def test_a_level_after_one_colour_is_a_cut_as_before() -> None:
    tracker = ObjectTracker(max_shift=32)
    tracker.update(frame(blank(), 0))
    tracker.update(view(level(), 100, [], 1))
    assert (tracker.scroll, tracker.sighted) == STILL
    assert tracker.unexplained > 0.25  # a cut to another place, for the watch


def test_a_move_the_memory_tells_is_taken_on_one_colour() -> None:
    """Where the picture cannot tell, the game's own count of its camera says (T-1020)."""
    assert moves([blank(), card()], expect=(0, -16)) == [((0, -16), (0, 0))]
    assert moves([blank(SKY), blank(SKY)], expect=(8, 0)) == [((8, 0), (0, 0))]


def test_the_watch_does_not_take_the_card_for_scrolling() -> None:
    watch = ScreenWatch(
        PlayerFinding(None, (46, 108), frozenset({"left", "right"}), 2, Confidence.MEDIUM)
    )
    watch.begin_go()
    for i, a in enumerate((blank(), blank(), card(), card(), blank(), card(), blank())):
        watch.look(frame(a, i), lost=int(i == 1))
    assert not watch.scrolls and not watch.ground.scrolls
    assert watch.ground.place == (0, 0)
    assert watch.take_new_ground() == 0
