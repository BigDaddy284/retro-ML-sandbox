"""T-1162: a part of a thing seen first is the same thing.

On Boss's PC (12 Dec) Excitebike's bike was read as two things in half the fresh
starts. The bike answers to four buttons. With up or down held it is first seen whole,
20 by 23 pixels, centred (68, 153); with A or B held it was first seen a frame earlier
as a patch of 4 by 6 pixels (the part of it that moved first), centred (66, 160): 7
pixels away, past the 6 that make two runs' things one. Two things with two buttons
each: short of the three that tell play, and the lower one, or a block of the strip
at the foot of the screen, was taken for the AI. A thing first seen wholly inside the
patch another run first saw is now the same thing.
"""

from __future__ import annotations

import numpy as np
import pytest

from retro_ai_lab.core import Frame
from retro_ai_lab.understanding.knowledge import Confidence
from retro_ai_lab.understanding.player import SAME_START, _area, _inside, find_player
from tests.unit.understanding.test_menu_cursor import draw
from tests.unit.understanding.test_player import (
    BLACK,
    BROWN,
    GOLD,
    GREEN,
    RED,
    SKY,
    WHITE,
    sprite,
)

BUTTONS = ["a", "b", "down", "left", "right", "up"]
GROUND = 170  # the track's top edge: the rider stands on it, so its motion cuts it out
X, Y, W, H = 58, 147, 20, 23  # the rider: left, top, width, height
PART = (6, 17, 10, 23)  # the part of it that moves first: left, top, right, bottom in it
MOVES = {"a": (1, -1), "b": (1, -1), "down": (0, 2), "up": (0, -2)}
MARK = sprite(GOLD, 10, 8, RED)  # another, smaller thing


def rider() -> np.ndarray:
    """Every pixel differs from its neighbours, so that the whole of it is seen to move."""
    palette = np.array([RED, WHITE, GOLD, GREEN], np.uint8)
    xs, ys = np.meshgrid(np.arange(W), np.arange(H))
    out: np.ndarray = palette[(3 * xs + 5 * ys) % 4]
    return out


class Track:
    """A rider standing on a track, as the bike does. Each of four buttons moves the
    whole of it. With a button of ``early`` held, the first screen changes a small part
    of it only and the whole moves from the next on. ``mark``: where a second, smaller
    thing stands (its left and top), which moves across with left and right."""

    def __init__(self, early: frozenset[str], mark: tuple[int, int] | None = None) -> None:
        self.early, self.mark = early, mark
        self.x, self.y, self.steps, self.lit = X, Y, 0, False

    def step(self, held: frozenset[str]) -> None:
        self.steps += 1
        for button in sorted(held & MOVES.keys()):
            if button in self.early and self.steps == 1:
                self.lit = True
                continue
            dx, dy = MOVES[button]
            self.x, self.y = self.x + dx, self.y + dy
        if self.mark is not None:
            across = 2 * (("right" in held) - ("left" in held))
            self.mark = (self.mark[0] + across, self.mark[1])

    def render(self) -> Frame:
        a = np.zeros((240, 256, 3), np.uint8)
        a[:] = SKY
        a[GROUND:] = BROWN
        a[GROUND] = BLACK
        a[GROUND:, ::16] = BLACK
        spr = rider()
        if self.lit:
            left, top, right, bottom = PART
            spr[top:bottom, left:right] = BLACK
        a[self.y : self.y + H, self.x : self.x + W] = spr
        if self.mark is not None:
            draw(a, *self.mark, MARK)
        return Frame(256, 240, 3, a.tobytes(), number=self.steps)


def runs(early: tuple[str, ...] = (), mark: tuple[int, int] | None = None):  # type: ignore[no-untyped-def]
    def run(held: frozenset[str], frames: int) -> list[Frame]:
        track = Track(frozenset(early), mark)
        out = [track.render()]
        for _ in range(frames - 1):
            track.step(held)
            out.append(track.render())
        return out

    return run


def in_the_rider(point: tuple[int, int], slack: int = 4) -> bool:
    return X - slack <= point[0] <= X + W + slack and Y - slack <= point[1] <= Y + H + slack


def in_the_part(point: tuple[int, int]) -> bool:
    left, top, right, bottom = PART
    return X + left <= point[0] <= X + right and Y + top <= point[1] <= Y + bottom


# ------------------------------------------------------------ criterion 1


def test_a_rider_seen_whole_by_every_button_is_one_thing() -> None:
    found = find_player(runs(), BUTTONS)
    assert found is not None and found.buttons == set(MOVES)
    assert found.confidence is Confidence.HIGH and in_the_rider(found.start)


def test_a_part_seen_first_with_two_buttons_is_the_same_thing() -> None:
    found = find_player(runs(early=("a", "b")), BUTTONS)
    assert found is not None
    assert found.buttons == {"a", "b", "down", "up"}  # one thing, not two of two buttons
    assert found.confidence is Confidence.HIGH
    # It stands where the whole of it was first seen, not where the part was.
    assert in_the_rider(found.start) and not in_the_part(found.start)
    assert abs(found.start[0] - (X + W // 2)) <= 2 and abs(found.start[1] - (Y + H // 2)) <= 4


# ------------------------------------------------------------ criterion 2


@pytest.mark.parametrize(
    "early",
    [("a", "b"), ("down", "up"), ("a", "up"), ("b",), ("up",)],
    ids=["part-first", "whole-first", "mixed", "one-early", "one-late"],
)
def test_the_order_the_buttons_are_tried_in_does_not_matter(early: tuple[str, ...]) -> None:
    found = find_player(runs(early=early), BUTTONS)
    assert found is not None
    assert found.buttons == {"a", "b", "down", "up"}
    assert found.confidence is Confidence.HIGH
    assert in_the_rider(found.start) and not in_the_part(found.start)


# ------------------------------------------------------------ criterion 3


def test_two_things_side_by_side_stay_two() -> None:
    # A smaller thing beside the rider, outside its patch, moves with left and right:
    # the rider keeps its four buttons and the other thing's are not added to them.
    found = find_player(runs(early=("a", "b"), mark=(X + W + 8, Y + 4)), BUTTONS)
    assert found is not None
    assert found.buttons == {"a", "b", "down", "up"}
    assert in_the_rider(found.start)


def test_a_thing_alone_beside_a_two_button_rider_is_its_own_thing() -> None:
    # Only up and down are tried on the rider; the mark beside it has left and right.
    # Two things of two buttons each: the lower on the screen is found, as before,
    # and it has two buttons, not four.
    found = find_player(runs(mark=(X + W + 8, Y + 4)), ["down", "left", "right", "up"])
    assert found is not None
    assert len(found.buttons) == 2 and found.confidence is Confidence.MEDIUM


def test_a_patch_inside_another() -> None:
    whole = (58, 142, 78, 165)  # the bike as first seen with down held, on Boss's PC
    assert _inside((64, 157, 68, 163), whole)  # and with A or B held: the part
    assert _inside((58, 140, 78, 163), whole)  # with up held: 2 pixels over the top
    assert _inside(whole, whole)
    slack = SAME_START
    assert _inside((58 - slack, 142 - slack, 78 + slack, 165 + slack), whole)
    for i, d in enumerate((-1, -1, 1, 1)):  # a pixel past the slack at any edge: not inside
        over = [58 - slack, 142 - slack, 78 + slack, 165 + slack]
        over[i] += d
        assert not _inside((over[0], over[1], over[2], over[3]), whole)
    # A thing that only overlaps, and one just outside, are not inside.
    assert not _inside((70, 150, 90, 160), whole)
    assert not _inside((82, 150, 90, 160), whole)
    assert not _inside(whole, (64, 157, 68, 163))  # the whole is not inside its part
    assert _area(whole) == 20 * 23 and _area((64, 157, 68, 163)) == 24
    assert _area((5, 5, 5, 9)) == 0 and _area((9, 9, 5, 5)) == 0
