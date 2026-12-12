"""T-1160: every button that moved something is told, and among things that answer to
as many buttons the one its buttons move in more ways is the AI.

On Boss's PC (12 Dec, T-1158's build) Excitebike's way in reached the race, but found
it in only 2 fresh starts of 4. In the other two the look for the AI found two things:
the bike, which goes up a lane with up and down a lane with down, and a gauge at the
foot of the screen, which moves with A and with B. Two buttons each: the lower on the
screen won the tie (the gauge), and two buttons were short of the three that tell play
from a menu's cursor. The finding now says every button that moved anything
(``answered``), and a tie in buttons goes to the thing its buttons move in more ways.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from retro_ai_lab.core import Frame
from retro_ai_lab.understanding.knowledge import Confidence
from retro_ai_lab.understanding.player import PlayerFinding, find_player
from tests.unit.understanding import test_menu_cursor as menu
from tests.unit.understanding.test_menu_cursor import draw
from tests.unit.understanding.test_player import GOLD, HERO, RED, SKY, WHITE, sprite

BUTTONS = ["a", "b", "down", "left", "right", "up"]
MARK = sprite(GOLD, 10, 6, RED)  # a gauge's marker
OTHER = sprite(WHITE, 12, 12, RED)
UP, DOWN, LEFT, RIGHT = (0, -2), (0, 2), (-2, 0), (2, 0)
JUMP = 6  # screens a jump goes up for, and as many down again


@dataclass
class Thing:
    """A thing on a still screen: where it begins, the way each button moves it a
    screen (``moves``), and the buttons it jumps with (up, and down again to land)."""

    spr: np.ndarray
    x: int
    y: int
    moves: dict[str, tuple[int, int]]
    jumps: frozenset[str] = frozenset()
    air: int = field(default=0)

    @property
    def centre(self) -> tuple[int, int]:
        h, w = self.spr.shape[:2]
        return (self.x + w // 2, self.y + h // 2)

    def step(self, held: frozenset[str]) -> None:
        for button in held & self.moves.keys():
            dx, dy = self.moves[button]
            self.x, self.y = self.x + dx, self.y + dy
        if held & self.jumps or self.air:
            self.air += 1
            if self.air <= JUMP:
                self.y -= 3
            elif self.air <= 2 * JUMP:
                self.y += 3


def runs(*things: Thing):  # type: ignore[no-untyped-def]
    """A ``run`` for :func:`find_player`: the same still screen each time, with the
    things on it as they began."""

    def run(held: frozenset[str], frames: int) -> list[Frame]:
        now = [replace(t) for t in things]

        def picture(number: int) -> Frame:
            a = np.zeros((240, 256, 3), np.uint8)
            a[:] = SKY
            for t in now:
                draw(a, t.x, t.y, t.spr)
            return Frame(256, 240, 3, a.tobytes(), number=number)

        out = [picture(0)]
        for i in range(1, frames):
            for t in now:
                t.step(held)
            out.append(picture(i))
        return out

    return run


def near(a: tuple[int, int], b: tuple[int, int], within: int = 8) -> bool:
    return abs(a[0] - b[0]) <= within and abs(a[1] - b[1]) <= within


def bike() -> Thing:
    return Thing(HERO, 60, 120, {"up": UP, "down": DOWN})


def gauge(*buttons: str, way: tuple[int, int] = RIGHT) -> Thing:
    return Thing(MARK, 100, 210, dict.fromkeys(buttons, way))


# ------------------------------------------------------------ criterion 1


def test_the_thing_its_buttons_move_two_ways_is_found_before_a_lower_gauge() -> None:
    rider, bar = bike(), gauge("a", "b")
    found = find_player(runs(rider, bar), BUTTONS)
    assert found is not None
    assert near(found.start, rider.centre) and not near(found.start, bar.centre)
    assert found.buttons == {"down", "up"}
    assert found.answered == found.moving == {"a", "b", "down", "up"}
    assert found.confidence is Confidence.MEDIUM  # two buttons: fairly sure, as before
    assert found.still and found.alone


def test_a_gauge_one_button_fills_faster_goes_the_same_way() -> None:
    rider = bike()
    bar = Thing(MARK, 100, 210, {"a": (2, 0), "b": (3, 0)})
    found = find_player(runs(rider, bar), BUTTONS)
    assert found is not None and near(found.start, rider.centre)
    assert found.buttons == {"down", "up"}


def test_with_the_ways_equal_the_lowest_on_the_screen_is_found() -> None:
    rider = bike()
    lower = Thing(OTHER, 100, 200, {"left": LEFT, "right": RIGHT})
    found = find_player(runs(rider, lower), BUTTONS)
    assert found is not None and near(found.start, lower.centre)
    assert found.buttons == {"left", "right"}
    assert found.answered == {"down", "left", "right", "up"}


def test_more_buttons_win_whatever_the_ways() -> None:
    rider, bar = bike(), gauge("a", "b", "left")
    found = find_player(runs(rider, bar), BUTTONS)
    assert found is not None and near(found.start, bar.centre)
    assert found.buttons == {"a", "b", "left"}
    assert found.confidence is Confidence.HIGH
    assert found.answered == {"a", "b", "down", "left", "up"}


def test_a_jump_that_lands_again_went_up() -> None:
    # The lower thing goes up with one button and jumps with another: one way, up. The
    # higher goes left and right: two ways, and it is found although it is the higher.
    walker = Thing(OTHER, 60, 100, {"left": LEFT, "right": RIGHT})
    hopper = Thing(HERO, 150, 200, {"up": UP}, jumps=frozenset({"a"}))
    found = find_player(runs(walker, hopper), BUTTONS)
    assert found is not None and near(found.start, walker.centre)
    assert found.buttons == {"left", "right"}
    assert found.answered == {"a", "left", "right", "up"}


# ------------------------------------------------------------ criterion 2


def test_one_thing_alone_answered_to_its_own_buttons() -> None:
    found = find_player(runs(bike()), BUTTONS)
    assert found is not None
    assert found.answered == found.buttons == found.moving == {"down", "up"}


def test_a_cursor_that_jumps_and_stands_adds_nothing() -> None:
    # A hero who walks with left and right, and a cursor that steps a letter on for A
    # or B and stands: the cursor is no answer on a still screen (T-1126).
    run = menu.runs(steps=frozenset({"a", "b"}), hero=True)
    found = find_player(run, BUTTONS)
    assert found is not None
    assert found.buttons == found.answered == {"left", "right"}


def test_answered_is_not_saved_and_not_compared() -> None:
    found = find_player(runs(bike(), gauge("a", "b")), BUTTONS)
    assert found is not None
    saved = found.to_dict()
    assert "answered" not in saved
    back = PlayerFinding.from_dict(saved)
    assert back.answered == frozenset()
    assert back.moving == back.buttons == {"down", "up"}
    assert back == found  # the buttons that moved other things are no part of what it is
    assert replace(found, answered=frozenset()) == found
