"""T-1126: a menu cursor is not the player.

On Boss's PC (6 Dec) Batman's goes reached the password screen, where the cursor under
the letters steps one letter on for A or for B. Looking for itself, the AI took that
cursor for the player ("moves when a, b is held"), and every go after started on the
password screen. A held button moves a player on and on; a menu's cursor jumps once
(or now and then, where a held button repeats) and stands between.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

from retro_ai_lab.core import Frame
from retro_ai_lab.training import Mode
from retro_ai_lab.understanding.knowledge import Confidence
from retro_ai_lab.understanding.player import find_player
from tests.unit.training import test_service as service_tests
from tests.unit.training.test_service import Lab
from tests.unit.understanding.test_player import BLACK, GOLD, HERO, RED, SKY, WHITE, sprite

lab = service_tests.lab  # the practice game behind the real services (pytest fixture)

LETTER = sprite(WHITE, 10, 12, BLACK)
CURSOR = sprite(GOLD, 10, 4, RED)
BUTTONS = ["a", "b", "down", "left", "right", "up"]


def draw(a: np.ndarray, x: int, y: int, spr: np.ndarray) -> None:
    h, w = spr.shape[:2]
    solid = (spr != np.array(SKY, np.uint8)).any(axis=2)
    for yy in range(h):
        for xx in range(w):
            if solid[yy, xx] and 0 <= x + xx < a.shape[1] and 0 <= y + yy < a.shape[0]:
                a[y + yy, x + xx] = spr[yy, xx]


class Screen:
    """A still screen: a row of letters with a cursor under one (a password screen),
    and, if asked, a hero standing below who walks with left and right.

    ``steps`` are the buttons that move the cursor one letter on; ``repeat`` is how
    many screens a held button waits before it moves the cursor again (0: never)."""

    def __init__(
        self,
        steps: frozenset[str],
        *,
        repeat: int = 0,
        hero: bool = False,
        walk_every: int = 1,
        walk_after: int = 0,
        walker: bool = False,
    ) -> None:
        self.steps = steps
        self.repeat = repeat
        self.cursor = 40
        self.held_for = 0
        self.hero = 120 if hero else None
        self.walk_every = walk_every
        self.walk_after = walk_after
        self.walker = 220 if walker else None  # walks left by itself, whatever is held
        self.frame = 0

    def step(self, held: frozenset[str]) -> None:
        if held & self.steps:
            if self.held_for == 0 or (self.repeat and self.held_for % self.repeat == 0):
                self.cursor = 40 + (self.cursor - 40 + 16) % 160
            self.held_for += 1
        else:
            self.held_for = 0
        walks = self.frame >= self.walk_after and self.frame % self.walk_every == 0
        if self.hero is not None and walks:
            if "left" in held:
                self.hero -= 2
            if "right" in held:
                self.hero += 2
        if self.walker is not None:
            self.walker -= 2
        self.frame += 1

    def render(self) -> Frame:
        a = np.zeros((240, 256, 3), np.uint8)
        a[:] = SKY
        for x in range(40, 200, 16):
            draw(a, x, 60, LETTER)
        draw(a, self.cursor, 76, CURSOR)
        if self.hero is not None:
            draw(a, self.hero, 180, HERO)
        if self.walker is not None:
            draw(a, self.walker, 140, HERO)
        return Frame(256, 240, 3, a.tobytes(), number=self.frame)


def runs(**kw: object):  # type: ignore[no-untyped-def]
    """A ``run`` for :func:`find_player`: the same screen each time, like a save state."""

    def run(held: frozenset[str], frames: int) -> list[Frame]:
        screen = Screen(**kw)  # type: ignore[arg-type]
        out = [screen.render()]
        for _ in range(frames - 1):
            screen.step(held)
            out.append(screen.render())
        return out

    return run


# ------------------------------------------------------------ criterion 1


@pytest.mark.parametrize("steps", [frozenset({"a", "b"}), frozenset({"left", "right", "up"})])
def test_a_cursor_that_jumps_once_is_no_player(steps: frozenset[str]) -> None:
    assert find_player(runs(steps=steps), BUTTONS) is None


@pytest.mark.parametrize("repeat", [4, 5, 6])
def test_a_cursor_whose_held_button_repeats_is_no_player(repeat: int) -> None:
    assert find_player(runs(steps=frozenset({"a", "b"}), repeat=repeat), BUTTONS) is None


# ------------------------------------------------------------ criterion 2


def test_the_player_beside_a_cursor_is_found_by_its_own_buttons() -> None:
    found = find_player(runs(steps=frozenset({"a", "b"}), hero=True), BUTTONS)
    assert found is not None
    assert found.buttons == {"left", "right"}
    assert found.confidence is Confidence.MEDIUM
    assert found.start[1] > 170  # the hero below, not the cursor at y=76


# ------------------------------------------------------------ criterion 3


def test_a_player_moving_every_other_screen_is_found() -> None:
    found = find_player(runs(steps=frozenset(), hero=True, walk_every=2), BUTTONS)
    assert found is not None and found.buttons == {"left", "right"}


def test_a_player_that_sets_off_late_is_found() -> None:
    found = find_player(runs(steps=frozenset(), hero=True, walk_after=5), BUTTONS)
    assert found is not None and found.buttons == {"left", "right"}


def test_where_the_game_goes_on_by_itself_a_jump_answers_as_before() -> None:
    """A car that jumps a lane and stands while the road goes by is the player (the
    practice racer's test); so, on such a screen, is anything that jumps."""
    found = find_player(runs(steps=frozenset({"a", "b"}), walker=True), BUTTONS)
    assert found is not None and found.buttons == {"a", "b"}


# ------------------------------------------------------------ criterion 4


def test_the_goes_look_on_where_only_a_cursor_answers(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The start's look and the looks in play (T-1124) find nothing on a menu."""
    import retro_ai_lab.understanding.player as player

    monkeypatch.setattr(player, "emulator_run", lambda *a, **kw: runs(steps=frozenset({"a", "b"})))
    caplog.set_level(logging.INFO)
    k = lab.connect()
    t = lab.training
    t.start(Mode.INDEPENDENT)
    harness = t.harness
    assert harness is not None
    taken = harness.taken
    for _ in range(50 * 3):
        if len(lab.finished) >= 2:
            break
        t.step()
    t.stop()
    said = [r.getMessage() for r in caplog.records]
    assert "Pressing the buttons moved nothing on the screen; the AI can't see itself yet." in said
    assert not any("it found itself" in m for m in said)
    assert harness.taken == taken and k.player is None
