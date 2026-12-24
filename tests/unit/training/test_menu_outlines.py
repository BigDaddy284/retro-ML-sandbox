"""T-1221: a menu from before play is known again with its cursor on another row.

On Boss's PC (24 Dec) Smash T.V.'s MODE SELECT marked its row with a light bar where
the other three were dark. With the bar moved, half of what is drawn had another colour,
and the menu no longer passed for the one the app had noted.
"""

from __future__ import annotations

import pytest

from retro_ai_lab.core.types import Frame
from retro_ai_lab.training.before_play import ALIKE, LIKE_PLAY, OUTLINES, _pixels, _Screen
from retro_ai_lab.training.episode import BACK_FOR
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_before_play import (
    BLACK,
    BLUE,
    GREEN,
    LATER,
    PLAY,
    RED,
    SECOND,
    WHITE,
    Box,
    drawn,
    going,
    noted,
)
from tests.unit.training.test_going_back import steps

walk_lab = going_back.lab  # the practice game with a go's learner led by hand

Colour = tuple[int, int, int]
DARK, LIGHT = (88, 88, 88), (188, 188, 188)


def rows(on: int, bar: Colour = DARK, lit: Colour = LIGHT, words: Colour = WHITE) -> list[Box]:
    """Four rows, each a bar with words on it: the bar of row ``on`` is lit."""
    boxes: list[Box] = []
    for row, y in enumerate((6, 20, 34, 48)):
        boxes.append((10, y, 60, 8, lit if row == on else bar))
        boxes += [(14 + 8 * k, y + 2, 2, 4, words) for k in range(4 + row)]
    return boxes


def bars_from(first: int, end: int, colour: Colour = WHITE) -> list[Box]:
    """Bars across the picture, each with as much outline: none at its top or foot."""
    return [(0, 4 * n, 80, 2, colour) for n in range(first, end)]


def menu(on: int, *, back: Colour = BLACK, **colours: Colour) -> Frame:
    return drawn(*rows(on, **colours), back=back)


def test_a_menu_is_known_with_any_of_its_rows_lit() -> None:
    before = noted(menu(0))
    first = _Screen.of(menu(0))
    for on in (1, 2, 3):
        assert first.alike(_pixels(menu(on))) < ALIKE  # too much has another colour
        assert before.shows(menu(on)) is True
    assert before.shows(menu(0)) is True
    # Other screens are still other screens.
    for other in (PLAY, LATER, SECOND):
        assert before.shows(other) is False


def test_how_much_of_the_outlines_must_be_the_same() -> None:
    assert OUTLINES == 0.6
    bars = bars_from(1, 11)
    red = [(x, y, w, h, RED) for x, y, w, h, _ in bars]
    before = noted(drawn(*bars))
    assert before.shows(drawn(*red)) is True  # in another colour
    # A colour that is the background's in its first part, and across as well as down.
    assert before.shows(drawn(*bars_from(1, 11, BLUE))) is True
    posts = [(4 * n, 0, 2, 60, WHITE) for n in range(1, 11)]
    red_posts = [(x, y, w, h, RED) for x, y, w, h, _ in posts]
    assert noted(drawn(*posts)).shows(drawn(*red_posts[:6])) is True
    assert noted(drawn(*posts)).shows(drawn(*red_posts[:5])) is False
    assert before.shows(drawn(*red[:6])) is True
    assert before.shows(drawn(*red[:5])) is False
    # What the other draws beside them counts against it too.
    more = bars_from(11, 15, RED)
    assert before.shows(drawn(*red[:7], *more[:1])) is True  # 7 of 11
    assert before.shows(drawn(*red[:7], *more)) is False  # 7 of 14


def test_the_same_outlines_on_another_background_are_another_screen() -> None:
    before = noted(menu(0))
    assert before.shows(menu(2, back=BLUE)) is False
    assert before.shows(menu(2, bar=RED, lit=GREEN, words=BLUE)) is True  # whatever the colours
    # Seven tenths of the background kept is the same background; half is not.
    assert before.shows(drawn((0, 0, 80, 18, BLUE), *rows(2))) is True
    assert before.shows(drawn((0, 0, 80, 30, BLUE), *rows(2))) is False


def test_pictures_of_another_size_have_no_outlines_in_common() -> None:
    before = noted(menu(0))
    assert before.shows(drawn(*rows(2), size=(90, 60))) is False
    assert _Screen.of(menu(0)).outlined(_pixels(drawn(*rows(0), size=(90, 60)))) == 0.0


def test_a_picture_with_the_outlines_of_play_is_not_noted() -> None:
    assert LIKE_PLAY == 0.3
    bars = bars_from(1, 11)
    play = drawn(*bars)
    dim = [(x, y, w, h, DARK) for x, y, w, h, _ in bars]
    assert not noted(drawn(*dim), play=play)  # the level, dimmed under a card
    assert not noted(drawn(*dim[:3]), play=play)  # 3 of 10
    assert noted(drawn(*dim[:2]), play=play)  # a fifth
    assert noted(drawn(*dim), play=None)


def test_a_go_ends_on_the_menu_though_its_cursor_moves(
    walk_lab: going_back.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    r, shows = going(walk_lab, monkeypatch, noted(menu(0)))
    steps(r, 100)
    on = [0, 2, 1, 0, 0, 3, 2, 1, 3, 0, 1, 2]
    played = 0
    while True:
        shows.now = menu(on[(played // 7) % len(on)])  # the cursor moves every 7 steps
        if not r.step():
            break
        played += 1
    assert r.steps == 100 + BACK_FOR
    assert r.finish().ended_by == "stuck"


def test_how_much_like_play_in_colour_a_picture_may_be() -> None:
    # Told by colour alone: these share next to none of play's outlines.
    play = drawn((0, 0, 80, 40, WHITE))
    stripes: list[Box] = [(0, y, 80, 2, RED) for y in (44, 48, 52, 56)]
    half = drawn((0, 0, 40, 40, WHITE), *stripes)
    strip = drawn((0, 0, 80, 12, WHITE), *stripes)
    for picture, colours in ((half, 5 / 12), (strip, 1 / 4)):
        screen = _Screen.of(picture)
        assert screen.alike(_pixels(play)) == pytest.approx(colours)
        assert screen.outlined(_pixels(play)) < 0.1
    assert not noted(half, play=play)  # over three tenths the same
    assert noted(strip, play=play)  # under
