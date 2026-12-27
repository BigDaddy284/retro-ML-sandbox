"""T-1243: where each thing round the player is, as a row of numbers."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

import numpy as np
import pytest

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.learning.places import (
    ACROSS,
    AHEAD,
    GAP,
    KINDS,
    POINTS,
    SIZE,
    Places,
    Thing,
    mirrored,
)

BOX = (150, 100, 20, 20)  # its middle is at (160, 110)
WIDTH = 320
N = len(POINTS)
SHOTS = KINDS - 1


def thing(dx: float, dy: float, size: int = 10, *, id: int = 1, shot: bool = False) -> Thing:
    """One whose middle lies this far from the player's."""
    return Thing(id, 160 + dx - size / 2, 110 + dy - size / 2, size, size, shot)


def split(row: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The grid now, the grid a moment on (kind, down, across) and the player's place."""
    assert row is not None and row.shape == (SIZE,) and row.dtype == np.float32
    grids = row[: 2 * KINDS * N * N].reshape(2, KINDS, N, N)
    return grids[0], grids[1], row[2 * KINDS * N * N :]


def now(things: Iterable[Thing]) -> np.ndarray:
    return split(Places().row(0, BOX, things, WIDTH))[0]


def filled(grid: np.ndarray) -> dict[tuple[int, float, float], float]:
    """Kind, across and down of every point that holds something, and how much."""
    return {
        (int(k), POINTS[i], POINTS[j]): round(float(grid[k, j, i]), 4)
        for k, j, i in np.argwhere(grid)
    }


def test_the_points_lie_alike_on_every_side_and_closer_together_close_by() -> None:
    assert tuple(-p for p in reversed(POINTS)) == POINTS and 0 in POINTS
    gaps = np.diff(POINTS)[N // 2 :]
    assert N == 11 and list(gaps) == sorted(gaps) and gaps[0] < gaps[-1]


def test_a_thing_on_a_point_counts_whole_there() -> None:
    assert filled(now([thing(28, -50)])) == {(2, 28, -50): 1.0}
    assert filled(now([thing(0, 0)])) == {(2, 0, 0): 1.0}
    assert filled(now([])) == {}


def test_a_thing_between_points_is_shared_by_nearness() -> None:
    # A quarter of the way from 12 to 28 across, half way from 0 to 12 down.
    seen = filled(now([thing(16, 6)]))
    assert seen == {
        (2, 12, 0): 0.375,
        (2, 28, 0): 0.125,
        (2, 12, 12): 0.375,
        (2, 28, 12): 0.125,
    }


def test_two_at_a_point_count_twice() -> None:
    assert filled(now([thing(28, 0), thing(28, 0, id=2)])) == {(2, 28, 0): 2.0}


@pytest.mark.parametrize(
    ("size", "kind"),
    [(1, 0), (6, 0), (7, 1), (9, 1), (10, 2), (15, 2), (16, 3), (30, 3), (31, None)],
)
def test_the_sizes(size: int, kind: int | None) -> None:
    seen = filled(now([thing(-28, 12, size)]))
    assert seen == ({} if kind is None else {(kind, -28, 12): 1.0})


def test_the_longer_side_says_the_size() -> None:
    assert filled(now([Thing(1, 160 + 28 - 2, 110 - 10, 4, 20, False)])) == {(3, 28, 0): 1.0}
    assert filled(now([Thing(1, 160 + 28 - 10, 110 - 2, 20, 4, False)])) == {(3, 28, 0): 1.0}


def test_its_own_shots_are_a_kind_apart_whatever_their_size() -> None:
    for size in (2, 10, 40):
        assert filled(now([thing(0, -50, size, shot=True)])) == {(SHOTS, 0, -50): 1.0}


def test_past_the_edge_is_out_of_sight() -> None:
    far = POINTS[-1]
    assert filled(now([thing(far, 0)])) == {(2, far, 0): 1.0}
    assert filled(now([thing(-far, -far)])) == {(2, -far, -far): 1.0}
    for dx, dy in ((far + 1, 0), (-far - 1, 0), (0, far + 1), (0, -far - 1)):
        assert filled(now([thing(dx, dy)])) == {}


def test_a_moment_on_is_by_its_own_speed() -> None:
    places = Places()
    first = split(places.row(100, BOX, [thing(40, -50)], WIDTH))
    assert np.array_equal(first[0], first[1])  # no speed is known yet
    # 4 steps on it is 12 pixels further left: 3 a step, so AHEAD steps on 24 further.
    grid, ahead, _ = split(places.row(104, BOX, [thing(28, -50)], WIDTH))
    assert AHEAD == 8
    assert filled(grid) == {(2, 28, -50): 1.0}
    left, right = 0.6667, 0.3333  # 28 - 24 = 4, a third of the way from 0 to 12
    assert filled(ahead) == {(2, 0, -50): left, (2, 12, -50): right}


def test_a_moment_on_is_by_its_speed_down_the_screen_too() -> None:
    places = Places()
    places.row(100, BOX, [thing(0, 26)], WIDTH)
    _, ahead, _ = split(places.row(104, BOX, [thing(0, 27)], WIDTH))
    # A quarter down a step, 2 in 8: 29 below, between 28 and 50.
    assert filled(ahead) == {(2, 0, 28): 0.9545, (2, 0, 50): 0.0455}


def test_the_player_s_own_moving_is_not_the_thing_s() -> None:
    places = Places()
    places.row(0, BOX, [thing(28, 0)], WIDTH)
    x, y, w, h = BOX
    # The player went 16 to the left; the thing stood still.
    grid, ahead, _ = split(places.row(4, (x - 16, y, w, h), [thing(28 - 16 + 6, 0)], WIDTH))
    assert filled(grid) == filled(split(Places().row(0, BOX, [thing(34, 0)], WIDTH))[0])
    # It moved 28 to 18 = 10 to the left on the screen in 4 steps: 20 more in 8.
    assert filled(ahead) == filled(split(Places().row(0, BOX, [thing(14, 0)], WIDTH))[0])


def test_a_new_thing_stands_where_it_is() -> None:
    places = Places()
    places.row(0, BOX, [thing(28, 0)], WIDTH)
    grid, ahead, _ = split(places.row(4, BOX, [thing(50, 0, id=2)], WIDTH))
    assert filled(ahead) == filled(grid) == {(2, 50, 0): 1.0}


@pytest.mark.parametrize("then", [GAP + 1, 0, -4])
def test_after_a_gap_or_going_back_no_speed_is_known(then: int) -> None:
    places = Places()
    places.row(100, BOX, [thing(50, 0)], WIDTH)
    grid, ahead, _ = split(places.row(100 + then, BOX, [thing(28, 0)], WIDTH))
    assert filled(ahead) == filled(grid) == {(2, 28, 0): 1.0}


def test_a_row_at_the_gap_s_end_still_knows_the_speed() -> None:
    places = Places()
    places.row(100, BOX, [thing(28 + GAP, 0)], WIDTH)
    _, ahead, _ = split(places.row(100 + GAP, BOX, [thing(28, 0)], WIDTH))
    assert filled(ahead) == {(2, 12, 0): 0.5, (2, 28, 0): 0.5}  # 1 a step: 8 further


def test_the_last_place_is_taken_where_the_player_is_not_seen() -> None:
    places = Places()
    assert places.row(0, None, [thing(28, 0)], WIDTH) is None
    places.row(4, BOX, [], WIDTH)
    assert filled(split(places.row(8, None, [thing(28, 0)], WIDTH))[0]) == {(2, 28, 0): 1.0}
    places.reset()  # another go
    assert places.row(12, None, [thing(28, 0)], WIDTH) is None


def test_the_last_place_outlasts_a_gap_but_not_going_back() -> None:
    places = Places()
    places.row(100, BOX, [], WIDTH)
    assert places.row(100 + GAP + 5, None, [], WIDTH) is not None
    assert places.row(50, None, [], WIDTH) is None
    places.row(60, BOX, [], WIDTH)
    assert places.row(60, None, [], WIDTH) is None  # the same step over again


def test_reset_forgets_the_speeds() -> None:
    places = Places()
    places.row(0, BOX, [thing(50, 0)], WIDTH)
    places.reset()
    grid, ahead, _ = split(places.row(4, BOX, [thing(28, 0)], WIDTH))
    assert filled(ahead) == filled(grid)


def test_where_the_player_is_across_the_screen() -> None:
    def across(middle: float, width: int = WIDTH) -> list[float]:
        row = Places().row(0, (int(middle) - 10, 100, 20, 20), [], width)
        return [round(float(v), 4) for v in split(row)[2]]

    assert ACROSS == 8
    # The points lie at 20, 60, 100 ... 300 of 320.
    assert across(20) == [1, 0, 0, 0, 0, 0, 0, 0]
    assert across(300) == [0, 0, 0, 0, 0, 0, 0, 1]
    assert across(70) == [0, 0.75, 0.25, 0, 0, 0, 0, 0]
    assert across(5) == [1, 0, 0, 0, 0, 0, 0, 0] and across(318) == [0] * 7 + [1]
    assert across(56, 256) == [0, 0.75, 0.25, 0, 0, 0, 0, 0]


def test_bad_widths_are_refused() -> None:
    for width in (0, -1, True, 3.5):
        with pytest.raises(ConfigurationError):
            Places().row(0, BOX, [], width)  # type: ignore[arg-type]


# ---------------------------------------------------------------- its mirror image (T-1257)


def test_the_mirror_image_is_the_view_of_the_mirrored_screen() -> None:
    width = 320

    def looks(turned: bool) -> np.ndarray:
        places, row = Places(), None
        for step, moved in ((0, 0), (4, 6)):
            box = (100 + moved, 150, 20, 24)
            things = [
                Thing(1, 40 + 2 * moved, 60, 14, 9),
                Thing(2, 150, 80 + moved, 30, 30),
                Thing(3, 105, 100, 4, 6, shot=True),
            ]
            if turned:
                box = (width - box[0] - box[2], *box[1:])
                things = [replace(t, x=width - t.x - t.width) for t in things]
            row = places.row(step, box, things, width)
        assert row is not None
        return row

    straight, turned = looks(False), looks(True)
    assert not np.allclose(straight, turned)
    assert mirrored(straight[None])[0] == pytest.approx(turned, abs=1e-5)
    both = mirrored(np.stack([straight, turned]))
    assert both == pytest.approx(np.stack([turned, straight]), abs=1e-5)


def test_the_mirror_image_leaves_the_view_as_it_was() -> None:
    row = np.arange(SIZE, dtype=np.float16)[None]
    before = row.copy()
    turned = mirrored(row)
    assert np.array_equal(row, before) and turned.dtype == row.dtype
    assert np.array_equal(mirrored(turned), row)
