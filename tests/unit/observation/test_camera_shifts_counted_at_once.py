"""T-1077: the camera watch weighs its shifts in less time, with the same answers.

``tracking._search`` lays the screen after over the screen before at every shift
within reach and takes the one that leaves least differing. It now compares
colours as byte-sized numbers, gives a pixel with no say a number of its own,
and counts the coarse pass's shifts all at once. The shift it finds must be
exactly the one the old search found, so the old search is copied here as it
was and every answer is checked against it.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Iterable

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from retro_ai_lab.emulator.fake.toy_hopper import BUTTON_NAMES as HOPPER_BUTTONS
from retro_ai_lab.emulator.fake.toy_hopper import ToyHopper
from retro_ai_lab.emulator.fake.toy_racer import BUTTON_NAMES as RACER_BUTTONS
from retro_ai_lab.emulator.fake.toy_racer import ToyRacer
from retro_ai_lab.observation import tracking
from retro_ai_lab.observation.tracking import _marked, _packed, _search

# ------------------------------------------------- the old search, as it was


def _old_overlap(a: NDArray, b: NDArray, dx: int, dy: int) -> tuple[NDArray, NDArray]:
    h, w = a.shape
    ay0, ay1 = max(0, -dy), min(h, h - dy)
    ax0, ax1 = max(0, -dx), min(w, w - dx)
    return a[ay0:ay1, ax0:ax1], b[ay0 + dy : ay1 + dy, ax0 + dx : ax1 + dx]


def _old_mismatch(
    a: NDArray, b: NDArray, va: NDArray | None, vb: NDArray | None, dx: int, dy: int
) -> float | None:
    aa, bb = _old_overlap(a, b, dx, dy)
    if aa.size == 0:
        return None
    differ = aa != bb
    if va is None and vb is None:
        return float(np.count_nonzero(differ)) / aa.size
    ok = np.ones(aa.shape, np.bool_)
    if va is not None:
        ok &= _old_overlap(va, va, dx, dy)[0]
    if vb is not None:
        ok &= _old_overlap(vb, vb, dx, dy)[1]
    votes = int(np.count_nonzero(ok))
    if votes == 0:
        return None
    return float(np.count_nonzero(differ & ok)) / votes


def _old_rank(
    a: NDArray,
    b: NDArray,
    va: NDArray | None,
    vb: NDArray | None,
    shifts: Iterable[tuple[int, int]],
) -> list[tuple[float, int, int, int]]:
    keys = []
    for dx, dy in shifts:
        mismatch = _old_mismatch(a, b, va, vb, dx, dy)
        if mismatch is not None:
            keys.append((round(mismatch, 6), abs(dx) + abs(dy), dy, dx))
    keys.sort()
    return keys


def _old_search(
    a: NDArray, b: NDArray, va: NDArray | None, vb: NDArray | None, max_dx: int, max_dy: int
) -> tuple[int, int]:
    if (2 * max_dx + 1) * (2 * max_dy + 1) * a.size <= 17 * 17 * 256 * 240:
        shifts = {
            (dx, dy) for dy in range(-max_dy, max_dy + 1) for dx in range(-max_dx, max_dx + 1)
        }
    else:
        c = 4
        kx, ky = -(-max_dx // c), -(-max_dy // c)
        coarse = _old_rank(
            a[::c, ::c],
            b[::c, ::c],
            None if va is None else va[::c, ::c],
            None if vb is None else vb[::c, ::c],
            ((x, y) for y in range(-ky, ky + 1) for x in range(-kx, kx + 1)),
        )
        shifts = {(0, 0)}
        for key in coarse[:3]:
            y, x = key[2], key[3]
            for dy in range(c * y - c + 1, c * y + c):
                for dx in range(c * x - c + 1, c * x + c):
                    if abs(dx) <= max_dx and abs(dy) <= max_dy:
                        shifts.add((dx, dy))
    ranked = _old_rank(a, b, va, vb, shifts)
    if not ranked:
        return (0, 0)
    return ranked[0][3], ranked[0][2]


# ------------------------------------------------------------ the checks


def _same(a: NDArray, b: NDArray, va: NDArray | None, vb: NDArray | None, rx: int, ry: int) -> None:
    assert _search(a, b, va, vb, rx, ry) == _old_search(a, b, va, vb, rx, ry)


def test_the_constants_the_old_copy_uses_are_the_search_s() -> None:
    assert tracking.EXHAUSTIVE == 17 * 17 * 256 * 240
    assert tracking.COARSE == 4
    assert tracking.KEEP == 3


def _scene(rng: np.random.Generator, h: int, w: int, colours: int) -> NDArray[np.int32]:
    palette = rng.choice(1 << 24, size=colours, replace=False).astype(np.int32)
    # Blocks of colour, so that shifts are told apart as on a real screen.
    small = palette[rng.integers(0, colours, (h // 3 + 2, w // 3 + 2))]
    return np.repeat(np.repeat(small, 3, axis=0), 3, axis=1)


def _mask(rng: np.random.Generator, kind: int, h: int, w: int) -> NDArray[np.bool_] | None:
    if kind == 0:
        return None
    if kind == 1:
        return rng.random((h, w)) > 0.1
    mask = np.ones((h, w), np.bool_)
    y, x = int(rng.integers(0, h)), int(rng.integers(0, w))
    mask[y : y + 12, x : x + 10] = False  # a box left out, as the player is
    if kind == 3:
        mask[: max(1, h // 8), :] = False  # rows of glass
    if kind == 4:
        mask[:] = False  # nothing has a say
    return mask


@settings(max_examples=200, deadline=None)
@given(
    seed=st.integers(0, 2**32 - 1),
    height=st.integers(1, 60),
    width=st.integers(1, 64),
    colours=st.sampled_from([1, 2, 5, 40, 254, 255, 400]),
    shift=st.tuples(st.integers(-9, 9), st.integers(-9, 9)),
    kinds=st.tuples(st.integers(0, 4), st.integers(0, 4)),
    reach=st.tuples(st.integers(0, 12), st.integers(0, 12)),
    noise=st.floats(0.0, 0.3),
)
def test_the_shift_is_the_one_the_old_search_found(
    seed: int,
    height: int,
    width: int,
    colours: int,
    shift: tuple[int, int],
    kinds: tuple[int, int],
    reach: tuple[int, int],
    noise: float,
) -> None:
    rng = np.random.default_rng(seed)
    big = _scene(rng, height + 20, width + 20, colours)
    dx, dy = shift
    b = big[10 : 10 + height, 10 : 10 + width].copy()
    a = big[10 - dy : 10 - dy + height, 10 - dx : 10 - dx + width].copy()
    flip = rng.random(a.shape) < noise
    a[flip] = big[rng.integers(0, big.shape[0], int(flip.sum())), 0]
    rx, ry = min(reach[0], width - 1), min(reach[1], height - 1)
    _same(a, b, _mask(rng, kinds[0], height, width), _mask(rng, kinds[1], height, width), rx, ry)


@pytest.mark.parametrize("colours", [3, 60, 254, 300])
@pytest.mark.parametrize("reach", [(8, 8), (32, 32), (32, 8)])
@pytest.mark.parametrize("kinds", [(0, 0), (2, 2), (3, 3), (2, 0), (0, 3), (1, 1)])
def test_full_screens_take_the_old_shift(
    colours: int, reach: tuple[int, int], kinds: tuple[int, int]
) -> None:
    rng = np.random.default_rng(colours * 7 + reach[0] + kinds[0] * 3 + kinds[1])
    big = _scene(rng, 300, 330, colours)
    for dx, dy in ((0, 0), (5, 0), (-13, 2), (21, -7), (3, 30)):
        b = big[30:270, 37:293]
        a = big[30 - dy : 270 - dy, 37 - dx : 293 - dx]
        va, vb = _mask(rng, kinds[0], 240, 256), _mask(rng, kinds[1], 240, 256)
        _same(a, b, va, vb, *reach)


def test_a_colour_off_the_every_fourth_pixel_grid_is_still_told_apart() -> None:
    a = np.zeros((40, 40), np.int32)
    b = np.zeros((40, 40), np.int32)
    a[1::4, 1::4] = 7  # nowhere on the grid the colours are first looked for at
    b[2::4, 1::4] = 7
    ma, mb = _marked(a, b, None, None)
    assert np.array_equal(ma == 0, a == 0) and np.array_equal(mb == 0, b == 0)
    assert len(np.unique(ma)) == 2
    _same(a, b, None, None, 3, 3)
    assert _search(a, b, None, None, 3, 3) == (0, 1)


def test_equal_colours_get_equal_numbers_and_different_ones_different() -> None:
    rng = np.random.default_rng(5)
    a = _scene(rng, 48, 48, 30)
    b = np.roll(a, 2, axis=1)
    b[0, 0] = 123_456  # a colour only the screen before has
    ma, mb = _marked(a, b, None, None)
    assert ma.dtype == mb.dtype == np.uint8
    pairs = rng.integers(0, 48, (500, 4))
    for y0, x0, y1, x1 in pairs:
        assert (ma[y0, x0] == mb[y1, x1]) == (a[y0, x0] == b[y1, x1])
        assert (ma[y0, x0] == ma[y1, x1]) == (a[y0, x0] == a[y1, x1])


def test_more_colours_than_a_byte_keeps_the_packed_colours() -> None:
    a = np.arange(48 * 48, dtype=np.int32).reshape(48, 48)
    b = a.copy()
    ma, mb = _marked(a, b, None, None)
    assert ma.dtype == np.int32 and np.array_equal(ma, a) and np.array_equal(mb, b)


def test_a_pixel_with_no_say_differs_from_whatever_it_is_laid_over() -> None:
    a = np.zeros((6, 6), np.int32)
    va = np.ones((6, 6), np.bool_)
    vb = np.ones((6, 6), np.bool_)
    va[2, 2] = vb[3, 3] = False
    for colours in (a, np.arange(36, dtype=np.int32).reshape(6, 6) * 9999):
        ma, mb = _marked(colours, colours, va, vb)
        assert int(ma[2, 2]) not in set(mb.ravel().tolist())
        assert int(mb[3, 3]) not in set(ma.ravel().tolist())


def _pairs(
    game: ToyHopper | ToyRacer, buttons: tuple[str, ...], count: int, held: tuple[str, ...] = ()
) -> list[tuple[NDArray[np.int32], NDArray[np.int32]]]:
    """Screens a few frames apart, ``held`` down all along (on the hopper, right, so
    that the camera follows the player along the level)."""
    pick = random.Random(11)
    pairs = []
    before = _packed(game.render())
    for i in range(count * 3):
        for _ in range(2):
            game.step(list(held) + [b for b in buttons if b not in held and pick.random() < 0.3])
        after = _packed(game.render())
        if i % 3 == 0:
            pairs.append((after, before))
        before = after
    return pairs


def _left_out(shape: tuple[int, int], i: int) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    va = np.ones(shape, np.bool_)
    vb = np.ones(shape, np.bool_)
    x, y = 40 + (i * 7) % 150, 60 + (i * 5) % 120
    va[y : y + 16, x : x + 16] = False
    vb[y + 1 : y + 17, x - 2 : x + 14] = False
    return va, vb


@pytest.mark.parametrize("game", ["hopper", "racer"])
@pytest.mark.parametrize("reach", [8, 32])
def test_the_practice_games_screens_take_the_old_shift(game: str, reach: int) -> None:
    if game == "hopper":
        pairs = _pairs(ToyHopper(seed=2), HOPPER_BUTTONS, 30, held=("right",))
    else:
        pairs = _pairs(ToyRacer(seed=2), RACER_BUTTONS, 30)
    moves = set()
    for i, (a, b) in enumerate(pairs):
        va, vb = _left_out(a.shape, i)
        rx, ry = min(reach, a.shape[1] // 4), min(reach, a.shape[0] // 4)
        _same(a, b, va, vb, rx, ry)
        _same(a, b, None, None, rx, ry)
        moves.add(_search(a, b, va, vb, rx, ry))
    assert len(moves) > 1  # the camera moved in some and not in others


def _best(run: Callable[[], object], times: int = 5) -> float:
    best = float("inf")
    for _ in range(times):
        start = time.perf_counter()
        run()
        best = min(best, time.perf_counter() - start)
    return best


def test_a_search_takes_at_most_85_hundredths_of_the_old_time() -> None:
    pairs = _pairs(ToyHopper(seed=0), HOPPER_BUTTONS, 10, held=("right",))
    masks = [_left_out(a.shape, i) for i, (a, _) in enumerate(pairs)]

    def run(search: Callable[..., tuple[int, int]]) -> None:
        for (a, b), (va, vb) in zip(pairs, masks, strict=True):
            search(a, b, va, vb, 32, 32)

    run(_search)
    run(_old_search)  # both warmed up
    new = _best(lambda: run(_search))
    old = _best(lambda: run(_old_search))
    assert new <= 0.85 * old, f"{new * 1000:.1f} ms against {old * 1000:.1f} ms"
