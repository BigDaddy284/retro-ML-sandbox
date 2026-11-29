"""T-1079: the camera watch counts a shift's votes from a table.

For each shift of its close look, the camera watch counts the pixels both
screens let vote. That count used to be a join of two masks the size of the
screen at every shift. It is now the screen's pixels, less those the screen
after leaves out, less those the screen before leaves out in the shift's window
(read from a summed-area table), plus those both leave out. Every count must be
exactly the join's.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from retro_ai_lab.emulator.fake.toy_hopper import BUTTON_NAMES, ToyHopper
from retro_ai_lab.observation.tracking import _marked, _packed, _search, _Shifts
from tests.unit.observation.test_camera_shifts_counted_at_once import _old_search


def _joined(
    va: NDArray[np.bool_] | None,
    vb: NDArray[np.bool_] | None,
    shape: tuple[int, int],
    dx: int,
    dy: int,
) -> int:
    """The votes at a shift as the overlap of the two masks counts them."""
    h, w = shape
    ay0, ay1 = max(0, -dy), min(h, h - dy)
    ax0, ax1 = max(0, -dx), min(w, w - dx)
    if ay1 <= ay0 or ax1 <= ax0:
        return 0
    ok = np.ones((ay1 - ay0, ax1 - ax0), np.bool_)
    if va is not None:
        ok &= va[ay0:ay1, ax0:ax1]
    if vb is not None:
        ok &= vb[ay0 + dy : ay1 + dy, ax0 + dx : ax1 + dx]
    return int(np.count_nonzero(ok))


def _left_out(rng: np.random.Generator, kind: str, h: int, w: int) -> NDArray[np.bool_] | None:
    if kind == "none":
        return None
    mask = np.ones((h, w), np.bool_)
    if kind == "box":
        y, x = int(rng.integers(0, h)), int(rng.integers(0, w))
        mask[y : y + 16, x : x + 16] = False
    elif kind == "rows":
        mask[: max(1, h // 10), :] = False
        y, x = int(rng.integers(0, h)), int(rng.integers(0, w))
        mask[y : y + 12, x : x + 9] = False
    elif kind == "many":
        mask &= rng.random((h, w)) > 0.5  # more than the share the table is for
    elif kind == "all":
        mask[:] = False
    return mask


KINDS = ["none", "box", "rows", "many", "all"]


def _check_votes(h: int, w: int, ka: str, kb: str, kx: int, ky: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 5, (h, w)).astype(np.int32)
    b = rng.integers(0, 5, (h, w)).astype(np.int32)
    va, vb = _left_out(rng, ka, h, w), _left_out(rng, kb, h, w)
    ma, mb = _marked(a, b, va, vb)
    shifts = _Shifts(ma, mb, va, vb, kx, ky)
    together = shifts._votes_of(range(-kx, kx + 1), range(-ky, ky + 1))
    for dy in range(-ky, ky + 1):
        for dx in range(-kx, kx + 1):
            want = _joined(va, vb, (h, w), dx, dy)
            assert shifts.votes(dx, dy) == want, (dx, dy)
            if together is not None:  # the whole block at once, where the table serves
                assert int(together[dy + ky, dx + kx]) == want, (dx, dy)


@pytest.mark.parametrize("ka", KINDS)
@pytest.mark.parametrize("kb", KINDS)
def test_the_votes_at_every_shift_are_the_join_s(ka: str, kb: str) -> None:
    _check_votes(120, 128, ka, kb, 9, 7, seed=KINDS.index(ka) * 5 + KINDS.index(kb))


@settings(max_examples=150, deadline=None)
@given(
    h=st.integers(1, 100),
    w=st.integers(1, 120),
    ka=st.sampled_from(KINDS),
    kb=st.sampled_from(KINDS),
    kx=st.integers(0, 12),
    ky=st.integers(0, 12),
    seed=st.integers(0, 2**32 - 1),
)
def test_the_votes_on_random_screens_are_the_join_s(
    h: int, w: int, ka: str, kb: str, kx: int, ky: int, seed: int
) -> None:
    _check_votes(h, w, ka, kb, min(kx, w - 1), min(ky, h - 1), seed)


def _pairs(count: int) -> list[tuple[NDArray[np.int32], NDArray[np.int32]]]:
    game, pick = ToyHopper(seed=1), random.Random(5)
    pairs, before = [], _packed(game.render())
    for _ in range(count):
        for _ in range(4):
            game.step(["right"] + [b for b in BUTTON_NAMES if b != "right" and pick.random() < 0.3])
        after = _packed(game.render())
        pairs.append((after, before))
        before = after
    return pairs


def _boxes(shape: tuple[int, int], i: int) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    va, vb = np.ones(shape, np.bool_), np.ones(shape, np.bool_)
    x, y = 30 + (i * 11) % 180, 50 + (i * 7) % 140
    va[y : y + 16, x : x + 16] = False
    vb[y + 2 : y + 18, x - 3 : x + 13] = False
    return va, vb


@pytest.mark.parametrize("glass", [False, True])
def test_the_hopper_s_shifts_are_the_old_search_s(glass: bool) -> None:
    moved = set()
    for i, (a, b) in enumerate(_pairs(25)):
        va, vb = _boxes(a.shape, i)
        if glass:
            va[:20] = vb[:20] = False
        for rx, ry in ((32, 32), (8, 8), (32, 8)):
            got = _search(a, b, va, vb, rx, ry)
            assert got == _old_search(a, b, va, vb, rx, ry)
        moved.add(got)
    assert len(moved) > 1


def _best(run: Callable[[], object], times: int = 5) -> float:
    best = float("inf")
    for _ in range(times):
        start = time.perf_counter()
        run()
        best = min(best, time.perf_counter() - start)
    return best


def test_a_search_takes_at_most_seven_tenths_of_the_old_time() -> None:
    pairs = _pairs(10)
    masks = [_boxes(a.shape, i) for i, (a, _) in enumerate(pairs)]

    def run(search: Callable[..., tuple[int, int]]) -> None:
        for (a, b), (va, vb) in zip(pairs, masks, strict=True):
            search(a, b, va, vb, 32, 32)

    run(_search)
    run(_old_search)
    new = _best(lambda: run(_search))
    old = _best(lambda: run(_old_search))
    assert new <= 0.7 * old, f"{new * 1000:.1f} ms against {old * 1000:.1f} ms"
