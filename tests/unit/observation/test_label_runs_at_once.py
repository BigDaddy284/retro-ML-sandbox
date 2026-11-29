"""T-1076: the connected areas of a mask, found with every row's runs at once.

``objects._label`` used to walk a mask a row at a time. It now finds every
row's runs together and paints them in one pass. The answers must be exactly
the old ones, numbering included, because the camera watch goes through the
areas in number order and teaches its catalogue in that order. The old loop is
copied here as it was, so each new answer is checked against it.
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

from retro_ai_lab.emulator.fake.toy_hopper import BUTTON_NAMES as HOPPER_BUTTONS
from retro_ai_lab.emulator.fake.toy_hopper import ToyHopper
from retro_ai_lab.emulator.fake.toy_racer import BUTTON_NAMES as RACER_BUTTONS
from retro_ai_lab.emulator.fake.toy_racer import ToyRacer
from retro_ai_lab.observation.objects import _dilate, _foreground, _label


def _old_label(mask: NDArray[np.bool_]) -> tuple[NDArray[np.int32], int]:
    """``objects._label`` as it was before T-1076, a row at a time."""
    height = mask.shape[0]
    labels = np.zeros(mask.shape, np.int32)
    parent: list[int] = [0]

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    previous: list[tuple[int, int, int]] = []
    padded = np.zeros(mask.shape[1] + 2, np.int8)
    for y in range(height):
        padded[1:-1] = mask[y]
        edges = np.flatnonzero(np.diff(padded))
        current: list[tuple[int, int, int]] = []
        for start, stop in zip(edges[::2], edges[1::2], strict=True):
            s, e = int(start), int(stop)
            label = 0
            for ps, pe, pl in previous:
                if ps <= e and pe >= s:
                    root = find(pl)
                    if label == 0:
                        label = root
                    elif root != label:
                        parent[root] = label
            if label == 0:
                label = len(parent)
                parent.append(label)
            current.append((s, e, label))
            labels[y, s:e] = label
        previous = current
    roots = np.array([find(i) for i in range(len(parent))], np.int32)
    unique = np.unique(roots[1:]) if len(parent) > 1 else np.array([], np.int32)
    renumber = np.zeros(len(parent), np.int32)
    renumber[unique] = np.arange(1, len(unique) + 1, dtype=np.int32)
    return renumber[roots][labels], len(unique)


def _same(mask: NDArray[np.bool_]) -> None:
    new, count = _label(mask)
    old, old_count = _old_label(mask)
    assert count == old_count
    assert new.dtype == old.dtype == np.int32
    assert new.shape == mask.shape
    assert np.array_equal(new, old)


@settings(max_examples=300, deadline=None)
@given(
    height=st.integers(1, 48),
    width=st.integers(1, 48),
    density=st.floats(0.0, 1.0),
    dilate=st.booleans(),
    seed=st.integers(0, 2**32 - 1),
)
def test_the_areas_are_those_the_row_loop_found(
    height: int, width: int, density: float, dilate: bool, seed: int
) -> None:
    mask = np.random.default_rng(seed).random((height, width)) < density
    _same(_dilate(mask) if dilate else mask)


@pytest.mark.parametrize(
    "mask",
    [
        np.zeros((1, 1), np.bool_),
        np.ones((1, 1), np.bool_),
        np.zeros((7, 9), np.bool_),
        np.ones((7, 9), np.bool_),
        np.array([[True, False, True, True, False, True]]),
        np.array([[True], [False], [True], [True], [False], [True]]),
        np.eye(6, dtype=np.bool_),  # one diagonal line: one area
        np.eye(6, dtype=np.bool_)[::-1],  # the other diagonal
        np.array([[1, 0, 1], [0, 1, 0], [1, 0, 1]], np.bool_),  # an X: one area
        np.array([[1, 0, 1], [1, 0, 1], [1, 1, 1]], np.bool_),  # a U: two runs joined below
        np.array([[1, 1, 1], [1, 0, 1], [1, 0, 1]], np.bool_),  # an n: one run split below
        np.array([[1, 0, 0, 1], [0, 0, 0, 0], [1, 0, 0, 1]], np.bool_),  # four apart
        np.array([[1, 1, 0, 0, 1, 1], [0, 0, 0, 0, 0, 0], [0, 1, 1, 1, 1, 0]], np.bool_),
        np.array([[0, 0, 1, 0, 1, 0, 1, 0, 1], [1, 1, 1, 1, 1, 1, 1, 1, 1]], np.bool_),  # a comb
        np.array([[1, 0, 1, 0, 1, 0, 1], [0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1]], np.bool_),
    ],
    ids=lambda m: f"{m.shape[0]}x{m.shape[1]}:{int(m.sum())}",
)
def test_edge_shapes_are_those_the_row_loop_found(mask: NDArray[np.bool_]) -> None:
    _same(mask)


def test_rows_with_nothing_between_parts_do_not_join_them() -> None:
    mask = np.zeros((5, 4), np.bool_)
    mask[0, 1] = mask[2, 1] = mask[4, 1] = True
    labels, count = _label(mask)
    assert count == 3
    assert [int(labels[y, 1]) for y in (0, 2, 4)] == [1, 2, 3]


def test_a_spiral_is_one_area_numbered_one() -> None:
    mask = np.zeros((11, 11), np.bool_)
    mask[0, :] = mask[:, 10] = mask[10, :] = mask[2:, 0] = True
    mask[2, 0:9] = mask[2:9, 8] = mask[8, 2:9] = mask[4:9, 2] = True
    mask[4, 2:7] = mask[4:7, 6] = True
    labels, count = _label(mask)
    assert count == 1
    assert set(np.unique(labels[mask]).tolist()) == {1}
    assert not labels[~mask].any()
    _same(mask)


def _screens(
    game: ToyHopper | ToyRacer, buttons: tuple[str, ...], frames: int
) -> list[NDArray[np.bool_]]:
    pick = random.Random(7)
    masks: list[NDArray[np.bool_]] = []
    for i in range(frames * 6):
        game.step([b for b in buttons if pick.random() < 0.3])
        if i % 6 == 0:
            _, fg = _foreground(game.render(), None)
            masks.append(_dilate(fg))
    return masks


@pytest.mark.parametrize("game", ["hopper", "racer"])
def test_the_practice_games_screens_are_labelled_as_before(game: str) -> None:
    if game == "hopper":
        masks = _screens(ToyHopper(seed=3), HOPPER_BUTTONS, 20)
    else:
        masks = _screens(ToyRacer(seed=3), RACER_BUTTONS, 20)
    assert any(_old_label(m)[1] > 2 for m in masks)  # screens with several things on
    for mask in masks:
        _same(mask)


def _best(run: Callable[[], object], times: int = 7) -> float:
    best = float("inf")
    for _ in range(times):
        start = time.perf_counter()
        run()
        best = min(best, time.perf_counter() - start)
    return best


def test_a_full_screen_takes_at_most_six_tenths_of_the_old_time() -> None:
    mask = _dilate(np.random.default_rng(11).random((240, 256)) < 0.02)
    _same(mask)
    _label(mask)
    _old_label(mask)  # both warmed up
    new = _best(lambda: _label(mask))
    old = _best(lambda: _old_label(mask))
    assert new <= 0.6 * old, f"{new * 1000:.2f} ms against {old * 1000:.2f} ms"
