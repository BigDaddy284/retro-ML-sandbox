"""T-1082: the camera's last move is tried first.

Where the move the camera made at the last look leaves no pixel that votes
differing on this one, the tracker takes that move without searching every shift
in reach. No shift can leave fewer differing than none, so the search would have
ranked it first too, unless a smaller move fits as well (a level of identical
tiles); the moves read must be the search's.
"""

from __future__ import annotations

import random
from collections.abc import Iterator

import numpy as np
import pytest
from numpy.typing import NDArray

from retro_ai_lab.core import Frame
from retro_ai_lab.emulator.fake import toy_hopper
from retro_ai_lab.emulator.fake.toy_hopper import BUTTON_NAMES as HOPPER_BUTTONS
from retro_ai_lab.emulator.fake.toy_hopper import ToyHopper
from retro_ai_lab.emulator.fake.toy_racer import BUTTON_NAMES as RACER_BUTTONS
from retro_ai_lab.emulator.fake.toy_racer import ToyRacer
from retro_ai_lab.observation import tracking
from retro_ai_lab.observation.tracking import ObjectTracker
from tests.unit.observation.test_tracking import BLACK, BROWN, SKY, level, view


@pytest.fixture
def searched(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int]]:
    """Every whole-screen search the tracker makes, by its answer."""
    answers: list[tuple[int, int]] = []
    real = tracking._search

    def counted(*args: object) -> tuple[int, int]:
        got = real(*args)  # type: ignore[arg-type]
        answers.append(got)
        return got

    monkeypatch.setattr(tracking, "_search", counted)
    return answers


def _follow(world: NDArray[np.uint8], cameras: list[int]) -> tuple[ObjectTracker, list]:
    tracker = ObjectTracker(max_shift=32)
    reads = []
    for i, camera in enumerate(cameras):
        tracker.update(view(world, camera, [], i))
        reads.append(tracker.scroll)
    return tracker, reads


def test_a_steady_scroll_is_searched_for_once(searched: list[tuple[int, int]]) -> None:
    cameras = [0, 6, 12, 18, 24, 30, 36, 42]
    tracker, reads = _follow(level(), cameras)
    assert reads == [(0, 0)] + [(6, 0)] * 7
    assert searched == [(6, 0)]  # the first move only; the others are the last move again
    assert tracker.searches == 7  # every look still needed its move measured
    assert tracker.camera == (42, 0)


def test_a_change_of_speed_is_searched_for(searched: list[tuple[int, int]]) -> None:
    cameras = [0, 16, 32, 40, 48, 56, 59, 62]
    _, reads = _follow(level(), cameras)
    assert reads == [(0, 0), (16, 0), (16, 0), (8, 0), (8, 0), (8, 0), (3, 0), (3, 0)]
    # Searched at the first move and wherever the move changed: the last move, not the
    # one before it, is the one tried.
    assert searched == [(16, 0), (8, 0), (3, 0)]


def test_a_camera_that_stops_is_read_as_still(searched: list[tuple[int, int]]) -> None:
    cameras = [0, 10, 20, 30, 30, 30, 40]
    _, reads = _follow(level(), cameras)
    assert reads == [(0, 0), (10, 0), (10, 0), (10, 0), (0, 0), (0, 0), (10, 0)]
    assert searched == [(10, 0), (10, 0)]  # after the stop the last move is none


def tiles(width: int = 1024) -> NDArray[np.uint8]:
    """A level of identical 16-pixel tiles and nothing else: every 16 pixels alike."""
    a = np.zeros((240, width, 3), np.uint8)
    a[:] = SKY
    for x0 in range(0, width, 16):
        a[120:240, x0 : x0 + 16] = BROWN
        a[120:240, x0] = BLACK
        a[124, x0 + 3 : x0 + 9] = BLACK  # the same mark on every tile
    return a


def test_identical_tiles_that_stop_are_read_as_still(searched: list[tuple[int, int]]) -> None:
    # A move of a whole tile shows nothing; a stop shows nothing either.
    cameras = [0, 5, 10, 10, 10, 15]
    _, reads = _follow(tiles(), cameras)
    assert reads[3:5] == [(0, 0), (0, 0)]
    assert all(r in ((0, 0), (5, 0), (-11, 0)) for r in reads)


def test_a_cut_is_searched_for_as_before(searched: list[tuple[int, int]]) -> None:
    world = level(2048)
    tracker = ObjectTracker(max_shift=32)
    for i, camera in enumerate([0, 8, 16, 1500]):
        tracker.update(view(world, camera, [], i))
    assert len(searched) == 2  # the first move, and the cut (the last move fits nothing)
    assert tracker.scroll != (8, 0)


def test_a_screen_with_nothing_to_vote_is_not_shortcut(
    searched: list[tuple[int, int]],
) -> None:
    world = level()
    tracker = ObjectTracker(max_shift=32)
    tracker.update(view(world, 0, [], 0))
    tracker.update(view(world, 7, [], 1))
    assert tracker.scroll == (7, 0)
    # Everything left out (a player box over the whole screen): nothing votes.
    tracker.update(view(world, 14, [], 2), hide=(0, 0, 256, 240))
    assert tracker.scroll == (0, 0)
    assert searched == [(7, 0)]


def test_the_last_move_is_tried_only_within_reach(
    monkeypatch: pytest.MonkeyPatch, searched: list[tuple[int, int]]
) -> None:
    world = level()
    tracker = ObjectTracker(max_shift=32)
    for i, camera in enumerate([0, 20, 40]):
        tracker.update(view(world, camera, [], i))
    assert searched == [(20, 0)]
    tracker._max_shift = 16  # the reach shrinks below the last move
    tracker.update(view(world, 60, [], 3))
    assert len(searched) == 2  # searched, not taken from beyond the reach


def test_the_shortcut_needs_every_vote_to_agree(searched: list[tuple[int, int]]) -> None:
    world = level()
    tracker = ObjectTracker(max_shift=32)
    tracker.update(view(world, 0, [], 0))
    tracker.update(view(world, 9, [], 1))
    after = view(world, 18, [], 2)
    pixels = np.frombuffer(after.pixels, np.uint8).reshape(240, 256, 3).copy()
    pixels[60, 100] = (1, 2, 3)  # one pixel the last move does not explain
    tracker.update(Frame(256, 240, 3, pixels.tobytes(), number=2))
    assert len(searched) == 2
    assert tracker.scroll == (9, 0)


# ------------------------------------------------------------ the practice games


def _hard(number: int) -> tuple:
    """The practice hopper's hard levels: a walker before every gap there is room for."""
    gaps, walls, walkers, coins = REAL_LEVEL(number)
    extra = []
    for first, _wide in gaps:
        low = (first - 4) * toy_hopper.TILE
        high = first * toy_hopper.TILE - toy_hopper.WALKER_SIZE
        clash = any(not (high + 14 < a or b + 14 < low) for a, b in walkers)
        wall = any(first - 5 <= w <= first for w in walls)
        if not clash and not wall and first - 4 > 8:
            extra.append((low, high))
    return gaps, walls, tuple(sorted((*walkers, *extra))), coins


REAL_LEVEL = toy_hopper._level


def _frames(game: str, seed: int, count: int) -> Iterator[Frame]:
    toy: ToyHopper | ToyRacer
    if game == "racer":
        toy, buttons, held = ToyRacer(seed=seed), RACER_BUTTONS, []
    else:
        toy, buttons, held = ToyHopper(seed=seed), HOPPER_BUTTONS, ["right"]
    pick = random.Random(seed)
    for i in range(count):
        for k in range(4):  # as far apart as the eyes' looks on the bench: eight frames
            if held:  # right, with a jump now and then
                toy.step(held + (["a"] if ((4 * i + k) // 10) % 2 else []))
            else:
                toy.step([b for b in buttons if pick.random() < 0.3])
        yield toy.render()


def _player(frame: Frame) -> tuple[int, int, int, int] | None:
    """The hopper's player box as the eyes hand it to the camera watch, from its colour."""
    pixels = np.frombuffer(frame.pixels, np.uint8).reshape(frame.height, frame.width, 3)
    ys, xs = np.nonzero(np.all(pixels == np.array(toy_hopper.PLAYER, np.uint8), axis=2))
    if not len(xs):
        return None
    x0, y0 = int(xs.min()) - 1, int(ys.min()) - 1
    return x0, y0, int(xs.max()) + 2 - x0, int(ys.max()) + 2 - y0


@pytest.mark.parametrize(
    ("game", "seed"),
    [("hopper", 0), ("hopper", 3), ("hard", 1), ("hard", 5), ("racer", 2), ("racer", 7)],
)
def test_every_shortcut_is_the_search_s_answer(
    game: str, seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    if game == "hard":
        monkeypatch.setattr(toy_hopper, "_level", _hard)
    taken: list[tuple[tuple[int, int], tuple[int, int]]] = []
    real = tracking._mismatch

    def watched(a, b, va, vb, dx, dy):  # type: ignore[no-untyped-def]
        got = real(a, b, va, vb, dx, dy)
        if got == 0.0 and (dx, dy) != (0, 0) and watching["on"]:
            reach = watching["reach"]
            taken.append(((dx, dy), tracking._search(a, b, va, vb, *reach)))
        return got

    watching: dict = {"on": False, "reach": (0, 0)}
    real_sighted = ObjectTracker._sighted_move

    def sighted(self, a, b, va, vb, telling, reach):  # type: ignore[no-untyped-def]
        watching["on"], watching["reach"] = True, reach
        try:
            return real_sighted(self, a, b, va, vb, telling, reach)
        finally:
            watching["on"] = False

    monkeypatch.setattr(tracking, "_mismatch", watched)
    monkeypatch.setattr(ObjectTracker, "_sighted_move", sighted)
    tracker = ObjectTracker(max_shift=32)  # the eyes' reach (LOOK_SHIFT)
    for frame in _frames("racer" if game == "racer" else "hopper", seed, 60):
        tracker.update(frame, hide=_player(frame) if game != "racer" else None)
    shortcuts = [(last, search) for last, search in taken]
    if game != "racer":
        assert shortcuts, "the hopper's camera kept a move and the shortcut was never taken"
    assert all(last == search for last, search in shortcuts), shortcuts
