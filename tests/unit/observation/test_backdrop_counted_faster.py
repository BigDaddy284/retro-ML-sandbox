"""T-1083: the backdrop's colour is counted in less time.

``background_colour`` is the commonest colour of a screen, ties to the lowest
colour value. It packed each pixel's channels into a 64-bit number and sorted
them all. Now every fourth pixel each way names the commonest few colours, which
are counted on the whole screen until one has more pixels than all the colours not
yet counted (none can then beat or tie it); failing that, every pixel is counted,
packed into 32 bits. The answer must be exactly the old one either way.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Iterator

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from retro_ai_lab.core import Frame
from retro_ai_lab.emulator.fake.toy_hopper import BUTTON_NAMES as HOPPER_BUTTONS
from retro_ai_lab.emulator.fake.toy_hopper import ToyHopper
from retro_ai_lab.emulator.fake.toy_racer import BUTTON_NAMES as RACER_BUTTONS
from retro_ai_lab.emulator.fake.toy_racer import ToyRacer
from retro_ai_lab.observation import objects
from retro_ai_lab.observation.objects import background_colour
from retro_ai_lab.observation.screen import to_array


def _old(frame: Frame) -> tuple[int, ...]:
    """``background_colour`` as it was before T-1083."""
    arr = to_array(frame).reshape(-1, frame.channels).astype(np.int64)
    packed = arr[:, 0].copy()
    for ch in range(1, frame.channels):
        packed = (packed << 8) | arr[:, ch]
    colours, counts = np.unique(packed, return_counts=True)
    value = int(colours[int(np.argmax(counts))])
    return tuple((value >> (8 * (frame.channels - 1 - ch))) & 0xFF for ch in range(frame.channels))


def _frame(pixels: np.ndarray) -> Frame:
    h, w, c = pixels.shape
    return Frame(w, h, c, np.ascontiguousarray(pixels, np.uint8).tobytes())


@settings(max_examples=400, deadline=None)
@given(
    seed=st.integers(0, 2**32 - 1),
    h=st.integers(1, 30),
    w=st.integers(1, 30),
    channels=st.sampled_from([1, 3, 4]),
    colours=st.integers(1, 600),
)
def test_the_colour_is_the_old_one(seed: int, h: int, w: int, channels: int, colours: int) -> None:
    rng = np.random.default_rng(seed)
    palette = rng.integers(0, 256, (colours, channels), dtype=np.uint8)
    frame = _frame(palette[rng.integers(0, colours, (h, w))])
    got = background_colour(frame)
    assert got == _old(frame)
    assert len(got) == channels and all(isinstance(v, int) for v in got)


@pytest.mark.parametrize("channels", [1, 3, 4])
def test_a_tie_goes_to_the_lower_colour(channels: int) -> None:
    low, high = np.full(channels, 10, np.uint8), np.full(channels, 200, np.uint8)
    pixels = np.empty((2, 4, channels), np.uint8)
    pixels[:, :2], pixels[:, 2:] = high, low  # as many of each, the higher drawn first
    assert background_colour(_frame(pixels)) == tuple([10] * channels) == _old(_frame(pixels))


def test_a_first_byte_of_128_or_more_sorts_above_the_others() -> None:
    # Two four-channel colours as common as each other: (200, 0, 0, 0) is the higher
    # value, so (1, 2, 3, 4) wins the tie, as it did when every colour was 64 bits.
    pixels = np.empty((2, 2, 4), np.uint8)
    pixels[0] = (200, 0, 0, 0)
    pixels[1] = (1, 2, 3, 4)
    assert background_colour(_frame(pixels)) == (1, 2, 3, 4) == _old(_frame(pixels))
    pixels[1, 1] = (200, 0, 0, 0)  # now the high one is commoner
    assert background_colour(_frame(pixels)) == (200, 0, 0, 0) == _old(_frame(pixels))


def test_every_channel_counts() -> None:
    pixels = np.zeros((3, 3, 3), np.uint8)
    pixels[:2, :, 2] = 7  # differs only in the last channel: six of (0, 0, 7)
    assert background_colour(_frame(pixels)) == (0, 0, 7)


@pytest.mark.parametrize(("channels", "plane"), [(3, 1), (3, 2), (4, 0), (4, 3)])
def test_colours_told_apart_by_one_channel_are_counted_apart(channels: int, plane: int) -> None:
    # The sampled corner is a colour that differs from the backdrop in one channel only,
    # and it is the rarer one: counting it must not count the backdrop with it.
    pixels = np.zeros((4, 4, channels), np.uint8)
    pixels[0, :] = 0
    pixels[0, :, plane] = 7  # five of the rare colour, the sampled corner among them
    pixels[1, 0, plane] = 7
    assert background_colour(_frame(pixels)) == tuple([0] * channels) == _old(_frame(pixels))


def test_a_colour_the_sample_misses_is_still_found() -> None:
    # The commonest colour lies only on rows the every-fourth-pixel look skips: the
    # few it names cannot be shown to win, so every pixel is counted.
    pixels = np.zeros((16, 16, 3), np.uint8)
    pixels[:, :] = (50, 50, 50)
    pixels[1::4] = pixels[2::4] = (9, 9, 9)  # 128 pixels, none of them sampled
    pixels[0::4, :4] = (60, 60, 60)
    assert background_colour(_frame(pixels)) == (9, 9, 9) == _old(_frame(pixels))


def _counting(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    sizes: list[int] = []
    real = objects._packed_colours

    def counted(arr: np.ndarray) -> np.ndarray:
        sizes.append(arr.shape[0] * arr.shape[1])
        return real(arr)

    monkeypatch.setattr(objects, "_packed_colours", counted)
    return sizes


def test_a_screen_with_a_clear_backdrop_is_not_sorted(monkeypatch: pytest.MonkeyPatch) -> None:
    sizes = _counting(monkeypatch)
    frames = list(_frames("hopper", 20)) + list(_frames("racer", 20))
    for frame in frames:
        assert background_colour(frame) == _old(frame)
    # Only the every-fourth-pixel look was packed: the shortcut held on every screen.
    assert len(sizes) == len(frames)
    assert all(size <= ((240 + 3) // 4) * ((256 + 3) // 4) for size in sizes)


def test_a_screen_with_no_clear_backdrop_is_counted_in_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sizes = _counting(monkeypatch)
    rng = np.random.default_rng(5)
    palette = rng.integers(0, 256, (40, 3), dtype=np.uint8)
    frame = _frame(palette[rng.integers(0, 40, (64, 64))])  # forty colours, none ahead
    assert background_colour(frame) == _old(frame)
    assert sizes == [16 * 16, 64 * 64]


def _frames(game: str, count: int) -> Iterator[Frame]:
    toy: ToyHopper | ToyRacer
    if game == "hopper":
        toy, buttons, held = ToyHopper(seed=8), HOPPER_BUTTONS, ["right"]
    else:
        toy, buttons, held = ToyRacer(seed=8), RACER_BUTTONS, []
    pick = random.Random(2)
    for _ in range(count):
        for _ in range(4):
            toy.step(held + [b for b in buttons if b not in held and pick.random() < 0.3])
        yield toy.render()


@pytest.mark.parametrize("game", ["hopper", "racer"])
def test_the_practice_games_backdrops_are_as_before(game: str) -> None:
    for frame in _frames(game, 40):
        assert background_colour(frame) == _old(frame)


def _best(run: Callable[[], object], times: int = 7) -> float:
    best = float("inf")
    for _ in range(times):
        start = time.perf_counter()
        for _ in range(20):
            run()
        best = min(best, time.perf_counter() - start)
    return best


def test_a_hopper_screen_takes_at_most_six_tenths_of_the_old_time() -> None:
    frame = list(_frames("hopper", 10))[-1]
    assert background_colour(frame) == _old(frame)
    new = _best(lambda: background_colour(frame))
    old = _best(lambda: _old(frame))
    assert new <= 0.6 * old, f"{new * 50:.3f} ms against {old * 50:.3f} ms"
