"""T-1083: the backdrop's colour is counted in less time.

``background_colour`` is the commonest colour of a screen, ties to the lowest
colour value. It packed each pixel's channels into a 64-bit number and counted
those; it now packs them in place into a 32-bit one, as many bits as four
channels need. The answer must be exactly the old one.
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
