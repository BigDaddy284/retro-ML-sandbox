"""T-1078: telling the things from the backdrop reads each colour plane once.

"Which pixels are not the backdrop's colour" was a comparison of every channel
followed by ``.any(axis=2)``, which numpy does slowly over a last axis of three.
``screen.differs`` compares a plane at a time and joins the answers. It must give
exactly the pixels the old expression gave, here and through every caller.
"""

from __future__ import annotations

import random
import time
from collections import Counter
from collections.abc import Callable, Iterator

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from retro_ai_lab.core import ConfigurationError, Frame
from retro_ai_lab.emulator.fake.toy_hopper import BUTTON_NAMES as HOPPER_BUTTONS
from retro_ai_lab.emulator.fake.toy_hopper import ToyHopper
from retro_ai_lab.emulator.fake.toy_racer import BUTTON_NAMES as RACER_BUTTONS
from retro_ai_lab.emulator.fake.toy_racer import ToyRacer
from retro_ai_lab.observation import objects, sprites, surroundings, tracking
from retro_ai_lab.observation.objects import background_colour
from retro_ai_lab.observation.screen import differs, to_array
from retro_ai_lab.observation.sprites import SpriteTag, SpriteTemplate
from retro_ai_lab.observation.tracking import ObjectTracker


def _old(arr: NDArray[np.uint8], colour: object) -> NDArray[np.bool_]:
    """The expression every caller used before T-1078."""
    result: NDArray[np.bool_] = (arr != np.array(colour, np.uint8)).any(axis=2)
    return result


@settings(max_examples=200, deadline=None)
@given(
    seed=st.integers(0, 2**32 - 1),
    height=st.integers(1, 40),
    width=st.integers(1, 40),
    channels=st.integers(1, 4),
    levels=st.integers(1, 4),
    crop=st.booleans(),
    as_tuple=st.booleans(),
)
def test_the_pixels_are_those_the_old_expression_gave(
    seed: int, height: int, width: int, channels: int, levels: int, crop: bool, as_tuple: bool
) -> None:
    rng = np.random.default_rng(seed)
    arr = (rng.integers(0, levels, (height + 4, width + 4, channels)) * 85).astype(np.uint8)
    # A crop is a view that is not contiguous.
    arr = arr[1 : 1 + height, 2 : 2 + width] if crop else arr[:height, :width].copy()
    colour_array = (rng.integers(0, levels, channels) * 85).astype(np.uint8)
    colour = tuple(int(v) for v in colour_array) if as_tuple else colour_array
    got = differs(arr, colour)
    assert got.dtype == np.bool_
    assert got.shape == (arr.shape[0], arr.shape[1])
    assert np.array_equal(got, _old(arr, colour))


@pytest.mark.parametrize("channels", [1, 3, 4])
def test_one_three_and_four_channels(channels: int) -> None:
    arr = np.zeros((3, 4, channels), np.uint8)
    arr[1, 2, channels - 1] = 9  # differs in the last plane only
    arr[2, 0, 0] = 9  # ... in the first only
    got = differs(arr, (0,) * channels)
    want = np.zeros((3, 4), np.bool_)
    want[1, 2] = want[2, 0] = True
    assert np.array_equal(got, want)


def test_a_colour_of_another_depth_is_refused() -> None:
    arr = np.zeros((2, 2, 3), np.uint8)
    with pytest.raises(ConfigurationError):
        differs(arr, (1, 2))
    with pytest.raises(ConfigurationError):
        differs(arr, (1, 2, 3, 4))


def _frames(game: str, count: int) -> Iterator[Frame]:
    toy: ToyHopper | ToyRacer
    if game == "hopper":
        toy, buttons, held = ToyHopper(seed=4), HOPPER_BUTTONS, ["right"]
    else:
        toy, buttons, held = ToyRacer(seed=4), RACER_BUTTONS, []
    pick = random.Random(3)
    for _ in range(count):
        for _ in range(2):
            toy.step(held + [b for b in buttons if b not in held and pick.random() < 0.3])
        yield toy.render()


def _everything(game: str) -> None:
    """Every caller at work on the practice game's screens."""
    tracker = ObjectTracker()
    for i, frame in enumerate(_frames(game, 40)):
        bg = background_colour(frame)
        objects.find_objects(frame)
        tracker.update(frame)
        for box in ((40, 120, 16, 16), (100 + i, 60, 12, 20), (0, 0, 256, 8)):
            surroundings.read(frame, box, bg)
        side = min(24, frame.width // 2, frame.height // 2)
        x, y = (3 * i) % (frame.width - side), (5 * i) % (frame.height - side)
        SpriteTemplate.from_frame(frame, x, y, side, side, name="t", tag=SpriteTag.OTHER)


@pytest.mark.parametrize("game", ["hopper", "racer"])
def test_every_caller_asks_differs_and_gets_the_old_answer(
    game: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: Counter[str] = Counter()
    for module in (objects, surroundings, tracking, sprites):

        def checked(
            arr: NDArray[np.uint8], colour: object, _name: str = module.__name__
        ) -> NDArray[np.bool_]:
            got = differs(arr, colour)  # type: ignore[arg-type]
            assert np.array_equal(got, _old(arr, colour))
            calls[_name.rsplit(".", 1)[1]] += 1
            return got

        monkeypatch.setattr(module, "differs", checked)
    _everything(game)
    assert calls["objects"] and calls["surroundings"] and calls["sprites"]
    if game == "hopper":
        assert calls["tracking"]  # a mover cut out of the scenery, its backdrop left out


def _best(run: Callable[[], object], times: int = 7) -> float:
    best = float("inf")
    for _ in range(times):
        start = time.perf_counter()
        for _ in range(20):
            run()
        best = min(best, time.perf_counter() - start)
    return best


def test_a_full_screen_takes_at_most_a_quarter_of_the_old_time() -> None:
    frame = next(iter(_frames("hopper", 1)))
    arr = to_array(frame)
    bg = background_colour(frame)
    assert np.array_equal(differs(arr, bg), _old(arr, bg))
    new = _best(lambda: differs(arr, bg))
    old = _best(lambda: _old(arr, bg))
    assert new <= 0.25 * old, f"{new * 50:.3f} ms against {old * 50:.3f} ms"
