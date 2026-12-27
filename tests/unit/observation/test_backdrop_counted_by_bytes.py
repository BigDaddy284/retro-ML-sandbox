"""T-1273: the pixels of a colour are counted exactly, wherever they stand.

A count that comes out short gives the right colour all the same, as every pixel is then
counted the slow way: only the time shows it. So these ask for the slow way not to be taken.
"""

from __future__ import annotations

import numpy as np
import pytest

from retro_ai_lab.observation.objects import background_colour
from tests.unit.observation.test_backdrop_counted_faster import _counting, _frame, _old


@pytest.mark.parametrize("channels", [1, 3, 4])
@pytest.mark.parametrize("width", [1, 3, 9])
def test_every_pixel_is_counted_the_last_one_too(
    monkeypatch: pytest.MonkeyPatch, channels: int, width: int
) -> None:
    sizes = _counting(monkeypatch)
    backdrop = np.arange(7, 7 + channels, dtype=np.uint8)  # no two bytes of it alike
    pixels = np.empty((3, width, channels), np.uint8)
    pixels[:] = backdrop
    other = 3 * width // 2  # one pixel fewer than the backdrop's, or two
    pixels.reshape(-1, channels)[1 : 1 + other] = 200
    assert background_colour(_frame(pixels)) == tuple(backdrop.tolist()) == _old(_frame(pixels))
    assert len(sizes) == 1  # the every-fourth-pixel look, and no count of the whole screen


def test_a_colour_that_begins_inside_a_pixel_is_not_one(monkeypatch: pytest.MonkeyPatch) -> None:
    # Read from its second byte on, a row of (1, 2, 3) holds (2, 3, 1) nearly as often.
    pixels = np.empty((8, 8, 3), np.uint8)
    pixels[:] = (1, 2, 3)
    pixels[::4, ::4] = (2, 3, 1)  # all that the every-fourth-pixel look sees
    assert background_colour(_frame(pixels)) == (1, 2, 3) == _old(_frame(pixels))
