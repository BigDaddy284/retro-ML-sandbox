"""T-1080: a screen's colours are packed once a look.

The camera watch turns each screen into one number a pixel (its channels packed)
to compare pixels in one go. It did that five times a look, on two screens, one
of them packed already the look before. It now keeps the packing of this screen
and the last, and a packing shifts the channels in place. The numbers must be
exactly the old ones.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterator

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from retro_ai_lab.core import Frame
from retro_ai_lab.emulator.fake.toy_hopper import BUTTON_NAMES as HOPPER_BUTTONS
from retro_ai_lab.emulator.fake.toy_hopper import ToyHopper
from retro_ai_lab.emulator.fake.toy_racer import BUTTON_NAMES as RACER_BUTTONS
from retro_ai_lab.emulator.fake.toy_racer import ToyRacer
from retro_ai_lab.observation import signature, tracking
from retro_ai_lab.observation.screen import to_array
from retro_ai_lab.observation.tracking import ObjectTracker


def _old(frame: Frame, dtype: type[np.signedinteger]) -> NDArray[np.signedinteger]:
    """Both packers as they were before T-1080: every channel widened first."""
    arr = to_array(frame).astype(dtype)
    out = arr[..., 0].copy()
    for ch in range(1, frame.channels):
        out = (out << 8) | arr[..., ch]
    return out


def _frame(rng: np.random.Generator, h: int, w: int, channels: int, number: int = 0) -> Frame:
    pixels = rng.integers(0, 256, (h, w, channels), dtype=np.uint8)
    return Frame(w, h, channels, pixels.tobytes(), number)


@settings(max_examples=200, deadline=None)
@given(
    seed=st.integers(0, 2**32 - 1),
    h=st.integers(1, 30),
    w=st.integers(1, 30),
    channels=st.sampled_from([1, 3, 4]),
)
def test_both_packers_give_the_old_numbers(seed: int, h: int, w: int, channels: int) -> None:
    frame = _frame(np.random.default_rng(seed), h, w, channels)
    for packer, dtype in ((tracking._packed, np.int32), (signature._packed, np.int64)):
        got = packer(frame)
        want = _old(frame, dtype)
        assert got.dtype == want.dtype == dtype
        assert got.shape == (h, w)
        assert np.array_equal(got, want)


@pytest.mark.parametrize("channels", [1, 3, 4])
def test_every_byte_value_in_every_channel(channels: int) -> None:
    values = np.arange(256, dtype=np.uint8)
    for ch in range(channels):
        pixels = np.zeros((1, 256, channels), np.uint8)
        pixels[0, :, ch] = values
        pixels[0, :, (ch + 1) % channels] = values[::-1]  # the others not empty
        frame = Frame(256, 1, channels, pixels.tobytes())
        assert np.array_equal(tracking._packed(frame), _old(frame, np.int32))
        assert np.array_equal(signature._packed(frame), _old(frame, np.int64))
    if channels == 4:  # the first byte lands in the sign bit, as before
        frame = Frame(1, 1, 4, bytes([255, 1, 2, 3]))
        assert int(tracking._packed(frame)[0, 0]) == int(_old(frame, np.int32)[0, 0]) < 0


def _frames(game: str, count: int) -> Iterator[Frame]:
    toy: ToyHopper | ToyRacer
    if game == "hopper":
        toy, buttons, held = ToyHopper(seed=2), HOPPER_BUTTONS, ["right"]
    else:
        toy, buttons, held = ToyRacer(seed=2), RACER_BUTTONS, []
    pick = random.Random(9)
    for _ in range(count):
        for _ in range(2):
            toy.step(held + [b for b in buttons if b not in held and pick.random() < 0.3])
        yield toy.render()


def _counting(monkeypatch: pytest.MonkeyPatch) -> Counter[int]:
    """Patch the watch's packer to count its calls by screen and check its answers."""
    calls: Counter[int] = Counter()
    real = tracking._packed

    def counted(frame: Frame) -> NDArray[np.int32]:
        calls[id(frame)] += 1
        return real(frame)

    monkeypatch.setattr(tracking, "_packed", counted)
    return calls


@pytest.mark.parametrize("game", ["hopper", "racer"])
def test_the_watch_packs_each_screen_once(game: str, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _counting(monkeypatch)
    tracker = ObjectTracker()
    frames = list(_frames(game, 40))  # all kept alive, so no id is used twice
    for frame in frames:
        tracker.update(frame)
    assert calls, "the watch packed nothing"
    assert max(calls.values()) == 1, calls.most_common(3)
    assert set(calls) <= {id(f) for f in frames}
    if game == "hopper":  # the camera moved, so the last screen was wanted again
        assert len(calls) == len(frames)


def test_the_packing_handed_out_cannot_be_written(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[NDArray[np.int32]] = []
    real = ObjectTracker._pack

    def watched(self: ObjectTracker, frame: Frame) -> NDArray[np.int32]:
        out = real(self, frame)
        seen.append(out)
        return out

    monkeypatch.setattr(ObjectTracker, "_pack", watched)
    tracker = ObjectTracker()
    for frame in _frames("hopper", 10):
        tracker.update(frame)
    assert seen
    for packed in seen:
        assert not packed.flags.writeable
        with pytest.raises(ValueError):
            packed[0, 0] = 1


def test_the_same_pixels_in_another_screen_are_packed_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _counting(monkeypatch)
    tracker = ObjectTracker()
    frames = list(_frames("hopper", 6))
    twins = [Frame(f.width, f.height, f.channels, bytes(f.pixels), f.number) for f in frames]
    for frame, twin in zip(frames, twins, strict=True):
        tracker.update(frame)
        tracker.update(twin)
    assert all(calls[id(f)] == 1 for f in frames + twins)


def test_a_reset_forgets_the_packings(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _counting(monkeypatch)
    tracker = ObjectTracker()
    frames = list(_frames("hopper", 4))
    for frame in frames:
        tracker.update(frame)
    before = calls[id(frames[-1])]
    tracker.reset()
    assert not tracker._packings
    tracker.update(frames[-1])
    tracker.update(frames[0])  # the screen before is packed again, not taken from a reset
    assert calls[id(frames[-1])] == before + 1
    assert calls[id(frames[0])] == 2


def test_the_watch_keeps_at_most_two_packings() -> None:
    tracker = ObjectTracker()
    for frame in _frames("hopper", 12):
        tracker.update(frame)
        assert len(tracker._packings) <= 2
        assert all(f is frame or f is tracker._previous for f, _ in tracker._packings)


@pytest.mark.parametrize("game", ["hopper", "racer"])
def test_the_watch_sees_what_it_saw_before(game: str) -> None:
    """The same tracks and camera as a watch packing every time, look by look."""
    every_time = ObjectTracker()
    once = ObjectTracker()
    for frame in _frames(game, 30):
        every_time._packings.clear()  # forgets every packing before each look
        a = every_time.update(frame)
        b = once.update(frame)
        assert a == b
        assert every_time.camera == once.camera
