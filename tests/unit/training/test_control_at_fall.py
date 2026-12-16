"""T-1116: asking the game whether the player could still play just before a value fell.

When a life is lost the game takes the controls away for a moment and gives them
back with the next life; a clock or an enemy's energy falls while the player
still plays. The practice hopper has a dying pause in which nothing listens, and
takes the life when it ends: the question is asked of it through a real connection.
"""

from __future__ import annotations

import pytest

from retro_ai_lab.core import ConfigurationError, EmulatorError
from retro_ai_lab.emulator.fake.toy_hopper import GAME_OVER
from retro_ai_lab.training import earned
from retro_ai_lab.training.earned import (
    CONTROL_AFTER,
    CONTROL_BEFORE,
    DIED,
    GAME_OVER_ANSWER,
    PLAYING,
    Control,
    control_at_fall,
    falls,
)
from tests.unit.training import test_trial as trial_tests
from tests.unit.training.test_trial import FRAMES, LIVES, SPOT, Hopper

hopper = trial_tests.hopper  # the practice game behind a real connection (pytest fixture)

PLAYING_BUTTONS = ("left", "right", "a", "b")


def ask(game: Hopper, moves: list[int], **kw: object) -> Control | None:
    kw.setdefault("frames_per_step", FRAMES)
    kw.setdefault("buttons", PLAYING_BUTTONS)
    slot = kw.pop("slot", SPOT)
    return control_at_fall(game.connection, slot, moves, game.space, **kw)  # type: ignore[arg-type]


def lives_falls(game: Hopper, moves: list[int]) -> tuple[int, ...]:
    return falls(game.connection, SPOT, moves, game.space, frames_per_step=FRAMES, value=LIVES)[0]


class Counting:
    """Stands before ``inputs_matter`` in the question: notes where it was asked and
    what it said."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, game: Hopper) -> None:
        self.real = earned.inputs_matter
        self.game = game
        self.asked: list[tuple[int, bool]] = []  # (the game's frame, the answer)
        monkeypatch.setattr(earned, "inputs_matter", self)

    def __call__(self, connection: object, buttons: object, **kw: object) -> bool:
        said = self.real(connection, buttons, **kw)  # type: ignore[arg-type]
        self.asked.append((self.game.game.state.frame, said))
        return said


def test_a_life_lost_and_the_game_over(hopper: Hopper) -> None:
    right = hopper.move("right")
    fell = lives_falls(hopper, [right] * 200)
    assert len(fell) == 3 and hopper.game.state.mode == GAME_OVER
    first, second, last = fell
    for at in (first, second):
        control = ask(hopper, [right] * at)
        assert control is not None
        assert control.answer == DIED
        assert not control.before
        assert control.back_after == CONTROL_AFTER[0]  # put back at the start at once
    control = ask(hopper, [right] * last)
    assert control == Control(False, None)
    assert control.answer == GAME_OVER_ANSWER


def test_while_the_player_walks(hopper: Hopper) -> None:
    right = hopper.move("right")
    first = lives_falls(hopper, [right] * 200)[0]
    moves = [right] * (first - 20)  # walking towards the gap: nothing fell
    control = ask(hopper, moves)
    assert control == Control(True, None)
    assert control.answer == PLAYING
    assert ask(hopper, moves) == control  # the same save and moves, the same answer
    # Standing still from the start, too.
    assert ask(hopper, [hopper.move()] * 30) == Control(True, None)


def test_the_dying_pause_long_and_short(hopper: Hopper) -> None:
    right = hopper.move("right")
    hopper.game.dying_frames = 255  # the cartridge's longest
    hopper.adapter.save_state(SPOT)
    first = lives_falls(hopper, [right] * 200)[0]
    control = ask(hopper, [right] * first)
    assert control is not None and control.answer == DIED
    # A pause of two steps: 8 steps before the life went, the player still walked.
    # What it cannot tell: such a game reads as one where the player still played.
    hopper.game.dying_frames = 2 * FRAMES
    hopper.adapter.save_state(SPOT)
    first = lives_falls(hopper, [right] * 200)[0]
    control = ask(hopper, [right] * first)
    assert control is not None and control.answer == PLAYING


def test_none_where_it_cannot_tell(hopper: Hopper) -> None:
    right = hopper.move("right")
    first = lives_falls(hopper, [right] * 200)[0]
    assert ask(hopper, [right] * (CONTROL_BEFORE - 1)) is None  # too few moves
    assert ask(hopper, []) is None
    # The time up before the first question.
    times = iter([0.0, 10.0, 10.0, 10.0, 10.0])
    assert ask(hopper, [right] * first, seconds=5.0, clock=lambda: next(times)) is None
    # The time up after "still playing" before the fall: it is asked again at the
    # fall (T-1172), and that is begun only within the time. Not known.
    times = iter([0.0, 0.0, 10.0, 10.0, 10.0])
    got = ask(hopper, [right] * (first - 20), seconds=5.0, clock=lambda: next(times))
    assert got is None
    times = iter([0.0, 0.0, 0.0, 10.0, 10.0])
    got = ask(hopper, [right] * (first - 20), seconds=5.0, clock=lambda: next(times))
    assert got == Control(True, None)
    # The time up after "the controls were gone", before they were seen back: not known.
    times = iter([0.0, 0.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
    assert ask(hopper, [right] * first, seconds=5.0, clock=lambda: next(times)) is None


def test_where_it_asks(hopper: Hopper, monkeypatch: pytest.MonkeyPatch) -> None:
    right = hopper.move("right")
    fell = lives_falls(hopper, [right] * 200)
    hopper.adapter.load_state(SPOT)
    saved = hopper.game.snapshot()
    at_spot = hopper.game.state.frame
    counting = Counting(monkeypatch, hopper)
    # A life lost: once before, once after (the controls back at the first point).
    ask(hopper, [right] * fell[0])
    assert counting.asked == [
        (at_spot + (fell[0] - CONTROL_BEFORE) * FRAMES, False),
        (at_spot + (fell[0] + CONTROL_AFTER[0]) * FRAMES, True),
    ]
    # Still playing: before, and again at the fall (T-1172).
    counting.asked.clear()
    ask(hopper, [right] * 20)
    assert counting.asked == [
        (at_spot + (20 - CONTROL_BEFORE) * FRAMES, True),
        (at_spot + 20 * FRAMES, True),
    ]
    # The game over: before, and at every point after.
    counting.asked.clear()
    ask(hopper, [right] * fell[2])
    assert [frame for frame, _ in counting.asked] == [
        at_spot + (fell[2] - CONTROL_BEFORE) * FRAMES,
        *(at_spot + (fell[2] + after) * FRAMES for after in CONTROL_AFTER),
    ]
    assert not any(said for _, said in counting.asked)
    # The save it started from is as it was.
    hopper.adapter.load_state(SPOT)
    assert hopper.game.snapshot() == saved


def test_what_it_refuses(hopper: Hopper, monkeypatch: pytest.MonkeyPatch) -> None:
    right = hopper.move("right")
    moves = [right] * 20
    for bad in ("", None, 3):
        with pytest.raises(ConfigurationError):
            ask(hopper, moves, slot=bad)
    for bad_moves in (None, "abc", [right, "x"], [right, len(hopper.space)], [True] * 10):
        with pytest.raises(ConfigurationError):
            ask(hopper, bad_moves)  # type: ignore[arg-type]
    for frames in (0, -1, True, 2.5):
        with pytest.raises(ConfigurationError):
            ask(hopper, moves, frames_per_step=frames)
    for buttons in ((), "right", ("right", 3), ("nope",)):
        with pytest.raises(ConfigurationError):
            ask(hopper, moves, buttons=buttons)
    for seconds in (0, -1.0, True, "5"):
        with pytest.raises(ConfigurationError):
            ask(hopper, moves, seconds=seconds)
    with pytest.raises(ConfigurationError):
        ask(hopper, moves, clock=3)

    def broken(*args: object, **kw: object) -> bool:
        raise EmulatorError("the link dropped")

    monkeypatch.setattr(earned, "inputs_matter", broken)
    with pytest.raises(EmulatorError):
        ask(hopper, moves)
