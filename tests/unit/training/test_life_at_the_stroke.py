"""T-1172: a life that goes at the stroke is told from a clock.

On Boss's PC (16 Dec) Bomberman's own life count read "the player could still play
just before it ... so that counts against it" at every fall, and was dropped: the
game takes the life at the fatal touch, and eight steps before that the player was
of course still playing. Now a fall the player could play before is asked about
again at the fall itself, where such a game has just taken the controls away.

The practice hopper takes its life when the dying pause ends. Here the fall is put
where another game has it: at the step the pause begins.
"""

from __future__ import annotations

import pytest

from retro_ai_lab.emulator.fake.toy_hopper import DYING, DYING_FRAMES
from retro_ai_lab.training.earned import (
    CONTROL_AFTER,
    CONTROL_BEFORE,
    DIED,
    GAME_OVER_ANSWER,
    PLAYING,
    Control,
)
from tests.unit.training import test_trial as trial_tests
from tests.unit.training.test_control_at_fall import Counting, ask, lives_falls
from tests.unit.training.test_trial import FRAMES, SPOT, Hopper

hopper = trial_tests.hopper  # the practice game behind a real connection (pytest fixture)


def touches(game: Hopper, move: int, most: int = 400) -> list[int]:
    """The steps, counted from the save, at which a dying pause begins while ``move``
    is held: where a game that takes the life at the touch would take it."""
    game.adapter.load_state(SPOT)
    known = {b.name: b for b in game.adapter.buttons()}
    pressed = [known[name] for name in sorted(game.space.buttons_for(move))]
    found, was = [], game.game.state.mode
    for step in range(1, most + 1):
        game.adapter.step(FRAMES, pressed=pressed)
        mode = game.game.state.mode
        if mode == DYING and was != DYING:
            found.append(step)
        was = mode
    game.adapter.load_state(SPOT)
    return found


def test_a_life_taken_at_the_touch_is_a_life(hopper: Hopper) -> None:
    right = hopper.move("right")
    at = touches(hopper, right)
    assert len(at) == 3 and at[0] > CONTROL_BEFORE
    # The pause outlasts the first point after the fall and is over by the second.
    assert CONTROL_AFTER[0] * FRAMES < DYING_FRAMES < CONTROL_AFTER[1] * FRAMES
    for touch in at[:2]:
        control = ask(hopper, [right] * touch)
        # Eight steps before, the player walked; at the fall the controls are gone.
        assert control == Control(False, CONTROL_AFTER[1])
        assert control.answer == DIED
    # The last life: the controls do not come back.
    control = ask(hopper, [right] * at[2])
    assert control == Control(False, None) and control.answer == GAME_OVER_ANSWER


def test_where_it_asks_for_a_life_taken_at_the_touch(
    hopper: Hopper, monkeypatch: pytest.MonkeyPatch
) -> None:
    right = hopper.move("right")
    touch = touches(hopper, right)[0]
    hopper.adapter.load_state(SPOT)
    saved = hopper.game.snapshot()
    at_spot = hopper.game.state.frame
    counting = Counting(monkeypatch, hopper)
    assert ask(hopper, [right] * touch) == Control(False, CONTROL_AFTER[1])
    assert counting.asked == [
        (at_spot + (touch - CONTROL_BEFORE) * FRAMES, True),  # still walking
        (at_spot + touch * FRAMES, False),  # the fall: the controls are gone
        (at_spot + (touch + CONTROL_AFTER[0]) * FRAMES, False),  # still gone
        (at_spot + (touch + CONTROL_AFTER[1]) * FRAMES, True),  # and back
    ]
    hopper.adapter.load_state(SPOT)
    assert hopper.game.snapshot() == saved


def test_a_fall_played_through_is_still_played_on(hopper: Hopper) -> None:
    right = hopper.move("right")
    first = lives_falls(hopper, [right] * 200)[0]
    # Walking, with nothing lost at the last step: a clock's tick, as far as the
    # question can see.
    for moves in ([right] * (first - 20), [hopper.move()] * 30, [right] * CONTROL_BEFORE):
        control = ask(hopper, moves)
        assert control == Control(True, None) and control.answer == PLAYING


def test_the_practice_games_own_short_pause_still_reads_as_played_on(hopper: Hopper) -> None:
    # Its life goes when the pause ends; a pause over within the question is not seen
    # before the fall, and at the fall the next life has begun.
    right = hopper.move("right")
    hopper.game.dying_frames = 2 * FRAMES
    hopper.adapter.save_state(SPOT)
    first = lives_falls(hopper, [right] * 200)[0]
    assert ask(hopper, [right] * first) == Control(True, None)


def test_the_time_is_kept_between_the_two_questions(hopper: Hopper) -> None:
    right = hopper.move("right")
    touch = touches(hopper, right)[0]
    # In time for the first question and the second, not for the points after.
    times = iter([0.0, 0.0, 0.0, 10.0, 10.0, 10.0, 10.0])
    assert ask(hopper, [right] * touch, seconds=5.0, clock=lambda: next(times)) is None
    # Not in time for the second.
    times = iter([0.0, 0.0, 10.0, 10.0, 10.0])
    assert ask(hopper, [right] * touch, seconds=5.0, clock=lambda: next(times)) is None
    times = iter([0.0] * 10)
    got = ask(hopper, [right] * touch, seconds=5.0, clock=lambda: next(times))
    assert got == Control(False, CONTROL_AFTER[1])
