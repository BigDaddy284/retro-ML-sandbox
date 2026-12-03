"""T-1107: asking the game whether a value fell whatever was played.

On Boss's PC the AI took a clock in Batman for its life count: two bytes that
count down one every 24 steps in play, the same step whatever is pressed. Here the
practice hopper is given such a countdown, in a byte of its memory that is noise
otherwise, and the game is asked about it and about its own life count.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import pytest

from retro_ai_lab.core import ConfigurationError, EmulatorError
from retro_ai_lab.emulator.fake import toy_hopper
from retro_ai_lab.emulator.fake.toy_hopper import DYING, GAME_OVER, LAYOUT, ToyHopper
from retro_ai_lab.learning.actions import ActionSpace
from retro_ai_lab.training import earned
from retro_ai_lab.training.earned import FALLS, Fall, falls, fell_anyway
from retro_ai_lab.understanding.knowledge import Variable, VariableKind
from tests.unit.training import test_trial as trial_tests
from tests.unit.training.test_earned import walk_on
from tests.unit.training.test_trial import FRAMES, LIVES, SPOT, Hopper

PERIOD = 40  # frames between two ticks of the countdown: ten steps
COUNT = LAYOUT.noise + 3  # the last of the noise bytes
COUNTDOWN = Variable("countdown", "ram", COUNT, kind=VariableKind.LIVES)
FUEL = LAYOUT.noise + 2  # the one before it; and the one before that its sixteenths
GAUGE = Variable("fuel", "ram", FUEL, kind=VariableKind.LIVES)


class CountdownHopper(ToyHopper):
    """The practice hopper with a clock in its memory, as Batman's: it counts down
    8 to 0 one every ``PERIOD`` frames and starts again at 8, whatever happens.

    A fuel gauge beside it counts down the same way, twice as fast while the player
    moves: it falls whatever is played, but not at the same steps."""

    def _write_noise(self) -> None:
        ram = self._ram
        part, fuel = ram[FUEL - 1], ram[FUEL]  # (before the noise is written over them)
        super()._write_noise()
        frame = self._u16(LAYOUT.frame)
        ram[COUNT] = 8 - (frame // PERIOD) % 9
        part += 2 if ram[LAYOUT.vx] else 1
        if part >= PERIOD:
            part -= PERIOD
            fuel = fuel - 1 if fuel else 8
        ram[FUEL - 1], ram[FUEL] = part, fuel


@pytest.fixture
def game(hopper: Hopper) -> Iterator[Hopper]:
    played = CountdownHopper(0)
    hopper.adapter._game = played
    hopper.game = played
    hopper.adapter.save_state(SPOT)
    yield hopper


hopper = trial_tests.hopper  # the practice game behind a real connection (pytest fixture)


def ask(game: Hopper, value: Variable, length: int, **kw: object) -> Fall | None:
    kw.setdefault("frames_per_step", FRAMES)
    space = kw.pop("space", game.space)
    slot = kw.pop("slot", SPOT)
    return fell_anyway(game.connection, slot, length, space, value=value, **kw)  # type: ignore[arg-type]


def falls_of(
    game: Hopper, value: Variable, moves: Sequence[int], slot: str = SPOT
) -> tuple[int, ...]:
    return falls(game.connection, slot, moves, game.space, frames_per_step=FRAMES, value=value)[0]


def test_the_countdown_is_as_batmans_was(game: Hopper) -> None:
    """It falls by one at the same steps whatever is held; the life count does not."""
    still, right = game.move(), game.move("right")
    assert game.game.ram[COUNT] == 8
    for move in (still, right, game.move("a", "left")):
        game.adapter.load_state(SPOT)
        seen = [game.game.ram[COUNT]]
        walk_on(game, [move] * 60)
        assert game.game.ram[COUNT] == 8 - 6 % 9
        game.adapter.load_state(SPOT)
        for _ in range(60):
            walk_on(game, [move])
            if game.game.ram[COUNT] != seen[-1]:
                seen.append(game.game.ram[COUNT])
        assert seen == [8, 7, 6, 5, 4, 3, 2]
    # Read by the function the question plays with: ten steps a tick.
    assert falls_of(game, COUNTDOWN, [still] * 60) == (10, 20, 30, 40, 50, 60)
    assert falls_of(game, COUNTDOWN, [right] * 60) == (10, 20, 30, 40, 50, 60)
    # The life count is lost by walking into the gap, and not by standing.
    assert falls_of(game, LIVES, [still] * 200) == ()
    assert falls_of(game, LIVES, [right] * 200) == (36, 72, 108)
    assert game.game.state.mode == GAME_OVER


def test_falls_reads_each_fall_and_the_last_screen(game: Hopper) -> None:
    still = game.move()
    fell, screen = falls(
        game.connection, SPOT, [still] * 25, game.space, frames_per_step=FRAMES, value=COUNTDOWN
    )
    assert fell == (10, 20)
    assert screen == game.adapter.capture_frame().pixels
    # Over the turn from 0 back to 8 it rose: no fall.
    game.adapter.load_state(SPOT)
    walk_on(game, [still] * 85)
    game.adapter.save_state("late")
    assert game.game.ram[COUNT] == 0
    assert falls_of(game, COUNTDOWN, [still] * 20, slot="late") == (15,)


def test_a_countdown_falls_whatever_is_played(game: Hopper) -> None:
    # Every move held, one play each: the same steps every time.
    assert ask(game, COUNTDOWN, 60) == Fall(anyway=True, plays=len(game.space))
    # Saved inside a long dying pause: while the pause lasts nothing pressed counts,
    # and that tells nothing; played on past it, the countdown is told again.
    game.adapter.load_state(SPOT)
    game.game.dying_frames = 200
    walk_on(game, [game.move("right")] * 30)
    assert game.game.state.mode == DYING
    game.adapter.save_state("dying")
    assert ask(game, COUNTDOWN, 25, slot="dying") is None
    assert ask(game, COUNTDOWN, 60, slot="dying") == Fall(True, len(game.space))


def test_falls_at_other_steps_with_one_move_are_the_plays(game: Hopper) -> None:
    """The gauge falls with every move held, often, but sooner while moving."""
    still, up, left = game.move(), game.move("up"), game.move("left")
    walk_on(game, [game.move("right")] * 5)  # off the level's left edge, to walk back
    game.adapter.save_state("off")
    plain = falls_of(game, GAUGE, [still] * 60, slot="off")
    assert len(plain) >= 4 and falls_of(game, GAUGE, [up] * 60, slot="off") == plain
    moving = falls_of(game, GAUGE, [left] * 60, slot="off")
    assert len(moving) >= 4 and moving != plain
    # Nothing, up and down leave it as it was; left, the fourth move, does not.
    assert game.space.labels[:4] == ("do nothing", "up", "down", "left")
    assert ask(game, GAUGE, 60, slot="off") == Fall(anyway=False, plays=4)


def test_a_life_lost_by_play_is_the_plays(game: Hopper) -> None:
    # Standing, the first move, loses nothing: known at once.
    assert ask(game, LIVES, 200) == Fall(anyway=False, plays=1)
    # Moves that lose the same lives at the same steps, and then one that does not.
    right = game.move("right")
    space = ActionSpace([frozenset({"right"}), frozenset({"a", "right"}), frozenset({"left"})])
    assert falls_of(game, LIVES, [right] * 200) == (36, 72, 108)
    assert falls_of(game, LIVES, [game.move("a", "right")] * 200) == (36, 72, 108)
    assert ask(game, LIVES, 200, space=space) == Fall(False, 3)


def test_a_life_the_game_was_already_taking_is_still_the_plays(game: Hopper) -> None:
    """A long dying pause: saved inside it, the first life goes at the same step
    whatever is held, the next does not."""
    game.game.dying_frames = 200
    right = game.move("right")
    walk_on(game, [right] * 30)
    assert game.game.state.mode == DYING and game.game.state.lives == toy_hopper.START_LIVES
    game.adapter.save_state("dying")
    assert falls_of(game, LIVES, [right] * 200, slot="dying") == (44, 118, 192)
    assert falls_of(game, LIVES, [game.move("left")] * 200, slot="dying") == (44,)
    assert ask(game, LIVES, 200, slot="dying") == Fall(False, 1)
    space = ActionSpace([frozenset({"right"}), frozenset({"left"})])
    assert ask(game, LIVES, 200, slot="dying", space=space) == Fall(False, 2)


def test_fewer_falls_than_two_tell_nothing_against_it(game: Hopper) -> None:
    assert FALLS == 2
    assert falls_of(game, COUNTDOWN, [game.move()] * 15) == (10,)
    assert ask(game, COUNTDOWN, 15) == Fall(anyway=False, plays=1)
    assert ask(game, COUNTDOWN, 20) == Fall(True, len(game.space))


def test_a_game_not_listening_tells_nothing(game: Hopper) -> None:
    """At game over only Start, which no move holds, does anything: every play ends
    on the same screen, and the countdown falls the same in each."""
    walk_on(game, [game.move("right")] * 120)
    assert game.game.state.mode == GAME_OVER
    game.adapter.save_state("over")
    still = falls(
        game.connection,
        "over",
        [game.move()] * 30,
        game.space,
        frames_per_step=FRAMES,
        value=COUNTDOWN,
    )
    right = falls(
        game.connection,
        "over",
        [game.move("right")] * 30,
        game.space,
        frames_per_step=FRAMES,
        value=COUNTDOWN,
    )
    assert still == right and len(still[0]) >= FALLS
    assert ask(game, COUNTDOWN, 30, slot="over") is None
    # In play the screens differ, and the same countdown is told.
    assert ask(game, COUNTDOWN, 30) == Fall(True, len(game.space))


class Clock:
    def __init__(self, *times: float) -> None:
        self.times = list(times)

    def __call__(self) -> float:
        return self.times.pop(0) if len(self.times) > 1 else self.times[0]


def test_no_play_is_started_once_the_time_is_up(
    game: Hopper, monkeypatch: pytest.MonkeyPatch
) -> None:
    played: list[int] = []
    real = earned.falls

    def counting(*args: object, **kw: object) -> tuple[tuple[int, ...], bytes | None]:
        played.append(1)
        return real(*args, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(earned, "falls", counting)
    # Began at 0; three plays started before 1 second, then the time is up.
    clock = Clock(0.0, 0.1, 0.4, 0.9, 1.0)
    assert ask(game, COUNTDOWN, 30, seconds=1.0, clock=clock) is None
    assert len(played) == 3
    # With time enough, every play.
    played.clear()
    assert ask(game, COUNTDOWN, 30, seconds=60.0, clock=Clock(0.0)) == Fall(True, len(game.space))
    assert len(played) == len(game.space)


def test_nothing_of_it_is_on_the_record(game: Hopper) -> None:
    observation = game.observation
    assert observation.enabled and observation.observe() is not None
    observation.advance(4)
    frame, seen = observation.frame, len(game.events)
    assert frame > 0 and seen > 0
    lives = game.game.state.lives
    game.adapter.save_state("here")
    assert ask(game, COUNTDOWN, 40, slot="here") == Fall(True, len(game.space))
    # One move only: its one play cannot show the game listening, and tells nothing.
    assert ask(game, LIVES, 200, slot="here", space=ActionSpace([frozenset({"right"})])) is None
    assert game.game.state.lives < lives  # the game is left where the last play ended
    assert observation.frame == frame and len(game.events) == seen
    game.adapter.load_state("here")
    assert game.game.state.lives == lives


def test_the_pad_is_let_go_and_errors_come_out(
    game: Hopper, monkeypatch: pytest.MonkeyPatch
) -> None:
    two = ActionSpace([frozenset({"right"}), frozenset({"left"})])
    assert ask(game, COUNTDOWN, 20, space=two) == Fall(True, 2)
    assert game.adapter.held == frozenset()
    with pytest.raises((ConfigurationError, EmulatorError)):
        ask(game, COUNTDOWN, 20, slot="nowhere")
    odd = ActionSpace([frozenset({"turbo"})])
    with pytest.raises(ConfigurationError, match="Unknown buttons"):
        ask(game, COUNTDOWN, 20, space=odd)
    real, calls = game.adapter.step, [0]

    def failing(*args: object, **kw: object) -> object:
        calls[0] += 1
        if calls[0] == 5:
            raise EmulatorError("The link dropped.")
        return real(*args, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(game.adapter, "step", failing)
    with pytest.raises(EmulatorError):
        ask(game, COUNTDOWN, 20, space=two)
    assert game.adapter.held == frozenset()


@pytest.mark.parametrize(
    ("change", "words"),
    [
        ({"slot": ""}, "name of the save"),
        ({"slot": 3}, "name of the save"),
        ({"length": 0}, "length must be"),
        ({"length": True}, "length must be"),
        ({"length": 2.5}, "length must be"),
        ({"value": "lives"}, "value must be"),
        ({"frames_per_step": 0}, "frames_per_step"),
        ({"frames_per_step": True}, "frames_per_step"),
        ({"seconds": 0}, "above 0"),
        ({"seconds": -1.0}, "above 0"),
        ({"seconds": True}, "above 0"),
        ({"clock": 5}, "clock must"),
    ],
)
def test_misuse_is_refused(game: Hopper, change: dict[str, object], words: str) -> None:
    kw: dict[str, object] = {
        "slot": SPOT,
        "length": 20,
        "value": COUNTDOWN,
        "frames_per_step": FRAMES,
    }
    kw.update(change)
    with pytest.raises(ConfigurationError, match=words):
        fell_anyway(game.connection, space=game.space, **kw)  # type: ignore[arg-type]
