"""T-1193: asking the game whether two directions held together move the player
both ways at once.

Some games walk the player up and left at once when both are held; others take one
direction and drop the other, and in many the player falls whatever is held. No
list of games can say which; the game can. A made-up game here moves its player by
what is held, on a plain screen, behind a real connection.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Iterator
from dataclasses import replace

import numpy as np
import pytest

from retro_ai_lab.core import EmulatorError, Frame
from retro_ai_lab.emulator.fake.toy_hopper import (
    _BUTTON_BIT,
    BUTTON_NAMES,
    LAYOUT,
    PLAYER,
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
    ToyHopper,
)
from retro_ai_lab.observation.signature import ColourSignature
from retro_ai_lab.training import diagonals as module
from retro_ai_lab.training import episode
from retro_ai_lab.training.diagonals import (
    ASK_UP_TO,
    HOLD,
    MOVED,
    SAYS,
    TWICE,
    Crossed,
    Diagonals,
    crossed,
)
from retro_ai_lab.training.episode import HELD_AT, NOW_SLOT, EpisodeRunner
from retro_ai_lab.training.vision import ScreenWatch
from retro_ai_lab.understanding.player import Confidence, PlayerFinding
from tests.unit.training import test_going_back as going_back
from tests.unit.training import test_trial as trial_tests
from tests.unit.training.test_held_asked import LONG, go, play
from tests.unit.training.test_last_chance_in_a_go import LOG, said
from tests.unit.training.test_trial import FRAMES, SPOT, Hopper

hopper = trial_tests.hopper  # the practice game behind a real connection (pytest fixture)
lab = going_back.lab  # the practice game behind the real services (pytest fixture)

X, Y = LAYOUT.noise + 2, LAYOUT.noise + 3  # where the made-up game keeps its player
W, H = 10, 15  # the player's size
SKY = (40, 40, 40)
Moves = Callable[[frozenset[str]], tuple[int, int]]


def walks(held: frozenset[str]) -> tuple[int, int]:
    """Up, down, left and right each move it a pixel a frame, together too."""
    dx = ("right" in held) - ("left" in held)
    dy = ("down" in held) - ("up" in held)
    return dx, dy


class Mover(ToyHopper):
    """The practice hopper's memory with a player that moves as ``moves`` says, a
    frame at a time, drawn alone on a plain screen; ``hidden`` draws no player."""

    def __init__(self, moves: Moves, *, hidden: bool = False) -> None:
        super().__init__(0)
        self.moves = moves
        self.hidden = hidden
        self.size = (W, H)  # what is drawn: another size than the player's is another thing
        self._ram[X], self._ram[Y] = 120, 100

    def step(self, pressed: Iterable[str] = ()) -> None:
        held = frozenset(pressed)
        assert held <= set(BUTTON_NAMES)
        self._ram[LAYOUT.input] = sum(_BUTTON_BIT[name] for name in held)
        dx, dy = self.moves(held)
        self._ram[X] = min(max(self._ram[X] + dx, 0), SCREEN_WIDTH - W)
        self._ram[Y] = min(max(self._ram[Y] + dy, 0), SCREEN_HEIGHT - H)
        self._set_u16(LAYOUT.frame, (self._u16(LAYOUT.frame) + 1) & 0xFFFF)
        self._write_noise()

    def _write_noise(self) -> None:
        kept = self._ram[X], self._ram[Y]
        super()._write_noise()
        self._ram[X], self._ram[Y] = kept

    @property
    def place(self) -> tuple[int, int]:
        return self._ram[X], self._ram[Y]

    def render(self) -> Frame:
        px = np.empty((SCREEN_HEIGHT, SCREEN_WIDTH, 3), dtype=np.uint8)
        px[:] = SKY
        if not self.hidden:
            x, y = self.place
            w, h = self.size
            px[y : y + h, x : x + w] = PLAYER
        return Frame(SCREEN_WIDTH, SCREEN_HEIGHT, 3, px.tobytes(), number=self._u16(LAYOUT.frame))


def finding() -> PlayerFinding:
    r, g, b = PLAYER
    sign = ColourSignature((((r << 16) | (g << 8) | b, W * H),), W, H)
    dirs = frozenset({"up", "down", "left", "right"})
    return PlayerFinding(None, (125, 107), dirs, 4, Confidence.HIGH, sign)


def plays(hopper: Hopper, moves: Moves, **kw: bool) -> Mover:
    game = Mover(moves, **kw)
    hopper.adapter._game = game
    hopper.game = game
    hopper.adapter.save_state(SPOT)
    return game


def ask(hopper: Hopper, vertical: str = "up", horizontal: str = "left") -> Crossed | None:
    watch = ScreenWatch(finding())
    return crossed(
        hopper.connection,
        SPOT,
        vertical,
        horizontal,
        watch=lambda: watch.trial(watch.mark()),
        frames_per_step=FRAMES,
    )


def test_a_player_that_walks_both_ways_at_once_is_both(hopper: Hopper) -> None:
    assert (HOLD, MOVED) == (8, 4)
    plays(hopper, walks)
    assert ask(hopper) is Crossed.BOTH
    assert ask(hopper, "down", "right") is Crossed.BOTH


def test_a_player_that_ignores_one_direction_tells_nothing(hopper: Hopper) -> None:
    """T-1204: up alone moving nothing looks the same as a wall above (the final
    review of stage 4), so it is no answer either way."""
    plays(hopper, lambda held: (walks(held)[0], 0))  # up and down do nothing
    assert ask(hopper) is Crossed.NOTHING


def test_a_player_against_a_wall_tells_nothing(hopper: Hopper) -> None:
    """T-1204: against the top of the screen up alone moves nothing, and up and left
    held together only left. That is the wall, not the game: the same game away from
    it walks both ways at once."""
    game = plays(hopper, walks)
    game._ram[Y] = 0  # at the top: up can take it no further
    hopper.adapter.save_state(SPOT)
    assert ask(hopper) is Crossed.NOTHING
    assert ask(hopper, "down", "left") is Crossed.BOTH


def test_each_answer_says_what_was_measured(
    hopper: Hopper, caplog: pytest.LogCaptureFixture
) -> None:
    """T-1206: the log gives each play's move and the size of the player's box, so a
    wrong answer on a real game can be traced."""
    plays(hopper, walks)
    with caplog.at_level(logging.INFO, logger="retro_ai_lab.training.diagonals"):
        assert ask(hopper) is Crossed.BOTH
    said = [r.getMessage() for r in caplog.records if r.name == "retro_ai_lab.training.diagonals"]
    moved = HOLD * FRAMES  # a pixel a frame
    assert said == [
        f"Two directions held together, asked: up alone moved the player (0, {-moved}), "
        f"left alone ({-moved}, 0), both ({-moved}, {-moved}) pixels (across, down); "
        f"its box was {W} to {W} wide and {H} to {H} tall."
    ]


def test_one_direction_dropped_when_both_are_held_is_one(hopper: Hopper) -> None:
    # Each alone walks; held together, only the first one pressed counts.
    plays(hopper, lambda held: (0, -1) if "up" in held else walks(held))
    assert ask(hopper) is Crossed.ONE


def test_falling_on_both_axes_is_not_both(hopper: Hopper) -> None:
    # It falls whatever is held; left walks; up does nothing. Held with up, left moves
    # it both ways, as left alone does.
    plays(hopper, lambda held: (-("left" in held), 1))
    assert ask(hopper) is Crossed.ONE


def test_a_drift_does_not_hide_both_ways_at_once(hopper: Hopper) -> None:
    # A current carries it right all the time; up and left still walk it both ways
    # at once, each adding its own way to what the other alone did.
    plays(hopper, lambda held: (walks(held)[0] + 1, walks(held)[1]))
    assert ask(hopper) is Crossed.BOTH


def test_a_player_that_drifts_whatever_is_held_tells_nothing(hopper: Hopper) -> None:
    """T-1209: on Boss's PC Balloon Fight's player went the same way, across and up,
    with up alone, left alone and both. Nothing held mattered: that is no answer."""
    plays(hopper, lambda held: (-1, -1))
    assert ask(hopper) is Crossed.NOTHING
    # A pixel or two apart is the same (left is pressed for 32 frames, and moves 3 more).
    game = plays(hopper, lambda held: (-1, -1))
    nudged = {"left": 0}

    def nearly(held: frozenset[str]) -> tuple[int, int]:
        nudge = held == {"left"} and nudged["left"] < MOVED - 1
        nudged["left"] += nudge
        return -1 - nudge, -1

    game.moves = nearly
    assert ask(hopper) is Crossed.NOTHING
    assert nudged["left"] == MOVED - 1


@pytest.mark.parametrize("size", [(W, 7), (4, H)])
def test_a_thing_of_another_size_tells_nothing(hopper: Hopper, size: tuple[int, int]) -> None:
    """T-1211: in Smash T.V. on Boss's PC the box was a thing 22 by 15, not the player's
    15 by 36. Whatever it does, it says nothing about the player."""
    game = plays(hopper, walks)
    game.size = size
    assert ask(hopper) is Crossed.NOTHING


@pytest.mark.parametrize("small", ["first", "last"])
def test_a_box_that_jumps_to_another_thing_tells_nothing(hopper: Hopper, small: str) -> None:
    """At one end of the play with left alone, what is followed is something smaller."""
    game = plays(hopper, walks)
    left = {"frames": 0}

    def moves(held: frozenset[str]) -> tuple[int, int]:
        # Each play lets the pad go for a step, and is first looked at after it.
        left["frames"] = left["frames"] + 1 if held == {"left"} else 0
        ends = left["frames"] > (HOLD - 1) * FRAMES
        game.size = (W, 7) if (ends if small == "last" else not held) else (W, H)
        return walks(held)

    game.moves = moves
    assert ask(hopper) is Crossed.NOTHING


def test_a_player_not_seen_tells_nothing(hopper: Hopper) -> None:
    plays(hopper, walks, hidden=True)
    assert ask(hopper) is Crossed.NOTHING


def test_a_player_neither_direction_moves_tells_nothing(hopper: Hopper) -> None:
    plays(hopper, lambda held: (0, 0))
    assert ask(hopper) is Crossed.NOTHING


def test_the_game_is_put_back_after_asking(hopper: Hopper) -> None:
    game = plays(hopper, walks)
    saved = game.snapshot()
    assert ask(hopper) is Crossed.BOTH
    assert game.snapshot() == saved
    assert hopper.adapter.held == frozenset()  # the pad let go


def test_a_lost_link_is_none(hopper: Hopper, monkeypatch: pytest.MonkeyPatch) -> None:
    plays(hopper, walks)

    def failing(*a: object, **kw: object) -> object:
        raise EmulatorError("gone")

    monkeypatch.setattr(hopper.adapter, "step", failing)
    assert ask(hopper) is None


def test_three_boths_and_at_most_one_one_say_diagonals() -> None:
    assert (SAYS, TWICE, ASK_UP_TO) == (3, 2, 24)  # 24: T-1211
    told = Diagonals()
    assert told.uses is None and told.worth_asking() and told.counts == (0, 0, 0)
    for _ in range(3):
        told.told(Crossed.BOTH)
    assert told.uses is True and not told.worth_asking()
    told.told(Crossed.ONE)
    assert told.uses is True and told.counts == (3, 1, 0)
    mixed = Diagonals()
    for answer in (Crossed.BOTH, Crossed.ONE, Crossed.BOTH, Crossed.ONE, Crossed.BOTH):
        mixed.told(answer)
    assert mixed.uses is False and not mixed.worth_asking()
    blank = Diagonals()
    for _ in range(ASK_UP_TO):
        assert blank.worth_asking()
        blank.told(Crossed.NOTHING)
    assert blank.uses is None and not blank.worth_asking()
    with pytest.raises(Exception, match="one of the three"):
        blank.told("both")  # type: ignore[arg-type]


class Asked:
    """Stands before ``crossed`` in the runner: notes each asking and the game as it
    was, and lets the game answer."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, lab: going_back.Lab) -> None:
        self.real = episode.crossed
        self.lab = lab
        self.calls: list[tuple[str, str, str]] = []
        self.games: list[bytes] = []
        monkeypatch.setattr(episode, "crossed", self)

    def __call__(self, connection: object, slot: str, v: str, h: str, **kw: object) -> object:
        assert connection is self.lab.connection
        self.calls.append((slot, v, h))
        self.games.append(self.lab.game.snapshot())
        return self.real(connection, slot, v, h, **kw)  # type: ignore[arg-type]


@pytest.fixture
def watched(lab: going_back.Lab) -> Iterator[going_back.Lab]:
    lab.teach()
    yield lab


def seen(lab: going_back.Lab) -> ScreenWatch:
    """A watch that knows the practice game's player, found from its start."""
    lab.game.reset()
    return lab.watch()


def test_the_runner_asks_once_a_go_at_the_holding_step(
    watched: going_back.Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    lab = watched
    plain = play(go(lab, None, watch=seen(lab)), lab, LONG)
    asked = Asked(monkeypatch, lab)
    told = Diagonals()
    r: EpisodeRunner = go(lab, None, watch=seen(lab), diagonals=told)
    before = play(r, lab, HELD_AT)
    assert asked.calls == []
    with caplog.at_level(logging.INFO, logger=LOG):
        after = play(r, lab, LONG - HELD_AT)
    assert asked.calls == [(NOW_SLOT, "up", "left")]
    assert asked.games[0] == before[-1]
    assert before + after == plain  # the game was put back
    assert sum(told.counts) == 1
    (answer,) = [a for a, n in zip(Crossed, told.counts, strict=True) if n]
    (line,) = [m for m in said(caplog) if "two directions" in m]
    assert line == (
        "The AI asked the game whether holding two directions together moves it both "
        f"ways at once: up and left, {answer.value}."
    )


def test_the_next_go_asks_the_next_pair(
    watched: going_back.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab = watched
    asked = Asked(monkeypatch, lab)
    told = Diagonals()
    for _ in range(2):
        play(go(lab, None, watch=seen(lab), diagonals=told), lab, HELD_AT + 1)
    assert [c[1:] for c in asked.calls] == [("up", "left"), ("up", "right")]


def a_long_go(lab: going_back.Lab, told: Diagonals, steps: int) -> EpisodeRunner:
    """A go whose player stands where it starts, long enough to be asked again in."""
    r = go(lab, None, watch=seen(lab), diagonals=told)
    lab.agent.script.clear()
    lab.agent.script.extend([lab.move()] * steps)
    return r


def test_a_go_asks_again_each_time_twice_as_far_in(
    watched: going_back.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T-1211: a go asked once, at step 60, and three goes in a row replayed that step."""
    lab = watched
    asked = Asked(monkeypatch, lab)
    r = a_long_go(lab, Diagonals(), 260)
    at: list[int] = []
    for i in range(250):
        was = len(asked.calls)
        play(r, lab, 1)
        if len(asked.calls) != was:
            at.append(i)
    assert at == [HELD_AT, 2 * HELD_AT, 4 * HELD_AT]
    assert [c[1:] for c in asked.calls] == [("up", "left"), ("up", "right"), ("down", "left")]
    # The next go starts over.
    r.finish()
    lab.agent.script.clear()
    lab.agent.script.extend([lab.move()] * (HELD_AT + 5))
    r.begin()
    play(r, lab, HELD_AT)
    assert len(asked.calls) == 3
    play(r, lab, 1)
    assert len(asked.calls) == 4


def test_nothing_more_is_asked_once_the_game_has_said(
    watched: going_back.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab = watched
    calls: list[int] = []

    def both(*a: object, **kw: object) -> Crossed:
        calls.append(1)
        return Crossed.BOTH

    monkeypatch.setattr(episode, "crossed", both)
    told = Diagonals()
    told.told(Crossed.BOTH)
    play(a_long_go(lab, told, 260), lab, 250)
    assert len(calls) == 2 and told.uses is True


def test_it_waits_until_what_it_follows_is_the_players_size(
    watched: going_back.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab = watched
    asked = Asked(monkeypatch, lab)
    like = {"it": False}
    real = ScreenWatch.like_itself.fget
    assert real is not None
    monkeypatch.setattr(
        ScreenWatch, "like_itself", property(lambda self: like["it"] and real(self))
    )
    told = Diagonals()
    r = a_long_go(lab, told, 260)
    play(r, lab, HELD_AT + 20)
    assert asked.calls == [] and sum(told.counts) == 0
    like["it"] = True
    play(r, lab, 1)  # step 80
    assert len(asked.calls) == 1
    play(r, lab, 79)  # to step 160: twice as far in
    assert len(asked.calls) == 1
    play(r, lab, 1)
    assert len(asked.calls) == 2


def test_like_itself_is_half_its_known_size_or_more() -> None:
    watch = ScreenWatch(finding())  # it is W by H, 10 by 15
    assert watch.me is None and not watch.like_itself  # not seen yet
    for size, like in {
        (W, H): True,
        (5, 8): True,
        (20, 30): True,
        (4, H): False,
        (W, 7): False,
    }.items():
        watch._box = (120, 100, *size)
        assert watch.like_itself is like, size
    # Known without its colours, it has no known size: wherever it is seen will do.
    bare = ScreenWatch(replace(finding(), colours=None))
    assert not bare.like_itself
    bare._box = (120, 100, W, 4)
    assert bare.like_itself


def test_nothing_is_asked_without_a_count_or_a_seen_player(
    watched: going_back.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab = watched
    asked = Asked(monkeypatch, lab)
    play(go(lab, None, watch=seen(lab)), lab, HELD_AT + 1)
    play(go(lab, None, diagonals=Diagonals()), lab, HELD_AT + 1)  # no watch
    settled = Diagonals()
    for _ in range(SAYS):
        settled.told(Crossed.BOTH)
    play(go(lab, None, watch=seen(lab), diagonals=settled), lab, HELD_AT + 1)
    assert asked.calls == []
    monkeypatch.setattr(ScreenWatch, "me", property(lambda self: None))
    play(go(lab, None, watch=seen(lab), diagonals=Diagonals()), lab, HELD_AT + 1)
    assert asked.calls == []


def test_a_lost_link_while_asking_ends_the_go(
    watched: going_back.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab = watched
    monkeypatch.setattr(episode, "crossed", lambda *a, **kw: None)
    r = go(lab, None, watch=seen(lab), diagonals=Diagonals())
    for _ in range(HELD_AT):
        assert r.step()
    assert not r.step()
    assert module.HOLD == HOLD
