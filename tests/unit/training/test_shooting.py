"""T-1212: asking the game what a button sends, and which way.

The same moment is played with and without the button; what only one of the screens
shows is the button's doing. A made-up game here has a player that fires, a crowd
passing by, and a save that puts its shots back too.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace

import numpy as np
import pytest

from retro_ai_lab.core import ConfigurationError, EmulatorError, Frame
from retro_ai_lab.emulator.fake.toy_hopper import (
    _BUTTON_BIT,
    LAYOUT,
    PLAYER,
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
)
from retro_ai_lab.training import shooting
from retro_ai_lab.training.shooting import LEAD, LOOK, Fired, fired, shots_between
from retro_ai_lab.training.vision import ScreenWatch
from retro_ai_lab.understanding.player import find_player_in_game
from tests.unit.training import test_trial as trial_tests
from tests.unit.training.test_diagonals_asked import SKY, H, Mover, Moves, W, finding, plays, walks
from tests.unit.training.test_trial import SPOT, Hopper

hopper = trial_tests.hopper  # the practice game behind a real connection (pytest fixture)

WHITE = (250, 250, 250)
RED = (200, 40, 40)
E, NE, N, NW, WEST, SW, S, SE = range(8)
TOWARD = {
    ("right",): E,
    ("up", "right"): NE,
    ("up",): N,
    ("up", "left"): NW,
    ("left",): WEST,
    ("down", "left"): SW,
    ("down",): S,
    ("down", "right"): SE,
}


@dataclass(frozen=True)
class Flying:
    x: int
    y: int
    dx: int
    dy: int


@dataclass(frozen=True)
class Gun:
    """How the made-up game fires."""

    aims: Callable[[frozenset[str]], tuple[int, int] | None]
    button: str = "b"
    size: tuple[int, int] = (6, 4)
    speed: int = 4
    after: int = 4  # frames between the press and the shot
    again: int = 14  # frames between two shots while the button is held
    flicker: bool = False  # shown every other frame only


def as_held(held: frozenset[str]) -> tuple[int, int] | None:
    """The shot goes the way the stick points."""
    way = walks(held)
    return way if way != (0, 0) else None


class Shooter(Mover):
    """The made-up walker with a gun, and things that pass by whatever is pressed."""

    def __init__(self, gun: Gun | None, moves: Moves = walks, *, crowd: int = 0) -> None:
        super().__init__(moves)
        self.gun = gun
        self.shots: tuple[Flying, ...] = ()
        self.held_for = 0
        # Small, near the player, and fast: just what the old rules took for shots.
        self.crowd = tuple(Flying(100 + 9 * i, 80 + 7 * i, 3 - i % 7, 4) for i in range(crowd))
        self.kept: dict[bytes, tuple[object, ...]] = {}

    def step(self, pressed: Iterable[str] = ()) -> None:
        held = frozenset(pressed)
        super().step(held)
        gun = self.gun
        self.shots = tuple(replace(s, x=s.x + s.dx, y=s.y + s.dy) for s in self.shots)
        self.crowd = tuple(
            replace(s, x=(s.x + s.dx) % 240, y=(s.y + s.dy) % 200) for s in self.crowd
        )
        if gun is None:
            return
        self.held_for = self.held_for + 1 if gun.button in held else 0
        way = gun.aims(held)
        if way is None or self.held_for < gun.after or (self.held_for - gun.after) % gun.again:
            return
        x, y = self.place
        (w, h), (dx, dy) = gun.size, way
        at_x = x + W // 2 - w // 2 + dx * (W // 2 + 5)
        at_y = y + H // 2 - h // 2 + dy * (H // 2 + 5)
        self.shots += (Flying(at_x, at_y, dx * gun.speed, dy * gun.speed),)

    def snapshot(self) -> bytes:
        saved = super().snapshot()
        self.kept[saved] = (self.shots, self.crowd, self.held_for)
        return saved

    def restore(self, snapshot: bytes) -> None:
        super().restore(snapshot)
        self.shots, self.crowd, self.held_for = self.kept[snapshot]  # type: ignore[assignment]

    def render(self) -> Frame:
        plain = super().render()
        px = np.frombuffer(plain.pixels, np.uint8).reshape(SCREEN_HEIGHT, SCREEN_WIDTH, 3).copy()
        for s in self.crowd:
            px[s.y : s.y + 5, s.x : s.x + 5] = RED
        number = self._u16(LAYOUT.frame)
        if self.gun is not None and not (self.gun.flicker and number % 2):
            w, h = self.gun.size
            for s in self.shots:
                if 0 <= s.x <= SCREEN_WIDTH - w and 0 <= s.y <= SCREEN_HEIGHT - h:
                    px[s.y : s.y + h, s.x : s.x + w] = WHITE
        return Frame(SCREEN_WIDTH, SCREEN_HEIGHT, 3, px.tobytes(), number=number)


def put(hopper: Hopper, game: Shooter) -> Shooter:
    hopper.adapter._game = game
    hopper.game = game
    hopper.adapter.save_state(SPOT)
    return game


def ask(hopper: Hopper, *toward: str, buttons: tuple[str, ...] = ("a", "b")) -> object:
    watch = ScreenWatch(finding())
    return fired(hopper.connection, SPOT, buttons, toward, watch=lambda: watch.trial(watch.mark()))


def ways(said: object, button: str = "b") -> set[int]:
    assert isinstance(said, dict)
    return {shot.direction for shot in said[button]}


@pytest.mark.parametrize("toward", TOWARD)
def test_each_way_the_stick_points_is_the_way_it_fires(
    hopper: Hopper, toward: tuple[str, ...]
) -> None:
    put(hopper, Shooter(Gun(as_held)))
    said = ask(hopper, *toward)
    assert isinstance(said, dict) and set(said) == {"a", "b"}
    assert said["a"] == ()  # the other button sends nothing
    assert ways(said) == {TOWARD[toward]}
    shot = said["b"][0]
    assert shot.size == (6, 4)
    assert shot.speed == pytest.approx(4 * (2**0.5 if len(toward) == 2 else 1), abs=0.3)


def test_a_player_that_fires_ahead_only_fires_left_or_right(hopper: Hopper) -> None:
    # Up held changes nothing: it fires the way it faces, as Bubble Bobble's does.
    put(hopper, Shooter(Gun(lambda held: (-1, 0) if "left" in held else (1, 0))))
    assert ways(ask(hopper, "up")) == {E}
    assert ways(ask(hopper, "up", "left")) == {WEST}


def test_a_crowd_passing_by_is_no_shot(hopper: Hopper) -> None:
    put(hopper, Shooter(None, crowd=12))
    assert ask(hopper, "right") == {"a": (), "b": ()}
    # And hides none.
    put(hopper, Shooter(Gun(as_held), crowd=12))
    assert ways(ask(hopper, "right")) == {E}


def test_a_shot_that_flickers_is_seen(hopper: Hopper) -> None:
    put(hopper, Shooter(Gun(as_held, size=(5, 1), after=12, flicker=True)))
    assert ways(ask(hopper, "right")) == {E}


def test_shots_in_a_row_are_each_their_own(hopper: Hopper) -> None:
    put(hopper, Shooter(Gun(as_held, again=8)))
    said = ask(hopper, "right")
    assert isinstance(said, dict)
    assert len(said["b"]) >= 2 and ways(said) == {E}
    assert all(shot.speed == pytest.approx(4, abs=0.3) for shot in said["b"])


def test_a_button_held_when_the_save_was_made_is_let_go_first(hopper: Hopper) -> None:
    game = Shooter(Gun(as_held, again=1000))  # one shot a press
    for _ in range(40):
        game.step({"b", "right"})
    put(hopper, game)
    assert ways(ask(hopper, "right")) == {E}


def test_a_player_that_jumps_or_runs_sends_nothing(hopper: Hopper) -> None:
    # The button takes the player up at 3 pixels a frame, or makes it run.
    put(hopper, Shooter(None, lambda held: (0, -3) if "a" in held else (0, 0)))
    assert ask(hopper) == {"a": (), "b": ()}
    put(hopper, Shooter(None, lambda held: (3, 0) if "b" in held else (1, 0)))
    assert ask(hopper) == {"a": (), "b": ()}


class Hatted(Shooter):
    """A player with a part of another colour under it, which its box leaves out."""

    def render(self) -> Frame:
        frame = super().render()
        px = np.frombuffer(frame.pixels, np.uint8).reshape(SCREEN_HEIGHT, SCREEN_WIDTH, 3).copy()
        x, y = self.place
        px[y + H + 3 : y + H + 9, x : x + W] = RED
        return Frame(SCREEN_WIDTH, SCREEN_HEIGHT, 3, px.tobytes(), number=frame.number)


def test_a_part_of_the_player_outside_its_box_is_no_shot(hopper: Hopper) -> None:
    put(hopper, Hatted(None, lambda held: (0, -3) if "a" in held else (0, 0)))
    assert ask(hopper) == {"a": (), "b": ()}
    put(hopper, Hatted(Gun(as_held)))
    assert ways(ask(hopper, "right")) == {E}


def test_a_slow_thing_is_no_shot(hopper: Hopper) -> None:
    put(hopper, Shooter(Gun(as_held, speed=1)))
    assert ask(hopper, "right") == {"a": (), "b": ()}


def test_a_big_thing_is_no_shot(hopper: Hopper) -> None:
    put(hopper, Shooter(Gun(as_held, size=(17, 10))))
    assert ask(hopper, "right") == {"a": (), "b": ()}


class Menu(Shooter):
    """The button A opens a menu over the whole screen."""

    def render(self) -> Frame:
        if not self._ram[LAYOUT.input] & _BUTTON_BIT["a"]:
            return super().render()
        px = np.zeros((SCREEN_HEIGHT, SCREEN_WIDTH, 3), np.uint8)
        return Frame(SCREEN_WIDTH, SCREEN_HEIGHT, 3, px.tobytes())


def test_a_button_that_changes_the_whole_screen_is_left_out(hopper: Hopper) -> None:
    put(hopper, Menu(Gun(as_held)))
    said = ask(hopper, "right")
    assert isinstance(said, dict) and set(said) == {"b"}
    assert ways(said) == {E}


def test_each_play_lets_the_pad_go_then_holds(hopper: Hopper) -> None:
    game = put(hopper, Shooter(Gun(as_held)))
    held: list[frozenset[str]] = []
    real = game.step

    def step(pressed: Iterable[str] = ()) -> None:
        held.append(frozenset(pressed))
        real(held[-1])

    game.step = step  # type: ignore[method-assign]
    ask(hopper, "up", "left")
    assert (shooting.LEAD, shooting.LOOK) == (4, 30)
    way = frozenset({"up", "left"})
    plays = [[frozenset()] * 4 + [down] * 30 for down in (way, way | {"a"}, way | {"b"})]
    assert held == [p for play in plays for p in play]


def test_a_player_not_seen_is_not_read(hopper: Hopper) -> None:
    game = Shooter(Gun(as_held))
    game.hidden = True
    put(hopper, game)
    assert ask(hopper, "right") == {}


def test_the_game_is_put_back_and_the_pad_let_go(hopper: Hopper) -> None:
    game = put(hopper, Shooter(Gun(as_held), crowd=3))
    saved = game.snapshot()
    assert ways(ask(hopper, "right")) == {E}
    assert game.snapshot() == saved and game.shots == ()
    assert hopper.adapter.held == frozenset()


def test_a_lost_link_is_none(hopper: Hopper, monkeypatch: pytest.MonkeyPatch) -> None:
    put(hopper, Shooter(Gun(as_held)))

    def failing(*a: object, **kw: object) -> object:
        raise EmulatorError("gone")

    monkeypatch.setattr(hopper.adapter, "step", failing)
    assert ask(hopper, "right") is None


def test_what_cannot_be_asked_is_refused(hopper: Hopper) -> None:
    plays(hopper, walks)
    for buttons, toward in (((), ("up",)), (("up",), ()), (("b",), ("a",)), (("zap",), ())):
        with pytest.raises(ConfigurationError):
            ask(hopper, *toward, buttons=buttons)
    watch = ScreenWatch(finding())
    with pytest.raises(ConfigurationError):
        fired(hopper.connection, "", ("b",), (), watch=lambda: watch)
    with pytest.raises(ConfigurationError):
        fired(hopper.connection, SPOT, "b", (), watch=lambda: watch)
    screen = Frame(8, 8, 3, bytes(8 * 8 * 3))
    with pytest.raises(ConfigurationError):
        shots_between([(screen, (0, 0, 2, 2))], [])


# ------------------------------------------------------------ the screens alone

ME = (20, 40, 10, 15)


def screens(*spots: tuple[int, int] | None, size: tuple[int, int] = (6, 4)) -> list[object]:
    """A screen a frame with a thing drawn at each spot, the player's box ``ME``."""
    out: list[object] = []
    for spot in spots:
        px = np.full((120, 160, 3), SKY, np.uint8)
        px[ME[1] : ME[1] + ME[3], ME[0] : ME[0] + ME[2]] = PLAYER
        if spot is not None:
            px[spot[1] : spot[1] + size[1], spot[0] : spot[0] + size[0]] = WHITE
        out.append((Frame(160, 120, 3, px.tobytes()), ME))
    return out


def between(*spots: tuple[int, int] | None, size: tuple[int, int] = (6, 4)) -> object:
    plain = screens(*[None] * len(spots))
    return shots_between(plain, screens(*spots, size=size))  # type: ignore[arg-type]


def test_how_far_how_often_and_where_from() -> None:
    def flight(n: int, start: int = 35, by: int = 4) -> list[tuple[int, int]]:
        return [(start + by * i, 46) for i in range(n)]

    assert between(*flight(7)) == (Fired(E, (6, 4), 4.0),)  # 24 pixels: FLOWN
    assert between(*flight(6)) == ()
    assert between(*flight(3, by=12)) == ()  # 24 pixels in three sightings
    assert between(*flight(4, by=12)) == (Fired(E, (6, 4), 12.0),)
    assert between(*flight(7, start=46)) != ()  # REACH pixels off the player at first
    assert between(*flight(7, start=47)) == ()
    # Out of sight for two frames it is the same shot; for three it is not.
    gone = flight(9)
    assert between(*gone[:3], None, None, *gone[5:]) == (Fired(E, (6, 4), 4.0),)
    assert between(*gone[:3], None, None, None, *gone[6:]) == ()


def test_a_thing_too_slow_or_too_wild_is_no_shot() -> None:
    assert between(*[(35 + i, 46) for i in range(40)]) == ()  # a pixel a frame
    assert between(*[(35 + 2 * i, 46) for i in range(20)]) == (Fired(E, (6, 4), 2.0),)
    # Each step alone is one a shot could make; the way it goes is not kept.
    assert between(*[(35 + 4 * i, 46 + 10 * (i % 2)) for i in range(12)]) == ()


def test_what_is_nearest_to_where_it_was_going_is_the_shot() -> None:
    spots = [(46 + 4 * i, 50) for i in range(8)]  # by its second sighting out of REACH
    now = screens(*spots)
    frame, box = now[1]  # type: ignore[misc]
    px = np.frombuffer(frame.pixels, np.uint8).reshape(120, 160, 3).copy()
    px[42:46, 47:53] = RED  # something else shows there, further from where it was
    now[1] = (Frame(160, 120, 3, px.tobytes()), box)
    assert shots_between(screens(*[None] * 8), now) == (  # type: ignore[arg-type]
        Fired(E, (6, 4), 4.0),
    )


def test_a_shot_is_measured_once_clear_of_the_player() -> None:
    # At first the arm that fires it shows too, touching the player.
    now = screens(*[(35 + 4 * i, 46) for i in range(9)])
    now[0] = screens((31, 42), size=(14, 12))[0]
    said = shots_between(screens(*[None] * 9), now)  # type: ignore[arg-type]
    assert said == (Fired(E, (6, 4), 4.0),)


def test_a_thing_that_turns_is_no_shot() -> None:
    there = [(35 + 4 * i, 46) for i in range(4)]
    back = [(47 - 4 * i, 46) for i in range(1, 4)]
    assert between(*there, *back, *there, *back) == ()


def test_a_screen_changed_by_more_than_a_tenth_is_not_read() -> None:
    assert shooting.MUCH == 1 / 10
    spots = [(35 + 4 * i, 46) for i in range(8)]
    plain, now = screens(*[None] * 8), screens(*spots)
    assert shots_between(plain, now)  # type: ignore[arg-type]
    frame, box = now[5]  # type: ignore[misc]
    px = np.frombuffer(frame.pixels, np.uint8).reshape(120, 160, 3).copy()
    px[:13] = RED
    now[5] = (Frame(160, 120, 3, px.tobytes()), box)
    assert shots_between(plain, now) is None  # type: ignore[arg-type]
    now[5] = (Frame(80, 60, 3, bytes(80 * 60 * 3)), box)
    assert shots_between(plain, now) is None  # type: ignore[arg-type]


def test_a_player_lost_for_a_while_is_where_it_was_last_seen() -> None:
    spots = [(35 + 4 * i, 46) for i in range(8)]
    plain, now = screens(*[None] * 8), screens(*spots)
    now[3] = (now[3][0], None)  # type: ignore[index]
    assert shots_between(plain, now) == (Fired(E, (6, 4), 4.0),)  # type: ignore[arg-type]
    now[0] = (now[0][0], None)  # type: ignore[index]
    assert shots_between(plain, now) is None  # type: ignore[arg-type]


# ------------------------------------------------------------ what goes by with the background


def test_a_coin_a_jump_takes_is_no_shot(hopper: Hopper) -> None:
    """T-1234: the coin is on the screen of one play only, and goes by as the player runs."""
    pads = {b.name: b for b in hopper.adapter.buttons()}
    player = find_player_in_game(
        hopper.connection, [n for n in pads if n not in ("start", "select")]
    )
    assert player is not None
    hopper.game.reset()
    watch = ScreenWatch(player)
    right, jump = pads["right"], pads["a"]
    for n in range(35):  # over the first gap and up to the first coin
        hopper.adapter.step(8, pressed=(right, jump) if n % 4 == 0 else (right,))
    taken = 0
    for _ in range(2):
        for toward in ("right", "left"):
            hopper.adapter.save_state(SPOT)
            said = fired(
                hopper.connection, SPOT, ("a",), (toward,), watch=lambda: watch.trial(watch.mark())
            )
            assert said == {"a": ()}
            had = hopper.game.state.coins
            hopper.adapter.step(LEAD, pressed=())
            hopper.adapter.step(LOOK, pressed=(pads[toward], jump))
            taken += hopper.game.state.coins > had
            hopper.adapter.load_state(SPOT)
        hopper.adapter.step(8, pressed=(right,))
    assert taken >= 1  # a jump asked about did take a coin


def test_a_shot_back_against_the_way_held_is_left_out(hopper: Hopper) -> None:
    # A gun that fires left whatever is held shows it with any way held but those right.
    put(hopper, Shooter(Gun(lambda held: (-1, 0) if held - {"b"} else None)))
    for toward, way in TOWARD.items():
        seen = ways(ask(hopper, *toward))
        assert seen == (set() if way in (E, NE, SE) else {WEST})
