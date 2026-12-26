"""T-1250: from a save, moves that lead out of a room, told by the picture."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pytest

from retro_ai_lab.core import Button, ConfigurationError, EmulatorError, Frame, StepResult
from retro_ai_lab.learning.actions import ActionSpace
from retro_ai_lab.training import way_out
from retro_ai_lab.training.way_out import (
    ANOTHER,
    CHUNK,
    FIRST,
    MOST_WAIT,
    SECOND,
    WAIT,
    Search,
    WayOut,
    changed,
    find_way_out,
)
from retro_ai_lab.understanding.knowledge import Variable, VariableKind

LIVES = Variable("lives", "ram", 0, kind=VariableKind.LIVES)
SCORE = Variable("score", "ram", 1, kind=VariableKind.SCORE)
FRAMES = 4  # a step
SIDE = 96  # of the picture
LOW, HIGH = 8, 84  # where the player's corner may be: the walls
WALLS = np.random.default_rng(3).integers(1, 200, (8, SIDE, SIDE, 3), dtype=np.uint8)
MAP = 7  # the picture of the map


@dataclass
class At:
    x: int = 44
    y: int = 44
    room: int = 0
    lives: int = 3
    score: int = 0
    frame: int = 0


class Rooms:
    """A console of rooms: the player walks a pixel a frame, slides along the walls, and
    goes through ``door``, a wall with the stretch of it that is open. It stands in for
    the connection too."""

    def __init__(
        self,
        door: tuple[str, int, int] | None = ("right", 40, 50),
        *,
        start: At | None = None,
        after: Callable[[At], None] = lambda at: None,
        buttons: Sequence[str] = ("up", "down", "left", "right", "a"),
        diagonals: bool = True,
    ) -> None:
        self.door, self.after = door, after
        self.at = start or At()
        self.names = tuple(buttons)
        space = ActionSpace.from_buttons(self.buttons())
        self.space = space.with_diagonals() if diagonals else space
        self.saves: dict[str, At] = {}
        self.held: list[frozenset[str]] = []  # what each request held
        self.pictures = 0
        self.save_state("here")

    def call(self, ask: Callable[[Any], Any]) -> Any:
        return ask(self)

    def buttons(self) -> list[Button]:
        return [Button(n, n) for n in self.names]

    def save_state(self, slot: str) -> None:
        self.saves[slot] = replace(self.at)

    def load_state(self, slot: str) -> None:
        self.at = replace(self.saves[slot])

    def set_input(self, pressed: Iterable[Button]) -> None:
        self.held.append(frozenset(b.name for b in pressed))

    def read_many(self, reads: Sequence[tuple[str, int, int]]) -> tuple[bytes, ...]:
        values = (self.at.lives, self.at.score)
        return tuple(bytes([values[offset]]) for _, offset, _ in reads)

    def picture(self) -> Frame:
        self.pictures += 1
        shown = WALLS[self.at.room].copy()
        shown[self.at.y : self.at.y + 4, self.at.x : self.at.x + 4] = 255
        return Frame(SIDE, SIDE, 3, shown.tobytes())

    def step(
        self,
        frames: int,
        *,
        pressed: Iterable[Button],
        reads: Sequence[tuple[str, int, int]],
        screenshot: bool,
    ) -> StepResult:
        names = frozenset(b.name for b in pressed)
        self.held.append(names)
        for _ in range(frames):
            at = self.at
            at.frame += 1
            x = at.x + ("right" in names) - ("left" in names)
            y = at.y + ("down" in names) - ("up" in names)
            wall = {"right": x > HIGH, "left": x < LOW, "down": y > HIGH, "up": y < LOW}
            at.x, at.y = min(max(x, LOW), HIGH), min(max(y, LOW), HIGH)
            if self.door is not None and at.room == 0 and wall[self.door[0]]:
                along = at.y if self.door[0] in ("left", "right") else at.x
                if self.door[1] <= along < self.door[2]:
                    at.room, at.x, at.y = 1, 44, 44
            self.after(at)
        return StepResult(frames, self.read_many(reads), self.picture() if screenshot else None)

    def look(self, **kw: Any) -> Search:
        kw.setdefault("lives", [LIVES])
        kw.setdefault("score", SCORE)
        kw.setdefault("frames_per_step", FRAMES)
        return find_way_out(self, "here", self.space, **kw)  # type: ignore[arg-type]

    def played(self, moves: Sequence[int]) -> At:
        """Where the moves lead, played one a step as a go does."""
        self.load_state("here")
        known = {b.name: b for b in self.buttons()}
        for names in self.space.presses(moves):
            self.step(FRAMES, pressed=[known[n] for n in names], reads=(), screenshot=False)
        return self.at


# ------------------------------------------------------------- another picture


def shown(pixels: np.ndarray) -> Frame:
    height, width, channels = pixels.shape
    return Frame(width, height, channels, pixels.astype(np.uint8).tobytes())


def test_the_share_of_blocks_that_differ() -> None:
    room = WALLS[0]
    assert changed(shown(room), shown(room)) == 0.0
    assert changed(shown(room), shown(WALLS[1])) == 1.0
    half = room.copy()
    half[: SIDE // 2] = WALLS[1][: SIDE // 2]
    assert changed(shown(room), shown(half)) == 0.5
    # A block with a few pixels of its own changed is the same block.
    specks = room.copy()
    specks[::4, ::4] = 255
    assert changed(shown(room), shown(specks)) == 0.0


def test_a_picture_of_another_size_is_another_one() -> None:
    assert changed(shown(WALLS[0]), shown(WALLS[0][:48])) == 1.0


def test_edges_that_fill_no_block_do_not_count() -> None:
    a, b = np.zeros((12, 12, 3)), np.zeros((12, 12, 3))
    b[8:] = 255
    assert changed(shown(a), shown(b)) == 0.0
    # ... unless there is nothing but edges.
    assert changed(shown(a[:4]), shown(255 - a[:4])) == 1.0


# ----------------------------------------------------------------- the search


def test_a_door_straight_ahead() -> None:
    console = Rooms()
    found = console.look()
    assert found.moves and found.room and not found.pays
    assert {console.space[m].buttons for m in found.moves} == {frozenset({"right"})}
    assert len(found.moves) == 2 * CHUNK  # 41 frames to the door: seen at the second look
    assert console.played(found.moves).room == 1


@pytest.mark.parametrize(
    "door", [("right", 60, 70), ("left", 20, 30), ("up", 60, 66), ("down", 22, 28)]
)
def test_a_door_that_takes_a_slide_along_the_wall(door: tuple[str, int, int]) -> None:
    console = Rooms(door)
    found = console.look()
    assert found.room and len(set(found.moves)) == 2
    assert console.played(found.moves).room == 1


def test_a_first_leg_that_ran_on_is_played_as_long_as_it_was() -> None:
    # The picture is another one at the last look of the first leg and not at the next,
    # so that leg is held for one look more.
    def flash(at: At) -> None:
        if at.room != 1:
            at.room = 2 if at.x == 44 and at.y == HIGH and 300 < at.frame <= 340 else 0

    console = Rooms(("down", 60, 70), after=flash)
    down = console.space.index_of(["down"])
    found = console.look(first=down)
    assert found.room and found.moves.count(down) == FIRST + CHUNK
    assert console.played(found.moves).room == 1


def test_every_direction_alone_is_tried_before_any_two() -> None:
    console = Rooms(None)
    found = console.look()
    assert found.moves == () and not found.room and not found.restless
    legs = [h for i, h in enumerate(console.held) if h and (i == 0 or console.held[i - 1] != h)]
    singles = legs[:8]
    assert len(set(singles)) == 8
    assert found.tries == 8 + 8 * 6
    # A second leg is another direction, and never the one straight back.
    back = {"up": "down", "down": "up", "left": "right", "right": "left"}
    seconds = legs[8:]
    assert len(seconds) == 48
    for i, first in enumerate(singles):
        after = set(seconds[6 * i : 6 * i + 6])
        assert after == set(singles) - {first, frozenset(back[n] for n in first)}
    assert all("a" not in h for h in console.held)
    assert console.held[-1] == frozenset()  # the pad is let go
    assert len([h for h in console.held if h]) == (8 * FIRST + 48 * SECOND) // CHUNK


def test_the_move_asked_for_comes_first() -> None:
    console = Rooms(None)
    down = console.space.index_of(["down"])
    console.look(first=down)
    assert next(h for h in console.held if h) == {"down"}
    # One that is no direction is passed over.
    other = Rooms(None)
    assert other.look(first=other.space.index_of(["a"])).tries == 56


def test_directions_without_diagonals() -> None:
    console = Rooms(None, diagonals=False)
    assert console.look().tries == 4 + 4 * 2


def test_a_life_lost_is_no_way_out() -> None:
    def pit(at: At) -> None:  # through the door is a fall, back to the start
        if at.room == 1:
            at.lives -= at.lives == 3

    console = Rooms(after=pit)
    found = console.look()
    assert not found.room and found.moves == ()


def test_a_first_leg_that_loses_a_life_has_no_second() -> None:
    def spikes(at: At) -> None:
        if at.x == HIGH:
            at.lives = 2

    console = Rooms(None, after=spikes)
    assert console.look().tries == 8 + 5 * 6


def test_a_picture_that_comes_and_goes_is_no_room() -> None:
    def flash(at: At) -> None:  # white for a moment at the right wall
        at.room = 2 if at.x == HIGH and at.frame % 160 < 80 else 0  # two looks of four

    console = Rooms(None, after=flash)
    assert not console.look().room


def test_a_screen_from_before_play_is_no_room() -> None:
    console = Rooms()
    seen: list[Frame] = []

    def known(frame: Frame) -> bool:
        seen.append(frame)
        return True

    assert not console.look(known=known).room and seen


def test_a_rise_of_the_score_ends_the_search_too() -> None:
    def last_one(at: At) -> None:
        if at.x == LOW and at.y == LOW:
            at.score = 5

    console = Rooms(None, after=last_one)
    found = console.look()
    assert found.pays and not found.room
    assert console.played(found.moves).score == 5


def test_a_picture_that_changes_by_itself_is_not_searched() -> None:
    def the_map(at: At) -> None:
        at.room = MAP if at.frame > 100 else 0

    console = Rooms(None, after=the_map)
    found = console.look()
    assert found.restless and found.tries == 0 and found.moves == ()
    assert not any(console.held)


def test_a_score_or_a_life_that_moves_by_itself_is_not_searched() -> None:
    def ticks(at: At) -> None:
        at.score = min(at.frame // 100, 200)

    def dies(at: At) -> None:
        at.lives = 2 if at.frame > 200 else 3

    for after in (ticks, dies):
        assert Rooms(after=after).look().restless


def test_the_time_is_kept_to() -> None:
    now = [0.0]

    def clock() -> float:
        now[0] += 0.5
        return now[0]

    console = Rooms(None)
    found = console.look(seconds=10.0, clock=clock)
    assert found.out_of_time and 0 < found.tries < 21 and 10.0 <= found.seconds <= 11.5
    assert not console.look().out_of_time


def test_what_it_needs() -> None:
    assert Rooms(buttons=("a", "b")).look().tries == 0
    with pytest.raises(ConfigurationError, match="lives"):
        Rooms().look(lives=[])
    with pytest.raises(ConfigurationError, match="frames_per_step"):
        Rooms().look(frames_per_step=0)


def test_no_picture_no_search(monkeypatch: pytest.MonkeyPatch) -> None:
    console = Rooms()
    step = console.step
    monkeypatch.setattr(console, "step", lambda *a, **kw: replace(step(*a, **kw), frame=None))
    assert console.look().restless


def test_the_pad_is_let_go_when_the_link_drops(monkeypatch: pytest.MonkeyPatch) -> None:
    console = Rooms()

    def gone(*a: object, **kw: object) -> StepResult:
        raise EmulatorError("the link dropped")

    monkeypatch.setattr(console, "step", gone)
    with pytest.raises(EmulatorError):
        console.look()
    assert console.held == [frozenset()]


def test_the_figures() -> None:
    # Measured on a real console (26 Dec): 0.09 at most in one room, 0.83 in the next.
    assert 0.09 < ANOTHER < 0.83
    assert (way_out.BLOCK, CHUNK, FIRST, SECOND) == (8, 10, 80, 60)


# --------------------------------------------------------------- when (T-1251)


def test_a_search_is_due_when_nothing_has_paid_for_a_while() -> None:
    assert (WAIT, MOST_WAIT) == (60, 480)
    way = WayOut(lambda: SCORE)
    way.begin_go()
    way.saw(0, 7)
    way.saw(30, 8)
    assert not way.is_due(89) and way.is_due(90)
    way.saw(85, 8)  # no rise
    way.saw(86, 3)  # nor is a fall, or a rise to no more than it was
    way.saw(87, 8)
    assert way.is_due(90)
    way.saw(88, 9)
    assert not way.is_due(147) and way.is_due(148)


def test_without_a_score_that_pays_none_is_due() -> None:
    pays: list[Variable | None] = [None]
    way = WayOut(lambda: pays[0])
    way.begin_go()
    assert not way.is_due(500)
    pays[0] = SCORE
    assert way.is_due(500)


def test_after_a_search_for_nothing_the_wait_doubles_for_later_goes_too() -> None:
    way = WayOut(lambda: SCORE)
    way.begin_go()
    waits = []
    step = 0
    for _ in range(5):
        while not way.is_due(step):
            step += 1
        waits.append(way.wait)
        way.told(Search(tries=56), step)
    assert waits == [60, 120, 240, 480, 480]
    way.begin_go()
    assert not way.is_due(479) and way.is_due(480)
    # Something that paid is not another room.
    way.told(Search(moves=(1,), pays=True), 480)
    assert way.wait == 480 and way.first is None
    way.told(Search(moves=(3, 3, 2), room=True), 500)
    assert way.wait == 60 and way.first == 3
    assert not way.is_due(559) and way.is_due(560)


def test_a_search_that_tried_nothing_leaves_the_wait_as_it_was() -> None:
    """T-1253: in a fight, or after a game over, the game moves by itself: that says
    nothing of a way out, and on Boss's PC it kept the AI in an empty room for 480 steps."""
    way = WayOut(lambda: SCORE)
    way.begin_go()
    way.told(Search(restless=True), 60)
    assert way.wait == 60 and not way.is_due(119) and way.is_due(120)
    way.told(Search(tries=56), 120)
    way.told(Search(restless=True), 240)
    assert way.wait == 120


def test_a_new_go_begins_with_its_own_score() -> None:
    way = WayOut(lambda: SCORE)
    way.begin_go()
    way.saw(10, 200)
    way.begin_go()
    way.saw(5, 0)
    way.saw(20, 1)
    assert not way.is_due(79) and way.is_due(80)
