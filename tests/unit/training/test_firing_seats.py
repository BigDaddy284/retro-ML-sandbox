"""T-1197: the brain sees an enemy on a firing line, and whether it is aiming along it.

Two seats in what the brain reads off the screen, only in a game whose shots have a
firing line (T-1196): which line the nearest thing that hurts lies on, and whether
the last shot went along it.
"""

from __future__ import annotations

from retro_ai_lab.learning.state import SCREEN_SEATS, StateEncoder
from retro_ai_lab.observation.memory import MemorySnapshot
from retro_ai_lab.observation.sprites import SpriteTag
from retro_ai_lab.training.shooting import WAYS_HELD, FireAnswers, Fired, FiringLines
from retro_ai_lab.training.shots import AIM_FOR, direction_of
from retro_ai_lab.training.vision import LEVEL, ScreenWatch
from retro_ai_lab.understanding.knowledge import Knowledge
from tests.unit.training.test_vision import COIN, HERO, WALKER, screen
from tests.unit.training.test_vision_threats import HERO_AT, cost_a_life
from tests.unit.training.test_vision_what_cost_a_life import a_watch

STEP = 500  # the go's step at the looks here


def held_for(direction: int) -> tuple[str, ...]:
    """What is held to point that way."""
    for way in WAYS_HELD:
        dx = ("right" in way) - ("left" in way)
        dy = ("down" in way) - ("up" in way)
        if direction_of(dx, dy) == direction:
            return way
    raise AssertionError(direction)


def lines(*directions: int, times: int = 2) -> FiringLines:
    """The game has shown that b fires these ways, each as the stick points."""
    told = FireAnswers()
    for d in directions:
        for _ in range(times):
            told.told(held_for(d), {"b": (Fired(d, (6, 4), 4.0),)})
    return FiringLines(told)


def shoots(watch: ScreenWatch, direction: int, step: int) -> None:
    """The player points that way and presses b."""
    watch.lines.look(step, {"b", *held_for(direction)}, held_for(direction))


def a_hunted_watch(*directions: int) -> ScreenWatch:
    """A watch that has learned the walker hurts, with these firing lines."""
    watch = a_watch()
    cost_a_life(watch)
    watch.lines = lines(*directions)
    return watch


def middle(watch: ScreenWatch) -> tuple[int, int]:
    watch.look(screen([(HERO_AT, 100, HERO)]), step=STEP)
    assert watch.me is not None
    x, y, w, h = watch.me
    return (x + w // 2, y + h // 2)


def walkers_at(watch: ScreenWatch, *offsets: tuple[int, int]) -> dict[str, int]:
    """Look with walkers whose middles are these offsets from the hero's; the seats."""
    mx, my = middle(watch)
    things = [(HERO_AT, 100, HERO)] + [(mx + dx - 7, my + dy - 7, WALKER) for dx, dy in offsets]
    watch.look(screen(things), step=STEP)
    return {name: v for name, v in watch.parts() if name in ("screen:line", "screen:aim")}


def test_no_seats_in_a_game_with_no_shots() -> None:
    watch = a_hunted_watch()
    assert walkers_at(watch, (60, 0)) == {}
    # Shots seen, but each way in one asking only: still none.
    watch.lines = lines(*range(8), times=1)
    assert walkers_at(watch, (60, 0)) == {}


def test_an_enemy_level_to_the_right_is_on_line_e() -> None:
    watch = a_hunted_watch(0)
    assert walkers_at(watch, (60, 0)) == {"screen:line": 1, "screen:aim": 0}
    assert walkers_at(watch, (60, LEVEL)) == {"screen:line": 1, "screen:aim": 0}
    assert walkers_at(watch, (60, LEVEL + 3)) == {"screen:line": 0, "screen:aim": 0}
    assert walkers_at(watch, (60, -40)) == {"screen:line": 0, "screen:aim": 0}
    # The seats come last, and the parts keep within their seats.
    parts = watch.parts()
    assert [n for n, _ in parts[-2:]] == ["screen:line", "screen:aim"]
    assert len(parts) <= SCREEN_SEATS


def test_an_enemy_at_45_degrees_is_on_a_diagonal_only_if_it_is_a_line() -> None:
    # Up and to the right, 4 pixels short of the exact diagonal: within LEVEL of it.
    assert walkers_at(a_hunted_watch(0), (40, -36)) == {"screen:line": 0, "screen:aim": 0}
    assert walkers_at(a_hunted_watch(0, 1), (40, -36)) == {"screen:line": 2, "screen:aim": 0}
    # Further off the diagonal: on none.
    assert walkers_at(a_hunted_watch(0, 1), (40, -20)) == {"screen:line": 0, "screen:aim": 0}
    # Down and to the left.
    assert walkers_at(a_hunted_watch(5), (-30, 30)) == {"screen:line": 6, "screen:aim": 0}


def test_the_nearest_on_a_line_wins_over_a_nearer_one_off_it() -> None:
    watch = a_hunted_watch(0)
    # One close by, up and to the right (on no line), one further off, level.
    assert walkers_at(watch, (24, -30), (90, 0)) == {"screen:line": 1, "screen:aim": 0}
    # Two on lines: the nearer.
    watch = a_hunted_watch(0, 2)
    assert walkers_at(watch, (90, 0), (0, -50)) == {"screen:line": 3, "screen:aim": 0}


def test_aim_yes_no_unknown() -> None:
    watch = a_hunted_watch(0, 2, 4)
    shoots(watch, 0, STEP - 10)
    assert walkers_at(watch, (60, 0)) == {"screen:line": 1, "screen:aim": 2}
    shoots(watch, 2, STEP - 10)  # the last shot went up
    assert walkers_at(watch, (60, 0)) == {"screen:line": 1, "screen:aim": 1}
    shoots(watch, 0, STEP - AIM_FOR - 1)  # too long ago
    assert walkers_at(watch, (60, 0)) == {"screen:line": 1, "screen:aim": 0}
    # Nothing on a line: the aim says nothing either.
    shoots(watch, 0, STEP)
    assert walkers_at(watch, (60, -40)) == {"screen:line": 0, "screen:aim": 0}


def test_an_enemy_behind_is_on_the_line_and_aim_says_no() -> None:
    # The player fires both ways, and last fired right; a walker comes from the left.
    watch = a_hunted_watch(0, 4)
    shoots(watch, 0, STEP)
    assert walkers_at(watch, (-36, 0)) == {"screen:line": 5, "screen:aim": 1}


def test_the_state_holds_both_seats() -> None:
    watch = a_hunted_watch(0)
    shoots(watch, 0, STEP)
    walkers_at(watch, (60, 0))
    enc = StateEncoder(Knowledge("g"), most=8)
    enc.set_screen(watch.parts)
    state = enc.encode(MemorySnapshot(0, {"ram": bytes(16)}))
    assert ("screen:line", 1) in state.parts and ("screen:aim", 2) in state.parts
    words = state.describe()
    assert "an enemy on its firing line=1" in words
    assert "aiming along it=2" in words


def met_safely(watch: ScreenWatch, times: int = 3) -> None:
    """A walker touches the hero this often and nothing is lost."""
    for _ in range(times):
        watch.look(screen([(HERO_AT, 100, HERO)]), step=STEP)
        watch.look(screen([(HERO_AT, 100, HERO), (60, 100, WALKER)]), step=STEP)
        for _ in range(51):  # touching, until the touch has waited too long
            watch.look(screen([(49, 100, HERO), (60, 100, WALKER)]), step=STEP)


def test_a_kind_that_ever_cost_a_life_is_aimed_at_though_mostly_met_safely() -> None:
    # T-1210: in a crowded arena most touches cost nothing, so the kind reads as harmless.
    watch = a_hunted_watch(0)
    met_safely(watch)
    (role,) = watch.roles()
    assert role.tag is SpriteTag.OTHER
    shoots(watch, 0, STEP)
    assert walkers_at(watch, (60, 0)) == {"screen:line": 1, "screen:aim": 2}
    # Only the firing seats look at it: it is still not "found to hurt".
    names = [name for name, _ in watch.parts()]
    assert not any(name.startswith("screen:hurts") for name in names)


def test_a_kind_that_never_cost_a_life_is_not_aimed_at() -> None:
    # Touched, and nothing lost; the hero's shots do have a line.
    watch = a_watch()
    met_safely(watch, times=1)
    assert [r.tag for r in watch.roles()] == [SpriteTag.OTHER]
    watch.lines = lines(0)
    assert walkers_at(watch, (60, 0)) == {"screen:line": 0, "screen:aim": 0}


def test_every_kind_that_cost_a_life_is_aimed_at_not_the_last_alone() -> None:
    watch = a_hunted_watch(0)
    met_safely(watch)
    # The coin costs the next life: the walker is still one to aim at.
    watch.look(screen([(HERO_AT, 100, HERO)]), step=STEP)
    watch.look(screen([(HERO_AT, 100, HERO), (60, 100, COIN)]), step=STEP)
    watch.look(screen([(49, 100, HERO), (60, 100, COIN)]), step=STEP, lost=1)
    assert len(watch.costly()) == 2
    assert walkers_at(watch, (60, 0)) == {"screen:line": 1, "screen:aim": 0}
