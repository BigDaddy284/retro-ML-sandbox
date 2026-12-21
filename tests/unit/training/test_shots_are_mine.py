"""T-1198: the player's own shots are none of the other things it sees.

A thing the shot finder follows as a shot (T-1196) is not the nearest moving thing
or thing that hurts, not a threat to look ahead for, not a mover the look-ahead plays
around, and is not blamed for a life lost.
"""

from __future__ import annotations

from retro_ai_lab.observation.sprites import SpriteTag
from retro_ai_lab.training.vision import ScreenWatch, side
from tests.unit.training.test_vision import COIN, HERO, screen, sprite
from tests.unit.training.test_vision_what_cost_a_life import a_watch

SPARK = sprite((0, 200, 0), 8, 8)  # small enough to be a shot
FIRE = frozenset({"b"})
NOTHING: frozenset[str] = frozenset()


def a_spark_hurts() -> ScreenWatch:
    """The hero walks into a spark and a life goes: sparks hurt."""
    watch = a_watch()
    watch.look(screen([(40, 100, HERO), (120, 100, SPARK)]))
    watch.look(screen([(109, 100, HERO), (120, 100, SPARK)]))
    watch.look(screen([(109, 100, HERO), (120, 100, SPARK)]))
    watch.look(screen([(109, 100, HERO), (120, 100, SPARK)]), lost=1)
    assert [r.tag for r in watch.roles()] == [SpriteTag.HAZARD]
    for _ in range(4):
        watch.look(screen([(40, 100, HERO)]))
    return watch


def fire(watch: ScreenWatch, pressed: frozenset[str]) -> tuple[int, int]:
    """The hero, at 40, presses (or not); a spark leaves it to the right, 18 pixels a
    look, while another comes at it from up and to the right, 10 a look. Returns the
    tracks of the two at the last look: the one leaving, the one coming."""
    watch.look(screen([(40, 100, HERO)]), pressed=pressed, step=0)
    for n, (mine, other) in enumerate(((60, 160), (78, 150), (96, 140))):
        watch.look(
            screen([(40, 100, HERO), (mine, 104, SPARK), (other, 60, SPARK)]),
            pressed=NOTHING,
            step=2 * (n + 1),
        )
    # (The screens' texture along the top is tracked too: 1 by 4 marks.)
    tracks = [t for t in watch.tracker.tracks() if t.missing == 0 and t.height > 4]
    (leaving,) = [t.id for t in tracks if t.y > 90 and t.x > 60]
    (coming,) = [t.id for t in tracks if t.y < 90]
    return leaving, coming


def middle(watch: ScreenWatch) -> tuple[int, int]:
    assert watch.me is not None
    x, y, w, h = watch.me
    return (x + w // 2, y + h // 2)


def test_a_shot_is_no_mover_threat_or_thing_that_hurts() -> None:
    watch = a_spark_hurts()
    leaving, coming = fire(watch, FIRE)
    assert watch.shots.shots(leaving) and not watch.shots.shots(coming)
    assert watch.movers() == (coming,)
    assert [track for track, _ in watch.threats()] == [coming]
    parts = dict(watch.parts())
    other = next(t for t in watch.tracker.tracks() if t.id == coming)
    mx, my = middle(watch)
    for name in ("mover", "hurts"):
        assert parts[f"screen:{name} dx"] == side(other.centre[0] - mx)
        assert parts[f"screen:{name} dy"] == side(other.centre[1] - my, near=None)


def test_the_same_thing_with_no_shot_is_all_of_those() -> None:
    watch = a_spark_hurts()
    leaving, coming = fire(watch, NOTHING)
    assert not watch.shots.shots(leaving)
    assert watch.movers() == (leaving, coming)  # the nearer first
    assert [track for track, _ in watch.threats()] == [leaving, coming]
    parts = dict(watch.parts())
    mine = next(t for t in watch.tracker.tracks() if t.id == leaving)
    mx, my = middle(watch)
    assert parts["screen:hurts dx"] == side(mine.centre[0] - mx)
    assert parts["screen:hurts dy"] == side(mine.centre[1] - my, near=None)


def flies_when_a_life_goes(pressed: frozenset[str]) -> ScreenWatch:
    """A coin leaves the hero; while it flies, closest to the hero, a life goes, three
    times over."""
    watch = a_watch()
    for _ in range(3):
        watch.look(screen([(40, 100, HERO)]), pressed=pressed, step=0)
        watch.look(screen([(40, 100, HERO), (60, 104, COIN)]), step=2)
        watch.look(screen([(40, 100, HERO), (78, 104, COIN)]), step=4)
        watch.look(screen([(40, 100, HERO), (96, 104, COIN)]), step=6, lost=1)
        for _ in range(6):
            watch.look(screen([(40, 100, HERO)]))
    return watch


def test_a_shot_is_not_blamed_for_a_life_lost() -> None:
    hurts = (SpriteTag.HAZARD, SpriteTag.ENEMY)
    assert any(r.tag in hurts for r in flies_when_a_life_goes(NOTHING).roles())
    assert not any(r.tag in hurts for r in flies_when_a_life_goes(FIRE).roles())
