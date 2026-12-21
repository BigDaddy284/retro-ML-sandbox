"""T-1196: the AI finds its own shots and the lines they fly along.

A shot is a small thing that shows by the player soon after a press of a button that
is not a direction, and is further from the player at the next look. On Boss's PC
(20 Dec, T-1195) Bubble Bobble's shot was 8 by 10 pixels, 10 to 12 from the player at
the first look and 22 to 23 further at the next; Smash T.V.'s was a 5 by 1 dash, 6 to
10 from the player and 32 further a look, and the tracker gave it a new id at nearly
every look, so a shot is followed by where it goes; Balloon Fight has none.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence

import pytest

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.observation.tracking import Track
from retro_ai_lab.training.episode import EpisodeRunner
from retro_ai_lab.training.shots import (
    AIM_FOR,
    AWAY,
    LINE_SEEN,
    LINE_SHARE,
    REACH,
    SHOT_AREA,
    SOON,
    FiringLines,
    Shot,
    ShotFinder,
    direction_of,
)
from retro_ai_lab.training.vision import ScreenWatch
from retro_ai_lab.understanding.knowledge import Knowledge
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_diagonals_asked import seen
from tests.unit.training.test_held_asked import go
from tests.unit.training.test_vision import COIN, HERO, screen
from tests.unit.training.test_vision_what_cost_a_life import a_watch

ME = (100, 100, 16, 16)  # the player's box: its middle is at (108, 108)
FIRE = frozenset({"b"})
WALK = frozenset({"right"})
NOTHING: frozenset[str] = frozenset()

lab = going_back.lab  # the practice game behind the real services (pytest fixture)


def thing(track_id: int, x: int, y: int, w: int = 8, h: int = 10) -> Track:
    return Track(track_id, None, x, y, w, h, 0, 0)


def looks(
    finder: ShotFinder,
    seen_at: Sequence[tuple[int, Sequence[Track], frozenset[str]]],
    me: tuple[int, int, int, int] | None = ME,
) -> list[Shot]:
    """Each look: the step, the tracks in sight and the buttons held since the last."""
    out = []
    for step, tracks, pressed in seen_at:
        shot = finder.look(me, tracks, step=step, pressed=pressed)
        if shot is not None:
            out.append(shot)
    return out


def test_the_figures() -> None:
    assert (SHOT_AREA, REACH, SOON, AWAY, LINE_SEEN, AIM_FOR) == (100, 16, 4, 8, 3, 30)


def test_a_small_thing_leaving_the_player_after_a_press_is_a_shot() -> None:
    finder = ShotFinder()
    # Pressed at step 0; at step 2 an 8 by 10 thing shows 10 pixels right of the
    # player's box, and at step 4 it is 23 further on.
    (shot,) = looks(
        finder,
        [(0, [], FIRE), (2, [thing(1, 126, 104)], NOTHING), (4, [thing(1, 149, 103)], NOTHING)],
    )
    assert shot == Shot(direction=0, at=(130, 109), step=2)
    assert finder.shots(1)
    assert not finder.shots(2)


def test_a_thing_appearing_without_a_press_is_no_shot() -> None:
    flies = [(2, [thing(1, 126, 104)], NOTHING), (4, [thing(1, 149, 103)], NOTHING)]
    assert looks(ShotFinder(), [(0, [], WALK), *flies]) == []  # a direction is no fire
    assert looks(ShotFinder(), [(0, [], NOTHING), *flies]) == []
    # Pressed too long before: SOON steps is the most.
    late = [(SOON + 1, [thing(1, 126, 104)], NOTHING), (SOON + 3, [thing(1, 149, 103)], NOTHING)]
    assert looks(ShotFinder(), [(0, [], FIRE), *late]) == []
    on_time = [(SOON, [thing(1, 126, 104)], NOTHING), (SOON + 2, [thing(1, 149, 103)], NOTHING)]
    assert len(looks(ShotFinder(), [(0, [], FIRE), *on_time])) == 1


def test_a_thing_coming_towards_the_player_is_no_shot() -> None:
    comes = [(0, [thing(1, 124, 104)], FIRE), (2, [thing(1, 118, 104)], FIRE)]
    assert looks(ShotFinder(), comes) == []
    # Too far from the player when first seen, or too big, is none either.
    far = 116 + REACH + 1
    assert (
        looks(ShotFinder(), [(0, [thing(1, far, 104)], FIRE), (2, [thing(1, far + 23, 104)], FIRE)])
        == []
    )
    big = [(0, [thing(1, 120, 100, 12, 12)], FIRE), (2, [thing(1, 143, 100, 12, 12)], FIRE)]
    assert looks(ShotFinder(), big) == []
    # Nor with the player not seen.
    flies = [(0, [thing(1, 126, 104)], FIRE), (2, [thing(1, 149, 103)], FIRE)]
    assert looks(ShotFinder(), flies, me=None) == []


def test_a_thing_that_stays_put_is_no_shot() -> None:
    # A 2 by 2 speck by the player after a press, where it was at the next look too.
    speck = [(0, [thing(1, 120, 108, 2, 2)], FIRE), (2, [thing(1, 120, 108, 2, 2)], FIRE)]
    assert looks(ShotFinder(), speck) == []
    # And a step that moves it less than AWAY further.
    creeps = [
        (0, [thing(1, 120, 108, 2, 2)], FIRE),
        (2, [thing(1, 120 + AWAY - 1, 108, 2, 2)], FIRE),
    ]
    assert looks(ShotFinder(), creeps) == []


def test_eight_directions_each_counted() -> None:
    assert [direction_of(dx, dy) for dx, dy in ((1, 0), (1, -1), (0, -1), (-1, -1))] == [0, 1, 2, 3]
    assert [direction_of(dx, dy) for dx, dy in ((-1, 0), (-1, 1), (0, 1), (1, 1))] == [4, 5, 6, 7]
    assert direction_of(10, -4) == 0  # 21.8 degrees is still east
    assert direction_of(10, -5) == 1  # 26.6 is north-east
    for d in range(8):
        a = math.radians(45 * d)
        ux, uy = math.cos(a), -math.sin(a)  # the screen's y points down
        first = (108 + 18 * ux, 108 + 18 * uy)
        nxt = (first[0] + 20 * ux, first[1] + 20 * uy)
        tracks = [
            (0, [thing(1, round(first[0]) - 2, round(first[1]) - 2, 4, 4)], FIRE),
            (2, [thing(1, round(nxt[0]) - 2, round(nxt[1]) - 2, 4, 4)], NOTHING),
        ]
        (shot,) = looks(ShotFinder(), tracks)
        assert shot.direction == d


def test_the_direction_is_the_way_it_flew() -> None:
    # Fired from the top of the player (its middle at 108, 108): first seen up and to
    # the right of the middle, then flying flat to the right. It went right.
    flies = [(0, [thing(1, 120, 100, 4, 4)], FIRE), (2, [thing(1, 144, 100, 4, 4)], NOTHING)]
    assert direction_of(122 - 108, 102 - 108) == 1  # from the middle it looks up and right
    (shot,) = looks(ShotFinder(), flies)
    assert shot.direction == 0


def test_a_direction_is_a_line_after_three_shots() -> None:
    lines = FiringLines()
    assert lines.lines == frozenset() and not lines.shooting
    for n in range(LINE_SEEN - 1):
        lines.saw(Shot(0, (0, 0), n))
    lines.saw(Shot(3, (0, 0), 9))
    assert lines.lines == frozenset() and not lines.shooting
    lines.saw(Shot(0, (0, 0), 10))
    assert lines.lines == frozenset({0}) and lines.shooting
    assert lines.seen == (3, 0, 0, 1, 0, 0, 0, 0)


def test_a_direction_needs_a_share_of_the_shots_to_be_a_line() -> None:
    """T-1204: a few stray things in one way among many shots in others are no line."""
    assert LINE_SHARE == 1 / 20
    assert FiringLines((97, 0, 3, 0, 0, 0, 0, 0)).lines == frozenset({0})  # 3 of 100
    assert FiringLines((95, 0, 5, 0, 0, 0, 0, 0)).lines == frozenset({0, 2})  # 5 of 100
    assert FiringLines((0, 0, 3, 0, 0, 0, 0, 0)).lines == frozenset({2})  # 3 of 3
    assert FiringLines((2, 0, 2, 0, 0, 0, 0, 0)).lines == frozenset()  # never 3 in a way
    even = FiringLines((13,) * 8)  # a game that fires all eight ways alike
    assert even.lines == frozenset(range(8))


def test_the_aim_lasts_thirty_steps() -> None:
    lines = FiringLines()
    assert lines.aim(0) is None
    lines.saw(Shot(2, (0, 0), 100))
    assert lines.aim(100) == 2
    assert lines.aim(100 + AIM_FOR) == 2
    assert lines.aim(100 + AIM_FOR + 1) is None
    lines.saw(Shot(6, (0, 0), 140))
    assert lines.aim(150) == 6
    lines.forget_aim()  # a go's start
    assert lines.aim(150) is None
    assert lines.seen[2] == lines.seen[6] == 1  # what was seen is kept


def test_lines_round_trip_through_the_knowledge() -> None:
    lines = FiringLines()
    for d, n in ((0, 4), (4, 3), (1, 1)):
        for i in range(n):
            lines.saw(Shot(d, (0, 0), i))
    k = Knowledge("g")
    assert k.firing_lines is None
    k.firing_lines = lines.to_dict()
    back = Knowledge.from_dict(k.to_dict())
    again = FiringLines.from_dict(back.firing_lines)  # type: ignore[arg-type]
    assert again.seen == lines.seen and again.lines == frozenset({0, 4})
    assert again.aim(0) is None  # the aim is the go's own
    data = k.to_dict()
    del data["firing_lines"]
    assert Knowledge.from_dict(data).firing_lines is None  # from before
    for bad in ({"seen": [1, 2]}, {"seen": [-1] * 8}, {"seen": [True] * 8}, {}, "x"):
        with pytest.raises(ConfigurationError):
            FiringLines.from_dict(bad)  # type: ignore[arg-type]
    data["firing_lines"] = "x"
    with pytest.raises(ConfigurationError):
        Knowledge.from_dict(data)


def test_a_shot_whose_track_id_changes_is_followed() -> None:
    # Smash T.V.'s figures: the player's body is 7 by 12; fire is held throughout; a
    # 5 by 1 dash shows 8 pixels right of it and goes 32 further a look, under a new id
    # each time, and a new dash shows where the last one was a look before.
    me = (85, 118, 7, 12)
    finder = ShotFinder()

    def dash(track_id: int, x: int) -> Track:
        return thing(track_id, x, 124, 5, 1)

    assert finder.look(me, [dash(1, 100)], step=0, pressed=FIRE) is None
    shot = finder.look(me, [dash(2, 132), dash(3, 100)], step=2, pressed=FIRE)
    assert shot is not None and shot.direction == 0 and shot.step == 0
    assert finder.shots(2) and not finder.shots(3)  # the new dash is not taken for it
    shot = finder.look(me, [dash(4, 164), dash(5, 132), dash(6, 100)], step=4, pressed=FIRE)
    assert shot is not None and shot.step == 2  # the second dash
    assert finder.shots(4) and finder.shots(5) and not finder.shots(6)
    assert not finder.shots(2)  # no longer in sight
    # Out of sight: no longer followed.
    assert finder.look(me, [], step=6, pressed=NOTHING) is None
    assert not any(finder.shots(i) for i in range(7))


def test_with_the_capture_figures() -> None:
    # Bubble Bobble: the app's box for the dragon 60,114 8 by 15; fired one step
    # before; the shot 8 by 10, 11 pixels from the box, then 23 across and 1 up.
    (shot,) = looks(
        ShotFinder(),
        [(0, [], FIRE), (2, [thing(7, 79, 116)], NOTHING), (4, [thing(7, 102, 115)], NOTHING)],
        me=(60, 114, 8, 15),
    )
    assert shot.direction == 0
    # Smash T.V.: the body 85,118 7 by 12, fire held; a 5 by 1 dash 8 pixels off it,
    # then 32 further under another id.
    (shot,) = looks(
        ShotFinder(),
        [(0, [thing(1, 100, 124, 5, 1)], FIRE), (2, [thing(9, 132, 124, 5, 1)], FIRE)],
        me=(85, 118, 7, 12),
    )
    assert shot.direction == 0
    # Balloon Fight: both buttons flap, and nothing leaves the player.
    assert looks(ShotFinder(), [(s, [], FIRE) for s in range(0, 20, 2)], me=(100, 80, 16, 24)) == []


# ------------------------------------------------------------------ the watch and the runner


def test_a_watch_counts_a_shot_it_sees(caplog: pytest.LogCaptureFixture) -> None:
    # The hero is drawn at 40, 100 (12 by 16); a 6 by 8 thing shows 8 pixels right of
    # it after a press, then 24 further.
    def fired(pressed: frozenset[str]) -> ScreenWatch:
        watch = a_watch()
        watch.look(screen([(40, 100, HERO)]), pressed=pressed, step=0)
        watch.look(screen([(40, 100, HERO), (60, 104, COIN)]), pressed=NOTHING, step=2)
        watch.look(screen([(40, 100, HERO), (84, 104, COIN)]), pressed=NOTHING, step=4)
        return watch

    watch = fired(FIRE)
    # One shot of a sort counts nothing yet (T-1205): three of it are counted.
    assert watch.lines.seen == (0,) * 8
    assert watch.lines.aim(4) is None
    assert isinstance(watch.shots, ShotFinder)
    assert fired(NOTHING).lines.seen == (0,) * 8
    # What was seen of the sort is kept from go to go; the shots in flight are not.
    watch.begin_go()
    # Three seen: all three counted, one line, said once.
    with caplog.at_level(logging.INFO, logger="retro_ai_lab.training.vision"):
        for start in (10, 20):
            watch.look(screen([(40, 100, HERO)]), pressed=FIRE, step=start)
            watch.look(screen([(40, 100, HERO), (60, 104, COIN)]), pressed=NOTHING, step=start + 2)
            watch.look(screen([(40, 100, HERO), (84, 104, COIN)]), pressed=NOTHING, step=start + 4)
            watch.look(screen([(40, 100, HERO)]), pressed=NOTHING, step=start + 6)
    assert watch.lines.seen == (3, 0, 0, 0, 0, 0, 0, 0)
    assert watch.lines.lines == frozenset({0}) and watch.lines.aim(26) == 0
    said = [r.getMessage() for r in caplog.records if "firing lines" in r.getMessage()]
    assert said == ["The AI's shots fly right: it has seen 3, so that is one of its firing lines."]


def test_a_trial_watch_has_the_lines_but_changes_none() -> None:
    watch = a_watch()
    for d in (0, 0, 0):
        watch.lines.saw(Shot(d, (0, 0), 0))
    other = watch.trial(watch.mark())
    assert other.lines.lines == frozenset({0})
    other.lines.saw(Shot(4, (0, 0), 0))
    assert watch.lines.seen[4] == 0


def test_the_runner_passes_every_button_held_since_the_last_look(
    lab: going_back.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab.teach()
    told: list[tuple[int | None, frozenset[str]]] = []
    real = ScreenWatch.look

    def look(self: ScreenWatch, frame: object, **kw: object) -> None:
        told.append((kw.get("step"), kw.get("pressed")))  # type: ignore[arg-type]
        real(self, frame, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(ScreenWatch, "look", look)
    r: EpisodeRunner = go(lab, None, watch=seen(lab))
    lab.agent.script.clear()
    lab.agent.script.extend(
        [lab.move("a"), lab.move(), lab.move("right"), lab.move("a"), lab.move("right"), lab.move()]
    )
    for _ in range(6):
        assert r.step()
    # The watch looks every other step, from the first.
    assert told == [
        (0, frozenset({"a"})),
        (2, frozenset({"right"})),
        (4, frozenset({"a", "right"})),
    ]
