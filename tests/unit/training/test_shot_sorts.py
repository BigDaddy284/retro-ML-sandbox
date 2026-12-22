"""T-1205: a shot must repeat before it counts.

The stage 4 check (T-1200) counted shots all 8 ways in every game. Replaying the
capture of 20 Dec showed why: a button that is not a direction is held at most looks,
so any new small thing by the player was a first sighting, and its next sighting could
be any small thing further out, even one on the screen all along. Now the next
sighting is the same thing or one not in sight when the shot first showed, and a sort
of shot (its size when first seen, its flight to the next look, a button held for it)
is counted only once three have been seen.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.observation.tracking import Track
from retro_ai_lab.training.shots import (
    AWAY,
    FINDER,
    KIND_FLIGHT,
    KIND_OF_MOST,
    KIND_SEEN,
    KIND_SHARE,
    KIND_SIDE,
    KINDS_KEPT,
    FiringLines,
    Shot,
    ShotFinder,
)

ME = (100, 100, 16, 16)  # the player's box: its middle is at (108, 108)
FIRE = frozenset({"b"})
NOTHING: frozenset[str] = frozenset()


def thing(track_id: int, x: int, y: int, w: int = 8, h: int = 10) -> Track:
    return Track(track_id, None, x, y, w, h, 0, 0)


def shot(
    step: int,
    *,
    direction: int = 0,
    size: tuple[int, int] = (6, 8),
    flight: float = 24.0,
    fire: frozenset[str] = FIRE,
) -> Shot:
    return Shot(direction, (0, 0), step, size=size, flight=flight, fire=fire)


def test_the_figures() -> None:
    assert KIND_OF_MOST == 1 / 10
    assert (KIND_SEEN, KIND_SIDE, KIND_FLIGHT, KIND_SHARE, KINDS_KEPT, FINDER) == (
        3,
        1,
        4,
        1 / 5,
        64,
        3,
    )


# ------------------------------------------------------------------ the next sighting


def test_a_thing_already_in_sight_is_no_next_sighting() -> None:
    # A shot shows 10 pixels right of the player after a press; a speck 33 pixels off
    # the player has been in sight all along. At the next look the shot is gone.
    speck = thing(9, 149, 103)

    def fly(then: list[Track]) -> Shot | None:
        finder = ShotFinder()
        assert finder.look(ME, [speck], step=0, pressed=FIRE) is None
        assert finder.look(ME, [thing(1, 126, 104), speck], step=2, pressed=NOTHING) is None
        return finder.look(ME, then, step=4, pressed=NOTHING)

    assert fly([speck]) is None  # the speck was there before: it is not the shot
    found = fly([thing(5, 149, 103)])  # a new thing there is the shot, under a new id
    assert found is not None and found.direction == 0 and found.step == 2
    found = fly([thing(1, 149, 103), speck])  # the shot itself is
    assert found is not None and found.direction == 0


def test_a_thing_that_stands_still_while_the_player_leaves_is_no_shot() -> None:
    """T-1207: most false shots in the 22 Dec recording had not moved at all; the
    player, or its box, had."""

    def seen_next(x: int) -> Shot | None:
        finder = ShotFinder()
        assert finder.look(ME, [], step=0, pressed=FIRE) is None
        assert finder.look(ME, [thing(1, 126, 104)], step=2, pressed=NOTHING) is None
        # The player has gone 20 pixels left, so all it left behind is further off.
        left = (ME[0] - 20, *ME[1:])
        return finder.look(left, [thing(1, x, 104)], step=4, pressed=NOTHING)

    assert seen_next(126) is None  # stood still
    assert seen_next(126 + AWAY - 1) is None  # crept
    found = seen_next(126 + AWAY)
    assert found is not None and found.flight == AWAY


def test_a_shot_is_not_followed_to_a_thing_standing_where_it_was() -> None:
    finder = ShotFinder()
    finder.look(ME, [], step=0, pressed=FIRE)
    finder.look(ME, [thing(1, 126, 104)], step=2, pressed=NOTHING)
    assert finder.look(ME, [thing(1, 149, 104)], step=4, pressed=NOTHING) is not None
    assert finder.shots(1)
    left = (ME[0] - 20, *ME[1:])
    finder.look(left, [thing(1, 149, 104)], step=6, pressed=NOTHING)
    assert not finder.shots(1)


def test_a_shot_says_its_size_its_flight_and_the_buttons_held() -> None:
    finder = ShotFinder()
    assert finder.look(ME, [], step=0, pressed=frozenset({"b", "right"})) is None
    assert finder.look(ME, [thing(1, 126, 104, 6, 8)], step=2, pressed=NOTHING) is None
    found = finder.look(ME, [thing(1, 150, 103, 8, 10)], step=4, pressed=NOTHING)
    assert found is not None
    assert found.size == (6, 8)  # as first seen
    assert found.flight == pytest.approx(25.0)  # (129, 108) to (154, 108)
    assert found.fire == frozenset({"b"})  # the direction held is no fire button
    # A later press of another button is what the next shot follows.
    finder.forget()
    finder.look(ME, [], step=0, pressed=frozenset({"a"}))
    finder.look(ME, [thing(1, 126, 104, 6, 8)], step=2, pressed=NOTHING)
    found = finder.look(ME, [thing(1, 150, 104, 8, 10)], step=4, pressed=NOTHING)
    assert found is not None and found.fire == frozenset({"a"})


# ------------------------------------------------------------------ sorts of shot


def test_a_sort_counts_from_its_third_shot() -> None:
    lines = FiringLines()
    first, second, third, fourth = shot(10), shot(20), shot(30), shot(40)
    assert lines.sighted(first) == ()
    assert lines.sighted(second) == ()
    assert lines.seen == (0,) * 8 and lines.aim(20) is None
    assert lines.sighted(third) == (first, second, third)  # all three, in order
    assert lines.seen == (3, 0, 0, 0, 0, 0, 0, 0)
    assert lines.lines == frozenset({0})
    assert lines.aim(30) == 0 and lines.aim(10 + 30 + 1) == 0  # the aim is the third's
    assert lines.sighted(fourth) == (fourth,)
    assert lines.seen[0] == 4


def test_one_moment_played_again_is_one_shot() -> None:
    """T-1207: goes that play the way remembered show the same moment again, at the same
    step and place. In the 22 Dec recording three false sorts came of one moment each,
    seen in goes 16, 17 and 18."""
    lines = FiringLines()
    moment = shot(385, direction=6)
    for _ in range(KIND_SEEN + 2):
        assert lines.sighted(moment) == ()
    assert lines.seen == (0,) * 8
    # Another step, or another place at that step, is another shot.
    assert lines.sighted(shot(387, direction=6)) == ()
    elsewhere = replace(moment, at=(9, 9))
    assert lines.sighted(elsewhere) == (moment, shot(387, direction=6), elsewhere)
    # A sort that is counted is the player's: its shots count each time they are seen.
    assert lines.sighted(moment) == (moment,)


def test_a_sort_needs_a_tenth_of_the_commonest_sorts_shots() -> None:
    """T-1207: other things make sorts too, slowly. In the 22 Dec recording five of them
    stood at two shots after 17 minutes, where the real shot had 29; in an hour they
    would reach three. A sort is measured against the commonest, however long the run."""
    lines = FiringLines()
    for step in range(41):
        lines.sighted(shot(step))
    odd = [shot(100 + n, size=(20, 2), direction=6) for n in range(5)]
    for s in odd[:4]:
        assert lines.sighted(s) == ()  # three and four are less than a tenth of 41
    assert lines.sighted(odd[4]) == tuple(odd)  # five are more: all five count
    assert lines.seen == (41, 0, 0, 0, 0, 0, 5, 0)
    # What a sort has is kept in a copy, so a trial asks for as much.
    other = FiringLines()
    for step in range(41):
        other.sighted(shot(step))
    trial = other.copy()
    for s in odd[:4]:
        assert trial.sighted(s) == ()


def test_the_shots_of_a_sort_may_fly_any_way() -> None:
    lines = FiringLines()
    assert lines.sighted(shot(0, direction=4)) == ()
    assert lines.sighted(shot(1, direction=0)) == ()
    assert len(lines.sighted(shot(2, direction=2))) == 3
    assert lines.seen == (1, 0, 1, 0, 1, 0, 0, 0)


def test_other_sizes_flights_and_buttons_are_other_sorts() -> None:
    def counted(*shots: Shot) -> int:
        lines = FiringLines()
        for step, s in enumerate(shots):  # each at a step of its own (T-1207)
            lines.sighted(replace(s, step=step))
        return sum(lines.seen)

    base = shot(0)
    assert counted(base, base, base) == 3
    # Each side may be one pixel out.
    assert counted(base, shot(1, size=(7, 9)), shot(2, size=(5, 7))) == 3
    assert counted(base, base, shot(2, size=(8, 8))) == 0
    assert counted(base, base, shot(2, size=(6, 10))) == 0
    # The flight may be 4 pixels out, or a fifth of it where that is more.
    assert counted(base, base, shot(2, flight=28.0)) == 3
    assert counted(base, base, shot(2, flight=29.0)) == 0
    far = shot(0, flight=40.0)
    assert counted(far, far, shot(2, flight=48.0)) == 3
    assert counted(far, far, shot(2, flight=49.0)) == 0
    # A button held for every one of them.
    assert counted(base, base, shot(2, fire=frozenset({"a"}))) == 0
    assert counted(base, base, shot(2, fire=frozenset({"a", "b"}))) == 3


def test_a_sorts_buttons_narrow_to_those_held_for_all_its_shots() -> None:
    lines = FiringLines()
    s1 = shot(0, fire=frozenset({"a", "b"}))
    s2 = shot(1, fire=frozenset({"b"}))
    assert lines.sighted(s1) == () and lines.sighted(s2) == ()
    # Now only "b" is held for all of them: a shot after "a" alone is another sort.
    assert lines.sighted(shot(2, fire=frozenset({"a"}))) == ()
    s4 = shot(3, fire=frozenset({"b", "x"}))
    assert lines.sighted(s4) == (s1, s2, s4)


def test_at_most_64_sorts_not_yet_counted_are_kept() -> None:
    lines = FiringLines()
    for i in range(KINDS_KEPT + 1):  # one more than are kept: the first is dropped
        assert lines.sighted(shot(i, size=(3 * i, 1))) == ()
    # The first sort was dropped: two more of it count nothing.
    assert lines.sighted(shot(100, size=(0, 1))) == ()
    assert lines.sighted(shot(101, size=(0, 1))) == ()
    assert lines.seen == (0,) * 8
    # The third is still kept (that made room for the first again by dropping the second).
    assert lines.sighted(shot(102, size=(6, 1))) == ()
    assert len(lines.sighted(shot(103, size=(6, 1)))) == 3


def test_a_copy_keeps_the_sorts_apart() -> None:
    lines = FiringLines()
    lines.sighted(shot(0))
    lines.sighted(shot(1))
    other = lines.copy()
    assert len(other.sighted(shot(2))) == 3
    assert lines.seen == (0,) * 8  # the copy's shots are its own
    assert len(lines.sighted(shot(3))) == 3


# ------------------------------------------------------------------ the saved record


def test_the_record_says_which_finder_counted_it() -> None:
    lines = FiringLines((0, 0, 0, 0, 3, 0, 0, 0))
    data = lines.to_dict()
    assert data == {"seen": [0, 0, 0, 0, 3, 0, 0, 0], "finder": FINDER}
    assert FiringLines.from_dict(data).seen == lines.seen
    assert not FiringLines.outdated(data)
    old = {"seen": [0, 0, 0, 0, 3, 0, 0, 0]}
    assert FiringLines.outdated(old)
    assert FiringLines.outdated({"seen": [0] * 8, "finder": 2})
    with pytest.raises(ConfigurationError):
        FiringLines.from_dict(old)
