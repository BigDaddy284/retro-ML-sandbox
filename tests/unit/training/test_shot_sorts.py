"""T-1205, T-1207: which next sighting is the same shot, flying.

The stage 4 check (T-1200) counted shots all 8 ways in every game. Replaying the
capture of 20 Dec showed why: a button that is not a direction is held at most looks,
so any new small thing by the player was a first sighting, and its next sighting could
be any small thing further out, even one on the screen all along. Now the next
sighting is the same thing or one not in sight when the shot first showed, and it must
have flown itself. (Which ways the player can fire is no longer read off these: the
game is asked, T-1214.)
"""

from __future__ import annotations

import pytest

from retro_ai_lab.observation.tracking import Track
from retro_ai_lab.training.shots import AWAY, Shot, ShotFinder

ME = (100, 100, 16, 16)  # the player's box: its middle is at (108, 108)
FIRE = frozenset({"b"})
NOTHING: frozenset[str] = frozenset()


def thing(track_id: int, x: int, y: int, w: int = 8, h: int = 10) -> Track:
    return Track(track_id, None, x, y, w, h, 0, 0)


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
