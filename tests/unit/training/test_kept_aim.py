"""T-1239: a fire button that keeps its way is known for one.

In some games one button fires the way the pad points, and another goes on firing the
way the first last fired, so that the player can walk one way and shoot another. The
game's answers (T-1213) show it: the second's shots go elsewhere than the way held
while the first's go along it.
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.training.shooting import WAYS_HELD, FireAnswers, Fired, FiringLines
from retro_ai_lab.training.shots import AIM_FOR
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_fire_answers import Asked, standing
from tests.unit.training.test_firing_seats import held_for
from tests.unit.training.test_held_asked import play
from tests.unit.training.test_last_chance_in_a_go import LOG, said

lab = going_back.lab  # the practice game behind the real services (pytest fixture)

E, NE, N, NW, WEST, SW, S, SE = range(8)


def shot(way: int, size: tuple[int, int] = (6, 4)) -> Fired:
    return Fired(way, size, 4.0)


def answers(*seen: tuple[str, int, int], times: int = 1) -> FireAnswers:
    """What askings said: (button, the way held, the way its shot flew)."""
    told = FireAnswers()
    for button, held, flew in seen * times:
        told.told(held_for(held), {button: (shot(flew),)})
    return told


def turning(button: str = "a") -> tuple[tuple[str, int, int], ...]:
    """That button fires every way held."""
    return tuple((button, way, way) for way in range(8))


# As a real game answered: b fires the way it was left at, now and then the way held.
KEPT = (
    ("b", S, S),
    ("b", N, N),
    ("b", E, E),
    ("b", E, S),
    ("b", E, S),
    *(("b", SE, E),) * 3,
    ("b", NE, E),
)


def two_guns() -> FiringLines:
    """a turns with the pad, b keeps its way."""
    return FiringLines(answers(*turning(), *turning(), *KEPT))


# ------------------------------------------------------------ the answers


def test_a_button_whose_shots_leave_the_way_held_keeps_its_way() -> None:
    told = answers(*turning(), *KEPT)
    assert told.keeps == {"b"}
    assert FireAnswers.from_dict(told.to_dict()).keeps == {"b"}


def test_one_shot_elsewhere_is_not_enough() -> None:
    assert answers(*turning(), ("b", N, N), ("b", E, S)).keeps == frozenset()
    assert answers(*turning(), ("b", E, S), ("b", SE, E)).keeps == {"b"}
    # However often it happened to be left at the way held.
    assert answers(*turning(), *(("b", N, N),) * 3, *(("b", SE, E),) * 2).keeps == {"b"}
    # As often along the way held as elsewhere: a stray thing on the screen.
    assert answers(*turning(), *(("b", E, S), ("b", E, E)) * 3).keeps == frozenset()


def test_shots_all_ways_at_once_keep_none() -> None:
    told = answers(*turning())
    for _ in range(5):
        for way in WAYS_HELD:
            told.told(way, {"b": tuple(shot(d) for d in range(8))})
    assert told.keeps == frozenset()


def test_where_no_other_button_goes_along_the_way_held_none_keeps_its_way() -> None:
    # The player fires the way it faces: up turns neither button.
    facing = tuple((b, held, E) for b in "ab" for held in (E, N, S)) * 3
    assert answers(*facing).keeps == frozenset()
    assert answers(*KEPT).keeps == frozenset()  # the only one that fires
    # The other was seen to follow only the ways this one follows too.
    told = answers(("a", E, E), ("b", E, E), ("b", S, WEST), *(("b", N, E),) * 3)
    assert told.keeps == frozenset()


def test_a_button_that_always_fires_one_way_keeps_nothing() -> None:
    always_up = tuple(("b", held, N) for held in (E, NE, N, NW, WEST)) * 3
    assert answers(*turning(), *turning(), *always_up).keeps == frozenset()


def test_the_button_that_turns_may_stray_now_and_then() -> None:
    told = answers(*turning(), *turning(), ("a", E, S), *KEPT)
    assert told.keeps == {"b"}


def test_two_that_each_leave_where_the_other_follows_keep_none() -> None:
    a = (("a", E, E), ("a", WEST, WEST), ("a", N, E))
    b = (("b", N, N), ("b", S, S), ("b", E, N))
    told = answers(*a, *b, times=3)
    assert told.keeps == frozenset()


# ------------------------------------------------------------ the aim


def test_the_kept_way_is_the_last_the_other_fired() -> None:
    own = two_guns()
    own.look(10, {"a", "up"}, {"a", "up"})
    assert own.aim(10) == N
    own.look(11, {"right"}, {"right"})  # walking turns nothing
    own.look(12, {"b", "right"}, {"b", "right"})
    assert own.aim(12) == N
    own.look(13, {"b"}, {"b"})
    assert own.aim(13) == N
    own.look(14, {"a", "down", "left"}, {"a", "down", "left"})
    assert own.aim(14) == SW
    own.look(15, {"b", "up"}, {"b", "up"})
    assert own.aim(15) == SW


def test_held_together_the_kept_way_counts() -> None:
    own = two_guns()
    own.look(10, {"a", "right"}, {"a", "right"})
    own.look(11, {"a", "b", "up"}, {"a", "b", "up"})
    assert own.aim(11) == E
    own.look(12, {"b", "up"}, {"b", "up"})
    assert own.aim(12) == E
    # Let go, the other fires where the player points now.
    own.look(13, {"a"}, {"a"})
    assert own.aim(13) == N


def test_before_the_other_fired_the_kept_way_is_not_known() -> None:
    own = two_guns()
    own.look(10, {"b", "right"}, {"b", "right"})
    assert own.aim(10) is None
    own.look(11, {"a", "b", "right"}, {"a", "b", "right"})
    assert own.aim(11) is None
    own.look(12, {"a", "right"}, {"a", "right"})
    assert own.aim(12) == E
    own.forget_aim()  # another go
    own.look(3, {"b", "up"}, {"b", "up"})
    assert own.aim(3) is None


def test_a_kept_way_does_not_run_out() -> None:
    own = two_guns()
    own.look(10, {"a", "up"}, {"a", "up"})
    assert own.aim(10 + 50 * AIM_FOR) == N
    assert own.aim(9) is None  # before the press
    turns_only = FiringLines(answers(*turning(), *turning()))
    turns_only.look(10, {"a", "up"}, {"a", "up"})
    assert turns_only.aim(10 + AIM_FOR) == N and turns_only.aim(11 + AIM_FOR) is None


def test_what_the_keeping_button_sent_says_not_where_the_player_points() -> None:
    # With up and right held only b was ever seen to fire, to the right: it was left so.
    a = tuple(seen for seen in turning() if seen[1] != NE)
    own = FiringLines(answers(*a, *a, *KEPT))
    own.look(10, {"a", "up"}, {"a", "up"})
    own.look(11, {"a", "up", "right"}, {"a", "up", "right"})
    assert own.aim(11) == N


def test_a_copy_keeps_the_way_and_changes_nothing_here() -> None:
    own = two_guns()
    own.look(10, {"a", "up"}, {"a", "up"})
    other = own.copy()
    other.look(11, {"b", "right"}, {"b", "right"})
    assert other.aim(11) == N
    other.look(12, {"a", "right"}, {"a", "right"})
    own.look(12, {"b"}, {"b"})
    assert other.aim(12) == E and own.aim(12) == N


# ------------------------------------------------------------ its own shots


def test_the_shot_of_a_keeping_button_is_its_own_every_way_the_other_fires() -> None:
    told = answers(*turning(), *turning(), *KEPT)
    told.told(held_for(N), {"a": (shot(N, (1, 6)),)})
    own = FiringLines(told)
    assert own.own({"b"}, WEST, (6, 4))  # b was never seen to fire left; a was
    assert own.own({"b"}, N, (3, 8)) and not own.own({"b"}, N, (20, 8))
    turns_only = FiringLines(answers(*turning(), *turning(), ("b", E, E), ("b", E, E)))
    assert not turns_only.own({"b"}, WEST, (6, 4))
    # A turning button is not taken for one that fires as the keeping one was seen to.
    a = tuple(seen for seen in turning() if seen[1] != S)
    assert not FiringLines(answers(*a, *a, *KEPT)).own({"a"}, S, (6, 4))


# ------------------------------------------------------------ the go


def test_the_log_says_once_which_button_keeps_its_way(
    lab: going_back.Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    lab.teach()
    told = answers(*turning(), *turning(), ("b", SE, E))
    Asked(monkeypatch, lab, {"a": (shot(E),), "b": (shot(S),)})
    with caplog.at_level(logging.INFO, logger=LOG):
        play(standing(lab, told, 190), lab, 181)
    assert told.keeps == {"b"}
    lines = [m for m in said(caplog) if "keeps" in m]
    assert lines == [
        "In this game b keeps firing the way a last fired, whatever is held: "
        "the AI's aim goes by that."
    ]
