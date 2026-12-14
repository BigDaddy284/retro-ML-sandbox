"""T-1167: a way left at the same step two goes running is cut to the part still played.

A go that begins with the way the AI remembers and leaves it before its end (it saw
a life going and went back into it) is held against what the way was remembered
for. Where that figure holds pay nothing gives any more, no go reaches it, and no
go plays the whole way to put it right (T-1026): every go was the same go. The
second such go running that ends the same now drops the steps of the way that are
not played, and the way is worth what that go was paid for the rest.
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.training.route import Route
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import Lab, steps
from tests.unit.training.test_remembered_way import planted, remembering

lab = going_back.lab  # the practice game behind the real services (pytest fixture)

EPISODE = "retro_ai_lab.training.episode"

A, B, C = 1, 2, 3  # three moves
HERE = ("training", 1)  # a saved spot goes start from
THERE = ("training", 2)

# Six steps remembered for 30: 24 of it paid once only, at the fifth step.
REMEMBERED = [(A, 1.0), (A, 2.0), (B, 3.0), (B, 4.0), (C, 29.0), (C, 30.0)]
WAY = (A, A, B, B, C, C)
# A go that plays three steps of it, goes back one and plays something else.
FIRST_THREE = [(A, 1.0), (A, 2.0), (B, 3.0)]
ELSE = [(C, 2.0), (C, 5.0), (A, 5.0)]  # from the third step on: paid 5 at most


def played(route: Route, moves: list[tuple[int | None, float]]) -> None:
    for move, paid in moves:
        route.did(move, paid)


def remembering_way(moves: list[tuple[int, float]] = REMEMBERED) -> Route:
    route = Route()
    route.begin(HERE)
    played(route, list(moves))
    assert route.end() and route.unplayed == 0
    return route


def leaves(route: Route, then: list[tuple[int, float]] = ELSE, start: object = HERE) -> bool:
    """A go that begins with the way, leaves it after two steps and plays ``then``."""
    began = route.begin(start)  # type: ignore[arg-type]
    assert route.unplayed == 0
    played(route, FIRST_THREE[: len(began)])
    if len(began) >= 3:
        route.went_back(1)
    played(route, list(then))
    return route.end()


def test_the_second_go_that_leaves_the_way_the_same_drops_what_is_not_played() -> None:
    route = remembering_way()
    assert leaves(route) is False
    assert (route.moves, route.paid, route.unplayed) == (WAY, 30.0, 0)  # one go alone
    # The second: the two steps both played are kept, paid as now, and the story,
    # paid more beyond them, is the way.
    assert leaves(route) is True
    assert (route.moves, route.paid, route.unplayed) == ((A, A, C, C), 5.0, 4)
    assert route.paid_by == ((), (), (), ())
    # The next go begins with that, and none of it is dropped again.
    assert route.begin(HERE) == (A, A, C, C)
    assert route.unplayed == 0
    played(route, [(A, 1.0), (A, 2.0), (C, 2.0), (C, 5.0), (B, 5.0)])
    assert route.end() is False
    assert (route.moves, route.paid, route.unplayed) == ((A, A, C, C), 5.0, 0)


def test_the_steps_kept_take_the_gos_figures_and_end_where_they_pay_the_most() -> None:
    # The way's first two steps were remembered for 2; now only the first pays, 0.5,
    # and what the go plays after leaving pays nothing more.
    route = remembering_way()
    nothing = [(C, 0.5), (C, 0.5)]

    def go() -> bool:
        route.begin(HERE)
        played(route, [(A, 0.5), (A, 0.5), (B, 0.5)])
        route.went_back(1)
        played(route, nothing)
        return route.end()

    assert go() is False and route.moves == WAY
    assert go() is False  # nothing beyond the kept steps paid more
    assert (route.moves, route.paid, route.unplayed) == ((A,), 0.5, 5)


def test_what_paid_the_steps_kept_is_this_gos() -> None:
    route = Route()
    route.begin(HERE)
    for move, paid in REMEMBERED:
        route.did(move, paid, [("old", 1.0)])
    assert route.end()

    def go() -> bool:
        route.begin(HERE)
        route.did(A, 1.0, [("new", 1.0)])
        route.did(A, 2.0, [("new", 1.0)])
        route.did(C, 2.0)
        return route.end()

    assert go() is False and go() is False
    assert (route.moves, route.paid, route.unplayed) == ((A, A), 2.0, 4)
    assert route.paid_by == ((("new", 1.0),), (("new", 1.0),))


def test_with_nothing_paid_above_zero_no_way_is_left() -> None:
    route = remembering_way()
    for second in (False, True):
        route.begin(HERE)
        played(route, [(A, 0.0), (B, 0.0), (B, 0.0)])
        assert route.end() is False
        assert (route.moves, route.unplayed) == (((), 6) if second else (WAY, 0))
    assert route.paid == 0.0 and route.start == HERE


def test_goes_that_leave_at_the_first_step_leave_their_story_where_it_was_paid() -> None:
    route = remembering_way()
    for second in (False, True):
        route.begin(HERE)
        played(route, [(B, 0.0), (B, 3.0), (B, 3.0)])
        assert route.end() is second
    assert (route.moves, route.paid, route.unplayed) == ((B, B), 3.0, 6)


@pytest.mark.parametrize(
    "other",
    [
        [(C, 2.0), (C, 5.0)],  # a shorter story
        [(C, 2.0), (C, 4.0), (A, 4.0)],  # paid less at most
        [(C, 2.0), (C, 6.0), (A, 6.0)],  # paid more at most
    ],
    ids=["length", "less", "more"],
)
def test_a_second_go_that_differs_changes_nothing_and_is_a_first(
    other: list[tuple[int, float]],
) -> None:
    route = remembering_way()
    assert leaves(route) is False
    assert leaves(route, other) is False
    assert (route.moves, route.paid, route.unplayed) == (WAY, 30.0, 0)
    # ... and the same again after it is the second of a new pair.
    assert leaves(route, other) is True
    assert route.unplayed == 4 and route.moves[:2] == (A, A)


def test_a_second_go_that_leaves_at_another_step_changes_nothing() -> None:
    route = remembering_way()
    assert leaves(route) is False
    # Leaves after three steps, with a story as long and paid as much.
    route.begin(HERE)
    played(route, [*FIRST_THREE, (C, 5.0), (A, 5.0)])
    assert route.end() is False
    assert (route.moves, route.paid, route.unplayed) == (WAY, 30.0, 0)
    assert leaves(route) is False  # the first of a new pair
    assert route.moves == WAY


def test_a_go_that_plays_the_whole_way_between_them_breaks_the_pair() -> None:
    route = remembering_way()
    assert leaves(route) is False
    route.begin(HERE)
    played(route, [*REMEMBERED, (A, 30.0)])  # paid as remembered: left as it is
    assert route.end() is False
    assert leaves(route) is False
    assert (route.moves, route.paid, route.unplayed) == (WAY, 30.0, 0)
    assert leaves(route) is True


def test_a_go_that_does_better_between_them_breaks_the_pair() -> None:
    route = remembering_way()
    assert leaves(route) is False
    grand = [(C, 2.0), (C, 40.0), (A, 40.0), (A, 40.0)]
    assert leaves(route, grand) is True
    assert (route.moves, route.paid) == ((A, A, C, C), 40.0)
    # The new way is left as the old one was, by a go as long as the first and paid
    # as much: the note of that one is gone.
    route.begin(HERE)
    played(route, [(A, 1.0), (A, 2.0), (B, 5.0), (B, 5.0), (B, 5.0)])
    assert route.end() is False
    assert (route.moves, route.paid, route.unplayed) == ((A, A, C, C), 40.0, 0)


def test_a_go_from_nowhere_between_them_breaks_the_pair() -> None:
    route = remembering_way()
    assert leaves(route) is False
    assert route.begin(None) == ()
    played(route, [(A, 1.0)])
    assert route.end() is False
    assert leaves(route) is False
    assert (route.moves, route.unplayed) == (WAY, 0)


def test_a_go_whose_story_was_cut_to_nothing_between_them_breaks_the_pair() -> None:
    route = remembering_way([(A, 1.0), (A, 2.0), (B, 3.0), (B, 4.0), (C, 29.0), (C, 30.0)])
    assert leaves(route) is False
    route.begin(HERE)
    played(route, [(B, 0.0)])
    route.lost(4)  # a life lost at once: nothing of the story is left
    assert route.end() is False
    assert leaves(route) is False
    assert (route.moves, route.unplayed) == (WAY, 0)


def test_a_way_cut_for_a_lost_life_in_the_go_is_left_as_the_loss_says() -> None:
    route = remembering_way()

    def go() -> bool:
        route.begin(HERE)
        played(route, FIRST_THREE)
        assert route.failed(1)  # a life went on the third step: the way ends before it
        route.lost(1)
        return route.end()

    assert go() is False
    assert (route.moves, route.paid, route.unplayed) == ((A, A), 2.0, 0)


def test_a_go_in_which_the_way_was_cut_is_no_first_of_a_pair() -> None:
    # The way's last four steps are paid for by a row that goes in the middle of a go.
    route = Route()
    route.begin(HERE)
    for at, (move, _) in enumerate(REMEMBERED):
        route.did(move, float(at + 1), [("row" if at < 2 else "clock", 1.0)])
    assert route.end() and route.paid == 6.0

    def go() -> bool:
        route.begin(HERE)
        route.did(A, 1.0, [("row", 1.0)])
        route.did(B, 1.0)
        return route.end()

    route.begin(HERE)
    route.did(A, 1.0, [("row", 1.0)])
    route.did(B, 1.0)
    assert route.gone(["clock"]) == {"clock"}  # the way ends where what is left pays
    assert route.end() is False
    assert (route.moves, route.paid, route.unplayed) == ((A, A), 2.0, 0)
    # The go after begins with the two steps, leaves them after one, and its story is
    # as long and paid as much: it is the first to leave the way it began with.
    assert go() is False
    assert (route.moves, route.paid, route.unplayed) == ((A, A), 2.0, 0)
    assert go() is False  # and the one after that is the second
    assert (route.moves, route.paid, route.unplayed) == ((A,), 1.0, 1)


def test_a_way_made_again_in_the_go_is_not_cut_as_well() -> None:
    # T-1026: the go played all of it, was paid less, went back into it and did no
    # better. Twice the same: the way is what T-1026 made of it.
    route = remembering_way()

    def go() -> bool:
        began = route.begin(HERE)
        played(route, [(move, 1.0) for move in began])
        route.went_back(len(began) - 1) if len(began) > 1 else None
        played(route, [(C, 1.0)])
        return route.end()

    assert go() is False
    assert (route.moves, route.paid, route.shortened, route.unplayed) == ((A,), 1.0, 5, 0)
    assert go() is False and go() is False
    assert (route.moves, route.paid, route.unplayed) == ((A,), 1.0, 0)


def test_forgetting_the_way_drops_the_note() -> None:
    route = remembering_way()
    assert leaves(route) is False
    route.forget()
    route.begin(HERE)
    played(route, REMEMBERED)  # type: ignore[arg-type]
    assert route.end() is True
    assert leaves(route) is False
    assert (route.moves, route.unplayed) == (WAY, 0)


def test_a_way_taken_up_from_what_was_written_down_drops_the_note() -> None:
    route = remembering_way()
    written = route.to_dict()
    assert leaves(route) is False
    route.take_up(written, HERE)
    assert leaves(route) is False
    assert (route.moves, route.unplayed) == (WAY, 0)
    assert leaves(route) is True
    # ... and what it dropped is not carried into a way taken up after.
    assert route.unplayed == 4
    route.take_up(written, HERE)
    assert (route.moves, route.unplayed) == (WAY, 0)


def test_a_go_from_another_start_drops_the_note() -> None:
    route = remembering_way()
    assert leaves(route) is False
    route.begin(THERE)
    played(route, REMEMBERED)  # type: ignore[arg-type]
    assert route.end() is True
    assert leaves(route, start=THERE) is False
    assert (route.moves, route.unplayed) == (WAY, 0)


def test_a_second_end_of_the_same_go_is_no_second_go() -> None:
    route = remembering_way()
    assert leaves(route) is False
    assert route.end() is False
    assert (route.moves, route.paid, route.unplayed) == (WAY, 30.0, 0)
    assert leaves(route) is True  # the go after is


def test_nothing_is_dropped_before_any_go() -> None:
    route = Route()
    assert route.unplayed == 0 and route.end() is False and route.unplayed == 0


# ------------------------------------------------------------------ in training


def said_at_the_end(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [rec.getMessage() for rec in caplog.records if rec.name == EPISODE]


def test_the_runner_says_so_and_the_next_go_begins_with_what_is_left(
    lab: Lab, caplog: pytest.LogCaptureFixture
) -> None:
    r, route, harness = remembering(lab, ways_per_go=0)
    walk, stand, back = lab.move("right"), lab.move(), lab.move("left")
    lab.agent.script.extend([walk] * 10)
    r.begin()
    steps(r, 10)
    r.finish()
    # Twenty steps remembered at a point a step: six to the right, the rest standing.
    way = [walk] * 6 + [stand] * 14
    planted(route, harness, way)
    assert route.paid == 20

    def go() -> list[str]:
        # The way's first six steps, then (somebody else's doing, as a search's
        # would be) four steps back and four of walking on.
        r.begin()
        assert r.remembered == len(route.moves)
        steps(r, 6)
        assert route.story == tuple(way[:6])
        r._forced.clear()
        r._route_left = 0
        lab.agent.script.extend([walk] * 4)
        steps(r, 4)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger=EPISODE):
            r.finish()
        return said_at_the_end(caplog)

    assert go() == [] and route.moves == tuple(way)
    paid = route.counted
    assert 0 < paid < 20
    assert go() == [
        "Two goes running the AI left the way it remembers at the same step and ended "
        "the same, paid less than the 20.0 points the way was remembered for. The "
        f"{route.unplayed} steps of it that it no longer plays are dropped, and the way "
        "is held to what it is paid now.",
        f"The AI did better than the way it remembered: it now remembers {len(route.moves)} "
        "steps from the start, and its next go begins by playing them again.",
    ]
    assert route.unplayed >= 14 and route.paid == paid
    assert 6 < len(route.moves) <= 10 and set(route.moves) == {walk}
    kept = len(route.moves)
    r.begin()
    assert r.remembered == kept and route.unplayed == 0
    lab.agent.script.extend([back] * 2)
    steps(r, kept + 2)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=EPISODE):
        r.finish()
    assert said_at_the_end(caplog) == [] and len(route.moves) == kept
