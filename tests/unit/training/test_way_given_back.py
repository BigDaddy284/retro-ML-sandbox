"""T-1168: a way cut for a lost life is given back when the go after does no better.

The way is cut a lead before a life lost for good, and before a life that went
while it was being replayed, so that the next go comes at the place from further
back. The steps cut were gone whether or not that go did better, and on nine
games the way wore away cut after cut. Now the way as it was is kept aside, and
when the go after ends with nothing remembered that is paid as much, it is the
way again.
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.training.route import Route
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import Lab, steps
from tests.unit.training.test_remembered_way import planted
from tests.unit.training.test_remembered_way import remembering as remembering_in
from tests.unit.training.test_remembered_way_loss_stands import SECOND

lab = going_back.lab  # the practice game behind the real services (pytest fixture)

EPISODE = "retro_ai_lab.training.episode"

A, B, C = 1, 2, 3  # three moves
HERE = ("training", 1)  # a saved spot goes start from
THERE = ("training", 2)
LEAD = 3

# Ten steps, a point paid for each.
TEN = [(A, float(n)) for n in range(1, 11)]
WAY = (A,) * 10


def played(route: Route, moves: list[tuple[int, float]]) -> None:
    for move, paid in moves:
        route.did(move, paid)


def remembering(moves: list[tuple[int, float]] = TEN) -> Route:
    route = Route()
    route.begin(HERE)
    played(route, list(moves))
    assert route.end() and route.aside == () and route.restored == 0
    return route


def lost_behind(route: Route, lead: int = LEAD, pay: float = 1.0) -> None:
    """A go that plays the whole way, ``pay`` a step, plays two steps more for nothing
    and loses a life there for good."""
    began = route.begin(HERE)
    at = 0.0
    for move in began:
        at += pay
        route.did(move, at)
    played(route, [(B, at), (B, at)])
    assert route.failed(lead)
    route.lost(lead)


def test_a_cut_way_comes_back_when_the_go_after_does_no_better() -> None:
    route = remembering()
    lost_behind(route)
    # The way ends a lead before the loss; as it was, it is kept aside.
    assert route.end() is False
    assert (route.moves, route.paid) == ((A,) * 9, 9.0)
    assert (route.aside, route.aside_paid, route.restored) == (WAY, 10.0, 0)
    # The go after begins with the nine steps and gets no further than nine and a half.
    assert route.begin(HERE) == (A,) * 9
    played(route, [(A, float(n)) for n in range(1, 10)] + [(C, 9.5), (C, 9.5)])
    assert route.end() is False  # its story did better than the nine, not than the ten
    assert (route.moves, route.paid, route.restored) == (WAY, 10.0, 10)
    assert route.aside == ()
    # ... and the go after that begins with all ten, with nothing to give back.
    assert route.begin(HERE) == WAY
    assert route.restored == 0
    played(route, TEN)
    assert route.end() is False
    assert (route.moves, route.paid, route.aside, route.restored) == (WAY, 10.0, (), 0)


def test_a_go_from_further_back_that_does_as_well_or_better_is_the_way() -> None:
    for best, kept in ((10.0, True), (10.5, True), (9.99, False)):
        route = remembering()
        lost_behind(route)
        route.end()
        route.begin(HERE)
        played(route, [(A, float(n)) for n in range(1, 10)] + [(C, 9.0), (C, best)])
        assert route.end() is kept
        assert route.aside == ()
        if kept:
            assert (route.moves, route.paid, route.restored) == ((A,) * 9 + (C, C), best, 0)
        else:
            assert (route.moves, route.paid, route.restored) == (WAY, 10.0, 10)


def test_a_way_cut_while_it_was_being_played_comes_back_too() -> None:
    route = remembering()
    # A life goes on the sixth step of the way: it is trusted up to three before.
    route.begin(HERE)
    played(route, TEN[:6])
    assert route.failed(LEAD)
    route.lost(LEAD)
    assert route.end() is False
    assert (route.moves, route.aside, route.aside_paid) == ((A,) * 3, WAY, 10.0)
    # The go after plays the three and something else, and is paid 7 at most.
    route.begin(HERE)
    played(route, [*TEN[:3], (C, 5.0), (C, 7.0)])
    assert route.end() is False
    assert (route.moves, route.paid, route.restored) == (WAY, 10.0, 10)


def test_a_further_cut_in_the_trial_go_leaves_the_way_kept_aside() -> None:
    route = remembering()
    lost_behind(route)
    route.end()
    # The trial go loses a life two steps behind the nine: cut again.
    lost_behind(route)
    assert (route.moves, route.aside) == ((A,) * 8, WAY)
    assert route.end() is False
    assert (route.moves, route.paid, route.restored, route.aside) == (WAY, 10.0, 10, ())


def test_the_go_the_cut_is_made_in_is_no_trial_and_a_second_end_changes_nothing() -> None:
    route = remembering()
    lost_behind(route)
    assert route.end() is False and route.end() is False
    assert (route.moves, route.aside, route.restored) == ((A,) * 9, WAY, 0)
    route.begin(HERE)
    played(route, TEN[:9])
    assert route.end() is False
    assert (route.moves, route.restored) == (WAY, 10)
    assert route.end() is False  # nothing more to settle
    assert (route.moves, route.paid, route.restored, route.aside) == (WAY, 10.0, 10, ())


def test_the_way_kept_aside_is_paid_what_the_whole_way_was_paid_this_go() -> None:
    # Remembered for 10; played again every step pays half.
    route = remembering()
    lost_behind(route, pay=0.5)
    route.end()
    assert (route.aside, route.aside_paid) == (WAY, 5.0)
    # So a go from further back paid 6 is the better one. Against the 10 none was.
    route.begin(HERE)
    played(route, [(A, n / 2) for n in range(1, 10)] + [(C, 6.0)])
    assert route.end() is True
    assert (route.moves, route.paid, route.restored, route.aside) == ((A,) * 9 + (C,), 6.0, 0, ())


def test_the_way_kept_aside_ends_where_this_go_was_paid_the_most() -> None:
    # Only the first four steps pay now.
    route = remembering()
    route.begin(HERE)
    played(route, [(A, float(min(n, 4))) for n in range(1, 11)] + [(B, 4.0), (B, 4.0)])
    assert route.failed(LEAD)
    route.lost(LEAD)
    route.end()
    assert (route.aside, route.aside_paid) == ((A,) * 4, 4.0)
    assert route.moves == (A,) * 9  # the cut itself is as ever


def test_nothing_is_kept_aside_of_a_way_paid_nothing_now() -> None:
    route = remembering()
    lost_behind(route, pay=0.0)
    route.end()
    assert (route.aside, route.aside_paid) == ((), 0.0)
    route.begin(HERE)
    played(route, [(A, 0.0)] * 9)
    assert route.end() is False and route.restored == 0


def test_a_way_paid_as_much_or_more_this_go_keeps_its_figures() -> None:
    route = remembering()
    lost_behind(route, pay=2.0)
    route.end()
    assert (route.aside, route.aside_paid) == (WAY, 10.0)


def test_the_shortfall_of_the_part_played_comes_off_the_rest() -> None:
    route = Route()
    route.begin(HERE)
    for move, paid in TEN:
        route.did(move, paid, [("row", 1.0)])
    assert route.end()
    # Six steps of it, paid half a point each, and a life goes on the sixth.
    route.begin(HERE)
    for n in range(1, 7):
        route.did(A, n / 2, [("now", 0.5)])
    assert route.failed(LEAD)
    route.lost(LEAD)
    route.end()
    assert (route.aside, route.aside_paid) == (WAY, 7.0)  # 3 for the six, 4 for the rest
    # A trial paid 6.9 gives way to it; and what it holds says who paid for what.
    route.begin(HERE)
    played(route, [(A, 0.5), (A, 1.0), (A, 1.5), (C, 6.9)])
    assert route.end() is False
    assert (route.moves, route.paid, route.restored) == (WAY, 7.0, 10)
    assert route.paid_by == ((("now", 0.5),),) * 6 + ((("row", 1.0),),) * 4


def test_the_lead_goes_on_doubling_each_time_from_the_whole_way() -> None:
    route = Route()
    route.begin(HERE)
    played(route, [(A, float(n)) for n in range(1, 101)])
    assert route.end()
    whole = (A,) * 100
    lengths = []
    for _ in range(3):
        # The whole way and two steps more, and a life lost for good there.
        began = route.begin(HERE)
        assert began == whole
        played(route, [(A, float(n)) for n in range(1, 101)] + [(B, 100.0), (B, 100.0)])
        lead = route.loss_stands(LEAD)
        assert route.failed(lead)
        route.lost(lead)
        route.end()
        lengths.append(len(route.moves))
        # The trial from there gets nowhere.
        began = route.begin(HERE)
        played(route, [(A, float(n)) for n in range(1, len(began) + 1)])
        assert route.end() is False and route.moves == whole
    assert lengths == [99, 96, 90]


def test_rows_that_go_are_taken_out_of_the_way_kept_aside() -> None:
    route = Route()
    route.begin(HERE)
    for n, (move, paid) in enumerate(TEN):
        route.did(move, paid, [("clock" if n >= 5 else "row", 1.0)])
    assert route.end()
    route.begin(HERE)
    for n, (move, paid) in enumerate(TEN):
        route.did(move, paid, [("clock" if n >= 5 else "row", 1.0)])
    played(route, [(B, 10.0), (B, 10.0)])
    assert route.failed(LEAD)
    route.lost(LEAD)
    route.end()
    assert (route.aside, route.aside_paid) == (WAY, 10.0)
    route.gone(["clock"])
    # Five steps of it are paid for by what is left.
    assert (route.aside, route.aside_paid) == ((A,) * 5, 5.0)
    assert (route.moves, route.paid) == ((A,) * 5, 5.0)
    route.gone(["row"])
    assert (route.aside, route.aside_paid, route.moves) == ((), 0.0, ())


def test_forgetting_taking_up_and_another_start_drop_the_way_kept_aside() -> None:
    route = remembering()
    written = route.to_dict()
    lost_behind(route)
    route.end()
    assert route.aside == WAY
    route.forget()
    assert route.aside == ()

    route = remembering()
    lost_behind(route)
    route.end()
    route.take_up(written, HERE)
    assert (route.aside, route.moves) == ((), WAY)
    route.begin(HERE)
    played(route, TEN[:5])
    assert route.end() is False and route.restored == 0

    route = remembering()
    lost_behind(route)
    route.end()
    route.begin(THERE)
    assert route.aside == ()
    played(route, TEN[:5])
    assert route.end() is True and route.moves == (A,) * 5 and route.restored == 0

    route = remembering()
    lost_behind(route)
    route.end()
    assert route.begin(None) == ()
    assert route.aside == ()
    assert route.end() is False
    assert (route.moves, route.restored) == ((A,) * 9, 0)


def test_a_way_taken_up_in_the_middle_of_a_trial_is_no_trial() -> None:
    route = remembering()
    written = route.to_dict()
    lost_behind(route)
    route.end()
    route.begin(HERE)
    route.take_up(written, HERE)
    assert route.end() is False
    assert (route.moves, route.restored, route.aside) == (WAY, 0, ())


def test_a_cut_that_takes_nothing_off_keeps_nothing_aside() -> None:
    # A life lost well behind the end of the way: the way is left alone.
    route = remembering()
    route.begin(HERE)
    played(route, [*TEN, (B, 10.0), (B, 10.0), (B, 10.0), (B, 10.0), (B, 10.0)])
    assert route.failed(LEAD) is False
    route.lost(LEAD)
    route.end()
    assert (route.moves, route.aside) == (WAY, ())


# ------------------------------------------------------------------ in training


def test_the_runner_says_so_and_the_next_go_begins_with_the_whole_way(
    lab: Lab, caplog: pytest.LogCaptureFixture
) -> None:
    r, route, harness = remembering_in(lab, ways_per_go=0)  # no search: every loss stands
    walk, jump = lab.move("right"), lab.move("right", "a")
    way = [walk] * 19 + [jump] * 4 + [walk] * 24 + [jump] * 4 + [walk] * 29
    planted(route, harness, way)

    def go() -> list[str]:
        """A go that plays what it remembers and walks on until the life goes."""
        lab.agent.script.clear()
        lab.agent.script.extend([walk] * 100)
        r.begin()
        steps(r, SECOND)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger=EPISODE):
            r.finish()
        return [rec.getMessage() for rec in caplog.records if rec.name == EPISODE]

    # The go the way is cut in says nothing of it at its end.
    assert go() == []
    assert len(route.moves) == 58 and route.aside == tuple(way[:77]) and route.restored == 0
    # The go after, from 30 steps further back, loses the life at the same step.
    assert go() == [
        "The AI came at the place where a life went from further back and did no better "
        f"than the way it had before. So it takes that way back: 77 steps worth "
        f"{route.paid:.1f} points, in place of the 58 it began this go with, and its next "
        "go begins by playing all of it."
    ]
    assert route.moves == tuple(way[:77]) and route.restored == 77 and route.aside == ()
    r.begin()
    assert r.remembered == 77 and route.restored == 0
    steps(r, 77)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=EPISODE):
        r.finish()
    assert [rec.getMessage() for rec in caplog.records if rec.name == EPISODE] == []
    assert route.moves == tuple(way[:77])
