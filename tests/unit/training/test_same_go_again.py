"""T-1177: a way played whole for the same result two goes running is left earlier.

The AI begins each go with the best way it remembers and plays on from its end.
Where what follows never pays more (the way runs into the last life, or the AI's own
play from there is the same each time), every go is the same go: on Boss's PC six
goes of Bomberman running played 1,534 remembered steps and 600 more for nothing, and
four of Smash T.V. were the same 881 steps with the same score. The second such go as
long now cuts the way's end as a trial, further back each time.
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.training.route import AGAIN_LEAD, DOUBLINGS, WAKE, Route
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import Lab, steps
from tests.unit.training.test_remembered_way import DIED_AT, across, remembering

lab = going_back.lab  # the practice game behind the real services (pytest fixture)

EPISODE = "retro_ai_lab.training.episode"

A, B = 1, 2
HERE = ("training", 1)
THERE = ("training", 2)
LONG = 600  # steps of the way: a point paid with each
AFTER = 50  # steps a go plays on after the way, paid nothing more


def way(length: int = LONG) -> list[tuple[int, float]]:
    return [(A, float(at)) for at in range(1, length + 1)]


def played(route: Route, moves: list[tuple[int, float]]) -> None:
    for move, paid in moves:
        route.did(move, paid)


def remembering_way(length: int = LONG) -> Route:
    route = Route()
    route.begin(HERE)
    played(route, way(length))
    assert route.end() and len(route.moves) == length
    return route


def again(
    route: Route,
    after: int = AFTER,
    start: object = HERE,
    pay: float = 0.0,
    paid: list[float] | None = None,
) -> bool:
    """A go that plays all of the way it begins with and ``after`` steps more, each
    paid ``pay`` (nothing: no better than the way). ``paid`` is what the way's steps
    pay where that is not a point each."""
    began = route.begin(start)  # type: ignore[arg-type]
    assert route.again_cut == 0
    for at, move in enumerate(began):
        so_far = float(at + 1) if paid is None else paid[at]
        if move == WAKE:
            route.woke(so_far)
        else:
            route.did(move, so_far)
    top = route.counted
    played(route, [(B, top + pay * at) for at in range(1, after + 1)])
    return route.end()


def test_the_lead_is_thirty_two_steps() -> None:
    assert AGAIN_LEAD == 32 and DOUBLINGS == 3


# ------------------------------------------------------------------ 1: the pair


def test_one_such_go_changes_nothing() -> None:
    route = remembering_way()
    assert again(route) is False
    assert (len(route.moves), route.paid, route.again_cut, route.aside) == (LONG, 600.0, 0, ())


def test_the_second_as_long_cuts_the_end_and_keeps_the_way_aside() -> None:
    route = remembering_way()
    assert again(route) is False
    assert again(route) is False
    assert (len(route.moves), route.paid) == (LONG - 32, 568.0)
    assert route.again_cut == 32 and route.earlier is True
    assert (len(route.aside), route.aside_paid) == (LONG, 600.0)
    # The next go begins with what is left, and the figure is for the last go only.
    assert len(route.begin(HERE)) == LONG - 32
    assert route.again_cut == 0


def test_what_paid_goes_with_the_steps() -> None:
    route = Route()
    route.begin(HERE)
    for at in range(1, 101):
        route.did(A, float(at), [("row", 1.0)])
    assert route.end()
    again(route)
    again(route)
    assert len(route.paid_by) == len(route.moves) == 68


# ------------------------------------------------------------------ 2: the trial


def test_a_trial_that_does_no_better_takes_the_way_back() -> None:
    route = remembering_way()
    again(route)
    again(route)
    assert again(route) is False  # the shorter way and nothing more: 568 against 600
    assert (len(route.moves), route.paid, route.restored) == (LONG, 600.0, LONG)
    assert route.aside == () and route.earlier is True


def test_a_trial_that_does_better_is_the_way() -> None:
    route = remembering_way()
    again(route)
    again(route)
    assert again(route, after=40, pay=1.0) is True  # 568 + 40 = 608, more than 600
    assert (len(route.moves), route.paid, route.restored) == (LONG - 32 + 40, 608.0, 0)
    assert route.aside == ()


def test_a_trial_that_does_better_than_its_way_but_not_than_the_whole_takes_it_back() -> None:
    route = remembering_way()
    again(route)
    again(route)
    assert again(route, after=10, pay=1.0) is False  # 578: better than 568, less than 600
    assert (len(route.moves), route.paid, route.restored) == (LONG, 600.0, LONG)


# ------------------------------------------------------------------ 3: further back


def test_a_way_taken_back_and_played_the_same_again_is_cut_at_once_further_back() -> None:
    route = remembering_way()
    again(route)
    again(route)
    # T-1178: a way is taken back three times running at most (the fourth trial
    # stands: test_way_let_stand.py), and the cut doubles without a ceiling.
    for lead in (64, 128, 256):
        again(route)  # the trial: no better, the way is taken back
        assert len(route.moves) == LONG and route.again_cut == 0
        again(route)  # all of it again, as long as before: cut at once
        assert (len(route.moves), route.again_cut) == (LONG - lead, lead)
        assert len(route.aside) == LONG


def test_a_better_go_starts_the_count_again() -> None:
    route = remembering_way()
    again(route)
    again(route)
    again(route, after=40, pay=1.0)  # the trial does better: 608 steps remembered
    assert again(route) is False and route.again_cut == 0  # a first again
    assert again(route) is False
    assert route.again_cut == 32  # not 64


# ------------------------------------------------------------------ 4: no pair


def test_a_go_of_another_length_is_a_first() -> None:
    route = remembering_way()
    again(route)
    again(route, after=AFTER + 1)
    assert (len(route.moves), route.again_cut) == (LONG, 0)
    again(route, after=AFTER + 1)
    assert route.again_cut == 32


def test_a_go_that_leaves_the_way_breaks_the_pair() -> None:
    route = remembering_way()
    again(route)
    route.begin(HERE)
    played(route, way(300))
    played(route, [(B, 300.0)] * (300 + AFTER))  # left at step 300, and as long
    assert route.end() is False
    assert (len(route.moves), route.again_cut) == (LONG, 0)
    again(route)
    assert (len(route.moves), route.again_cut) == (LONG, 0)  # a first again


def test_a_go_in_which_the_way_was_made_again_is_no_second() -> None:
    route = remembering_way()
    again(route)
    # Played again the way pays a point a step for 500 steps and loses one a step
    # after: it is made again from this go, 500 steps (T-1026). The story is as long
    # as the go before's.
    paid = [float(at) for at in range(1, 501)] + [float(500 - at) for at in range(1, 101)]
    assert again(route, paid=paid) is False
    assert (len(route.moves), route.shortened, route.again_cut) == (500, 100, 0)
    assert route.aside == ()


def test_a_go_whose_story_was_cut_short_breaks_the_pair() -> None:
    route = remembering_way()
    again(route)
    route.begin(HERE)
    played(route, way())
    route.went_back(10)
    assert route.end() is False
    again(route)
    assert (len(route.moves), route.again_cut) == (LONG, 0)


def test_a_go_in_which_the_way_was_cut_for_a_life_is_no_second() -> None:
    route = remembering_way()
    again(route)
    again(route)
    again(route)  # the trial did no better: the way is taken back
    assert route.earlier is True
    route.begin(HERE)
    played(route, way())
    played(route, [(B, 600.0)] * AFTER)
    assert route.failed(60) is True  # the loss stands 60 before: the way ends there
    route.lost(60)
    assert route.end() is False
    assert route.again_cut == 0 and route.earlier is False
    assert len(route.moves) == LONG + AFTER - 60


def test_a_go_from_nowhere_breaks_nothing_and_notes_nothing() -> None:
    route = remembering_way()
    again(route)
    route.begin(None)
    played(route, way())
    assert route.end() is False
    assert again(route) is False
    assert route.again_cut == 32  # the two goes from the start are still a pair


def test_forgetting_the_way_drops_the_note_and_the_count() -> None:
    route = remembering_way()
    again(route)
    again(route)
    again(route)  # taken back; the count is one
    route.forget()
    route.begin(HERE)
    played(route, way())
    assert route.end() is True
    again(route)
    assert route.again_cut == 0
    again(route)
    assert route.again_cut == 32


def test_a_way_taken_up_drops_the_note_and_the_count() -> None:
    route = remembering_way()
    written = route.to_dict()
    again(route)
    route.take_up(written, HERE)
    again(route)
    assert (len(route.moves), route.again_cut) == (LONG, 0)
    again(route)
    assert route.again_cut == 32
    route.take_up(written, HERE)
    assert (len(route.moves), route.again_cut, route.aside) == (LONG, 0, ())
    again(route)
    again(route)
    assert route.again_cut == 32  # counted from nothing


def test_another_start_drops_the_note() -> None:
    route = remembering_way()
    again(route)
    route.begin(THERE)
    played(route, way())
    assert route.end() is True
    again(route, start=THERE)
    assert (len(route.moves), route.again_cut) == (LONG, 0)


def test_a_second_end_of_the_same_go_is_no_second_go() -> None:
    route = remembering_way()
    again(route)
    assert route.end() is False
    assert (len(route.moves), route.again_cut) == (LONG, 0)
    again(route)
    assert route.again_cut == 32


def test_nothing_before_any_go() -> None:
    route = Route()
    assert route.again_cut == 0 and route.earlier is False
    assert route.end() is False and route.again_cut == 0


def test_a_go_that_hardly_played_on_is_no_go_of_a_pair() -> None:
    route = remembering_way()
    again(route, after=31)
    again(route, after=31)
    again(route, after=31)
    assert (len(route.moves), route.again_cut, route.aside) == (LONG, 0, ())
    again(route, after=32)
    again(route, after=31)  # drops the note
    again(route, after=32)
    assert route.again_cut == 0
    again(route, after=32)
    assert route.again_cut == 32


# ------------------------------------------------------------------ a way left early


@pytest.mark.parametrize(("second", "worth"), [(4.0, 4.0), (6.0, 6.0), (5.0, 5.0)])
def test_goes_that_leave_the_way_at_the_same_step_need_not_be_paid_the_same(
    second: float, worth: float
) -> None:
    """T-1167's pair, without what the goes were paid: on Boss's PC three goes of
    Bomberman running left a way of 374 steps at step 140 for stories of 740 steps,
    paid 157, 88 and 163 at most, and nothing was dropped."""
    route = Route()
    route.begin(HERE)
    played(route, [(A, 1.0), (A, 2.0), (B, 3.0), (B, 4.0), (B, 29.0), (B, 30.0)])
    assert route.end()

    def leaves(most: float) -> bool:
        route.begin(HERE)
        played(route, [(A, 1.0), (A, 2.0), (B, 3.0)])
        route.went_back(1)
        played(route, [(A, 2.0), (A, most), (B, most)])
        return route.end()

    assert leaves(5.0) is False
    assert (len(route.moves), route.paid, route.unplayed) == (6, 30.0, 0)
    assert leaves(second) is True
    assert (route.moves, route.paid, route.unplayed) == ((A, A, A, A), worth, 4)


# ------------------------------------------------------------------ 5: the edges


def test_a_way_shorter_than_the_lead_is_cut_to_nothing_and_taken_back() -> None:
    route = remembering_way(20)
    again(route)
    again(route)
    assert (route.moves, route.again_cut, len(route.aside)) == ((), 20, 20)
    assert route.begin(HERE) == ()
    played(route, [(B, 5.0)] * 10)  # a go of its own, paid 5
    assert route.end() is False
    assert (len(route.moves), route.paid, route.restored) == (20, 20.0, 20)


def test_the_cut_does_not_end_between_a_wake_press_and_what_it_woke() -> None:
    route = Route()
    route.begin(HERE)
    # A still screen got going at step 61: nothing is paid from then until step 100.
    paid = [float(at) for at in range(1, 61)] + [60.0] * 39 + [float(at) for at in range(61, 71)]
    for at, so_far in enumerate(paid):
        if at == 60:
            route.woke(so_far)
        else:
            route.did(A, so_far)
    assert route.end() and len(route.moves) == 109 and route.moves[60] == WAKE
    again(route, paid=paid)
    again(route, paid=paid)
    # 109 - 32 = 77 lies after the wake press with nothing paid since: cut before it.
    assert len(route.moves) == 60 and route.again_cut == 49


# ------------------------------------------------------------------ 6: the trial go


def test_the_trial_go_is_neither_noted_nor_counted() -> None:
    route = remembering_way()
    again(route)
    again(route)
    # The trial is as long as itself only; were it noted, the way taken back and
    # played whole would be a first again.
    again(route)
    assert again(route) is False
    assert route.again_cut == 64


# ------------------------------------------------------------------ 7: in training


def said_at_the_end(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [rec.getMessage() for rec in caplog.records if rec.name == EPISODE]


class Reporting(Route):
    """A route that reports, at a go's end, what the test tells it to: the practice
    game pays a little for whatever a go does after the way, so two goes running
    that do no better are not to be had from it. What the route itself does is
    tested above; this is for what the runner says of it."""

    def __init__(self) -> None:
        super().__init__()
        self.report: dict[str, object] = {}

    def end(self) -> bool:
        super().end()
        for name, value in self.report.items():
            setattr(self, name, value)
        return False


def test_the_runner_says_what_the_route_reports(lab: Lab, caplog: pytest.LogCaptureFixture) -> None:
    route = Reporting()
    r, _route, _harness = remembering(lab, route=route)
    r.begin()
    steps(r, DIED_AT)  # walks into the gap; goes back and finds the way
    across(lab, r)
    r.finish()
    whole = len(route.moves)
    assert whole > 23 and route.paid > 0

    def go(**report: object) -> list[str]:
        route.report = report
        r.begin()
        assert r.remembered == whole
        steps(r, whole)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger=EPISODE):
            r.finish()
        return said_at_the_end(caplog)

    assert go() == []
    assert go(_again_cut=32) == [
        "Two goes running the AI played all of the way it remembers, did no better "
        "after it and ended after the same number of steps. Its next go leaves the way "
        "32 steps before its end and plays on from there itself; the way as it was is "
        "kept, and taken back if that does no better."
    ]
    assert "leaves the way 1 step before its end" in go(_again_cut=1)[0]
    took_back = (
        "The AI left the way it remembers before its end and did no better than with "
        f"all of it. So it takes that way back: {whole} steps worth {route.paid:.1f} "
        f"points, in place of the {whole} it began this go with."
    )
    assert go(_restored=whole, _earlier=True) == [took_back]
    # Taken back after a cut for a lost life, the words are T-1168's.
    said = go(_restored=whole, _earlier=False)
    assert len(said) == 1 and said[0].startswith(
        "The AI came at the place where a life went from further back"
    )
