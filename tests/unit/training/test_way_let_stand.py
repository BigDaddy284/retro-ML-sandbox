"""T-1178: a way that keeps being taken back, or bettered for the same end, lets go.

On Boss's PC, with goes that run until the game is over, three games each came to
replay one go for hours. One cut the way's end by 32, 64 and 128 steps, took it back
each time and began at 32 again, because the trial of 128 was paid more than the cut
way (and less than the whole). One played the same 1,590 steps every go: each trial
ended as the go before and counted as better for what the pay had drifted. One lost a
life at step 135 of a way of 799 in every go, cut the way, took it back and lost the
life again, 17 times running. A way is now taken back three times running at most, a
trial that fails or ends as the go before does not start the cuts again, and the cut
doubles down to the whole way.
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.training.route import AGAIN_LEAD, BACKS_MOST, Route
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import Lab, steps
from tests.unit.training.test_remembered_way import DIED_AT, across, remembering
from tests.unit.training.test_same_go_again import (
    HERE,
    A,
    B,
    Reporting,
    again,
    played,
    remembering_way,
    said_at_the_end,
)

lab = going_back.lab  # the practice game behind the real services (pytest fixture)

EPISODE = "retro_ai_lab.training.episode"
LONG = 600


def cut_again(route: Route, after: int = 50) -> int:
    """Goes that play the whole way and ``after`` steps more for nothing, until the
    way is cut for it. How many steps it lost."""
    for _ in range(2):
        again(route, after=after)
        if route.again_cut:
            return route.again_cut
    raise AssertionError("two goes alike did not cut the way")


def backs_until_it_stands(route: Route) -> int:
    """Cut after cut with a trial that does no better each time: how often the way is
    taken back before a trial is let stand."""
    for backs in range(10):
        cut_again(route)
        again(route)  # the trial: the shorter way and nothing more
        if route.let_stand:
            assert route.restored == 0
            return backs
        assert route.restored
    raise AssertionError("the way was taken back ten times running")


def same_end(route: Route, whole: int = LONG, tail: int = 50) -> bool:
    """A trial go that plays the cut way, a point a step, then up to step ``whole``
    for a little more than a point a step and ``tail`` steps for nothing: a story as
    long as the whole way's goes, paid the most after as many steps, and paid more."""
    began = route.begin(HERE)
    for at, move in enumerate(began):
        route.did(move, float(at + 1))
    top = float(len(began))
    for _ in range(whole - len(began)):
        top += 1.1
        route.did(B, top)
    played(route, [(B, top)] * tail)
    return route.end()


def test_a_way_is_taken_back_three_times_running() -> None:
    assert BACKS_MOST == 3


# ------------------------------------------------------------- 1: the fourth stands


def test_the_fourth_trial_running_stands_whatever_it_is_paid() -> None:
    route = remembering_way()
    for lead in (32, 64, 128):
        assert cut_again(route) == lead
        assert again(route) is False
        assert (len(route.moves), route.restored, route.let_stand) == (LONG, LONG, 0)
    assert cut_again(route) == 256
    assert again(route) is False  # paid 344 against 600, and it stands
    assert (len(route.moves), route.paid) == (LONG - 256, 344.0)
    assert (route.let_stand, route.restored, route.aside) == (LONG - 256, 0, ())
    # The next go begins with it, and the figure is for the last go only.
    assert len(route.begin(HERE)) == LONG - 256
    assert route.let_stand == 0


def test_the_note_of_the_same_go_begins_again_with_the_way_let_stand() -> None:
    route = remembering_way()
    assert backs_until_it_stands(route) == 3
    stood = len(route.moves)
    assert again(route) is False and route.again_cut == 0  # a first again
    assert again(route) is False
    assert (route.again_cut, len(route.moves)) == (32, stood - 32)  # not 512


def test_the_count_begins_again_with_the_way_let_stand() -> None:
    route = remembering_way(2563)
    assert backs_until_it_stands(route) == 3
    assert backs_until_it_stands(route) == 3


# ------------------------------------------------------- 2: where the count begins


def two_backs(route: Route) -> None:
    for _ in range(2):
        cut_again(route)
        again(route)
        assert route.restored and not route.let_stand


def test_a_trial_that_stands_on_its_pay_begins_the_count_again() -> None:
    route = remembering_way()
    two_backs(route)
    cut_again(route)
    assert again(route, after=300, pay=1.0) is True and route.restored == 0
    assert backs_until_it_stands(route) == 3


def test_a_better_go_with_nothing_kept_aside_begins_the_count_again() -> None:
    route = remembering_way()
    two_backs(route)
    assert again(route, after=40, pay=1.0) is True and route.aside == ()
    assert backs_until_it_stands(route) == 3


def test_a_go_that_is_no_better_leaves_the_count() -> None:
    route = remembering_way()
    two_backs(route)
    assert again(route, after=7) is False  # another length: a first again
    assert backs_until_it_stands(route) == 1


def test_taking_a_way_up_begins_the_count_again() -> None:
    route = remembering_way()
    two_backs(route)
    route.take_up(remembering_way().to_dict(), HERE)
    assert backs_until_it_stands(route) == 3


def test_forgetting_the_way_begins_the_count_again() -> None:
    route = remembering_way()
    two_backs(route)
    route.forget()
    route.begin(HERE)
    played(route, [(A, float(at)) for at in range(1, LONG + 1)])
    assert route.end()
    assert backs_until_it_stands(route) == 3


# ------------------------------------------------------------ 3: for a lost life


def lost_on_the_way(route: Route, at: int = 135, lead: int = 80) -> bool:
    """A go that plays the way, a point a step, loses a life at step ``at`` of it for
    good and plays three steps more for nothing."""
    began = route.begin(HERE)
    for step, move in enumerate(began[:at]):
        route.did(move, float(step + 1))
    if len(began) >= at:
        assert route.failed(lead)
        route.lost(lead)
    played(route, [(B, float(min(at, len(began))))] * 3)
    return route.end()


def test_a_way_cut_for_a_life_lost_on_it_every_go_is_let_stand_too() -> None:
    route = remembering_way(799)
    for _ in range(3):
        lost_on_the_way(route)  # the life goes at step 135; the way is cut before it
        assert len(route.aside) == 799 and route.earlier is False
        lost_on_the_way(route)  # the trial: no better than the 799
        assert (len(route.moves), route.restored, route.let_stand) == (799, 799, 0)
    lost_on_the_way(route)
    kept = len(route.moves)
    assert kept < 799 and len(route.aside) == 799
    lost_on_the_way(route)
    assert (route.restored, route.aside) == (0, ())
    assert 0 < route.let_stand == len(route.moves) < 799


def cut_and_better(route: Route, at: int = 135, lead: int = 80) -> bool:
    """A go that plays the way, a point a step, has it cut for a life going at step
    ``at`` of it, gets past and plays thirty steps more, a point each."""
    began = route.begin(HERE)
    assert len(began) >= at
    for step, move in enumerate(began[:at]):
        route.did(move, float(step + 1))
    assert route.failed(lead)
    played(route, [(B, float(at + more)) for more in range(1, 31)])
    return route.end()


def test_a_go_that_does_better_with_a_way_kept_aside_leaves_the_count() -> None:
    route = remembering_way(799)
    for backs in range(4):
        # The go the way is cut in does better than what is left of the way. With
        # the way kept aside that is no go that did better with the way.
        assert cut_and_better(route) is True
        assert (len(route.moves), len(route.aside)) == (165, 799)
        again(route)  # the trial: 165 steps and nothing more
        assert bool(route.let_stand) is (backs == 3)
        assert bool(route.restored) is (backs < 3)


# ------------------------------------------------- 4: a trial taken back is no better


def test_a_trial_paid_more_than_the_cut_way_and_less_than_the_whole_keeps_the_count() -> None:
    route = remembering_way()
    assert cut_again(route) == 32
    assert again(route, after=10, pay=1.0) is False  # 578: more than 568, less than 600
    assert route.restored == LONG
    again(route)  # all of it again, as long as before: cut at once, further back
    assert route.again_cut == 64


def test_bubble_bobbles_cuts_go_on_from_128() -> None:
    route = remembering_way(2563)
    for lead in (32, 64, 128):
        assert cut_again(route) == lead
        assert again(route, after=10, pay=1.0) is False and route.restored == 2563
    again(route)
    assert route.again_cut == 256  # it was 32 again


# ----------------------------------------------- 5: better, and the same go again


def test_a_trial_that_does_better_and_ends_as_the_go_before_keeps_the_note() -> None:
    route = remembering_way()
    assert cut_again(route) == 32
    assert same_end(route) is True  # 650 steps, the most after 600: the same go
    assert (len(route.moves), route.restored, route.aside) == (LONG, 0, ())
    assert route.paid > 600.0
    again(route)  # all of it for 650 steps again: cut at once, further back
    assert route.again_cut == 64


def test_the_cut_doubles_down_to_the_whole_way() -> None:
    route = remembering_way(990)
    cuts = [cut_again(route, after=600)]
    for _ in range(6):
        assert same_end(route, whole=990, tail=600) is True
        assert len(route.moves) == 990
        again(route, after=600)
        cuts.append(route.again_cut)
    assert cuts == [32, 64, 128, 256, 512, 990, 990]
    assert route.moves == () and len(route.aside) == 990


def test_the_cut_has_no_ceiling_but_the_way() -> None:
    assert AGAIN_LEAD << 4 == 512
    route = remembering_way(3000)
    cuts = []
    for _ in range(8):
        cuts.append(cut_again(route))
        same_end(route, whole=3000)
    assert cuts == [32, 64, 128, 256, 512, 1024, 2048, 3000]


# ------------------------------------------------- 6: better, and another go


def test_a_trial_that_does_better_at_another_step_drops_the_note() -> None:
    route = remembering_way()
    assert cut_again(route) == 32
    assert same_end(route, whole=LONG + 10, tail=40) is True  # 650 steps, most after 610
    assert len(route.moves) == LONG + 10
    assert again(route) is False and route.again_cut == 0  # a first again
    assert again(route) is False
    assert route.again_cut == 32


def test_a_trial_that_does_better_for_another_length_drops_the_note() -> None:
    route = remembering_way()
    assert cut_again(route) == 32
    assert same_end(route, tail=49) is True  # the most after 600, the story 649
    assert again(route) is False and route.again_cut == 0  # 650 again: a first
    assert again(route) is False
    assert route.again_cut == 32


# ------------------------------------------------------------------ 8: in training


def test_the_runner_says_a_way_was_let_stand(lab: Lab, caplog: pytest.LogCaptureFixture) -> None:
    route = Reporting()
    r, _route, _harness = remembering(lab, route=route)
    r.begin()
    steps(r, DIED_AT)
    across(lab, r)
    r.finish()
    whole = len(route.moves)

    def go(**report: object) -> list[str]:
        route.report = report
        r.begin()
        steps(r, whole)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger=EPISODE):
            r.finish()
        return said_at_the_end(caplog)

    assert go() == []
    assert go(_let_stand=whole) == [
        "The AI has taken the way it remembered back 3 times running, and no go since "
        f"did better with it. So this time the other way stands, though it was paid "
        f"less: it now remembers {whole} steps worth {route.paid:.1f} points, and its "
        "next go plays on from there."
    ]
    assert "remembers 1 step worth" in go(_let_stand=1)[0]
