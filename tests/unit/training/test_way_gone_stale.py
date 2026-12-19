"""T-1184: the way the AI remembers counts the goes since it last got better.

On the baseline of 19 Dec a way that had stopped helping was replayed for the same
result go after go (Balloon Fight: three goes of the same 959 steps for -3.0 each).
The way now says how many goes have ended since it was last made better, and a way
of some steps that has gone ``STALE_AFTER`` goes without is stale.
"""

from __future__ import annotations

from retro_ai_lab.training.route import STALE_AFTER, Route
from tests.unit.training.test_same_go_again import HERE, again, remembering_way
from tests.unit.training.test_way_let_stand import cut_again


def test_three_goes_without_a_better_one() -> None:
    assert STALE_AFTER == 3


def test_a_better_go_starts_the_count_again() -> None:
    route = remembering_way()
    assert route.unbettered == 0 and not route.stale
    counts = []
    for _ in range(4):
        again(route, after=0)  # the whole way again and nothing more
        counts.append((route.unbettered, route.stale))
    assert counts[:3] == [(1, False), (2, False), (3, True)]
    assert counts[3][1] is True
    assert again(route, after=10, pay=1.0)  # paid more: better
    assert (route.unbettered, route.stale) == (0, False)


def test_forget_and_take_up_start_it_again() -> None:
    route = remembering_way()
    for _ in range(3):
        again(route, after=0)
    assert route.stale
    written = route.to_dict()
    route.take_up(written, HERE)
    assert route.moves and (route.unbettered, route.stale) == (0, False)
    for _ in range(3):
        again(route, after=0)
    assert route.stale
    route.forget()
    assert (route.unbettered, route.stale) == (0, False)


def test_an_empty_way_is_never_stale() -> None:
    route = Route()
    for _ in range(5):
        route.begin(HERE)
        route.did(1, 0.0)
        assert route.end() is False
    assert route.unbettered == 5 and not route.moves and not route.stale


def test_the_count_is_not_written_down() -> None:
    route = remembering_way()
    before = route.to_dict()
    again(route, after=0)
    assert route.unbettered == 1 and route.to_dict() == before


def test_a_trial_taken_back_is_a_go_that_did_not_make_it_better() -> None:
    route = remembering_way()
    cut_again(route)  # two goes alike: the second cuts the way for a trial
    counted = route.unbettered
    assert again(route) is False and route.restored  # the trial did no better
    assert route.unbettered == counted + 1
