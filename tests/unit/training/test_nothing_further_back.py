"""T-1127: where coming from further back has already left nothing, the go goes on.

On Boss's PC (6 Dec, T-1125's build) Smash T.V. lost its first life 113 to 153 steps
into every go, and no search found a way past. Each time the loss stood (T-1014), and
about the same place, the lead was doubled (T-1029): what the go remembered of itself
was cut back to step 123, 17, then to nothing at all, in goes 4, 5 and 6. A go cut back
to nothing stops remembering, so nothing any go played after its first life lost could
become the way: go 4 scored 460.8, the best of the run, and none of it was kept.

The searches there began from moments long after the go's first step, so T-1120 (no
move from the go's start kept it) never applied. What does say there is nowhere further
back to come from is the cut itself: once a cut about a place has left nothing, the go
after came at the place from its very first step. Where a life goes about there again
with no way past, and cutting back would leave nothing again, the go keeps its way and
goes on remembering itself, as T-1120's goes do.
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.training.moments import LEAD, Moments
from retro_ai_lab.training.route import SAME_PLACE, Route
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import DIED_AT, SLOTS, Lab, steps
from tests.unit.training.test_lost_from_the_start import (
    AFTER,
    CUT,
    KEPT,
    START_LIVES,
    STOOD,
    never_kept,
    to_the_gap,
)
from tests.unit.training.test_remembered_way import planted
from tests.unit.training.test_remembered_way_without_a_watch import unseeing

lab = going_back.lab  # the practice game behind the real services (pytest fixture)

LOG = "retro_ai_lab.training.episode"
ON = (
    "A life went at step %d and no way past was found, about where one went for good in an "
    "earlier go that the AI came at from the go's first step: there is nowhere further back to "
    "come at it from, so the AI keeps the way it remembers and goes on remembering this go."
)
CLOSE = Moments(SLOTS, every=4, lead=4)  # the oldest is long after the go's first step


def story(route: Route, steps: int, *, start: str = "spot") -> None:
    """A go from ``start`` that has played ``steps`` steps, a point paid on each."""
    route.begin(start)
    for paid in range(1, steps + 1):
        route.did(1, float(paid))


def stands(route: Route, at: int, *, pause: int = 0, start: str = "spot") -> int:
    """A go that loses a life at step ``at`` with no way past: it stands, as the runner
    lets it (T-1014, T-1029). Returns how much of the story is left."""
    story(route, at, start=start)
    route.lost(route.loss_stands(LEAD) + pause)
    left = len(route.story)
    route.end()
    return left


# ------------------------------------------------------------ criterion 1


def test_a_cut_that_left_nothing_is_noted() -> None:
    route = Route()
    assert stands(route, 40) == 10  # 30 steps before, something left
    story(route, 40)
    assert not route.nothing_further_back(LEAD)  # no cut about here left nothing
    route.end()
    assert stands(route, 40) == 0  # 60 steps before: nothing left
    story(route, 40)
    assert route.nothing_further_back(LEAD)


def test_only_about_the_place() -> None:
    route = Route()
    stands(route, 20)  # 30 steps before step 20: nothing left
    far = 20 + SAME_PLACE * LEAD + 1
    story(route, far)
    assert not route.nothing_further_back(LEAD)
    # However long the game's pause over a lost life, which would leave nothing.
    assert not route.nothing_further_back(LEAD, far)
    route.end()
    story(route, 20 + SAME_PLACE * LEAD)  # as near as a place counts: 80 steps in
    # About the place, but twice the lead, 60 steps, leaves 20 of the 80: there is
    # further back to come from.
    assert not route.nothing_further_back(LEAD)


@pytest.mark.parametrize(("at", "pause", "on"), [(60, 0, True), (61, 0, False), (70, 10, True)])
def test_only_where_this_cut_leaves_nothing_too(at: int, pause: int, on: bool) -> None:
    route = Route()
    stands(route, 20)  # nothing left
    story(route, at)
    # One loss stood about here: the lead is twice 30, and the game's pause over a
    # lost life (T-1071) is added to it, as the runner adds it.
    assert route.lead_here(LEAD) == 2 * LEAD
    assert route.nothing_further_back(LEAD, pause) is on


def test_asking_notes_nothing() -> None:
    route = Route()
    stands(route, 20)
    story(route, 22)
    for _ in range(3):
        assert route.nothing_further_back(LEAD)
        assert route.lead_here(LEAD) == 2 * LEAD
    assert route.loss_stands(LEAD) == 2 * LEAD  # only the one loss before
    assert route.loss_stands(LEAD) == 4 * LEAD  # and now this one


def test_the_notes_last_as_long_as_the_start() -> None:
    route = Route()
    stands(route, 20)
    story(route, 20, start="elsewhere")  # a new start forgets the way and its places
    assert not route.nothing_further_back(LEAD)
    route.end()
    story(route, 20, start="spot")  # back at the first start: forgotten there too
    assert not route.nothing_further_back(LEAD)
    route.end()
    stands(route, 20)  # noted afresh from "spot"
    story(route, 20)
    assert route.nothing_further_back(LEAD)
    route.end()
    route.forget()
    story(route, 20)
    assert not route.nothing_further_back(LEAD)


def test_nothing_while_the_story_is_over() -> None:
    route = Route()
    stands(route, 20)
    story(route, 20)
    route.lost(LEAD)
    assert not route.nothing_further_back(LEAD)
    route.begin(None)
    assert not route.nothing_further_back(LEAD)


def test_not_written_down() -> None:
    route = Route()
    stands(route, 20)
    written = route.to_dict()
    again = Route.from_dict(written, "spot")
    story(again, 20)
    assert not again.nothing_further_back(LEAD)
    assert set(written) == set(Route().to_dict())
    route.take_up(written, "spot")  # a way taken up in place of what was remembered
    story(route, 20)
    assert not route.nothing_further_back(LEAD)


# ------------------------------------------------------------ criterion 2


def test_the_third_loss_there_keeps_the_story(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    began = never_kept(monkeypatch, lab)
    r, route, _ = unseeing(lab, keeps_per_go=1, moments=CLOSE)
    walk = lab.move("right")
    # The first loss stands as ever: 30 steps before, 6 left. The second, about the
    # same place, stands 60 steps before: nothing left (T-1029).
    for left in (DIED_AT - LEAD, 0):
        began.clear()
        said = to_the_gap(lab, r, caplog)
        assert began and max(began) < DIED_AT  # not from the go's first step
        assert ON % DIED_AT not in said
        assert len(route.story) == left
    assert any(STOOD in line for line in said)  # the second: from further back
    # The third: the go before came at it from its first step, and cutting back again
    # leaves nothing. The go keeps its story, the loss and the steps after it.
    began.clear()
    said = to_the_gap(lab, r, caplog)
    assert began and max(began) < DIED_AT
    assert r.ways_sought == 1 and r.ways_found == 0
    assert said.count(ON % DIED_AT) == 1
    assert not any(STOOD in line or CUT in line or line == KEPT % DIED_AT for line in said)
    assert len(route.story) == DIED_AT + AFTER
    assert route.story[:DIED_AT] == (walk,) * DIED_AT


def test_a_way_played_through_the_place_goes_on_past_it(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    never_kept(monkeypatch, lab)
    r, route, harness = unseeing(lab, keeps_per_go=1, moments=CLOSE)
    walk, jump = lab.move("right"), lab.move("right", "a")
    for _ in range(3):
        to_the_gap(lab, r, caplog)  # stands, stands to nothing, passed over
    way = (walk,) * DIED_AT + (jump,) * AFTER
    planted(route, harness, way)
    lab.agent.script.clear()
    with caplog.at_level(logging.INFO, logger=LOG):
        caplog.clear()
        r.begin()
        assert r.remembered == len(way)
        asked = lab.agent.asked
        steps(r, DIED_AT)
        assert lab.game.state.lives == START_LIVES - 1
        steps(r, AFTER)
        said = [rec.getMessage() for rec in caplog.records if rec.name == LOG]
    assert lab.agent.asked == asked  # every step was the way's
    assert route.story == way and route.moves == way
    assert not any(STOOD in line or CUT in line for line in said)
    r.finish()
    # What is kept of it at the go's end is what this go was paid for it, not what it
    # was planted with (T-1026): the start of it, uncut by the loss.
    assert route.moves == way[: len(route.moves)] and route.moves
