"""T-1074: at a place that keeps costing a life, the remembered way is cut no further
back than the first time.

Where a life goes for good and no way past is found, what the go remembers of itself
ends ``LEAD`` steps before the place, and the way it began with too if it ended that
close (T-1014, T-1015). T-1029 doubled that for each earlier loss that stood about
there, 60, 120, at most 240 steps, for both. On the practice game's hard levels (a
walker pacing before every gap) lives keep going at the same few places, the
doubling soon reached 240 and stayed there, and four times in one run it cut what the
AI remembered of the level to nothing: the next go began from the very start and met
the earlier places again. The story still ends further back each time; the way is cut
by the plain lead. The same eight runs finished 175 levels against 107.
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.emulator.fake import toy_hopper
from retro_ai_lab.emulator.fake.toy_hopper import START_LIVES
from retro_ai_lab.training.moments import LEAD
from retro_ai_lab.training.route import Route
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import Lab, steps
from tests.unit.training.test_remembered_way import planted, remembering
from tests.unit.training.test_remembered_way_ends_before_the_mistake import (
    LONG,
    TAKES,
    WENT,
    a_game,
    a_go,
)

lab = going_back.lab  # the practice game behind the real services (pytest fixture)

LOG = "retro_ai_lab.training.episode"
SECOND = 88  # past the first gap by a jump at step 19 and one at 47, the life goes here
CUT = (
    "A life went at step %d, close behind the end of the way the AI remembers, and it "
    "found no way past: it now remembers %d steps of that way instead of %d, to arrive "
    "there earlier."
)
BACK = (
    "A life went at step %d with no way past, about where one went for good in an earlier "
    "go: the AI ends what it remembers of this go %d steps before the place instead of %d, "
    "to come at it from further back."
)


def said(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [rec.getMessage() for rec in caplog.records if rec.name == LOG]


def test_the_way_is_cut_once_and_the_story_further_back_each_time(
    lab: Lab, caplog: pytest.LogCaptureFixture
) -> None:
    r, route, harness = remembering(lab, ways_per_go=0)  # no search: every loss stands
    walk, jump = lab.move("right"), lab.move("right", "a")
    way = [walk] * 19 + [jump] * 4 + [walk] * 24 + [jump] * 4 + [walk] * 29
    planted(route, harness, way)
    lives = START_LIVES

    def go() -> list[str]:
        """A go that plays what it remembers and walks on until the life goes."""
        lab.agent.script.clear()
        lab.agent.script.extend([walk] * 100)
        r.begin()
        steps(r, SECOND - 1)
        assert lab.game.state.lives == lives
        with caplog.at_level(logging.INFO, logger=LOG):
            caplog.clear()
            steps(r, 1)
        assert lab.game.state.lives == lives - 1
        lines = said(caplog)
        r.finish()
        return lines

    # The first time at the place: thirty steps before the loss, for the story and for
    # the way that ended eight steps before it.
    assert go() == [CUT % (SECOND, SECOND - LEAD, len(way))]
    kept = tuple(way[: SECOND - LEAD])
    assert route.moves == kept and route.story == kept
    # The second, third and fourth time: the story ends 60, 120 and 240 steps before
    # the place (T-1029), and the way, which ends thirty steps before it, is not cut
    # again: doubled, it was cut to 28 steps the second time and to nothing the third.
    # What a go is paid for playing it may end it a step or two earlier (T-1026).
    for lead in (2 * LEAD, 4 * LEAD, 8 * LEAD):
        remembered = len(route.moves)
        assert go() == [BACK % (SECOND, lead, LEAD)]
        assert r.remembered == remembered
        assert route.story == tuple(way[: max(0, SECOND - lead)])
        assert route.moves == kept[: len(route.moves)]
        assert len(route.moves) > SECOND - 2 * LEAD
    assert route.to_dict()["stood"] == [SECOND] * 4


def test_with_the_games_pause_known_the_way_is_cut_by_the_plain_lead_and_the_pause(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    r, route, _, did = a_game(lab, monkeypatch, toy_hopper.DYING_FRAMES)
    went, takes = WENT[toy_hopper.DYING_FRAMES], TAKES[toy_hopper.DYING_FRAMES]
    short = went - takes - LEAD  # thirty steps before the mistake
    a_go(lab, r, did, went)
    assert r.dying_steps == takes and route.story == tuple(did[:short])
    r.finish()
    kept = route.moves
    assert 0 < len(kept) <= short
    for lead in (2 * LEAD, 4 * LEAD):
        with caplog.at_level(logging.INFO, logger=LOG):
            caplog.clear()
            a_go(lab, r, did[len(route.moves) :], went)
        assert lab.game.state.lives == START_LIVES - 1
        assert route.story == tuple(did[: max(0, went - takes - lead)])
        assert BACK % (went, lead, LEAD) in said(caplog)
        assert [line for line in said(caplog) if "close behind" in line] == []
        r.finish()
        # Doubled and before the mistake, that is before the start: the way was cut to
        # nothing. It is as it was.
        assert went - takes - lead < 0 and route.moves == kept


def test_a_way_cut_while_it_was_played_is_not_cut_again_for_the_same_loss(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    r, route, harness, did = a_game(lab, monkeypatch, LONG)
    went, takes = WENT[LONG], TAKES[LONG]
    a_go(lab, r, did, went)  # a first go at the place: the game shows how long it takes
    assert r.dying_steps == takes
    r.finish()
    planted(route, harness, did[: went + 10])  # a way that walks into the walker
    with caplog.at_level(logging.INFO, logger=LOG):
        a_go(lab, r, [], went)
    assert r.remembered == went + 10 and lab.game.state.lives == START_LIVES - 1
    lines = said(caplog)
    assert (
        f"A life went at step {went} while the AI was playing the way it remembers, so it "
        f"no longer trusts that way from {takes + LEAD} steps before there."
    ) in lines
    # The second loss to stand at the place: the story ends twice the lead before the
    # mistake, which is before the start, and the way stays where the first cut left it.
    assert BACK % (went, 2 * LEAD, LEAD) in lines
    assert route.story == () and route.moves == tuple(did[: went - takes - LEAD])
    assert [line for line in lines if "close behind" in line] == []
    r.finish()


def test_the_route_still_counts_the_losses_at_a_place(lab: Lab) -> None:
    # The runner asks the route as before, so a loss the runner has left at a place
    # doubles the lead the route gives for the next one there.
    r, route, _ = remembering(lab, ways_per_go=0)
    walk = lab.move("right")
    lab.agent.script.extend([walk] * 100)
    r.begin()
    while lab.game.state.lives == START_LIVES:
        assert r.step()
    r.finish()
    stood = route.to_dict()["stood"]
    assert len(stood) == 1
    copy = Route.from_dict(route.to_dict(), route.start)
    copy.begin(route.start)
    for count in range(1, stood[0] + 1):
        copy.did(walk, count)
    assert copy.loss_stands(LEAD) == 2 * LEAD


def test_a_way_that_ends_in_the_dying_is_cut_to_before_the_mistake_however_often(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    r, route, harness, did = a_game(lab, monkeypatch, toy_hopper.DYING_FRAMES)
    went, takes = WENT[toy_hopper.DYING_FRAMES], TAKES[toy_hopper.DYING_FRAMES]
    short = went - takes - LEAD
    for _ in range(3):  # the place costs a life three times: the lead is doubled twice
        a_go(lab, r, did[len(route.moves) :], went)
        r.finish()
    # A way that ends in the dying, more than thirty steps before the count but after
    # the mistake: cut to thirty steps before the mistake, and no further.
    way = did[: went - LEAD - 2]
    planted(route, harness, way)
    assert short < len(way) < went - LEAD
    with caplog.at_level(logging.INFO, logger=LOG):
        a_go(lab, r, did[len(way) :], went)
    assert lab.game.state.lives == START_LIVES - 1
    assert CUT % (went, short, len(way)) in said(caplog)
    assert route.moves == tuple(did[:short])
    r.finish()
