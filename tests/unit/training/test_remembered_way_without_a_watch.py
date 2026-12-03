"""T-1103: a go that goes back by the life count begins with the best go so far.

The best go played is remembered and each go begins by playing it again (T-1014),
but the runner handed the route the spot a go starts from only where the go had a
watch of the screen. A go with no watch goes back too since T-1099, by the life
count alone, and on the real game the app was tried on that is every go: what one
go had won was gone in the next. The practice hopper is played here without a
watch, as a game is on which the AI never finds itself.
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.emulator.fake import toy_hopper
from retro_ai_lab.services.experiments import ExperimentHarness
from retro_ai_lab.training import EpisodeRunner, episode
from retro_ai_lab.training.keep import TRIES, Kept
from retro_ai_lab.training.moments import LEAD, Moments
from retro_ai_lab.training.route import Route
from retro_ai_lab.understanding import VariableKind
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import DIED_AT, SLOTS, Lab, steps
from tests.unit.training.test_remembered_way import GREW, planted, plays_from_the_start

lab = going_back.lab  # the practice game behind the real services (pytest fixture)

LOG = "retro_ai_lab.training.episode"
START_LIVES = toy_hopper.START_LIVES
A_GO = 300  # steps: long enough to lose a life three times walking right


def unseeing(
    lab: Lab, *, route: Route | None = None, **kw: object
) -> tuple[EpisodeRunner, Route, ExperimentHarness]:
    """A runner with no watch of the screen whose goes start from a checkpoint at
    the start of the level, keep moments, may go back for a life three times by the
    life count, and are handed a route."""
    if lab.knowledge.best(VariableKind.LIVES) is None:
        lab.teach()
    lab.game.reset()
    harness = ExperimentHarness(lab.connection, on_restore=lab.observation.expect_jump)
    harness.checkpoint()
    lab.agent.script.clear()
    way = Route() if route is None else route
    kw.setdefault("keeps_per_go", 3)
    kw.setdefault("moments", Moments(SLOTS))
    r = lab.runner(harness=harness, route=way, **kw)
    assert r.watch is None and r.route is way
    return r, way, harness


def a_go(r: EpisodeRunner) -> None:
    r.begin()
    steps(r, A_GO)
    r.finish()


def test_a_go_with_no_watch_leaves_the_way_that_kept_its_lives(
    lab: Lab, caplog: pytest.LogCaptureFixture
) -> None:
    r, route, harness = unseeing(lab)
    r.begin()
    assert (r.remembered, route.moves, lab.agent.asked) == (0, (), 0)
    steps(r, DIED_AT)  # walks into the gap; goes back by the count and keeps the life
    assert (r.ways_sought, r.ways_found, r.times_back) == (1, 1, 1)
    assert route.story == ()  # the steps that fell in are not the story
    steps(r, A_GO - DIED_AT)
    assert r.ways_found == 3  # the learner only walks right: it kept a life three times
    with caplog.at_level(logging.INFO, logger=LOG):
        result = r.finish()
    assert result.remembered == 0 and result.ended_by == "stopped"
    way = route.moves
    # More than the walk into the gap, and worth something by the rewards.
    assert DIED_AT < len(way) < A_GO and route.paid > 0
    assert [rec.getMessage() for rec in caplog.records if "remembers" in rec.getMessage()] == [
        (GREW % len(way)) + ", and its next go begins by playing them again."
    ]
    # Played from the start in the game itself it loses no life, where walking right
    # for as long has lost one.
    plays_from_the_start(lab, harness, way)
    assert lab.game.state.lives == START_LIVES
    plays_from_the_start(lab, harness, [lab.move("right")] * len(way))
    assert lab.game.state.lives < START_LIVES


def test_the_next_go_with_no_watch_begins_with_it(lab: Lab) -> None:
    r, route, _ = unseeing(lab)
    a_go(r)
    way = route.moves
    assert len(way) > DIED_AT
    # The second go: the same spot, and the way first.
    learned, asked = len(lab.agent.learned), lab.agent.asked
    r.begin()
    assert r.remembered == route.playing == len(way)
    assert lab.game.state.x < 60 and lab.agent.asked == asked
    played = []
    for _ in way:
        assert r.step()
        played.append(r.last_action)
    # Its moves, in order, without asking the learner.
    assert tuple(played) == way and lab.agent.asked == asked and r.steps == len(way)
    # Past where the first go lost its first life, with every life and no search used.
    assert lab.game.state.lives == START_LIVES
    assert (r.ways_sought, r.times_back) == (0, 0)
    # Then it is the learner's go again.
    assert r.step() and lab.agent.asked == asked + 1
    result = r.finish()
    assert result.remembered == len(way)
    assert result.describe_remembered() == f", began with the {len(way)} steps it remembered"
    # The steps of the way were learned from like any step.
    taught = [action for _, action, *_ in lab.agent.learned[learned:]]
    assert tuple(taught[: len(way)]) == way and len(taught) == len(way) + 1


def test_a_life_lost_while_it_is_played_cuts_it_with_no_watch_too(
    lab: Lab, caplog: pytest.LogCaptureFixture
) -> None:
    r, route, harness = unseeing(lab)
    walk = lab.move("right")
    # It remembers a way that does not hold: forty steps of walking, into the gap.
    planted(route, harness, [walk] * 40)
    r.begin()
    assert r.remembered == 40 and lab.agent.asked == 0
    with caplog.at_level(logging.INFO, logger=LOG):
        steps(r, DIED_AT)
    assert lab.agent.asked == 0  # every step of it was the way's
    # The life went on its 36th step: it is cut thirty steps before that, at once.
    assert LEAD == 30 and route.moves == (walk,) * (DIED_AT - LEAD)
    said = [rec.getMessage() for rec in caplog.records if "no longer trusts" in rec.getMessage()]
    assert said == [
        f"A life went at step {DIED_AT} while the AI was playing the way it remembers, "
        "so it no longer trusts that way from 30 steps before there."
    ]
    # The go carries on like any other: it went back by the count and kept the life,
    # and the rest of the way it had queued is not played after that.
    assert (r.ways_sought, r.ways_found, r.times_back) == (1, 1, 1)
    assert lab.game.state.lives == START_LIVES
    steps(r, A_GO - DIED_AT)
    r.finish()
    # What it remembers now is a way that holds.
    way = route.moves
    assert len(way) > DIED_AT - LEAD
    plays_from_the_start(lab, harness, way)
    assert lab.game.state.lives == START_LIVES


def test_a_loss_that_stands_ends_the_story_before_it_with_no_watch_too(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    def nothing(connection: object, slot: str, trace: object, space: object, **kw: object) -> Kept:
        lab.adapter.step(40)  # a search leaves the game wherever its last try ended
        return Kept(None, TRIES, 0.5, furthest=30)

    monkeypatch.setattr(episode, "keep_life", nothing)
    r, route, _ = unseeing(lab, keeps_per_go=1)
    walk = lab.move("right")
    r.begin()
    steps(r, DIED_AT - 1)
    assert route.story == (walk,) * (DIED_AT - 1)  # the go's steps are its story so far
    steps(r, 1)  # into the gap, and no try keeps the life
    assert (r.ways_sought, r.ways_found) == (1, 0)
    assert lab.game.state.lives == START_LIVES - 1
    # The story stopped thirty steps before the life went, and takes no more.
    assert LEAD == 30 and route.story == (walk,) * (DIED_AT - LEAD)
    steps(r, 10)
    assert route.story == (walk,) * (DIED_AT - LEAD)
    r.finish()
    # Whatever of it is remembered (the part that was paid for) ends before the loss.
    way = route.moves
    assert way == (walk,) * len(way) and len(way) <= DIED_AT - LEAD


def test_a_go_that_cannot_go_back_plays_and_remembers_nothing(lab: Lab) -> None:
    walk = lab.move("right")
    # No watch, and no going back by the life count either: as before T-1103.
    r, route, harness = unseeing(lab, keeps_per_go=0)
    planted(route, harness, [walk] * 20)
    paid = route.paid
    r.begin()
    assert (r.remembered, route.playing) == (0, 0)
    steps(r, 5)
    assert lab.agent.asked == 5 and route.story == ()
    steps(r, 60)  # on past where the way it was handed ends, and into the gap
    assert r.finish().remembered == 0
    assert (route.moves, route.paid) == ((walk,) * 20, paid)


def test_a_go_not_put_back_to_the_start_plays_and_remembers_nothing(lab: Lab) -> None:
    walk = lab.move("right")
    r, route, harness = unseeing(lab)
    planted(route, harness, [walk] * 20)
    paid = route.paid
    r.begin(restore=False)  # from wherever the game happens to be
    assert (r.remembered, route.playing) == (0, 0)
    steps(r, 5)
    assert lab.agent.asked == 5 and route.story == ()
    steps(r, 25)
    assert r.finish().remembered == 0
    assert (route.moves, route.paid) == ((walk,) * 20, paid)


def test_a_way_from_another_start_is_forgotten_with_no_watch_too(
    lab: Lab, caplog: pytest.LogCaptureFixture
) -> None:
    walk = lab.move("right")
    r, route, harness = unseeing(lab)
    planted(route, harness, [walk] * 20)
    lab.adapter.step(8)
    harness.checkpoint()  # the person saves the start somewhere else
    with caplog.at_level(logging.INFO, logger=LOG):
        r.begin()
    assert (r.remembered, route.moves) == (0, ())
    assert [rec.getMessage() for rec in caplog.records if "forgotten" in rec.getMessage()] == [
        "The spot the goes start from has changed, so the way the AI remembered from "
        "the old one (20 steps) is forgotten."
    ]
    # And a way is remembered from the new one.
    steps(r, A_GO)
    r.finish()
    assert route.moves and route.start == (harness.slot, harness.taken)
