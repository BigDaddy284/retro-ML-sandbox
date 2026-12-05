"""T-1121: the game is asked about a life lost before the way being played is doubted.

On Boss's PC (5 Dec, T-1120's build) Batman's go 5 began by playing the 840 steps it
remembered, and a value the AI then counted lives on fell on the go's first step. The
way was cut at once ("no longer trusts that way"), before the game was asked whether
the value fell whatever was played (T-1109); T-1119's pass-over said it kept the way,
but by then nothing was left of it. Here the question comes first: a life the game says
went whatever was played leaves the way whole, and it is played on past the place.
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.emulator.fake import toy_hopper
from retro_ai_lab.training import EpisodeRunner
from retro_ai_lab.training.moments import LEAD
from retro_ai_lab.training.route import Route
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_falls_asked import ANYWAY, EARNED, Asked, lives_of
from tests.unit.training.test_going_back import DIED_AT, Lab, steps
from tests.unit.training.test_remembered_way import planted, remembering
from tests.unit.training.test_rises_asked import Keeper

lab = going_back.lab  # the practice game behind the real services (pytest fixture)

LOG = "retro_ai_lab.training.episode"
START_LIVES = toy_hopper.START_LIVES
WAY = 46  # steps of walking right remembered: into the first gap at step 36, and on
CUT = "no longer trusts"
PASSED = "fell whatever was played, so the AI looks for no way past it"


def playing_the_way(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, answer: object, **kw: object
) -> tuple[EpisodeRunner, Keeper, tuple[int, ...]]:
    """A runner that remembers ``WAY`` steps of walking right and asks about falls,
    the game answering ``answer``."""
    keeper = Keeper()
    kw.setdefault("ways_per_go", 0)  # no search: a life the play's stands
    r, route, harness = remembering(
        lab, fall_worth_asking=keeper.worth, fall_answered=keeper.answered, **kw
    )
    way = (lab.move("right"),) * WAY
    planted(route, harness, way)
    Asked(monkeypatch, lab, answer)
    return r, keeper, way


def into_the_gap(lab: Lab, r: EpisodeRunner, caplog: pytest.LogCaptureFixture) -> list[str]:
    with caplog.at_level(logging.INFO, logger=LOG):
        caplog.clear()
        r.begin()
        assert r.remembered == WAY
        steps(r, DIED_AT)
        assert lab.game.state.lives == START_LIVES - 1
        return [rec.getMessage() for rec in caplog.records if rec.name == LOG]


def test_a_life_that_went_anyway_leaves_the_way_whole(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    r, keeper, way = playing_the_way(lab, monkeypatch, ANYWAY)
    said = into_the_gap(lab, r, caplog)
    assert keeper.told == [(lives_of(lab).id, True)]
    assert not any(CUT in line for line in said)
    assert any(PASSED in line for line in said)
    route = r.route
    assert route is not None and route.moves == way
    # The rest of the way is played, without asking the learner.
    asked = lab.agent.asked
    steps(r, WAY - DIED_AT)
    assert lab.agent.asked == asked and route.story == way
    r.finish()  # (what the way is worth played again is T-1026's to say)


@pytest.mark.parametrize("answer", [EARNED, None])
def test_a_life_that_was_the_plays_cuts_it_as_ever(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, answer: object
) -> None:
    r, _, way = playing_the_way(lab, monkeypatch, answer)
    said = into_the_gap(lab, r, caplog)
    assert (
        said.count(
            f"A life went at step {DIED_AT} while the AI was playing the way it remembers, "
            f"so it no longer trusts that way from {LEAD} steps before there."
        )
        == 1
    )
    assert not any(PASSED in line for line in said)
    route = r.route
    assert route is not None and route.moves == way[: DIED_AT - LEAD]
    r.finish()


def test_not_asked_cuts_it_as_ever(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Nobody to ask (no counting given): as before T-1121."""
    r, route, harness = remembering(lab, ways_per_go=0)
    way = (lab.move("right"),) * WAY
    planted(route, harness, way)
    said = into_the_gap(lab, r, caplog)
    assert any(CUT in line for line in said)
    assert route.moves == way[: DIED_AT - LEAD]
    r.finish()


def test_the_cut_comes_after_the_question(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """When the game is asked, the way is still whole; the cut follows the answer."""
    route = Route()
    seen: list[int] = []

    class Noting(Keeper):
        def answered(self, var_id: str, anyway: bool) -> None:
            seen.append(len(route.moves))
            super().answered(var_id, anyway)

    keeper = Noting()
    r, _, harness = remembering(
        lab,
        route=route,
        ways_per_go=0,
        fall_worth_asking=keeper.worth,
        fall_answered=keeper.answered,
    )
    way = (lab.move("right"),) * WAY
    planted(route, harness, way)
    Asked(monkeypatch, lab, EARNED)
    into_the_gap(lab, r, caplog)
    assert seen == [WAY]
    assert route.moves == way[: DIED_AT - LEAD]
    r.finish()
