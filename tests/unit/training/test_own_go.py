"""T-1179: a go the AI plays on its own, with nothing remembered and no going back.

Every go began by playing the way the AI remembers and went back to look for a way
past every life lost, so what a go scored was mostly the way's. A go played on its
own is the brain's alone: it chooses every move, nothing is put back, and the way is
left exactly as it was for the goes after.
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.core import ConfigurationError, EmulatorError
from retro_ai_lab.emulator.fake import toy_hopper
from retro_ai_lab.training.episode import EpisodeResult
from retro_ai_lab.training.moments import Moments
from retro_ai_lab.training.route import Route
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import DIED_AT, SLOTS, Lab, steps
from tests.unit.training.test_looking_ahead import THING, Near, looking
from tests.unit.training.test_remembered_way import across, planted, remembering

lab = going_back.lab  # the practice game behind the real services (pytest fixture)

WAY = 30  # steps of a planted way: walking right, short of the first gap


def as_it_is(route: Route) -> tuple[object, ...]:
    """Everything about the way that a go could change."""
    return (
        route.to_dict(),
        route.moves,
        route.paid,
        route.paid_by,
        route.aside,
        route.aside_paid,
        route.restored,
        route.again_cut,
        route.earlier,
        route.let_stand,
        route.start,
    )


def with_a_way(lab: Lab, **kw: object):  # type: ignore[no-untyped-def]
    r, route, harness = remembering(
        lab, look_ahead=True, keeps_per_go=2, press_after=4, stand_after=8, **kw
    )
    planted(route, harness, [lab.move("right")] * WAY)
    return r, route, harness


def test_an_own_go_plays_nothing_remembered(lab: Lab) -> None:
    r, route, _ = with_a_way(lab)
    asked = lab.agent.asked
    r.begin(own=True)
    assert r.own is True and r.remembered == 0 and route.playing == 0
    assert r.step() and lab.agent.asked == asked + 1  # the brain chose the first move
    steps(r, 9)
    assert lab.agent.asked == asked + 10 and r.own_steps == r.steps == 10
    assert r.route is route  # the runner still keeps it, for the goes after
    r.finish()


def test_an_own_go_never_goes_back(lab: Lab) -> None:
    r, _, harness = with_a_way(lab)
    r.begin(own=True)
    lab.loaded.clear()  # the checkpoint loaded at the go's start
    lab.agent.script.extend([lab.move("right")] * 10 + [lab.move()] * 12)  # a standstill too
    played = 0
    while played < 400 and r.step():
        played += 1
    assert lab.game.state.lives < toy_hopper.START_LIVES  # it walked into the gap
    assert lab.loaded == [] and r.times_back == 0
    result = r.finish()
    assert (result.ways_sought, result.ways_ahead, result.pressed_on, result.parts_kept) == (
        0,
        0,
        0,
        0,
    )
    assert result.setbacks >= 1 and result.remembered == 0
    assert harness.taken == 1


def test_an_own_go_leaves_the_way_as_it_was(lab: Lab, caplog: pytest.LogCaptureFixture) -> None:
    r, route, _ = with_a_way(lab)
    before = as_it_is(route)
    with caplog.at_level(logging.INFO, logger="retro_ai_lab.training.episode"):
        r.begin(own=True)
        steps(r, DIED_AT)  # into the gap: a life lost that stands
        more = 0
        while more < 200 and r.step():
            more += 1
        r.finish()
    assert as_it_is(route) == before
    assert not [rec for rec in caplog.records if "way" in rec.getMessage()]


def test_the_switch_lasts_one_go(lab: Lab) -> None:
    r, route, _ = with_a_way(lab)
    r.begin(own=True)
    steps(r, 5)
    r.finish()
    asked = lab.agent.asked
    r.begin()
    assert r.own is False and r.remembered == len(route.moves) == WAY
    steps(r, WAY)
    assert lab.agent.asked == asked  # the way, played without asking the brain
    steps(r, DIED_AT - WAY)  # walks on into the gap: this go goes back
    assert r.ways_sought == 1
    r.finish()


def test_the_switch_lasts_one_go_when_the_link_drops(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    r, _, _ = with_a_way(lab)
    r.begin(own=True)
    steps(r, 3)
    adapter = lab.adapter
    step = adapter.step

    def dropped(*a: object, **kw: object) -> object:
        raise EmulatorError("the link dropped")

    monkeypatch.setattr(adapter, "step", dropped)
    assert not r.step()
    assert r.finish().ended_by == "disconnected"
    monkeypatch.setattr(adapter, "step", step)
    r.begin()
    assert r.own is False and r.remembered == WAY
    r.finish()


def test_the_result_says_it_was_its_own(lab: Lab) -> None:
    r, _, _ = with_a_way(lab)
    r.begin(own=True)
    steps(r, 5)
    result = r.finish()
    assert result.own is True and result.describe_own() == ", played on its own"
    assert EpisodeResult.from_dict(result.to_dict()).own is True
    older = result.to_dict()
    del older["own"]
    assert EpisodeResult.from_dict(older).own is False
    r.begin()
    steps(r, 5)
    led = r.finish()
    assert led.own is False and led.describe_own() == ""
    assert EpisodeResult.from_dict(led.to_dict()).own is False


def test_an_own_go_with_no_way_and_no_checkpoint(lab: Lab) -> None:
    lab.teach()
    r = lab.runner(moments=Moments(SLOTS))
    r.begin(own=True)
    assert r.own is True
    steps(r, 10)
    assert r.finish().own is True


def test_an_own_go_across_the_gap_is_remembered_nowhere(lab: Lab) -> None:
    """An own go that gets further than the way does not replace it: the goes that
    remember are the others."""
    r, route, _ = with_a_way(lab)
    jump = lab.move("a", "right")
    lab.agent.script.extend([lab.move("right")] * 19 + [jump] * 4)
    r.begin(own=True)
    across(lab, r)
    assert lab.game.state.lives == toy_hopper.START_LIVES
    r.finish()
    assert route.moves == (lab.move("right"),) * WAY


def test_an_own_go_keeps_no_life_by_the_count(lab: Lab) -> None:
    """Without a watch an ordinary go goes back for a life by the life count alone
    (T-1099); an own go does not."""
    lab.teach()
    r = lab.runner(moments=Moments(SLOTS), keeps_per_go=2)
    r.begin()
    steps(r, DIED_AT)
    assert r.watch is None and (r.ways_sought, r.times_back) == (1, 1)  # the ordinary go
    r.finish()
    lab.game.reset()
    lab.loaded.clear()
    r.begin(own=True)
    steps(r, DIED_AT + 5)
    assert lab.game.state.lives == toy_hopper.START_LIVES - 1
    assert (r.ways_sought, r.times_back, lab.loaded) == (0, 0, [])
    r.finish()


def test_an_own_go_looks_ahead_at_nothing(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    """Where something of a kind that has cost a life comes near, an ordinary go plays
    ahead off the record and goes back for it (T-1052); an own go plays on."""
    r, _ = looking(lab)
    near = Near(monkeypatch, r.watch)
    r.begin(own=True)
    steps(r, 5)
    near.now = THING
    lab.loaded.clear()
    steps(r, 20)
    assert (r.looked_ahead, r.ways_ahead, r.times_back, lab.loaded) == (0, 0, 0, [])
    r.finish()
    lab.game.reset()
    near.now = ()
    r.begin()  # the same, in an ordinary go: it looks ahead
    steps(r, 5)
    near.now = THING
    assert r.step() and r.looked_ahead == 1
    r.finish()


def test_own_is_true_or_false(lab: Lab) -> None:
    lab.teach()
    r = lab.runner()
    with pytest.raises(ConfigurationError, match="own must be true or false"):
        r.begin(own="yes")  # type: ignore[arg-type]
    assert not r.running
