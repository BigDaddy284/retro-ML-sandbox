"""T-1099: a go with no watch of the screen goes back for a life all the same.

Every way of going back the app had (T-1007 to T-1086) is told how a try went by
the screen, so a go whose AI is not sure which thing on the screen is itself never
went back at all. On the real game the app was tried on, that was every go. Now
such a go asks the life count alone. The practice hopper is played here without a
watch, as a game is on which the AI never finds itself.
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.core import ConfigurationError, EmulatorError
from retro_ai_lab.emulator.fake import toy_hopper
from retro_ai_lab.training import EpisodeRunner, episode
from retro_ai_lab.training.episode import KEEP_BACK, KEEP_ON, NOW_SLOT
from retro_ai_lab.training.keep import TRIES, Kept
from retro_ai_lab.training.moments import Moments
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import DIED_AT, SLOTS, Lab, steps

lab = going_back.lab  # the practice game behind the real services (pytest fixture)

LOG = "retro_ai_lab.training.episode"
START_LIVES = toy_hopper.START_LIVES


def walked_in(lab: Lab, **kw: object) -> tuple[EpisodeRunner, Moments]:
    """A go without a watch that has walked right from the start until the life went."""
    lab.teach()
    moments = Moments(SLOTS)
    r = lab.runner(moments=moments, **kw)
    r.begin()
    steps(r, DIED_AT)
    return r, moments


def until_lost(lab: Lab, r: EpisodeRunner, lives: int, most: int = 600) -> None:
    """Step until the game's own count is down to ``lives``."""
    for _ in range(most):
        if lab.game.state.lives <= lives:
            return
        assert r.step()
    raise AssertionError(f"Still {lab.game.state.lives} lives after {most} steps.")


def test_a_life_lost_is_gone_back_for_and_kept(lab: Lab, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger=LOG):
        r, moments = walked_in(lab, keeps_per_go=1)
    assert r.watch is None
    assert (r.ways_sought, r.ways_found, r.times_back) == (1, 1, 1)
    # The game is back at the moment saved before the first step, with the life.
    assert lab.game.state.lives == START_LIVES and moments.steps == 0
    assert lab.saved[0] == "back0" and NOW_SLOT in lab.saved
    tries = lab.loaded.count("back0") - 1  # every try starts from the moment, and so does the way
    assert 1 <= tries <= TRIES and lab.loaded[-1] == "back0"
    said = [rec.getMessage() for rec in caplog.records if "kept the life" in rec.getMessage()]
    assert len(said) == 1
    assert said[0].startswith(
        f"Lost a life at step {DIED_AT}. Went back {DIED_AT} steps and kept the life on "
        f"try {tries}, after "
    )
    # The way is played through the ordinary step without asking the learner, and
    # for as long as it was tried for: what it did and a little past where the life went.
    asked, learned = lab.agent.asked, len(lab.agent.learned)
    steps(r, DIED_AT + KEEP_ON)
    assert lab.agent.asked == asked and len(lab.agent.learned) > learned
    assert lab.game.state.lives == START_LIVES
    assert r.step() and lab.agent.asked == asked + 1  # and then the learner plays on
    # The loss stands for the count: it happened.
    assert r.finish().setbacks == 1


def test_a_go_goes_back_as_often_as_it_may_and_no_more(lab: Lab) -> None:
    r, _moments = walked_in(lab, keeps_per_go=2)
    assert (r.ways_sought, r.ways_found) == (1, 1)
    # The learner only ever walks right, so after the way it walks into a gap again.
    for sought in (2, 3):
        back = r.times_back
        for _ in range(600):
            assert r.step()
            if r.times_back != back or lab.game.state.lives < START_LIVES:
                break
        if sought == 2:
            assert (r.ways_sought, r.ways_found, r.times_back) == (2, 2, 2)
            assert lab.game.state.lives == START_LIVES
    # The third loss stands in the game too: the go may go back twice.
    assert lab.game.state.lives == START_LIVES - 1
    assert (r.ways_sought, r.ways_found, r.times_back) == (2, 2, 2)
    assert r.finish().setbacks == 3


def test_where_no_try_keeps_the_life_the_go_carries_on_a_life_down(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    calls: list[dict[str, object]] = []

    def nothing(connection: object, slot: str, trace: object, space: object, **kw: object) -> Kept:
        calls.append({"slot": slot, "trace": trace, **kw})
        lab.adapter.step(40)  # a search leaves the game wherever its last try ended
        return Kept(None, TRIES, 0.5, furthest=30)

    monkeypatch.setattr(episode, "keep_life", nothing)
    lab.teach()
    moments = Moments(SLOTS)
    r = lab.runner(moments=moments, keeps_per_go=5, give_up_after=2)
    r.begin()
    steps(r, DIED_AT - 1)
    before = lab.game.state
    with caplog.at_level(logging.INFO, logger=LOG):
        assert r.step()
        lost = lab.game.state
        assert lost.lives == before.lives - 1  # the game is where the life went, not in a try
        assert (r.ways_sought, r.ways_found, r.times_back) == (1, 0, 0)
        assert len(moments) == 0  # every moment kept would lose that life again first
        right = lab.move("right")
        assert len(calls) == 1  # one moment lay far enough back
        assert calls[0]["slot"] == "back0" and calls[0]["trace"] == (right,) * DIED_AT
        assert calls[0]["carry_on"] == KEEP_ON
        assert [v.name for v in calls[0]["lives"]] == ["Lives"]  # type: ignore[attr-defined]
        said = [rec.getMessage() for rec in caplog.records if "Lost a life" in rec.getMessage()]
        assert said == [
            f"Lost a life at step {DIED_AT}. Went back up to {DIED_AT} steps and made {TRIES} "
            "tries with other moves in 0.5 s: none kept the life."
        ]
        # Each search makes tries of its own, and two in a row for nothing end it for the go.
        until_lost(lab, r, START_LIVES - 2)
        searched = len(calls)
        assert r.ways_sought == 2 and 2 <= searched <= 1 + KEEP_BACK
        assert len({call["seed"] for call in calls}) == searched
        until_lost(lab, r, START_LIVES - 3)
    assert len(calls) == searched and r.ways_sought == 2
    gave_up = [rec.getMessage() for rec in caplog.records if "in a row" in rec.getMessage()]
    assert gave_up == [
        "Going back found no way to keep the life 2 times in a row, so the AI leaves it "
        "for the rest of this go."
    ]


def test_a_life_kept_ends_the_row_of_searches_for_nothing(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    searches: list[int] = []
    still = lab.move()
    lab.teach()
    r = lab.runner(moments=Moments(SLOTS), keeps_per_go=9, give_up_after=2, max_steps=2_000)

    def second_only(
        connection: object, slot: str, trace: tuple[int, ...], space: object, **kw: object
    ) -> Kept:
        searches.append(r.ways_sought)
        if r.ways_sought == 2:
            return Kept((still,) * (len(trace) + KEEP_ON), 1, 0.1)
        return Kept(None, TRIES, 0.1)

    monkeypatch.setattr(episode, "keep_life", second_only)
    r.begin()
    until_lost(lab, r, START_LIVES - 1)  # the first search: for nothing
    assert (r.ways_sought, r.ways_found) == (1, 0)
    back = r.times_back
    for _ in range(600):  # the second keeps the life
        assert r.step()
        if r.times_back != back:
            break
    assert (r.ways_sought, r.ways_found) == (2, 1) and lab.game.state.lives == START_LIVES - 1
    until_lost(lab, r, START_LIVES - 2)  # the third: for nothing, the first in a row again
    assert (r.ways_sought, r.ways_found) == (3, 0 + 1)
    until_lost(lab, r, START_LIVES - 3)  # so the fourth is still made
    assert r.ways_sought == 4 and set(searches) == {1, 2, 3, 4}


def test_an_older_moment_is_tried_from_where_the_newest_is_too_late(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    calls: list[dict[str, object]] = []
    still = lab.move()

    def second(
        connection: object, slot: str, trace: tuple[int, ...], space: object, **kw: object
    ) -> Kept:
        calls.append({"slot": slot, "trace": trace, **kw})
        if len(calls) == 1:
            return Kept(None, TRIES, 0.2, furthest=len(trace))
        return Kept((still,) * (len(trace) + KEEP_ON), 3, 0.1, at=5)

    monkeypatch.setattr(episode, "keep_life", second)
    lab.teach()
    # Moments every 10 steps, three kept: at the loss those of steps 10, 20 and 30. The
    # one of step 30 is too near the loss to go back to; 20 is tried from, then 10.
    moments = Moments(SLOTS, every=10, lead=12)
    r = lab.runner(moments=moments, keeps_per_go=1, way_seconds=1.0)
    r.begin()
    with caplog.at_level(logging.INFO, logger=LOG):
        steps(r, DIED_AT)
    assert [len(call["trace"]) for call in calls] == [DIED_AT - 20, DIED_AT - 10]  # type: ignore[arg-type]
    assert calls[0]["slot"] != calls[1]["slot"] and calls[0]["seed"] != calls[1]["seed"]
    assert calls[0]["seconds"] == 1.0 and calls[1]["seconds"] == pytest.approx(0.8)
    assert (r.ways_sought, r.ways_found, r.times_back) == (1, 1, 1)
    assert moments.steps == 10 and lab.game.state.lives == START_LIVES
    said = [rec.getMessage() for rec in caplog.records if "Lost a life" in rec.getMessage()]
    assert said == [
        f"Lost a life at step {DIED_AT}. Went back {DIED_AT - 10} steps and kept the life on "
        f"try {TRIES + 3}, after 0.3 s: other moves from {DIED_AT - 10 - 5} steps before the "
        "life went."
    ]
    asked = lab.agent.asked
    steps(r, DIED_AT - 10 + KEEP_ON)
    assert lab.agent.asked == asked and lab.game.state.lives == START_LIVES
    # That way stood still for longer than ends a go on a dead screen. It was the
    # search's doing and not the game's: the go carries on, and the learner plays.
    assert DIED_AT - 10 + KEEP_ON > episode.DEFAULT_UNSTICK_AFTER
    assert r.step() and lab.agent.asked == asked + 1


def test_the_time_a_search_may_take_is_for_all_its_moments_together(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    calls: list[object] = []

    def slow(connection: object, slot: str, trace: object, space: object, **kw: object) -> Kept:
        calls.append(kw["seconds"])
        return Kept(None, 9, 1.0)

    monkeypatch.setattr(episode, "keep_life", slow)
    lab.teach()
    r = lab.runner(moments=Moments(SLOTS, every=10, lead=12), keeps_per_go=1, way_seconds=1.0)
    r.begin()
    with caplog.at_level(logging.INFO, logger=LOG):
        steps(r, DIED_AT)
    assert calls == [1.0]  # the time was gone before the older moment's turn
    said = [rec.getMessage() for rec in caplog.records if "Lost a life" in rec.getMessage()]
    assert said == [
        f"Lost a life at step {DIED_AT}. Went back up to {DIED_AT - 20} steps and made 9 tries "
        "with other moves in 1.0 s, all the time a search may take: none kept the life."
    ]


def test_moments_are_still_saved_when_the_watch_s_own_searches_are_used_up(lab: Lab) -> None:
    # A go may have searches of both kinds. With none of the watch's left (as after
    # they gave up in a game) and no watch, the moments are what this kind goes back to.
    lab.teach()
    r = lab.runner(moments=Moments(SLOTS), ways_per_go=1, keeps_per_go=1)
    r.begin()
    r._ways_left = 0
    steps(r, DIED_AT)
    assert "back0" in lab.saved and (r.ways_sought, r.ways_found) == (1, 1)
    # And once this kind's are used up too, no more are saved.
    saved = len(lab.saved)
    until_lost(lab, r, START_LIVES - 1)
    assert len(lab.saved) == saved


def test_off_unless_asked_for_and_not_with_a_watch_or_without_a_life_count(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(episode, "keep_life", lambda *a, **k: pytest.fail("searched"))
    # Not asked for: as before T-1099.
    r, _moments = walked_in(lab)
    assert r.ways_sought == 0 and lab.loaded == []
    assert lab.game.state.lives == START_LIVES - 1
    r.finish()
    # With a watch of the screen the searches are the watch's own.
    watch = lab.watch()
    seen = lab.runner(moments=Moments(SLOTS), keeps_per_go=3)
    seen.set_watch(watch)
    seen.begin()
    steps(seen, DIED_AT)
    assert seen.ways_sought == 0 and lab.game.state.lives == START_LIVES - 1
    seen.finish()
    for wrong in (-1, 2.5, True, "3"):
        with pytest.raises(ConfigurationError, match="keeps_per_go"):
            lab.runner(keeps_per_go=wrong)


def test_without_a_life_count_nothing_is_saved_or_gone_back_for(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(episode, "keep_life", lambda *a, **k: pytest.fail("searched"))
    lab.teach(lives=False)
    r = lab.runner(moments=Moments(SLOTS), keeps_per_go=3)
    r.begin()
    steps(r, DIED_AT + 5)
    assert lab.saved == [] and lab.loaded == [] and r.ways_sought == 0


def test_a_link_that_drops_in_a_search_ends_the_go(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    def dropped(*args: object, **kw: object) -> Kept:
        raise EmulatorError("gone")

    monkeypatch.setattr(episode, "keep_life", dropped)
    lab.teach()
    r = lab.runner(moments=Moments(SLOTS), keeps_per_go=1)
    r.begin()
    steps(r, DIED_AT - 1)
    assert not r.step()
    assert r.finish().ended_by == "disconnected"
