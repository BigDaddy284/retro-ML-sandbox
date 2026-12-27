"""T-1265: most steps of practice do only what practice needs."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from retro_ai_lab.core import ConfigurationError, EmulatorError, Frame
from retro_ai_lab.emulator.fake.toy_hopper import DYING_FRAMES, LAYOUT
from retro_ai_lab.training import EpisodeRunner, episode, service
from retro_ai_lab.training.episode import WHOLE_EVERY
from retro_ai_lab.training.practice import QUIET_OVER, Practice, grey
from retro_ai_lab.training.service import WHOLE_GO_EVERY, WHOLE_GOES
from retro_ai_lab.training.way_out import WAIT, Search, WayOut
from tests.unit.training import test_going_back as going_back
from tests.unit.training import test_going_back_in_training as in_training
from tests.unit.training.test_going_back import Lab, steps
from tests.unit.training.test_last_chance_in_a_go import going
from tests.unit.training.test_lessons_in_training import a_go as one_go
from tests.unit.training.test_practice_in_a_go import SCORE, Hand, Told, screen_now
from tests.unit.training.test_practice_in_training import practising

lab = going_back.lab  # the practice game behind the real services (pytest fixture)
training_lab = in_training.lab  # ... and behind the app's training


def a_go(lab: Lab, move: int, *, light: bool = True, **kw: Any) -> tuple[EpisodeRunner, Told]:
    practice = Told(Hand(screen_now(lab).shape, move))
    kw.setdefault("ways_per_go", 0)
    kw.setdefault("max_steps", 2000)
    r, _ = going(lab, DYING_FRAMES, **kw)
    r.set_practice(practice, light=light)
    r.begin()
    return r, practice


def looked(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The frame of each look at the whole memory from here on."""
    out: list[int] = []
    observe = lab.observation.observe

    def watching(**kw: Any) -> Any:
        out.append(lab.observation.frame)
        return observe(**kw)

    monkeypatch.setattr(lab.observation, "observe", watching)
    return out


def test_the_app_s_shares() -> None:
    assert (WHOLE_EVERY, WHOLE_GOES, WHOLE_GO_EVERY, QUIET_OVER) == (8, 5, 20, 60)


def test_one_step_in_eight_looks_at_the_whole_memory(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    r, practice = a_go(lab, lab.move())
    looks, began = looked(lab, monkeypatch), lab.observation.frame
    steps(r, 24)
    each = r._frames_per_step
    assert [f - began for f in looks] == [each, 9 * each, 17 * each]
    assert lab.observation.frame - began == 24 * each  # none of them is lost count of
    assert (r.steps, r._frames, r._played_frames) == (24, 24 * each, 24 * each)
    assert len(practice.heard) == len(practice.hand.seen) == 24


def test_it_plays_as_a_whole_go_does(lab: Lab) -> None:
    """The same moves from the same start: the same pictures, rises, losses and end."""
    told = []
    lab.connection.call(lambda a: a.save_state("again"))
    for light in (True, False):
        lab.connection.call(lambda a: a.load_state("again"))
        lab.observation.expect_jump()
        r, practice = a_go(lab, lab.move("right"), light=light, max_steps=150)
        while r.step():
            pass
        result = r.finish()
        told.append(
            (
                practice.heard,
                [p.tobytes() for p in practice.hand.seen],
                (result.steps, result.frames, result.setbacks, result.ended_by),
            )
        )
    assert told[0] == told[1]
    assert any(lost for _, lost in told[0][0])


def test_a_life_is_counted_on_the_step_it_went(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    r, practice = a_go(lab, lab.move("right"))
    looks = looked(lab, monkeypatch)
    while not (practice.heard and practice.heard[-1][1]):
        before = len(looks)
        assert r.step() and len(practice.heard) < 1000
    assert (r.steps - 1) % WHOLE_EVERY != 0  # a light step had it, made whole
    assert len(looks) == before + 1 and r._setbacks == 1


def test_no_moment_is_kept_over_a_light_step(lab: Lab) -> None:
    r, _ = a_go(lab, lab.move())
    steps(r, 1)
    assert r.moments is not None and len(r.moments.kept) == 1
    steps(r, 1)
    assert len(r.moments.kept) == 0  # nothing could play it again up to here


def test_a_score_that_goes_back_is_looked_at(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    r, practice = a_go(lab, lab.move())
    lab.game._set_u16(LAYOUT.score, 700)
    steps(r, 2)
    looks = looked(lab, monkeypatch)
    lab.game._set_u16(LAYOUT.score, 900)
    steps(r, 1)
    assert looks == [] and practice.heard[-1] == (True, False)
    lab.game._set_u16(LAYOUT.score, 800)
    steps(r, 1)
    assert len(looks) == 1 and practice.heard[-1] == (False, False)


def test_a_light_go_follows_nothing_and_asks_nothing_about_buttons(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []
    for name in ("_ask_idle", "_ask_held", "_ask_diagonals", "_ask_fire", "_ask_where"):
        monkeypatch.setattr(EpisodeRunner, name, lambda self, name=name: asked.append(name) or True)
    counts = []
    for light in (True, False):
        asked.clear()
        r, _ = a_go(lab, lab.move(), light=light)
        assert r._watch is not None
        before = r._watch.looks
        steps(r, 80)
        counts.append((r._watch.looks - before, len(asked)))
        r.finish(ended_by="stopped")
    assert counts[0] == (0, 0)
    assert counts[1][0] == 40 and counts[1][1] > 0


def test_the_last_step_of_a_go_is_whole(lab: Lab) -> None:
    r, practice = a_go(lab, lab.move(), max_steps=13)
    while r.step():
        pass
    result = r.finish()
    assert (result.steps, result.ended_by, len(practice.heard)) == (13, "max_steps", 13)


def test_a_dead_screen_is_known_after_as_many_steps(lab: Lab) -> None:
    r, _ = a_go(lab, lab.move(), unstick_after=30)
    while r.step():
        assert r.steps < 60
    assert r.finish().ended_by == "stuck"
    assert 30 <= r.steps <= 30 + WHOLE_EVERY


def test_without_a_picture_the_go_is_played_on_whole(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab.agent.walk = lab.move("right")
    r, practice = a_go(lab, lab.move())
    steps(r, 3)
    real = lab.adapter.step

    def none() -> None:
        raise EmulatorError("no picture")

    monkeypatch.setattr(lab.adapter, "step", lambda *a, **kw: replace(real(*a, **kw), frame=None))
    monkeypatch.setattr(lab.adapter, "capture_frame", none)
    steps(r, 1)
    looks = looked(lab, monkeypatch)
    steps(r, 5)
    assert len(practice.heard) == 4 and len(looks) == 5
    assert r.last_action == lab.agent.walk


def test_a_link_that_drops_ends_the_go(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    r, _ = a_go(lab, lab.move())
    steps(r, 2)

    def gone(*a: Any, **kw: Any) -> None:
        raise EmulatorError("gone")

    monkeypatch.setattr(lab.adapter, "step", gone)
    assert not r.step()
    assert r.finish().ended_by == "disconnected"


def test_light_is_true_or_false(lab: Lab) -> None:
    r, _ = going(lab, DYING_FRAMES)
    with pytest.raises(ConfigurationError, match="light must be"):
        r.set_practice(None, light=1)  # type: ignore[arg-type]


# ---------------------------------------------------------------- the quiet picture


def showing(practice: Practice, shades: list[np.ndarray]) -> None:
    for cells in shades:
        frame = Frame(cells.shape[1], cells.shape[0], 1, cells.astype(np.uint8).tobytes())
        practice.shown(frame)
        practice.told(rose=False, lost=False)


def room(moving: bool = True, count: int = QUIET_OVER + 1) -> list[np.ndarray]:
    out = []
    for i in range(count):
        cells = np.full((40, 40), 100)
        cells[10, (i if moving else 0) % 40] = 200
        out.append(cells)
    return out


def test_a_room_something_moves_in_is_quiet_and_a_dead_screen_is_not() -> None:
    def judged(shades: list[np.ndarray]) -> bool:
        practice = Practice(Hand((40, 40), 0))
        practice.begin_go()
        showing(practice, shades)
        return practice.quiet

    assert judged(room())
    assert not judged(room(count=QUIET_OVER))  # not for long enough yet
    assert not judged(room(moving=False))
    half = [c for c in room(count=QUIET_OVER // 2 + 1)]
    assert judged([half[0]] * (QUIET_OVER // 2) + half)
    assert not judged([half[0]] * (QUIET_OVER // 2 + 1) + half[:-1])
    cut = room()
    cut[30] = np.full((40, 40), 0)
    assert not judged(cut)
    faint = [c + (i % 2) * 8 for i, c in enumerate(room())]  # a flicker is no other picture
    assert judged(faint)
    practice = Practice(Hand((40, 40), 0))
    showing(practice, room())
    practice.begin_go()
    assert not practice.quiet  # each go looks anew


def test_the_way_out_is_looked_for_by_what_practice_sees(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    right = lab.move("right")
    searches: list[int] = []

    def search(*a: Any, **kw: Any) -> Search:
        searches.append(1)
        return Search((right,) * 3, room=True, tries=1)

    monkeypatch.setattr(episode, "find_way_out", search)
    for quiet, light in ((True, True), (False, True), (True, False)):
        searches.clear()
        monkeypatch.setattr(Practice, "quiet", property(lambda self, q=quiet: q))
        r, practice = a_go(lab, lab.move(), light=light, way_out=WayOut(lambda: SCORE))
        r._watch = None  # it needs nothing followed on the screen
        played = []
        for _ in range(WAIT + WHOLE_EVERY + 3):
            assert r.step()
            played.append(r.last_action)
        assert len(searches) == quiet
        first = next((i for i, move in enumerate(played) if move == right), 0)
        assert played[first : first + 4] == ([right] * 3 + [lab.move()] if quiet else played[:4])
        assert (practice.waiting < len(practice.heard)) == quiet
        r.finish(ended_by="stopped")


def test_a_rise_on_a_light_step_puts_the_search_off(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    searched: list[int] = []

    def search(*a: Any, **kw: Any) -> Search:
        searched.append(r.steps)
        return Search(tries=1)

    monkeypatch.setattr(episode, "find_way_out", search)
    monkeypatch.setattr(Practice, "quiet", property(lambda self: True))
    r, _ = a_go(lab, lab.move(), way_out=WayOut(lambda: SCORE))
    steps(r, 42)
    lab.game._set_u16(LAYOUT.score, 300)
    steps(r, 90)
    assert len(searched) == 1 and 43 + WAIT <= searched[0] < 43 + WAIT + WHOLE_EVERY


def test_what_a_whole_step_saw_is_not_looked_at_again(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    r, _ = a_go(lab, lab.move())
    lab.game._set_u16(LAYOUT.score, 900)
    steps(r, WHOLE_EVERY)
    lab.game._set_u16(LAYOUT.score, 0)
    looks = looked(lab, monkeypatch)
    steps(r, WHOLE_EVERY)
    assert len(looks) == 1  # the whole step that saw it go back, and none after


def test_steps_are_whole_while_the_game_settles_after_a_restore(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    r, _ = a_go(lab, lab.move())
    r._restored, r._settle_frames = True, 5 * r._frames_per_step
    looks = looked(lab, monkeypatch)
    steps(r, 8)
    assert len(looks) == 6  # the last of them ends as the settling does


# ---------------------------------------------------------------- the app's training


def test_the_first_goes_and_one_in_twenty_are_whole(
    training_lab: in_training.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(service, "WHOLE_GOES", 2)
    monkeypatch.setattr(service, "WHOLE_GO_EVERY", 4)
    t = practising(training_lab, monkeypatch, max_steps=12)
    light = []
    for _ in range(9):
        one_go(t)
        assert t._runner is not None
        light.append(t._runner._light_goes)
    assert light == [False, False, True, False, True, True, True, False, True]
    assert [r.result.steps for r in t.history] == [12] * 9
    t.stop()
    training_lab.connection.disconnect()
    training_lab.connect()
    assert t._practised == 0


def test_grey_is_what_it_judges_by() -> None:
    cells = np.arange(1600).reshape(40, 40) % 256
    frame = Frame(40, 40, 1, cells.astype(np.uint8).tobytes())
    assert np.array_equal(grey(frame), cells)
