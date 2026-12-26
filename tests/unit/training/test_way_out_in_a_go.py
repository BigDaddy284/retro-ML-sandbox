"""T-1251: where nothing pays any more a go looks for the way out, and takes it."""

from __future__ import annotations

import itertools
import logging
from typing import Any

import pytest

from retro_ai_lab.core import ConfigurationError, EmulatorError
from retro_ai_lab.emulator.fake.toy_hopper import DYING_FRAMES, LAYOUT
from retro_ai_lab.training import EpisodeRunner, episode
from retro_ai_lab.training.before_play import BeforePlay
from retro_ai_lab.training.dead_screens import DeadScreens
from retro_ai_lab.training.episode import NOW_SLOT
from retro_ai_lab.training.vision import ScreenWatch
from retro_ai_lab.training.way_out import CAMERA_QUIET, WAIT, Search, WayOut, find_way_out
from retro_ai_lab.understanding.knowledge import Encoding, Variable, VariableKind
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import FRAMES, Lab, steps
from tests.unit.training.test_last_chance_in_a_go import going

lab = going_back.lab  # the practice game behind the real services (pytest fixture)

SCORE = Variable("s", "ram", LAYOUT.score, encoding=Encoding.U16LE, kind=VariableKind.SCORE)


class Looks:
    """Stands in for the search: notes what each was given and finds ``found``."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, found: Search | None = None) -> None:
        self.asked: list[dict[str, Any]] = []
        self.found = found if found is not None else Search(tries=56, seconds=9.0)
        monkeypatch.setattr(episode, "find_way_out", self)

    def __call__(self, connection: Any, slot: str, space: Any, **kw: Any) -> Search:
        self.asked.append({"slot": slot, "space": space, **kw})
        return self.found


@pytest.fixture(autouse=True)
def stands_still(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ScreenWatch, "quiet_looks", property(lambda self: CAMERA_QUIET))


def a_go(
    lab: Lab, *, score: Variable | None = SCORE, still: bool = True, **kw: Any
) -> tuple[EpisodeRunner, WayOut]:
    """A go of the practice game, begun, in which the AI stands about."""
    way = WayOut(lambda: score)
    kw.setdefault("ways_per_go", 0)
    kw.setdefault("max_steps", 2000)
    r, _ = going(lab, DYING_FRAMES, way_out=way, **kw)
    if still:
        lab.agent.walk = lab.move()
    r.begin()
    lab.saved.clear()
    lab.loaded.clear()
    return r, way


def test_a_search_is_asked_and_the_go_put_back(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    looks = Looks(monkeypatch)
    r, way = a_go(lab)
    steps(r, WAIT)
    assert looks.asked == []
    assert r.step()
    (got,) = looks.asked
    assert got["slot"] == NOW_SLOT and got["space"] is lab.space
    assert got["frames_per_step"] == FRAMES and got["first"] is None
    assert got["score"] is SCORE and [v.name for v in got["lives"]] == ["Lives"]
    assert lab.saved.count(NOW_SLOT) == 1 and lab.loaded == [NOW_SLOT]
    assert r.last_action == lab.agent.walk and way.wait == 2 * WAIT


def test_a_search_for_nothing_leaves_the_go_as_it_was(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab.agent.walk = lab.move()
    for _ in range(2):  # the lab's first go is paid otherwise than those after it
        plain, _ = going(lab, DYING_FRAMES, ways_per_go=0, max_steps=2000)
        plain.begin()
        steps(plain, WAIT + 20)
        was, memory = plain.finish(), lab.game.snapshot()
    asked: list[Search] = []

    def real(*a: Any, **kw: Any) -> Search:
        asked.append(find_way_out(*a, **kw))
        return Search(tries=asked[0].tries)

    monkeypatch.setattr(episode, "find_way_out", real)
    r, _ = a_go(lab)
    steps(r, WAIT + 20)
    assert len(asked) == 1 and (asked[0].tries or asked[0].restless)
    result = r.finish()
    assert lab.game.snapshot() == memory
    assert (result.steps, result.frames, result.reward) == (was.steps, was.frames, was.reward)


def test_the_way_found_is_played(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    right, jump = lab.move("right"), lab.move("a")
    looks = Looks(monkeypatch, Search((right,) * 3 + (jump,) * 2, room=True, tries=4, seconds=2.0))
    r, way = a_go(lab)
    steps(r, WAIT)
    played = []
    with caplog.at_level(logging.INFO, "retro_ai_lab.training.episode"):
        for _ in range(6):
            assert r.step()
            played.append(r.last_action)
    assert played == [right] * 3 + [jump] * 2 + [lab.agent.walk]
    assert len(looks.asked) == 1 and way.first == right
    (said,) = [m for m in caplog.messages if "another screen" in m]
    assert "right for 3 steps and then a for 2 steps" in said


def test_the_way_is_played_to_its_end_past_the_go_s_own_time(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    right = lab.move("right")
    Looks(monkeypatch, Search((right,) * 10, room=True, tries=1))
    r, _ = a_go(lab, max_steps=WAIT + 4)
    played = 0
    while r.step():
        played += 1
    assert played + 1 == WAIT + 10
    assert r.finish().ended_by == "max_steps"


def test_what_makes_the_score_rise_is_played_and_said(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    right = lab.move("right")
    Looks(monkeypatch, Search((right,), pays=True, tries=1))
    r, _ = a_go(lab)
    steps(r, WAIT)
    with caplog.at_level(logging.INFO, "retro_ai_lab.training.episode"):
        assert r.step()
    assert r.last_action == right
    assert any("right for 1 step makes the score rise" in m for m in caplog.messages)


def test_another_room_counts_as_something_gained(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    """A go is ended for nothing gained: getting out of the room is a gain."""
    still = lab.move()
    found = Search((still,) * 2, room=True, tries=1)
    pays = Search((still,) * 2, pays=True, tries=1)  # which pays by itself, or is none
    for search, lasts in ((found, True), (pays, False), (Search(tries=1), False)):
        Looks(monkeypatch, search)
        r, _ = a_go(lab, gain_within=WAIT + 10)
        r._paid_at = 0
        monkeypatch.setattr(r._signals, "take", lambda: (0.0, 0))
        played = 0
        while played < WAIT + 30 and r.step():
            played += 1
        assert (played == WAIT + 30) is lasts


@pytest.mark.parametrize("why", ["scrolls", "no score", "no lives", "a way is played", "no watch"])
def test_when_there_is_no_search(lab: Lab, monkeypatch: pytest.MonkeyPatch, why: str) -> None:
    looks = Looks(monkeypatch)
    r, _ = a_go(lab, score=None if why == "no score" else SCORE)
    if why == "scrolls":
        monkeypatch.setattr(ScreenWatch, "quiet_looks", property(lambda self: CAMERA_QUIET - 1))
    if why == "no lives":
        nothing_read = property(lambda self: frozenset({"nothing the AI reads"}))
        monkeypatch.setattr(episode.EpisodeSignals, "watched", nothing_read)
    if why == "a way is played":
        r._forced.extend([lab.move()] * 200)
    if why == "no watch":
        r.set_watch(None)
    steps(r, WAIT + 5)
    assert looks.asked == [] and NOW_SLOT not in lab.loaded


def test_it_is_told_what_the_go_knows(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    looks = Looks(monkeypatch)
    r, way = a_go(lab, way_seconds=7.0)
    screens = BeforePlay()
    r.set_before_play(screens)
    way.told(Search((lab.move("left"),), room=True), 0)
    steps(r, WAIT + 1)
    (got,) = looks.asked
    assert got["seconds"] == 7.0 and got["first"] == lab.move("left")
    assert got["known"] == screens.shows


@pytest.mark.parametrize("sign", ["_said_dead", "_dead_met"])
def test_a_dead_screen_is_not_searched(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, sign: str
) -> None:
    looks = Looks(monkeypatch)
    r, _ = a_go(lab)
    for _ in range(WAIT + 5):
        setattr(r, sign, True)
        assert r.step()
    assert looks.asked == []


@pytest.mark.parametrize("sign", ["_said_dead", "_dead_met"])
def test_a_screen_the_ai_walks_about_on_is_dead_no_more(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, sign: str
) -> None:
    """T-1252: on Boss's PC the map after the last kill was a dead screen, and the
    emptied room after it was taken for one to the end of the go."""
    looks = Looks(monkeypatch)
    r, _ = a_go(lab, dead_screens=DeadScreens())
    steps(r, 5)
    r._meets_dead_screen(**{sign[1:]: True})
    assert getattr(r, sign)
    steps(r, WAIT)
    assert looks.asked == []  # it has stood about
    lab.agent.walk = lab.move("right")
    steps(r, 20)
    assert len(looks.asked) == 1


def test_a_box_that_trembles_is_no_walk(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    looks = Looks(monkeypatch)
    r, _ = a_go(lab)
    steps(r, 5)
    r._meets_dead_screen(said_dead=True)
    boxes = itertools.cycle([(97 + i, 97, 8, 8) for i in range(6)])
    monkeypatch.setattr(ScreenWatch, "me", property(lambda self: next(boxes)))
    steps(r, WAIT + 5)
    assert looks.asked == []


def test_walking_before_the_screen_went_dead_does_not_count(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    looks = Looks(monkeypatch)
    r, _ = a_go(lab, still=False)
    steps(r, 20)
    r._meets_dead_screen(said_dead=True)
    lab.agent.walk = lab.move()
    steps(r, WAIT + 10)
    assert looks.asked == []


def test_each_go_counts_from_its_own_beginning(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    looks = Looks(monkeypatch)
    r, _ = a_go(lab)
    steps(r, 30)
    lab.game._ram[LAYOUT.score] = 9
    steps(r, 20)
    r.finish()
    r.begin()
    lab.game._ram[LAYOUT.score] = 0
    steps(r, 10)
    lab.game._ram[LAYOUT.score] = 1  # less than the go before had: a rise in this one
    steps(r, WAIT)
    assert looks.asked == []
    steps(r, 2)
    assert len(looks.asked) == 1


def test_a_rise_of_the_score_puts_it_off(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    looks = Looks(monkeypatch)
    r, _ = a_go(lab)
    steps(r, 30)
    lab.game._ram[LAYOUT.score] += 1
    steps(r, WAIT)
    assert looks.asked == []
    steps(r, 2)
    assert len(looks.asked) == 1


def test_a_link_that_drops_in_a_search_ends_the_go(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    def gone(*a: object, **kw: object) -> Search:
        raise EmulatorError("the link dropped")

    monkeypatch.setattr(episode, "find_way_out", gone)
    r, _ = a_go(lab)
    steps(r, WAIT)
    assert not r.step()
    assert r.finish().ended_by == "disconnected"


def test_it_is_searched_at_full_speed(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    speeds: list[str] = []

    class Fast:
        def __enter__(self) -> None:
            speeds.append("fast")

        def __exit__(self, *a: object) -> None:
            speeds.append("as before")

    def noted(*a: object, **kw: object) -> Search:
        speeds.append("search")
        return Search(tries=1)

    monkeypatch.setattr(episode, "find_way_out", noted)
    r, _ = a_go(lab, flat_out=Fast)
    steps(r, WAIT + 1)
    assert speeds == ["fast", "search", "as before"]


def test_it_must_be_a_way_out(lab: Lab) -> None:
    with pytest.raises(ConfigurationError, match="way_out"):
        going(lab, DYING_FRAMES, way_out="yes")
