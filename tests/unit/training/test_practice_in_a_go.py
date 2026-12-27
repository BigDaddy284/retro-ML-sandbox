"""T-1262: the network that learns from every step chooses the moves of a go."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from retro_ai_lab.core import EmulatorError
from retro_ai_lab.emulator.fake.toy_hopper import DYING_FRAMES, LAYOUT
from retro_ai_lab.learning.policy import Pick
from retro_ai_lab.training import EpisodeRunner, episode
from retro_ai_lab.training.practice import Practice, grey
from retro_ai_lab.training.way_out import CAMERA_QUIET, WAIT, Search, WayOut
from retro_ai_lab.understanding.knowledge import Encoding, Variable, VariableKind
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import Lab, steps
from tests.unit.training.test_last_chance_in_a_go import going

lab = going_back.lab  # the practice game behind the real services (pytest fixture)

SCORE = Variable("s", "ram", LAYOUT.score, encoding=Encoding.U16LE, kind=VariableKind.SCORE)


class Hand:
    """Stands in for the network: plays ``move`` and keeps what it saw."""

    def __init__(self, shape: tuple[int, int], move: int) -> None:
        self.shape, self.move = shape, move
        self.seen: list[np.ndarray] = []
        self.studied: list[Any] = []

    def choose(self, picture: np.ndarray, dice: np.random.Generator) -> Pick:
        self.seen.append(picture[-1].copy())
        return Pick(self.move, -1.0, 0.0)

    def study(self, played: Any, dice: np.random.Generator) -> None:
        self.studied.append(played)


class Told(Practice):
    """Practice that keeps what it was told."""

    def __init__(self, hand: Hand, score: Variable | None = SCORE) -> None:
        super().__init__(hand, seed=0, score=lambda: score)
        self.hand = hand
        self.heard: list[tuple[bool, bool]] = []
        self.others: list[Any] = []  # screens of steps that something else chose

    def choose(self, frame: Any) -> int:
        move = super().choose(frame)
        self.others.pop()  # it was shown this one to choose by
        return move

    def shown(self, frame: Any) -> Any:
        self.others.append(frame)
        return super().shown(frame)

    def told(self, *, rose: bool, lost: bool) -> None:
        self.heard.append((rose, lost))
        super().told(rose=rose, lost=lost)


def screen_now(lab: Lab) -> np.ndarray:
    return grey(lab.connection.call(lambda a: a.capture_frame()))


def a_go(
    lab: Lab, move: int, *, score: Variable | None = SCORE, **kw: Any
) -> tuple[EpisodeRunner, Told]:
    practice = Told(Hand(screen_now(lab).shape, move), score)
    kw.setdefault("ways_per_go", 0)
    kw.setdefault("max_steps", 2000)
    r, _ = going(lab, DYING_FRAMES, practice=practice, **kw)
    r.begin()
    return r, practice


def test_its_moves_are_played_from_the_screen_as_it_is(lab: Lab) -> None:
    right = lab.move("right")
    lab.agent.walk = lab.move()
    r, practice = a_go(lab, right)
    for i in range(8):
        now = screen_now(lab)
        assert r.step()
        assert r.last_action == right
        assert np.array_equal(practice.hand.seen[i], now)
    assert not np.array_equal(practice.hand.seen[0], practice.hand.seen[-1])
    assert len(practice.heard) == 8


def test_the_brain_that_played_before_learns_nothing(lab: Lab) -> None:
    learned: list[Any] = []
    r, _ = a_go(lab, lab.move("right"), on_learned=learned.append)
    lab.agent.learned.clear()
    steps(r, 12)
    r.finish()
    assert learned == []
    assert lab.agent.learned == []
    assert lab.agent.asked == 0


def test_it_is_told_when_the_score_passes_the_best_of_the_go(lab: Lab) -> None:
    worth = {"points": 0}

    class Read(Variable):
        def decode(self, snapshot: Any) -> int:  # the score as the test says
            return worth["points"]

    score = Read("s", "ram", LAYOUT.score, encoding=Encoding.U16LE, kind=VariableKind.SCORE)
    r, practice = a_go(lab, lab.move(), score=score)
    for points in (0, 100, 100, 5000, 40, 200, 5000, 5001):
        worth["points"] = points
        assert r.step()
    assert [rose for rose, _ in practice.heard] == [
        False,
        True,
        False,
        True,
        False,
        False,
        False,
        True,
    ]


def test_a_score_left_from_the_go_before_is_not_its_best(lab: Lab) -> None:
    """An emulator may give the memory from before a restore for a step or two."""
    given = iter([9000, 0, 0, 100, 100])

    class Read(Variable):
        def decode(self, snapshot: Any) -> int:
            return next(given)

    score = Read("s", "ram", LAYOUT.score, encoding=Encoding.U16LE, kind=VariableKind.SCORE)
    r, practice = a_go(lab, lab.move(), score=score)
    r._restored, r._settle_frames = True, r._frames + 2 * r._frames_per_step
    steps(r, 5)
    assert [rose for rose, _ in practice.heard] == [False, False, False, True, False]


def test_without_a_score_that_pays_nothing_is_a_rise(lab: Lab) -> None:
    r, practice = a_go(lab, lab.move("right"), score=None)
    steps(r, 30)
    assert len(practice.heard) == 30
    assert not any(rose for rose, _ in practice.heard)


def test_it_is_told_of_the_life_the_go_counted(lab: Lab) -> None:
    r, practice = a_go(lab, lab.move("right"))
    while not practice.heard or not practice.heard[-1][1]:
        assert r.step()
        assert len(practice.heard) < 1000
    steps(r, 10)  # the life is told once
    assert [lost for _, lost in practice.heard].count(True) == 1
    result = r.finish()
    assert result.setbacks == 1


def test_every_go_begins_anew(lab: Lab) -> None:
    r, practice = a_go(lab, lab.move("right"), max_steps=5)
    while r.step():
        pass
    r.finish()
    assert practice.waiting == 5
    r.begin()
    assert practice._ended == [False] * 4 + [True]
    steps(r, 1)
    assert practice._stack is not None
    assert all(np.array_equal(p, practice._stack[0]) for p in practice._stack)


def test_a_way_found_is_shown_and_not_counted_as_its_own(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(episode.ScreenWatch, "quiet_looks", property(lambda self: CAMERA_QUIET))
    right = lab.move("right")
    monkeypatch.setattr(
        episode, "find_way_out", lambda *a, **kw: Search((right,) * 3, room=True, tries=1)
    )
    r, practice = a_go(lab, lab.move(), way_out=WayOut(lambda: SCORE))
    steps(r, WAIT + 5)
    assert len(practice.heard) == WAIT + 5
    assert len(practice.hand.seen) == practice.waiting == WAIT + 2


def test_a_look_off_the_record_leaves_the_picture_as_it_was(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(episode.ScreenWatch, "quiet_looks", property(lambda self: CAMERA_QUIET))
    right = lab.move("right")
    real = episode.find_way_out

    def looks(*a: Any, **kw: Any) -> Search:
        real(*a, **kw)
        return Search(tries=5)

    monkeypatch.setattr(episode, "find_way_out", looks)
    r, practice = a_go(lab, lab.move(), way_out=WayOut(lambda: SCORE))
    steps(r, WAIT)
    practice.hand.move = right
    now = screen_now(lab)
    assert r.step()
    assert np.array_equal(practice.hand.seen[-1], now)


def test_no_lesson_is_asked_while_it_practises(lab: Lab) -> None:
    class Never:
        def __getattr__(self, name: str) -> Any:
            if name in ("begin_go", "let_go"):
                return lambda *a: None
            if name in ("move", "shown"):
                return None
            raise AssertionError(f"a lesson was asked for: {name}")

    r, practice = a_go(lab, lab.move("right"))
    r._taught = Never()  # type: ignore[assignment]
    steps(r, 10)
    assert len(practice.hand.seen) == 10


def test_without_a_picture_the_brain_chooses(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    lab.agent.walk = lab.move("right")
    r, practice = a_go(lab, lab.move())
    real = lab.adapter.step

    def none() -> None:
        raise EmulatorError("no picture")

    monkeypatch.setattr(lab.adapter, "step", lambda *a, **kw: replace(real(*a, **kw), frame=None))
    monkeypatch.setattr(lab.adapter, "capture_frame", none)
    steps(r, 5)
    assert r.last_action == lab.agent.walk
    assert practice.hand.seen == [] and practice.heard == []


def test_a_picture_of_another_size_leaves_the_choice_to_the_brain(
    lab: Lab, caplog: pytest.LogCaptureFixture
) -> None:
    lab.agent.walk = lab.move("right")
    practice = Told(Hand((33, 33), lab.move()))
    r, _ = going(lab, DYING_FRAMES, practice=practice, ways_per_go=0, max_steps=2000)
    r.begin()
    steps(r, 5)
    assert r.last_action == lab.agent.walk
    assert practice.heard == []
    assert sum("33 by 33" in m for m in caplog.messages) == 1  # said once


def test_a_go_without_practice_asks_for_no_more_pictures(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[bool] = []
    real = lab.adapter.step

    def step(*a: Any, **kw: Any) -> Any:
        asked.append(bool(kw.get("screenshot")))
        return real(*a, **kw)

    monkeypatch.setattr(lab.adapter, "step", step)
    lab.agent.walk = lab.move("right")
    r, _ = going(lab, DYING_FRAMES, ways_per_go=0, max_steps=2000)
    r.begin()
    asked.clear()
    steps(r, 8)
    assert asked == [True, False] * 4


def test_the_picture_comes_with_the_step_and_is_not_asked_for_again(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    r, _ = a_go(lab, lab.move("right"))
    asked: list[int] = []
    real = lab.adapter.capture_frame

    def capture() -> Any:
        asked.append(1)
        return real()

    monkeypatch.setattr(lab.adapter, "capture_frame", capture)
    steps(r, 9)
    assert len(asked) == 1  # the go's first step alone


def test_the_next_go_begins_from_its_own_screen_and_score(lab: Lab) -> None:
    worth = {"points": 0}

    class Read(Variable):
        def decode(self, snapshot: Any) -> int:
            return worth["points"]

    score = Read("s", "ram", LAYOUT.score, encoding=Encoding.U16LE, kind=VariableKind.SCORE)
    r, practice = a_go(lab, lab.move("right"), score=score, max_steps=12)
    lab.agent.walk = lab.move("right")
    for worth["points"] in (0, 500):
        assert r.step()
    r.step()
    while r.running and r.step():
        pass
    r.finish()
    worth["points"] = 0
    last = screen_now(lab)
    lab.game.reset()  # the next go begins somewhere else
    r.begin()
    first = screen_now(lab)
    assert not np.array_equal(first, last)
    before = len(practice.heard)
    for worth["points"] in (0, 100):
        assert r.step()
    assert np.array_equal(practice.hand.seen[before], first)
    assert [rose for rose, _ in practice.heard[before:]] == [False, True]


def test_a_go_after_one_without_pictures_practises_again(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    r, practice = a_go(lab, lab.move("right"), max_steps=6)
    r._practises = False  # it was given up in this go
    while r.step():
        pass
    r.finish()
    assert practice.heard == []
    r.begin()
    steps(r, 3)
    assert len(practice.heard) == 3


def test_put_back_to_a_moment_it_sees_that_moment(lab: Lab) -> None:
    r, practice = a_go(lab, lab.move("right"))
    steps(r, 40)
    assert r.moments is not None
    r.go_back(r.moments.kept[0])
    now = screen_now(lab)
    steps(r, 1)
    assert np.array_equal(practice.hand.seen[-1], now)
    assert not np.array_equal(practice.hand.seen[-1], practice.hand.seen[-2])


def test_a_wake_press_is_shown_and_not_counted_as_its_own(lab: Lab) -> None:
    r, practice = a_go(lab, lab.move(), unstick_after=5, unstick_buttons=("start",))
    while not r.unsticks:
        assert r.step()
        assert len(practice.heard) < 60
    shown = len(practice.heard)
    assert practice.waiting == len(practice.hand.seen) == shown - 1
    pictures = practice._stack
    assert pictures is not None and np.array_equal(pictures[-1], pictures[0])
    practice.others.clear()
    while r.unsticks < 2:
        assert r.step()
        assert len(practice.heard) < 120
    assert len(practice.others) == 1
