"""T-1246: when a lesson is due in a go, and when what lessons taught chooses."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from retro_ai_lab.core import Button, ConfigurationError
from retro_ai_lab.learning.actions import ActionSpace
from retro_ai_lab.learning.places import Places, Thing
from retro_ai_lab.learning.pupil import Pupil
from retro_ai_lab.training import taught as taught_module
from retro_ai_lab.training.lessons import MOVES_A_LESSON
from retro_ai_lab.training.taught import KEEP, LATER_EVERY, LESSON_EVERY, PLENTY, Taught
from retro_ai_lab.training.vision import ScreenWatch
from retro_ai_lab.understanding.knowledge import Variable, VariableKind
from tests.unit.training.test_vision import HERO, screen
from tests.unit.training.test_vision_what_cost_a_life import a_watch

SCORE = Variable("score", "ram", 11, kind=VariableKind.SCORE)


class Seen:
    """Stands in for the go's watch."""

    def __init__(self) -> None:
        self.me: tuple[int, int, int, int] | None = (100, 100, 10, 10)
        self.screen_width: int | None = 256
        self.around: tuple[Thing, ...] = ()

    def things(self) -> tuple[Thing, ...]:
        return self.around


def controls(*names: str) -> ActionSpace:
    return ActionSpace.from_buttons([Button(n, n) for n in names or ("left", "right")])


def sure(p: Pupil, move: int = 1) -> Pupil:
    """A learner that is trusted and always takes ``move``."""
    p._trusted = True
    p.choose = lambda row: move  # type: ignore[method-assign]
    return p


def a_taught(p: Pupil | None = None, **kw: Any) -> Taught:
    kw.setdefault("seed", 1)
    return Taught(p or Pupil(controls(), seed=1), kw.pop("score", lambda: SCORE), **kw)


def test_a_choice_is_due_every_fourth_step_after_a_look() -> None:
    t = a_taught()
    assert KEEP == 4
    assert [s for s in range(12) if t.is_due(s)] == [1, 5, 9]


def test_a_lesson_is_due_at_every_second_choice() -> None:
    t, seen = a_taught(), Seen()
    assert LESSON_EVERY == 2
    due = [t.look(step, seen) for step in range(1, 29, 4)]  # type: ignore[arg-type]
    assert due == [False, True] * 3 + [False]
    t.begin_go()  # each go counts from its start
    assert [t.look(step, seen) for step in (1, 5)] == [False, True]  # type: ignore[arg-type]


def test_with_plenty_of_lessons_they_come_less_often(monkeypatch: pytest.MonkeyPatch) -> None:
    assert (LATER_EVERY, PLENTY) == (8, 3000)
    monkeypatch.setattr(taught_module, "PLENTY", 1)
    p = Pupil(controls(), seed=1)
    p.told(np.zeros(p.inputs), {0: 1.0, 1: 0.0}, 0)
    p.study()
    t, seen = a_taught(p), Seen()
    due = [t.look(step, seen) for step in range(1, 65, 4)]  # type: ignore[arg-type]
    assert due == ([False] * 7 + [True]) * 2


def test_where_no_score_pays_there_is_no_lesson_and_the_brain_chooses() -> None:
    pays: list[Variable | None] = [None]
    t, seen = a_taught(sure(Pupil(controls())), score=lambda: pays[0]), Seen()
    for step in (1, 5, 9, 13):
        assert not t.look(step, seen)  # type: ignore[arg-type]
        t.choose()
        assert t.move is None
    pays[0] = SCORE
    assert [t.look(step, seen) for step in (17, 21)] == [False, True]  # type: ignore[arg-type]
    t.choose()
    assert t.move == 1


@pytest.mark.parametrize("missing", ["me", "screen_width"])
def test_before_the_player_was_seen_there_is_nothing_to_go_by(missing: str) -> None:
    t, seen = a_taught(sure(Pupil(controls()))), Seen()
    setattr(seen, missing, None)
    for step in (1, 5, 9):
        assert not t.look(step, seen)  # type: ignore[arg-type]
        t.choose()
        assert t.move is None


def test_only_a_trusted_learner_chooses_and_its_move_is_held() -> None:
    p = Pupil(controls(), seed=1)
    t, seen = a_taught(p), Seen()
    t.look(1, seen)  # type: ignore[arg-type]
    t.choose()
    assert t.move is None
    sure(p, 2)
    assert t.move is None  # not before the next look
    t.look(5, seen)  # type: ignore[arg-type]
    t.choose()
    assert t.move == 2
    t.let_go()
    assert t.move is None
    # A look at which nothing is to be gone by ends it as well.
    t.choose()
    seen.screen_width = None
    t.look(9, seen)  # type: ignore[arg-type]
    assert t.move is None


def test_it_sees_what_the_watch_sees() -> None:
    told: list[tuple[np.ndarray, dict[int, float], int]] = []
    p = Pupil(controls())
    p.told = lambda row, worth, brain: told.append((row, dict(worth), brain))  # type: ignore
    t, seen = a_taught(p), Seen()
    expected = Places()
    for step, x in ((1, 140.0), (5, 132.0)):
        seen.around = (Thing(7, x, 90.0, 12, 12),)
        t.look(step, seen)  # type: ignore[arg-type]
        row = expected.row(step, seen.me, seen.around, 256)
    t.told({0: 1.0, 1: 2.0}, 1)
    assert row is not None and np.array_equal(told[0][0], row)
    assert told[0][1:] == ({0: 1.0, 1: 2.0}, 1) and t.lessons == 1
    # After the game was put back no speed is told from before.
    t.put_back()
    assert t.move is None
    seen.around = (Thing(7, 124.0, 90.0, 12, 12),)
    t.look(9, seen)  # type: ignore[arg-type]
    t.told({0: 1.0, 1: 2.0}, 1)
    assert np.array_equal(told[1][0], Places().row(9, seen.me, seen.around, 256))  # type: ignore
    t.begin_go()
    assert t.lessons == 0


def test_a_lesson_tries_the_brain_s_own_move_too() -> None:
    few = a_taught()
    assert few.to_try(2) == (0, 1, 2)
    space = controls("up", "down", "left", "right", "a", "b", "c")
    many = a_taught(Pupil(space, inputs=4))
    drawn = [many.to_try(3) for _ in range(40)]
    assert len(space) > MOVES_A_LESSON
    assert all(3 in d and len(d) == len(set(d)) == MOVES_A_LESSON for d in drawn)
    assert len(set(drawn)) > 30


def test_it_learns_when_the_go_is_over() -> None:
    p = Pupil(controls(), seed=1)
    t, seen = a_taught(p), Seen()
    t.look(1, seen)  # type: ignore[arg-type]
    t.told({0: 1.0, 1: 0.0}, 0)
    assert p.lessons == 0
    t.end_go()
    assert p.lessons == 1


def test_in_a_race_it_plays_and_learns_nothing() -> None:
    p = sure(Pupil(controls(), seed=1))
    p.study = lambda: pytest.fail("a race is no lesson")  # type: ignore[method-assign]
    t, seen = a_taught(p, learns=False), Seen()
    for step in range(1, 40, 4):
        assert not t.look(step, seen)  # type: ignore[arg-type]
        t.choose()
        assert t.move == 1
    t.end_go()


def test_what_it_is_made_of() -> None:
    with pytest.raises(ConfigurationError, match="Pupil"):
        Taught("pupil", lambda: None)  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError, match="score"):
        Taught(Pupil(controls()), SCORE)  # type: ignore[arg-type]


def test_the_watch_says_how_wide_the_screen_is() -> None:
    watch = a_watch()
    assert isinstance(watch, ScreenWatch) and watch.screen_width is None
    frame = screen([(40, 100, HERO)])
    watch.look(frame)
    assert watch.screen_width == frame.width
