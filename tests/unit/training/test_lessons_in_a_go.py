"""T-1246: a go asks for lessons as it is played, and plays what they taught."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from retro_ai_lab.core import ConfigurationError, EmulatorError
from retro_ai_lab.emulator.fake.toy_hopper import DYING_FRAMES, LAYOUT
from retro_ai_lab.learning.pupil import Pupil
from retro_ai_lab.training import EpisodeRunner, episode
from retro_ai_lab.training.episode import NOW_SLOT, EpisodeResult
from retro_ai_lab.training.lessons import lesson
from retro_ai_lab.training.taught import Taught
from retro_ai_lab.understanding.knowledge import Encoding, Variable, VariableKind
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import FRAMES, Lab, steps
from tests.unit.training.test_last_chance_in_a_go import going
from tests.unit.training.test_taught import sure

lab = going_back.lab  # the practice game behind the real services (pytest fixture)

SCORE = Variable("s", "ram", LAYOUT.score, encoding=Encoding.U16LE, kind=VariableKind.SCORE)


def a_go(
    lab: Lab, *, score: Variable | None = SCORE, trusted: int | None = None, **kw: Any
) -> tuple[EpisodeRunner, Taught]:
    """A go of the practice game, begun, with a learner of lessons that is trusted to
    make the move ``trusted``."""
    pupil = Pupil(lab.space, seed=1)
    if trusted is not None:
        sure(pupil, trusted)
    taught = Taught(pupil, lambda: score, seed=1)
    kw.setdefault("ways_per_go", 0)
    r, _ = going(lab, DYING_FRAMES, taught=taught, **kw)
    r.begin()
    lab.saved.clear()
    lab.loaded.clear()
    return r, taught


class Lessons:
    """Stands in for the lessons: notes what each was given. The move ``best`` comes to
    the most; without one they all come to the same."""

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, *, real: bool = False, best: int | None = None
    ) -> None:
        self.asked: list[dict[str, Any]] = []
        self.real = real
        self.best = best
        monkeypatch.setattr(episode, "lesson", self)

    def __call__(self, connection: Any, slot: str, space: Any, **kw: Any) -> dict[int, float]:
        self.asked.append({"slot": slot, "space": space, **kw})
        if self.real:
            lesson(connection, slot, space, **kw)
        return {m: float(m == self.best) for m in kw["moves"]}


def test_lessons_are_asked_and_the_go_is_what_it_was(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain, _ = going(lab, DYING_FRAMES, ways_per_go=0)
    plain.begin()
    steps(plain, 33)
    was, memory, learned = plain.finish(), lab.game.snapshot(), list(lab.agent.learned)
    lab.agent.learned.clear()
    asked = Lessons(monkeypatch, real=True)
    r, taught = a_go(lab)
    steps(r, 33)
    # Choices at steps 1, 5, ... 29: lessons that tell nothing at steps 1, 9 and 25.
    assert len(asked.asked) == taught.lessons == 3
    assert taught.pupil.lessons == 0  # not learned from yet
    result = r.finish()
    assert lab.game.snapshot() == memory and lab.agent.learned == learned
    assert taught.pupil.lessons == 3
    assert (result.lessons, result.taught_steps, result.shown_steps) == (3, 0, 0)
    assert (result.steps, result.frames, result.reward) == (was.steps, was.frames, was.reward)


def test_what_a_lesson_is_asked_with(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    asked = Lessons(monkeypatch, best=0)
    told: list[tuple[dict[int, float], int]] = []
    r, taught = a_go(lab)
    monkeypatch.setattr(taught, "told", lambda worth, brain: told.append((worth, brain)))
    jump = lab.move("a", "right")
    monkeypatch.setattr(lab.agent, "greedy", lambda state: jump)
    steps(r, 1)
    assert asked.asked == [] and NOW_SLOT not in lab.saved
    assert r.step()
    (got,) = asked.asked
    assert got["slot"] == NOW_SLOT and got["space"] is lab.space
    assert jump in got["moves"] and len(set(got["moves"])) == len(got["moves"]) == 9
    assert got["dice"] is taught.dice and got["frames_per_step"] == FRAMES
    assert got["score"] is SCORE and [v.name for v in got["lives"]] == ["Lives"]
    assert lab.saved[-1] == NOW_SLOT and lab.loaded == [NOW_SLOT]
    assert told == [({m: float(m == 0) for m in got["moves"]}, jump)]


def test_an_idle_button_s_move_stands_for_the_one_without(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = Lessons(monkeypatch)
    r, _ = a_go(lab)
    lab.space.rest(["b"])
    monkeypatch.setattr(lab.agent, "greedy", lambda state: lab.move("b", "right"))
    steps(r, 2)
    assert set(asked.asked[0]["moves"]) <= set(lab.space.live)
    assert lab.move("right") in asked.asked[0]["moves"]


def test_a_trusted_learner_s_move_is_played_and_held(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    Lessons(monkeypatch)
    still = lab.move()
    r, _ = a_go(lab, trusted=still)
    before = lab.agent.asked
    played = []
    for _ in range(20):
        assert r.step()
        played.append(r.last_action)
    # Step 0 is the brain's: the first look comes with it.
    assert played == [lab.agent.walk] + [still] * 19
    assert lab.agent.asked == before + 1
    result = r.finish()
    assert (result.taught_steps, result.shown_steps, result.lessons) == (19, 0, 2)
    # Each go counts its own.
    r.begin()
    assert r.step()
    assert r.finish().taught_steps == 0


def test_the_best_move_of_a_lesson_is_played_and_held(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    jump = lab.move("a")
    asked = Lessons(monkeypatch, best=jump)
    r, taught = a_go(lab)
    # The brain's own move is always among those tried.
    monkeypatch.setattr(taught, "to_try", lambda brain: (0, brain, jump))
    played = []
    for _ in range(12):
        assert r.step()
        played.append(r.last_action)
    assert played == [lab.agent.walk] + [jump] * 11
    assert len(asked.asked) == 3  # at steps 1, 5 and 9
    result = r.finish()
    assert (result.shown_steps, result.taught_steps, result.lessons) == (11, 0, 3)
    r.begin()
    assert r.step()
    assert r.finish().shown_steps == 0


def test_a_way_played_ends_what_was_held(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    asked = Lessons(monkeypatch)
    still, jump = lab.move(), lab.move("a")
    r, taught = a_go(lab, trusted=still)
    steps(r, 2)
    r._forced.extend([jump] * 5)  # steps 2 to 6: over the choice due at step 5
    played = []
    for _ in range(9):
        assert r.step()
        played.append(r.last_action)
    # Steps 7 and 8 are the brain's, and at step 9 it is due again.
    assert played == [jump] * 5 + [lab.agent.walk] * 2 + [still] * 2
    assert len(asked.asked) == 1 and taught.lessons == 1


def test_no_lesson_without_a_score_or_lives_to_read(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = Lessons(monkeypatch)
    r, _ = a_go(lab, score=None, trusted=lab.move())
    steps(r, 20)
    assert asked.asked == [] and lab.loaded == []
    assert r.finish().taught_steps == 0  # and the brain chooses
    r, taught = a_go(lab)
    nothing_read = property(lambda self: frozenset({"nothing the AI reads"}))
    monkeypatch.setattr(episode.EpisodeSignals, "watched", nothing_read)
    steps(r, 20)
    assert asked.asked == [] and taught.lessons == 0


def test_no_lesson_without_a_watch(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    asked = Lessons(monkeypatch)
    r, _ = a_go(lab, trusted=lab.move())
    r.set_watch(None)
    steps(r, 10)
    assert asked.asked == [] and r.last_action == lab.agent.walk


def test_a_link_that_drops_in_a_lesson_ends_the_go(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    def gone(*a: object, **kw: object) -> dict[int, float]:
        raise EmulatorError("the link dropped")

    monkeypatch.setattr(episode, "lesson", gone)
    r, _ = a_go(lab)
    steps(r, 1)
    assert not r.step()
    result = r.finish()
    assert result.ended_by == "disconnected" and result.steps == 1


def test_a_lesson_is_played_at_full_speed(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    speeds: list[str] = []

    class Fast:
        def __enter__(self) -> None:
            speeds.append("fast")

        def __exit__(self, *a: object) -> None:
            speeds.append("as before")

    def noted(*a: object, moves: Sequence[int], **kw: object) -> dict[int, float]:
        speeds.append("lesson")
        return dict.fromkeys(moves, 0.0)

    monkeypatch.setattr(episode, "lesson", noted)
    r, _ = a_go(lab, flat_out=Fast)
    steps(r, 6)
    assert speeds == ["fast", "lesson", "as before"]


def test_going_back_is_no_speed(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    put_back: list[int] = []
    r, taught = a_go(lab)
    monkeypatch.setattr(taught, "put_back", lambda: put_back.append(r.steps))
    steps(r, 12)
    assert put_back == [] and r.moments is not None
    r.go_back(r.moments.kept[0])
    assert put_back == [12]


def test_the_result_says_so() -> None:
    plain = EpisodeResult(10, 40, 0.0, "stuck", 3)
    assert plain.describe_lessons() == ""
    some = EpisodeResult(10, 40, 0.0, "stuck", 3, lessons=1, taught_steps=1)
    assert some.describe_lessons() == ", had 1 lesson, chose by its lessons on 1 step"
    more = EpisodeResult(10, 40, 0.0, "stuck", 3, lessons=84, taught_steps=412)
    assert more.describe_lessons() == ", had 84 lessons, chose by its lessons on 412 steps"
    shown = EpisodeResult(10, 40, 0.0, "stuck", 3, lessons=84, taught_steps=9, shown_steps=1)
    assert shown.describe_lessons() == (
        ", had 84 lessons, played what one showed best on 1 step, chose by its lessons on 9 steps"
    )
    for result in (more, shown):
        assert EpisodeResult.from_dict(result.to_dict()) == result
    old = plain.to_dict()
    del old["lessons"], old["taught_steps"], old["shown_steps"]
    assert EpisodeResult.from_dict(old) == plain


def test_what_a_go_takes(lab: Lab) -> None:
    with pytest.raises(ConfigurationError, match="Taught"):
        lab.runner(taught="lessons")
