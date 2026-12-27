"""T-1257: the learner of lessons learns each lesson's mirror image too."""

from __future__ import annotations

import base64
import json
import zlib
from random import Random
from typing import Any

import numpy as np
import pytest

from retro_ai_lab.core import Button
from retro_ai_lab.learning import pupil
from retro_ai_lab.learning.actions import ActionSpace
from retro_ai_lab.learning.places import SIZE, Places, Thing
from retro_ai_lab.learning.pupil import LEAST, Pupil
from tests.unit.learning.test_pupil import by_the_view, goes, view
from tests.unit.learning.test_pupil import space as small

WIDTH = 320
MEASURED = pupil.STUDY  # before the fixture below has these tests take fewer


def space(*names: str) -> ActionSpace:
    return ActionSpace.from_buttons([Button(n, n) for n in names or ("left", "right")])


LEFT, RIGHT = space().index_of(["left"]), space().index_of(["right"])


def sight(side: int, away: float = 40.0) -> np.ndarray:
    """The player in the middle and a thing to the left (-1) or right (1) of it."""
    middle = WIDTH / 2
    thing = Thing(1, middle + side * away - 5, 60, 10, 10)
    row = Places().row(0, (int(middle) - 10, 90, 20, 20), [thing], WIDTH)
    assert row is not None
    return row


def go(p: Pupil, dice: Random, lessons: int, good: Any, sides: tuple[int, ...] = (-1, 1)) -> None:
    """A go in which the move ``good(side)`` comes to 2 more than the others."""
    for _ in range(lessons):
        side = dice.choice(sides)
        row = sight(side, dice.uniform(20, 80))
        best = good(side)
        p.told(row, {m: 2.0 * (m == best) + dice.gauss(0, 0.3) for m in range(3)}, 0)
    p.study()


def towards(side: int) -> int:
    return LEFT if side < 0 else RIGHT


@pytest.fixture(autouse=True)
def quick(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pupil, "STUDY", 1500)  # these games are plainer than a real one


def test_it_learns_from_as_many_batches_as_were_measured() -> None:
    assert MEASURED == 4000


def test_what_it_learned_on_the_left_it_knows_on_the_right() -> None:
    p = Pupil(space(), seed=1)
    go(p, Random(0), 80, towards, sides=(-1,))
    assert p.mirrors
    assert p.choose(sight(-1)) == LEFT and p.choose(sight(1)) == RIGHT
    here, there = p.values(sight(-1)), p.values(sight(1))
    assert here[LEFT] == pytest.approx(there[RIGHT])
    assert here[RIGHT] == pytest.approx(there[LEFT])
    assert here[0] == pytest.approx(there[0])


def test_moves_not_tried_are_not_tried_in_the_mirror_image() -> None:
    # Only left and nothing were tried, on the left; right is not known to be bad there.
    p = Pupil(space(), seed=1)
    for _ in range(80):
        p.told(sight(-1), {0: 0.0, LEFT: 2.0}, 0)
    p.study()
    here, there = p.values(sight(-1)), p.values(sight(1))
    assert here[LEFT] - here[0] == pytest.approx(2.0, abs=0.3)
    assert there[RIGHT] - there[0] == pytest.approx(2.0, abs=0.3)


@pytest.mark.parametrize("names", [("left", "a"), ("up", "down")])
def test_with_moves_that_have_no_mirror_image_it_learns_plainly(names: tuple[str, ...]) -> None:
    p = Pupil(space(*names), seed=1)
    go(p, Random(0), 80, lambda side: 1)
    assert not p.mirrors and p.choose(sight(-1)) == 1


def test_a_view_that_is_not_the_exact_one_has_no_mirror_image() -> None:
    p = Pupil(small(), inputs=6, seed=1)
    goes(p, by_the_view, 1, 60)
    assert not p.mirrors and [p.choose(view(i)) for i in range(3)] == [0, 1, 2]


# ---------------------------------------------------------------- where the sides differ


def test_where_left_and_right_are_not_alike_it_leaves_the_mirror_images_out() -> None:
    # Whatever is where, right is the move: its mirror image says left.
    p = Pupil(space(), seed=1)
    dice = Random(2)
    go(p, dice, 60, lambda side: RIGHT)
    assert p.mirrors  # not one test yet
    go(p, dice, LEAST - 1, lambda side: RIGHT)
    assert p.mirrors  # one short of enough
    go(p, dice, 1, lambda side: RIGHT)
    assert not p.mirrors
    assert p.choose(sight(-1)) == p.choose(sight(1)) == RIGHT


def test_where_they_are_alike_it_goes_on_with_them() -> None:
    p = Pupil(space(), seed=1)
    dice = Random(3)
    for _ in range(4):
        go(p, dice, 100, towards)
    assert p.mirrors and p.trusted


def test_it_takes_them_up_again_when_the_tests_no_longer_speak_against_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pupil, "JUDGED", LEAST)
    p = Pupil(space(), seed=1)
    p._sides.extend([1.0, 0.0] * LEAST)
    go(p, Random(0), 1, towards)
    assert not p.mirrors
    p._sides.extend([0.0] * p._sides.maxlen)  # type: ignore[operator]
    go(p, Random(0), 1, towards)
    assert p.mirrors


@pytest.mark.parametrize(("better", "left_out"), [(31, True), (25, False)])
def test_how_sure_it_must_be(better: int, left_out: bool) -> None:
    """``better`` of 400 lessons where the plain one came to 1 more and 13 to 1 less:
    18 of 6.6 is 2.7 standard errors, 12 of 6.1 is 1.96."""
    p = Pupil(space(), seed=1)
    p._sides.extend([1.0] * better + [-1.0] * 13 + [0.0] * (400 - better - 13))
    go(p, Random(0), 1, towards)
    assert p.mirrors is not left_out


def test_its_own_mark_is_that_of_the_one_that_chose() -> None:
    p = Pupil(space(), seed=1)
    dice = Random(2)
    go(p, dice, 100, lambda side: RIGHT)
    go(p, dice, LEAST, lambda side: RIGHT)
    assert not p.mirrors
    p._proofs.clear()
    go(p, dice, 100, lambda side: RIGHT)
    assert p.proof[0] == pytest.approx(4 / 3, abs=0.2)


# ---------------------------------------------------------------- afresh, and saved


def test_how_many_goes_the_lessons_came_in_does_not_matter() -> None:
    marks = []
    for count, each in ((1, 200), (20, 10)):
        p, dice = Pupil(space(), seed=1), Random(5)
        for _ in range(count):
            go(p, dice, each, towards)
        assert p._net.steps == pupil.STUDY
        marks.append(p.values(sight(1)))
    assert marks[0] == pytest.approx(marks[1], abs=0.15)


def test_there_is_a_weight_for_each_number_and_move_and_no_more() -> None:
    p = Pupil(space(), seed=1)
    assert p._net.sizes == (SIZE, 3)


def test_saved_and_loaded_it_mirrors_as_before() -> None:
    p, dice = Pupil(space(), seed=1), Random(2)
    go(p, dice, 60, lambda side: RIGHT)
    go(p, dice, LEAST, lambda side: RIGHT)
    alike = Pupil(space(), seed=1)
    go(alike, dice, 60, towards)
    go(alike, dice, 60, towards)
    for q in (p, alike):
        r = Pupil.from_dict(json.loads(json.dumps(q.to_dict())), space=space())
        assert r.mirrors == q.mirrors and list(r._sides) == pytest.approx(list(q._sides))
        for side in (-1, 1):
            assert r.values(sight(side)) == pytest.approx(q.values(sight(side)), abs=1e-4)
        # Its next go is a test of both, as they were when it was saved.
        r.told(sight(1), {0: 0.0, LEFT: 1.0, RIGHT: 3.0}, 0)
        q.told(sight(1), {0: 0.0, LEFT: 1.0, RIGHT: 3.0}, 0)
        r.study()
        q.study()
        assert (r._sides[-1], *r.proof) == pytest.approx((q._sides[-1], *q.proof))


def test_one_saved_before_learns_afresh_from_its_lessons() -> None:
    p, dice = Pupil(space(), seed=1), Random(0)
    go(p, dice, 80, towards, sides=(-1,))
    go(p, dice, LEAST, towards, sides=(-1,))
    data = p.to_dict()

    def packed(*shape: int) -> str:
        raw = np.zeros(shape, np.float32).tobytes()
        return base64.b64encode(zlib.compress(raw)).decode()

    # As T-1245 to T-1256 saved it: a network of 64 by 64, and nothing of mirror images.
    old = {k: v for k, v in data.items() if k not in ("plain", "sides")} | {
        "schema": 1,
        "network": [packed(*s) for s in ((SIZE, 64), (64,), (64, 64), (64,), (64, 3), (3,))],
    }
    q = Pupil.from_dict(json.loads(json.dumps(old)), space=space())
    assert (q.lessons, q.judged, q.proof, q.trusted) == (p.lessons, p.judged, p.proof, True)
    assert q.mirrors and q.choose(sight(-1)) == LEFT and q.choose(sight(1)) == RIGHT
    assert q.to_dict()["schema"] == 2


def test_with_more_moves_it_may_mirror_where_it_could_not() -> None:
    p = Pupil(ActionSpace([[], ["left"], ["a"]]), seed=1)
    go(p, Random(0), 80, lambda side: 1, sides=(-1,))
    assert not p.mirrors
    grown = p.on(ActionSpace([[], ["left"], ["a"], ["right"]]))
    assert grown.mirrors and grown.choose(sight(-1)) == 1 and grown.choose(sight(1)) == 3
