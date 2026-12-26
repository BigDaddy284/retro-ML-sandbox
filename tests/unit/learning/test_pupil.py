"""T-1245: the learner of lessons, and its proof."""

from __future__ import annotations

import json
from random import Random
from typing import Any

import numpy as np
import pytest

from retro_ai_lab.core import Button, ConfigurationError
from retro_ai_lab.learning import pupil
from retro_ai_lab.learning.actions import ActionSpace
from retro_ai_lab.learning.places import SIZE
from retro_ai_lab.learning.pupil import JUDGED, KEPT, LEAST, SURE, Pupil

INPUTS = 6


def space(*names: str) -> ActionSpace:
    return ActionSpace.from_buttons([Button(n, n.title()) for n in names or ("left", "right")])


def a_pupil(controls: ActionSpace | None = None) -> Pupil:
    return Pupil(controls or space(), inputs=INPUTS, seed=1)


def view(place: int) -> np.ndarray:
    row = np.zeros(INPUTS, np.float32)
    row[place] = 1.0
    return row


def by_the_view(dice: Random, moves: int) -> tuple[Any, dict[int, float]]:
    """A lesson in which the move numbered as the place in the view comes to 2 more."""
    place = dice.randrange(moves)
    return view(place), {m: 2.0 * (m == place) + dice.gauss(1, 0.5) for m in range(moves)}


def by_luck(dice: Random, moves: int) -> tuple[Any, dict[int, float]]:
    return view(dice.randrange(moves)), {m: dice.gauss(1, 1) for m in range(moves)}


def goes(p: Pupil, how: Any, count: int, each: int, *, seed: int = 0) -> None:
    """Goes with lessons in which the brain moves by luck."""
    dice = Random(seed)
    for _ in range(count):
        for _ in range(each):
            row, worth = how(dice, len(p.space))
            p.told(row, worth, dice.choice(list(worth)))
        p.study()


# ---------------------------------------------------------------- learning


def test_it_learns_the_best_move_from_the_view() -> None:
    p = a_pupil()
    goes(p, by_the_view, 3, 60)
    assert len(p.space) == 3
    assert [p.choose(view(i)) for i in range(3)] == [0, 1, 2]


def test_it_learns_from_lessons_that_tried_only_some() -> None:
    p = a_pupil(space("up", "down", "left", "right", "a"))
    n = min(INPUTS, len(p.space))
    dice = Random(3)
    for _ in range(4):
        for _ in range(150):
            place = dice.randrange(n)
            ask = dice.sample(range(len(p.space)), 3)
            p.told(view(place), {m: 2.0 * (m == place) + dice.gauss(0, 0.3) for m in ask}, ask[0])
        p.study()
    assert [p.choose(view(i)) for i in range(n)] == list(range(n))


def test_a_move_tried_only_beside_better_ones_is_not_taken_for_worse_than_it_is() -> None:
    # Move 0 comes to 3, 1 to 2 and 2 to 0. 1 is never tried beside 2, only beside 0:
    # it always lies below its lessons' average, 2 only ever beside 0 too, further below.
    p = a_pupil()
    for _ in range(3):
        for i in range(60):
            p.told(view(0), {0: 3.0, 1: 2.0} if i % 2 else {0: 3.0, 2: 0.0}, 0)
        p.study()
    worth = p.values(view(0))
    assert worth[0] - worth[1] == pytest.approx(1.0, abs=0.2)
    assert worth[0] - worth[2] == pytest.approx(3.0, abs=0.4)


def test_it_chooses_among_the_moves_that_differ() -> None:
    controls = space("left", "a")
    p = a_pupil(controls)
    dice = Random(1)
    a = controls.index_of(["a"])
    for _ in range(100):
        p.told(view(0), {m: 5.0 * (m == a) + dice.random() for m in range(len(controls))}, 0)
    p.study()
    assert p.choose(view(0)) == a
    controls.rest(["a"])
    assert p.choose(view(0)) in controls.live


def test_nothing_told_nothing_learned() -> None:
    p = a_pupil()
    before = p.values(view(0))
    p.study()
    assert p.values(view(0)) == before and p.lessons == 0 and not p.trusted


# ---------------------------------------------------------------- its proof


def test_it_is_trusted_once_its_choices_were_better() -> None:
    p = a_pupil()
    goes(p, by_the_view, 1, 60)
    assert not p.trusted and p.judged == 0  # nothing known before the first go
    goes(p, by_the_view, 1, LEAST - 1, seed=1)
    assert not p.trusted and p.judged == LEAST - 1
    goes(p, by_the_view, 1, 1, seed=2)
    assert p.trusted and p.judged == LEAST
    own, brain = p.proof
    assert own == pytest.approx(4 / 3, abs=0.2)  # 2 for the best of 3, less the average
    assert own > brain + 0.5


def test_a_go_is_judged_by_what_was_known_before_it() -> None:
    p = a_pupil()
    goes(p, by_the_view, 1, 200)
    # Everything is the other way round from here on: the move after the place.
    dice = Random(5)
    for _ in range(LEAST):
        place = dice.randrange(3)
        p.told(view(place), {m: 2.0 * (m == (place + 1) % 3) for m in range(3)}, 0)
    assert p.lessons == 200  # not learned from until the go is over
    p.study()
    assert p.lessons == 200 + LEAST
    assert p.proof[0] < 0 and not p.trusted


def test_luck_is_not_trusted() -> None:
    trusted = 0
    for seed in range(8):
        p = a_pupil()
        goes(p, by_luck, 4, LEAST // 2, seed=seed)
        trusted += p.trusted
    assert trusted <= 1


def test_as_good_as_the_brain_is_enough() -> None:
    """Until T-1255 it was not: the learner had to be better."""
    p = a_pupil()
    dice = Random(4)
    for _ in range(3):
        for _ in range(LEAST):
            place = dice.randrange(3)
            worth = {m: 2.0 * (m == place) for m in range(3)}
            p.told(view(place), worth, place)  # the brain knows it already
        p.study()
    own, brain = p.proof
    assert own == brain == pytest.approx(4 / 3) and p.trusted


def test_the_brain_s_move_is_judged_by_what_it_came_to() -> None:
    p = a_pupil()
    p.told(view(0), {0: 0.0, 1: 3.0}, 0)
    p.study()
    p.told(view(0), {0: 5.0, 1: 1.0, 2: 0.0}, 0)
    p.told(view(0), {0: 5.0, 1: 1.0}, 1)
    p.study()
    assert p.judged == 2 and p.proof[1] == pytest.approx((3.0 - 2.0) / 2)


def test_its_choice_is_judged_among_the_moves_tried() -> None:
    p = a_pupil()
    goes(p, by_the_view, 3, 60)
    judged = p.judged
    p.told(view(0), {1: 4.0, 2: 0.0}, 1)  # not the one it takes for the best, move 0
    p.study()
    assert p.judged == judged + 1 and abs(p._proofs[-1][0]) == 2.0


def test_trust_goes_when_the_choices_get_worse() -> None:
    p = a_pupil()
    goes(p, by_the_view, 3, LEAST)
    assert p.trusted
    dice = Random(9)
    for _ in range(JUDGED):
        place = dice.randrange(3)
        p.told(view(place), {m: -2.0 * (m == place) for m in range(3)}, 0)
    p.study()
    assert not p.trusted and p.judged == JUDGED


def test_a_small_edge_must_be_sure() -> None:
    assert SURE == 2.0
    p = a_pupil()
    p._proofs.extend([(1.0, 0.0)] * 60 + [(-1.0, 0.0)] * 40 + [(0.0, 0.0)] * LEAST)
    own = np.array([x for x, _ in p._proofs])
    ratio = own.mean() / (own.std() / len(own) ** 0.5)
    p.study()
    assert p.trusted == (ratio > 2) and 1.9 < ratio < 2.1


def marked(proofs: list[tuple[float, float]]) -> Pupil:
    """A learner with these marks, its own and the brain's, judged by them."""
    p = a_pupil()
    p._proofs.extend(proofs)
    p.study()
    return p


def test_a_mark_a_little_under_the_brain_s_does_not_stop_it() -> None:
    """T-1255: +0.05 against +0.06 is chance, and it had the brain alone play a run that
    came to a fifth of the points."""
    p = marked([(2.0, 0.0)] * 60 + [(0.0, 2.2)] * 60 + [(0.0, 0.0)] * LEAST)
    own, brain = p.proof
    assert 0 < own < brain and p.trusted


def test_a_mark_surely_under_the_brain_s_does() -> None:
    p = marked([(2.0, 0.0)] * 60 + [(0.0, 2.0)] * 100 + [(0.0, 0.0)] * LEAST)
    own, brain = p.proof
    assert 0 < own < brain and not p.trusted


def test_the_difference_is_told_move_by_move() -> None:
    """Both marks jump about, but always together: the brain is a little better each time."""
    p = marked([(4.0, 4.1), (-2.0, -1.9)] * LEAST)
    own, brain = p.proof
    assert own > SURE * 3 / (2 * LEAST) ** 0.5 and own < brain and not p.trusted


# ---------------------------------------------------------------- lessons refused and kept


@pytest.mark.parametrize(
    ("row", "worth", "what"),
    [
        (np.zeros(INPUTS + 1), {0: 1.0, 1: 0.0}, "numbers"),
        (np.zeros((1, INPUTS)), {0: 1.0, 1: 0.0}, "numbers"),
        (np.zeros(INPUTS), {0: 1.0}, "two moves"),
        (np.zeros(INPUTS), {}, "two moves"),
        (np.zeros(INPUTS), {1: 1.0, 2: 0.0}, "brain"),
        (np.zeros(INPUTS), {0: 1.0, 3: 0.0}, "action"),
        (np.zeros(INPUTS), {0: 1.0, 1: float("nan")}, "finite"),
        (np.full(INPUTS, np.inf), {0: 1.0, 1: 0.0}, "finite"),
    ],
)
def test_bad_lessons_are_refused(row: Any, worth: Any, what: str) -> None:
    p = a_pupil()
    with pytest.raises(ConfigurationError, match=what):
        p.told(row, worth, 0)
    p.study()
    assert p.lessons == 0


def test_the_last_lessons_are_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    assert KEPT == 6000 and JUDGED == 600 and LEAST == 150
    monkeypatch.setattr(pupil, "KEPT", 50)
    p = a_pupil()
    for i in range(80):
        p.told(view(0) * (i % 7), {0: float(i), 1: 0.0}, 0)
    p.study()
    assert p.lessons == 50
    assert p._worth[0][0] == 30.0


def test_the_view_it_is_made_for_is_the_exact_one() -> None:
    assert Pupil(space()).inputs == SIZE


# ---------------------------------------------------------------- saved


def test_saved_and_loaded_it_is_the_same() -> None:
    p = a_pupil()
    goes(p, by_the_view, 3, LEAST)
    data = json.loads(json.dumps(p.to_dict()))
    q = Pupil.from_dict(data, space=space())
    assert (q.lessons, q.judged, q.proof, q.trusted) == (p.lessons, p.judged, p.proof, True)
    for i in range(3):
        assert q.values(view(i)) == pytest.approx(p.values(view(i)), abs=1e-4)
    assert np.array_equal(np.stack(q._rows), np.stack(p._rows))
    assert np.array_equal(np.stack(q._worth), np.stack(p._worth), equal_nan=True)
    # The next go is judged by what it knew when it was saved.
    q.told(view(1), {0: 0.0, 1: 3.0, 2: 0.0}, 0)
    p.told(view(1), {0: 0.0, 1: 3.0, 2: 0.0}, 0)
    q.study()
    p.study()
    assert q.proof == p.proof


def test_an_untaught_one_is_saved_too() -> None:
    q = Pupil.from_dict(json.loads(json.dumps(a_pupil().to_dict())), space=space())
    assert q.lessons == q.judged == 0 and not q.trusted and q.inputs == INPUTS


def test_lessons_are_small_when_saved() -> None:
    p = Pupil(space(), seed=1)
    dice = np.random.default_rng(0)
    for _ in range(1000):
        row = np.zeros(SIZE, np.float32)
        row[dice.integers(0, SIZE, 60)] = dice.random(60)
        p.told(row, {0: 1.0, 1: 0.0, 2: 2.0}, 0)
    p._keep()
    assert len(json.dumps(p.to_dict())) < 1_500_000


def test_with_more_moves_it_learns_afresh_from_its_lessons() -> None:
    p = a_pupil()
    goes(p, by_the_view, 3, 60)
    wider = space("up", "left", "right")
    more = Pupil.from_dict(p.to_dict(), space=space())
    grown = more.on(wider)
    assert grown.space is wider and grown.lessons == p.lessons
    assert grown.judged == 0 and not grown.trusted  # what it proved was another network's
    for i in range(3):
        values = grown.values(view(i))[:3]
        assert values.index(max(values)) == i
    with pytest.raises(ConfigurationError, match="fewer"):
        grown.on(space())


def test_views_and_lessons_must_go_together() -> None:
    p, q = a_pupil(), a_pupil()
    goes(p, by_the_view, 1, 20)
    goes(q, by_the_view, 1, 21)
    with pytest.raises(ConfigurationError, match="as many"):
        Pupil.from_dict(p.to_dict() | {"rows": q.to_dict()["rows"]}, space=space())


@pytest.mark.parametrize(
    "change",
    [
        {"schema": 99},
        {"rows": "???"},
        {"worth": "AAAA"},
        {"network": None},
        {"inputs": 5},
        {"moves": 4},
        {"proofs": [[1.0]]},
    ],
)
def test_bad_data_is_refused(change: dict[str, Any]) -> None:
    p = a_pupil()
    goes(p, by_the_view, 1, 20)
    with pytest.raises(ConfigurationError):
        Pupil.from_dict(p.to_dict() | change, space=space())


# ---------------------------------------------------------------- in words


def test_it_says_how_far_it_is() -> None:
    p = a_pupil()
    assert p.describe() == "It has had no lessons yet."
    goes(p, by_the_view, 1, 60)
    assert p.describe() == (
        "It has had 60 lessons. None of them has been used to test it yet, so it does not lead."
    )
    goes(p, by_the_view, 1, LEAST, seed=1)
    own, brain = p.proof
    assert p.describe() == (
        f"It has had {60 + LEAST} lessons. In the last {LEAST} it was tested on, the moves it "
        f"chose came to {own:+.2f} against the average move, and the brain's to "
        f"{brain:+.2f}, so it leads."
    )


def test_it_follows_the_same_moves_in_another_object() -> None:
    p, other = a_pupil(), space()
    p.follow(other)
    assert p.space is other
    with pytest.raises(ConfigurationError, match="not these"):
        p.follow(space("up", "left", "right"))
