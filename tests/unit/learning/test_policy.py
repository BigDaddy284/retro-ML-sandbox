"""The network of the standard method: its sums, its study and its file (T-1260)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.learning.policy import (
    CLIP,
    GAMMA,
    LEARNING_RATE,
    SEEN,
    TRACE,
    WANDER,
    Played,
    Policy,
    advantages,
    slopes,
)

SHAPE = (40, 44)


def pictures(count: int, seed: int = 0) -> np.ndarray:
    dice = np.random.default_rng(seed)
    return dice.integers(0, 256, (count, SEEN, *SHAPE), dtype=np.uint8)


def a_policy(moves: int = 5, seed: int = 0) -> Policy:
    return Policy(SHAPE, moves, seed=seed)


def test_the_chances_of_the_moves_sum_to_one() -> None:
    logs, worth = a_policy().look(pictures(6))
    assert logs.shape == (6, 5)
    assert worth.shape == (6,)
    assert np.exp(logs).sum(axis=1) == pytest.approx(np.ones(6), abs=1e-5)


def test_a_new_network_has_no_favourite_move() -> None:
    logs, _ = a_policy(10).look(pictures(4))
    assert np.exp(logs) == pytest.approx(np.full((4, 10), 0.1), abs=0.02)


def test_a_picture_is_seen_the_same_alone_and_among_others() -> None:
    policy, seen = a_policy(), pictures(5)
    logs, worth = policy.look(seen)
    for i in range(5):
        alone, value = policy.look(seen[i : i + 1])
        assert alone[0] == pytest.approx(logs[i], abs=1e-5)
        assert value[0] == pytest.approx(worth[i], abs=1e-5)


def test_the_same_seed_gives_the_same_network_and_another_seed_another() -> None:
    seen = pictures(3)
    first, again, other = (a_policy(seed=s).look(seen)[1] for s in (4, 4, 5))
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


@pytest.mark.parametrize("shape", [(20, 20), (40, 44), (47, 45), (74, 85)])
def test_every_corner_of_the_picture_counts(shape) -> None:
    policy = Policy(shape, 5, seed=0)
    dark = np.zeros((1, SEEN, *shape), np.uint8)
    was = policy.look(dark)[1][0]
    rows, columns = shape
    for row in (0, rows - 2):
        for column in (0, columns - 2):
            lit = dark.copy()
            lit[0, -1, row : row + 2, column : column + 2] = 255
            assert policy.look(lit)[1][0] != was


def by_hand(pay, worth, ended, after):
    out = []
    for t in range(len(pay)):
        total, share = 0.0, 1.0
        for k in range(t, len(pay)):
            follows = after if k == len(pay) - 1 else worth[k + 1]
            total += share * (pay[k] + (0 if ended[k] else GAMMA * follows) - worth[k])
            if ended[k]:
                break
            share *= GAMMA * TRACE
        out.append(total)
    return out


def test_advantages_are_those_worked_out_by_hand() -> None:
    dice = np.random.default_rng(3)
    pay, worth = dice.random((2, 12)), dice.random((2, 12))
    ended = np.zeros((2, 12), bool)
    ended[0, 4] = ended[1, 11] = True
    after = np.array([0.7, 9.0])
    got = advantages(pay, worth, ended, after)
    for place in range(2):
        want = by_hand(pay[place], worth[place], ended[place], after[place])
        assert got[place] == pytest.approx(want, abs=1e-5)


def test_nothing_comes_back_over_the_end_of_a_life() -> None:
    ended = np.array([[False, True, False]])
    calm = advantages(np.array([[0.0, 0, 0]]), np.zeros((1, 3)), ended, np.zeros(1))
    paid = advantages(np.array([[0.0, 0, 5]]), np.zeros((1, 3)), ended, np.zeros(1))
    assert np.array_equal(calm[0, :2], paid[0, :2])
    assert paid[0, 2] == 5


def test_advantages_refuses_tables_that_do_not_fit() -> None:
    with pytest.raises(ConfigurationError):
        advantages(np.zeros((2, 3)), np.zeros((2, 4)), np.zeros((2, 3), bool), np.zeros(2))
    with pytest.raises(ConfigurationError):
        advantages(np.zeros((2, 3)), np.zeros((2, 3)), np.zeros((2, 3), bool), np.zeros(3))


def loss(policy: Policy, seen, moves, before, gain, due) -> float:
    """What a round of study makes smaller, written out plainly."""
    logs, worth = policy.look(seen)
    ratio = np.exp(logs[np.arange(len(moves)), moves] - before)
    kept = np.minimum(ratio * gain, np.clip(ratio, 1 - CLIP, 1 + CLIP) * gain)
    spread = -(np.exp(logs) * logs).sum(axis=1)
    return float(-kept.mean() + 0.5 * ((worth - due) ** 2).mean() - WANDER * spread.mean())


def test_the_slopes_are_those_that_small_changes_show() -> None:
    policy = Policy(SHAPE, 5, seed=1, kind=np.float64)
    policy.weights["moves"] *= 30  # clear favourites, so that every part has a slope
    dice, seen = np.random.default_rng(0), pictures(6)
    moves = dice.integers(0, 5, 6)
    logs, _ = policy.look(seen)
    # Some ratios inside the limits and some outside, on both sides.
    before = logs[np.arange(6), moves] + np.array([0.02, -0.03, 0.3, -0.3, 0.25, -0.25])
    gain, due = np.array([1.0, -0.8, 0.9, -1.1, -0.7, 0.6]), dice.normal(size=6)
    told = slopes(policy, seen, moves, before, gain, due)
    assert told.keys() == policy.weights.keys()
    for name, weights in policy.weights.items():
        steepest = np.argsort(np.abs(told[name]), axis=None)[-3:]
        for spot in (np.unravel_index(int(i), weights.shape) for i in steepest):
            was = weights[spot]
            weights[spot] = was + 1e-5
            up = loss(policy, seen, moves, before, gain, due)
            weights[spot] = was - 1e-5
            down = loss(policy, seen, moves, before, gain, due)
            weights[spot] = was
            assert told[name][spot] == pytest.approx((up - down) / 2e-5, rel=1e-3, abs=1e-8), name


def test_with_nothing_gained_or_owed_only_the_spread_of_the_moves_pulls() -> None:
    policy, seen = Policy(SHAPE, 4, seed=1, kind=np.float64), pictures(3)
    policy.weights["moves_0"][:] = (0.0, 0.0, 0.0, 2.0)  # one favourite
    logs, worth = policy.look(seen)
    moves = np.array([0, 1, 3])
    told = slopes(policy, seen, moves, logs[np.arange(3), moves], np.zeros(3), worth)
    assert told["moves_0"][3] > 1e-4  # downhill is away from the favourite
    assert (told["moves_0"][:3] < -1e-5).all()
    assert not told["worth"].any()


def lit(side: int) -> np.ndarray:
    seen = np.zeros((SEEN, *SHAPE), np.uint8)
    seen[:, 10:26, 4 + 22 * side : 18 + 22 * side] = 220
    return seen


def test_it_learns_which_move_the_picture_asks_for() -> None:
    policy, dice = a_policy(4, seed=2), np.random.default_rng(2)
    right = (3, 1)
    for _ in range(12):
        sides = dice.integers(0, 2, (4, 32))
        seen = np.stack([[lit(s) for s in row] for row in sides])
        picks = [[policy.choose(p, dice) for p in row] for row in seen]
        moves = np.array([[p.move for p in row] for row in picks])
        played = Played(
            pictures=seen,
            moves=moves,
            chances=np.array([[p.chance for p in row] for row in picks]),
            worth=np.array([[p.worth for p in row] for row in picks]),
            pay=(moves == np.take(right, sides)).astype(np.float32),
            ended=np.ones((4, 32), bool),
            after=np.zeros(4),
        )
        policy.study(played, dice, batch=32)
    logs, _ = policy.look(np.stack([lit(0), lit(1)]))
    chances = np.exp(logs)
    assert chances[0, right[0]] > 0.6
    assert chances[1, right[1]] > 0.6
    assert (policy.best(lit(0)), policy.best(lit(1))) == right


def a_round(policy: Policy, seed: int = 0) -> Played:
    dice = np.random.default_rng(seed)
    seen = pictures(16, seed).reshape(2, 8, SEEN, *SHAPE)
    logs, worth = policy.look(seen.reshape(16, SEEN, *SHAPE))
    moves = dice.integers(0, policy.moves, 16)
    return Played(
        pictures=seen,
        moves=moves.reshape(2, 8),
        chances=logs[np.arange(16), moves].reshape(2, 8),
        worth=worth.reshape(2, 8),
        pay=dice.random((2, 8)),
        ended=dice.random((2, 8)) < 0.2,
        after=np.zeros(2),
    )


def test_a_move_is_drawn_as_often_as_its_chance_says() -> None:
    policy, dice = a_policy(3), np.random.default_rng(0)
    policy.weights["moves_0"][:] = (0.0, 1.0, 2.0)
    seen = pictures(1)[0]
    want = np.exp(policy.look(seen[None])[0][0])
    picks = [policy.choose(seen, dice) for _ in range(600)]
    share = np.bincount([p.move for p in picks], minlength=3) / 600
    assert share == pytest.approx(want, abs=0.07)
    for pick in picks[:20]:
        assert pick.chance == pytest.approx(math.log(want[pick.move]), abs=1e-5)


def test_a_loaded_network_plays_and_studies_on_as_the_saved_one() -> None:
    policy = a_policy()
    policy.study(a_round(policy), np.random.default_rng(1), batch=8)
    again = Policy.from_dict(json.loads(json.dumps(policy.to_dict())))
    assert (again.shape, again.moves, again.steps) == (SHAPE, 5, 16)
    seen = pictures(3, 9)
    assert np.array_equal(policy.look(seen)[0], again.look(seen)[0])
    more = a_round(policy, 5)
    for one in (policy, again):
        one.study(more, np.random.default_rng(2), batch=8)
    assert np.array_equal(policy.look(seen)[0], again.look(seen)[0])


def test_steps_studied_are_counted_once_each() -> None:
    policy = a_policy()
    assert policy.steps == 0
    policy.study(a_round(policy), np.random.default_rng(1), batch=8)
    assert policy.steps == 16


def test_one_wild_round_moves_the_network_no_further_than_a_calm_one_may() -> None:
    policy, seen = a_policy(), pictures(4)
    played = a_round(policy)
    wild = Played(
        played.pictures,
        played.moves,
        played.chances,
        played.worth,
        played.pay * 1e6,
        played.ended,
        played.after,
    )
    policy.study(wild, np.random.default_rng(1), batch=8)
    logs, worth = policy.look(seen)
    assert np.isfinite(logs).all()
    assert np.abs(worth).max() < 100


def test_the_first_change_is_as_large_as_a_later_one() -> None:
    policy = a_policy()
    was = policy.weights["worth_0"].copy()
    policy.study(a_round(policy), np.random.default_rng(1), batch=16)  # three changes
    assert abs(policy.weights["worth_0"] - was)[0] == pytest.approx(3 * LEARNING_RATE, rel=0.35)


def test_it_learns_what_moments_are_worth_after_a_wild_round() -> None:
    policy = a_policy()
    calm = a_round(policy)
    wild = Played(
        calm.pictures, calm.moves, calm.chances, calm.worth, calm.pay * 1e6, calm.ended, calm.after
    )
    due = advantages(calm.pay, calm.worth, calm.ended, calm.after) + calm.worth
    policy.study(wild, np.random.default_rng(1), batch=8)
    for _ in range(12):
        policy.study(calm, np.random.default_rng(1), batch=8)
    _, worth = policy.look(calm.pictures.reshape(16, SEEN, *SHAPE))
    assert worth == pytest.approx(due.reshape(-1), abs=0.5)


@pytest.mark.parametrize(
    "change",
    [
        {"moves": np.zeros((2, 7), int)},
        {"moves": np.full((2, 8), 5)},
        {"moves": np.full((2, 8), -1)},
        {"pictures": np.zeros((2, 8, SEEN, 40, 45), np.uint8)},
        {"pay": np.full((2, 8), np.nan)},
        {"worth": np.full((2, 8), np.inf)},
        {"after": np.zeros(3)},
    ],
)
def test_a_round_that_does_not_fit_is_refused_and_changes_nothing(change) -> None:
    policy = a_policy()
    played = a_round(policy)
    parts = {f: getattr(played, f) for f in Played.__dataclass_fields__}
    before = {n: w.copy() for n, w in policy.weights.items()}
    with pytest.raises(ConfigurationError):
        policy.study(Played(**{**parts, **change}), np.random.default_rng(0))
    assert all(np.array_equal(before[n], w) for n, w in policy.weights.items())
    assert policy.steps == 0


@pytest.mark.parametrize("batch", [0, -1, 1.5, True])
def test_study_wants_a_batch_of_a_step_or_more(batch) -> None:
    policy = a_policy()
    with pytest.raises(ConfigurationError):
        policy.study(a_round(policy), np.random.default_rng(0), batch=batch)


@pytest.mark.parametrize("shape", [(19, 44), (40, 19), (40,), (40.0, 44), "ab"])
def test_a_picture_too_small_to_see_is_refused(shape) -> None:
    with pytest.raises(ConfigurationError):
        Policy(shape, 5)


@pytest.mark.parametrize("moves", [0, 1, 2.0, True, None])
def test_a_network_needs_two_moves_to_choose_from(moves) -> None:
    with pytest.raises(ConfigurationError):
        Policy(SHAPE, moves)


def test_pictures_of_another_size_or_kind_are_refused() -> None:
    policy = a_policy()
    for wrong in (
        np.zeros((1, SEEN, 40, 45), np.uint8),
        np.zeros((1, SEEN, *SHAPE)),
        pictures(1)[0],
    ):
        with pytest.raises(ConfigurationError):
            policy.look(wrong)


def spoil(data, how):
    if how == "not a table":
        return []
    if how == "version":
        return {**data, "version": 99}
    if how == "missing":
        return {k: v for k, v in data.items() if k != "weights"}
    if how == "steps":
        return {**data, "steps": -1}
    name = "moves"
    text = {"short": data["weights"][name][:-8], "words": "%%%", "none": None}
    if how in text:
        return {**data, "weights": {**data["weights"], name: text[how]}}
    if how == "slow":
        return {**data, "slow": {}}
    import base64

    size = len(base64.b64decode(data["weights"][name])) // 4
    bad = base64.b64encode(np.full(size, np.nan, "<f4").tobytes()).decode()
    return {**data, "weights": {**data["weights"], name: bad}}


@pytest.mark.parametrize(
    "how",
    ["not a table", "version", "missing", "steps", "short", "words", "none", "slow", "not finite"],
)
def test_a_damaged_file_is_refused(how) -> None:
    data = json.loads(json.dumps(a_policy().to_dict()))
    with pytest.raises(ConfigurationError):
        Policy.from_dict(spoil(data, how))


def studied(policy: Policy, seed: int = 0) -> Policy:
    """``policy`` after a round on made-up steps."""
    dice = np.random.default_rng(seed)
    steps = 64
    policy.study(
        Played(
            pictures=pictures(steps, seed)[None],
            moves=dice.integers(0, policy.moves, (1, steps)),
            chances=np.full((1, steps), -math.log(policy.moves)),
            worth=np.zeros((1, steps)),
            pay=(dice.random((1, steps)) < 0.2).astype(float),
            ended=np.zeros((1, steps), bool),
            after=np.zeros(1),
        ),
        dice,
        batch=32,
    )
    return policy


def test_a_network_with_moves_added_goes_on_from_what_it_knew() -> None:
    """T-1267."""
    old = studied(a_policy(5))
    before = json.dumps(old.to_dict())
    new = old.wider([(1, 3), (4,)])
    seen = pictures(6, 9)
    (was, was_worth), (logs, worth) = old.look(seen), new.look(seen)
    assert (new.moves, new.steps, new.shape) == (7, 64, old.shape)
    assert worth == pytest.approx(was_worth, abs=1e-6)
    # The old moves are as likely against each other as they were ...
    assert logs[:, :5] - logs[:, :1] == pytest.approx(was - was[:, :1], abs=1e-4)
    # ... and a new one is between those it is like, or as likely as the one.
    assert logs[:, 5] == pytest.approx((logs[:, 1] + logs[:, 3]) / 2, abs=1e-4)
    assert logs[:, 6] == pytest.approx(logs[:, 4], abs=1e-4)
    left_alone = json.dumps(old.to_dict()) == before  # (a long text: no showing how it differs)
    assert left_alone
    after = studied(new, 1)  # it learns on, and is saved
    left_alone = json.dumps(old.to_dict()) == before
    assert after.steps == 128 and left_alone
    assert (after.look(seen)[0] != logs).any()
    again = Policy.from_dict(json.loads(json.dumps(after.to_dict())))
    assert (again.look(seen)[0] == after.look(seen)[0]).all()


def test_what_the_steps_before_say_goes_to_the_new_moves_too() -> None:
    """The run of its slopes (Adam's) is each new move's as it is of those it is like."""
    old = studied(a_policy(5))
    new = old.wider([(1, 3)])
    for part in ("_slow", "_square"):
        had, has = getattr(old, part)["moves"], getattr(new, part)["moves"]
        assert has[:, 5] == pytest.approx((had[:, 1] + had[:, 3]) / 2)
        assert (getattr(new, part)["hidden"] == getattr(old, part)["hidden"]).all()
    assert new._times == old._times


@pytest.mark.parametrize("likes", [[()], [(5,)], [(-1,)]])
def test_a_new_move_must_be_like_one_there_is(likes: list[tuple[int, ...]]) -> None:
    with pytest.raises(ConfigurationError):
        a_policy(5).wider(likes)
