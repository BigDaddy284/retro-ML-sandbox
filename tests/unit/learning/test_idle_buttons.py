"""T-1230: a brain that is told which buttons are idle chooses among moves that differ.

Every button of the pad is in the AI's moves alone and with each direction. On the free
console game six of seven do nothing, so 30 of the 40 moves were copies of another, and
most of what the AI tried and learned was spread over them.
"""

from __future__ import annotations

from random import Random

import numpy as np
import pytest

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.learning import (
    PICTURE_SIZE,
    ActionSpace,
    DQNConfig,
    DQNLearner,
    Learner,
    QLearningAgent,
    ScreenConfig,
    ScreenLearner,
    Settings,
    Sight,
    State,
)

# As the screen network's own tests learn their toy problems (T-1055).
TOY = ScreenConfig(
    hidden=(32, 16), batch_size=8, warmup=8, target_sync=20, learning_rate=0.002, memory=200
)
PAD = ("a", "b", "x", "up", "down", "left", "right")
CALM = Settings(epsilon=0.0, epsilon_min=0.0, rebound=0.0)
TRYING = Settings(epsilon=1.0, epsilon_min=1.0, epsilon_decay=1.0, rebound=0.0)
SMALL = dict(hidden=(8,), batch_size=4, warmup=4, target_sync=5, learning_rate=0.005)


def state(n: int) -> State:
    """A situation any of the brains can read."""
    shade = bytes([20 + 150 * n]) * PICTURE_SIZE
    return State((("x", n),), Sight(shade, shade, 0))


A, B = state(0), state(1)


def moves(*idle: str) -> ActionSpace:
    space = ActionSpace.from_buttons(PAD)
    space.rest(idle)
    return space


BRAINS = {
    "table": lambda space, settings: QLearningAgent(space, settings, seed=1),
    "network": lambda space, settings: DQNLearner(
        space, settings, seed=1, config=DQNConfig(**SMALL)
    ),
    "screen": lambda space, settings: ScreenLearner(space, settings, seed=1, config=TOY),
}
brains = pytest.mark.parametrize("make", BRAINS.values(), ids=BRAINS)


# ------------------------------------------------------------ the moves


def test_the_moves_that_differ() -> None:
    space = moves("a", "x")
    assert space.idle == {"a", "x"}
    assert [space[i].label for i in space.live] == [
        *("do nothing", "b", "up", "down", "left", "right"),
        *("up + b", "down + b", "left + b", "right + b"),
    ]
    for index in range(len(space)):
        stands = space.stands_for(index)
        assert space[stands].buttons == space[index].buttons - {"a", "x"}
        assert (stands == index) == (index in space.live)
    # Told something else, it forgets what it was told before.
    space.rest(["b"])
    assert space.idle == {"b"} and space.index_of(["a"]) in space.live
    space.rest(())
    assert space.idle == frozenset() and space.live == tuple(range(len(space)))
    with pytest.raises(ConfigurationError):
        space.stands_for(len(space))


def test_the_same_moves_whatever_is_idle() -> None:
    plain, space = moves(), moves("a", "x")
    assert space == plain and hash(space) == hash(plain) and len(space) == len(plain)
    assert space.to_dict() == plain.to_dict()
    assert ActionSpace.from_dict(space.to_dict()).idle == frozenset()
    space.tap(["b"])
    wider = space.with_diagonals()
    assert wider is not space and wider.idle == {"a", "x"} and wider.tapped == {"b"}
    assert wider.index_of(["up", "left", "b"]) in wider.live
    assert wider.index_of(["up", "left", "a"]) not in wider.live


@pytest.mark.parametrize("bad", ["a", ["left"], ["fly"], [3], ["a", "down"]])
def test_what_cannot_be_idle(bad: object) -> None:
    space = moves("x")
    with pytest.raises(ConfigurationError):
        space.rest(bad)  # type: ignore[arg-type]
    assert space.idle == {"x"}  # as it was


def test_a_move_with_nothing_to_stand_for_stays() -> None:
    # No move is "nothing" here, and none is left alone.
    space = ActionSpace([{"a"}, {"left"}, {"left", "a"}, {"right", "a"}])
    space.rest(["a"])
    assert space.live == (0, 1, 3) and space.stands_for(2) == 1


def test_tries_are_of_moves_that_differ() -> None:
    space, rng = moves("a", "x"), Random(1)
    live = set(space.live)
    assert {space.sample(rng) for _ in range(400)} == live
    left, left_a = space.index_of(["left"]), space.index_of(["left", "a"])
    assert space.near(left) == (space.index_of(["left", "b"]),)
    assert {space.sample_near(rng, left) for _ in range(400)} == live
    # Around a move with an idle button: near the move it stands for, half of the time.
    around = [space.sample_near(rng, left_a) for _ in range(400)]
    assert set(around) == live and around.count(space.index_of(["left", "b"])) > 150
    space.rest(())  # asked before, and not kept from then
    assert left_a in space.near(left)


def test_with_nothing_idle_every_draw_is_as_it_was() -> None:
    space, one, two = moves(), Random(7), Random(7)
    near = space.near(3)
    for _ in range(50):
        assert space.sample(one) == two.randrange(len(space))
        want = two.choice(near) if near and two.random() < 0.5 else two.randrange(len(space))
        assert space.sample_near(one, 3) == want


# ------------------------------------------------------------ the brains


class Spied:
    """Stands for a network: every situation is worth the same row; notes each training."""

    def __init__(self, row: list[float]) -> None:
        self.row = row
        self.told: list[tuple[np.ndarray, np.ndarray]] = []

    def forward(self, x: np.ndarray) -> np.ndarray:
        return np.tile(np.array(self.row), (len(x), 1))

    def train_step(self, x: np.ndarray, targets: np.ndarray, mask: np.ndarray) -> float:
        self.told.append((targets, mask))
        return 0.0

    def load_from(self, other: object) -> None:
        pass


def worth(brain: Learner, **values: float) -> None:
    """Every situation is worth this much to the brain by these buttons, others nothing."""
    row = [0.0] * len(brain.space)
    for name, value in values.items():
        row[brain.space.index_of(name.split("_"))] = value
    if isinstance(brain, QLearningAgent):
        brain.table.row(A)[:] = row
    else:
        brain._net = brain._target = Spied(row)


def teach(brain: Learner, move: int, reward: float, times: int = 300) -> None:
    for _ in range(times):
        brain.learn(A, move, reward, B, True)


@brains
def test_a_dead_move_is_never_chosen_whatever_it_is_worth(make) -> None:  # type: ignore[no-untyped-def]
    space = moves()
    brain = make(space, CALM)
    dead, best = space.index_of(["x"]), space.index_of(["left", "b"])
    brain.learn(A, best, 0.0, A, True)  # a situation it knows
    worth(brain, x=5.0, left_a=4.0, left_b=2.0)
    assert brain.greedy(A) == dead == brain.choose(A)
    assert set(brain.policy().values()) <= {dead}
    space.rest(["a", "x"])
    assert brain.greedy(A) == best == brain.choose(A)
    assert set(brain.policy().values()) <= {best}
    space.rest(["a"])  # x is alive after all
    assert brain.greedy(A) == dead


@brains
def test_every_try_is_of_a_live_move(make) -> None:  # type: ignore[no-untyped-def]
    space = moves("a", "x")
    brain = make(space, TRYING)
    assert {brain.choose(A) for _ in range(600)} == set(space.live)
    # Nor is one picked among moves worth the same, when it tries nothing.
    calm = make(space, CALM)
    assert {calm.choose(state(1)) for _ in range(200)} <= set(space.live)


@brains
def test_a_step_with_an_idle_button_teaches_the_move_it_stands_for(make) -> None:  # type: ignore[no-untyped-def]
    space = moves("a", "x")
    brain = make(space, CALM)
    pressed, stands = space.index_of(["left", "x"]), space.index_of(["left"])
    teach(brain, pressed, 3.0)
    paid = 3.0 * (TOY.reward_scale if isinstance(brain, ScreenLearner) else 1.0)
    assert brain.values(A)[stands] == pytest.approx(paid, rel=0.05)
    assert brain.values(A)[pressed] != pytest.approx(paid, rel=0.05)
    # What it says of the step is what that move is worth now.
    said = brain.learn(A, pressed, 3.0, B, True)
    assert said == brain.values(A)[stands] != brain.values(A)[pressed]


def test_the_table_looks_ahead_to_live_moves_only() -> None:
    space = moves()
    brain = QLearningAgent(
        space, Settings(alpha=1.0, gamma=0.5, epsilon=0.0, epsilon_min=0.0), seed=1
    )
    brain.learn(B, space.index_of(["x"]), 8.0, A, True)
    brain.learn(B, space.index_of(["b"]), 2.0, A, True)
    left = space.index_of(["left"])
    assert brain.learn(A, left, 0.0, B) == 4.0  # half of what x pays there
    space.rest(["x"])
    assert brain.learn(A, left, 0.0, B) == 1.0  # half of what b pays


@pytest.mark.parametrize("kind", ["network", "screen"])
def test_the_networks_look_ahead_and_back_over_live_moves_only(kind: str) -> None:
    space = moves()
    brain = BRAINS[kind](space, Settings(gamma=0.5, epsilon=0.0, epsilon_min=0.0))
    scale = brain._config.reward_scale if kind == "screen" else 1.0
    row = [0.0] * len(space)
    row[space.index_of(["x"])], row[space.index_of(["b"])] = 8.0, 2.0
    net = Spied(row)
    brain._net = brain._target = net
    pressed, stands = space.index_of(["left", "x"]), space.index_of(["left"])
    for _ in range(10):
        brain.learn(A, pressed, 1.0, B)
    targets, mask = net.told[-1]
    assert np.flatnonzero(mask.any(axis=0)).tolist() == [pressed]
    assert targets[:, pressed] == pytest.approx(1.0 * scale + 4.0)
    # Told it is idle: the same steps, from memory, are of the move without it.
    space.rest(["x"])
    brain._train_batch()
    targets, mask = net.told[-1]
    assert np.flatnonzero(mask.any(axis=0)).tolist() == [stands]
    assert targets[:, stands] == pytest.approx(1.0 * scale + 1.0)
