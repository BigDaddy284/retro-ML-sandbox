"""T-1235: the network brain has an input for each firing line."""

from __future__ import annotations

from random import Random
from typing import Any

import numpy as np
import pytest

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.learning import ActionSpace, FeatureMap, State
from retro_ai_lab.learning.dqn import DQNConfig, DQNLearner
from retro_ai_lab.learning.features import LINE_SEAT, LINES
from retro_ai_lab.learning.network import Network

# The way each line points, as the buttons that point there: line 1 is right, then round.
WAYS = (
    {"right"},
    {"right", "up"},
    {"up"},
    {"left", "up"},
    {"left"},
    {"left", "down"},
    {"down"},
    {"right", "down"},
)
FIRES = ("a", "b")


def seen(line: int, *others: tuple[str, int]) -> State:
    return State((*others, (LINE_SEAT, line)))


def moves() -> ActionSpace:
    ways = [frozenset(w) for w in WAYS]
    alone = [frozenset(), *(frozenset({f}) for f in FIRES)]
    return ActionSpace([*alone, *ways, *(w | {f} for w in ways for f in FIRES)])


def learner(**config: Any) -> DQNLearner:
    return DQNLearner(moves(), seed=1, config=DQNConfig(width=4, hidden=(8,), **config))


# ------------------------------------------------------------ the map


def test_each_line_sets_its_own_input() -> None:
    fm = FeatureMap(width=2, lines=LINES)
    assert fm.size == 6 + LINES and fm.lines == LINES
    for line in range(1, LINES + 1):
        block = fm.vector(seen(line, ("lane", 1)))[6:]
        assert block.tolist() == [float(n == line) for n in range(1, LINES + 1)]
        # The number is there as before, for the seat itself.
        assert fm.vector(seen(line, ("lane", 1)))[3] == 1.0


@pytest.mark.parametrize("line", [0, -1, LINES + 1])
def test_no_line_sets_none(line: int) -> None:
    fm = FeatureMap(width=2, lines=LINES)
    assert not fm.vector(seen(line))[3:].any()  # nor the slot before the block
    assert not fm.vector(State((("lane", 3),)))[6:].any()


def test_a_line_is_told_when_every_slot_is_taken() -> None:
    fm = FeatureMap(width=1, lines=LINES)
    row = fm.vector(State((("lane", 3), (LINE_SEAT, 2))))
    assert fm.dropped == 1 and row[3:].tolist() == [0, 1, 0, 0, 0, 0, 0, 0]


def test_a_map_without_lines_is_as_it_was() -> None:
    fm = FeatureMap(width=2)
    assert fm.lines == 0 and fm.size == 6
    assert fm.vector(seen(3)).tolist() == pytest.approx([1, 3 / 8, 3 / 24, 0, 0, 0])
    assert "lines" not in fm.to_dict()
    for bad in (-1, True, 1.5):
        with pytest.raises(ConfigurationError, match="lines"):
            FeatureMap(width=2, lines=bad)  # type: ignore[arg-type]


def test_a_map_with_lines_is_saved_and_an_older_one_gets_them() -> None:
    fm = FeatureMap(width=2, lines=LINES)
    fm.vector(seen(3, ("lane", 1)))
    again = FeatureMap.from_dict(fm.to_dict())
    assert again.lines == LINES and again.to_dict() == fm.to_dict()
    old = FeatureMap(width=2)
    before = old.vector(seen(3, ("lane", 1)))
    old.add_lines(LINES)
    after = old.vector(seen(3, ("lane", 1)))  # not the row kept from before
    assert old.size == 6 + LINES and after[:6].tolist() == before.tolist()
    assert after[6:].tolist() == [0, 0, 1, 0, 0, 0, 0, 0]


# ------------------------------------------------------------ the network


def test_added_inputs_change_no_answer_and_training_goes_on() -> None:
    net, same = Network((3, 5, 2), seed=4), Network((3, 5, 2), seed=4)
    x, t = np.array([[1.0, -2.0, 0.5]]), np.array([[1.0, 0.0]])
    for _ in range(3):
        net.train_step(x, t)
        same.train_step(x, t)
    net.add_inputs(2)
    assert net.sizes == (5, 5, 2) and net.steps == 3
    assert np.allclose(net.forward([[1.0, -2.0, 0.5, 7.0, 7.0]]), same.forward(x))
    wide = np.array([[1.0, -2.0, 0.5, 0.0, 0.0]])
    for _ in range(3):  # the optimiser carries on too
        net.train_step(wide, t)
        same.train_step(x, t)
    assert np.allclose(net.forward(wide), same.forward(x))
    before = net.forward([[0.0, 0.0, 0.0, 1.0, 0.0]])
    for _ in range(20):
        net.train_step([[1.0, -2.0, 0.5, 1.0, 0.0]], [[5.0, -5.0]])
    assert not np.allclose(net.forward([[0.0, 0.0, 0.0, 1.0, 0.0]]), before)
    assert Network.from_dict(net.to_dict()).sizes == (5, 5, 2)
    for bad in (0, -1, True):
        with pytest.raises(ConfigurationError, match="inputs"):
            net.add_inputs(bad)


# ------------------------------------------------------------ the brain


def test_a_game_with_no_firing_line_is_learned_as_before() -> None:
    brain = learner()
    assert brain.features.lines == LINES
    plain = Network((12, 8, len(brain.space)), seed=Random(1).getrandbits(32))
    states = [State((("lane", n), ("speed", 3 - n))) for n in range(4)]
    rows = brain.features.batch(states)
    assert np.allclose(brain.network.forward(rows), plain.forward(rows[:, :12]))


def practise(brain: DQNLearner, steps: int, seed: int) -> float:
    """Enemies turn up on lines among other values that say nothing; a shot along the
    line hits half the time. The share of the lines the brain then shoots along."""
    rng = Random(seed)

    def state(line: int) -> State:
        return seen(line, *((f"v{n}", rng.randint(-8, 12)) for n in range(18)))

    def along(action: int, line: int) -> bool:
        held = brain.space[action].buttons
        return bool(line) and bool(held & set(FIRES)) and held - set(FIRES) == WAYS[line - 1]

    line = rng.randint(0, LINES)
    here = state(line)
    for _ in range(steps):
        action = brain.choose(here)
        paid = 5.0 if along(action, line) and rng.random() < 0.5 else 0.0
        line = rng.randint(0, LINES)
        after = state(line)
        brain.learn(here, action, paid, after)
        here = after
    tries = [n % LINES + 1 for n in range(400)]
    return sum(along(brain.greedy(state(n)), n) for n in tries) / len(tries)


def test_the_brain_learns_to_shoot_along_the_line() -> None:
    assert practise(DQNLearner(moves(), seed=0), 3000, seed=0) >= 0.35


def test_a_brain_saved_before_keeps_what_it_learned_and_gets_the_inputs() -> None:
    brain = learner()
    states = [seen(n, ("lane", n)) for n in range(5)]
    for n in range(60):
        brain.learn(states[n % 4], n % len(brain.space), float(n % 3), states[n % 4 + 1])
    data = brain.to_dict()
    again = DQNLearner.from_dict(data)
    assert again.features.lines == LINES
    assert [again.values(s) for s in states] == [brain.values(s) for s in states]
    # As one from before was saved: no lines in the map, and no inputs for them.
    old = {**data, "features": {k: v for k, v in data["features"].items() if k != "lines"}}
    for name in ("network", "target"):
        net = data[name]
        cut = {k: [net[k][0][:12], *net[k][1:]] for k in ("weights",)}
        moments = {k: [net[k][0][:12], *net[k][1:]] for k in ("adam_m", "adam_v")}
        old[name] = {**net, "sizes": [12, *net["sizes"][1:]], **cut, **moments}
    back = DQNLearner.from_dict(old)
    assert back.features.lines == LINES and back.network.sizes == brain.network.sizes
    lane = State((("lane", 2),))
    assert back.values(lane) == pytest.approx(brain.values(lane))
    assert back.updates == brain.updates
    bare = DQNLearner.from_dict({k: v for k, v in old.items() if k != "features"})
    assert bare.features.lines == LINES and bare.network.sizes == brain.network.sizes
    back.learn(states[0], 1, 5.0, states[1])  # and it learns on
    assert DQNLearner.from_dict(back.to_dict()).values(lane) == back.values(lane)
    with pytest.raises(ConfigurationError):  # a network that fits neither is refused
        DQNLearner.from_dict({**old, "features": {**old["features"], "width": 5}})
