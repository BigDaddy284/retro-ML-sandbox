"""T-1229: in a race each AI taps the buttons the game wants tapped.

Which buttons a game wants pressed again and again is the game's, found out in training
(T-1112) and told to the training's own moves. A saved AI in a race has moves of its own,
which nobody told: it held a fire button that fires once a press.
"""

from __future__ import annotations

from collections.abc import Iterable

import pytest

from retro_ai_lab.core import Button, StepResult
from retro_ai_lab.learning import ActionSpace, QLearningAgent, Settings, State
from retro_ai_lab.training import TrainingService
from retro_ai_lab.training.held import Held
from tests.unit.training import test_race_sees_the_screen as race
from tests.unit.training.test_going_back_in_training import Lab

lab = race.lab  # the practice game behind the real services (pytest fixture)


class Fires(QLearningAgent):
    """An AI with moves of its own, as a saved one has, that makes one of them always."""

    def __init__(self, buttons: Iterable[str], move: Iterable[str]) -> None:
        space = ActionSpace.from_buttons(list(buttons))
        super().__init__(space, Settings(), seed=1)
        self.move = space.index_of(move)

    def greedy(self, state: State) -> int:
        return self.move


def told(t: TrainingService, *buttons: str) -> None:
    """The game has said so often enough that one press of these does it all."""
    assert t._holding is not None
    for button in buttons:
        for _ in range(3):
            t._holding.told(button, Held.ONCE)


def presses(
    lab: Lab, t: TrainingService, entrants: list[Fires], monkeypatch: pytest.MonkeyPatch
) -> list[list[bool]]:
    """Whether b was down at each of the first steps of each entrant's go."""
    adapter = lab.connection.adapter
    step, down = adapter.step, []

    def noted(
        frames: int = 1, *, pressed: Iterable[Button] | None = None, **kw: object
    ) -> StepResult:
        if pressed is not None:
            pressed = tuple(pressed)
            down.append("b" in {b.name for b in pressed})
        return step(frames, pressed=pressed, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(adapter, "step", noted)
    out = []
    for n, entrant in enumerate(entrants):
        down.clear()
        t.compete([(str(n), entrant)], goes=1, max_steps=8)
        out.append(down[:8])
    return out


def test_an_ai_with_moves_of_its_own_taps(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    t = race.trained(lab, monkeypatch)
    told(t, "b")
    ais = [Fires(("a", "b", "left", "right"), ["b"]) for _ in range(2)]
    first, second = presses(lab, t, ais, monkeypatch)
    assert first == second == [True, False] * 4


def test_nothing_is_tapped_that_the_game_did_not_say(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = race.trained(lab, monkeypatch)
    ai = Fires(("a", "b", "left", "right"), ["b"])
    ai.space.tap(["b"])  # told so by some other game
    assert presses(lab, t, [ai], monkeypatch) == [[True] * 8]


def test_a_button_an_ai_has_no_move_for_is_left_out(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = race.trained(lab, monkeypatch)
    told(t, "a", "b")
    ai = Fires(("b", "left", "right"), ["b"])
    assert presses(lab, t, [ai], monkeypatch) == [[True, False] * 4]
    assert ai.space.tapped == {"b"}


def test_the_training_s_own_moves_are_as_they_were(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = race.trained(lab, monkeypatch)
    told(t, "b")
    assert t.space is not None
    before = t.space.tapped
    t.compete([("A", Fires(("a", "b", "left", "right"), ["b"]))], goes=1, max_steps=8)
    assert t.space.tapped == before
