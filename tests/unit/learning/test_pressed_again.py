"""T-1110: buttons the game wants pressed again and again.

On Airstriker (the real-game bench) holding fire scores nothing: the game fires
once a press. The action space can be told which buttons are pressed again and
again; every place that plays the AI's moves then presses them so.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from hypothesis import given
from hypothesis import strategies as st

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.emulator.fake.toy_racer import BUTTONS
from retro_ai_lab.learning import ActionSpace
from retro_ai_lab.services.observer import ButtonsHeld
from retro_ai_lab.training import earned, trial
from retro_ai_lab.training.moments import Moments
from retro_ai_lab.understanding.knowledge import VariableKind
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import FRAMES, Lab
from tests.unit.training.test_last_chance_in_a_go import SIX
from tests.unit.training.test_rises_asked import go as going

lab = going_back.lab  # the practice hopper behind the real services (pytest fixture)

SPACE = ActionSpace.from_buttons(BUTTONS)


def fresh() -> ActionSpace:
    return ActionSpace.from_buttons(BUTTONS)


def pressed_on_the_pad(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> list[frozenset[str]]:
    """What the practice console was told to hold, step by step, from now on."""
    seen: list[frozenset[str]] = []
    real = lab.adapter._do_step

    def step(frames: int, pressed: object, *rest: object, **kw: object) -> object:
        if pressed is not None:
            seen.append(frozenset(b.name for b in pressed))  # type: ignore[attr-defined]
        return real(frames, pressed, *rest, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(lab.adapter, "_do_step", step)
    return seen


def test_a_new_space_presses_nothing_again_and_again() -> None:
    space = fresh()
    assert space.tapped == frozenset()
    for action in space:
        assert space.pressed(action.index) == action.buttons
        assert space.pressed(action.index, action.buttons) == action.buttons
    moves = [space.index_of(["right", "a"])] * 4 + [space.index_of(["a"])]
    assert space.presses(moves) == [space.buttons_for(m) for m in moves]
    assert space.presses([]) == []


def test_what_it_is_told() -> None:
    space = fresh()
    before = space.to_dict()
    space.tap(["a"])
    assert space.tapped == frozenset({"a"})
    # The game's, not the space's: the same space, written down the same.
    assert space == SPACE and hash(space) == hash(SPACE)
    assert space.to_dict() == before
    assert ActionSpace.from_dict(space.to_dict()).tapped == frozenset()
    # Told again, it replaces what was told; told nothing, nothing is tapped.
    space.tap({"b", "a"})
    assert space.tapped == frozenset({"a", "b"})
    space.tap(())
    assert space.tapped == frozenset()
    # Only buttons its moves hold; nothing else, and no nonsense.
    space.tap(["a"])
    for bad in (["start"], ["a", "x"], "a", [1], None):
        with pytest.raises((ConfigurationError, TypeError)):
            space.tap(bad)  # type: ignore[arg-type]
    assert space.tapped == frozenset({"a"})
    with pytest.raises(ConfigurationError):
        space.pressed(len(space))
    with pytest.raises(ConfigurationError):
        space.pressed(0, "a")
    with pytest.raises(ConfigurationError):
        space.presses([0, len(space)])


def test_a_tapped_button_is_pressed_on_every_other_step() -> None:
    space = fresh()
    space.tap(["a"])
    right_a, a, right, b_up = (
        space.index_of(["right", "a"]),
        space.index_of(["a"]),
        space.index_of(["right"]),
        space.index_of(["up", "b"]),
    )
    ra = frozenset({"right", "a"})
    r = frozenset({"right"})
    # Pressed, let go, pressed: the direction held all along.
    assert space.presses([right_a] * 5) == [ra, r, ra, r, ra]
    # Another move that holds it carries on where the last left off.
    assert space.presses([right_a, a, a]) == [ra, frozenset(), frozenset({"a"})]
    # A step without it lets it go: the next press is a fresh one.
    assert space.presses([right_a, right, right_a]) == [ra, r, ra]
    # Buttons not told are held every step, beside it or not.
    assert space.presses([b_up] * 3) == [frozenset({"up", "b"})] * 3
    assert space.pressed(right_a, {"a", "b"}) == r
    assert space.pressed(right_a, {"b"}) == ra
    space.tap(["a", "b"])
    both = space.index_of(["up", "b"])
    assert space.presses([both] * 3) == [
        frozenset({"up", "b"}),
        frozenset({"up"}),
        frozenset({"up", "b"}),
    ]


@given(
    st.lists(st.integers(0, len(SPACE) - 1), max_size=40),
    st.sets(st.sampled_from(["a", "b"])),
)
def test_presses_any_list(moves: list[int], told: set[str]) -> None:
    space = fresh()
    space.tap(told)
    out = space.presses(moves)
    assert len(out) == len(moves)
    before: frozenset[str] = frozenset()
    for move, now in zip(moves, out, strict=True):
        buttons = space.buttons_for(move)
        assert now <= buttons
        for name in buttons:
            # Held every step unless told; told, pressed exactly when not before.
            assert (name in now) == (name not in told or name not in before)
        before = now
    assert space.presses(moves) == out  # the same list presses the same


def test_a_go_presses_it_again_and_again(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    lab.teach()
    lab.space.tap(["b"])
    held_said: list[frozenset[str]] = []
    lab.bus.subscribe(ButtonsHeld, lambda e: held_said.append(e.buttons))
    r = lab.runner()
    r.begin()
    pad = pressed_on_the_pad(lab, monkeypatch)
    right_b = lab.move("right", "b")
    lab.agent.script.extend([right_b] * 4 + [lab.move("b")] + [right_b] * 2)
    lasts = []
    for _ in range(8):
        assert r.step()
        lasts.append(r.last_buttons)
    rb, rt, b = frozenset({"right", "b"}), frozenset({"right"}), frozenset({"b"})
    # Then it keeps walking right, the script done.
    assert pad == [rb, rt, rb, rt, b, rt, rb, rt]
    assert held_said[-8:] == pad and lasts == pad


def test_a_go_put_back_presses_what_a_try_presses(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab.space.tap(["b"])
    r = going(lab, None, moments=Moments(SIX))
    right_b = lab.move("right", "b")
    lab.agent.script.extend([right_b] * 25)
    for _ in range(25):  # ends on a step that pressed b, so a moment was made after it
        assert r.step()
    moment = r.moments.kept[-1]  # type: ignore[union-attr]
    assert moment.step == 20
    moves = [right_b, right_b, lab.move("b"), right_b, lab.move("right")]
    pad = pressed_on_the_pad(lab, monkeypatch)
    r.go_back(moment, moves)
    for _ in moves:
        assert r.step()
    by_go, pad[:] = list(pad), []
    trial.play(lab.connection, moment.slot, moves, lab.space, frames_per_step=FRAMES, lives=())
    assert by_go == pad == lab.space.presses(moves)
    assert pad[0] == frozenset({"right", "b"})  # nothing held before: a fresh press


@pytest.fixture
def value(lab: Lab) -> Iterator[object]:
    lab.teach()
    lives = lab.knowledge.best(VariableKind.LIVES)
    assert lives is not None
    yield lives


def test_the_tries_and_the_questions_press_so(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, value: object
) -> None:
    lab.adapter.save_state("from")
    right_b, b = lab.move("right", "b"), lab.move("b")
    moves = [right_b, right_b, b, b, lab.move("left"), right_b]
    plain = [lab.space.buttons_for(m) for m in moves]
    pad = pressed_on_the_pad(lab, monkeypatch)
    for told in ((), ("b",)):
        lab.space.tap(told)
        want = lab.space.presses(moves)
        assert (want == plain) == (not told)
        pad.clear()
        trial.play(lab.connection, "from", moves, lab.space, frames_per_step=FRAMES, lives=())
        assert pad == want
        pad.clear()
        earned.ends(lab.connection, "from", moves, lab.space, frames_per_step=FRAMES, value=value)  # type: ignore[arg-type]
        assert pad == want
        pad.clear()
        earned.falls(lab.connection, "from", moves, lab.space, frames_per_step=FRAMES, value=value)  # type: ignore[arg-type]
        assert pad == want
