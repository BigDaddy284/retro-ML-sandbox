"""T-1232: the searches from a saved moment try only moves that differ.

They went through every move of the pad: with six buttons that do nothing, 30 of 40 plays
were copies of another, and the time a search may take ran out on them.
"""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from retro_ai_lab.learning.actions import ActionSpace
from retro_ai_lab.training import chance, earned, episode, keep
from retro_ai_lab.training.chance import last_chance
from retro_ai_lab.training.earned import Fall, Rise, fell_anyway, rose_anyway
from retro_ai_lab.training.keep import keep_life
from retro_ai_lab.training.trial import Outcome
from retro_ai_lab.training.ways import changes
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import Lab, steps
from tests.unit.training.test_pause_over_a_lost_life import AHEAD, ASKED_AT, Plays, paused
from tests.unit.training.test_trial import FRAMES, LIVES, SPOT

lab = going_back.lab  # the practice game behind the real services (pytest fixture)

LENGTH = 20


@pytest.fixture
def pad() -> ActionSpace:
    space = ActionSpace.from_buttons(("up", "down", "left", "right", "a", "b"))
    space.rest(["a"])
    return space


def test_near_and_other_moves(pad: ActionSpace) -> None:
    right, right_a = pad.index_of(["right"]), pad.index_of(["right", "a"])
    right_b = pad.index_of(["right", "b"])
    assert pad.near(right_a) == pad.near(right) == (right_b,)
    want = (right_b, *(m for m in pad.live if m not in (right, right_b)))
    assert pad.others(right) == pad.others(right_a) == want
    pad.rest(())
    assert right in pad.near(right_a) and right in pad.others(right_a)
    assert sorted((right_a, *pad.others(right_a))) == list(range(len(pad)))


def test_the_last_chance(pad: ActionSpace, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[int, ...]] = []

    def play(c: object, s: str, moves: Sequence[int], *a: object, **kw: object) -> Outcome:
        calls.append(tuple(moves))
        return Outcome(steps=LENGTH, lost=True, ground=0)

    monkeypatch.setattr(chance, "play", play)
    made = pad.index_of(["right", "a"])
    trace = [made] * LENGTH
    kw = {"frames_per_step": FRAMES, "lives": [LIVES]}
    assert last_chance(object(), SPOT, trace, pad, **kw) is not None  # type: ignore[arg-type]
    tried = {move for moves in calls[1:] for move in moves} - {made}
    assert tried == set(pad.others(made))


def test_a_rise_and_a_fall(pad: ActionSpace, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def ends(c: object, s: str, moves: Sequence[int], *a: object, **kw: object) -> tuple[int, int]:
        calls.append(moves[0])
        return 0, 1

    def falls(c: object, s: str, moves: Sequence[int], *a: object, **kw: object) -> object:
        calls.append(moves[0])
        return (3, 9), None

    monkeypatch.setattr(earned, "ends", ends)
    monkeypatch.setattr(earned, "falls", falls)
    made = pad.index_of(["right", "a"])
    kw = {"frames_per_step": FRAMES, "value": LIVES}
    others = pad.others(made)
    rise = rose_anyway(object(), SPOT, [made] * 8, pad, **kw)  # type: ignore[arg-type]
    assert rise == Rise(True, 1 + len(others)) and tuple(calls) == (made, *others)
    calls.clear()
    fall = fell_anyway(object(), SPOT, 8, pad, **kw)  # type: ignore[arg-type]
    assert fall == Fall(True, len(pad.live)) and tuple(calls) == pad.live


def test_moves_by_chance_and_small_changes(
    pad: ActionSpace, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[int, ...]] = []

    def play(c: object, s: str, moves: Sequence[int], *a: object, **kw: object) -> Outcome:
        calls.append(tuple(moves))
        return Outcome(steps=LENGTH, lost=True, ground=0)

    monkeypatch.setattr(keep, "play", play)
    made = pad.index_of(["right", "a"])
    trace = [made] * LENGTH
    kw = {"frames_per_step": FRAMES, "lives": [LIVES], "carry_on": 40, "seed": 1, "tries": 60}
    keep_life(object(), SPOT, trace, pad, **kw)  # type: ignore[arg-type]
    assert {m for moves in calls for m in moves[LENGTH:]} == set(pad.live)
    assert {change.move for change in changes(trace, pad)} == set(pad.near(made))


def test_the_pause_asks_with_a_move_that_differs(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    r, _ = paused(lab)
    r.begin()
    steps(r, ASKED_AT)
    a = lab.move("a")
    lab.space.rest(["a"])
    monkeypatch.setattr(r, "_plain_move", lambda: a)
    lost = Outcome(steps=5, lost=True, ground=0)
    plays = Plays(monkeypatch, [lost, lost])
    assert episode.play is plays
    assert r.step()
    first, second = plays.made
    assert first == (a,) * (2 * AHEAD)
    # Holding nothing is what this move comes to: the other one must be another.
    assert second[0] in lab.space.live and second[0] != lab.move()
