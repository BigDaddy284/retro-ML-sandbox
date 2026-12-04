"""T-1114: a go follows the life count when the AI changes its mind in the middle of it.

The go chose what it counts lives on at its start, while the rewards' "Losing a life"
follows the AI's best guess the moment it changes: on Boss's PC, Batman's goes were
charged 16 lives while 2 were counted, and a guess dropped as a timer in the middle
of a Kung Fu go was still counted on to its end.
"""

from __future__ import annotations

import itertools
import logging

import pytest

from retro_ai_lab.rewards.suggestions import suggest_behaviours
from retro_ai_lab.services import DiscoveryUpdated
from retro_ai_lab.understanding import Evidence, Variable, VariableKind
from retro_ai_lab.understanding.events import EventKind
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import LAYOUT, Lab
from tests.unit.training.test_last_chance_in_a_go import LOG, said

lab = going_back.lab  # the practice hopper behind the real services (pytest fixture)

LIVES = VariableKind.LIVES
COUNTED = "Lives lost are counted on"


def go(lab: Lab, **kw: object) -> object:
    """A go that stands still on the practice hopper (nothing it does loses a life)."""
    lab.teach()
    lab.agent.script.extend([lab.move()] * 60)
    kw.setdefault("unstick_after", None)
    r = lab.runner(**kw)
    r.begin()
    return r


def watched(r: object) -> frozenset[str] | None:
    return r._signals.watched  # type: ignore[attr-defined]


def penalised(lab: Lab) -> list[str]:
    """The values "Losing a life" is suggested for."""
    return [
        b.trigger.variable_id
        for b in suggest_behaviours(lab.knowledge)
        if b.trigger.kind is EventKind.SETBACK and b.trigger.variable_id is not None
    ]


def step(r: object, lab: Lab, count: int = 1) -> None:
    """Steps, each checked: the go counts on the AI's best life count, and "Losing a
    life" is on the same one."""
    for _ in range(count):
        assert r.step()  # type: ignore[attr-defined]
        best = lab.knowledge.best(LIVES)
        assert best is not None
        assert watched(r) == frozenset({best.id})
        assert penalised(lab) == [best.id]


def heavier(lab: Lab, offset: int) -> Variable:
    v = lab.knowledge.propose(
        "ram", offset, kind=LIVES, name="Other lives", evidence=[Evidence("test", "", 12.0)]
    )
    lab.bus.publish(DiscoveryUpdated((v,), (), (), ()))
    return v


def test_a_new_best_count_is_followed_and_a_dropped_one_left(
    lab: Lab, caplog: pytest.LogCaptureFixture
) -> None:
    r = go(lab)
    first = lab.knowledge.best(LIVES)
    assert first is not None and first.offset == LAYOUT.lives
    step(r, lab, 3)
    lab.game._ram[LAYOUT.coins] = 3  # a byte the hopper leaves alone while it stands
    with caplog.at_level(logging.INFO, logger=LOG):
        other = heavier(lab, LAYOUT.coins)
        step(r, lab)
        assert watched(r) == frozenset({other.id})
        step(r, lab, 3)
    lines = [m for m in said(caplog) if m.startswith(COUNTED)]
    assert lines == [
        "Lives lost are counted on Other lives at ram[13], the AI's best life count and "
        "health guesses."
    ]
    # Dropped: the go goes back to the other at its next step.
    lab.knowledge.reject(other.id)
    lab.bus.publish(DiscoveryUpdated((), (lab.knowledge.get(other.id),), (), ()))
    step(r, lab)
    assert watched(r) == frozenset({first.id})


def test_the_value_set_aside_counts_no_life(lab: Lab) -> None:
    r = go(lab)
    step(r, lab, 3)
    lab.game._ram[LAYOUT.coins] = 3
    other = heavier(lab, LAYOUT.coins)
    step(r, lab, 2)
    lab.game._ram[LAYOUT.lives] -= 1  # the one set aside falls: no life lost
    step(r, lab, 2)
    lab.game._ram[LAYOUT.coins] -= 1  # the one counted on falls: a life lost
    step(r, lab, 2)
    lab.knowledge.reject(other.id)
    lab.bus.publish(DiscoveryUpdated((), (lab.knowledge.get(other.id),), (), ()))
    step(r, lab, 2)
    lab.game._ram[LAYOUT.coins] -= 1  # set aside again: no life lost
    step(r, lab, 2)
    lab.game._ram[LAYOUT.lives] -= 1  # counted on again: a life lost
    step(r, lab, 2)
    assert r.finish().setbacks == 2  # type: ignore[attr-defined]


def test_it_chooses_again_only_when_something_changed(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: set[str] = set()
    r = go(lab, watched_setbacks=lambda: frozenset(asked))
    chose: list[tuple[int, frozenset[str]]] = []
    real = r._watch_deaths  # type: ignore[attr-defined]

    def choosing(knowledge: object) -> None:
        chose.append((lab.knowledge.version, frozenset(asked)))
        real(knowledge)

    monkeypatch.setattr(r, "_watch_deaths", choosing)
    for _ in range(20):
        assert r.step()  # type: ignore[attr-defined]
    # Never twice from the same knowledge and penalties.
    assert all(a != b for a, b in itertools.pairwise(chose))
    versions = len(chose)
    for _ in range(5):
        assert r.step()  # type: ignore[attr-defined]
    assert len(chose) - versions <= 5
    # A person's penalty set in the middle of a go, with nothing else changed, is
    # counted on from the next step.
    coins = lab.knowledge.propose(
        "ram", LAYOUT.coins, kind=VariableKind.PROGRESS, evidence=[Evidence("test", "", 1.0)]
    )
    assert r.step()  # type: ignore[attr-defined]
    before = len(chose)
    asked.add(coins.id)
    assert r.step()  # type: ignore[attr-defined]
    assert len(chose) == before + 1 and watched(r) == frozenset({coins.id})
    asked.clear()
    assert r.step()  # type: ignore[attr-defined]
    assert watched(r) == frozenset({lab.knowledge.best(LIVES).id})  # type: ignore[union-attr]
