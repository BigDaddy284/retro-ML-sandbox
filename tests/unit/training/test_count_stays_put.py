"""T-1174: in a go, the value lives are counted on keeps its place against a guess no
better, and "Losing a life" stays on the same value.

On Boss's PC the count moved between guesses otherwise alike by the address alone
(Arkanoid's ram[13] gave way and came back so), and each move throws away the lives
counted so far in the go.
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.services import DiscoveryUpdated
from retro_ai_lab.understanding import Evidence, VariableKind
from retro_ai_lab.understanding.knowledge import COUNTED_ON, counted_on, played_words
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_count_followed import go, heavier, step, watched
from tests.unit.training.test_going_back import LAYOUT, SURE, Lab
from tests.unit.training.test_last_chance_in_a_go import LOG, said

lab = going_back.lab  # the practice hopper behind the real services (pytest fixture)

LIVES = VariableKind.LIVES


def marked(lab: Lab) -> set[str]:
    return {v.id for v in lab.knowledge if any(e.kind == COUNTED_ON for e in v.evidence)}


def alike(lab: Lab) -> str:
    """A lives guess as sure as the practice game's own, earlier in memory: the
    address alone would put it first."""
    assert LAYOUT.on_ground < LAYOUT.lives
    v = lab.knowledge.propose("ram", LAYOUT.on_ground, kind=LIVES, name="Rival", evidence=SURE)
    lab.bus.publish(DiscoveryUpdated((v,), (), (), ()))
    return v.id


def test_the_first_choice_is_marked(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    r = go(lab)
    first = lab.knowledge.best(LIVES)
    assert first is not None and first.offset == LAYOUT.lives and counted_on(first)
    assert marked(lab) == {first.id}
    version = lab.knowledge.version
    chosen: list[object] = []
    monkeypatch.setattr(r, "_watch_deaths", chosen.append)
    for _ in range(3):
        assert r.step()  # type: ignore[attr-defined]
    # Marked once, and the mark is no reason to choose again: what a caller set to be
    # watched after the go began stands.
    assert lab.knowledge.version == version and chosen == []


def test_a_rival_alike_does_not_take_the_count(lab: Lab, caplog: pytest.LogCaptureFixture) -> None:
    r = go(lab)
    first = lab.knowledge.best(LIVES)
    assert first is not None
    step(r, lab, 2)
    with caplog.at_level(logging.INFO, logger=LOG):
        rival = alike(lab)
        step(r, lab, 4)  # each step: the count and "Losing a life" are on the best guess
    assert watched(r) == frozenset({first.id}) and marked(lab) == {first.id}
    assert not [m for m in said(caplog) if "takes the place of" in m]
    # A life lost is counted on it, and none on the rival.
    lab.game._ram[LAYOUT.on_ground] = 0
    step(r, lab, 2)
    lab.game._ram[LAYOUT.lives] -= 1
    step(r, lab, 2)
    assert r.finish().setbacks == 1  # type: ignore[attr-defined]
    assert rival in lab.knowledge


def test_a_go_that_begins_with_both_counts_on_the_one_marked_before(lab: Lab) -> None:
    r = go(lab)
    first = lab.knowledge.best(LIVES)
    assert first is not None
    step(r, lab, 2)
    r.finish()  # type: ignore[attr-defined]
    alike(lab)
    r.begin()  # type: ignore[attr-defined]
    step(r, lab, 2)
    assert watched(r) == frozenset({first.id})


def test_a_surer_rival_takes_the_count_and_the_mark(lab: Lab) -> None:
    r = go(lab)
    first = lab.knowledge.best(LIVES)
    assert first is not None
    step(r, lab, 2)
    lab.game._ram[LAYOUT.coins] = 3
    other = heavier(lab, LAYOUT.coins)
    step(r, lab, 2)
    assert watched(r) == frozenset({other.id}) and marked(lab) == {other.id}
    # Dropped: the count goes back, and the mark with it.
    lab.knowledge.reject(other.id)
    lab.bus.publish(DiscoveryUpdated((), (lab.knowledge.get(other.id),), (), ()))
    step(r, lab, 2)
    assert watched(r) == frozenset({first.id})
    assert {i for i in marked(lab) if not lab.knowledge.get(i).rejected} == {first.id}


def test_nothing_is_marked_while_a_persons_penalty_is_counted_on(lab: Lab) -> None:
    asked: set[str] = set()
    r = go(lab, watched_setbacks=lambda: frozenset(asked))
    first = lab.knowledge.best(LIVES)
    assert first is not None and marked(lab) == {first.id}
    mine = lab.knowledge.propose(
        "ram", LAYOUT.clock, kind=VariableKind.COUNTER, name="Mine", evidence=[]
    )
    asked.add(mine.id)
    lab.game._ram[LAYOUT.coins] = 3
    other = heavier(lab, LAYOUT.coins)
    for _ in range(3):
        assert r.step()  # type: ignore[attr-defined]
    assert watched(r) == frozenset({mine.id}) and marked(lab) == {first.id}
    asked.clear()
    for _ in range(2):
        assert r.step()  # type: ignore[attr-defined]
    assert watched(r) == frozenset({other.id}) and marked(lab) == {other.id}


def test_the_line_says_what_moved_the_one_counted_on(
    lab: Lab, caplog: pytest.LogCaptureFixture
) -> None:
    """The reason is worded while the one that gives way still has its mark."""
    r = go(lab)
    step(r, lab, 2)
    with caplog.at_level(logging.INFO, logger=LOG):
        v = lab.knowledge.propose(
            "ram",
            LAYOUT.on_ground,
            kind=LIVES,
            name="Rival",
            evidence=[*SURE, Evidence("played", played_words(2, 1000), 0.0)],
        )
        lab.bus.publish(DiscoveryUpdated((v,), (), (), ()))
        step(r, lab, 2)
    assert [m for m in said(caplog) if "takes the place of" in m] == [
        f"Rival at ram[{LAYOUT.on_ground}] takes the place of Lives at ram[{LAYOUT.lives}]: it "
        "moved less than half as often as the one counted on (2.0 times in 1000 steps against "
        "never seen to move)."
    ]
