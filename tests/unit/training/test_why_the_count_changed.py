"""T-1173: the log says why lives lost are counted on another value.

On Boss's PC the value a go counts lives on changed 37 times in six games' runs; for
11 of those the log had no line at all, and for 12 only "The AI changed its mind
about N of its own guesses".
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.services import DiscoveryUpdated
from retro_ai_lab.understanding import Evidence, Variable, VariableKind
from retro_ai_lab.understanding.knowledge import why_ahead
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_count_followed import COUNTED, go, heavier
from tests.unit.training.test_going_back import LAYOUT, Lab
from tests.unit.training.test_last_chance_in_a_go import LOG, said

lab = going_back.lab  # the practice hopper behind the real services (pytest fixture)

LIVES = VariableKind.LIVES
HEALTH = VariableKind.HEALTH
PLACE = " takes the place of "


def steps(r: object, count: int = 2) -> None:
    for _ in range(count):
        assert r.step()  # type: ignore[attr-defined]


def told(lab: Lab, *changed: Variable) -> None:
    lab.bus.publish(DiscoveryUpdated((), tuple(changed), (), ()))


def lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [m for m in said(caplog) if m.startswith(COUNTED) or PLACE in m]


def taken_over(lab: Lab, caplog: pytest.LogCaptureFixture) -> tuple[object, Variable]:
    """A go in which a surer guess has taken the life count's place."""
    r = go(lab)
    first = lab.knowledge.best(LIVES)
    assert first is not None
    steps(r)
    lab.game._ram[LAYOUT.coins] = 3
    other = heavier(lab, LAYOUT.coins)
    steps(r)
    caplog.clear()
    return r, other


def test_a_surer_guess_takes_over(lab: Lab, caplog: pytest.LogCaptureFixture) -> None:
    r = go(lab)
    first = lab.knowledge.best(LIVES)
    assert first is not None and first.offset == LAYOUT.lives
    with caplog.at_level(logging.INFO, logger=LOG):
        steps(r, 3)
        assert lines(caplog) == []  # the first choice was made as the go began
        lab.game._ram[LAYOUT.coins] = 3
        other = heavier(lab, LAYOUT.coins)
        steps(r, 4)
    why = why_ahead(other, lab.knowledge.get(first.id))
    assert why.startswith(("the AI is surer of it (", "it has more evidence ("))
    assert lines(caplog) == [
        "Lives lost are counted on Other lives at ram[13], the AI's best life count and "
        "health guesses.",
        f"Other lives at ram[13] takes the place of Lives at ram[{LAYOUT.lives}]: {why}.",
    ]


def test_no_line_at_a_first_choice(lab: Lab, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger=LOG):
        r = go(lab)
        steps(r, 3)
        # Another guess that does not come first, and a first guess of health.
        lab.knowledge.propose("ram", LAYOUT.coins, kind=LIVES, evidence=[Evidence("t", "", 0.5)])
        steps(r)
        lab.knowledge.propose("ram", LAYOUT.timer, kind=HEALTH, evidence=[Evidence("t", "", 3.0)])
        steps(r)
    said_so = lines(caplog)
    assert len(said_so) == 2 and all(line.startswith(COUNTED) for line in said_so)


def test_the_one_counted_on_was_dropped(lab: Lab, caplog: pytest.LogCaptureFixture) -> None:
    r, other = taken_over(lab, caplog)
    with caplog.at_level(logging.INFO, logger=LOG):
        lab.knowledge.reject(other.id)
        told(lab, lab.knowledge.get(other.id))
        steps(r)
    assert lines(caplog)[1:] == [
        f"Lives at ram[{LAYOUT.lives}] takes the place of Other lives at ram[13]: that guess "
        "was dropped."
    ]


def test_the_one_counted_on_is_taken_for_another_kind(
    lab: Lab, caplog: pytest.LogCaptureFixture
) -> None:
    r, other = taken_over(lab, caplog)
    with caplog.at_level(logging.INFO, logger=LOG):
        lab.knowledge.update(other.id, kind=VariableKind.COUNTER)
        told(lab, lab.knowledge.get(other.id))
        steps(r)
    assert lines(caplog)[1:] == [
        f"Lives at ram[{LAYOUT.lives}] takes the place of Other lives at ram[13]: the AI now takes "
        "that for counter."
    ]


def test_the_one_counted_on_is_gone(lab: Lab, caplog: pytest.LogCaptureFixture) -> None:
    r, other = taken_over(lab, caplog)
    with caplog.at_level(logging.INFO, logger=LOG):
        lab.knowledge.remove(other.id)
        steps(r)
    assert lines(caplog)[1:] == [
        f"Lives at ram[{LAYOUT.lives}] takes the place of Other lives at ram[13]: the AI no longer "
        "has that guess."
    ]


def test_no_line_for_what_the_person_penalises(lab: Lab, caplog: pytest.LogCaptureFixture) -> None:
    asked: set[str] = set()
    r = go(lab, watched_setbacks=lambda: frozenset(asked))
    first = lab.knowledge.best(LIVES)
    assert first is not None
    steps(r)
    lab.game._ram[LAYOUT.coins] = 3
    with caplog.at_level(logging.INFO, logger=LOG):
        mine = lab.knowledge.propose(
            "ram", LAYOUT.timer, kind=VariableKind.COUNTER, name="Mine", evidence=[]
        )
        asked.add(mine.id)
        steps(r)
        # The AI's best guess changes while the person's is counted on, and the
        # person's penalty goes: the AI's is counted on, and nothing gave way to it.
        heavier(lab, LAYOUT.coins)
        steps(r)
        asked.clear()
        steps(r)
    said_so = lines(caplog)
    assert len(said_so) == 2 and not any(PLACE in line for line in said_so)
    assert said_so[1].startswith("Lives lost are counted on Other lives at ram[13]")


def test_health_is_told_apart_from_lives(lab: Lab, caplog: pytest.LogCaptureFixture) -> None:
    r = go(lab)
    lives = lab.knowledge.best(LIVES)
    assert lives is not None
    lab.game._ram[LAYOUT.coins] = 3
    weak = lab.knowledge.propose(
        "ram", LAYOUT.coins, kind=HEALTH, name="Energy", evidence=[Evidence("t", "", 3.0)]
    )
    steps(r)
    with caplog.at_level(logging.INFO, logger=LOG):
        strong = lab.knowledge.propose(
            "ram", LAYOUT.timer, kind=HEALTH, name="Power", evidence=[Evidence("t", "", 12.0)]
        )
        steps(r)
    why = why_ahead(strong, lab.knowledge.get(weak.id))
    assert why
    placed = [line for line in lines(caplog) if PLACE in line]
    assert placed == [
        f"Power at ram[{LAYOUT.timer}] takes the place of Energy at ram[{LAYOUT.coins}]: {why}."
    ]
    assert "Lives" not in placed[0]
