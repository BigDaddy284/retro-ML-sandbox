"""T-1113: the life count is the guess that moves least, and never one a button moves.

On Boss's PC (4 Dec) the AI counted lives on the wrong value in Kung Fu, Batman and
Smash T.V. Its lives guesses carried the same evidence, so the knowledge's own order
chose among them; and where they did not tie, a byte that changes when the fire
button is held won. The guesses below are built as the PC's saved knowledge holds
them; nothing about any game is named in the code.
"""

from __future__ import annotations

import itertools
import re

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.emulator.fake.toy_racer import LAYOUT
from retro_ai_lab.rewards.suggestions import suggest_behaviours
from retro_ai_lab.services import ConnectionService, ObservationService
from retro_ai_lab.services.discovery import PLAYED_WEIGHT, DiscoveryService
from retro_ai_lab.understanding import Confidence, Evidence, Knowledge, Variable, VariableKind
from retro_ai_lab.understanding.events import EventKind
from retro_ai_lab.understanding.knowledge import (
    INPUT_LINKED,
    PLAYED,
    belief_rank,
    played_rate,
    played_words,
)
from tests.unit.services import test_discovery as discovery_tests

bus = discovery_tests.bus  # pytest fixtures: the practice console behind real services
connection = discovery_tests.connection
observation = discovery_tests.observation

LIVES = VariableKind.LIVES


def sorter() -> list[Evidence]:
    """What the sorter gives every lives guess (3.0 in all)."""
    return [
        Evidence("mostly-down", "Nearly always goes down.", 1.5),
        Evidence("few-values", "Only 4 different values seen.", 1.0),
        Evidence("rare", "Changes rarely.", 0.5),
    ]


def played(*goes: tuple[int, int]) -> list[Evidence]:
    return [Evidence(PLAYED, played_words(m, s), PLAYED_WEIGHT) for m, s in goes]


def linked(buttons: str, weight: float) -> Evidence:
    return Evidence(INPUT_LINKED, f"Changes when {buttons} is held.", weight)


# Kung Fu, 4 Dec: ram[92] is the count on the screen (the lives probe of 3 Dec).
KUNG_FU = {
    913: played((3, 595), (1, 48), (5, 598)),
    914: played((21, 595), (47, 598), (50, 598)),
    55: played((9, 595), (18, 598), (18, 598)),
    92: played((1, 595), (2, 598), (2, 598)),
}


def lives_seat(k: Knowledge, *, offered: bool = False) -> Variable:
    seated = k.offered() if offered else k.believed(per_kind=1)
    (seat,) = [v for v in seated if v.kind is LIVES]
    return seat


def at(v: Variable | None) -> tuple[str, int] | None:
    return None if v is None else (v.region, v.offset)


@pytest.mark.parametrize("order", list(itertools.permutations(KUNG_FU)))
def test_the_count_that_moved_least_takes_the_seat(order: tuple[int, ...]) -> None:
    k = Knowledge("kung fu")
    for offset in order:
        k.propose("ram", offset, kind=LIVES, evidence=[*sorter(), *KUNG_FU[offset]])
    # T-1115: moving in more goes is no more a life count's mark (a clock moves in every
    # go): one credited for a single go (as the PC's ram[63]) stands with the rest and
    # goes by how often it moved; one that weighs as much but was never seen to move
    # while the AI played comes after them all.
    k.propose("ram", 63, kind=LIVES, evidence=[*sorter(), *played((14, 596))])
    k.propose("ram", 7, kind=LIVES, evidence=[*sorter(), Evidence("test", "Planted.", 0.5)])
    assert len({sum(e.weight for e in v.evidence) for v in k.by_kind(LIVES)}) == 2
    assert at(k.best(LIVES)) == ("ram", 92)
    assert at(lives_seat(k)) == at(lives_seat(k, offered=True)) == ("ram", 92)
    # The rest follow by how often they moved; the one never seen to move comes last.
    ranked = sorted(k.by_kind(LIVES), key=belief_rank)
    assert [v.offset for v in ranked] == [92, 913, 63, 55, 914, 7]


def test_a_clock_that_moves_every_go_comes_after() -> None:
    """T-1115, Batman on Boss's PC (4 Dec): the title clock ram[1607] moved in three
    goes, a few times a minute; wram[7361] in two, once each. The clock took the seat
    on its third "played" line, and counted 17 lives in one go."""
    k = Knowledge("batman")
    clock = k.propose(
        "ram", 1607, kind=LIVES, evidence=[*sorter(), *played((24, 595), (24, 632), (2, 603))]
    )
    count = k.propose("wram", 7361, kind=LIVES, evidence=[*sorter(), *played((1, 595), (1, 632))])
    assert sum(e.weight for e in clock.evidence) > sum(e.weight for e in count.evidence)
    assert at(k.best(LIVES)) == at(lives_seat(k)) == at(lives_seat(k, offered=True))
    assert at(k.best(LIVES)) == ("wram", 7361)
    # Other evidence still counts in full: a guess restarts or a person point to.
    k.support(clock.id, Evidence("restarts", "Went down by one before each restart.", 9.0))
    assert at(k.best(LIVES)) == ("ram", 1607)


def smash() -> tuple[Knowledge, dict[int, Variable]]:
    """Smash T.V., 4 Dec: ram[238] is the count on the screen; A and B fire."""
    k = Knowledge("smash")
    made = {
        224: k.propose(
            "ram", 224, kind=LIVES, evidence=[*sorter(), *played((8, 600)), linked("A or B", 1.5)]
        ),
        226: k.propose("ram", 226, kind=LIVES, evidence=[*sorter(), linked("A or B", 1.5)]),
        238: k.propose(
            "ram", 238, kind=LIVES, evidence=[*sorter(), *played((4, 600), (5, 600), (4, 600))]
        ),
    }
    return k, made


def test_a_count_a_button_moves_comes_after() -> None:
    k, made = smash()
    # The button-moved one weighed more (5.0 against 4.5), and took the seat on the PC.
    assert sum(e.weight for e in made[224].evidence) > sum(e.weight for e in made[238].evidence)
    assert at(k.best(LIVES)) == at(lives_seat(k)) == at(lives_seat(k, offered=True))
    assert at(k.best(LIVES)) == ("ram", 238)
    # More evidence, a higher confidence: still after.
    k.support(made[224].id, Evidence("test", "Planted.", 6.0))
    assert k.get(made[224].id).confidence > k.get(made[238].id).confidence
    assert at(k.best(LIVES)) == at(lives_seat(k)) == ("ram", 238)
    # Batman, 4 Dec: wram[7138] changes when B is held; wram[7360] moved once a go.
    b = Knowledge("batman")
    b.propose(
        "wram",
        7138,
        kind=LIVES,
        evidence=[*sorter(), *played((6, 595), (7, 630), (7, 600)), linked("B", 1.0)],
    )
    b.propose("wram", 7360, kind=LIVES, evidence=[*sorter(), *played((1, 595), (1, 630), (1, 600))])
    assert at(b.best(LIVES)) == at(lives_seat(b)) == ("wram", 7360)


def test_nothing_is_dropped_and_a_persons_word_comes_first() -> None:
    k, made = smash()
    # The only ones left are button-moved: still lives guesses, and the heavier first.
    k.reject(made[238].id)
    assert at(k.best(LIVES)) == at(lives_seat(k)) == ("ram", 224)
    assert not k.get(made[226].id).rejected
    k, made = smash()
    k.confirm(made[226].id)
    assert at(k.best(LIVES)) == at(lives_seat(k)) == ("ram", 226)


def test_other_kinds_keep_their_order() -> None:
    k = Knowledge("g")
    # A score a button moves (a shooter's) is still ranked by its evidence.
    shot = k.propose(
        "ram", 20, kind=VariableKind.SCORE, evidence=[Evidence("t", "", 3.0), linked("B", 1.5)]
    )
    k.propose("ram", 10, kind=VariableKind.SCORE, evidence=[Evidence("t", "", 4.0)])
    assert k.best(VariableKind.SCORE) == k.get(shot.id)
    # Progress: "played" lines do not reorder it; ties go by address.
    k.propose(
        "ram", 30, kind=VariableKind.PROGRESS, evidence=[Evidence("t", "", 3.0), *played((40, 600))]
    )
    k.propose(
        "ram", 31, kind=VariableKind.PROGRESS, evidence=[Evidence("t", "", 3.0), *played((1, 600))]
    )
    assert at(k.best(VariableKind.PROGRESS)) == ("ram", 30)
    # And for anything but a life count each go it moved in counts (T-1115).
    k.propose(
        "ram",
        32,
        kind=VariableKind.PROGRESS,
        evidence=[Evidence("t", "", 3.0), *played((5, 600), (5, 600), (5, 600))],
    )
    k.propose(
        "ram", 33, kind=VariableKind.PROGRESS, evidence=[Evidence("t", "", 3.6), *played((1, 600))]
    )
    assert at(k.best(VariableKind.PROGRESS)) == ("ram", 32)
    # Health a button moves keeps its place too: only a life count is never moved so.
    k.propose(
        "ram", 40, kind=VariableKind.HEALTH, evidence=[Evidence("t", "", 3.0), linked("A", 1.0)]
    )
    k.propose("ram", 41, kind=VariableKind.HEALTH, evidence=[Evidence("t", "", 3.5)])
    assert at(k.best(VariableKind.HEALTH)) == ("ram", 40)


KINDS = (LIVES, VariableKind.HEALTH, VariableKind.SCORE, VariableKind.PROGRESS)

guess = st.tuples(
    st.sampled_from(KINDS),
    st.integers(0, 40),  # the address
    st.floats(0.0, 8.0),  # the sorter's weight
    st.booleans(),  # a button moves it
    st.lists(st.tuples(st.integers(1, 60), st.integers(40, 600)), max_size=3),
    st.booleans(),  # confirmed
)


@settings(max_examples=150, deadline=None)
@given(st.lists(guess, max_size=12, unique_by=lambda g: g[1]))
def test_best_is_first_in_the_seat_order(guesses: list[tuple]) -> None:  # type: ignore[type-arg]
    k = Knowledge("g")
    for kind, offset, weight, moved_by_button, goes, sure in guesses:
        evidence = [Evidence("t", "", weight), *played(*goes)]
        if moved_by_button:
            evidence.append(linked("A", 1.0))
        v = k.propose("ram", offset, kind=kind, evidence=evidence)
        if sure:
            k.confirm(v.id)
    for kind in KINDS:
        of_kind = k.by_kind(kind)
        best = k.best(kind)
        if not of_kind:
            assert best is None
            continue
        assert best == min(of_kind, key=belief_rank)
        if best.confidence >= Confidence.LOW:
            assert best in k.believed(per_kind=1)
            assert best in k.offered()
    lives = k.best(LIVES)
    setbacks = [
        b.trigger.variable_id
        for b in suggest_behaviours(k)
        if b.trigger.kind is EventKind.SETBACK and k.get(b.trigger.variable_id).kind is LIVES
    ]
    if lives is not None and lives.confidence >= Confidence.LOW:
        assert setbacks == [lives.id]  # "Losing a life" is on the value a go counts on


def test_the_played_lines_are_read_back(
    connection: ConnectionService, observation: ObservationService, bus: EventBus
) -> None:
    assert played_words(3, 595) == "Moved 3 times in a go of 595 steps."
    v = Knowledge("g").propose("ram", 1, kind=LIVES, evidence=sorter())
    assert played_rate(v) is None  # never credited
    odd = [Evidence(PLAYED, "Moved often.", 0.5), Evidence("note", played_words(9, 10), 0.0)]
    v = Knowledge("g").propose("ram", 1, kind=LIVES, evidence=[*sorter(), *odd])
    assert played_rate(v) is None  # words that are not a "played" line are left out
    v = Knowledge("g").propose(
        "ram", 1, kind=LIVES, evidence=[*odd, *played((1, 595), (2, 598), (2, 598))]
    )
    assert played_rate(v) == pytest.approx(5 / 1791)
    # What discovery writes after a go is what is read.
    discovery = DiscoveryService(
        connection, observation, bus, review_every=10**6, experiment_every=None
    )
    connection.connect("fake", seed=2)
    k = discovery.knowledge
    assert k is not None
    count = k.propose("ram", LAYOUT.checkpoint, kind=LIVES, evidence=sorter())
    discovery.begin_go()
    discovery_tests.play(connection, observation, 300)
    (credited,) = discovery.credit_played(frame=7)
    assert credited.id == count.id
    line = credited.evidence[-1]
    moved, steps = map(int, re.findall(r"\d+", line.detail))
    assert moved > 0 and steps in (299, 300)
    assert played_rate(credited) == pytest.approx(moved / steps)
