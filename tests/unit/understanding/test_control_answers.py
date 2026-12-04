"""T-1117: the game's answers about the controls count for and against a lives guess.

T-1116 asks the game whether the player still had the controls just before a value
fell. A life count falls as they go and come back; a clock, or a look-alike that
falls only when the game is over, does not. The guesses below are built as the
benches and Boss's PC showed them; nothing about any game is named in the code.
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.core.events import EventBus
from retro_ai_lab.rewards.suggestions import suggest_behaviours
from retro_ai_lab.services import ConnectionService, DiscoveryUpdated, ObservationService
from retro_ai_lab.services.discovery import CONTROL_ASKS, DiscoveryService
from retro_ai_lab.training.earned import Control
from retro_ai_lab.understanding import Evidence, Knowledge, Variable, VariableKind
from retro_ai_lab.understanding.events import EventKind
from retro_ai_lab.understanding.knowledge import (
    LOST_CONTROL,
    PLAYED_ON,
    belief_rank,
    control_rank,
    lost_control_words,
)
from tests.unit.services import test_discovery as discovery_tests
from tests.unit.understanding.test_life_count_seat import at, linked, lives_seat, played, sorter

bus = discovery_tests.bus  # pytest fixtures: the practice console behind real services
connection = discovery_tests.connection
observation = discovery_tests.observation

LIVES = VariableKind.LIVES
DIED = Control(False, 8)
PLAYING = Control(True, None)
OVER = Control(False, None)


def lost(*back: int) -> list[Evidence]:
    return [Evidence(LOST_CONTROL, lost_control_words(n), 0.0) for n in back]


def played_on(times: int) -> list[Evidence]:
    return [Evidence(PLAYED_ON, "Fell while the player could still play.", 0.0)] * times


def tell(discovery: DiscoveryService, var_id: str, control: Control) -> None:
    """What a go does with an answer (T-1118)."""
    discovery.control_answered(var_id, control.before, control.back_after)


def penalised(k: Knowledge) -> list[str]:
    return [
        b.trigger.variable_id
        for b in suggest_behaviours(k)
        if b.trigger.kind is EventKind.SETBACK
        and b.trigger.variable_id is not None
        and k.get(b.trigger.variable_id).kind is LIVES
    ]


def test_a_look_alike_that_moves_less_comes_after_the_count() -> None:
    """Airstriker: the look-alikes fall only at the game over, the real count at every
    life; the AI dies often, so the count moved most."""
    k = Knowledge("shooter")
    k.propose("ram", 65434, kind=LIVES, evidence=[*sorter(), *played((1, 600), (1, 600))])
    k.propose("ram", 65439, kind=LIVES, evidence=[*sorter(), *played((1, 600), (1, 600))])
    count = k.propose("ram", 602, kind=LIVES, evidence=[*sorter(), *played((9, 600))])
    assert at(k.best(LIVES)) == ("ram", 65434)  # as T-1113 has it
    k.support(count.id, *lost(4))
    assert at(k.best(LIVES)) == ("ram", 602)
    assert at(lives_seat(k)) == at(lives_seat(k, offered=True)) == ("ram", 602)
    assert penalised(k) == [count.id]


def test_a_clock_that_falls_while_the_player_plays_comes_after() -> None:
    """Batman: a clock with more evidence falls while the player plays."""
    k = Knowledge("batman")
    clock = k.propose(
        "ram", 1607, kind=LIVES, evidence=[*sorter(), *played((24, 595), (24, 632), (2, 603))]
    )
    other = k.propose("wram", 7361, kind=LIVES, evidence=[*sorter(), *played((1, 595))])
    assert at(k.best(LIVES)) == ("ram", 1607)
    k.support(clock.id, *played_on(2))
    assert at(k.best(LIVES)) == ("wram", 7361)
    assert control_rank(k.get(clock.id)) == 2 and control_rank(k.get(other.id)) == 1
    # As many of each: as never asked.
    k.support(clock.id, *lost(8, 8))
    assert control_rank(k.get(clock.id)) == 1
    assert at(k.best(LIVES)) == ("ram", 1607)
    # A person's word first, whatever the lines.
    k.support(clock.id, *played_on(4))
    k.confirm(clock.id)
    assert at(k.best(LIVES)) == ("ram", 1607)


def test_a_button_moved_guess_stays_after_whatever_the_lines() -> None:
    k = Knowledge("smash")
    k.propose("ram", 224, kind=LIVES, evidence=[*sorter(), linked("A or B", 1.5), *lost(8, 8)])
    k.propose("ram", 238, kind=LIVES, evidence=[*sorter(), *played((4, 600))])
    assert at(k.best(LIVES)) == ("ram", 238)
    # Two not moved by a button, one with the controls lost at its falls: that one.
    k.propose("ram", 458, kind=LIVES, evidence=[*sorter(), *played((5, 600)), *lost(16)])
    assert at(k.best(LIVES)) == ("ram", 458)


def test_among_lost_control_the_one_that_moved_least() -> None:
    """Kung Fu: the energy bar falls as the player is held, the controls gone; it
    falls far more often than a life goes, and is asked about more."""
    k = Knowledge("kung fu")
    k.propose(
        "ram", 55, kind=LIVES, evidence=[*sorter(), *played((9, 595), (18, 598)), *lost(8, 8, 16)]
    )
    k.propose("ram", 92, kind=LIVES, evidence=[*sorter(), *played((1, 595), (2, 598)), *lost(64)])
    k.propose("ram", 913, kind=LIVES, evidence=[*sorter(), *played((3, 595)), *played_on(2)])
    assert at(k.best(LIVES)) == ("ram", 92)
    ranked = sorted(k.by_kind(LIVES), key=belief_rank)
    assert [v.offset for v in ranked] == [92, 55, 913]


def test_other_kinds_keep_their_order() -> None:
    k = Knowledge("g")
    k.propose("ram", 10, kind=VariableKind.SCORE, evidence=[Evidence("t", "", 4.0), *played_on(3)])
    k.propose("ram", 11, kind=VariableKind.SCORE, evidence=[Evidence("t", "", 3.0), *lost(8)])
    assert at(k.best(VariableKind.SCORE)) == ("ram", 10)
    k.propose("ram", 20, kind=VariableKind.HEALTH, evidence=[Evidence("t", "", 4.0), *played_on(3)])
    k.propose("ram", 21, kind=VariableKind.HEALTH, evidence=[Evidence("t", "", 3.0), *lost(8)])
    assert at(k.best(VariableKind.HEALTH)) == ("ram", 20)
    assert control_rank(k.best(VariableKind.HEALTH)) == 2  # read, but not used for health


guess = st.tuples(
    st.integers(0, 40),  # the address
    st.floats(0.0, 8.0),  # the sorter's weight
    st.booleans(),  # a button moves it
    st.lists(st.tuples(st.integers(1, 60), st.integers(40, 600)), max_size=3),
    st.integers(0, 3),  # "lost control" lines
    st.integers(0, 3),  # "played on" lines
)


@settings(max_examples=150, deadline=None)
@given(st.lists(guess, min_size=1, max_size=10, unique_by=lambda g: g[0]), st.data())
def test_a_line_moves_a_guess_only_its_way(guesses: list[tuple], data: st.DataObject) -> None:  # type: ignore[type-arg]
    k = Knowledge("g")
    for offset, weight, by_button, goes, lost_lines, on_lines in guesses:
        evidence = [Evidence("t", "", weight), *played(*goes), *lost(*[8] * lost_lines)]
        evidence += played_on(on_lines)
        if by_button:
            evidence.append(linked("A", 1.0))
        k.propose("ram", offset, kind=LIVES, evidence=evidence)

    def place(var_id: str) -> int:
        return [v.id for v in sorted(k.by_kind(LIVES), key=belief_rank)].index(var_id)

    chosen = data.draw(st.sampled_from(sorted(v.id for v in k.by_kind(LIVES))))
    before = place(chosen)
    k.support(chosen, *played_on(1))
    assert place(chosen) >= before
    before = place(chosen)
    k.support(chosen, *lost(8))
    assert place(chosen) <= before
    best = k.best(LIVES)
    assert best == min(k.by_kind(LIVES), key=belief_rank)


def test_discovery_hears_the_answers(
    connection: ConnectionService, observation: ObservationService, bus: EventBus
) -> None:
    discovery = DiscoveryService(
        connection, observation, bus, review_every=10**6, experiment_every=None
    )
    connection.connect("fake", seed=2)
    k = discovery.knowledge
    assert k is not None
    heard: list[DiscoveryUpdated] = []
    bus.subscribe(DiscoveryUpdated, heard.append)
    heavy = k.propose("ram", 30, kind=LIVES, evidence=[*sorter(), Evidence("t", "", 2.0)])
    count = k.propose("ram", 31, kind=LIVES, evidence=sorter())
    score = k.propose("ram", 32, kind=VariableKind.SCORE, evidence=sorter())
    gone = k.propose("ram", 33, kind=LIVES, evidence=sorter())
    k.reject(gone.id)
    assert discovery.control_worth_asking(count.id)
    for no in (score.id, gone.id, "nothing", "", None, 3):
        assert not discovery.control_worth_asking(no)  # type: ignore[arg-type]
    # The heavier guess is best until the other is asked about.
    assert at(k.best(LIVES)) == ("ram", 30)
    tell(discovery, count.id, DIED)
    assert at(k.best(LIVES)) == ("ram", 31)
    line = k.get(count.id).evidence[-1]
    assert (line.kind, line.detail, line.weight) == (
        LOST_CONTROL,
        "Fell as the controls went; they came back 8 steps after.",
        0.0,
    )
    assert heard[-1].changed == (k.get(count.id),)
    tell(discovery, heavy.id, PLAYING)
    assert k.get(heavy.id).evidence[-1].kind == PLAYED_ON
    assert heard[-1].changed == (k.get(heavy.id),)
    # The game over: counted, nothing added, nothing announced.
    told = len(heard)
    lines = len(k.get(count.id).evidence)
    tell(discovery, count.id, OVER)
    assert len(k.get(count.id).evidence) == lines and len(heard) == told
    # Six answers at most, the game over's counted.
    for _ in range(CONTROL_ASKS - 2):
        assert discovery.control_worth_asking(count.id)
        tell(discovery, count.id, DIED)
    assert not discovery.control_worth_asking(count.id)
    # Refused: an answer that is none, a value that is not in the knowledge.
    for before, back in (("no", None), (True, 8), (False, 0), (False, True), (False, "8")):
        with pytest.raises(ConfigurationError):
            discovery.control_answered(count.id, before, back)  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError):
        tell(discovery, "nothing", DIED)
    # Kept when saved and loaded.
    again = Knowledge.from_dict(k.to_dict())
    assert sum(e.kind == LOST_CONTROL for e in again.get(count.id).evidence) == CONTROL_ASKS - 1
    assert at(again.best(LIVES)) == ("ram", 31)


def test_discovery_counts_lines_from_before(
    connection: ConnectionService, observation: ObservationService, bus: EventBus
) -> None:
    """Lines the knowledge already holds (a game played before) count to the six."""
    discovery = DiscoveryService(
        connection, observation, bus, review_every=10**6, experiment_every=None
    )
    connection.connect("fake", seed=2)
    k = discovery.knowledge
    assert k is not None
    old = k.propose("ram", 40, kind=LIVES, evidence=[*sorter(), *lost(*[8] * CONTROL_ASKS)])
    assert not discovery.control_worth_asking(old.id)
    some = k.propose("ram", 41, kind=LIVES, evidence=[*sorter(), *played_on(CONTROL_ASKS - 1)])
    assert discovery.control_worth_asking(some.id)
    tell(discovery, some.id, PLAYING)
    assert not discovery.control_worth_asking(some.id)
    # A person's word is not questioned so.
    sure = k.propose("ram", 42, kind=LIVES, evidence=sorter())
    k.confirm(sure.id)
    assert not discovery.control_worth_asking(sure.id)


def test_the_words() -> None:
    assert lost_control_words(16) == "Fell as the controls went; they came back 16 steps after."
    v = Variable("v", "ram", 1, kind=LIVES)
    assert control_rank(v) == 1
