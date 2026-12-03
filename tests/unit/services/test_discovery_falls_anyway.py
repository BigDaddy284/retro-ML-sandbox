"""T-1108: a lives guess that falls whatever is played is no life count.

On Boss's PC the AI took a clock in Batman for its life count. T-1107 lets the game
be asked whether a value fell at the same steps whatever was played; here the
discovery service counts the answers and acts on them as it does for progress that
rises whatever is pressed (T-1035).
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.core import ConfigurationError, UnsupportedCapabilityError
from retro_ai_lab.core.events import EventBus
from retro_ai_lab.observation.diff import ByteStats
from retro_ai_lab.services import ConnectionService, DiscoveryService
from retro_ai_lab.services.discovery import (
    BUSY,
    FALLS_ANYWAY,
    NOT_LIVES,
    DiscoveryUpdated,
)
from retro_ai_lab.understanding import Evidence, Knowledge, Variable, VariableKind
from tests.unit.services.test_discovery import bus, connection, discovery, observation

__all__ = ["bus", "connection", "discovery", "observation"]  # pytest fixtures

SURE = [Evidence("test", "Planted.", 6.0)]


def planted(discovery: DiscoveryService) -> tuple[Knowledge, dict[str, Variable]]:
    k = discovery.knowledge
    assert k is not None
    made = {
        name: k.propose("ram", offset, kind=kind, name=name, evidence=SURE)
        for offset, name, kind in (
            (1, "Clock", VariableKind.LIVES),
            (2, "Lives", VariableKind.LIVES),
            (3, "Once", VariableKind.LIVES),
            (4, "Sworn", VariableKind.LIVES),
            (5, "Page", VariableKind.PROGRESS),
            (6, "Gone", VariableKind.LIVES),
            (7, "Health", VariableKind.HEALTH),
        )
    }
    k.confirm(made["Sworn"].id)
    k.reject(made["Gone"].id)
    return k, {name: k.get(v.id) for name, v in made.items()}


def test_which_falls_are_worth_asking_about(
    discovery: DiscoveryService, connection: ConnectionService
) -> None:
    # Nothing connected: nothing to ask about, and nowhere to put an answer.
    assert not discovery.fall_worth_asking("v1")
    with pytest.raises(UnsupportedCapabilityError):
        discovery.fall_answered("v1", True)
    connection.connect("fake", seed=5)
    _, v = planted(discovery)
    clock, lives, sworn = v["Clock"], v["Lives"], v["Sworn"]
    # What the AI reads as lives, its own guess or a person's; nothing else.
    assert discovery.fall_worth_asking(clock.id) and discovery.fall_worth_asking(lives.id)
    assert discovery.fall_worth_asking(sworn.id)
    for other in (v["Page"], v["Gone"], v["Health"]):
        assert not discovery.fall_worth_asking(other.id)
    assert not discovery.fall_worth_asking("nobody")
    assert not discovery.fall_worth_asking(None)  # type: ignore[arg-type]
    # Answers are counted, each value apart, and apart from the answers about rises.
    assert discovery.unlost.counts(clock.id) == (0, 0)
    discovery.fall_answered(clock.id, True)
    discovery.fall_answered(lives.id, False)
    assert discovery.fall_worth_asking(clock.id)
    discovery.fall_answered(clock.id, True)
    assert discovery.unlost.counts(clock.id) == (2, 2)
    assert discovery.unlost.counts(lives.id) == (1, 0)
    assert discovery.unearned.counts(clock.id) == (0, 0)
    discovery.rise_answered(v["Page"].id, True)
    assert discovery.unlost.counts(v["Page"].id) == (0, 0)
    # With a verdict nothing more is asked; nor after six answers without one.
    assert not discovery.fall_worth_asking(clock.id)
    for _ in range(5):
        assert discovery.fall_worth_asking(lives.id)
        discovery.fall_answered(lives.id, False)
    assert not discovery.fall_worth_asking(lives.id)
    # An answer about nothing the AI knows is refused, and so is nonsense.
    with pytest.raises(ConfigurationError):
        discovery.fall_answered("nobody", True)
    with pytest.raises(ConfigurationError):
        discovery.fall_answered(sworn.id, 1)  # type: ignore[arg-type]
    assert discovery.unlost.counts(sworn.id) == (0, 0)
    # A game connected afresh starts counting afresh.
    connection.disconnect()
    connection.connect("fake", seed=5)
    assert discovery.unlost.counts(clock.id) == (0, 0)


def test_lives_that_fall_whatever_is_played_are_doubted_then_dropped(
    discovery: DiscoveryService,
    connection: ConnectionService,
    bus: EventBus,
    caplog: pytest.LogCaptureFixture,
) -> None:
    connection.connect("fake", seed=5)
    k, v = planted(discovery)
    clock, lives, once, sworn = v["Clock"], v["Lives"], v["Once"], v["Sworn"]
    # The clock fell anyway at two answers of three, the person's value at two of two,
    # the life count at none of three, and one value was asked about once.
    for var, answers in (
        (clock, (True, False, True)),
        (lives, (False, False, False)),
        (once, (True,)),
        (sworn, (True, True)),
        (v["Page"], (True, True)),
        (v["Health"], (True, True)),
    ):
        for anyway in answers:
            discovery.fall_answered(var.id, anyway)
    # (Of progress and of health nothing is doubted for it, whatever was said.)
    seen: list[DiscoveryUpdated] = []
    bus.subscribe(DiscoveryUpdated, seen.append)
    caplog.set_level(logging.INFO, logger="retro_ai_lab.services.discovery")
    changed = discovery.doubt_bouncing(frame=7)
    assert [x.id for x in changed] == [clock.id] and not k.get(clock.id).rejected
    last = k.get(clock.id).evidence[-1]
    assert last.kind == FALLS_ANYWAY and last.frame == 7
    assert last.detail == (
        "Fell at the same steps whatever was played 2 of the 3 times the AI asked the "
        "game; what goes whatever is played is not a life count. Once is a doubt; twice "
        "and the AI drops it."
    )
    (update,) = seen
    assert {x.id for x in update.changed} == {clock.id, sworn.id}
    # The person's word is kept, and asked about.
    (question,) = discovery.questions
    assert question.var_id == sworn.id and question.reason == FALLS_ANYWAY
    assert question.text.startswith(
        'You confirmed "Sworn", but it fell at the same steps whatever was played 2 of the '
        "2 times the AI asked the game; what goes whatever is played is not a life count. "
        "The AI keeps your word;"
    )
    assert question.text in caplog.text
    # The next review drops the AI's own guess, and then there is nothing left to say.
    changed = discovery.doubt_bouncing()
    assert [x.id for x in changed] == [clock.id] and k.get(clock.id).rejected
    said = [e.detail for e in k.get(clock.id).evidence if e.kind == FALLS_ANYWAY]
    assert len(said) == 2 and said[1] == (
        "Still fell at the same steps whatever was played 2 of the 3 times the AI asked "
        "the game; what goes whatever is played is not a life count."
    )
    assert discovery.doubt_bouncing() == ()
    for other in (lives, once, sworn, v["Page"], v["Health"]):
        assert not k.get(other.id).rejected
        assert not any(e.kind == FALLS_ANYWAY for e in k.get(other.id).evidence)
    assert k.get(sworn.id).confirmed
    assert not discovery.fall_worth_asking(clock.id)
    # One more fall that came anyway is the second for "Once": doubted at the next review.
    discovery.fall_answered(once.id, True)
    changed = discovery.doubt_bouncing()
    assert [x.id for x in changed] == [once.id] and not k.get(once.id).rejected
    assert "2 of the 2 times" in k.get(once.id).evidence[-1].detail


def test_it_is_one_of_the_reasons_a_value_is_no_life_count(
    discovery: DiscoveryService, connection: ConnectionService
) -> None:
    assert FALLS_ANYWAY == "falls-anyway" and FALLS_ANYWAY in NOT_LIVES
    connection.connect("fake", seed=5)
    k, v = planted(discovery)
    clock = v["Clock"]
    # Doubted for falling anyway; at the next review its statistics say "busy": that
    # is the second doubt, and it is dropped in those words.
    for _ in range(2):
        discovery.fall_answered(clock.id, True)
    discovery.doubt_bouncing()
    assert not k.get(clock.id).rejected
    busy = ByteStats(samples=100, changes=40, ups=20, downs=20, distinct=set(range(9)))
    changed, _ = discovery._doubt_bouncing(stats_of={("ram", 1): busy})
    assert [x.id for x in changed] == [clock.id] and k.get(clock.id).rejected
    kinds = [e.kind for e in k.get(clock.id).evidence]
    assert kinds.index(FALLS_ANYWAY) < kinds.index(BUSY)
    # A guess its statistics already doubt keeps that reason, whatever the game said.
    other = k.propose("ram", 9, kind=VariableKind.LIVES, name="Other", evidence=SURE)
    for _ in range(2):
        discovery.fall_answered(other.id, True)
    discovery._doubt_bouncing(stats_of={("ram", 9): busy})
    assert [e.kind for e in k.get(other.id).evidence][-1] == BUSY
    assert not k.get(other.id).rejected
