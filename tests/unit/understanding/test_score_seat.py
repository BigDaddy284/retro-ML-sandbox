"""T-1135: a score guess the buttons move is the last the AI trusts.

Boss's Smash T.V. (t1133, 9 Dec): the score row paid each rise of a value that
every button experiment found moved by the fire buttons (a shot count), most of
the AI's reward for three goes. A score is earned by play, as a life is lost by
it (T-1113): a guess that changes when a button is held comes after every score
guess that does not. Nothing about any game is named in the code.
"""

from __future__ import annotations

import itertools

import pytest

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.emulator.fake.toy_racer import LAYOUT as RACER
from retro_ai_lab.rewards.score_rises import SCORE_RISES_ID
from retro_ai_lab.services import (
    ConnectionService,
    DiscoveryService,
    DiscoveryUpdated,
    GoStarted,
    RewardService,
)
from retro_ai_lab.understanding import Encoding, Evidence, Knowledge, Variable, VariableKind
from retro_ai_lab.understanding.knowledge import INPUT_LINKED, belief_rank
from tests.unit.services import test_rewards as base
from tests.unit.services.test_rewards import RAM, SURE, teach

bus = base.bus  # the real services on the practice racer (pytest fixtures)
connection = base.connection
discovery = base.discovery
store = base.store
rewards = base.rewards

SCORE = VariableKind.SCORE


def linked(buttons: str, weight: float) -> Evidence:
    return Evidence(INPUT_LINKED, f"Changes when {buttons} is held.", weight)


def jumps(weight: float) -> list[Evidence]:
    return [
        Evidence("monotonic", "Only ever goes up.", 2.0),
        Evidence("irregular", "Goes up by different amounts.", weight),
    ]


def at(v: Variable | None) -> tuple[str, int] | None:
    return None if v is None else (v.region, v.offset)


def seat(k: Knowledge, *, offered: bool = False) -> Variable:
    seated = k.offered() if offered else k.believed(per_kind=1)
    (one,) = [v for v in seated if v.kind is SCORE]
    return one


# Smash T.V. on t1133, as the run's log has them: ram[639] moved by a and b in every
# button experiment; the others not.
GUESSES = {
    639: [*jumps(1.0), linked("A or B", 1.5)],
    502: jumps(1.0),
    1001: jumps(0.5),
}


@pytest.mark.parametrize("order", list(itertools.permutations(GUESSES)))
def test_a_score_a_button_moves_comes_after_the_rest(order: tuple[int, ...]) -> None:
    k = Knowledge("arena")
    for offset in order:
        k.propose(RAM, offset, kind=SCORE, evidence=GUESSES[offset])
    # The button-moved one weighs the most, and took the seat on the PC.
    heaviest = max(k.by_kind(SCORE), key=lambda v: sum(e.weight for e in v.evidence))
    assert heaviest.offset == 639
    assert at(k.best(SCORE)) == at(seat(k)) == at(seat(k, offered=True)) == (RAM, 502)
    ranked = sorted(k.by_kind(SCORE), key=belief_rank)
    assert [v.offset for v in ranked] == [502, 1001, 639]


def test_more_evidence_and_confidence_do_not_lift_it() -> None:
    k = Knowledge("arena")
    shot = k.propose(RAM, 639, kind=SCORE, evidence=GUESSES[639])
    real = k.propose(RAM, 502, kind=SCORE, evidence=GUESSES[502])
    k.support(shot.id, Evidence("test", "Planted.", 6.0))
    assert k.get(shot.id).confidence > k.get(real.id).confidence
    assert at(k.best(SCORE)) == at(seat(k)) == (RAM, 502)


def test_both_moved_or_neither_keep_their_order() -> None:
    k = Knowledge("both")
    k.propose(RAM, 20, kind=SCORE, evidence=[*jumps(1.0), linked("B", 1.0)])
    k.propose(RAM, 10, kind=SCORE, evidence=[*jumps(2.0), linked("A", 1.0)])
    assert at(k.best(SCORE)) == (RAM, 10)  # the heavier, as before
    n = Knowledge("neither")
    n.propose(RAM, 20, kind=SCORE, evidence=jumps(2.0))
    n.propose(RAM, 10, kind=SCORE, evidence=jumps(1.0))
    assert at(n.best(SCORE)) == (RAM, 20)


def test_nothing_is_dropped_and_a_persons_word_comes_first() -> None:
    k = Knowledge("arena")
    made = {o: k.propose(RAM, o, kind=SCORE, evidence=e) for o, e in GUESSES.items()}
    # The only one left is button-moved: still a score guess, and seated.
    k.reject(made[502].id)
    k.reject(made[1001].id)
    assert at(k.best(SCORE)) == at(seat(k)) == (RAM, 639)
    assert not k.get(made[639].id).rejected
    # A person's word: first, moved by a button or not.
    k = Knowledge("arena")
    made = {o: k.propose(RAM, o, kind=SCORE, evidence=e) for o, e in GUESSES.items()}
    k.confirm(made[639].id)
    assert at(k.best(SCORE)) == at(seat(k)) == (RAM, 639)


def test_other_kinds_are_ranked_as_before() -> None:
    k = Knowledge("g")
    # A position the stick moves keeps its place: that is what a position is.
    k.propose(
        RAM, 5, kind=VariableKind.POSITION, evidence=[Evidence("t", "", 3.0), linked("Left", 1.0)]
    )
    k.propose(RAM, 6, kind=VariableKind.POSITION, evidence=[Evidence("t", "", 3.5)])
    assert at(k.best(VariableKind.POSITION)) == (RAM, 5)
    # Progress and health a button moves keep theirs too.
    k.propose(
        RAM, 30, kind=VariableKind.PROGRESS, evidence=[Evidence("t", "", 3.0), linked("A", 1.0)]
    )
    k.propose(RAM, 31, kind=VariableKind.PROGRESS, evidence=[Evidence("t", "", 3.5)])
    assert at(k.best(VariableKind.PROGRESS)) == (RAM, 30)
    k.propose(
        RAM, 40, kind=VariableKind.HEALTH, evidence=[Evidence("t", "", 3.0), linked("A", 1.0)]
    )
    k.propose(RAM, 41, kind=VariableKind.HEALTH, evidence=[Evidence("t", "", 3.5)])
    assert at(k.best(VariableKind.HEALTH)) == (RAM, 40)
    # And a life count a button moves comes after, as T-1113 has it.
    k.propose(RAM, 50, kind=VariableKind.LIVES, evidence=[Evidence("t", "", 3.0), linked("A", 1.0)])
    k.propose(RAM, 51, kind=VariableKind.LIVES, evidence=[Evidence("t", "", 2.0)])
    assert at(k.best(VariableKind.LIVES)) == (RAM, 51)


def test_the_score_row_follows_the_score_no_button_moves(
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection.connect("fake", seed=3)
    k = teach(discovery, bus)  # the racer's own score, without a button's link
    score = k.at(RAM, RACER.score)
    assert score is not None
    # A heavier score guess the buttons move, as the PC's knowledge had it.
    shot = k.propose(
        RAM,
        RACER.frame,
        encoding=Encoding.U16LE,
        kind=SCORE,
        name="Shots",
        evidence=[*SURE, Evidence("extra", "Planted.", 2.0), linked("A or B", 1.5)],
    )
    bus.publish(DiscoveryUpdated((shot,), (), (), ()))
    assert sum(e.weight for e in shot.evidence) > sum(e.weight for e in score.evidence)
    monkeypatch.setattr(discovery, "score_rises", lambda variable_id: (12, 0))
    bus.publish(GoStarted(0))
    bus.publish(GoStarted(100))
    assert rewards.profile is not None
    row = rewards.profile.find(SCORE_RISES_ID)
    assert row is not None and row.trigger.variable_id == score.id
