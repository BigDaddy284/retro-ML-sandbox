"""T-1119: a life that went whatever was played is not searched for.

On Boss's PC (5 Dec, screens saved at each life counted) Batman's bytes taken for
lives fell as the stage loaded, every go: the title fading, the stage card, Batman
dropping in. The game said so (T-1109: "it fell at the same steps every time"), yet
the go searched 48 to 72 tries for a way past each time, found none, and cut the
way it remembered back to nothing, so every go began again at the title. Here a go
the game has told that the life went whatever was played neither searches nor
blames the way it remembers.
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.emulator.fake import toy_hopper
from retro_ai_lab.services.discovery import DiscoveryUpdated
from retro_ai_lab.training.episode import EpisodeRunner, EpisodeSignals
from retro_ai_lab.understanding.knowledge import VariableKind
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_falls_asked import ANYWAY, EARNED, Asked, go, lives_of
from tests.unit.training.test_fell_anyway import COUNT, CountdownHopper
from tests.unit.training.test_going_back import DIED_AT, SURE, Lab
from tests.unit.training.test_last_chance_in_a_go import LOG, said
from tests.unit.training.test_rises_asked import Keeper

lab = going_back.lab  # the practice game behind the real services (pytest fixture)

PASSED = "fell whatever was played, so the AI looks for no way past it"


class Watching:
    """Notes each search for a way past and each loss let stand, and lets them run."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.sought = 0
        self.stood = 0
        seek, stands = EpisodeRunner._seek, EpisodeRunner._loss_stands

        def seeking(runner: EpisodeRunner) -> bool:
            self.sought += 1
            return seek(runner)

        def standing(runner: EpisodeRunner) -> None:
            self.stood += 1
            stands(runner)

        monkeypatch.setattr(EpisodeRunner, "_seek", seeking)
        monkeypatch.setattr(EpisodeRunner, "_loss_stands", standing)


def walk_to_the_gap(lab: Lab, r: EpisodeRunner, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger=LOG):
        for _ in range(DIED_AT):
            assert r.step()


def test_no_search_where_the_game_said_the_life_went_anyway(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    Asked(monkeypatch, lab, ANYWAY)
    watching = Watching(monkeypatch)
    keeper = Keeper()
    r = go(lab, keeper)  # it walks right, and the life goes at the gap
    walk_to_the_gap(lab, r, caplog)
    lives = lives_of(lab)
    assert keeper.told == [(lives.id, True)]
    assert (watching.sought, watching.stood) == (0, 0)
    assert r.ways_sought == 0 and r.times_back == 0
    assert lab.game.state.lives == toy_hopper.START_LIVES - 1  # the life stays lost
    assert any(line == f"Lives {PASSED} and keeps the way it remembers." for line in said(caplog))
    r.finish()


@pytest.mark.parametrize("answer", [EARNED, None])
def test_searched_for_as_ever_where_the_game_did_not_say_so(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, answer: object
) -> None:
    Asked(monkeypatch, lab, answer)
    watching = Watching(monkeypatch)
    r = go(lab, Keeper())
    walk_to_the_gap(lab, r, caplog)
    assert watching.sought == 1 and r.ways_sought == 1
    assert not any(PASSED in line for line in said(caplog))
    r.finish()


@pytest.mark.parametrize("asked_about_both", [True, False])
def test_searched_for_where_not_every_value_was_said_to_go_anyway(
    lab: Lab,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    asked_about_both: bool,
) -> None:
    """Lives counted on two values in one step: the game says one went anyway, and
    the other was the play's, or was not asked about. Not every one: the search
    goes on."""
    lab.teach()
    other = lab.knowledge.propose("ram", 40, kind=VariableKind.LIVES, name="Other", evidence=SURE)
    lab.bus.publish(DiscoveryUpdated((other,), (), (), ()))
    lives = lives_of(lab)
    real = EpisodeSignals.take_falls

    def take_falls(signals: EpisodeSignals) -> tuple[str, ...]:
        fell = real(signals)
        return (*fell, other.id) if fell else fell  # the other fell with it

    monkeypatch.setattr(EpisodeSignals, "take_falls", take_falls)
    Asked(monkeypatch, lab, lambda value: ANYWAY if value.id == lives.id else EARNED)
    watching = Watching(monkeypatch)
    keeper = Keeper(worth=lambda var_id: asked_about_both or var_id == lives.id)
    r = go(lab, keeper)
    walk_to_the_gap(lab, r, caplog)
    told = [(lives.id, True), (other.id, False)] if asked_about_both else [(lives.id, True)]
    assert keeper.told == told
    assert watching.sought == 1
    assert not any(PASSED in line for line in said(caplog))
    r.finish()


def test_the_way_remembered_is_kept_through_a_clock(
    lab: Lab, caplog: pytest.LogCaptureFixture
) -> None:
    """The practice hopper with a countdown taken for lives (Batman's bytes at the stage
    start): the real question and the real discovery service. Each tick is told
    "anyway" while the go stands still: no search, and nothing is cut."""
    countdown = CountdownHopper(0)
    lab.adapter._game = countdown
    lab.game = countdown
    lab.teach()
    clock = lab.knowledge.propose(
        "ram", COUNT, kind=VariableKind.LIVES, name="Countdown", evidence=[SURE[0]] * 2
    )
    lab.bus.publish(DiscoveryUpdated((clock,), (), (), ()))
    assert lives_of(lab).id == clock.id
    discovery = lab.discovery
    stand = lab.move()
    lab.agent.script.extend([stand] * 45)
    r = go(
        lab,
        None,
        fall_worth_asking=discovery.fall_worth_asking,
        fall_answered=discovery.fall_answered,
    )
    with caplog.at_level(logging.INFO, logger=LOG):
        for _ in range(45):
            assert r.step()
    lines = said(caplog)
    passed = [line for line in lines if PASSED in line]
    asked = discovery.unlost.counts(clock.id)[0]
    assert asked == 2 and len(passed) == 2  # each tick the game was asked about
    assert passed[0] == f"Countdown {PASSED} and keeps the way it remembers."
    assert not any("with no way past" in line for line in lines)
    r.finish()
