"""T-1124: goes that start where nothing moves with the AI's buttons start where it plays.

On Boss's PC (6 Dec, T-1123's build) Batman's goes all started on the title screen,
where the game was when the AI was connected: "Pressing the buttons moved nothing on
the screen; the AI can't see itself yet." Every go spent its first 80 steps or more on
the title, the black screen and the STAGE 1-1 card, took values that fall there for
life counts, and some never left the title or the password screen. Now a go that
starts so looks for the AI on the screen as it plays, at set steps; where a thing
moves with its buttons, that spot is saved, and the goes start from it from the next
go on.
"""

from __future__ import annotations

import logging

import pytest

import retro_ai_lab.training.service as module
from retro_ai_lab.core import ConfigurationError, EmulatorError
from retro_ai_lab.training import Mode
from retro_ai_lab.training.episode import LOOK_FOR_PLAY_AT
from retro_ai_lab.understanding.knowledge import Confidence
from retro_ai_lab.understanding.player import PlayerFinding
from tests.unit.training import test_service as service_tests
from tests.unit.training.test_service import Lab

lab = service_tests.lab  # the practice game behind the real services (pytest fixture)

GO = 50  # steps in a go, as the fixture has it
FOUND = "it found itself"


def finding(confidence: Confidence, buttons: tuple[str, ...]) -> PlayerFinding:
    return PlayerFinding(None, (30, 45), frozenset(buttons), 8, confidence)


SURE = finding(Confidence.HIGH, ("a", "left", "right"))
TWO = finding(Confidence.MEDIUM, ("down", "up"))  # a menu's cursor moves so
ONE = finding(Confidence.LOW, ("left",))


class Finder:
    """Stands in for looking for the AI on the screen: the answers in turn, then None.
    Notes the game's state and the go's step at each call."""

    def __init__(self, lab: Lab, answers: list[PlayerFinding | None]) -> None:
        self.lab = lab
        self.answers = list(answers)
        self.calls = 0
        self.seen: list[bytes] = []
        self.steps: list[int | None] = []

    def __call__(self, *_a: object, **_kw: object) -> PlayerFinding | None:
        self.calls += 1
        self.seen.append(self.lab.adapter().game.snapshot())
        runner = self.lab.training.episode
        self.steps.append(None if runner is None else runner.steps)
        return self.answers.pop(0) if self.answers else None


@pytest.fixture(autouse=True)
def no_press_leads_into_play(monkeypatch: pytest.MonkeyPatch) -> None:
    """These goes start where one press of a button and a wait lead nowhere either
    (T-1139: that is when the goes look as they play; tested in test_way_in.py)."""
    monkeypatch.setattr(module.TrainingService, "_way_in", lambda self, harness: False)


def play_goes(lab: Lab, goes: int) -> None:
    t = lab.training
    for _ in range(goes * GO * 2):
        if len(lab.finished) >= goes:
            return
        t.step()
    raise AssertionError("the goes did not end")


def looks_at(steps: int) -> list[int]:
    return sorted(n for n in LOOK_FOR_PLAY_AT if n <= steps)


# ------------------------------------------------------------ the service


def test_a_go_that_finds_itself_moves_the_start_there(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    k = lab.connect()
    finder = Finder(lab, [None, None, SURE])  # the start, step 20, step 40
    monkeypatch.setattr(module, "find_player_in_game", finder)
    caplog.set_level(logging.INFO)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    harness = t.harness
    assert harness is not None
    taken = harness.taken
    play_goes(lab, 1)
    assert finder.calls == 3 and finder.steps[1:] == [20, 40]
    assert harness.taken == taken  # not moved while the go is on
    assert k.player is None
    found_at = finder.seen[2]
    t.step()  # the next go: it starts where the AI found itself
    assert harness.taken == taken + 1
    adapter = lab.adapter()
    assert adapter._slots[harness.slot] == found_at
    assert adapter._slots[module.PLAY_SLOT] == found_at
    assert k.player == SURE
    said = [r.getMessage() for r in caplog.records if FOUND in r.getMessage()]
    assert said == [
        "The goes started where nothing on the screen moved with the AI's buttons (a title "
        "or a menu, most likely). 40 steps into go 1 it found itself: "
        f"{SURE.describe()} The goes start there from now on, where it plays."
    ]
    # It looks no more: the second go and the third ask nothing.
    play_goes(lab, 3)
    assert finder.calls == 3
    assert harness.taken == taken + 1
    t.stop()


@pytest.mark.parametrize("found", [TWO, ONE])
def test_a_thing_that_moves_with_one_button_or_two_is_passed_over(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, found: PlayerFinding
) -> None:
    """Something moving with one button or two where nothing did at the start: a
    menu's cursor, more likely than play (T-1143, which changed this test: T-1124 took
    it). The start stays, and the goes look on."""
    k = lab.connect()
    finder = Finder(lab, [None, found])
    monkeypatch.setattr(module, "find_player_in_game", finder)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    harness = t.harness
    assert harness is not None
    taken = harness.taken
    play_goes(lab, 2)
    assert finder.steps[1:] == looks_at(GO) * 2  # looked at each of its steps in both goes
    assert harness.taken == taken and k.player is None
    t.stop()


def test_nothing_found_moves_nothing(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    lab.connect()
    finder = Finder(lab, [None] * 40)
    monkeypatch.setattr(module, "find_player_in_game", finder)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    harness = t.harness
    assert harness is not None
    taken = harness.taken
    play_goes(lab, 2)
    # Asked at each of its steps in both goes, and the start never moved.
    assert finder.steps[1:] == looks_at(GO) * 2
    assert harness.taken == taken
    assert lab.discovery.knowledge is not None and lab.discovery.knowledge.player is None
    t.stop()


def test_a_start_where_the_ai_finds_itself_is_not_looked_past(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab.connect()
    finder = Finder(lab, [TWO, SURE, SURE])
    monkeypatch.setattr(module, "find_player_in_game", finder)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    harness = t.harness
    assert harness is not None
    taken = harness.taken
    play_goes(lab, 2)
    assert finder.calls == 1  # the start only: something moves there
    assert harness.taken == taken
    t.stop()


def test_a_pinned_spot_stays_the_start(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    lab.connect()
    finder = Finder(lab, [None, SURE, SURE])
    monkeypatch.setattr(module, "find_player_in_game", finder)
    t = lab.training
    t.pin_spot()
    t.start(Mode.INDEPENDENT)
    harness = t.harness
    assert harness is not None
    taken = harness.taken
    play_goes(lab, 2)
    assert finder.calls == 1  # the person chose the spot: no looking past it
    assert harness.taken == taken
    t.stop()


def test_another_start_looks_again(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    lab.connect()
    finder = Finder(lab, [None] * 40)
    monkeypatch.setattr(module, "find_player_in_game", finder)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    play_goes(lab, 1)
    t.stop()
    asked = finder.calls
    assert finder.steps[1:] == looks_at(GO)
    finder.answers = [SURE]  # found at the start this time: nothing moves past it
    t.start(Mode.INDEPENDENT)
    play_goes(lab, 2)
    t.stop()
    assert finder.calls == asked + 1


# ------------------------------------------------------------ the runner


def test_the_runner_asks_at_its_steps_until_told_yes(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(module, "find_player_in_game", lambda *a, **kw: SURE)  # in play
    lab.connect()
    t = lab.training
    t.start(Mode.INDEPENDENT)
    assert t.step()  # the go begins
    runner = t.episode
    assert runner is not None
    asked: list[int] = []

    def look() -> bool:
        asked.append(runner.steps)
        return runner.steps >= 40

    runner.set_play_seeker(look)
    while runner.steps < GO - 1 and t.step():
        pass
    assert asked == [20, 40]
    # Nobody asks: nothing is asked.
    runner.set_play_seeker(None)
    with pytest.raises(ConfigurationError):
        runner.set_play_seeker("look")  # type: ignore[arg-type]
    t.stop()


def test_a_link_lost_while_looking_ends_the_go(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "find_player_in_game", lambda *a, **kw: SURE)
    lab.connect()
    t = lab.training
    t.start(Mode.INDEPENDENT)
    assert t.step()  # the go begins
    runner = t.episode
    assert runner is not None

    def look() -> bool:
        raise EmulatorError("gone")

    runner.set_play_seeker(look)
    while runner.steps < 20 and t.step():
        pass
    assert runner.step() is False
    assert runner.finish().ended_by == "disconnected"
