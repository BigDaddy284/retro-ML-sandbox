"""T-1143: a menu's cursor met as the goes play is not taken for the AI.

On the panel of nine games on Boss's PC (T-1139's build, 10 Dec), the goes of games
that start where nothing moves with the AI's buttons looked for it as they played
(T-1124) and took anything that answered to one button or more. Blaster Master's
weapon cursor (one button) became the start of every go after, a pause screen, and
Batman's took a thing at the top of the screen (two buttons) for Batman. Now only
something that answers to three buttons or more is play, as at the start (T-1139).
"""

from __future__ import annotations

import logging

import pytest

import retro_ai_lab.training.service as module
from retro_ai_lab.training import Mode
from retro_ai_lab.understanding.knowledge import Confidence
from retro_ai_lab.understanding.player import PlayerFinding
from tests.unit.training import test_service as service_tests
from tests.unit.training.test_service import Lab
from tests.unit.training.test_start_in_play import Finder, play_goes

lab = service_tests.lab  # the practice game behind the real services (pytest fixture)

CURSOR = PlayerFinding(None, (128, 188), frozenset({"right"}), 6, Confidence.LOW)
ROW = PlayerFinding(None, (48, 20), frozenset({"left", "right"}), 6, Confidence.MEDIUM)
PLAYER = PlayerFinding(None, (30, 45), frozenset({"a", "left", "right"}), 6, Confidence.HIGH)


@pytest.fixture(autouse=True)
def no_press_leads_into_play(monkeypatch: pytest.MonkeyPatch) -> None:
    """The start's presses (T-1139, T-1140) lead nowhere: the goes look as they play."""
    monkeypatch.setattr(module.TrainingService, "_way_in", lambda self, harness: False)


def passed(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if "It looks on." in r.getMessage()]


def test_cursors_are_passed_over_and_the_player_after_them_is_taken(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    k = lab.connect()
    # The start; go 1 at steps 20 and 40; go 2 at step 20.
    finder = Finder(lab, [None, CURSOR, ROW, PLAYER])
    monkeypatch.setattr(module, "find_player_in_game", finder)
    caplog.set_level(logging.INFO)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    harness = t.harness
    assert harness is not None
    taken = harness.taken
    play_goes(lab, 1)
    assert finder.steps[1:] == [20, 40]
    assert harness.taken == taken and k.player is None  # neither cursor was taken
    # Said once in the go, of the first thing passed over.
    assert passed(caplog) == [
        "20 steps into go 1 something moved with right only (1 of 6 buttons): a menu's "
        "cursor more likely than the AI. It looks on."
    ]
    play_goes(lab, 3)  # go 2 finds the player at step 20; go 3 starts there
    assert finder.steps[1:4] == [20, 40, 20]
    assert harness.taken == taken + 1 and k.player == PLAYER
    assert len(passed(caplog)) == 1
    t.stop()


def test_each_go_says_once_what_it_passed_over(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    lab.connect()
    finder = Finder(lab, [None] + [ROW] * 10)
    monkeypatch.setattr(module, "find_player_in_game", finder)
    caplog.set_level(logging.INFO)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    play_goes(lab, 2)
    t.stop()
    said = passed(caplog)
    assert len(said) == 2
    assert said[0].startswith("20 steps into go 1 something moved with left, right only")
    assert said[1].startswith("20 steps into go 2 something moved with left, right only")
