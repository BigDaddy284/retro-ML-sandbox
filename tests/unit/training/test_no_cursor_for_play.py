"""T-1143: a menu's cursor met as the goes play is not taken for the AI.

On the panel of nine games on Boss's PC (T-1139's build, 10 Dec), the goes of games
that start where nothing moves with the AI's buttons looked for it as they played
(T-1124) and took anything that answered to one button or more. Blaster Master's
weapon cursor (one button) became the start of every go after, a pause screen, and
Batman's took a thing at the top of the screen (two buttons) for Batman. Now a thing
that moved alone where nothing else on the screen moves, and answers to one button or
two, is passed over: only three buttons or more is play there, as at the start
(T-1139). Where the game goes on by itself, or the button moves the world too (a
racer's road rolls on as the car speeds up), a thing that answers to one button is
taken, as before.
"""

from __future__ import annotations

import logging

import pytest

import retro_ai_lab.training.service as module
from retro_ai_lab.training import Mode
from retro_ai_lab.understanding.knowledge import Confidence
from retro_ai_lab.understanding.player import PlayerFinding, find_player
from tests.unit.training import test_service as service_tests
from tests.unit.training.test_service import Lab
from tests.unit.training.test_start_in_play import Finder, play_goes
from tests.unit.understanding.test_menu_cursor import BUTTONS, runs

lab = service_tests.lab  # the practice game behind the real services (pytest fixture)

# Moved alone where nothing else on the screen moves: a menu, a pause.
MENU = {"still": True, "alone": True}
CURSOR = PlayerFinding(None, (128, 188), frozenset({"right"}), 6, Confidence.LOW, **MENU)
ROW = PlayerFinding(None, (48, 20), frozenset({"left", "right"}), 6, Confidence.MEDIUM, **MENU)
# A car that answers to "up" only: found as the road rolled by, found where the road
# rolled on with it, and found where both were so.
CARS = [
    PlayerFinding(None, (60, 140), frozenset({"up"}), 6, Confidence.LOW, still=s, alone=a)
    for s, a in [(False, True), (True, False), (False, False)]
]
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
        "20 steps into go 1 one thing moved alone, with right only (1 of 6 buttons), "
        "where nothing else moves: a menu's cursor more likely than the AI. It looks on."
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
    assert said[0].startswith("20 steps into go 1 one thing moved alone, with left, right only")
    assert said[1].startswith("20 steps into go 2 one thing moved alone, with left, right only")


@pytest.mark.parametrize("car", CARS, ids=["road-rolls-by", "road-rolls-with-it", "both"])
def test_a_one_button_thing_found_as_the_game_goes_on_is_taken(
    car: PlayerFinding,
    lab: Lab,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    k = lab.connect()
    finder = Finder(lab, [None, car])
    monkeypatch.setattr(module, "find_player_in_game", finder)
    caplog.set_level(logging.INFO)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    harness = t.harness
    assert harness is not None
    taken = harness.taken
    play_goes(lab, 2)  # go 1 finds the car at step 20; go 2 starts there
    assert finder.steps[1:] == [20]
    assert harness.taken == taken + 1 and k.player == car
    assert passed(caplog) == []
    t.stop()


def test_the_screen_it_was_found_on_is_not_saved() -> None:
    """Where it was found says nothing of what it is: the saved finding is the same."""
    saved = CURSOR.to_dict()
    assert "still" not in saved and "alone" not in saved
    again = PlayerFinding.from_dict(saved)
    assert again == CURSOR and not again.still and not again.alone


def test_a_finding_says_whether_anything_else_moved_where_it_was_found() -> None:
    """With no button held, nothing on a menu moves; on a racer's screen the road does."""
    on_a_menu = find_player(runs(steps=frozenset(), hero=True), BUTTONS)
    assert on_a_menu is not None and on_a_menu.still and on_a_menu.alone
    as_it_goes_on = find_player(runs(steps=frozenset({"a", "b"}), walker=True), BUTTONS)
    assert as_it_goes_on is not None and not as_it_goes_on.still


def test_a_finding_says_whether_its_buttons_moved_anything_else() -> None:
    """Left and right walk the hero and run the letters' cursor on: it is not alone."""
    both = find_player(runs(steps=frozenset({"left", "right"}), repeat=1, hero=True), BUTTONS)
    assert both is not None and both.buttons == {"left", "right"}
    assert both.still and not both.alone
