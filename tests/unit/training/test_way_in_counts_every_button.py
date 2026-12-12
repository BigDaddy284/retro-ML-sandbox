"""T-1160: play is told by every button that moves something on the screen.

On Boss's PC (12 Dec, T-1158's build) Excitebike's way in reached the race, but took
it in only 2 fresh starts of 4. In the other two the look for the AI found the bike
answering to up and down and a gauge at the foot of the screen answering to A and B:
two buttons on the thing found, short of the three that tell play from a menu's
cursor, and the race was passed over. Met as the goes played it was passed over again
(T-1143). The way in and the goes now count every button that moved anything.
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
from tests.unit.training.test_way_in_by_what_changed import Menu, said

lab = service_tests.lab  # the practice game behind the real services (pytest fixture)

# Found where nothing moves by itself and nothing else moves with its two buttons.
MENU = {"still": True, "alone": True}
TWO = frozenset({"down", "up"})
# A rider that answers to up and down, where A and B move a gauge.
RIDER = PlayerFinding(None, (68, 156), TWO, 6, Confidence.MEDIUM, answered=TWO | {"a", "b"}, **MENU)
# A menu's cursor: up and down move it, and nothing else moves with any button.
CURSOR = PlayerFinding(None, (40, 100), TWO, 6, Confidence.MEDIUM, answered=TWO, **MENU)


class Race(Menu):
    """T-1158's title, with what the look for the AI finds on the race and on the track
    screen before it given."""

    def __init__(
        self,
        lab: Lab,
        monkeypatch: pytest.MonkeyPatch,
        *,
        race: PlayerFinding | None,
        track: PlayerFinding | None = None,
    ) -> None:
        self.found = {"race": race, "track": track}
        super().__init__(lab, monkeypatch)

    def look(self, *_a: object, **_kw: object) -> PlayerFinding | None:
        screen = self.shown.now()
        self.looks.append((screen, tuple(self.presses)))
        return self.found.get(screen)


def passed(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if "It looks on." in r.getMessage()]


# ------------------------------------------------------------ criterion 3


def test_a_screen_where_four_buttons_move_two_things_is_play(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    k = lab.connect()
    race = Race(lab, monkeypatch, race=RIDER)
    caplog.set_level(logging.INFO)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    harness = t.harness
    assert harness is not None
    taken = harness.taken
    assert t.step()  # the first go begins, in play
    assert harness.taken == taken + 1
    assert race.kept[harness.slot][0].now() == "race"
    assert k.player == RIDER and k.player.buttons == TWO  # the rider, not the gauge
    assert said(caplog, "pressed each button once") == [
        "It pressed each button once and waited: after pressing start and 30 steps, then "
        f"start and 120 steps of waiting it found itself. {RIDER.describe()} The goes "
        "start there from now on, where it plays."
    ]
    t.stop()


def test_a_screen_where_two_buttons_in_all_move_anything_is_passed_over(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    k = lab.connect()
    race = Race(lab, monkeypatch, race=CURSOR)
    caplog.set_level(logging.INFO)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    harness = t.harness
    assert harness is not None
    taken = harness.taken
    start = race.kept[harness.slot]
    assert t.step()
    assert harness.taken == taken and race.kept[harness.slot] == start
    assert k.player is None
    assert said(caplog, "pressed each button once") == [
        "It pressed each button once and waited: at most 2 buttons moved anything "
        "(down, up), a menu's cursor more likely than itself. The goes look for it as "
        "they play."
    ]
    t.stop()


def test_the_screen_where_more_buttons_move_something_is_taken(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # The track screen before the race has a cursor (two buttons in all); the race,
    # reached later, a rider with as many buttons of its own and two more that move a
    # gauge. The race is taken.
    k = lab.connect()
    race = Race(lab, monkeypatch, race=RIDER, track=CURSOR)
    caplog.set_level(logging.INFO)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    harness = t.harness
    assert harness is not None
    assert t.step()
    assert race.kept[harness.slot][0].now() == "race"
    assert k.player == RIDER
    # The cursor on the track screen was found first, and was not kept.
    screens = [screen for screen, _ in race.looks]
    assert "track" in screens and screens.index("track") < screens.index("race")
    assert len(said(caplog, "of waiting it found itself")) == 1
    t.stop()


# ------------------------------------------------------------ criterion 4


@pytest.fixture
def no_press_leads_into_play(monkeypatch: pytest.MonkeyPatch) -> None:
    """The start's presses lead nowhere: the goes look as they play (T-1124)."""
    monkeypatch.setattr(module.TrainingService, "_way_in", lambda self, harness: False)


@pytest.mark.usefixtures("no_press_leads_into_play")
def test_a_go_takes_a_thing_alone_with_two_buttons_where_four_move_something(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    k = lab.connect()
    finder = Finder(lab, [None, RIDER])
    monkeypatch.setattr(module, "find_player_in_game", finder)
    caplog.set_level(logging.INFO)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    harness = t.harness
    assert harness is not None
    taken = harness.taken
    play_goes(lab, 2)  # go 1 finds the rider at step 20; go 2 starts there
    assert finder.steps[1:] == [20]
    assert harness.taken == taken + 1 and k.player == RIDER
    assert passed(caplog) == []
    t.stop()


@pytest.mark.usefixtures("no_press_leads_into_play")
def test_a_go_passes_over_a_thing_alone_where_two_buttons_in_all_move_anything(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    k = lab.connect()
    finder = Finder(lab, [None, CURSOR, CURSOR])
    monkeypatch.setattr(module, "find_player_in_game", finder)
    caplog.set_level(logging.INFO)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    harness = t.harness
    assert harness is not None
    taken = harness.taken
    play_goes(lab, 1)
    assert finder.steps[1:] == [20, 40]
    assert harness.taken == taken and k.player is None
    assert passed(caplog) == [
        "20 steps into go 1 one thing moved alone, with down, up only (2 of 6 buttons), "
        "where nothing else moves: a menu's cursor more likely than the AI. It looks on."
    ]
    t.stop()
