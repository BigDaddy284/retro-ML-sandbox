"""T-1139: at a title, one press of each button to find the way into play.

On Boss's PC (10 Dec, T-1137's build) Batman's goes started on the title, where
nothing moves with the AI's buttons, so they looked for the AI as they played
(T-1124). Random presses went into the password screen, its letter cursor (it moved
with "right" only) was taken for the AI, and every go after started on the password
screen and never played. Pressing Start on the title begins the game. Now, before
the first go, the AI presses each button of the pad once from the start, lets the
game run on, and looks for itself; where something answers to three buttons or
more, the goes start there.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import replace

import pytest

import retro_ai_lab.training.service as module
from retro_ai_lab.core import EmulatorError
from retro_ai_lab.core.types import Frame
from retro_ai_lab.emulator.base import Button
from retro_ai_lab.training import Mode
from retro_ai_lab.understanding.knowledge import Confidence
from retro_ai_lab.understanding.player import PlayerFinding
from tests.unit.training import test_service as service_tests
from tests.unit.training.test_service import Lab

lab = service_tests.lab  # the practice game behind the real services (pytest fixture)

GO = 50  # steps in a go, as the fixture has it
FRAMES = 4  # frames a step, as the fixture has it
PRESSES = 7 * len(module.WAY_IN_WAITS)  # each of the practice pad's 7 buttons at each wait


def finding(confidence: Confidence, buttons: tuple[str, ...], at: int = 30) -> PlayerFinding:
    return PlayerFinding(None, (at, 45), frozenset(buttons), 8, confidence)


PLAYER = finding(Confidence.HIGH, ("a", "left", "right"))
BIGGER = finding(Confidence.HIGH, ("a", "b", "left", "right"), at=60)
CURSOR = finding(Confidence.MEDIUM, ("down", "up"))  # a menu's cursor moves so

Rule = Callable[[str | None, int], PlayerFinding | None]


class Pad:
    """Stands in for looking for the AI on the screen. What it answers depends on
    the button pressed alone in the first step after the game was last loaded, and
    on the frames run since: as a title that a press and a wait lead on from."""

    def __init__(self, lab: Lab, monkeypatch: pytest.MonkeyPatch, rule: Rule) -> None:
        self.lab = lab
        self.rule = rule
        self.first: str | None = None  # the button pressed alone in the first step
        self.steps = 0  # steps since the last load
        self.frames = 0  # frames since the last load
        self.where: bytes = b""  # the game where the steps since the last load began
        self.asked: list[tuple[str | None, int]] = []
        self.wheres: list[bytes] = []  # where the steps before each look began
        self.history: list[tuple[tuple[str, ...], int]] = []  # steps since the last load
        self.seen: dict[tuple[str | None, int], bytes] = {}
        adapter = lab.adapter()
        load, step = adapter.load_state, adapter.step

        def loading(slot: str) -> None:
            load(slot)
            self.first, self.steps, self.frames = None, 0, 0
            self.history = []

        def picture() -> Frame:
            # What the screen shows follows from every press since the last load: no
            # two ways there look the same (T-1140 looks at a screen seen before once).
            shown = repr(self.history).encode()
            return Frame(width=len(shown), height=1, channels=1, pixels=shown)

        def stepping(frames: int = 1, *, pressed: Iterable[Button] | None = None, **kw: object):  # type: ignore[no-untyped-def]
            held = tuple(pressed) if pressed is not None else ()
            if self.steps == 0:
                self.where = adapter.game.snapshot()
                if len(held) == 1:
                    self.first = held[0].name
            self.steps += 1
            self.frames += frames
            self.history.append((tuple(b.name for b in held), frames))
            result = step(frames, pressed=pressed, **kw)  # type: ignore[arg-type]
            return replace(result, frame=picture()) if kw.get("screenshot") else result

        monkeypatch.setattr(adapter, "load_state", loading)
        monkeypatch.setattr(adapter, "step", stepping)
        monkeypatch.setattr(adapter, "capture_frame", picture)
        monkeypatch.setattr(module, "find_player_in_game", self)

    def __call__(self, *_a: object, **_kw: object) -> PlayerFinding | None:
        game = self.lab.adapter().game
        waited = max(0, self.frames // FRAMES - 1)  # the steps after the press
        self.asked.append((self.first, waited))
        self.wheres.append(self.where if self.steps else game.snapshot())
        found = self.rule(self.first, waited)
        if found is not None:
            self.seen[(self.first, waited)] = game.snapshot()
        return found


def start_after(button: str, steps: int, found: PlayerFinding) -> Rule:
    """A title that ``button`` and a wait of ``steps`` lead into play from."""

    def rule(first: str | None, waited: int) -> PlayerFinding | None:
        return found if first == button and waited > steps else None

    return rule


def play_goes(lab: Lab, goes: int) -> None:
    t = lab.training
    for _ in range(goes * GO * 2):
        if len(lab.finished) >= goes:
            return
        t.step()
    raise AssertionError("the goes did not end")


def said(caplog: pytest.LogCaptureFixture, part: str) -> list[str]:
    return [r.getMessage() for r in caplog.records if part in r.getMessage()]


# ------------------------------------------------------------ criterion 1


def test_start_and_a_wait_lead_into_play_and_the_goes_start_there(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    k = lab.connect()
    pad = Pad(lab, monkeypatch, start_after("start", 100, PLAYER))
    caplog.set_level(logging.INFO)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    harness = t.harness
    assert harness is not None
    taken = harness.taken
    assert t.step()  # the first go begins, from where Start and the wait led
    assert pad.asked[0] == (None, 0)  # the start itself: nothing moves there
    # Start, 30 steps: nothing yet; 120 steps: play. Waiting longer is not tried.
    assert ("start", 30) in pad.asked and ("start", 120) in pad.asked
    assert ("start", 240) not in pad.asked
    # Every button of the pad was pressed, Start too (the AI does not play with it).
    pressed = {b for b, _ in pad.asked[1:]}
    assert pressed == {b.name for b in lab.adapter().buttons()}
    assert harness.taken == taken + 1
    found_at = pad.seen[("start", 120)]
    adapter = lab.adapter()
    assert adapter._slots[harness.slot] == found_at
    assert adapter._slots[module.PLAY_SLOT] == found_at
    assert k.player == PLAYER
    assert said(caplog, "pressed each button once") == [
        "It pressed each button once and waited: after pressing start and 120 steps of "
        f"waiting it found itself. {PLAYER.describe()} The goes start there from now on, "
        "where it plays."
    ]
    # The goes do not look for the AI as they play: it is found.
    asked = len(pad.asked)
    play_goes(lab, 2)
    assert len(pad.asked) == asked
    assert harness.taken == taken + 1
    t.stop()


# ------------------------------------------------------------ criterion 2


def test_of_two_ways_in_the_one_that_answers_to_more_buttons_is_taken(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    k = lab.connect()

    def rule(first: str | None, waited: int) -> PlayerFinding | None:
        if first == "a" and waited >= 30:
            return PLAYER  # a in front of start on the pad: found first
        if first == "start" and waited >= 30:
            return BIGGER
        return None

    pad = Pad(lab, monkeypatch, rule)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    harness = t.harness
    assert harness is not None
    assert t.step()
    assert k.player == BIGGER
    assert lab.adapter()._slots[harness.slot] == pad.seen[("start", 30)]
    # Every press was made from the same screen: the start, where the first look was.
    # The start; three waits for each of up, down, left, right and b; one for a and start.
    assert len(pad.wheres) == 1 + 3 * 5 + 1 + 1
    assert all(w == pad.wheres[0] for w in pad.wheres)
    t.stop()


# ------------------------------------------------------------ criterion 3


def test_a_cursor_is_waited_past_and_play_after_it_is_taken(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    k = lab.connect()

    def rule(first: str | None, waited: int) -> PlayerFinding | None:
        if first == "start":
            return PLAYER if waited >= 240 else CURSOR  # a menu, then the stage
        return None

    pad = Pad(lab, monkeypatch, rule)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    assert t.step()
    assert [w for b, w in pad.asked if b == "start"] == [30, 120, 240]
    assert k.player == PLAYER
    t.stop()


def test_where_only_a_cursor_answers_the_start_stays_and_the_goes_look(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    k = lab.connect()
    pad = Pad(lab, monkeypatch, start_after("down", 0, CURSOR))
    caplog.set_level(logging.INFO)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    harness = t.harness
    assert harness is not None
    taken = harness.taken
    start = lab.adapter()._slots[harness.slot]
    assert t.step()  # the first go begins where the goes began: the title
    asked = len(pad.asked)  # the start, and each button at each wait
    assert asked == 1 + PRESSES * (1 + module.WAY_IN_DEEPER)  # and again from 3 screens
    assert harness.taken == taken
    assert lab.adapter()._slots[harness.slot] == start
    assert k.player is None
    assert said(caplog, "pressed each button once") == [
        "It pressed each button once and waited: at most 2 buttons moved anything "
        "(down, up), a menu's cursor more likely than itself. The goes look for it as "
        "they play."
    ]
    play_goes(lab, 1)
    assert len(pad.asked) > asked  # the goes looked for it as they played (T-1124)
    t.stop()


def test_where_nothing_answers_the_game_is_put_back_at_the_start(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab.connect()
    pad = Pad(lab, monkeypatch, lambda first, waited: None)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    harness = t.harness
    assert harness is not None
    taken = harness.taken
    start = lab.adapter()._slots[harness.slot]
    assert t.step()
    assert len(pad.asked) == 1 + PRESSES * (1 + module.WAY_IN_DEEPER)
    assert all(w == pad.wheres[0] for w in pad.wheres)
    assert harness.taken == taken
    assert lab.adapter()._slots[harness.slot] == start
    t.stop()


# ------------------------------------------------------------ criterion 4


def test_a_pinned_spot_presses_nothing(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    lab.connect()
    pad = Pad(lab, monkeypatch, start_after("start", 0, PLAYER))
    t = lab.training
    t.pin_spot()
    t.start(Mode.INDEPENDENT)
    harness = t.harness
    assert harness is not None
    taken = harness.taken
    assert t.step()
    assert pad.asked == [(None, 0)]  # the start only: the person chose the spot
    assert harness.taken == taken
    t.stop()


def test_a_start_where_the_ai_sees_itself_presses_nothing(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab.connect()

    def rule(first: str | None, waited: int) -> PlayerFinding | None:
        return PLAYER if first is None else BIGGER

    pad = Pad(lab, monkeypatch, rule)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    assert t.step()
    assert pad.asked == [(None, 0)]
    assert lab.discovery.knowledge is not None
    assert lab.discovery.knowledge.player == PLAYER
    t.stop()


# ------------------------------------------------------------ criterion 5


def test_the_emulator_failing_during_the_presses_leaves_the_start(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    k = lab.connect()
    calls = {"n": 0}

    def rule(first: str | None, waited: int) -> PlayerFinding | None:
        calls["n"] += 1
        if calls["n"] == 3:
            raise EmulatorError("the link stumbled")
        return None

    Pad(lab, monkeypatch, rule)
    caplog.set_level(logging.INFO)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    harness = t.harness
    assert harness is not None
    taken = harness.taken
    assert t.step()
    assert said(caplog, "Could not try the buttons one at a time") == [
        "Could not try the buttons one at a time: the link stumbled"
    ]
    assert k.player is None
    assert harness.taken == taken
    t.stop()
