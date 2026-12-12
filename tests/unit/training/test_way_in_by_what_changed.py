"""T-1158: the way in presses again first from the screens a press changed most.

On Boss's PC (12 Dec) Excitebike's goes never left its title menu. From the title one
Start leads to a track screen at once, and a second Start there begins the race. The
first round of presses (T-1139) found five new screens; the second round (T-1140)
pressed from the first three in the pad's order: two were the attract demo, which
comes on by itself after A or B, and one the menu's cursor moved. The track screen was
fourth and was never pressed from. The new screens are now pressed from in the order
of how much the press changed the picture against waiting alone as long.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, replace

import pytest

import retro_ai_lab.training.service as module
from retro_ai_lab.core.types import Button, Frame
from retro_ai_lab.training import Mode
from retro_ai_lab.training.service import _changed_share
from retro_ai_lab.understanding.knowledge import Confidence
from retro_ai_lab.understanding.player import PlayerFinding
from tests.unit.training import test_service as service_tests
from tests.unit.training.test_service import Lab

lab = service_tests.lab  # the practice game behind the real services (pytest fixture)

FRAMES = 4  # frames a step, as the fixture has it
SIDE = 8  # the made-up screen is 8 by 8 grey pixels
PAD = ("up", "down", "left", "right", "a", "b", "start")  # the practice pad, in order
DEMO_AT = 200  # steps after which the title gives way to its demo
BIKE = PlayerFinding(None, (68, 156), frozenset({"a", "b", "down", "up"}), 6, Confidence.HIGH)


@dataclass
class Shown:
    """Where the made-up game is: steps since the start, the screen the presses led
    to, the menu's cursor, and when the race begins (None: not asked for)."""

    elapsed: int = 0
    screen: str = "title"
    cursor: int = 0
    race_at: int | None = None
    last: str = ""  # the last button pressed alone

    def now(self) -> str:
        if self.race_at is not None:
            return "race" if self.elapsed >= self.race_at else "track"
        if self.screen == "title" and self.elapsed >= DEMO_AT:
            return "demo"
        return self.screen


class Menu:
    """A title like Excitebike's as the probe saw it, over the practice game. Up and
    down move its cursor at once; left, right, a and b do nothing, and the demo comes
    on by itself after ``DEMO_AT`` steps, a little different after each button; Start
    brings the track screen on at once, and Start there begins the race 60 steps on
    (``begins`` False: it does not). The AI finds itself in the race only."""

    def __init__(self, lab: Lab, monkeypatch: pytest.MonkeyPatch, *, begins: bool = True) -> None:
        self.lab, self.begins = lab, begins
        self.shown = Shown()
        self.presses: list[str] = []  # buttons pressed alone since the last load
        self.kept: dict[str, tuple[Shown, list[str]]] = {}
        self.looks: list[tuple[str, tuple[str, ...]]] = []  # (screen, presses) at each look
        self.shots: list[tuple[str, ...]] = []  # the presses before each picture after a wait
        adapter = lab.adapter()
        load, save, step = adapter.load_state, adapter.save_state, adapter.step

        def saving(slot: str) -> None:
            save(slot)
            self.kept[slot] = (replace(self.shown), list(self.presses))

        def loading(slot: str) -> None:
            load(slot)
            shown, presses = self.kept.get(slot, (Shown(), []))
            self.shown, self.presses = replace(shown), list(presses)

        def stepping(frames: int = 1, *, pressed: Iterable[Button] | None = None, **kw: object):  # type: ignore[no-untyped-def]
            held = tuple(b.name for b in pressed) if pressed is not None else ()
            if len(held) == 1:
                self.press(held[0])
            self.shown.elapsed += max(1, frames // FRAMES)
            result = step(frames, pressed=pressed, **kw)  # type: ignore[arg-type]
            if not kw.get("screenshot"):
                return result
            self.shots.append(tuple(self.presses))
            return replace(result, frame=self.picture())

        monkeypatch.setattr(adapter, "save_state", saving)
        monkeypatch.setattr(adapter, "load_state", loading)
        monkeypatch.setattr(adapter, "step", stepping)
        monkeypatch.setattr(adapter, "capture_frame", self.picture)
        monkeypatch.setattr(module, "find_player_in_game", self.look)

    def press(self, name: str) -> None:
        shown = self.shown
        self.presses.append(name)
        shown.last = name
        screen = shown.now()
        if screen == "title" and name in ("up", "down"):
            shown.cursor = 2 if name == "up" else 1
        elif screen == "title" and name == "start":
            shown.screen = "track"
        elif screen == "track" and name == "start" and self.begins:
            shown.race_at = shown.elapsed + 60

    def picture(self) -> Frame:
        shown = self.shown
        screen = shown.now()
        pixels = bytearray([{"title": 10, "demo": 60, "track": 120, "race": 180}[screen]]) * SIDE**2
        if screen == "title":
            pixels[shown.cursor] = 250  # the cursor: one pixel of the picture
        elif screen == "demo" and shown.last:
            pixels[SIDE + PAD.index(shown.last)] = 250  # a little different each time
        return Frame(width=SIDE, height=SIDE, channels=1, pixels=bytes(pixels))

    def look(self, *_a: object, **_kw: object) -> PlayerFinding | None:
        screen = self.shown.now()
        self.looks.append((screen, tuple(self.presses)))
        return BIKE if screen == "race" else None


def said(caplog: pytest.LogCaptureFixture, part: str) -> list[str]:
    return [r.getMessage() for r in caplog.records if part in r.getMessage()]


# ------------------------------------------------------------ criterion 1


def test_start_twice_leads_into_play_past_the_demo_and_the_cursor(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    k = lab.connect()
    menu = Menu(lab, monkeypatch)
    caplog.set_level(logging.INFO)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    harness = t.harness
    assert harness is not None
    taken = harness.taken
    assert t.step()  # the first go begins, in play
    assert harness.taken == taken + 1
    assert menu.kept[harness.slot][0].now() == "race"
    assert k.player == BIKE
    assert said(caplog, "pressed each button once") == [
        "It pressed each button once and waited: after pressing start and 30 steps, then "
        f"start and 120 steps of waiting it found itself. {BIKE.describe()} The goes "
        "start there from now on, where it plays."
    ]
    # The first round reached new screens with every button, Start's the last of them
    # in the pad's order; the second round pressed from Start's first, and only it.
    firsts = list(dict.fromkeys(p[0] for _, p in menu.looks if len(p) == 1))
    assert firsts == list(PAD)
    assert {p[0] for p in menu.shots if len(p) == 2} == {"start"}
    t.stop()


# ------------------------------------------------------------ criterion 2


def _picture(values: list[int], side: int = 2, channels: int = 1) -> Frame:
    return Frame(width=side, height=len(values) // side // channels, channels=channels,
                 pixels=bytes(values))  # fmt: skip


def test_changed_share() -> None:
    same = _picture([1, 2, 3, 4])
    assert _changed_share(same, _picture([1, 2, 3, 4])) == 0.0
    assert _changed_share(same, _picture([9, 9, 9, 9])) == 1.0
    assert _changed_share(same, _picture([1, 2, 3, 9])) == 0.25
    # One changed channel is one changed pixel.
    colour = _picture([1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3], channels=3)
    one = _picture([1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 0], channels=3)
    assert _changed_share(colour, one) == 0.25
    # Different sizes: wholly; a missing picture: nothing known, nothing changed.
    assert _changed_share(same, _picture([1, 2, 3, 4, 5, 6])) == 1.0
    assert _changed_share(same, None) == 0.0 and _changed_share(None, same) == 0.0


# ------------------------------------------------------------ criterion 4


def test_waiting_alone_presses_nothing_looks_for_nothing_and_leaves_the_start(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    k = lab.connect()
    menu = Menu(lab, monkeypatch, begins=False)
    caplog.set_level(logging.INFO)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    harness = t.harness
    assert harness is not None
    taken = harness.taken
    start = menu.kept[harness.slot]
    assert t.step()
    assert harness.taken == taken and menu.kept[harness.slot] == start
    assert k.player is None
    # A picture after each wait with nothing pressed, and no look at any of them: the
    # one look with nothing pressed is the look at the start.
    assert [p for p in menu.shots if not p] == [()] * len(module.WAY_IN_WAITS)
    assert [screen for screen, p in menu.looks if not p] == ["title"]
    # Pressed from again: Start's screen (wholly changed), then the first two of the
    # rest in the order reached (a pixel or two changed each).
    assert list(dict.fromkeys(p[0] for p in menu.shots if len(p) == 2)) == ["start", "up", "down"]
    assert said(caplog, "pressed each button once") == [
        "It pressed each button once and waited, and again on 3 new screens that led to: "
        "nothing on the screen moved with its buttons. The goes look for it as they play."
    ]
    t.stop()
