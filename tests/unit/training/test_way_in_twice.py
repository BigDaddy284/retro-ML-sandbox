"""T-1140: a second press on the screen the first one leads to.

On Boss's PC (10 Dec, T-1139's build) Batman's goes started on a black screen before
the title. A probe from there showed: A, B or Start bring the title on sooner, any
other button nothing, and the title comes on by itself after a while; no single press
reaches the game at any wait. Start pressed on the title begins the game. T-1139's
presses found nothing, and random play in go 2 found the way. Now, where no single
press leads into play, the AI presses each button again from each new screen a first
press led to, and a screen it has looked at already is not looked at again.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, replace

import pytest

import retro_ai_lab.training.service as module
from retro_ai_lab.core.types import Button, Frame
from retro_ai_lab.training import Mode
from retro_ai_lab.understanding.knowledge import Confidence
from retro_ai_lab.understanding.player import PlayerFinding
from tests.unit.training import test_service as service_tests
from tests.unit.training.test_service import Lab

lab = service_tests.lab  # the practice game behind the real services (pytest fixture)

GO = 50  # steps in a go, as the fixture has it
FRAMES = 4  # frames a step, as the fixture has it
BATMAN = PlayerFinding(
    None, (100, 160), frozenset({"a", "b", "down", "left", "right", "up"}), 6, Confidence.HIGH
)


@dataclass
class Shown:
    """Where the made-up title is: steps since the start, when the title comes on, and
    when the stage does (None: not yet asked for)."""

    elapsed: int = 0
    title_at: int = 120
    stage_at: int | None = None
    screen_override: str | None = None  # a screen fixed by the test, if any

    def screen(self) -> str:
        if self.screen_override is not None:
            return self.screen_override
        if self.stage_at is not None and self.elapsed >= self.stage_at:
            return "stage"
        if self.elapsed >= self.title_at:
            return "title"
        return "black"


class Title:
    """A title like Batman's as the probe saw it, over the practice game: what the
    screen shows follows the presses since the last load, the screen's picture says
    which, and the AI finds itself on the stage only.

    ``hurry``: the buttons that bring the title on sooner, from the black screen.
    ``begins``: the button that begins the game on the title (None: nothing does);
    ``from_black``: it begins the game from the black screen too."""

    def __init__(
        self,
        lab: Lab,
        monkeypatch: pytest.MonkeyPatch,
        *,
        hurry: frozenset[str] = frozenset({"a", "b", "start"}),
        begins: str | None = "start",
        from_black: bool = False,
        screens: dict[tuple[str, ...], str] | None = None,
    ) -> None:
        self.lab = lab
        self.hurry, self.begins, self.from_black = hurry, begins, from_black
        self.screens = screens  # a screen for each list of presses, where given
        self.now = Shown()
        self.presses: list[str] = []  # buttons pressed alone since the last load
        self.kept: dict[str, tuple[Shown, list[str]]] = {}
        self.looks: list[tuple[str, tuple[str, ...]]] = []  # (screen, presses) at each look
        self.shots: list[tuple[str, ...]] = []  # the presses before each picture after a wait
        adapter = lab.adapter()
        load, save, step = adapter.load_state, adapter.save_state, adapter.step

        def saving(slot: str) -> None:
            save(slot)
            self.kept[slot] = (replace(self.now), list(self.presses))

        def loading(slot: str) -> None:
            load(slot)
            shown, presses = self.kept.get(slot, (Shown(), []))
            self.now, self.presses = replace(shown), list(presses)

        def stepping(frames: int = 1, *, pressed: Iterable[Button] | None = None, **kw: object):  # type: ignore[no-untyped-def]
            held = tuple(b.name for b in pressed) if pressed is not None else ()
            if len(held) == 1:
                self.press(held[0])
            self.now.elapsed += max(1, frames // FRAMES)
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
        now = self.now
        self.presses.append(name)
        if self.screens is not None:
            now.screen_override = self.screens.get(tuple(self.presses), "black")
            return
        screen = now.screen()
        if screen == "black" and name in self.hurry:
            now.title_at = min(now.title_at, now.elapsed + 30)
        ready = screen == "title" or (screen == "black" and self.from_black)
        if name == self.begins and now.stage_at is None and ready:
            now.stage_at = now.elapsed + 60

    def picture(self) -> Frame:
        shown = self.now.screen().encode()
        return Frame(width=len(shown), height=1, channels=1, pixels=shown)

    def look(self, *_a: object, **_kw: object) -> PlayerFinding | None:
        screen = self.now.screen()
        self.looks.append((screen, tuple(self.presses)))
        return BATMAN if screen == "stage" else None


def play_goes(lab: Lab, goes: int) -> None:
    t = lab.training
    for _ in range(goes * GO * 2):
        if len(lab.finished) >= goes:
            return
        t.step()
    raise AssertionError("the goes did not end")


def said(caplog: pytest.LogCaptureFixture, part: str) -> list[str]:
    return [r.getMessage() for r in caplog.records if part in r.getMessage()]


# ------------------------------------------------------------ criteria 1 and 2


def test_a_press_on_the_title_after_one_that_brings_it_on_starts_the_goes_in_play(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    k = lab.connect()
    title = Title(lab, monkeypatch)
    caplog.set_level(logging.INFO)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    harness = t.harness
    assert harness is not None
    taken = harness.taken
    assert t.step()  # the first go begins, in play
    assert harness.taken == taken + 1
    assert title.kept[harness.slot][0].screen() == "stage"
    assert k.player == BATMAN
    # The first press to reach a new screen was up (the title came on by itself);
    # Start on the title, and 120 steps, began the game.
    assert said(caplog, "pressed each button once") == [
        "It pressed each button once and waited: after pressing up and 120 steps, then "
        f"start and 120 steps of waiting it found itself. {BATMAN.describe()} The goes "
        "start there from now on, where it plays."
    ]
    # Each screen was looked at once: the start (black), the title, the stage.
    assert [screen for screen, _ in title.looks] == ["black", "title", "stage"]
    assert title.looks[-1][1] == ("up", "start")
    # The goes do not look for the AI as they play: it is found.
    play_goes(lab, 2)
    assert len(title.looks) == 3
    t.stop()


# ------------------------------------------------------------ criterion 3


def test_a_first_press_that_leads_into_play_needs_no_second(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    k = lab.connect()
    title = Title(lab, monkeypatch, from_black=True)
    caplog.set_level(logging.INFO)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    assert t.step()
    assert k.player == BATMAN
    assert all(len(presses) <= 1 for _, presses in title.looks)
    assert said(caplog, "after pressing start and 120 steps of waiting it found itself")
    t.stop()


# ------------------------------------------------------------ criterion 4


def test_where_two_presses_lead_nowhere_the_start_stays_and_the_goes_look(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    k = lab.connect()
    title = Title(lab, monkeypatch, begins=None)
    caplog.set_level(logging.INFO)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    harness = t.harness
    assert harness is not None
    taken = harness.taken
    start = title.kept[harness.slot]
    assert t.step()
    assert harness.taken == taken
    assert title.kept[harness.slot] == start
    assert k.player is None
    assert [screen for screen, _ in title.looks] == ["black", "title"]
    assert said(caplog, "pressed each button once") == [
        "It pressed each button once and waited, and again on 1 new screen that led to: "
        "nothing on the screen moved with its buttons. The goes look for it as they play."
    ]
    play_goes(lab, 1)
    assert len(title.looks) > 2  # the go looked for it as it played (T-1124)
    t.stop()


def test_at_most_three_new_screens_are_pressed_from_again(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab.connect()
    # Each button pressed first leads to a screen of its own; nothing leads into play.
    screens: dict[tuple[str, ...], str] = {
        (b,): f"menu {b}" for b in ("up", "down", "left", "right", "a", "b", "start")
    }
    title = Title(lab, monkeypatch, screens=screens)
    t = lab.training
    t.start(Mode.INDEPENDENT)
    assert t.step()
    # Each button's own screen was looked at once (the same after each wait).
    assert sorted(p for screen, p in title.looks if screen != "black") == sorted(
        (b,) for b in ("up", "down", "left", "right", "a", "b", "start")
    )
    # Pressed from again: the first three new screens, in the pad's order, each with
    # every button at every wait; after a second press the screen is black, seen already.
    leads = [p[0] for p in title.shots if len(p) == 2]
    assert sorted(set(leads)) == ["down", "left", "up"]
    assert len(leads) == 3 * 7 * len(module.WAY_IN_WAITS)
    assert all(screen != "black" or not p for screen, p in title.looks)
    t.stop()
