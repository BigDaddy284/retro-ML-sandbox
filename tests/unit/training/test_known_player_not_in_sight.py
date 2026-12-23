"""T-1208: a known player that is not in sight at the goes' start is looked for.

On Boss's PC (22 Dec) a game played before was started on a menu. Its saved knowledge
said what the player looks like, so the AI did not look for itself, and never noticed
it was not on the screen: go after go moved the menu's cursor. Now it checks that it is
in sight where the goes start, and where it is not, looks for where play begins as it
does in a new game (T-1124, T-1139).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

import retro_ai_lab.training.service as module
from retro_ai_lab.core import EmulatorError
from retro_ai_lab.core.types import Frame
from retro_ai_lab.observation.signature import ColourSignature
from retro_ai_lab.training import Mode
from retro_ai_lab.understanding.knowledge import Confidence
from retro_ai_lab.understanding.player import PlayerFinding
from tests.unit.training import test_service as service_tests
from tests.unit.training.test_service import Lab
from tests.unit.training.test_way_in import CURSOR, PLAYER, Pad, play_goes, said, start_after

lab = service_tests.lab  # the practice game behind the real services (pytest fixture)

RED = 0xE40058
SIGN = ColourSignature(((RED, 20),), 5, 4)
KNOWN = PlayerFinding(None, (30, 45), frozenset({"a", "b", "left"}), 6, Confidence.HIGH, SIGN)
WHY = "is not on the screen where the goes start"


def picture(*, player: bool) -> Frame:
    px = np.zeros((40, 60, 3), dtype=np.uint8)
    if player:
        px[10:14, 20:25] = (0xE4, 0x00, 0x58)
    return Frame(60, 40, 3, px.tobytes())


def shows(lab: Lab, monkeypatch: pytest.MonkeyPatch, seen: Callable[[int], bool]) -> list[int]:
    """The screen shows the player where ``seen`` says so, by the steps run with nothing
    held since the game was last loaded. Returns the steps at each picture looked at."""
    adapter = lab.adapter()
    load, step = adapter.load_state, adapter.step
    run = {"steps": 0}
    looked: list[int] = []

    def loading(slot: str) -> None:
        load(slot)
        run["steps"] = 0

    def stepping(frames: int = 1, **kw: object):  # type: ignore[no-untyped-def]
        result = step(frames, **kw)  # type: ignore[arg-type]
        run["steps"] += frames // 4
        if not kw.get("screenshot"):
            return result
        looked.append(run["steps"])
        return replace(result, frame=picture(player=seen(run["steps"])))

    monkeypatch.setattr(adapter, "load_state", loading)
    monkeypatch.setattr(adapter, "step", stepping)
    return looked


def begin(lab: Lab) -> tuple[int, int]:
    """Start and play a step: how often the start was saved, before and after."""
    t = lab.training
    t.start(Mode.INDEPENDENT)
    assert t.harness is not None
    taken = t.harness.taken
    assert t.step()
    return taken, t.harness.taken


@pytest.mark.parametrize("first", [1, 4 * module.IN_SIGHT_LOOKS])
def test_in_sight_at_the_start_nothing_is_looked_for(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, first: int
) -> None:
    k = lab.connect()
    k.player = KNOWN
    looked = shows(lab, monkeypatch, lambda steps: steps >= first)
    calls: list[int] = []
    monkeypatch.setattr(module, "find_player_in_game", lambda *a, **kw: calls.append(1))
    before, after = begin(lab)
    assert calls == [] and before == after and k.player == KNOWN
    # It stops at the first look it is in sight at, 4 steps apart.
    assert looked[: 1 if first == 1 else module.IN_SIGHT_LOOKS] == (
        [4] if first == 1 else [4 * n for n in range(1, module.IN_SIGHT_LOOKS + 1)]
    )
    lab.training.stop()


def test_not_in_sight_a_press_leads_into_play(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    k = lab.connect()
    k.player = KNOWN
    pad = Pad(lab, monkeypatch, start_after("start", 100, PLAYER))
    monkeypatch.setattr(module.TrainingService, "_in_sight", lambda self, h, p: False)
    caplog.set_level(logging.INFO)
    before, after = begin(lab)
    assert after == before + 1
    adapter, harness = lab.adapter(), lab.training.harness
    assert harness is not None
    assert adapter._slots[harness.slot] == pad.seen[("start", 120)]
    assert len(said(caplog, WHY)) == 1
    assert k.player == KNOWN  # what was found has no colours: what it knew is better
    lab.training.stop()


def test_not_in_sight_and_no_way_in_the_goes_look_as_they_play(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    k = lab.connect()
    k.player = KNOWN
    steps: list[int | None] = []

    def look(*_a: object, **_kw: object) -> PlayerFinding | None:
        runner = lab.training.episode
        steps.append(None if runner is None else runner.steps)
        return PLAYER if steps[-1] == 40 else None

    monkeypatch.setattr(module, "find_player_in_game", look)
    monkeypatch.setattr(module.TrainingService, "_in_sight", lambda self, h, p: False)
    monkeypatch.setattr(module.TrainingService, "_way_in", lambda self, harness: False)
    before, _ = begin(lab)
    play_goes(lab, 2)
    assert steps == [None, 20, 40]
    assert lab.training.harness is not None and lab.training.harness.taken == before + 1
    assert k.player == KNOWN
    lab.training.stop()


@pytest.mark.parametrize("found", [CURSOR, replace(CURSOR, colours=SIGN)])
def test_a_menus_cursor_is_not_play(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, found: PlayerFinding
) -> None:
    k = lab.connect()
    k.player = KNOWN
    asked: list[int] = []
    monkeypatch.setattr(module, "find_player_in_game", lambda *a, **kw: found)
    monkeypatch.setattr(module.TrainingService, "_in_sight", lambda self, h, p: False)
    monkeypatch.setattr(
        module.TrainingService, "_way_in", lambda self, harness: bool(asked.append(1))
    )
    begin(lab)
    assert asked == [1]  # the presses are tried
    assert k.player == KNOWN
    lab.training.stop()


def test_a_fairly_sure_finding_with_colours_replaces_what_it_knew(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    k = lab.connect()
    k.player = KNOWN
    better = replace(PLAYER, colours=ColourSignature(((0x00FF00, 30),), 6, 6))
    Pad(lab, monkeypatch, start_after("start", 20, better))
    monkeypatch.setattr(module.TrainingService, "_in_sight", lambda self, h, p: False)
    begin(lab)
    assert k.player == better
    lab.training.stop()


def test_a_pinned_spot_is_not_looked_past(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    k = lab.connect()
    k.player = KNOWN
    pad = Pad(lab, monkeypatch, start_after("start", 20, PLAYER))
    monkeypatch.setattr(module.TrainingService, "_in_sight", lambda self, h, p: False)
    lab.training.pin_spot()
    before, after = begin(lab)
    assert pad.asked == [] and before == after and k.player == KNOWN
    lab.training.stop()


@pytest.mark.parametrize("trouble", ["no picture", "link"])
def test_where_it_cannot_tell_all_is_left_as_it_was(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, trouble: str
) -> None:
    lab.connect()
    t = lab.training
    begin(lab)
    harness = t.harness
    assert harness is not None

    def press(*_a: object) -> Frame | None:
        if trouble == "link":
            raise EmulatorError("the link stumbled")
        return None

    monkeypatch.setattr(t, "_press_and_wait", press)
    assert t._in_sight(harness, KNOWN) is True
    t.stop()
