"""T-1256: a race leaves the way the AI remembers alone.

A race was run from the goes' own checkpoint, saved anew where the game was. That
moved the start from under the way the AI remembers: the file went, the game's own
save state was written over, and the next session began with no way.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator

import pytest

from retro_ai_lab.learning import QLearningAgent, Settings
from retro_ai_lab.training import service as module
from tests.unit.training import test_way_taken_up_again as again
from tests.unit.training.test_pinned_spot_keeps_the_way import played_on
from tests.unit.training.test_remembered_way_in_training import counting, goes
from tests.unit.training.test_way_taken_up_again import (
    Opener,
    Sitting,
    a_sitting_with_a_way,
    game_of,
)

opened: Iterator[Opener] = again.opened  # the app on folders of its own (pytest fixture)


def race(sitting: Sitting, goes: int = 2) -> None:
    space = sitting.t.space
    assert space is not None
    entrant = QLearningAgent(space, Settings(), seed=1)
    results = sitting.t.compete([("A", entrant)], goes=goes, max_steps=6)
    assert [go.steps for go in results["A"]] == [6] * goes


def test_a_race_after_a_session_leaves_the_way(
    opened: Opener, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    first = opened()
    t = first.t
    counting(t, monkeypatch)
    goes(t, 1)
    t.stop()
    way, game_id = t.remembered, t.game_id
    assert way > 0 and game_id is not None
    written = first.ways.load(game_id)
    own = first.adapter._slots[module.way_slot(game_id)]
    played_on(first.lab, 40)  # raced from somewhere else
    race(first)
    assert t.remembered == way
    assert first.ways.load(game_id) == written
    t.save()  # a brain written after it leaves the file as well
    assert first.ways.load(game_id) == written
    states = first.close()
    assert states[module.way_slot(game_id)] == own

    second = opened(states)
    with caplog.at_level(logging.INFO):
        counting(second.t, monkeypatch)  # Start
    assert second.t.remembered == way and again.TOOK_UP in caplog.text


def test_a_race_before_the_first_start_leaves_the_way_to_it(
    opened: Opener, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    states, spot, way, written = a_sitting_with_a_way(opened, monkeypatch)
    second = opened(states)
    played_on(second.lab, 40)
    race(second)
    assert second.t.game_id is not None
    assert second.ways.load(second.t.game_id) == written
    with caplog.at_level(logging.INFO):
        counting(second.t, monkeypatch)  # Start
    assert second.t.remembered == way and game_of(second).state.x == spot
    assert again.TOOK_UP in caplog.text


def test_the_goes_from_a_pinned_spot_keep_the_way_through_a_race(
    opened: Opener, monkeypatch: pytest.MonkeyPatch
) -> None:
    sitting = opened()
    t = sitting.t
    t.pin_spot()
    counting(t, monkeypatch)
    goes(t, 1)
    t.stop()
    way = t.remembered
    assert way > 0
    race(sitting)
    t.start()
    assert t.remembered == way
    assert t.step()
    assert t.episode is not None and t.episode.remembered == way


def test_every_go_of_a_race_starts_where_the_game_was(
    opened: Opener, monkeypatch: pytest.MonkeyPatch
) -> None:
    sitting = opened()
    counting(sitting.t, monkeypatch)
    goes(sitting.t, 1)
    sitting.t.stop()
    played_on(sitting.lab, 40)
    there = sitting.adapter.game.ram
    slots: list[str] = []
    told: list[int] = []  # how many loads the observation had been told of as a jump
    met: list[bytes] = []
    load = sitting.adapter.load_state

    def loading(slot: str) -> None:
        load(slot)
        slots.append(slot)
        met.append(sitting.adapter.game.ram)

    monkeypatch.setattr(sitting.adapter, "load_state", loading)
    monkeypatch.setattr(sitting.lab.observation, "expect_jump", lambda: told.append(len(slots)))
    race(sitting, goes=3)
    # Before each go, and once at the end.
    assert slots == [module.RACE_SLOT] * 4 and met == [there] * 4
    assert set(told) == {1, 2, 3, 4}  # each jump back is no change of the game's
    assert sitting.adapter.game.ram == there
