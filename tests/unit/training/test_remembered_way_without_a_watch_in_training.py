"""T-1103: in training, an AI that cannot find itself on the screen begins each go
with the best go so far, where its goes go back by the life count."""

from __future__ import annotations

import itertools
import logging

import pytest

from retro_ai_lab.emulator.fake import toy_hopper
from retro_ai_lab.training import service as module
from retro_ai_lab.training.service import KEEPS_PER_GO
from tests.unit.training import test_going_back_in_training as in_training
from tests.unit.training.test_going_back_in_training import Lab
from tests.unit.training.test_remembered_way_in_training import REMEMBERS, counting, goes

lab = in_training.lab  # the services a person trains with (pytest fixture)


@pytest.fixture
def unseen(monkeypatch: pytest.MonkeyPatch) -> None:
    """A game on which pressing the buttons shows the AI nothing of itself."""
    monkeypatch.setattr(module, "find_player_in_game", lambda *args, **kw: None)


def test_the_next_go_of_an_ai_that_cannot_find_itself_begins_with_the_way(
    lab: Lab, unseen: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    t = lab.training(keeps_per_go=KEEPS_PER_GO, way_seconds=None)
    game = lab.connect()
    with caplog.at_level(logging.INFO, logger="retro_ai_lab.training"):
        asked = counting(t, monkeypatch)
        assert t.remembered == 0
        goes(t, 1)  # it walks into the first gap, and goes back for its lives by the count
    first = t.history[-1].result
    assert first.remembered == 0 and first.ways_found >= 1
    way = t.remembered
    assert 0 < way < first.steps
    assert [rec.getMessage() for rec in caplog.records].count(REMEMBERS) == 1
    # The second go plays the way before the learner is asked for anything.
    asked.clear()
    assert t.step()
    go = t.episode
    assert go is not None and go.watch is None and go.keeps_per_go == KEEPS_PER_GO
    assert go.remembered == way and go.route is not None and len(go.route.moves) == way
    for _ in range(way - 1):
        assert t.step() and t.episode is go
    assert asked == []
    # With every life and no search: what the first go had to go back for is behind it.
    assert game.state.lives == toy_hopper.START_LIVES
    assert (go.ways_sought, go.times_back) == (0, 0)
    assert t.step() and asked == [1]  # from here on it is the learner's go again
    goes(t, 1)
    second = t.history[-1].result
    assert second.remembered == way and second.steps > way
    t.stop()


def test_every_go_after_the_first_begins_from_memory_and_what_is_remembered_grows(
    lab: Lab, unseen: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Six goes of the same learner (it only walks right), with the way and without.
    No search is held to the clock here, so the goes are the same on any machine."""
    caplog.set_level(logging.INFO, logger="retro_ai_lab.training")
    began: dict[bool, list[int]] = {}
    for remember in (True, False):
        t = lab.training(
            keeps_per_go=KEEPS_PER_GO, remember=remember, max_steps=400, way_seconds=None
        )
        lab.connect()
        counting(t, monkeypatch)
        goes(t, 6)
        began[remember] = [record.result.remembered for record in t.history]
        assert t.remembered >= began[remember][-1]
        t.stop()
        lab.connection.disconnect()
    assert began[False] == [0] * 6
    with_it = began[True]
    assert with_it[0] == 0 and all(steps > 0 for steps in with_it[1:])
    # A later go left more remembered than the first, and none left less than it began
    # with, but where what paid for the end of the way is gone from the rewards: then the
    # way is cut to where it is still paid, and the log says from what to what.
    assert with_it[-1] > with_it[1]
    said = [r.getMessage() for r in caplog.records if "Gone from the rewards" in r.getMessage()]
    for before, after in itertools.pairwise(with_it):
        cut = f"the AI remembers {after} steps of it instead of {before},"
        assert after >= before or any(cut in line for line in said)


def test_a_service_not_asked_to_go_back_by_the_count_remembers_nothing_there(
    lab: Lab, unseen: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = lab.training()  # as before T-1099: such a go does not go back at all
    lab.connect()
    counting(t, monkeypatch)
    goes(t, 2)
    assert [record.result.remembered for record in t.history] == [0, 0]
    assert t.remembered == 0
    go = t.episode
    assert go is None or go.keeps_per_go == 0
    t.stop()
