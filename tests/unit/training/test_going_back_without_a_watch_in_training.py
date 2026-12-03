"""T-1099: the training service has its goes go back by the life count alone where it
is asked to, and the app, the practice bench and the real-game bench ask."""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.emulator.fake import toy_hopper
from retro_ai_lab.training import service as module
from retro_ai_lab.training.service import KEEPS_PER_GO
from retro_ai_lab.ui.context import AppContext
from tests.real_games import bench
from tests.unit.training import test_going_back_in_training as in_training
from tests.unit.training.test_going_back_in_training import (
    NO_SAVES,
    Lab,
    until_it_looks,
    walking_right,
)
from tests.unit.training.test_going_back_without_a_watch import DIED_AT

lab = in_training.lab  # the services a person trains with (pytest fixture)

SAYS = (
    "All of that takes an AI that is sure which thing on the screen is itself. Until it "
    f"is, it still goes back after a life lost, up to {KEEPS_PER_GO} times a go: it plays "
    "other moves from a little before until the life is kept, which needs only the life "
    "count."
)


@pytest.fixture
def unseen(monkeypatch: pytest.MonkeyPatch) -> None:
    """A game on which pressing the buttons shows the AI nothing of itself."""
    monkeypatch.setattr(module, "find_player_in_game", lambda *args, **kw: None)


def test_an_ai_that_cannot_find_itself_goes_back_for_a_life(
    lab: Lab, unseen: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    assert KEEPS_PER_GO == 30
    t = lab.training(keeps_per_go=KEEPS_PER_GO)
    assert t.keeps_per_go == KEEPS_PER_GO
    game = lab.connect()
    with caplog.at_level(logging.INFO, logger="retro_ai_lab.training"):
        walking_right(t, monkeypatch)
        until_it_looks(t)
    go = t.episode
    assert go is not None and go.watch is None and go.keeps_per_go == KEEPS_PER_GO
    assert (go.ways_sought, go.ways_found, go.times_back) == (1, 1, 1)
    assert game.state.lives == toy_hopper.START_LIVES
    said = [rec.getMessage() for rec in caplog.records]
    assert said.count(SAYS) == 1
    assert sum("kept the life on try" in line for line in said) == 1
    # The tries are made at top speed, and the speed is put back after them.
    assert max(lab.speeds) > 1.0
    t.stop()


def test_a_service_made_without_saying_so_trains_as_before(
    lab: Lab, unseen: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    for kw, connect in (
        ({}, {}),
        ({"keeps_per_go": 0}, {}),
        ({"keeps_per_go": 5, "ways_per_go": 0}, {}),  # going back is switched off
        ({"keeps_per_go": 5}, {"capabilities": NO_SAVES}),  # or the console cannot save
    ):
        t = lab.training(**kw)
        assert t.keeps_per_go == kw.get("keeps_per_go", 0)
        game = lab.connect(**connect)
        with caplog.at_level(logging.INFO, logger="retro_ai_lab.training"):
            walking_right(t, monkeypatch)
            for _ in range(DIED_AT + 5):
                assert t.step()
        go = t.episode
        assert go is not None and go.keeps_per_go == 0 and go.ways_sought == 0
        assert game.state.lives == toy_hopper.START_LIVES - 1
        t.stop()
        lab.connection.disconnect()
    assert not any("needs only the life count" in rec.getMessage() for rec in caplog.records)
    for wrong in (-1, 2.5, True, "3", None):
        with pytest.raises(ConfigurationError, match="keeps_per_go must be a whole number"):
            lab.training(keeps_per_go=wrong)


def test_an_ai_that_knows_itself_searches_as_before(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    from retro_ai_lab.training import episode

    monkeypatch.setattr(episode, "keep_life", lambda *a, **k: pytest.fail("by the count alone"))
    t = lab.training(keeps_per_go=KEEPS_PER_GO)
    game = lab.connect()
    walking_right(t, monkeypatch)
    until_it_looks(t)
    go = t.episode
    assert go is not None and go.watch is not None
    assert (go.ways_sought, go.ways_found, go.times_back) == (1, 1, 1)
    assert game.state.lives == toy_hopper.START_LIVES
    t.stop()


def test_the_app_and_the_benches_ask_for_it(monkeypatch: pytest.MonkeyPatch) -> None:
    assert AppContext().training.keeps_per_go == KEEPS_PER_GO
    from retro_ai_lab.tools import practice_bench

    asked: list[int] = []
    made = module.TrainingService.__init__

    def making(self: module.TrainingService, *args: object, **kw: object) -> None:
        asked.append(kw.get("keeps_per_go", 0))  # type: ignore[arg-type]
        made(self, *args, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(module.TrainingService, "__init__", making)
    practice_bench.run(seed=0, goes=1, max_steps=20, look_ahead=True)  # as the app
    practice_bench.run(seed=0, goes=1, max_steps=20)  # its older measures: without
    assert asked == [KEEPS_PER_GO, 0]
    from tests.real_games.test_bench import StubCore

    bench.run(StubCore, game="stub", minutes=0.05, seed=1, eval_goes=1, eval_steps=20)
    assert asked == [KEEPS_PER_GO, 0, KEEPS_PER_GO]
