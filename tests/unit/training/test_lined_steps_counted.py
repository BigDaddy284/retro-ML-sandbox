"""T-1222: a go counts its own steps with an enemy on a firing line.

T-1199 counts the own steps that were aimed along a line with an enemy on it. Most
steps have nothing on any line, so that count beside all the own steps says little
about the aim. A go now also counts the steps that had something to aim at, aimed or
not: the aimed ones of those is how often the AI aims at what it could hit, and that
share rising as the goes pass is the AI learning to aim. The go's line in the log
says both.
"""

from __future__ import annotations

import dataclasses
import logging

import pytest

from retro_ai_lab.learning import State
from retro_ai_lab.training import EpisodeResult, EpisodeRunner
from tests.unit.training import test_episode as episode
from tests.unit.training import test_going_back as going_back
from tests.unit.training import test_going_back_in_training as in_training
from tests.unit.training.test_aimed_kills_counted import scripted, seated
from tests.unit.training.test_going_back_in_training import walking_right
from tests.unit.training.test_own_go import with_a_way
from tests.unit.training.test_remembered_way_in_training import goes

lab = episode.lab  # the toy racer behind the real services (pytest fixture)
practice = going_back.lab  # the practice game, for a way remembered
app = in_training.lab  # the practice game behind the training service

SERVICE = "retro_ai_lab.training.service"


def test_a_go_counts_its_steps_with_an_enemy_on_a_line(
    lab: episode.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab.connection.connect("fake", seed=3)
    episode.teach(lab)
    r = episode.runner(lab, frames_per_step=4, max_steps=40)
    seats = {
        2: (3, 2),  # an enemy on a line, the last shot went along it
        4: (1, 1),  # an enemy on a line, the last shot went another way
        5: (8, 0),  # an enemy on a line, no shot known
        7: (0, 2),  # nothing on a line, whatever the aim says
        9: (2, 2),
    }
    read = scripted(r, monkeypatch, seats, {})
    r.begin()
    for _ in range(12):
        assert r.step()
    assert read[0] == r.steps + 1  # every step acted on the state scripted for it
    result = r.finish()
    assert result.own_steps == 12
    assert result.lined_steps == 4  # steps 2, 4, 5 and 9
    assert result.aimed_steps == 2  # steps 2 and 9, as before


def test_a_go_with_nothing_on_a_line_counts_none(
    lab: episode.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab.connection.connect("fake", seed=3)
    episode.teach(lab)
    r = episode.runner(lab, frames_per_step=4, max_steps=40)
    scripted(r, monkeypatch, {}, {n: 1 for n in range(1, 7)})  # it scores all the same
    r.begin()
    for _ in range(6):
        assert r.step()
    result = r.finish()
    assert (result.own_steps, result.lined_steps, result.aimed_steps) == (6, 0, 0)
    assert result.describe_aim() == ""


def test_the_way_s_steps_are_not_counted(
    practice: going_back.Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    r, _, _ = with_a_way(practice)
    r.begin(own=True, handover=5)  # the way's first 5 steps, then the brain's
    read = [0]

    def encode(_snapshot: object) -> State:
        read[0] += 1
        return seated(read[0], 2, 1)  # every state has an enemy on a line, not aimed at

    monkeypatch.setattr(r._encoder, "encode", encode)
    for _ in range(8):
        assert r.step()
    result = r.finish()
    assert result.handover == 5 and result.own_steps == 3
    assert (result.lined_steps, result.aimed_steps) == (3, 0)


def test_the_count_starts_afresh_each_go(lab: episode.Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    lab.connection.connect("fake", seed=3)
    episode.teach(lab)
    r = episode.runner(lab, frames_per_step=4, max_steps=40)
    read = scripted(r, monkeypatch, {1: (1, 1), 2: (1, 2)}, {})
    r.begin()
    for _ in range(3):
        assert r.step()
    first = r.finish()
    assert (first.own_steps, first.lined_steps, first.aimed_steps) == (3, 2, 1)
    read[0] = 100  # the next go is seated with nothing on a line
    r.begin()
    for _ in range(3):
        assert r.step()
    second = r.finish()
    assert (second.own_steps, second.lined_steps, second.aimed_steps) == (3, 0, 0)


def test_the_count_is_kept_with_the_go_s_record() -> None:
    result = EpisodeResult(
        30, 120, 0.0, "max_steps", 9, own_steps=30, lined_steps=9, aimed_steps=4, scored=6
    )
    d = result.to_dict()
    assert (d["own_steps"], d["lined_steps"], d["aimed_steps"]) == (30, 9, 4)
    back = EpisodeResult.from_dict(d)
    assert back == result and back.lined_steps == 9
    # A go saved before this task counted its aimed steps and not these: nothing is
    # known of them, and nothing is said.
    del d["lined_steps"]
    old = EpisodeResult.from_dict(d)
    assert (old.lined_steps, old.aimed_steps) == (0, 4)
    assert old.describe_aim() == ""


def result(own: int, lined: int, aimed: int) -> EpisodeResult:
    return EpisodeResult(
        own, 4 * own, 0.0, "max_steps", 9, own_steps=own, lined_steps=lined, aimed_steps=aimed
    )


def test_the_words_for_how_a_go_aimed() -> None:
    assert result(600, 480, 114).describe_aim() == (
        ", had an enemy on a firing line on 480 of 600 own steps (aiming along it on 114)"
    )
    assert result(600, 480, 0).describe_aim() == (
        ", had an enemy on a firing line on 480 of 600 own steps (aiming along it on none)"
    )
    assert result(7, 1, 1).describe_aim() == (
        ", had an enemy on a firing line on 1 of 7 own steps (aiming along it on 1)"
    )
    assert result(600, 0, 0).describe_aim() == ""


def test_the_log_says_how_a_go_aimed(
    app: in_training.Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    t = app.training()
    app.connect()
    walking_right(t, monkeypatch)
    with caplog.at_level(logging.INFO, logger=SERVICE):
        goes(t, 1)  # the practice game fires nothing: no step has an enemy on a line
        finish = EpisodeRunner.finish

        def aimed(self: EpisodeRunner, **kw: object) -> EpisodeResult:
            made = finish(self, **kw)  # type: ignore[arg-type]
            return dataclasses.replace(made, own_steps=20, lined_steps=8, aimed_steps=3)

        monkeypatch.setattr(EpisodeRunner, "finish", aimed)
        goes(t, 1)
    t.stop()
    lines = [rec.getMessage() for rec in caplog.records if rec.name == SERVICE]
    first, second = (line for line in lines if line.startswith(("Go 1 ended", "Go 2 ended")))
    assert "firing line" not in first
    said = ", had an enemy on a firing line on 8 of 20 own steps (aiming along it on 3)"
    assert second.count(said) == 1
