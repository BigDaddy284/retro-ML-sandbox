"""T-1180: one go in five is the AI's own, and the log says how such goes do.

T-1179 can play a go by the brain alone, with nothing remembered and no going back.
In the app every fifth go where the AI could go back is such a go, and after each the
log says how its own goes are doing, so how well it plays by itself can be seen apart
from what the way it remembers scores.
"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

import pytest

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.training import EpisodeRunner, TrainingService
from retro_ai_lab.training.curve import OWN_WINDOW, describe_own
from retro_ai_lab.training.episode import EpisodeResult
from retro_ai_lab.training.records import EpisodeRecord, Mode
from retro_ai_lab.training.service import OWN_EVERY
from tests.unit.training import test_going_back_in_training as in_training
from tests.unit.training.test_going_back_in_training import NO_SAVES, Lab, walking_right
from tests.unit.training.test_remembered_way_in_training import goes

lab = in_training.lab  # the practice game behind the real services (pytest fixture)

SERVICE = "retro_ai_lab.training.service"
HEAD = "On its own, with nothing remembered and no going back, the AI's "


def owned(t: TrainingService) -> list[bool]:
    return [record.result.own for record in t.history]


def test_the_app_s_share() -> None:
    assert (OWN_EVERY, OWN_WINDOW) == (5, 5)


def test_every_fifth_go_is_its_own(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    t = lab.training(own_every=OWN_EVERY)
    lab.connect()
    walking_right(t, monkeypatch)
    nexts = []
    for _ in range(10):
        nexts.append(t.next_go_own)
        goes(t, 1)
    assert owned(t) == nexts == [False] * 4 + [True] + [False] * 4 + [True]
    t.stop()


def test_none_unless_asked_for(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    t = lab.training()
    lab.connect()
    walking_right(t, monkeypatch)
    goes(t, 6)
    assert owned(t) == [False] * 6 and not t.next_go_own
    t.stop()


@pytest.mark.parametrize("where", ["no save states", "going back off"])
def test_none_where_it_cannot_go_back(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    if where == "no save states":
        t = lab.training(own_every=2)
        lab.connect(capabilities=NO_SAVES)
    else:
        t = lab.training(own_every=2, ways_per_go=0)
        lab.connect()
    walking_right(t, monkeypatch)
    goes(t, 4)
    assert owned(t) == [False] * 4 and not t.next_go_own
    t.stop()


def test_own_goes_leave_the_way_alone(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    t = lab.training(own_every=OWN_EVERY)
    lab.connect()
    walking_right(t, monkeypatch)
    goes(t, 4)
    way = t.remembered
    assert way > 0 and t.next_go_own
    goes(t, 1)
    last = t.history[-1].result
    assert last.own and last.remembered == 0 and last.ways_sought == 0
    assert t.remembered == way
    goes(t, 1)
    assert t.history[-1].result.remembered == way  # the next go plays it again
    t.stop()


def test_own_goes_do_not_count_towards_a_start_that_loses_a_life_by_itself(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = lab.training(own_every=OWN_EVERY)
    lab.connect()
    walking_right(t, monkeypatch)
    finish = EpisodeRunner.finish

    def early(self: EpisodeRunner, **kw: object) -> EpisodeResult:
        result = finish(self, **kw)  # type: ignore[arg-type]
        return dataclasses.replace(result, setbacks=1, first_setback_step=3)

    monkeypatch.setattr(EpisodeRunner, "finish", early)
    note = TrainingService._note_doomed_start
    counted: list[tuple[bool, list[int]]] = []

    def noting(self: TrainingService, result: EpisodeResult) -> None:
        note(self, result)
        counted.append((result.own, list(self._early_losses)))

    monkeypatch.setattr(TrainingService, "_note_doomed_start", noting)
    goes(t, 6)
    assert [own for own, _ in counted] == [False] * 4 + [True, False]
    # After go 4 one early loss is counted; go 5, its own, leaves the count as it was.
    assert counted[3][1] == counted[4][1] == [3]
    assert counted[5][1] == [3, 3]
    t.stop()


def test_the_log_says_it_played_on_its_own(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    t = lab.training(own_every=OWN_EVERY)
    lab.connect()
    walking_right(t, monkeypatch)
    with caplog.at_level(logging.INFO, logger=SERVICE):
        goes(t, 5)
    lines = [rec.getMessage() for rec in caplog.records if rec.name == SERVICE]
    ended = [line for line in lines if line.startswith("Go ")]
    assert [", played on its own" in line for line in ended] == [False] * 4 + [True]
    after = lines[lines.index(ended[-1]) + 1 :]
    own = [line for line in after if line.startswith(HEAD)]
    assert own == [describe_own(t.history)] and own[0].startswith(HEAD + "first 1 go:")
    assert not [line for line in lines[: lines.index(ended[-1])] if line.startswith(HEAD)]
    t.stop()


@pytest.mark.parametrize("bad", [1, -1, 2.5, True, "5"])
def test_bad_shares_are_refused(lab: Lab, bad: object) -> None:
    with pytest.raises(ConfigurationError, match="own_every"):
        lab.training(own_every=bad)


def test_the_app_plays_one_go_in_five_on_its_own(tmp_path: Path) -> None:
    from retro_ai_lab.ui.context import AppContext

    context = AppContext(data_dir=tmp_path)
    try:
        assert context.training.own_every == OWN_EVERY
    finally:
        context.connection.disconnect()


# ------------------------------------------------------------------ describe_own


def record(number: int, steps: int, lives: int, paid: float, own: bool = True) -> EpisodeRecord:
    result = EpisodeResult(steps, steps * 4, paid, "game_over", steps, setbacks=lives, own=own)
    return EpisodeRecord(number, Mode.INDEPENDENT, result, number * 1000)


def test_describe_own_says_nothing_before_an_own_go() -> None:
    assert describe_own([]) == ""
    assert describe_own([record(1, 100, 1, 5.0, own=False)]) == ""


def test_describe_own_averages_the_first_ones() -> None:
    goes_ = [
        record(1, 999, 0, 99.0, own=False),
        record(2, 100, 1, 10.0),
        record(3, 200, 2, 20.0),
        record(4, 999, 9, -99.0, own=False),
        record(5, 300, 3, 30.0),
    ]
    assert describe_own(goes_) == (
        HEAD + "first 3 goes: 200 steps, 2.0 lives lost and 20.0 paid a go on average."
    )
    assert describe_own(goes_[:2]) == (
        HEAD + "first 1 go: 100 steps, 1.0 lives lost and 10.0 paid a go on average."
    )


def test_describe_own_sets_the_last_five_against_the_five_before() -> None:
    goes_ = []
    for n in range(1, 11):
        goes_.append(record(2 * n - 1, 50, 5, -1.0, own=False))
        goes_.append(record(2 * n, 100 * n, 11 - n, 2.0 * n))
    # Own goes 1-5: 100..500 steps (300), 10..6 lives (8.0), 2..10 paid (6.0);
    # own goes 6-10: 600..1000 steps (800), 5..1 lives (3.0), 12..20 paid (16.0).
    assert describe_own(goes_) == (
        HEAD + "last 5 goes: 800 steps, 3.0 lives lost and 16.0 paid a go on average "
        "(the 5 before: 300 steps, 8.0 lives, 6.0 paid)."
    )
    assert describe_own(goes_, window=2) == (
        HEAD + "last 2 goes: 950 steps, 1.5 lives lost and 19.0 paid a go on average "
        "(the 2 before: 750 steps, 3.5 lives, 15.0 paid)."
    )
    with pytest.raises(ConfigurationError):
        describe_own(goes_, window=0)
