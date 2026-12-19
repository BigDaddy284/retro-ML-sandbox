"""T-1185: where the way has stopped getting better, the AI plays most goes itself.

On the baseline of 19 Dec the way that had stopped getting better was replayed for
the same result, and the AI's own goes did as well or better. Once the way is stale
(T-1184), of every five goes one stays route-led (the way can still grow), one is
the AI's own from the start (the stage 1 figure), and three are handed over to it
at a step drawn along the way (T-1183).
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.training import TrainingService
from retro_ai_lab.training.curve import describe_handover
from retro_ai_lab.training.route import Route
from retro_ai_lab.training.service import OWN_EVERY
from tests.unit.training import test_going_back_in_training as in_training
from tests.unit.training.test_going_back_in_training import Lab, walking_right
from tests.unit.training.test_own_goes_in_training import record
from tests.unit.training.test_remembered_way_in_training import goes

lab = in_training.lab  # the practice game behind the real services (pytest fixture)

SERVICE = "retro_ai_lab.training.service"
STALE = (
    "The way the AI remembers has not got better in its last 3 goes, so from now on it "
    "plays most goes itself: it plays the way up to a point picked at random and carries "
    "on from there on its own, with no going back."
)
FRESH = (
    "The way the AI remembers got better again, so it goes back to beginning most goes "
    "with all of it."
)


def stale_from(monkeypatch: pytest.MonkeyPatch, t: TrainingService, go: int) -> None:
    """The way counts as stale once ``go`` goes are over."""
    monkeypatch.setattr(Route, "stale", property(lambda self: t.episodes >= go))


def kinds(t: TrainingService, count: int) -> list[str]:
    out = []
    for _ in range(count):
        out.append(t.next_go_kind)
        goes(t, 1)
    return out


def test_where_the_way_is_stale_most_goes_are_handed_over(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = lab.training(own_every=OWN_EVERY)
    lab.connect()
    walking_right(t, monkeypatch)
    stale_from(monkeypatch, t, 5)
    seen = kinds(t, 10)
    assert seen == ["route"] * 4 + ["own"] + ["route"] + ["handover"] * 3 + ["own"]
    records = [r.result for r in t.history]
    assert [r.own for r in records] == [k != "route" for k in seen]
    way = t.remembered
    handed = [r.handover for r, k in zip(records, seen, strict=True) if k == "handover"]
    assert len(handed) == 3 and all(1 <= h <= way - 1 for h in handed)
    assert all(r.handover == 0 for r, k in zip(records, seen, strict=True) if k == "own")
    assert t.remembered == way  # the way as it was
    t.stop()


class _Ends:
    """Dice that throw the low end of the range asked for, then the high end, in turn."""

    def __init__(self) -> None:
        self.asked: list[tuple[int, int]] = []

    def randint(self, a: int, b: int) -> int:
        self.asked.append((a, b))
        return a if len(self.asked) % 2 else b


def test_a_go_is_handed_over_neither_at_the_start_nor_at_the_way_s_end(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = lab.training(own_every=OWN_EVERY)
    lab.connect()
    walking_right(t, monkeypatch)
    stale_from(monkeypatch, t, 5)
    dice = _Ends()
    monkeypatch.setattr(t, "_handover_dice", dice)
    goes(t, 8)
    way = t.remembered
    assert [r.result.handover for r in t.history[6:8]] == [1, way - 1]
    assert dice.asked == [(1, way - 1), (1, way - 1)]
    t.stop()


def test_a_way_too_short_to_hand_over_on_is_played(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = lab.training(own_every=OWN_EVERY)
    lab.connect()
    walking_right(t, monkeypatch)
    stale_from(monkeypatch, t, 0)
    monkeypatch.setattr(Route, "moves", property(lambda self: (0,)))
    assert t.next_go_kind == "route"
    t.stop()


def test_the_same_seed_hands_over_at_the_same_steps(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    drawn = []
    for _ in range(2):
        t = lab.training(own_every=OWN_EVERY)  # the lab seeds every service the same
        lab.connect()
        walking_right(t, monkeypatch)
        stale_from(monkeypatch, t, 5)
        goes(t, 9)
        drawn.append([r.result.handover for r in t.history])
        t.stop()
        lab.connection.disconnect()
    assert drawn[0] == drawn[1] and any(drawn[0])


def test_the_log_says_when_the_balance_changes(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    t = lab.training(own_every=OWN_EVERY)
    lab.connect()
    walking_right(t, monkeypatch)
    monkeypatch.setattr(Route, "stale", property(lambda self: 5 <= t.episodes < 8))
    with caplog.at_level(logging.INFO, logger=SERVICE):
        goes(t, 10)
    lines = [rec.getMessage() for rec in caplog.records if rec.name == SERVICE]
    assert lines.count(STALE) == 1 and lines.count(FRESH) == 1
    assert lines.index(STALE) < lines.index(FRESH)
    ended = [line for line in lines if line.startswith("Go ")]
    handed = [i for i, line in enumerate(ended) if "from step" in line]
    assert handed == [6, 7]  # goes 7 and 8 (go 6 is the route-led one of the five)
    between = lines[lines.index(ended[6]) + 1 : lines.index(ended[7])]
    assert describe_handover(t.history[:7]) in between  # said once go 7 has ended
    t.stop()


def test_nothing_changes_without_own_goes(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    t = lab.training()
    lab.connect()
    walking_right(t, monkeypatch)
    stale_from(monkeypatch, t, 0)
    assert kinds(t, 6) == ["route"] * 6
    t.stop()


# --------------------------------------------------------------- describe_handover


def handed(number: int, steps: int, lives: int, paid: float, at: int):  # type: ignore[no-untyped-def]
    r = record(number, steps, lives, paid)
    from dataclasses import replace

    return replace(r, result=replace(r.result, handover=at))


def test_describe_handover_and_own_keep_apart() -> None:
    from retro_ai_lab.training.curve import describe_own

    history = [
        record(1, 100, 1, 10.0),  # own, from the start
        handed(2, 200, 2, 20.0, 500),
        handed(3, 400, 0, 40.0, 700),
        record(4, 999, 9, 99.0, own=False),
    ]
    assert describe_own(history) == (
        "On its own, with nothing remembered and no going back, the AI's first 1 go: "
        "100 steps, 1.0 lives lost and 10.0 paid a go on average."
    )
    assert describe_handover(history) == (
        "Handed over part of the way along, the AI's first 2 goes: 300 steps, 1.0 lives "
        "lost and 30.0 paid a go on average, handed over at step 600 on average."
    )
    assert describe_handover(history[:1]) == ""
