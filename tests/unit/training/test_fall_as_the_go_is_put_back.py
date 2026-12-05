"""T-1122: a fall in the first frames after a go's start is put back is no life lost.

On Boss's PC (5 Dec, T-1120's build) Batman's goes 5, 6 and 7 each began with "Lives at
wram[7899] fell at step 1 and a life was counted"; played again from the moment before,
it never fell, and go 8, after a go that ended with the value no higher than at the
saved spot, had no such fall. The emulator there shows the saved spot put back a step
late: the go's first look reads the last go's values, its first step the spot's. A reset
seen in those first frames was already taken for the restore itself (T-935); a fall is
now too.
"""

from __future__ import annotations

import logging

import pytest

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.emulator.fake import toy_hopper
from retro_ai_lab.emulator.fake.toy_hopper import LAYOUT
from retro_ai_lab.services.discovery import DiscoveryUpdated
from retro_ai_lab.training import EpisodeRunner
from retro_ai_lab.training.episode import EpisodeSignals
from retro_ai_lab.understanding.events import EventKind, GameEvent
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_falls_asked import ANYWAY, Asked, lives_of
from tests.unit.training.test_going_back import Lab, steps
from tests.unit.training.test_remembered_way import planted, remembering
from tests.unit.training.test_rises_asked import Keeper

lab = going_back.lab  # the practice game behind the real services (pytest fixture)

LOG = "retro_ai_lab.training.episode"
START_LIVES = toy_hopper.START_LIVES
WAY = 20  # steps of walking right remembered, all before the first gap
SAID = "after the go's start was put back: that is the game catching up with being put back"


class Late:
    """The emulator shows the next ``times`` states put back only when the game next
    runs or is saved, as the one on Boss's PC seems to: until then its memory reads
    as it was."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, lab: Lab, times: int = 1) -> None:
        adapter = lab.adapter
        load, step, save = adapter.load_state, adapter.step, adapter.save_state
        self.left = times
        self.pending: str | None = None

        def loading(slot: str) -> None:
            if self.left > 0:
                self.left -= 1
                self.pending = slot
            else:
                load(slot)

        def catching_up() -> None:
            if self.pending is not None:
                slot, self.pending = self.pending, None
                load(slot)

        def stepping(*args: object, **kw: object) -> object:
            catching_up()
            return step(*args, **kw)

        def saving(slot: str) -> None:
            catching_up()
            save(slot)

        monkeypatch.setattr(adapter, "load_state", loading)
        monkeypatch.setattr(adapter, "step", stepping)
        monkeypatch.setattr(adapter, "save_state", saving)


def ended_higher(lab: Lab, lives: int = START_LIVES + 1) -> None:
    """The last go ended with more lives than the saved spot has, and was seen so."""
    lab.game._ram[LAYOUT.lives] = lives
    lab.observation.observe()


def lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [rec.getMessage() for rec in caplog.records if rec.name == LOG]


def a_go(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, **kw: object
) -> tuple[EpisodeRunner, Keeper, Asked, tuple[int, ...]]:
    """A go from the saved spot that remembers ``WAY`` steps of walking right and
    asks about falls, the game saying any would have gone anyway."""
    keeper = Keeper()
    kw.setdefault("ways_per_go", 0)
    r, route, harness = remembering(
        lab, fall_worth_asking=keeper.worth, fall_answered=keeper.answered, **kw
    )
    way = (lab.move("right"),) * WAY
    planted(route, harness, way)
    asked = Asked(monkeypatch, lab, ANYWAY)
    return r, keeper, asked, way


def test_the_late_restore_s_fall_is_no_life(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    r, keeper, asked, way = a_go(lab, monkeypatch)
    ended_higher(lab)
    Late(monkeypatch, lab)
    with caplog.at_level(logging.INFO, logger=LOG):
        caplog.clear()
        r.begin()
        assert lab.game.state.lives == START_LIVES + 1  # not put back yet
        steps(r, 10)
        assert lab.game.state.lives == START_LIVES  # it was, with the first step
        said = lines(caplog)
    assert (
        said.count(
            f"{lives_of(lab).display_name} fell in the first 5 frames {SAID}, so no life is "
            "counted for it."
        )
        == 1
    )
    assert not any("life was counted" in line or "no longer trusts" in line for line in said)
    assert asked.calls == [] and keeper.told == []
    route = r.route
    assert route is not None
    assert route.moves == way and route.story == way[:10]
    result = r.finish()
    assert result.setbacks == 0 and result.first_setback_step is None


def test_a_later_go_says_it_again_and_one_with_no_fall_says_nothing(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    r, _, asked, _ = a_go(lab, monkeypatch)
    Late(monkeypatch, lab, times=2)
    with caplog.at_level(logging.INFO, logger=LOG):
        for _ in range(2):
            caplog.clear()
            ended_higher(lab)
            r.begin()
            steps(r, 3)
            assert sum(SAID in line for line in lines(caplog)) == 1
            assert r.finish().setbacks == 0
        caplog.clear()
        ended_higher(lab, START_LIVES)  # no higher than the spot: nothing falls
        r.begin()
        steps(r, 3)
        assert not any(SAID in line for line in lines(caplog))
        r.finish()
    assert asked.calls == []


def told(lab: Lab, before: int = 3, after: int = 2) -> None:
    var_id = lives_of(lab).id
    event = GameEvent(EventKind.SETBACK, lab.observation.frame, var_id, "", before, after)
    lab.bus.publish(DiscoveryUpdated((), (), (event,), ()))


@pytest.mark.parametrize(
    ("settle", "restore", "counted"),
    [(5, True, 0), (4, True, 0), (3, True, 1), (0, True, 1), (5, False, 1)],
)
def test_counted_outside_the_window_or_without_a_restore(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, settle: int, restore: bool, counted: int
) -> None:
    """A fall told with the first step (4 frames in): taken for the restore only in a
    go that put the game back, and only while its frames are within ``settle``."""
    r, _, _, _ = a_go(lab, monkeypatch, settle_frames=settle)
    r.begin(restore=restore)
    told(lab)
    assert r.step()
    assert r.finish().setbacks == counted


def test_a_fall_with_the_second_step_counts(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    r, _, _, _ = a_go(lab, monkeypatch)
    r.begin()
    assert r.step()
    told(lab)
    r.step()
    result = r.finish()
    assert result.setbacks == 1 and result.first_setback_step == 2


def test_the_signals_forget_what_the_fall_left() -> None:
    bus = EventBus()
    signals = EpisodeSignals(bus)
    signals.watch_lives({"L": "Lives"})
    signals.start()

    def change(var_id: str | None, before: int, after: int) -> None:
        kind = EventKind.SETBACK if after < before else EventKind.RECOVERY
        bus.publish(DiscoveryUpdated((), (), (GameEvent(kind, 1, var_id, "", before, after),), ()))

    change("L", 5, 3)  # across the restore: a jump of two, no plain count of lives
    change("H", 9, 8)
    change("H", 8, 7)
    assert signals.forget_falls() == ("L", "H")
    assert signals.take_setbacks() == 0
    assert signals.take_falls() == () and signals.take_guess_falls() == ()
    assert signals.forget_falls() == ()  # nothing new fell
    # The life count is read afresh: three falls of one, then back to what it began
    # at, is the game over (T-1050), as in a go that never jumped.
    change("L", 3, 2)
    change("L", 2, 1)
    assert signals.take_falls() == ("L",)
    change("L", 1, 3)
    _, resets = signals.take()
    assert resets == 1 and signals.over
