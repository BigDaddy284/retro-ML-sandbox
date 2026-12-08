"""T-1133: progress goes up one step at a time.

A level, a lap, a checkpoint, a stage or a screen is counted, and a count goes up
by one. A rare value of few values that rises by jumps is no progress: on
Airstriker such values were paid as progress, and with them paid nought the AI
scored a third more.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import pytest

from retro_ai_lab.emulator.fake import ToyHopper
from retro_ai_lab.emulator.fake import toy_hopper as th
from retro_ai_lab.emulator.fake.toy_hopper import LAYOUT as HOPPER
from retro_ai_lab.emulator.fake.toy_racer import LAYOUT as RACER
from retro_ai_lab.observation import ByteStats, ChangeTracker, MemorySnapshot
from retro_ai_lab.understanding import (
    Candidate,
    Knowledge,
    VariableKind,
    find_candidates,
    propose_candidates,
    rethink_candidates,
    variables,
)
from retro_ai_lab.understanding.variables import STEP_SHARE, steps_by_one
from tests.unit.understanding.test_variables import drive as drive_racer

PAD = 3  # bytes of memory around the one being judged, never changing


def track(values: Iterable[int | Sequence[int]]) -> ChangeTracker:
    t = ChangeTracker()
    for i, v in enumerate(values):
        head = [v] if isinstance(v, int) else list(v)
        t.observe(MemorySnapshot(i, {"ram": bytes(head + [0] * PAD)}))
    return t


def hold(values: Iterable[int], steps: int = 12) -> list[int]:
    """Each value held for ``steps`` steps: a byte that changes rarely."""
    return [v for v in values for _ in range(steps)]


def verdict(values: Iterable[int | Sequence[int]]) -> Candidate | None:
    return next((c for c in find_candidates(track(values)) if c.offset == 0), None)


# A level count: up by one, now and then, and set back at a game over.
LEVELS = hold([0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7])
# A checkpoint: 0 to 3 round the track and back to 0, as often set back as a quarter of
# its rises: not "mostly up", judged as going both ways.
CHECKPOINTS = hold([0, 1, 2, 3] * 5 + [0])
# Values as Airstriker's paid "progress": rare, few, up by jumps, now and then set back.
JUMPS_UP = hold([0, 37, 93, 131, 156, 0, 37, 93, 131, 156, 211, 232])
JUMPS_BOTH = hold([0, 12, 32, 0, 48, 108, 110, 32, 0, 12, 108, 110, 0, 48, 32, 110])


# ------------------------------------------------------------ criterion 1


@pytest.mark.parametrize("values", [LEVELS, CHECKPOINTS], ids=["mostly up", "set back"])
def test_a_count_that_rises_by_one_is_progress(values: list[int]) -> None:
    c = verdict(values)
    assert c is not None and c.kind is VariableKind.PROGRESS
    st = track(values).stats("ram", 0)
    assert st.unit_steps == st.ups and steps_by_one(st)


def test_both_ways_of_the_rule_are_taken() -> None:
    """The level count is judged as mostly up, the checkpoint as going both ways."""
    assert track(LEVELS).stats("ram", 0).mostly_up
    assert not track(CHECKPOINTS).stats("ram", 0).mostly_up
    assert not track(JUMPS_BOTH).stats("ram", 0).mostly_up
    assert track(JUMPS_UP).stats("ram", 0).mostly_up


@pytest.mark.parametrize("values", [JUMPS_UP, JUMPS_BOTH], ids=["mostly up", "both ways"])
def test_a_rare_value_that_rises_by_jumps_is_no_progress(values: list[int]) -> None:
    c = verdict(values)
    assert c is not None and c.kind is VariableKind.UNKNOWN
    assert [e.kind for e in c.evidence] == ["changes"]
    assert not steps_by_one(track(values).stats("ram", 0))


@pytest.mark.parametrize(
    ("values", "kind"),
    [
        # four rises, three by one: enough
        (hold([0, 1, 2, 3, 8, 0, 1]), VariableKind.PROGRESS),
        # four rises, two by one: not
        (hold([0, 1, 2, 7, 12, 0, 1]), VariableKind.UNKNOWN),
    ],
    ids=["three in four", "two in four"],
)
def test_three_rises_in_four_by_one_are_enough(values: list[int], kind: VariableKind) -> None:
    c = verdict(values)
    assert c is not None and c.kind is kind
    assert STEP_SHARE == 0.75


def test_a_roll_over_is_no_step_by_one() -> None:
    # The tracker counts 255 -> 0 as a step of one; it is a fall, and is taken back out.
    assert not steps_by_one(ByteStats(ups=4, downs=2, wraps=2, unit_steps=4))
    assert steps_by_one(ByteStats(ups=4, downs=2, wraps=0, unit_steps=4))
    assert steps_by_one(ByteStats(ups=4, downs=3, wraps=1, unit_steps=4))  # 3 of 4
    assert not steps_by_one(ByteStats())  # no rises at all


# ------------------------------------------------------------ criterion 2


@pytest.mark.parametrize(
    ("values", "kind"),
    [
        (hold([0, 1] * 4), VariableKind.FLAG),
        (hold([3, 2, 1, 0, 3, 2, 1, 0, 3]), VariableKind.LIVES),
        (hold([0, 20, 40, 60] * 3 + [0]), VariableKind.SCORE),  # round (T-1130)
        ([i & 0xFF for i in range(300)], VariableKind.COUNTER),
        (hold([0, 3, 6, 3, 0, 9] * 10, 3), VariableKind.SPEED),
    ],
    ids=["flag", "lives", "round score", "counter", "speed"],
)
def test_what_is_no_progress_is_judged_as_before(
    values: list[int], kind: VariableKind, monkeypatch: pytest.MonkeyPatch
) -> None:
    c = verdict(values)
    assert c is not None and c.kind is kind
    with monkeypatch.context() as m:
        m.setattr(variables, "steps_by_one", lambda st: True)  # the rule taken out
        assert verdict(values) == c


# ------------------------------------------------------------ criterion 3


def test_an_old_progress_guess_that_rises_by_jumps_is_thought_again() -> None:
    t = track(JUMPS_UP)
    (c,) = [c for c in find_candidates(t) if c.offset == 0]
    k = Knowledge("g")
    early = k.propose("ram", 0, kind=VariableKind.PROGRESS, judged=c.changes // 2 + 1)
    assert rethink_candidates(k, (c,)) == ()  # its changes have not doubled yet
    k.update(early.id, judged=c.changes // 2)
    (changed,) = rethink_candidates(k, (c,))
    assert changed.id == early.id and changed.kind is VariableKind.UNKNOWN


@pytest.mark.parametrize("how", ["confirmed", "named"])
def test_a_persons_progress_is_kept(how: str) -> None:
    t = track(JUMPS_UP)
    (c,) = [c for c in find_candidates(t) if c.offset == 0]
    k = Knowledge("g")
    v = k.propose("ram", 0, kind=VariableKind.PROGRESS, name="Stage" if how == "named" else "")
    if how == "confirmed":
        k.confirm(v.id)
    assert rethink_candidates(k, (c,)) == ()
    assert k.get(v.id).kind is VariableKind.PROGRESS


# ------------------------------------------------------------ criterion 4


def drive_hopper(levels: int) -> ChangeTracker:
    """The hopper walked to the flag ``levels`` times, from just short of it."""
    game = ToyHopper(0)
    t = ChangeTracker()
    frame = 0
    t.observe(MemorySnapshot(frame, {"ram": game.ram}))
    for _ in range(levels):
        ram = bytearray(game.snapshot())  # a test may write the layout; the app may not
        x = th.FLAG_COL * th.TILE - 60
        ram[HOPPER.x_low], ram[HOPPER.x_page], ram[HOPPER.x_sub] = x & 0xFF, x >> 8, 0
        ram[HOPPER.y], ram[HOPPER.y_sub] = th.GROUND_Y - th.PLAYER_H, 0
        ram[HOPPER.vx], ram[HOPPER.vy], ram[HOPPER.on_ground] = 0, 0, 1
        game.restore(bytes(ram))
        t.expect_jump()
        for _ in range(120):
            game.step(["right"])
            frame += 1
            t.observe(MemorySnapshot(frame, {"ram": game.ram}))
    return t


def test_the_hoppers_level_is_still_progress() -> None:
    t = drive_hopper(4)
    st = t.stats("ram", HOPPER.level)
    assert st.ups >= 3 and st.unit_steps == st.ups
    k = Knowledge("g")
    propose_candidates(k, find_candidates(t))
    level = k.at("ram", HOPPER.level)
    assert level is not None and level.kind is VariableKind.PROGRESS


def test_the_racers_checkpoint_and_lap_are_still_progress() -> None:
    t = drive_racer(900)
    cands = {c.offset: c for c in find_candidates(t)}
    for offset in (RACER.checkpoint, RACER.lap):
        assert cands[offset].kind is VariableKind.PROGRESS
        st = t.stats("ram", offset)
        assert st.unit_steps == st.ups and st.downs > 0  # set back, and still progress
