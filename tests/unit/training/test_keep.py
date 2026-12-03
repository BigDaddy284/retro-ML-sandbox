"""T-1099: keeping a life by trying other moves, told by the life count alone.

Boss, 2 Dec: "you honed it in on Super Mario so much it's now broken with other
games". On a real shooter the AI was never sure which thing on the screen it was,
so the search for a way past a life lost never ran: every go lost every life. This
search needs no screen. The practice hopper stands in for "a game with a life
count": walking right from the start falls into the first gap.
"""

from __future__ import annotations

from random import Random

import pytest

from retro_ai_lab.core import ConfigurationError, EmulatorError
from retro_ai_lab.emulator.fake import toy_hopper
from retro_ai_lab.training import keep
from retro_ai_lab.training.keep import RUNS, TRIES, Kept, keep_life, other_moves
from tests.unit.training.test_trial import FRAMES, LIVES, SPOT, Hopper

CARRY_ON = 20


def fell_in(hopper: Hopper) -> list[int]:
    """What a go did that walked right from the save until the life went."""
    right = hopper.move("right")
    out = hopper.play([right] * 200)
    assert out.lost
    return [right] * out.steps


def look(hopper: Hopper, trace: list[int], **kw: object) -> Kept:
    kw.setdefault("carry_on", CARRY_ON)
    kw.setdefault("seed", 1)
    return keep_life(
        hopper.connection,
        SPOT,
        trace,
        hopper.space,
        frames_per_step=FRAMES,
        lives=[LIVES],
        **kw,  # type: ignore[arg-type]
    )


def test_other_moves_are_what_it_did_and_then_runs_picked_by_chance() -> None:
    trace = [7] * 30
    made = other_moves(trace, 12, 50, 5, Random(3))
    assert len(made) == 50 and made[:12] == (7,) * 12
    assert all(0 <= move < 5 for move in made[12:])
    assert len(set(made[12:])) > 1  # more than one move in 38 steps of chance
    # Every move after the step is held for a run of steps (the last may be cut off).
    runs, last = [], None
    for move in made[12:]:
        if move == last:
            runs[-1] += 1
        else:
            runs.append(1)
            last = move
    assert max(runs) <= 2 * max(RUNS)  # (two runs of one move side by side are one here)
    assert len(runs) <= 38 // 2  # held, not a new move every step
    assert other_moves(trace, 12, 50, 5, Random(3)) == made  # the same seed, the same moves
    assert other_moves(trace, 12, 50, 5, Random(4)) != made
    assert len(other_moves(trace, 0, 8, 5, Random(3))) == 8  # from the first step on
    assert other_moves(trace, 30, 30, 5, Random(3)) == tuple(trace)  # nothing left to change


def test_a_try_with_other_moves_keeps_the_life(hopper: Hopper) -> None:
    trace = fell_in(hopper)
    kept = look(hopper, trace)
    assert kept.way is not None and not kept.out_of_time
    assert 1 <= kept.tries <= TRIES
    assert len(kept.way) == len(trace) + CARRY_ON
    assert 0 <= kept.at < len(trace) and list(kept.way[: kept.at]) == trace[: kept.at]
    assert kept.way != tuple(trace) + (trace[-1],) * CARRY_ON
    # Played again from the save, the way loses no life: the game says so itself.
    again = hopper.play(list(kept.way))
    assert not again.lost and again.steps == len(kept.way)
    assert hopper.game.state.lives == toy_hopper.START_LIVES
    # What it did loses it, as it did.
    assert hopper.play(trace + [trace[-1]] * CARRY_ON).lost


def test_the_same_search_makes_the_same_tries(hopper: Hopper) -> None:
    trace = fell_in(hopper)
    first, second = look(hopper, trace, seed=5), look(hopper, trace, seed=5)
    assert (first.way, first.tries, first.at) == (second.way, second.tries, second.at)
    ways = {look(hopper, trace, seed=seed).way for seed in range(6)}
    assert len(ways) > 1  # and another seed, other tries


def test_only_the_life_count_is_read_and_never_the_screen(
    hopper: Hopper, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace = fell_in(hopper)
    asked: list[tuple[object, bool]] = []
    step = hopper.adapter.step

    def stepping(frames: int, **kw: object) -> object:
        asked.append((kw.get("reads"), bool(kw.get("screenshot"))))
        return step(frames, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(hopper.adapter, "step", stepping)
    monkeypatch.setattr(hopper.adapter, "capture_frame", lambda: pytest.fail("looked"))
    assert look(hopper, trace).way is not None
    assert asked and {a for a in asked} == {(((LIVES.region, LIVES.offset, LIVES.width),), False)}


def test_where_nothing_keeps_the_life_it_stops_at_its_budget(hopper: Hopper) -> None:
    trace = fell_in(hopper)
    # A save from which the life is already gone: the last steps before the count fell.
    hopper.adapter.load_state(SPOT)
    right = {b.name: b for b in hopper.adapter.buttons()}["right"]
    hopper.adapter.step(FRAMES * (len(trace) - 3), pressed=[right])
    hopper.adapter.save_state(SPOT)
    none = look(hopper, trace[-3:], tries=7)
    assert none.way is None and none.tries == 7 and not none.out_of_time
    assert none.furthest == 3  # every try lost it on the step it went at


def test_a_search_takes_no_longer_than_it_may(hopper: Hopper) -> None:
    trace = fell_in(hopper)
    hopper.adapter.load_state(SPOT)
    right = {b.name: b for b in hopper.adapter.buttons()}["right"]
    hopper.adapter.step(FRAMES * (len(trace) - 3), pressed=[right])
    hopper.adapter.save_state(SPOT)
    now = [0.0]

    def clock() -> float:
        now[0] += 0.4
        return now[0]

    out = look(hopper, trace[-3:], seconds=1.0, clock=clock)
    assert out.way is None and out.out_of_time and 1 <= out.tries < TRIES
    # However little time there is, one try is made.
    one = look(hopper, trace[-3:], seconds=0.001, clock=clock)
    assert one.tries == 1 and one.out_of_time


def test_nonsense_is_refused_and_a_dropped_link_comes_out(
    hopper: Hopper, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace = fell_in(hopper)
    with pytest.raises(ConfigurationError, match="nothing it did"):
        look(hopper, [])
    with pytest.raises(ConfigurationError, match="life or health value"):
        keep_life(
            hopper.connection,
            SPOT,
            trace,
            hopper.space,
            frames_per_step=FRAMES,
            lives=[],
            carry_on=CARRY_ON,
            seed=1,
        )
    for wrong in ({"carry_on": -1}, {"tries": 0}, {"tries": True}, {"seconds": 0}):
        with pytest.raises(ConfigurationError):
            look(hopper, trace, **wrong)

    def dropped(*args: object, **kw: object) -> object:
        raise EmulatorError("gone")

    monkeypatch.setattr(keep, "play", dropped)
    with pytest.raises(EmulatorError):
        look(hopper, trace)
