"""T-1097: lives are lost one at a time and put back to the top.

On a real console game (the real-game bench, Airstriker, 2 Dec) the AI found the
game's life count and dropped it within seconds for "bouncing": up 6 times, down
10. Every one of those rises was a new game's three lives. Goes that end before
the lives are gone, and goes put back to before a life went, take falls out of
the sums and leave every rise in them. Of 66 goes on main, one was scored on the
real life count; the rest on the places of things moving about the screen, which
have ten values and fall by nine.

Two counts the tracker now keeps say what the sums could not: falls by more than
one (a life count has next to none) and rises that landed on the byte's top (a
life count has no other).
"""

from __future__ import annotations

import numpy as np

from retro_ai_lab.observation.diff import ByteStats, ChangeTracker
from retro_ai_lab.observation.memory import MemorySnapshot
from retro_ai_lab.understanding import VariableKind
from retro_ai_lab.understanding.variables import (
    BIG_FALLS,
    FALLS_BY_MORE,
    ONE_IN,
    falls_by_more,
    find_candidates,
    lives_bounce,
    lives_doubt,
    lost_and_put_back,
)

SCORE, LIVES, JITTER, OBJECT, WIDE, WIDE_TOP, SAW, CLOCK = 0, 1, 2, 3, 4, 5, 6, 7
CROSSING = 9  # with a byte that never moves on each side of it
SIZE = 11


def _feed(tracker: ChangeTracker, frame: int, ram: bytearray) -> None:
    tracker.observe(MemorySnapshot(frame, {"ram": bytes(ram)}))


def _walk(tracker: ChangeTracker, offset: int, values: list[int]) -> ByteStats:
    """One byte through ``values``, a snapshot each; the other bytes stand still."""
    ram = bytearray(8)
    for frame, value in enumerate(values):
        ram[offset] = value
        _feed(tracker, frame, ram)
    return tracker.stats("ram", offset)


def _game(steps: int = 6000, seed: int = 0) -> ChangeTracker:
    """A game as a shooter keeps it, played badly: a score in tens that starts
    again with each new game, three lives lost one at a time and put back, a value
    that jitters, the place of a thing that moves about the screen, a 16-bit count,
    a ramp that starts again by itself, a clock, and the place of something that
    crosses the screen now and then, a few steps a time, and starts again at the top.

    Half the lives go while the app is putting the game back, and now and then the
    go is put back to its start, as the app does: neither is counted."""
    rng = np.random.default_rng(seed)
    t = ChangeTracker()
    ram = bytearray(SIZE)
    ram[LIVES] = 3
    ram[CROSSING] = 9
    wide = 0
    start = bytes(ram)
    for step in range(steps):
        ram[CLOCK] = (ram[CLOCK] + 1) % 256
        if step % 5 == 0:
            ram[JITTER] = int(rng.integers(0, 32)) * 2
        if rng.random() < 0.7:  # across the screen, and back a way one move in four
            ram[OBJECT] = min(ram[OBJECT] + 3, 250)
        else:
            ram[OBJECT] = max(ram[OBJECT] - int(rng.integers(2, 12)), 0)
        if step % 9 == 0:
            ram[SAW] = (ram[SAW] + 1) % 40
        if rng.random() < 0.012:  # down the screen by one, two or three; then the top again
            ram[CROSSING] = (
                9 if ram[CROSSING] == 0 else max(ram[CROSSING] - int(rng.integers(1, 4)), 0)
            )
        if rng.random() < 0.02:  # a kill
            ram[SCORE] = min(ram[SCORE] + 10, 250)
            wide += 50
        if rng.random() < 0.006:  # a life
            if rng.random() < 0.5:
                t.expect_jump()  # it went while the app was putting the game back: not seen
            ram[LIVES] -= 1
            if ram[LIVES] == 0:
                _feed(t, step * 4 + 1, ram)
                ram[LIVES], ram[SCORE], wide = 3, 0, 0  # the game starts again
        ram[WIDE], ram[WIDE_TOP] = wide & 0xFF, (wide >> 8) & 0xFF
        if rng.random() < 0.001:  # the go ends: the app puts the game back to its start
            t.expect_jump()
            clock = ram[CLOCK]
            ram[:] = start
            ram[CLOCK], wide = clock, 0
        _feed(t, step * 4 + 4, ram)
    return t


# ---------------------------------------------------------------- the counts


def test_falls_by_more_than_one_and_rises_to_the_top_are_counted() -> None:
    st = _walk(ChangeTracker(), 0, [3, 2, 1, 0, 3, 2, 3, 1, 3, 4, 3])
    #                                         top    top  -2 top top
    assert (st.ups, st.downs) == (4, 6)
    assert st.big_falls == 1 and st.top_rises == 4
    st = _walk(ChangeTracker(), 0, [0, 3, 1, 2, 3])  # 1->2 is a rise, and not to the top
    assert (st.ups, st.top_rises, st.big_falls) == (3, 2, 1)
    # A roll-over is the count carrying on, not a fall of any kind.
    st = _walk(ChangeTracker(), 0, [0, 100, 200, 44, 144, 244, 88])
    assert (st.wraps, st.big_falls) == (2, 0)
    assert (st.ups, st.top_rises) == (4, 3)  # 100, 200 and 244; 144 is below the 200 before it


def test_a_restore_the_tracker_is_told_of_is_neither() -> None:
    t = ChangeTracker()
    ram = bytearray(8)
    for frame, value in enumerate([0, 20, 40, 60]):
        ram[0] = value
        _feed(t, frame, ram)
    t.expect_jump()
    ram[0] = 20  # put back: the app's doing
    _feed(t, 10, ram)
    ram[0] = 40
    _feed(t, 11, ram)
    st = t.stats("ram", 0)
    assert (st.ups, st.downs, st.big_falls, st.top_rises) == (4, 0, 0, 3)
    # The whole map says the same as one byte asked for.
    assert t.all_stats()[("ram", 0)] == st
    written = st.to_dict()  # and the census writes them down with the rest
    assert (written["big_falls"], written["top_rises"]) == (0, 3)


# ---------------------------------------------------------------- the doubts


def test_the_real_life_count_does_not_bounce_whatever_the_sums_say() -> None:
    t = _game()
    lives = t.stats("ram", LIVES)
    # The app's own goes took falls out of the sums: by the sums alone it bounces.
    assert lives.ups >= 4 and lives.downs < 2 * lives.ups
    assert lost_and_put_back(lives) and lives.big_falls == 0 and lives.top_rises == lives.ups
    assert not lives_bounce(lives) and lives_doubt(lives) is None
    # The log's own case (the real-game bench, seed 2): up 6, down 10, every rise to the top.
    seen = ByteStats(samples=4911, changes=16, ups=6, downs=10, top_rises=6, distinct={0, 1, 2, 3})
    assert not lives_bounce(seen) and lives_doubt(seen) is None
    # One rise that was not to its top, and the sums decide again.
    assert lives_bounce(
        ByteStats(samples=4911, changes=16, ups=6, downs=10, top_rises=5, distinct={0, 1, 2, 3})
    )
    # A switch says nothing either way: every rise of two values is to the top.
    switch = _walk(ChangeTracker(), 0, [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
    assert switch.top_rises == switch.ups == 5 and switch.big_falls == 0
    assert not lost_and_put_back(switch) and lives_bounce(switch)
    # A byte that goes up and down about a middle still bounces (T-864): its rises
    # are not all to its top.
    bouncer = _walk(ChangeTracker(), 0, [5, 6, 5, 4, 5, 6, 7, 6, 5, 6, 5, 6, 7, 6])
    assert bouncer.ups >= 4 and bouncer.top_rises < bouncer.ups
    assert lives_bounce(bouncer) and lives_doubt(bouncer) == "bounces"


def test_what_falls_by_more_than_one_is_no_life_count() -> None:
    # Put back to its top every time, but lost several at once: the place of
    # something that crosses the screen and starts again.
    crossing = _walk(ChangeTracker(), 0, [9, 6, 3, 0, 9, 5, 1, 9, 4, 0, 9, 6, 2, 9, 3])
    assert crossing.top_rises == crossing.ups and crossing.big_falls >= BIG_FALLS
    assert not lost_and_put_back(crossing)
    assert falls_by_more(crossing) and lives_doubt(crossing) in ("bounces", FALLS_BY_MORE)
    # Twice as often down as up, so the sums had nothing against it.
    assert (BIG_FALLS, ONE_IN) == (2, 10)
    assert lives_doubt(ByteStats(samples=900, changes=9, ups=1, downs=8, big_falls=2)) == (
        FALLS_BY_MORE
    )
    assert lives_doubt(ByteStats(samples=900, changes=9, ups=1, downs=8, big_falls=1)) is None
    # Two in forty falls are the game's own doing (a game given up from its menu).
    assert lives_doubt(ByteStats(samples=9000, changes=50, ups=10, downs=40, big_falls=2)) is None
    assert lives_doubt(ByteStats(samples=9000, changes=50, ups=10, downs=40, big_falls=5)) == (
        FALLS_BY_MORE
    )
    # The made-up game's crossing thing: mostly down through ten values, and no life count.
    st = _game().stats("ram", CROSSING)
    assert st.downs >= 2 * st.ups and len(st.distinct) == 10
    assert lives_doubt(st) == FALLS_BY_MORE


# ---------------------------------------------------------------- the guesses


def test_the_classifier_finds_the_life_count_and_not_the_thing_that_crosses() -> None:
    for seed in (0, 1, 2, 3):  # every seed the same: this is how they move, not luck
        found = {(c.offset, c.width): c.kind for c in find_candidates(_game(seed=seed))}
        assert found[(LIVES, 1)] is VariableKind.LIVES, seed
        lives = [offset for (offset, _), kind in found.items() if kind is VariableKind.LIVES]
        assert lives == [LIVES], (seed, lives)
        # What it made of the rest is as it was: the game's counts are counts still.
        assert found[(SCORE, 1)] in (VariableKind.SCORE, VariableKind.PROGRESS), seed
        assert found[(WIDE, 2)] is VariableKind.SCORE, seed
