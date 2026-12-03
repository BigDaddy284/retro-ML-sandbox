"""T-1105: two lives lost between two looks are still one life count.

The app looks at the game once a step, every fourth frame. The practice racer has
two obstacles three places apart: a car that hits the first is stopped, pulls away
and hits the second two frames later, inside one step. Its life count then reads 3
and, one look later, 1. The rule of T-1097 took that for a fall by more than one,
dropped the count within eight goes of a clean start, and with it the going back
for a life: 1,260 goes in a row were the same go.

A count lost one at a time, at most one a frame, can fall by as many as there are
frames between two looks. The tracker is told how many there are and counts the
falls by more than one that are no deeper than that; only the deeper ones speak
against a life count.
"""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from retro_ai_lab.observation.diff import ByteStats, ChangeTracker
from retro_ai_lab.observation.memory import MemorySnapshot
from retro_ai_lab.understanding import Knowledge, VariableKind
from retro_ai_lab.understanding.variables import (
    BIG_FALLS,
    FALLS_BY_MORE,
    LOOK_ONE_IN,
    ONE_IN,
    falls_by_more,
    find_candidates,
    lives_bounce,
    lives_doubt,
    lost_and_put_back,
    odd_falls_fit_their_look,
    rethink_candidates,
)

LOOK = 4  # frames between two looks, as the app's step has them
LIVES, CLOCK, DEEP, SCORE = 1, 3, 5, 7  # with a byte that never moves between each
SIZE = 9


def _look(tracker: ChangeTracker, frame: int, ram: bytes | bytearray, frames: int = 1) -> None:
    tracker.observe(MemorySnapshot(frame, {"ram": bytes(ram)}), frames=frames)


def _walk(values: list[int], frames: list[int] | int = 1) -> ByteStats:
    """One byte through ``values``, a look each, ``frames`` frames after the look before."""
    tracker = ChangeTracker()
    ram = bytearray(4)
    for n, value in enumerate(values):
        ram[0] = value
        _look(tracker, n, ram, frames if isinstance(frames, int) else frames[n])
    return tracker.stats("ram", 0)


# ---------------------------------------------------------------- the count


def test_a_fall_no_deeper_than_its_look_is_counted_apart() -> None:
    #           look after:   4     4     4     4     4     4     4     4
    st4 = _walk([3, 1, 0, 3, 2, 0, 9, 4, 0], LOOK)
    #               -2          -2    -5 -4
    assert (st4.downs, st4.big_falls) == (6, 4)
    assert st4.look_falls == 3  # the fall by five is deeper than four frames
    # The same values looked at every frame: no fall by more fits between two looks.
    st1 = _walk([3, 1, 0, 3, 2, 0, 9, 4, 0])
    assert (st1.downs, st1.big_falls, st1.look_falls) == (6, 4, 0)
    # Nothing else the tracker counts knows how far apart the looks were.
    assert {**st4.to_dict(), "look_falls": 0} == st1.to_dict()
    # A fall by exactly the frames between the looks fits; by one more it does not.
    assert _walk([9, 5, 9, 4], [1, 4, 4, 4]).look_falls == 1
    assert _walk([9, 6, 9, 6], [1, 3, 3, 2]).look_falls == 1  # by three: in three, not in two
    # Each look has its own length.
    assert _walk([9, 7, 5, 3, 1], [1, 1, 2, 9, 0]).look_falls == 2


def test_a_look_without_a_length_is_one_frame_long() -> None:
    tracker = ChangeTracker()
    for frame, value in ((0, 3), (4, 1), (8, 0), (12, 3), (16, 1)):
        # The frame a snapshot carries is its label, not the length of the look.
        tracker.observe(MemorySnapshot(frame, {"ram": bytes([value])}))
    stats = tracker.stats("ram", 0)
    assert (stats.big_falls, stats.look_falls) == (2, 0)
    for frames in (0, 1):
        assert _walk([3, 1, 3, 1], frames).look_falls == 0


def test_a_roll_over_and_a_restore_are_no_falls_of_either_kind() -> None:
    # 250 -> 4 is the count carrying on, however long the look.
    assert _walk([240, 250, 4, 14], 100).look_falls == 0
    tracker = ChangeTracker()
    ram = bytearray(4)
    for frame, value in enumerate([3, 2, 1]):
        ram[0] = value
        _look(tracker, frame, ram, LOOK)
    tracker.expect_jump()
    ram[0] = 3  # put back: the app's doing
    _look(tracker, 3, ram, LOOK)
    tracker.expect_jump()
    ram[0] = 1  # and a restore that lands two lower counts as no fall
    _look(tracker, 4, ram, LOOK)
    ram[0] = 0
    _look(tracker, 5, ram, LOOK)
    stats = tracker.stats("ram", 0)
    assert (stats.downs, stats.big_falls, stats.look_falls) == (3, 0, 0)


def test_both_builds_and_the_census_carry_it() -> None:
    tracker = ChangeTracker()
    ram = bytearray(4)
    for frame, (a, b) in enumerate([(3, 9), (1, 9), (0, 4), (3, 2), (1, 2)]):
        ram[0], ram[2] = a, b
        _look(tracker, frame, ram, LOOK)
    one = tracker.stats("ram", 0)
    assert (one.big_falls, one.look_falls) == (2, 2)
    assert (tracker.stats("ram", 2).big_falls, tracker.stats("ram", 2).look_falls) == (2, 1)
    every = tracker.all_stats()
    assert every[("ram", 0)] == one and every[("ram", 2)] == tracker.stats("ram", 2)
    assert one.to_dict()["look_falls"] == 2 and one.to_dict()["big_falls"] == 2
    assert ByteStats().look_falls == 0


def _by_hand(stream: list[tuple[int, int]]) -> tuple[int, int]:
    """Falls by more than one, and those no deeper than their look, one look at a time."""
    big = fit = 0
    last = stream[0][0]
    for value, frames in stream[1:]:
        delta = value - last
        if -128 <= delta < -1:  # further down than that is a roll-over
            big += 1
            if -delta <= frames:
                fit += 1
        last = value
    return big, fit


@settings(max_examples=120, deadline=None)
@given(
    stream=st.lists(st.tuples(st.integers(0, 255), st.integers(0, 12)), min_size=1, max_size=30),
    near=st.booleans(),
)
def test_the_arrays_count_it_as_a_loop_over_one_byte_does(
    stream: list[tuple[int, int]], near: bool
) -> None:
    if near:  # keep the values close together, where falls by two and three are
        stream = [(value % 6, frames) for value, frames in stream]
    with_lengths, without = ChangeTracker(), ChangeTracker()
    for n, (value, frames) in enumerate(stream):
        _look(with_lengths, n, bytes([value, 0]), frames)
        _look(without, n, bytes([value, 0]))
    stats = with_lengths.stats("ram", 0)
    assert (stats.big_falls, stats.look_falls) == _by_hand(stream)
    assert stats.look_falls <= stats.big_falls
    # Every other statistic is what it is without the lengths.
    assert {**stats.to_dict(), "look_falls": 0} == without.stats("ram", 0).to_dict()
    assert with_lengths.all_stats()[("ram", 0)] == stats


# ---------------------------------------------------------------- the rules


def test_only_falls_deeper_than_their_look_speak_against_a_life_count() -> None:
    assert (BIG_FALLS, ONE_IN) == (2, 10)
    # The practice racer's own count when it was dropped: two of its first falls by two.
    seen = ByteStats(samples=1500, changes=15, downs=15, big_falls=4, look_falls=4)
    assert not falls_by_more(seen) and lives_doubt(seen) is None
    # One fall in three may be such a fall. More, and it falls by more as a rule:
    # the place of a thing that drifts down the screen, not two dangers close together.
    assert LOOK_ONE_IN == 3
    third = ByteStats(samples=9000, changes=60, downs=60, big_falls=20, look_falls=20)
    assert odd_falls_fit_their_look(third) and lives_doubt(third) is None
    more = ByteStats(samples=9000, changes=60, downs=60, big_falls=21, look_falls=21)
    assert not odd_falls_fit_their_look(more) and lives_doubt(more) == FALLS_BY_MORE
    always = ByteStats(samples=9000, changes=60, downs=60, big_falls=60, look_falls=60)
    assert falls_by_more(always) and lives_doubt(always) == FALLS_BY_MORE
    # The same falls with no look long enough to hold them: as T-1097 has it.
    assert lives_doubt(ByteStats(samples=1500, changes=15, downs=15, big_falls=4)) == FALLS_BY_MORE
    # The deeper ones are counted as before, and the others do not hide them.
    deep = ByteStats(samples=9000, changes=40, downs=40, big_falls=9, look_falls=4)
    assert falls_by_more(deep) and lives_doubt(deep) == FALLS_BY_MORE
    assert not falls_by_more(
        ByteStats(samples=9000, changes=40, downs=40, big_falls=8, look_falls=4)
    )
    assert not falls_by_more(
        ByteStats(samples=900, changes=12, downs=12, big_falls=5, look_falls=4)
    )
    # Walked: five games, two lives between two looks in two of them.
    games = [3, 1, 0, 3, 2, 1, 0, 3, 1, 0, 3, 2, 1, 0, 3, 2, 1, 0]
    lives = _walk(games, LOOK)
    assert (lives.downs, lives.big_falls, lives.look_falls) == (13, 2, 2)
    assert not falls_by_more(lives)
    assert falls_by_more(_walk(games))  # looked at every frame
    # In every game, and it is the rule: three games, three falls by two in six.
    assert falls_by_more(_walk([3, 1, 0, 3, 1, 0, 3, 1, 0], LOOK))
    assert falls_by_more(_walk([9, 4, 0, 9, 4, 0, 9, 4, 0], LOOK))  # by five in four frames


def test_a_count_that_lost_two_between_two_looks_was_still_lost_and_put_back() -> None:
    lives = _walk([3, 1, 0, 3, 2, 1, 0, 3, 1, 0, 3, 2, 1, 0, 3, 2, 1, 0], LOOK)
    assert lives.ups == 4 and lives.top_rises == lives.ups
    assert lives.big_falls == lives.look_falls == 2
    assert lost_and_put_back(lives)
    # Where such falls are the rule it was not lost one at a time.
    assert not lost_and_put_back(_walk([3, 2, 1, 0, 3, 1, 0, 3, 1, 0, 3, 1], LOOK))
    # So the sums do not speak against it either (T-864, T-1097).
    by_sums = ByteStats(
        samples=4911, changes=16, ups=6, downs=10, top_rises=6, big_falls=3, distinct={0, 1, 2, 3}
    )
    assert lives_bounce(by_sums) and not lost_and_put_back(by_sums)  # no look held them
    in_looks = ByteStats(
        samples=4911,
        changes=16,
        ups=6,
        downs=10,
        top_rises=6,
        big_falls=3,
        look_falls=3,
        distinct={0, 1, 2, 3},
    )
    assert lost_and_put_back(in_looks) and not lives_bounce(in_looks)
    assert lives_doubt(in_looks) is None
    # One fall deeper than its look, and the sums decide again.
    one_deep = ByteStats(
        samples=4911,
        changes=16,
        ups=6,
        downs=10,
        top_rises=6,
        big_falls=3,
        look_falls=2,
        distinct={0, 1, 2, 3},
    )
    assert not lost_and_put_back(one_deep) and lives_doubt(one_deep) == "bounces"


# ---------------------------------------------------------------- the guesses


def _game(steps: int = 6000, seed: int = 0, frames: int = LOOK) -> ChangeTracker:
    """A game looked at every ``frames`` frames: three lives, of which the game takes
    two at once about one time in five when it can (two dangers close together) and which it
    puts back when they are gone; a clock; a score in tens; and the place of a thing
    that falls down the screen five to nine at a time and starts again at the top.
    Now and then the app puts the go back to its start, which is not counted."""
    rng = np.random.default_rng(seed)
    tracker = ChangeTracker()
    ram = bytearray(SIZE)
    ram[LIVES], ram[DEEP] = 3, 15
    start = bytes(ram)
    for step in range(steps):
        ram[CLOCK] = (ram[CLOCK] + 1) % 256
        if rng.random() < 0.02:
            ram[SCORE] = min(ram[SCORE] + 10, 250)
        if rng.random() < 0.012:
            ram[DEEP] = (
                15 if ram[DEEP] < 5 else ram[DEEP] - min(ram[DEEP], int(rng.integers(5, 10)))
            )
        if rng.random() < 0.006:
            if ram[LIVES] == 0:
                ram[LIVES], ram[SCORE] = 3, 0  # the game starts again
            else:
                ram[LIVES] -= 2 if ram[LIVES] >= 2 and rng.random() < 0.2 else 1
        if rng.random() < 0.001:
            tracker.expect_jump()
            clock = ram[CLOCK]
            ram[:] = start
            ram[CLOCK] = clock
        _look(tracker, step, ram, frames)
    return tracker


def test_the_classifier_proposes_it_as_lives_and_a_second_look_keeps_it() -> None:
    for seed in (0, 1, 2, 3):
        tracker = _game(seed=seed)
        lives = tracker.stats("ram", LIVES)
        assert lives.big_falls >= BIG_FALLS and odd_falls_fit_their_look(lives), seed
        if seed != 1:  # by its falls alone, with no look to hold them, no life count (T-1097)
            assert lives.big_falls * ONE_IN > lives.downs, seed
        assert lives.look_falls == lives.big_falls, seed
        found = {(c.offset, c.width): c for c in find_candidates(tracker)}
        assert found[(LIVES, 1)].kind is VariableKind.LIVES, seed
        # The thing that falls further than a look can hold is no life count, as before.
        deep = tracker.stats("ram", DEEP)
        assert deep.look_falls < deep.big_falls and falls_by_more(deep), seed
        assert [o for (o, _), c in found.items() if c.kind is VariableKind.LIVES] == [LIVES], seed
        # A guess the AI made on it stays a lives guess at the next review.
        knowledge = Knowledge(game_id="made-up", title="Made up")
        guess = knowledge.propose("ram", LIVES, kind=VariableKind.LIVES)
        rethink_candidates(knowledge, tuple(found.values()))
        assert knowledge.get(guess.id).kind is VariableKind.LIVES, seed
    # Looked at every frame the same game's count falls by more: the rule of T-1097.
    every_frame = _game(seed=0, frames=1)
    assert every_frame.stats("ram", LIVES).look_falls == 0
    found = {(c.offset, c.width): c.kind for c in find_candidates(every_frame)}
    assert found.get((LIVES, 1)) is not VariableKind.LIVES
