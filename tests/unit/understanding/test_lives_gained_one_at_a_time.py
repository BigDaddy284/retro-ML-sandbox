"""T-1101: a life count that is gained one at a time is still a life count.

With going back for a life (T-1099) and the best go played again at the start of
each go, the AI on a real shooter stopped losing lives, and the game went on
handing them out: an extra life every so often, one at a time. The life count
then went up 30 times and down 46, "bounced" (T-864), and was dropped; with it
went the going back, and the next ten goes lost twenty lives.

A count that weaves about a middle moves by one as well. What tells the two
apart is how often: a lane, a cursor or a gauge moves every few steps; nobody
gains or loses a life more than once in a hundred steps and keeps gaining.
"""

from __future__ import annotations

from retro_ai_lab.observation.diff import ByteStats, ChangeTracker
from retro_ai_lab.observation.memory import MemorySnapshot
from retro_ai_lab.understanding import Knowledge, VariableKind
from retro_ai_lab.understanding.knowledge import AI
from retro_ai_lab.understanding.variables import (
    SELDOM,
    find_candidates,
    lives_bounce,
    lives_doubt,
    lost_and_put_back,
    next_to_each_other,
    one_at_a_time,
    propose_candidates,
    rethink_candidates,
)

# The real-game log's own life count (the run of 3 Dec, seed 2), when it was dropped.
SEEN = ByteStats(
    samples=31456,
    changes=76,
    ups=30,
    downs=46,
    unit_hops=76,
    top_rises=16,
    max_hop=1,
    minimum=0,
    maximum=5,
    distinct={0, 1, 2, 3, 4, 5},
)


def _like(**changed: object) -> ByteStats:
    made = ByteStats(**{name: getattr(SEEN, name) for name in SEEN.__dataclass_fields__})
    made.distinct = set(SEEN.distinct)
    for name, value in changed.items():
        setattr(made, name, value)
    return made


def _play(tracker: ChangeTracker, values: list[int], every: int, frame: int = 0) -> int:
    """One byte through ``values``, ``every`` snapshots apart. Returns the next frame."""
    ram = bytearray(4)
    for value in values:
        ram[0] = value
        for _ in range(every):
            ram[1] = (frame // 4) % 256  # something else moves every step
            tracker.observe(MemorySnapshot(frame, {"ram": bytes(ram)}))
            frame += 4
    return frame


def _played(values: list[int], every: int) -> ByteStats:
    """The same, as a tracker counts it."""
    tracker = ChangeTracker()
    _play(tracker, values, every)
    return tracker.stats("ram", 0)


def _kind(tracker: ChangeTracker) -> VariableKind | None:
    """What the classifier makes of the byte now."""
    found = {(c.offset, c.width): c.kind for c in find_candidates(tracker)}
    return found.get((0, 1))


def test_the_real_life_count_with_extra_lives_does_not_bounce() -> None:
    # By the sums it bounces, and its rises were not all to its top (T-1097's way out).
    assert SEEN.ups >= 4 and SEEN.downs < 2 * SEEN.ups and not lost_and_put_back(SEEN)
    assert one_at_a_time(SEEN)
    assert not lives_bounce(SEEN) and lives_doubt(SEEN) is None


def test_what_makes_a_count_one_at_a_time() -> None:
    assert SELDOM == 0.01
    # Every change by exactly one: a single hop of more, either way, and it is not.
    assert not one_at_a_time(_like(unit_hops=75))
    assert lives_bounce(_like(unit_hops=75))
    # Seldom: once in a hundred steps at the most.
    assert one_at_a_time(_like(samples=7600))  # just once in a hundred
    assert not one_at_a_time(_like(samples=7599))
    assert lives_bounce(_like(samples=7599))
    # Three values take two changes, so nothing is said in under two hundred steps.
    few = ByteStats(
        samples=199,
        changes=2,
        ups=1,
        downs=1,
        unit_hops=2,
        minimum=1,
        maximum=3,
        distinct={1, 2, 3},
    )
    assert not one_at_a_time(few)
    few.samples = 200
    assert one_at_a_time(few)
    # Never on two values, or on a byte that has not moved.
    assert not one_at_a_time(_like(distinct={0, 1}, maximum=1))
    assert not one_at_a_time(ByteStats(samples=5000, minimum=3, maximum=3, distinct={3}))


def test_the_values_of_a_count_lie_next_to_each_other() -> None:
    # On the real game two bytes read 0, 1 and 255: one step either way of nothing, a
    # small number with a sign. Each change is "by one" (255 to 0 rolls over), and
    # they are as seldom as lives. They are no counts, and bounce as they did.
    sign = _like(distinct={0, 1, 255}, minimum=0, maximum=255)
    assert sign.unit_hops == sign.changes and not one_at_a_time(sign) and lives_bounce(sign)
    # As a tracker counts it.
    turned = _played([0, 1, 0, 255, 0, 1, 0, 255, 0, 1, 0, 255, 0, 1, 0, 255, 0], every=150)
    assert turned.unit_hops == turned.changes and turned.distinct == {0, 1, 255}
    assert turned.ups >= 4 and not one_at_a_time(turned) and lives_bounce(turned)
    # A count that rolls over its top leaves a gap as well.
    assert not one_at_a_time(_like(distinct={0, 1, 2, 254, 255}, minimum=0, maximum=255))
    # One value short of next to each other, and one over: only the whole run counts.
    assert one_at_a_time(_like(distinct={2, 3, 4, 5}, minimum=2, maximum=5))
    assert not one_at_a_time(_like(distinct={1, 3, 4, 5}, minimum=1, maximum=5))
    assert next_to_each_other(SEEN) and not next_to_each_other(sign)
    assert not next_to_each_other(ByteStats())  # a byte never seen has no values at all


# Two bytes of the real game the AI held for life counts beside the real one (the run
# of 3 Dec, seed 0): each reads 0, 1 and 255.
TOGGLES = ByteStats(
    samples=11704, changes=16, ups=8, downs=8, unit_hops=16, top_rises=8, distinct={0, 1, 255}
)
SIGNED = ByteStats(
    samples=11704,
    changes=39,
    ups=19,
    downs=20,
    wraps=15,
    unit_hops=31,
    max_hop=2,
    top_rises=19,
    distinct={0, 1, 255},
)


def test_from_nothing_up_to_255_is_no_life_put_back() -> None:
    for st in (TOGGLES, SIGNED):
        # By T-1097's reading every rise was "to its top" (255), one at a time lost.
        assert st.top_rises == st.ups and st.big_falls == 0 and len(st.distinct) == 3
        assert not lost_and_put_back(st)
        assert lives_bounce(st) and lives_doubt(st) == "bounces"
    # The real game's own count, put back to its top go after go, is one still (T-1097).
    real = ByteStats(samples=4911, changes=16, ups=6, downs=10, top_rises=6, distinct={0, 1, 2, 3})
    assert lost_and_put_back(real) and not lives_bounce(real)
    # And a byte walked through 0, 255, 0, 1 as a tracker counts it is not proposed.
    tracker = ChangeTracker()
    _play(tracker, [0, 255, 0, 255, 0, 1, 0, 255, 0, 255, 0, 255, 0, 255, 0], every=150)
    st = tracker.stats("ram", 0)
    assert st.distinct == {0, 1, 255} and st.ups >= 4
    assert not lost_and_put_back(st) and _kind(tracker) is not VariableKind.LIVES


def test_a_count_gained_as_often_as_lost_is_kept_and_a_weaver_is_not() -> None:
    # Lives as a good player has them: lost and gained in turn, a change every 150 steps.
    lives = _played([3, 4, 3, 4, 5, 4, 3, 4, 5, 4, 5, 4, 3, 4, 3, 2, 3, 4], every=150)
    assert lives.ups >= 4 and lives.downs < 2 * lives.ups
    assert lives.unit_hops == lives.changes and lives.big_falls == 0
    assert one_at_a_time(lives) and not lives_bounce(lives) and lives_doubt(lives) is None
    # The same walk every 20 steps is a lane, a cursor, a gauge: it bounces (T-864).
    lane = _played([3, 4, 3, 4, 5, 4, 3, 4, 5, 4, 5, 4, 3, 4, 3, 2, 3, 4], every=20)
    assert lane.unit_hops == lane.changes and lane.samples > 300
    assert not one_at_a_time(lane) and lives_bounce(lane) and lives_doubt(lane) == "bounces"
    # One jump of two among them, however seldom, and the sums decide as before.
    odd = _played([3, 4, 3, 4, 5, 4, 3, 4, 5, 4, 5, 3, 4, 3, 4, 3, 4, 3], every=150)
    assert odd.unit_hops == odd.changes - 1
    assert not one_at_a_time(odd) and lives_bounce(odd)


def test_what_bounced_before_still_bounces() -> None:
    # T-1097's own cases, as its test has them: the statistics name no hop by one.
    assert lives_bounce(
        ByteStats(samples=4911, changes=16, ups=6, downs=10, top_rises=5, distinct={0, 1, 2, 3})
    )
    # A short walk about a middle: too few steps to say it is seldom.
    tracker = ChangeTracker()
    ram = bytearray(4)
    for frame, value in enumerate([5, 6, 5, 4, 5, 6, 7, 6, 5, 6, 5, 6, 7, 6]):
        ram[0] = value
        tracker.observe(MemorySnapshot(frame, {"ram": bytes(ram)}))
    short = tracker.stats("ram", 0)
    assert short.unit_hops == short.changes and not one_at_a_time(short) and lives_bounce(short)
    # A switch, however seldom it is thrown.
    switch = _played([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0], every=200)
    assert not one_at_a_time(switch) and lives_bounce(switch)


def test_the_ai_does_not_change_its_mind_about_a_count_it_starts_to_gain() -> None:
    # Found as a life count while the AI still loses them: mostly down.
    tracker = ChangeTracker()
    frame = _play(tracker, [3, 2, 1, 0], every=150)
    tracker.expect_jump()  # the go ends and the app puts the game back
    frame = _play(tracker, [3, 2, 1], every=150, frame=frame)
    assert _kind(tracker) is VariableKind.LIVES
    knowledge = Knowledge("a game that hands out lives")
    propose_candidates(knowledge, find_candidates(tracker))
    (lives,) = [v for v in knowledge if (v.offset, v.kind) == (0, VariableKind.LIVES)]
    # Then it keeps them, and the game hands out more: up as often as down, and oftener.
    walk = [1, 2, 3, 4, 3, 4, 5, 4, 5, 6, 5, 6, 7, 6, 7, 8, 7, 8, 9, 8, 9, 10, 9, 10]
    _play(tracker, walk, every=150, frame=frame)
    st = tracker.stats("ram", 0)
    assert st.ups > st.downs and st.changes >= 2 * lives.judged  # enough for a rethink
    # The classifier, asked afresh, would not call it a life count: it is as it was.
    (fresh,) = [c for c in find_candidates(tracker) if (c.offset, c.width) == (0, 1)]
    assert fresh.kind is not VariableKind.LIVES and one_at_a_time(st) and fresh.by_one
    assert rethink_candidates(knowledge, find_candidates(tracker)) == ()
    kept = knowledge.get(lives.id)
    assert kept.kind is VariableKind.LIVES and not kept.rejected
    assert kept.evidence == lives.evidence and kept.judged == lives.judged


def _found_then(walk: list[int], every: int) -> tuple[Knowledge, ChangeTracker, str]:
    """A life count found while it is lost, and then ``walk``."""
    tracker = ChangeTracker()
    frame = _play(tracker, [3, 2, 1, 0], every=150)
    tracker.expect_jump()
    frame = _play(tracker, [3, 2, 1], every=150, frame=frame)
    knowledge = Knowledge("another game")
    propose_candidates(knowledge, find_candidates(tracker))
    (lives,) = [v for v in knowledge if (v.offset, v.kind) == (0, VariableKind.LIVES)]
    _play(tracker, walk, every=every, frame=frame)
    return knowledge, tracker, lives.id


def test_a_guess_that_is_no_such_count_is_rethought_as_before() -> None:
    # The same rises and falls every 20 steps: a lane. The AI changes its mind.
    walk = [1, 2, 3, 4, 3, 4, 5, 4, 5, 6, 5, 6, 7, 6, 7, 8, 7, 8, 9, 8, 9, 10, 9, 10]
    knowledge, tracker, at = _found_then(walk, every=20)
    (fresh,) = [c for c in find_candidates(tracker) if (c.offset, c.width) == (0, 1)]
    assert fresh.kind is not VariableKind.LIVES and not fresh.by_one
    (changed,) = rethink_candidates(knowledge, find_candidates(tracker))
    assert changed.id == at and knowledge.get(at).kind is fresh.kind
    # As seldom as lives, with one hop of two: rethought too.
    hops = [1, 2, 3, 4, 3, 4, 5, 4, 5, 6, 5, 6, 7, 6, 7, 8, 7, 8, 9, 8, 9, 11, 10, 11]
    knowledge, tracker, at = _found_then(hops, every=150)
    (fresh,) = [c for c in find_candidates(tracker) if (c.offset, c.width) == (0, 1)]
    assert fresh.kind is not VariableKind.LIVES and not fresh.by_one
    (changed,) = rethink_candidates(knowledge, find_candidates(tracker))
    assert changed.id == at and knowledge.get(at).kind is not VariableKind.LIVES
    # A guess of another kind on a byte that moves as lives do is rethought as any is.
    knowledge, tracker, at = _found_then(walk, every=150)
    knowledge.update(at, kind=VariableKind.HEALTH)
    (changed,) = rethink_candidates(knowledge, find_candidates(tracker))
    assert changed.id == at and knowledge.get(at).kind is not VariableKind.HEALTH
    # And a life count the AI has dropped comes back as the other kind, as before.
    knowledge, tracker, at = _found_then(walk, every=150)
    knowledge.reject(at, by=AI)
    (changed,) = rethink_candidates(knowledge, find_candidates(tracker))
    assert changed.id == at and not knowledge.get(at).rejected
    assert knowledge.get(at).kind is not VariableKind.LIVES
    # A life count still mostly down takes the classifier's fresh reasons, as before.
    knowledge, tracker, at = _found_then([0, 1, 0], every=150)
    (fresh,) = [c for c in find_candidates(tracker) if (c.offset, c.width) == (0, 1)]
    assert fresh.kind is VariableKind.LIVES and fresh.by_one
    knowledge.update(at, evidence=knowledge.get(at).evidence[:1], judged=1)  # other grounds
    (changed,) = rethink_candidates(knowledge, find_candidates(tracker))
    assert changed.id == at and changed.kind is VariableKind.LIVES
    assert changed.evidence == fresh.evidence and changed.judged == fresh.changes


def test_a_byte_that_only_rises_is_not_marked_a_count_as_lives_are() -> None:
    up = ChangeTracker()
    _play(up, [0, 1, 2, 3, 4, 5], every=150)
    (c,) = [c for c in find_candidates(up) if (c.offset, c.width) == (0, 1)]
    assert one_at_a_time(up.stats("ram", 0)) and not c.by_one  # it has never fallen


def test_what_the_classifier_says_of_other_counts_is_as_before() -> None:
    # A count that only ever goes up is progress, however seldom and by one.
    up = ChangeTracker()
    _play(up, [0, 1, 2, 3, 4, 5], every=150)
    assert _kind(up) is VariableKind.PROGRESS
    # A count gained as often as lost, never seen mostly down, is not proposed as a
    # life count: the classifier is as it was (letting it in made two signed bytes
    # of the real game life counts).
    gained = ChangeTracker()
    _play(gained, [3, 4, 3, 4, 5, 4, 3, 4, 5, 4, 5, 4, 3, 4, 3, 2, 3, 4], every=150)
    assert one_at_a_time(gained.stats("ram", 0)) and _kind(gained) is not VariableKind.LIVES
    # The same walk as the life count's, every 20 steps, is not seldom: no life count.
    lane = ChangeTracker()
    _play(lane, [3, 4, 3, 4, 5, 4, 3, 4, 5, 4, 5, 4, 3, 4, 3, 2, 3, 4], every=20)
    assert _kind(lane) is not VariableKind.LIVES
    # Up and down by more than one, as seldom as a life count: none either.
    jumps = ChangeTracker()
    _play(jumps, [3, 5, 3, 5, 7, 5, 3, 5, 7, 5, 7, 5, 3, 5, 3, 1, 3, 5], every=150)
    assert _kind(jumps) is not VariableKind.LIVES
