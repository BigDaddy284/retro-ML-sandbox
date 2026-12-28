"""T-1281: a rise over steps nobody looked at is not a rise straight after another.

On Boss's PC, 28 Dec, the app found Smash T.V.'s score and began to practise. In
practice it looks at the whole memory on one step in eight, and a score that goes up
every few steps has gone up at nearly every such look. That was counted as rising step
after step, as a clock does; after five minutes the real score was paid no more, and
190,000 steps were practised on values that move once a go.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from retro_ai_lab.emulator.fake.toy_hopper import LAYOUT
from retro_ai_lab.observation import ChangeTracker
from retro_ai_lab.observation.digits import NumberStats
from retro_ai_lab.observation.memory import MemorySnapshot
from retro_ai_lab.rewards.score_rises import in_jumps
from retro_ai_lab.training.episode import WHOLE_EVERY
from retro_ai_lab.understanding import Encoding, VariableKind
from retro_ai_lab.understanding.events import _place
from retro_ai_lab.understanding.variables import ROUND_LEAST, digit_score, pays_round
from tests.unit.services.test_every_score_rise_pays import _detector, _snapshot
from tests.unit.services.test_rewards import SURE
from tests.unit.training import test_going_back as going_back
from tests.unit.training.test_going_back import Lab, steps
from tests.unit.training.test_light_steps import a_go

lab = going_back.lab  # the practice game behind the real services (pytest fixture)
RAM = "ram"

# ---------------------------------------------------------------- the event detector


def test_rises_over_unseen_steps_are_counted_apart() -> None:
    detector, score = _detector()
    for frame in range(21):
        detector.observe(_snapshot(frame, 10 * frame), unseen=True)
    assert detector.rises(score) == (0, 0)  # they tell neither jumps nor a clock
    assert detector.rises_apart(score) == 20
    assert detector.rises_apart("nothing") == 0


def test_a_score_known_to_jump_stays_one() -> None:
    detector, score = _detector()
    for frame in range(24):
        detector.observe(_snapshot(frame, 10 * (frame // 2)))
    before = detector.rises(score)
    assert before == (11, 0) and in_jumps(*before)
    for frame in range(24, 124):
        detector.observe(_snapshot(frame, 10 * frame), unseen=True)
    assert detector.rises(score) == before
    assert detector.rises_apart(score) == 100


def test_an_unseen_rise_neither_joins_nor_begins_a_run() -> None:
    detector, score = _detector()
    detector.observe(_snapshot(0, 0))
    for n in range(1, 4):
        detector.observe(_snapshot(n, 10 * n))
    detector.observe(_snapshot(4, 40), unseen=True)  # would be the fourth of a run
    for n in range(5, 8):
        detector.observe(_snapshot(n, 10 * n))  # ... and the first of the next
    assert detector.rises(score) == (6, 0)
    detector.observe(_snapshot(8, 80))
    assert detector.rises(score) == (7, 4)


def test_falls_and_odd_sums_are_counted_wherever_they_come() -> None:
    detector, score = _detector()
    for frame, value in enumerate((50, 63, 20, 40)):
        detector.observe(_snapshot(frame, value), unseen=True)
    assert detector.falls(score) == 1 and detector.odd_rises(score) == 1


def test_a_guess_that_grows_takes_them_along() -> None:
    detector, score = _detector()
    k = detector._knowledge
    old = k.get(score)
    detector.observe(_snapshot(0, 0))
    detector.observe(_snapshot(1, 10), unseen=True)
    new = replace(old, encoding=Encoding.U16BE)
    detector._keep_watch(detector._watches[score], new)
    assert detector._rises_apart == {_place(new): 1}


def test_nothing_is_kept_of_a_value_that_is_gone() -> None:
    detector, score = _detector()
    detector.observe(_snapshot(0, 0))
    detector.observe(_snapshot(1, 10), unseen=True)
    assert detector.rises_apart(score) == 1
    detector._knowledge.remove(score)
    detector.observe(_snapshot(2, 20))
    assert not detector._rises_apart


# ---------------------------------------------------------------- digits and bytes


def _number(values: list[int], unseen: bool) -> NumberStats:
    s = NumberStats()
    for value in values:
        s.count(value, unseen=unseen)
    return s


JUMPS = [10 * (n // 2) for n in range(40)]  # goes up at every other look


def test_a_number_of_digits_is_judged_by_looks_a_step_apart() -> None:
    s = _number(JUMPS, unseen=False)
    assert (s.ups, s.ups_unseen, s.rises_in_a_row) == (19, 0, 0)
    found = digit_score(s)
    assert found is not None
    for n in range(100):
        s.count(1000 + 10 * n, unseen=True)
    assert (s.ups, s.ups_unseen, s.rises_in_a_row, s.round_rises) == (119, 100, 0, 119)
    assert digit_score(s) == found


def test_a_clock_is_not_hidden_among_unseen_rises() -> None:
    s = _number([10 * n for n in range(21)], unseen=False)
    assert s.rises_in_a_row == 20 and digit_score(s) is None
    for n in range(21, 200):
        s.count(10 * n, unseen=True)
    assert digit_score(s) is None


def test_digits_seen_to_rise_only_over_unseen_steps_are_no_score_yet() -> None:
    s = _number([10 * n for n in range(60)], unseen=True)
    assert s.ups == s.ups_unseen == 59 and digit_score(s) is None
    for n in range(2 * (ROUND_LEAST - 1)):  # seen to jump, one time too few
        s.count(1000 + 10 * (n // 2))
    assert s.ups - s.ups_unseen == ROUND_LEAST - 1 and digit_score(s) is None
    s.count(2000)
    assert digit_score(s) is not None


def test_a_run_of_unseen_looks_ends_the_run() -> None:
    s = _number([0, 10, 20, 30], unseen=False)
    s.count(40, unseen=True)
    for value in (50, 60, 70):
        s.count(value, unseen=False)
    assert s.rises_in_a_row == 0
    s.count(80, unseen=False)
    assert s.rises_in_a_row == 4


def test_a_sum_of_many_sums_is_not_held_to_carry_as_one() -> None:
    one, many = NumberStats(), NumberStats()
    for value in (190, 1170):  # 980 more: no sum of points, but several make it
        one.count(value)
        many.count(value, unseen=True)
    assert (one.uncarried, many.uncarried) == (1, 0)


def test_the_watch_passes_it_on() -> None:
    tracker = ChangeTracker()
    for n in range(6):
        ram = bytes([0, n % 10, (3 * n) % 10, 0])
        tracker.observe(MemorySnapshot(n, {RAM: ram}))
    tracker.watch_digits()
    assert len(tracker.digit_numbers())
    tracker.expect_unseen()
    tracker.observe(MemorySnapshot(6, {RAM: bytes([0, 9, 9, 0])}))
    assert all(s.ups_unseen == s.ups == 1 for _, s in tracker.digit_numbers())
    tracker.observe(MemorySnapshot(7, {RAM: bytes([1, 9, 9, 0])}))  # said of one look only
    assert all(s.ups_unseen == 1 for _, s in tracker.digit_numbers())


def _byte(steps_: list[int], unseen: bool) -> ChangeTracker:
    tracker = ChangeTracker()
    for frame, value in enumerate(steps_):
        if unseen:
            tracker.expect_unseen()
        tracker.observe(MemorySnapshot(frame, {RAM: bytes([value])}))
    return tracker


def test_a_byte_that_pays_round_is_judged_by_looks_a_step_apart() -> None:
    slow = [0, 0, 10, 10, 20, 20, 30, 30, 40, 40, 50, 50, 60]
    fast = [70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190]
    tracker = _byte(slow, unseen=False)
    assert slow.count(0) == 2 and pays_round(tracker.stats(RAM, 0))
    for frame, value in enumerate(fast):
        tracker.expect_unseen()
        tracker.observe(MemorySnapshot(100 + frame, {RAM: bytes([value])}))
    st = tracker.stats(RAM, 0)
    assert (st.ups, st.ups_unseen, st.rises_in_a_row) == (19, 13, 0) and pays_round(st)
    assert st.to_dict()["ups_unseen"] == 13
    region = tracker._regions[RAM]
    assert region.stats_at(np.array([0]))[0] == st


def test_a_byte_seen_to_rise_only_over_unseen_steps_pays_nothing_yet() -> None:
    values = [0, 10, 20, 40, 50, 70, 80, 100, 110, 130, 140]
    assert len(values) > ROUND_LEAST
    assert not pays_round(_byte(values, unseen=True).stats(RAM, 0))
    clock = _byte(values, unseen=False)  # rises at every look
    for frame in range(11):
        clock.expect_unseen()
        clock.observe(MemorySnapshot(50 + frame, {RAM: bytes([150 + 10 * frame])}))
    assert not pays_round(clock.stats(RAM, 0))


def test_a_byte_s_rise_after_unseen_steps_follows_none() -> None:
    tracker = _byte([0, 10], unseen=False)
    tracker.expect_unseen()
    tracker.observe(MemorySnapshot(5, {RAM: bytes([20])}))
    tracker.observe(MemorySnapshot(6, {RAM: bytes([30])}))
    assert tracker.stats(RAM, 0).rises_in_a_row == 0
    tracker.observe(MemorySnapshot(7, {RAM: bytes([40])}))
    assert tracker.stats(RAM, 0).rises_in_a_row == 1


def test_a_restore_is_no_look_over_unseen_steps() -> None:
    tracker = _byte([0, 10], unseen=False)
    tracker.expect_unseen()
    tracker.expect_jump()
    tracker.observe(MemorySnapshot(5, {RAM: bytes([50])}))
    tracker.observe(MemorySnapshot(6, {RAM: bytes([60])}))
    st = tracker.stats(RAM, 0)
    assert (st.ups, st.ups_unseen, st.rises_in_a_row) == (2, 0, 0)
    tracker.expect_unseen()
    tracker.reset()
    tracker.observe(MemorySnapshot(7, {RAM: bytes([0])}))
    tracker.observe(MemorySnapshot(8, {RAM: bytes([10])}))
    assert tracker.stats(RAM, 0).ups_unseen == 0


# ---------------------------------------------------------------- practice


def _heard(lab: Lab, light: bool, every: int, count: int) -> tuple[tuple[int, int], int]:
    """What is known of the score's rises after ``count`` steps of practice in which it
    went up on one step in ``every``."""
    knowledge = lab.discovery.knowledge
    assert knowledge is not None
    score = knowledge.propose(
        RAM, LAYOUT.score, encoding=Encoding.U16LE, kind=VariableKind.SCORE, evidence=SURE
    )
    r, practice = a_go(lab, lab.move(), light=light)
    for n in range(count):
        lab.game._set_u16(LAYOUT.score, 10 * (n // every))
        steps(r, 1)
    assert r.steps == count and sum(rose for rose, _ in practice.heard) == count // every - 1
    return lab.discovery.score_rises(score.id), lab.discovery.score_rises_apart(score.id)


def test_a_score_that_rises_often_is_not_taken_for_a_clock_in_practice(lab: Lab) -> None:
    seen, apart = _heard(lab, light=True, every=4, count=20 * WHOLE_EVERY)
    assert seen == (0, 0) and apart == 19  # at every look but the first
    low = lab.observation.tracker.stats(RAM, LAYOUT.score)
    assert low.ups_unseen > 0  # the change tracker was told as well


def test_where_every_step_is_looked_at_nothing_changes(lab: Lab) -> None:
    assert _heard(lab, light=False, every=4, count=80) == ((19, 0), 0)


@pytest.mark.parametrize("light", [False, True])
def test_a_clock_never_looks_like_jumps(lab: Lab, light: bool) -> None:
    seen, _ = _heard(lab, light=light, every=1, count=80)
    assert not in_jumps(*seen)
