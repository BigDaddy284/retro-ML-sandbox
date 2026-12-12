"""T-1156: a score written over three looks still rises in jumps.

On Boss's PC (12 Dec) Arkanoid's real score (digits at ram[880..885]) was still
refused after T-1154: every one of its rises was in a run of three. Its values
(0, 30, 70, 80, 160, 190, 230, 240) show each brick's points written in three parts
a look apart. A run of up to three rises is now a sum written in parts; and a score
rises in jumps while fewer than one rise in three is in a longer run, so a count of
the way gone (the practice racer) is still refused.
"""

from __future__ import annotations

from retro_ai_lab.observation.digits import IN_A_ROW_ONE_IN, WRITTEN_OVER, NumberStats
from retro_ai_lab.rewards.score_rises import RISES_IN_A_ROW, in_jumps
from retro_ai_lab.understanding.variables import digit_candidates, digit_score
from tests.unit.understanding.test_score_written_in_two import (
    AT,
    _detector,
    _snapshot,
    counted,
    fed,
)

# Each sum written in three parts a look apart (30, 40, 10), a look or more between.
IN_THREE = [0, 0, 30, 70, 80, 80, 80, 110, 150, 160, 160, 190, 230, 240, 240, 240]
IN_THREE += [270, 310, 320, 320, 350, 390, 400, 400]
STEADY = list(range(0, 630, 30))  # a count rising look after look


# ------------------------------------------------------------ criterion 1


def test_rises_in_threes_are_none_in_a_row() -> None:
    assert (WRITTEN_OVER, IN_A_ROW_ONE_IN, RISES_IN_A_ROW) == (3, 3, 3)
    s = counted(IN_THREE)
    assert (s.ups, s.rises_in_a_row) == (15, 0)


def test_a_fourth_rise_running_counts_the_whole_run() -> None:
    assert counted([0, 30, 70, 80]).rises_in_a_row == 0
    assert counted([0, 30, 70, 80, 110]).rises_in_a_row == 4
    assert counted([0, 30, 70, 80, 80, 110, 150, 160]).rises_in_a_row == 0  # broken
    s = counted(STEADY)
    assert (s.ups, s.rises_in_a_row) == (20, 20)


# ------------------------------------------------------------ criterion 2


def test_a_score_written_in_three_is_taken() -> None:
    (found,) = digit_candidates(fed(IN_THREE))
    assert found.offset == AT
    stats = dict(fed(IN_THREE).digit_numbers())
    assert all(s.rises_in_a_row == 0 for s in stats.values())


def test_a_count_step_after_step_is_not_taken() -> None:
    assert digit_candidates(fed(STEADY)) == ()


def test_the_detector_counts_the_score_in_three_in_jumps() -> None:
    detector, score = _detector()
    for frame, value in enumerate(IN_THREE):
        detector.observe(_snapshot(frame, value))
    assert detector.rises(score) == (15, 0)
    assert in_jumps(*detector.rises(score))
    detector, score = _detector()
    for frame, value in enumerate(STEADY):
        detector.observe(_snapshot(frame, value))
    assert not in_jumps(*detector.rises(score))


# ------------------------------------------------------------ criterion 3


def test_one_in_three_in_a_row_is_too_many() -> None:
    assert in_jumps(30, 9) and in_jumps(31, 10)
    assert not in_jumps(30, 10) and not in_jumps(20, 8)  # the racer early in a go


def test_the_digit_finder_asks_the_same_share() -> None:
    s = counted(IN_THREE)
    assert digit_score(s, nought=True) is not None
    s.rises_in_a_row = s.ups // IN_A_ROW_ONE_IN - 1  # 4 of 15
    assert digit_score(s, nought=True) is not None
    s.rises_in_a_row = s.ups // IN_A_ROW_ONE_IN  # 5 of 15: one in three
    assert digit_score(s, nought=True) is None


def test_a_mix_of_parts_and_long_runs() -> None:
    """Sums in parts with a run of the way gone among them: the long run is counted
    whole, and enough of them refuse the score."""
    s = NumberStats()
    for value in IN_THREE:
        s.count(value)
    for value in range(410, 460, 10):  # five rises running
        s.count(value)
    assert (s.ups, s.rises_in_a_row) == (20, 5)
    assert in_jumps(s.ups, s.rises_in_a_row)
    for value in range(470, 520, 10):
        s.count(value)
    assert (s.ups, s.rises_in_a_row) == (25, 10)
    assert not in_jumps(s.ups, s.rises_in_a_row)
