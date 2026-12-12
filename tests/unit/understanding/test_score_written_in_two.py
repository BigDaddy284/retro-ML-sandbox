"""T-1154: a score written over two looks still rises in jumps.

On Boss's PC (12 Dec) Arkanoid's real score (digits at ram[880..885]) was refused at
every review for one reason only: 11 of its 18 rises came straight after another.
Its values show why: 0, 30, 40, 70, 80, 120, 160, 170 ... the game writes each
brick's points in two parts a look apart. A score that counts step after step rises
at look after look for as long as it goes on. A rise now counts as straight after
another only in a run of more than two rises: then every rise of the run counts.
"""

from __future__ import annotations

from retro_ai_lab.observation.diff import ChangeTracker
from retro_ai_lab.observation.digits import WRITTEN_OVER, NumberStats
from retro_ai_lab.observation.memory import MemorySnapshot
from retro_ai_lab.rewards.score_rises import RISES_SEEN, in_jumps
from retro_ai_lab.understanding import Encoding, Knowledge, VariableKind
from retro_ai_lab.understanding.events import EventDetector
from retro_ai_lab.understanding.variables import digit_candidates, digit_score
from tests.unit.services.test_rewards import RAM, SURE

SIZE = 64
AT = 10  # four digits, highest first, the last a stored nought

# Each sum written in two parts a look apart, a look or more between sums.
IN_TWO = [0, 0, 30, 40, 40, 70, 80, 80, 80, 120, 160, 160, 170, 200, 200, 240, 280, 280]


def counted(values: list[int | None]) -> NumberStats:
    s = NumberStats()
    for value in values:
        s.count(value)
    return s


# ------------------------------------------------------------ criterion 1


def test_rises_in_pairs_are_none_in_a_row() -> None:
    assert WRITTEN_OVER >= 2  # T-1156: three
    s = counted(IN_TWO)
    assert (s.ups, s.rises_in_a_row) == (10, 0)


def test_a_third_rise_running_counts_the_whole_run() -> None:
    assert counted([0, 10, 20]).rises_in_a_row == 0  # a sum written in two
    # T-1156: a run of three is a sum written in three; a fourth counts the whole run.
    assert counted([0, 10, 20, 30]).rises_in_a_row == 0
    assert counted([0, 10, 20, 30, 40]).rises_in_a_row == 4
    assert counted([0, 10, 20, 30, 40, 50]).rises_in_a_row == 5
    # Counting step after step: every rise.
    s = counted(list(range(0, 210, 10)))
    assert (s.ups, s.rises_in_a_row) == (20, 20)


def test_a_run_is_broken_by_a_look_without_a_rise() -> None:
    assert counted([0, 10, 20, 20, 30, 40]).rises_in_a_row == 0  # unchanged
    assert counted([0, 10, 20, 0, 30, 40]).rises_in_a_row == 0  # a fall
    assert counted([0, 10, 20, None, 30, 40, 50]).rises_in_a_row == 0  # no digit
    s = NumberStats()
    for value in (0, 10, 20):
        s.count(value)
    s.move_on(20)  # the game put back: what follows follows no rise of play
    for value in (30, 40):
        s.count(value)
    assert s.rises_in_a_row == 0


# ------------------------------------------------------------ criterion 2


def memory(value: int) -> bytes:
    ram = bytearray(SIZE)
    ram[AT - 1] = 0x40  # no digit
    ram[AT : AT + 3] = bytes(((value // 1000) % 10, (value // 100) % 10, (value // 10) % 10))
    ram[AT + 3] = 0  # always nought
    ram[AT + 4] = 0x40
    return bytes(ram)


def fed(values: list[int]) -> ChangeTracker:
    t = ChangeTracker()
    step = 0
    for go in range(2):
        if go:
            t.watch_digits()
            t.expect_jump()
        for value in values:
            t.observe(MemorySnapshot(step, {RAM: memory(value)}))
            step += 1
    return t


def test_a_score_written_in_two_is_taken() -> None:
    (found,) = digit_candidates(fed(IN_TWO))
    assert found.offset == AT
    stats = dict(fed(IN_TWO).digit_numbers())
    assert all(s.rises_in_a_row == 0 for s in stats.values())


def test_a_count_step_after_step_is_not() -> None:
    assert digit_candidates(fed(list(range(0, 600, 30)))) == ()


def test_the_old_count_would_have_refused_it() -> None:
    """What the PC saw: rises in pairs, counted the old way, are half in a row."""
    s = counted(IN_TWO)
    assert digit_score(s, nought=True) is not None
    s.rises_in_a_row = s.ups // 2 + 1
    assert digit_score(s, nought=True) is None


# ------------------------------------------------------------ criterion 3


def _snapshot(frame: int, score: int) -> MemorySnapshot:
    ram = bytearray(16)
    ram[4:6] = score.to_bytes(2, "little")
    return MemorySnapshot(frame, {RAM: bytes(ram)})


def _detector() -> tuple[EventDetector, str]:
    k = Knowledge("game")
    score = k.propose(
        RAM, 4, encoding=Encoding.U16LE, kind=VariableKind.SCORE, name="Score", evidence=SURE
    )
    return EventDetector(k), score.id


def test_the_detector_counts_the_score_in_two_in_jumps() -> None:
    detector, score = _detector()
    for frame, value in enumerate(IN_TWO):
        detector.observe(_snapshot(frame, value))
    assert detector.rises(score) == (10, 0)
    assert RISES_SEEN == 10 and in_jumps(*detector.rises(score))


def test_the_detector_still_counts_step_after_step() -> None:
    detector, score = _detector()
    for frame in range(21):
        detector.observe(_snapshot(frame, 10 * frame))
    assert detector.rises(score) == (20, 20)
    assert not in_jumps(*detector.rises(score))


def test_the_detector_run_is_broken_by_a_put_back() -> None:
    detector, score = _detector()
    for frame, value in enumerate((0, 10, 20)):
        detector.observe(_snapshot(frame, value))
    detector.rebase(_snapshot(3, 20))
    for frame, value in ((4, 30), (5, 40)):
        detector.observe(_snapshot(frame, value))
    assert detector.rises(score) == (4, 0)
