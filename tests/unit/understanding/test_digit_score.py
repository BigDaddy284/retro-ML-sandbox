"""T-1136: a score held as decimal digits, one a byte, is found.

Boss's PC, 10 Dec: Smash T.V. holds the score on the screen in eight bytes, one
decimal digit each, highest first (00042560 is 0, 0, 0, 4, 2, 5, 6, 0 at
``ram[400..407]``), and the AI's guesses, a byte or a pair at a time, never
had it. Each digit alone climbs and drops to nought. The change tracker now
reads runs of digit bytes as numbers and the review takes one that behaves
like a score. Nothing about any game is named in the code.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.observation.diff import ChangeTracker
from retro_ai_lab.observation.digits import DigitRun, NumberStats, runs_in
from retro_ai_lab.observation.memory import MemorySnapshot
from retro_ai_lab.services import ConnectionService, DiscoveryService, ObservationService
from retro_ai_lab.understanding import Encoding, Evidence, Knowledge, VariableKind
from retro_ai_lab.understanding.variables import (
    DIGIT_VALUES,
    DIGITS,
    ROUND_RISES,
    adopt_digit_scores,
    digit_candidates,
    digit_score,
)
from tests.unit.services import test_discovery as discovery_tests

bus = discovery_tests.bus  # pytest fixtures: the practice console behind real services
connection = discovery_tests.connection
observation = discovery_tests.observation
discovery = discovery_tests.discovery

RAM = "ram"
SIZE = 1024
SCORE_AT = 400  # eight digits, highest first; a second player's eight after, all nought
NOISE_AT = 100
TIMER_AT = 600  # one digit counting down: no run
CLOCK_AT = 700  # two digits counting up a step at a time: a clock, no score


def digits_of(value: int, n: int = 8) -> list[int]:
    return [int(c) for c in f"{value:0{n}d}"]


def memory(score: int, step: int, rng: random.Random) -> bytes:
    ram = bytearray(SIZE)
    ram[SCORE_AT : SCORE_AT + 8] = bytes(digits_of(score))
    ram[NOISE_AT] = rng.randrange(256)
    ram[TIMER_AT] = 9 - step % 10
    ram[CLOCK_AT : CLOCK_AT + 2] = bytes(digits_of(step % 100, 2))
    return bytes(ram)


def scores(steps: int, seed: int = 1) -> list[int]:
    """A score as Smash T.V.'s probe saw it: sums of 10, 500 and 1,000 now and then,
    back to nought when a game starts again."""
    rng = random.Random(seed)
    out, score = [], 0
    for step in range(steps):
        if step and step % 300 == 0:
            score = 0  # a game over, and a new game
        elif rng.random() < 0.08:
            score += rng.choice((10, 10, 10, 500, 1000))
        out.append(score)
    return out


def fed(tracker: ChangeTracker, values: list[int], *, start: int = 0, seed: int = 2) -> None:
    rng = random.Random(seed)
    for step, value in enumerate(values, start=start):
        tracker.observe(MemorySnapshot(step, {RAM: memory(value, step, rng)}))


# ----------------------------------------------------------------- runs


def arrays(rows: dict[int, tuple[int, int, int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """changes, maximum, minimum for 32 bytes; ``rows`` sets some, the rest are 200."""
    changes = np.zeros(32, dtype=np.int64)
    maximum = np.full(32, 200, dtype=np.int64)
    minimum = np.full(32, 200, dtype=np.int64)
    for at, (c, hi, lo) in rows.items():
        changes[at], maximum[at], minimum[at] = c, hi, lo
    return changes, maximum, minimum


def test_neighbouring_digits_that_changed_are_one_run_with_its_noughts() -> None:
    # Bytes 10 to 17 hold a score 0000 47 0 0: 14 and 15 changed, 16 too, 17 never.
    rows = {at: (0, 0, 0) for at in range(10, 18)}
    rows.update({14: (5, 9, 0), 15: (9, 9, 0), 16: (12, 9, 0)})
    runs = runs_in(RAM, *arrays(rows))
    high = [r for r in runs if r.high_first]
    low = [r for r in runs if not r.high_first]
    # Highest first: the always-nought byte after the lowest digit, then the noughts in
    # front, eight digits in all.
    assert high == [DigitRun(RAM, 10, 8, True)]
    # Lowest first: the nought before byte 14, then the digits after it, up to 17.
    assert low == [DigitRun(RAM, 13, 5, False)]


def test_what_is_no_run() -> None:
    # One digit alone.
    assert runs_in(RAM, *arrays({5: (9, 9, 0), 6: (0, 0, 0)})) == []
    # Two digits with a byte above nine between them.
    assert runs_in(RAM, *arrays({5: (9, 9, 0), 6: (3, 40, 0), 7: (9, 9, 0)})) == []
    # Two that changed but one held more than nine.
    assert runs_in(RAM, *arrays({5: (9, 9, 0), 6: (9, 12, 0)})) == []
    # Two digits more than eight bytes apart are no number.
    far = {at: (0, 0, 0) for at in range(2, 14)}
    far.update({2: (4, 9, 0), 12: (4, 9, 0)})
    assert all(r.length <= 8 for r in runs_in(RAM, *arrays(far)))
    assert not any(r.start <= 2 and r.start + r.length > 12 for r in runs_in(RAM, *arrays(far)))


def test_a_run_reads_its_number_both_ways_round() -> None:
    data = bytes([0, 0, 0, 4, 2, 5, 6, 0, 77])
    assert DigitRun(RAM, 0, 8, True).read(data) == 42560
    assert DigitRun(RAM, 0, 8, False).read(data) == 6524000
    assert DigitRun(RAM, 1, 8, True).read(data) is None  # 77 is no digit
    assert DigitRun(RAM, 0, 8, True).encoding is Encoding.DIGITS_BE
    assert DigitRun(RAM, 0, 8, False).encoding is Encoding.DIGITS_LE


# ----------------------------------------------------------------- reading


def test_the_tracker_reads_runs_at_counted_transitions_only() -> None:
    t = ChangeTracker()
    fed(t, scores(200))
    assert t.watch_digits() > 0
    run = DigitRun(RAM, SCORE_AT, 8, True)
    numbers = dict(t.digit_numbers())
    assert run in numbers and numbers[run].samples == 0  # read from now on
    rng = random.Random(9)
    t.observe(MemorySnapshot(200, {RAM: memory(5000, 200, rng)}))
    t.observe(MemorySnapshot(201, {RAM: memory(5010, 201, rng)}))
    assert numbers[run].ups == 2 and numbers[run].last == 5010
    # A restore jumps back: moved past, not a fall.
    t.expect_jump()
    t.observe(MemorySnapshot(202, {RAM: memory(20, 202, rng)}))
    assert numbers[run].downs == 0 and numbers[run].last == 20 and numbers[run].samples == 2
    # A byte that is no digit breaks the number.
    broken = bytearray(memory(30, 203, rng))
    broken[SCORE_AT + 2] = 0xFF
    t.observe(MemorySnapshot(203, {RAM: bytes(broken)}))
    assert numbers[run].broken == 1
    # Reset: nothing is read.
    t.reset()
    assert t.digit_numbers() == []


# ----------------------------------------------------------------- the classifier


def stats(**kw: object) -> NumberStats:
    s = NumberStats()
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def test_a_number_that_rises_in_sums_is_a_score() -> None:
    # T-1136: at least DIGIT_VALUES values before a run is taken (it puts other guesses aside).
    many = {10 * i for i in range(DIGIT_VALUES)}
    good = stats(ups=24, downs=2, round_rises=24, rises_in_a_row=1, distinct=many)
    evidence = digit_score(good)
    assert evidence is not None
    kinds = [e.kind for e in evidence]
    assert kinds == [DIGITS, "mostly-up", "in-jumps", ROUND_RISES]
    assert sum(e.weight for e in evidence) == 6.5
    # Not every rise round: no round-rises, still a score.
    odd = stats(ups=24, downs=2, round_rises=23, rises_in_a_row=1, distinct=set(range(16)))
    assert [e.kind for e in digit_score(odd) or ()] == [DIGITS, "mostly-up", "in-jumps"]


@pytest.mark.parametrize(
    "why, kw",
    [
        ("too few rises", {"ups": 3}),
        # Not every rise round: where every one is, fewer values do (T-1146).
        (
            "too few values",
            {"distinct": {10 * i for i in range(DIGIT_VALUES - 1)}, "round_rises": 23},
        ),
        ("a byte no digit", {"broken": 1}),
        ("falls as often as it rises", {"downs": 13}),
        ("falls not to nought", {"downs": 4, "stray_falls": 2}),
        ("counts step after step", {"rises_in_a_row": 13}),
    ],
)
def test_what_is_no_score(why: str, kw: dict[str, object]) -> None:
    base: dict[str, object] = {
        "ups": 24,
        "downs": 2,
        "round_rises": 24,
        "rises_in_a_row": 1,
        "distinct": {10 * i for i in range(DIGIT_VALUES)},
    }
    assert digit_score(stats(**base)) is not None  # the base is a score; each change spoils it
    base.update(kw)
    assert digit_score(stats(**base)) is None, why


def test_falls_back_to_nought_are_games_starting_again() -> None:
    """A score falls only when a game starts again, to nought; a fall to anything else
    is counted apart (T-1136, the toy racer's flag beside its score's high byte)."""
    s = NumberStats()
    for v in (0, 120, 340, 0, 50, 40):
        s.count(v)
    assert s.downs == 2 and s.stray_falls == 1
    # One fall in STRAY_SHARE (and one in all) may miss nought; more is no score.
    many = {10 * i for i in range(DIGIT_VALUES)}
    for downs, stray, score in ((1, 1, True), (8, 2, True), (8, 3, False), (12, 12, False)):
        s = stats(
            ups=24, downs=downs, stray_falls=stray, round_rises=24, rises_in_a_row=1, distinct=many
        )
        assert (digit_score(s) is not None) is score, (downs, stray)


def test_the_tracker_gives_the_score_highest_first_and_not_the_clock() -> None:
    t = ChangeTracker()
    values = scores(1500)
    fed(t, values[:200])
    t.watch_digits()
    fed(t, values[200:], start=200)
    found = digit_candidates(t)
    assert [(c.region, c.offset, c.encoding, c.length) for c in found] == [
        (RAM, SCORE_AT, Encoding.DIGITS_BE, 8)
    ]
    (c,) = found
    assert c.kind is VariableKind.SCORE and c.width == 8
    assert ROUND_RISES in [e.kind for e in c.evidence]


def test_a_counter_with_a_flag_beside_it_is_no_score() -> None:
    """The toy racer, T-1136's first suite: its score's high byte counted 0, 1, 2 and the
    game-over flag after it went on and off, so the pair read 0, 10, 11, 20, 21 and back
    to nought: a run of digits rising in round sums. It held only a few values and put
    the real score aside; it is not taken."""
    t = ChangeTracker()
    rng = random.Random(3)
    step = 0
    for _game in range(30):
        for high, flag in ((0, 0), (1, 0), (2, 0), (2, 1)):
            for _ in range(rng.randrange(3, 9)):
                ram = bytearray(SIZE)
                ram[500], ram[501] = high, flag
                ram[499] = rng.randrange(10, 256)  # the score's low byte, binary
                t.observe(MemorySnapshot(step, {RAM: bytes(ram)}))
                step += 1
        if _game == 2:
            t.watch_digits()
    assert any(run.start == 500 and stats.ups >= 30 for run, stats in t.digit_numbers())
    assert digit_candidates(t) == ()


# ----------------------------------------------------------------- adopting


def candidate() -> tuple:
    t = ChangeTracker()
    values = scores(1500)
    fed(t, values[:200])
    t.watch_digits()
    fed(t, values[200:], start=200)
    return digit_candidates(t)


def test_the_run_is_taken_and_the_digits_give_way() -> None:
    k = Knowledge("arena")
    tens = k.propose(
        RAM, SCORE_AT + 6, kind=VariableKind.PROGRESS, evidence=[Evidence("t", "", 2.0)]
    )
    hundreds = k.propose(
        RAM, SCORE_AT + 5, kind=VariableKind.UNKNOWN, evidence=[Evidence("t", "", 1.0)]
    )
    other = k.propose(RAM, NOISE_AT, kind=VariableKind.UNKNOWN, evidence=[Evidence("t", "", 1.0)])
    added, dropped = adopt_digit_scores(k, candidate())
    assert {v.id for v in dropped} == {tens.id, hundreds.id}
    # Gone (an id may be given again, so by place and layout).
    assert not [
        v for v in k if v.encoding is Encoding.U8 and v.offset in (SCORE_AT + 5, SCORE_AT + 6)
    ]
    assert k.get(other.id).offset == NOISE_AT
    (score,) = added
    assert (score.region, score.offset, score.encoding, score.width) == (
        RAM,
        SCORE_AT,
        Encoding.DIGITS_BE,
        8,
    )
    assert score.kind is VariableKind.SCORE and k.best(VariableKind.SCORE) == k.get(score.id)
    snap = MemorySnapshot(0, {RAM: memory(42560, 0, random.Random(0))})
    assert k.get(score.id).decode(snap) == 42560
    # Taken once.
    again, gone = adopt_digit_scores(k, candidate())
    assert again == () and gone == ()


@pytest.mark.parametrize("say", ["confirm", "name", "reject", "reward"])
def test_a_guess_a_person_had_a_say_in_stands(say: str) -> None:
    k = Knowledge("arena")
    v = k.propose(RAM, SCORE_AT + 6, kind=VariableKind.PROGRESS, evidence=[Evidence("t", "", 2.0)])
    keep: frozenset[str] = frozenset()
    if say == "confirm":
        k.confirm(v.id)
    elif say == "name":
        k.update(v.id, name="Tens")
    elif say == "reject":
        k.reject(v.id)
    else:
        keep = frozenset({v.id})
    added, dropped = adopt_digit_scores(k, candidate(), keep)
    assert added == () and dropped == () and v.id in k


# ----------------------------------------------------------------- the real services


def test_through_the_review_the_digits_become_the_best_score(
    connection: ConnectionService,
    observation: ObservationService,
    discovery: DiscoveryService,
    bus: EventBus,
    caplog: pytest.LogCaptureFixture,
) -> None:
    connection.connect("fake", seed=3)
    t = observation.tracker
    t.reset()  # only the made-up memory from here
    values = scores(1500)
    fed(t, values[:200])
    discovery.review()  # the runs are read from here on
    fed(t, values[200:], start=200)
    with caplog.at_level("INFO", logger="retro_ai_lab.services.discovery"):
        discovery.review()
    k = discovery.knowledge
    assert k is not None
    best = k.best(VariableKind.SCORE)
    assert best is not None
    assert (best.region, best.offset, best.encoding, best.width) == (
        RAM,
        SCORE_AT,
        Encoding.DIGITS_BE,
        8,
    )
    # No guess of a single digit of it is left.
    assert not [
        v for v in k if v.region == RAM and SCORE_AT <= v.offset < SCORE_AT + 8 and v.id != best.id
    ]
    said = [r.getMessage() for r in caplog.records]
    assert any(
        line.startswith("The AI found the score held as decimal digits, one a byte: ram[400..407]")
        for line in said
    )
