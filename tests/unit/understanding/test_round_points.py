"""T-1130: points that come in round sums are the score.

A game's points are given in round sums (10, 20, 50, 100). A byte that rises
only by multiples of ten was guessed as progress when it rose rarely and held
few values, and the score the AI paid itself for was another value. These tests
drive made-up bytes and the practice games through the real change tracker.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pytest

from retro_ai_lab.emulator.fake import ToyHopper, ToyRacer
from retro_ai_lab.emulator.fake import toy_hopper as th
from retro_ai_lab.emulator.fake.toy_hopper import LAYOUT as HOPPER
from retro_ai_lab.observation import ChangeTracker, MemorySnapshot
from retro_ai_lab.understanding import (
    Candidate,
    Encoding,
    Knowledge,
    VariableKind,
    find_candidates,
    propose_candidates,
    rethink_candidates,
    variables,
)
from retro_ai_lab.understanding.variables import ROUND_LEAST, ROUND_RISES, pays_round

PAD = 3  # bytes of memory around the one being judged, never changing


def track(values: Iterable[int | Sequence[int]]) -> ChangeTracker:
    """A tracker fed one memory a step; an int is the first byte, a sequence the first bytes."""
    t = ChangeTracker()
    for i, v in enumerate(values):
        head = [v] if isinstance(v, int) else list(v)
        t.observe(MemorySnapshot(i, {"ram": bytes(head + [0] * PAD)}))
    return t


def hold(values: Iterable[int], steps: int = 12) -> list[int]:
    """Each value held for ``steps`` steps: a byte that changes rarely."""
    return [v for v in values for _ in range(steps)]


def candidate_at(t: ChangeTracker, offset: int = 0) -> Candidate | None:
    return next((c for c in find_candidates(t) if c.offset == offset), None)


def without_round(monkeypatch: pytest.MonkeyPatch, t: ChangeTracker) -> Candidate | None:
    """The verdict the classifier gives with the round rule taken out."""
    with monkeypatch.context() as m:
        m.setattr(variables, "pays_round", lambda st: False)
        return candidate_at(t)


# Three games of three kills, 20 points each, set back to nought at each game over.
GAMES = hold([0, 20, 40, 60] * 3 + [0])


# ------------------------------------------------------------ criterion 1


def test_the_tracker_counts_rises_by_a_multiple_of_ten() -> None:
    # 0->10 round, 10->30 round, 30->37 not, 37->47 round, 47->40 a fall,
    # 40->250 round (210), 250->4 a roll-over, 4->14 round, 14->4 a fall by ten.
    t = track([0, 10, 30, 37, 47, 40, 250, 4, 14, 4])
    st = t.stats("ram", 0)
    assert st.ups == 6 and st.round_rises == 5
    assert st.to_dict()["round_rises"] == 5
    assert t.stats("ram", 1).round_rises == 0  # a byte that never moved


def test_stats_at_and_stats_agree_on_round_rises() -> None:
    t = track([[0, 5], [20, 6], [40, 9], [60, 19], [0, 29]])  # byte 1: +1, +3, +10, +10
    region = t._regions["ram"]  # the arrays every byte's numbers are built from
    built = region.stats_at(np.array([0, 1]))
    assert [b.round_rises for b in built] == [3, 2]
    assert [region.stats(o).round_rises for o in (0, 1)] == [3, 2]


def test_the_tracker_counts_rises_straight_after_a_rise_and_a_restore_breaks_the_run() -> None:
    t = ChangeTracker()
    rows = [0, 20, 40, 40, 60, 80, 100, 90, 110]
    for i, v in enumerate(rows):
        if i == 5:
            t.expect_jump()  # 60 -> 80 is a restore: not counted, and 100 follows nothing
        t.observe(MemorySnapshot(i, {"ram": bytes([v, 0])}))
    st = t.stats("ram", 0)
    # rises: 0->20, 20->40 (in a row), 40->60, 80->100 (after the restore), 90->110
    assert (st.ups, st.rises_in_a_row) == (5, 1)
    assert st.to_dict()["rises_in_a_row"] == 1
    region = t._regions["ram"]
    assert region.stats_at(np.array([0]))[0].rises_in_a_row == 1


# ------------------------------------------------------------ criterion 2


def test_a_byte_rising_by_twenty_and_set_back_at_a_game_over_is_a_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t = track(GAMES)
    before = without_round(monkeypatch, t)
    # Guessed progress before T-1133; it rises by 20, not one, so it is no count now
    # (changed with Boss's word, 9 Dec).
    assert before is not None and before.kind is VariableKind.UNKNOWN
    c = candidate_at(t)
    assert c is not None and c.kind is VariableKind.SCORE and c.encoding is Encoding.U8
    assert [e.kind for e in c.evidence] == [ROUND_RISES, "mostly-up"]
    assert sum(e.weight for e in c.evidence) == pytest.approx(4.5)
    assert pays_round(t.stats("ram", 0))


@pytest.mark.parametrize(
    "values",
    [
        pytest.param(hold([0, 20, 40, 60]), id="three rises"),
        pytest.param(
            hold([0, 20, 40, 60, 67, 87, 107, 127, 0, 20, 40, 60, 80, 0]),
            id="one rise by seven in eleven",
        ),
        pytest.param(hold([0, 20] * 4 + [0]), id="two values"),
        pytest.param(hold([0, 20, 10, 0] * 4), id="falls oftener than it rises"),
        pytest.param([(10 * i) & 0xFF for i in range(80)], id="a clock by tens"),
        pytest.param(([0] * 12 + [20, 40, 60, 80, 0]) * 4, id="rises look after look"),
        pytest.param([0, 10, 20, 10] * 20, id="swings by tens every step"),
    ],
)
def test_what_misses_a_part_of_the_rule_keeps_its_verdict(
    values: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    t = track(values)
    assert not pays_round(t.stats("ram", 0))
    before = without_round(monkeypatch, t)
    after = candidate_at(t)
    assert after == before
    assert after is None or ROUND_RISES not in {e.kind for e in after.evidence}


def test_four_round_rises_are_enough_and_three_values() -> None:
    assert ROUND_LEAST == 4
    t = track(hold([0, 20, 40, 0, 20, 40]))  # rises 4, falls 1, values 3
    st = t.stats("ram", 0)
    assert (st.ups, st.round_rises, len(st.distinct)) == (4, 4, 3)
    assert pays_round(st)
    c = candidate_at(t)
    assert c is not None and c.kind is VariableKind.SCORE


def test_a_score_reached_at_the_first_rise_and_lost_as_often_is_still_a_score() -> None:
    # A poor player: one kill a game, the score set back each time; 100 points a kill.
    t = track(hold([0, 100, 0, 100, 0, 200, 0, 100, 0]))
    st = t.stats("ram", 0)
    assert st.ups == st.downs == 4
    c = candidate_at(t)
    assert c is not None and c.kind is VariableKind.SCORE


# ------------------------------------------------------------ criterion 3


def pair_games(top: int, games: int, by: int) -> list[list[int]]:
    """A 16-bit score, low byte first, rising by ``by`` to ``top`` and set back each game."""
    rows: list[list[int]] = []
    for _ in range(games):
        for s in range(0, top + 1, by):
            rows += [[s & 0xFF, s >> 8]] * 6
    rows += [[0, 0]] * 6
    return rows


def test_two_bytes_whose_lower_rises_round_are_a_score() -> None:
    t = track(pair_games(top=1000, games=2, by=20))
    c = candidate_at(t)
    assert c is not None and c.kind is VariableKind.SCORE and c.encoding is Encoding.U16LE
    kinds = [e.kind for e in c.evidence]
    assert ROUND_RISES in kinds and "16-bit" in kinds
    plain = sum(w for w in (2.0, 1.0, 1.0))  # monotonic, irregular, 16-bit: a pair before
    assert sum(e.weight for e in c.evidence) > plain


def test_a_pair_set_back_too_often_to_be_mostly_up_is_a_score_when_round(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 0, 100, 200, 300 (low 44: a roll-over) ... 800 (low 32), then nought again:
    # a fall of 32, not a roll-over, at every game over.
    t = track(pair_games(top=800, games=4, by=100))
    low = t.stats("ram", 0)
    assert not low.mostly_up and low.wraps >= 1
    before = without_round(monkeypatch, t)
    assert before is not None and before.encoding is Encoding.U16LE
    assert before.kind is VariableKind.UNKNOWN  # "a number that moves both ways"
    c = candidate_at(t)
    assert c is not None and c.encoding is Encoding.U16LE and c.kind is VariableKind.SCORE
    assert ROUND_RISES in {e.kind for e in c.evidence}


def test_a_pair_that_is_not_round_is_judged_as_before(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = []
    s = 0
    for i in range(400):
        s += 3 + i % 5  # rises by 3 to 7
        rows += [[s & 0xFF, (s >> 8) & 0xFF]] * 2
    t = track(rows)
    assert candidate_at(t) == without_round(monkeypatch, t)


# ------------------------------------------------------------ criterion 4


def scores_side_by_side() -> ChangeTracker:
    """Bytes 0-1: a 16-bit value rising by 2 to 7 (not round). Byte 3: points by 20."""
    rows = []
    s = 0
    for i, points in enumerate(GAMES * 3):
        if i % 2 == 0:
            s = (s + 2 + i % 6) & 0xFFFF
        rows.append([s & 0xFF, s >> 8, 0, points])
    return track(rows)


def test_a_round_score_is_the_best_score_guess_and_the_one_offered() -> None:
    t = scores_side_by_side()
    k = Knowledge("g")
    propose_candidates(k, find_candidates(t))
    scores = {v.offset: v for v in k.by_kind(VariableKind.SCORE)}
    assert set(scores) == {0, 3} and scores[0].encoding is Encoding.U16LE
    best = k.best(VariableKind.SCORE)
    assert best is not None and best.offset == 3
    offered = [v for v in k.offered() if v.kind is VariableKind.SCORE]
    assert [v.offset for v in offered] == [3]


def test_a_progress_guess_of_a_round_byte_is_rethought_once_its_changes_have_doubled() -> None:
    t = track(GAMES)
    c = candidate_at(t)
    assert c is not None and c.kind is VariableKind.SCORE
    k = Knowledge("g")
    early = k.propose("ram", 0, kind=VariableKind.PROGRESS, judged=c.changes // 2 + 1)
    assert rethink_candidates(k, (c,)) == ()  # not doubled yet
    k.update(early.id, judged=c.changes // 2)
    (changed,) = rethink_candidates(k, (c,))
    assert changed.id == early.id and changed.kind is VariableKind.SCORE
    assert ROUND_RISES in {e.kind for e in changed.evidence}


@pytest.mark.parametrize("how", ["confirmed", "named"])
def test_a_persons_progress_is_not_rethought(how: str) -> None:
    t = track(GAMES)
    c = candidate_at(t)
    assert c is not None
    k = Knowledge("g")
    v = k.propose("ram", 0, kind=VariableKind.PROGRESS, name="Stage" if how == "named" else "")
    if how == "confirmed":
        k.confirm(v.id)
    assert rethink_candidates(k, (c,)) == ()
    assert k.get(v.id).kind is VariableKind.PROGRESS


# ------------------------------------------------------------ criterion 5


def drive_hopper(rounds: int) -> ChangeTracker:
    """The hopper played to each coin and to the flag, ``rounds`` times: the player is
    stood under a coin and jumps (10 points), then before the flag and walks (100)."""
    game = ToyHopper(0)
    t = ChangeTracker()
    frame = 0

    def play(held: list[str], frames: int) -> None:
        nonlocal frame
        for _ in range(frames):
            game.step(held)
            frame += 1
            t.observe(MemorySnapshot(frame, {"ram": game.ram}))

    def place(x: int) -> None:
        ram = bytearray(game.snapshot())  # a test may write the layout; the app may not
        ram[HOPPER.x_low], ram[HOPPER.x_page], ram[HOPPER.x_sub] = x & 0xFF, x >> 8, 0
        ram[HOPPER.y], ram[HOPPER.y_sub] = th.GROUND_Y - th.PLAYER_H, 0
        ram[HOPPER.vx], ram[HOPPER.vy], ram[HOPPER.on_ground] = 0, 0, 1
        game.restore(bytes(ram))
        t.expect_jump()

    t.observe(MemorySnapshot(frame, {"ram": game.ram}))
    for _ in range(rounds):
        for col, _row in game.coins:
            place(col * th.TILE + 2)
            play([], 2)
            play(["a"], 4)
            play([], 40)
        place(th.FLAG_COL * th.TILE - 60)
        play(["right"], 80)
    return t


def test_the_hoppers_score_is_still_found_and_is_the_best_score_guess() -> None:
    t = drive_hopper(2)
    st = t.stats("ram", HOPPER.score)
    assert st.ups >= ROUND_LEAST and st.round_rises == st.ups  # coins and flags: 10 and 100
    k = Knowledge("g")
    propose_candidates(k, find_candidates(t))
    best = k.best(VariableKind.SCORE)
    assert best is not None and best.offset == HOPPER.score
    assert ROUND_RISES in {e.kind for e in best.evidence}


def test_the_racers_guesses_are_as_before(monkeypatch: pytest.MonkeyPatch) -> None:
    game = ToyRacer(seed=2)
    t = ChangeTracker()
    t.observe(MemorySnapshot(0, {"ram": game.ram}))
    for i in range(1, 900):
        game.step(["start"] if game.state.game_over else ["up"])
        t.observe(MemorySnapshot(i, {"ram": game.ram}))
    after = find_candidates(t)
    with monkeypatch.context() as m:
        m.setattr(variables, "pays_round", lambda st: False)
        before = find_candidates(t)
    assert after == before
