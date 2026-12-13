"""T-1163: a score guess of one byte grows into two when the byte above takes what it carries.

On the real game the test machines run, the row that pays each rise of the score paid
exactly 12 rises in every go while the game counted 16 to 18: the row's guess was one
byte of a score of two, 20 points a kill took it to 240, the next kill took it round
to 4, and a rise pays only past the go's best. The classifier judged the two bytes one
number from then on, but a guess was thought again only at its own width (T-1131 left
growing "for a later task": the watch of a guess that grew was made anew in mid-play
and took the score there for its start). The guess now grows, and its watch is kept.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import pytest

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.observation import ChangeTracker, MemorySnapshot
from retro_ai_lab.rewards.score_rises import RISES_SEEN, SCORE_RISES_ID
from retro_ai_lab.services import (
    ConnectionService,
    DiscoveryService,
    DiscoveryUpdated,
    RewardEarned,
    RewardService,
)
from retro_ai_lab.understanding import (
    Candidate,
    Encoding,
    EventDetector,
    EventKind,
    Evidence,
    GameEvent,
    Knowledge,
    VariableKind,
    find_candidates,
    propose_candidates,
    rethink_candidates,
)
from retro_ai_lab.understanding.knowledge import AI, INPUT_LINKED, Relationship
from retro_ai_lab.understanding.variables import ROUND_RISES
from tests.unit.services import test_found_score_pays_now as found_now
from tests.unit.services import test_rewards as base
from tests.unit.services.test_found_score_pays_now import Rises, _row, _started, _told

bus = found_now.bus  # the real services on the practice racer (pytest fixtures)
connection = found_now.connection
discovery = found_now.discovery
store = found_now.store
rewards = found_now.rewards
earned = base.earned

RAM = "ram"
PLAYED = Evidence("played", "Moved while the AI played.", 0.5)
PAIR = Evidence("16-bit", "Two bytes count together as one number.", 1.0)
ROUND = (
    Evidence(ROUND_RISES, "Goes up only by round amounts.", 3.0),
    Evidence("mostly-up", "Goes up, and falls only now and then.", 1.5),
)
SWINGS = (Evidence("changes", "A number that moves both ways.", 1.0),)
PROGRESS = (
    Evidence("rare", "Hardly ever changes.", 0.5),
    Evidence("few-values", "Only 3 different values seen.", 1.0),
    Evidence("mostly-up", "Nearly always goes up.", 1.0),
)


def pair(
    offset: int,
    kind: VariableKind = VariableKind.SCORE,
    evidence: tuple[Evidence, ...] = (*ROUND, PAIR),
    changes: int = 11,
) -> Candidate:
    return Candidate(RAM, offset, Encoding.U16LE, kind, evidence, changes)


def one_byte_score(k: Knowledge, offset: int = 6, judged: int = 10) -> str:
    """A score guess of the AI's own, one byte, with what another finding attached."""
    return k.propose(
        RAM, offset, kind=VariableKind.SCORE, evidence=(*ROUND, PLAYED), judged=judged
    ).id


# ------------------------------------------------------------ criterion 1


def test_a_one_byte_score_judged_the_low_byte_of_a_pair_takes_the_pairs_verdict() -> None:
    k = Knowledge("g")
    low = one_byte_score(k)
    # At once: the byte has changed 11 times against the 10 it was judged on.
    (changed,) = rethink_candidates(k, (pair(6),))
    assert changed.id == low and changed.encoding is Encoding.U16LE and changed.width == 2
    assert changed.kind is VariableKind.SCORE and changed.judged == 11
    assert [e.kind for e in changed.evidence] == [ROUND_RISES, "mostly-up", "16-bit", "played"]
    assert k.at(RAM, 6) == changed and len(list(k)) == 1
    # Grown, it is judged at its own width from then on: the same verdict changes nothing.
    assert rethink_candidates(k, (pair(6, changes=99),)) == ()


def test_it_takes_the_verdict_whatever_the_pair_is_judged() -> None:
    """The two bytes judged as one number go both ways: no score, and two bytes."""
    k = Knowledge("g")
    low = one_byte_score(k)
    (changed,) = rethink_candidates(k, (pair(6, VariableKind.UNKNOWN, (*SWINGS, PAIR)),))
    assert changed.id == low and changed.encoding is Encoding.U16LE
    assert changed.kind is VariableKind.UNKNOWN
    assert [e.kind for e in changed.evidence] == ["changes", "16-bit", "played"]


def test_the_ais_guess_on_the_byte_above_gives_way_with_its_unconfirmed_links() -> None:
    k = Knowledge("g")
    low = one_byte_score(k)
    high = k.propose(RAM, 7, kind=VariableKind.PROGRESS, evidence=PROGRESS, judged=3)
    other = k.propose(RAM, 9, kind=VariableKind.LIVES, evidence=PROGRESS)
    gone = k.set_relationship(
        Relationship(f"progress:{high.id}", f"setback:{other.id}", 2, 3, 4, 5)
    )
    kept = k.set_relationship(Relationship(f"up:{low}", f"setback:{other.id}", 2, 3, 4, 5))
    (changed,) = rethink_candidates(k, (pair(6),))
    assert changed.id == low and changed.width == 2
    assert k.at(RAM, 7) is None and [v.offset for v in k] == [6, 9]
    assert [r.id for r in k.relationships()] == [kept.id] and gone.id != kept.id


def test_a_guess_the_ai_dropped_on_the_byte_above_gives_way_too() -> None:
    k = Knowledge("g")
    low = one_byte_score(k)
    high = k.propose(RAM, 7, kind=VariableKind.FLAG, evidence=PROGRESS)
    k.reject(high.id, by=AI)
    (changed,) = rethink_candidates(k, (pair(6),))
    assert changed.id == low and changed.width == 2 and k.at(RAM, 7) is None


# ------------------------------------------------------------ criterion 2


@pytest.mark.parametrize(
    "kind",
    [
        VariableKind.POSITION,
        VariableKind.PROGRESS,
        VariableKind.LIVES,
        VariableKind.COUNTER,
        VariableKind.UNKNOWN,
    ],
)
def test_a_one_byte_guess_that_is_no_score_does_not_grow(kind: VariableKind) -> None:
    """The practice hopper's frame counter and level clock stay one byte (T-1131)."""
    k = Knowledge("g")
    v = k.propose(RAM, 6, kind=kind, evidence=(*PROGRESS, PLAYED), judged=10)
    assert rethink_candidates(k, (pair(6, changes=99),)) == ()
    assert k.get(v.id) == v


def test_a_sized_guess_keeps_its_width() -> None:
    k = Knowledge("g")
    v = k.propose(RAM, 6, encoding=Encoding.BCD_BE, kind=VariableKind.SCORE, length=3, judged=1)
    assert rethink_candidates(k, (pair(6, changes=99),)) == ()
    assert k.get(v.id) == v


@pytest.mark.parametrize("how", ["confirmed", "named", "told", "restarts"])
def test_a_persons_one_byte_score_does_not_grow(how: str) -> None:
    k = Knowledge("g")
    evidence: tuple[Evidence, ...] = (*ROUND, PLAYED)
    if how in ("told", "restarts"):
        evidence = (*evidence, Evidence(how, "Placed so.", 0.0))
    v = k.propose(
        RAM,
        6,
        kind=VariableKind.SCORE,
        evidence=evidence,
        name="Points" if how == "named" else "",
        judged=5,
    )
    high = k.propose(RAM, 7, kind=VariableKind.PROGRESS, evidence=PROGRESS)
    if how == "confirmed":
        k.confirm(v.id)
    before = (k.get(v.id), k.get(high.id))
    assert rethink_candidates(k, (pair(6, changes=99),)) == ()
    assert (k.get(v.id), k.get(high.id)) == before  # and the guess above is not taken


@pytest.mark.parametrize("say", ["confirm", "name", "reject", "reward", "wide"])
def test_where_a_person_had_a_say_in_the_guess_above_nothing_grows(say: str) -> None:
    k = Knowledge("g")
    low = one_byte_score(k)
    high = k.propose(RAM, 7, kind=VariableKind.PROGRESS, evidence=PROGRESS)
    keep: frozenset[str] = frozenset()
    if say == "confirm":
        k.confirm(high.id)
    elif say == "name":
        k.update(high.id, name="Level")
    elif say == "reject":
        k.reject(high.id)
    elif say == "reward":
        keep = frozenset({high.id})
    else:  # a number of its own that starts on the byte above: not a part of this one
        k.update(high.id, encoding=Encoding.U16LE)
    before = (k.get(low), k.get(high.id))
    assert rethink_candidates(k, (pair(6, changes=99),), keep) == ()
    assert (k.get(low), k.get(high.id)) == before


def test_a_reward_that_watches_the_score_byte_itself_does_not_hold_it() -> None:
    """The score row asks for every move of its guess: that guess is the one to grow."""
    k = Knowledge("g")
    low = one_byte_score(k)
    (changed,) = rethink_candidates(k, (pair(6),), frozenset({low}))
    assert changed.id == low and changed.width == 2


# ------------------------------------------------------------ criterion 3


def track(rows: Iterable[Sequence[int]], t: ChangeTracker | None = None) -> ChangeTracker:
    t = t or ChangeTracker()
    start = t.observed
    for i, row in enumerate(rows):
        t.observe(MemorySnapshot(start + i, {RAM: bytes([*row, 0, 0, 0])}))
    return t


def review(t: ChangeTracker, k: Knowledge) -> None:
    """What a review does with the guesses (T-916): propose, then think again."""
    candidates = find_candidates(t)
    propose_candidates(k, candidates)
    rethink_candidates(k, candidates)


def points(total: int, *, every: int = 5, by: int = 20, start: int = 0) -> list[list[int]]:
    """Looks at a score in bytes 0 and 1, low byte first, 20 more every fifth look."""
    rows, score = [], start
    for i in range(total):
        if i % every == every - 1:
            score += by
        rows.append([score & 0xFF, score >> 8])
    return rows


def test_through_the_tracker_a_score_that_passes_255_becomes_one_number_of_two_bytes() -> None:
    rows = points(60)  # 0 to 240: the byte above has not moved
    t = track(rows)
    k = Knowledge("g")
    review(t, k)
    first = k.at(RAM, 0)
    assert first is not None and first.encoding is Encoding.U8
    assert first.kind is VariableKind.SCORE and k.at(RAM, 1) is None
    more = points(60, start=240)  # 260 to 480: round once, the byte above taking the carry
    track(more, t)
    review(t, k)
    grown = k.get(first.id)
    assert grown.encoding is Encoding.U16LE and grown.kind is VariableKind.SCORE
    assert ROUND_RISES in {e.kind for e in grown.evidence}
    assert "16-bit" in {e.kind for e in grown.evidence}
    assert grown.decode(MemorySnapshot(0, {RAM: bytes([*more[-1], 0, 0, 0])})) == 480
    assert k.at(RAM, 1) is None and len(k.by_kind(VariableKind.SCORE)) == 1


def test_a_guess_that_grew_shrinks_again_only_once_its_changes_have_doubled() -> None:
    t = track(points(120))  # 0 to 480
    k = Knowledge("g")
    review(t, k)
    grown = k.at(RAM, 0)
    assert grown is not None and grown.encoding is Encoding.U16LE and grown.judged == 24

    def swings(looks: int, low: int = 128) -> list[list[int]]:
        """The low byte goes both ways by jumps, the high byte by itself."""
        rows = []
        for i in range(looks):
            if i % 4 == 0:
                low = (low + (37 if i % 8 else -53)) % 200 + 20
            rows.append([low, (i // 9) & 0xFF])
        return rows

    track(swings(80), t)  # 20 more changes of the low byte: 44 in all, not yet 48
    review(t, k)
    assert k.get(grown.id).encoding is Encoding.U16LE
    track(swings(400), t)
    review(t, k)
    now = k.get(grown.id)
    assert now.encoding is Encoding.U8 and now.kind is not VariableKind.SCORE


# ------------------------------------------------------------ criterion 4

SURE = (Evidence("test", "Planted.", 6.0),)


def look(frame: int, score: int, level: int = 0) -> MemorySnapshot:
    ram = bytearray(16)
    ram[4:6] = score.to_bytes(2, "little")
    ram[8] = level
    return MemorySnapshot(frame, {RAM: bytes(ram)})


def watched() -> tuple[Knowledge, EventDetector, str, str]:
    """A one-byte score guess at byte 4 and a level count at byte 8, both watched,
    every move of the score asked for (as the score row asks)."""
    k = Knowledge("g")
    score = k.propose(RAM, 4, kind=VariableKind.SCORE, evidence=SURE)
    level = k.propose(RAM, 8, kind=VariableKind.PROGRESS, evidence=SURE)
    detector = EventDetector(k)
    detector.ask([score.id])
    return k, detector, score.id, level.id


def to_240(detector: EventDetector, level: int = 1) -> int:
    """Twelve kills of 20, then one more that takes the byte round to 4 (260), a
    still look after each. Returns the next frame."""
    frame = 0
    for value in range(0, 280, 20):
        for _ in range(2):
            detector.observe(look(frame, value, level if value else 0))
            frame += 1
    return frame


def grow(k: Knowledge, score: str) -> None:
    (changed,) = rethink_candidates(k, (pair(4, evidence=(*SURE, PAIR)),))
    assert changed.id == score and changed.width == 2


def test_the_watch_of_a_guess_that_grew_is_kept() -> None:
    k, detector, score, _ = watched()
    frame = to_240(detector)
    assert detector.rises(score) == (12, 0) and detector.falls(score) == 1  # the roll-over
    moved = detector.moved
    grow(k, score)
    # The look that first reads the wider number: no event, no rise, no fall.
    assert detector.observe(look(frame, 260, 1)) == ()
    assert detector.rises(score) == (12, 0) and detector.falls(score) == 1
    assert detector.odd_rises(score) == 0 and detector.moved == moved
    # The next rise is judged from the full number.
    (up,) = detector.observe(look(frame + 1, 280, 1))
    assert (up.kind, up.variable_id, up.before, up.after) == (EventKind.UP, score, 260, 280)
    assert detector.rises(score) == (13, 0) and detector.falls(score) == 1
    # Its usual gain is kept: a rise of five times it is a jump, the first after growing.
    events = detector.observe(look(frame + 2, 380, 1))
    assert [e.kind for e in events] == [EventKind.UP, EventKind.SCORE_GAIN]


def test_a_roll_over_of_the_low_byte_is_then_a_rise() -> None:
    k, detector, score, _ = watched()
    frame = to_240(detector)
    grow(k, score)
    detector.observe(look(frame, 260, 1))
    for step, value in enumerate(range(280, 540, 20), 1):  # past 511: round again
        (up,) = detector.observe(look(frame + step, value, 1))
        assert up.kind is EventKind.UP and up.after == value
    assert detector.falls(score) == 1


def test_where_it_began_is_kept_so_the_game_starting_over_is_still_seen() -> None:
    k, detector, score, level = watched()
    frame = to_240(detector)
    grow(k, score)
    detector.observe(look(frame, 260, 1))
    events = detector.observe(look(frame + 1, 0, 0))  # the game starts over
    resets = [e for e in events if e.kind is EventKind.RESET]
    assert len(resets) == 1 and set(resets[0].variables) == {score, level}


def test_the_lowest_it_was_seen_at_is_kept_too() -> None:
    """A watch made anew in mid-play began at 60; the score's start is the lowest it
    was seen at (T-1022), kept by place, and the place is read another way now."""
    k, detector, score, level = watched()
    for frame, value in enumerate((0, 20, 40, 60)):
        detector.observe(look(frame, value, 1 if value else 0))
    k.support(score, PLAYED)  # the review sees more of it: a new watch, begun at 60
    frame = 4
    for value in range(60, 280, 20):
        detector.observe(look(frame, value, 1))
        frame += 1
    grow(k, score)
    detector.observe(look(frame, 260, 1))
    events = detector.observe(look(frame + 1, 0, 0))  # the game starts over
    resets = [e for e in events if e.kind is EventKind.RESET]
    assert len(resets) == 1 and set(resets[0].variables) == {score, level}


def test_the_watch_is_kept_when_the_app_puts_the_game_back() -> None:
    k, detector, score, _ = watched()
    frame = to_240(detector)
    moved = detector.moved
    grow(k, score)
    detector.rebase(look(frame, 200, 1))  # put back to an earlier moment of the go
    assert detector.moved == moved and detector.rises(score) == (12, 0)
    events = detector.observe(look(frame + 1, 300, 1))  # five times the usual gain
    assert [e.kind for e in events] == [EventKind.UP, EventKind.SCORE_GAIN]
    assert events[0].before == 200


def test_a_guess_that_changed_another_way_has_its_watch_made_anew_as_before() -> None:
    k, detector, score, _ = watched()
    frame = to_240(detector)
    moved = detector.moved
    k.support(score, PLAYED)  # the review sees more of it: no growing
    assert detector.observe(look(frame, 4, 1)) == ()
    assert detector.moved == moved - 1
    events = detector.observe(look(frame + 1, 104, 1))
    assert [e.kind for e in events] == [EventKind.UP]  # no usual gain to call it a jump by


def test_a_width_a_person_set_makes_the_watch_anew() -> None:
    """A person says the value is two bytes long: another value, as before (T-1021)."""
    k, detector, score, _ = watched()
    frame = to_240(detector)
    moved = detector.moved
    k.correct(score, encoding=Encoding.U16LE)
    assert detector.observe(look(frame, 260, 1)) == ()
    assert detector.moved == moved - 1 and detector.rises(score) == (0, 0)


def test_a_guess_that_grew_into_another_kind_has_its_watch_made_anew() -> None:
    k, detector, score, _ = watched()
    frame = to_240(detector)
    moved = detector.moved
    (changed,) = rethink_candidates(k, (pair(4, VariableKind.PROGRESS, (*SURE, PAIR)),))
    assert changed.id == score and changed.kind is VariableKind.PROGRESS
    assert detector.observe(look(frame, 260, 1)) == ()
    assert detector.moved == moved - 1


# ------------------------------------------------------------ criterion 5

SPARE = 200  # bytes the practice racer does not use


def _memory(score: int) -> MemorySnapshot:
    ram = bytearray(256)
    ram[SPARE : SPARE + 2] = score.to_bytes(2, "little")
    return MemorySnapshot(score, {RAM: bytes(ram)})


def _paid(earned: list[RewardEarned]) -> int:
    return sum(1 for e in earned if SCORE_RISES_ID in e.behaviour_ids)


@pytest.mark.parametrize("grows", [True, False])
def test_the_score_row_pays_past_the_roll_over_once_its_guess_has_grown(
    grows: bool,
    rewards: RewardService,
    connection: ConnectionService,
    discovery: DiscoveryService,
    bus: EventBus,
    earned: list[RewardEarned],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = Rises(discovery, monkeypatch)
    k = _started(connection, discovery, bus, goes=2)
    mine = k.propose(RAM, SPARE, kind=VariableKind.SCORE, evidence=(*ROUND, PLAYED), judged=10)
    seen.seen[mine.id] = (RISES_SEEN, 0)  # risen in jumps, as the detector has counted
    _told(bus, mine)
    assert _row(rewards) == mine.id
    detector = EventDetector(k)
    detector.ask([mine.id])

    def play(score: int) -> None:
        events: tuple[GameEvent, ...] = detector.observe(_memory(score))
        bus.publish(DiscoveryUpdated((), (), events, ()))

    earned.clear()
    for score in range(0, 280, 20):  # twelve kills, and one that takes the byte round
        play(score)
    assert _paid(earned) == 12
    if grows:
        (changed,) = rethink_candidates(k, (pair(SPARE),), frozenset({mine.id}))
        assert changed.id == mine.id
        _told(bus, changed)
        assert _row(rewards) == mine.id  # the row still follows it
    play(260)  # the look that first reads the wider number
    assert _paid(earned) == 12
    play(280)
    play(300)
    assert _paid(earned) == (14 if grows else 12)


def test_the_guess_keeps_what_the_input_link_found() -> None:
    k = Knowledge("g")
    v = k.propose(
        RAM,
        6,
        kind=VariableKind.SCORE,
        evidence=(*ROUND, PLAYED, Evidence(INPUT_LINKED, "Moves with b.", 1.0)),
        judged=10,
    )
    (changed,) = rethink_candidates(k, (pair(6),))
    assert changed.id == v.id
    assert [e.kind for e in changed.evidence][-2:] == ["played", INPUT_LINKED]
