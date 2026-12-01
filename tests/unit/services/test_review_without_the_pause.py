"""T-1088: the review of the AI's guesses costs the AI's step less.

Boss's log of 1 Dec (Smash T.V., 90 minutes): every ten seconds or so the AI's
step waited about a second while the discovery service reviewed its guesses
(454 reviews, median 956 ms, longest 3.8 s). The review announced twice (the
doubts on their own, then the whole review), so every listener rebuilt its
suggestions twice; each rebuild asked for the believed guesses again and
again, and each answer sorted every guess; and the doubts asked the change
tracker for each guess's statistics one by one although the review had just
built them all. Now the believed guesses are kept until the knowledge
changes, the review announces once, and the statistics are built once. Each
part of the review is timed for the log.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from retro_ai_lab.core.events import EventBus
from retro_ai_lab.core.worklog import app_work
from retro_ai_lab.emulator.fake import FakeEmulatorAdapter
from retro_ai_lab.emulator.fake.toy_racer import BUTTONS, LAYOUT
from retro_ai_lab.emulator.registry import default_registry
from retro_ai_lab.observation.diff import ChangeTracker
from retro_ai_lab.services import (
    ConnectionService,
    DiscoveryService,
    DiscoveryUpdated,
    ObservationService,
)
from retro_ai_lab.understanding import (
    Confidence,
    Encoding,
    Evidence,
    Knowledge,
    Variable,
    VariableKind,
)
from retro_ai_lab.understanding.knowledge import (
    BELIEVED_PER_KIND,
    INPUT_LINKED,
    MOVER,
    belief_rank,
    is_mover,
)

BY_NAME = {b.name: b for b in BUTTONS}


# ------------------------------------------------------------- believed guesses


def _old_believed(
    k: Knowledge,
    at_least: Confidence = Confidence.LOW,
    *,
    regions: tuple[str, ...] | None = None,
    per_kind: int = BELIEVED_PER_KIND,
) -> tuple[Variable, ...]:
    """``Knowledge.believed`` as it was before T-1088: worked out at every call."""
    wanted = None if regions is None else frozenset(regions)
    candidates = [
        (i, v)
        for i, v in enumerate(k)
        if not v.rejected and at_least <= v.confidence and (wanted is None or v.region in wanted)
    ]
    candidates.sort(key=lambda item: belief_rank(item[1]))
    seats: dict[tuple[VariableKind, bool], int] = {}
    chosen = []
    for item in candidates:
        role = (item[1].kind, is_mover(item[1]))
        if seats.get(role, 0) < per_kind:
            seats[role] = seats.get(role, 0) + 1
            chosen.append(item)
    chosen.sort()
    return tuple(v for _, v in chosen)


_KINDS = [
    VariableKind.SCORE,
    VariableKind.LIVES,
    VariableKind.PROGRESS,
    VariableKind.POSITION,
    VariableKind.FLAG,
]
_EVIDENCE = [
    Evidence("monotonic", "Only ever goes up.", 2.0),
    Evidence("rare", "Changes rarely.", 1.5),
    Evidence(MOVER, "Moves like a thing on the screen.", 1.0),
    Evidence(INPUT_LINKED, "Moves with the buttons.", 2.0),
    Evidence("doubt", "A doubt.", 0.0),
]

_writes = st.lists(
    st.tuples(
        st.sampled_from(["propose", "support", "reject", "confirm", "kind", "remove"]),
        st.integers(0, 40),
        st.sampled_from(_KINDS),
        st.sampled_from(_EVIDENCE),
        st.sampled_from(["ram", "wram"]),
    ),
    min_size=1,
    max_size=60,
)


def _write(k: Knowledge, op: str, n: int, kind: VariableKind, e: Evidence, region: str) -> None:
    ids = [v.id for v in k]
    if op == "propose":
        if k.at(region, n) is None:
            k.propose(region, n, kind=kind, evidence=(e,))
        return
    if not ids:
        return
    var_id = ids[n % len(ids)]
    if op == "support":
        k.support(var_id, e)
    elif op == "reject":
        k.reject(var_id, by="the AI")
    elif op == "confirm":
        k.confirm(var_id)
    elif op == "kind":
        k.update(var_id, kind=kind)
    else:
        k.remove(var_id)


def _asks(k: Knowledge) -> Iterator[tuple[tuple[Variable, ...], tuple[Variable, ...]]]:
    """What the knowledge answers now, against what the old way answers."""
    for at_least in (Confidence.LOW, Confidence.MEDIUM):
        for regions in (None, ("ram",)):
            for per_kind in (1, 3, BELIEVED_PER_KIND):
                yield (
                    k.believed(at_least, regions=regions, per_kind=per_kind),
                    _old_believed(k, at_least, regions=regions, per_kind=per_kind),
                )


@settings(max_examples=150, deadline=None)
@given(_writes)
def test_believed_answers_as_it_did_after_every_write(
    writes: list[tuple[str, int, VariableKind, Evidence, str]],
) -> None:
    k = Knowledge("game")
    for write in writes:
        _write(k, *write)
        for new, old in _asks(k):
            assert new == old
        # Asked twice between writes, the same answer.
        assert [new for new, _ in _asks(k)] == [new for new, _ in _asks(k)]


def test_the_guesses_are_ranked_once_between_two_writes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    k = Knowledge("game")
    for offset in range(30):
        k.propose("ram", offset, kind=_KINDS[offset % 5], evidence=(_EVIDENCE[offset % 4],))
    ranked: list[Any] = []
    real = Knowledge._ranked

    def counting(self: Knowledge, *args: Any) -> Any:
        ranked.append(args)
        return real(self, *args)

    monkeypatch.setattr(Knowledge, "_ranked", counting)
    first = k.believed()
    k.offered()  # two other seat counts, the same ranking
    k.believed(per_kind=1)
    assert k.believed() is first  # kept, not worked out again
    assert len(ranked) == 1
    k.believed(Confidence.MEDIUM)  # another level is ranked of its own
    k.believed(regions=["ram"])
    assert len(ranked) == 3
    k.support(next(iter(k)).id, _EVIDENCE[0])  # a write: everything is worked out afresh
    after = k.believed()
    assert after is not first and len(ranked) == 4
    assert after == _old_believed(k)


def test_a_wrong_seat_count_is_still_refused() -> None:
    k = Knowledge("game")
    k.propose("ram", 0, kind=VariableKind.SCORE)
    k.believed()
    with pytest.raises(Exception, match="per_kind"):
        k.believed(per_kind=0)


# ------------------------------------------------------------------- the review


@pytest.fixture
def bus() -> EventBus:
    return EventBus(on_error=lambda exc, event, handler: (_ for _ in ()).throw(exc))


@pytest.fixture
def lab(bus: EventBus) -> tuple[ConnectionService, ObservationService, DiscoveryService]:
    connection = ConnectionService(default_registry(), bus)
    observation = ObservationService(connection, bus)
    discovery = DiscoveryService(
        connection, observation, bus, review_every=10**9, experiment_every=None
    )
    return connection, observation, discovery


def _play(connection: ConnectionService, observation: ObservationService, frames: int) -> None:
    adapter = connection.adapter
    assert isinstance(adapter, FakeEmulatorAdapter)
    for i in range(frames):
        if adapter.game.state.game_over:
            held = [BY_NAME["start"]]
        else:
            held = [BY_NAME["up"]]
            if i % 90 in range(20, 24):
                held.append(BY_NAME["left"])
            if i % 130 in range(40, 44):
                held.append(BY_NAME["right"])
        connection.call(lambda a, held=held: a.set_input(held))
        connection.call(lambda a: a.advance_frames(1))
        observation.advance(1)


def _planted(
    lab: tuple[ConnectionService, ObservationService, DiscoveryService],
) -> tuple[Knowledge, Variable, Variable]:
    """A game played a while, with a lives guess that bounces and a sworn one that does."""
    connection, observation, discovery = lab
    connection.connect("fake", seed=2)
    k = discovery.knowledge
    assert k is not None
    _play(connection, observation, 600)

    def plant(offset: int, name: str) -> Variable:
        found = k.at("ram", offset)
        if found is None:
            found = k.propose("ram", offset, kind=VariableKind.LIVES, name=name)
        return k.update(found.id, kind=VariableKind.LIVES, name=name)

    bogus = plant(LAYOUT.lane, "Lane as lives")
    sure = plant(LAYOUT.lap, "Sworn lives")
    k.confirm(sure.id)
    return k, bogus, sure


def test_the_review_announces_once_with_its_doubts_and_questions(
    lab: tuple[ConnectionService, ObservationService, DiscoveryService],
    bus: EventBus,
    caplog: pytest.LogCaptureFixture,
) -> None:
    k, bogus, sure = _planted(lab)
    discovery = lab[2]
    seen: list[DiscoveryUpdated] = []
    bus.subscribe(DiscoveryUpdated, seen.append)
    caplog.set_level(logging.INFO, logger="retro_ai_lab.services.discovery")
    update = discovery.review()
    assert seen == [update]
    ids = [v.id for v in update.changed]
    assert bogus.id in ids  # doubted
    assert sure.id in ids  # questioned: the person's word is kept
    assert not k.get(bogus.id).rejected and k.get(sure.id).confirmed
    assert [q.var_id for q in discovery.questions] == [sure.id]
    assert "guesses change like no life count, progress or flag does" in caplog.text
    # The next review drops the doubted guess, again in one announcement.
    update = discovery.review()
    assert seen[1:] == [update] and k.get(bogus.id).rejected


def test_the_doubts_asked_on_their_own_still_announce(
    lab: tuple[ConnectionService, ObservationService, DiscoveryService],
    bus: EventBus,
) -> None:
    k, bogus, sure = _planted(lab)
    seen: list[DiscoveryUpdated] = []
    bus.subscribe(DiscoveryUpdated, seen.append)
    changed = lab[2].doubt_bouncing(frame=3)
    assert bogus.id in [v.id for v in changed]
    assert len(seen) == 1 and seen[0].changed == (*changed, k.get(sure.id))


def test_the_review_builds_the_statistics_once(
    lab: tuple[ConnectionService, ObservationService, DiscoveryService],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _planted(lab)
    calls: list[str] = []
    every = ChangeTracker.all_stats
    one = ChangeTracker.stats

    def all_stats(self: ChangeTracker) -> Any:
        calls.append("all")
        return every(self)

    def stats(self: ChangeTracker, region: str, offset: int) -> Any:
        calls.append("one")
        return one(self, region, offset)

    monkeypatch.setattr(ChangeTracker, "all_stats", all_stats)
    monkeypatch.setattr(ChangeTracker, "stats", stats)
    lab[2].review()
    assert calls == ["all"]


def test_the_doubts_judge_the_same_from_the_shared_statistics(
    lab: tuple[ConnectionService, ObservationService, DiscoveryService],
) -> None:
    """The review's doubts and the doubts on their own reach the same verdicts."""
    k, bogus, sure = _planted(lab)
    discovery = lab[2]
    tracker = lab[1].tracker
    alone, asked = discovery._doubt_bouncing(frame=None)
    assert [v.id for v in asked] == [sure.id]  # a new question
    k.update(bogus.id, evidence=k.get(bogus.id).evidence[:-1])  # take the doubt back
    shared, asked_shared = discovery._doubt_bouncing(stats_of=tracker.all_stats())
    assert [v.id for v in alone] == [v.id for v in shared]
    # The question stands; it is not new a second time, from either path.
    assert asked_shared == () and [q.var_id for q in discovery.questions] == [sure.id]


def test_a_guess_with_no_statistics_is_judged_as_before(
    lab: tuple[ConnectionService, ObservationService, DiscoveryService],
) -> None:
    """A guess in memory the tracker never saw is left alone, from either path."""
    connection, observation, discovery = lab
    connection.connect("fake", seed=2)
    k = discovery.knowledge
    assert k is not None
    _play(connection, observation, 50)
    k.propose("wram", 7, kind=VariableKind.LIVES, encoding=Encoding.U8)
    assert discovery._doubt_bouncing(stats_of=observation.tracker.all_stats()) == ((), ())
    assert discovery._doubt_bouncing() == ((), ())


def test_each_part_of_the_review_is_timed_for_the_log(
    lab: tuple[ConnectionService, ObservationService, DiscoveryService],
) -> None:
    _planted(lab)
    app_work.take_window()
    lab[2].review()
    timed = app_work.stats
    for part in (
        "review: statistics",
        "review: guesses",
        "review: doubts",
        "review: long look",
        "review: told",
    ):
        assert timed[part].count == 1, part
