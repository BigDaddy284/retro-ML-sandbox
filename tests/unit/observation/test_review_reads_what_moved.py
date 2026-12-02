"""T-1093: the review reads only the bytes that moved.

Boss's log of 2 Dec (Smash T.V., 128 KB of work memory): after T-1090 and
T-1091 every review still held the AI's step 2.3 s, 1.4 s of it building the
statistics of all 131,072 bytes and 0.8 s looking through them for guesses,
though a byte that never changed is never a guess. The tracker's statistics are
now built when a byte is asked for, and the look for guesses, the census and a
go's start go through the bytes that moved.
"""

from __future__ import annotations

import numpy as np
import pytest

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.core.events import EventBus
from retro_ai_lab.emulator.registry import default_registry
from retro_ai_lab.observation import diff as diff_module
from retro_ai_lab.observation.diff import AllStats, ByteStats, ChangeTracker, moved_items
from retro_ai_lab.observation.memory import MemorySnapshot
from retro_ai_lab.services import ConnectionService, DiscoveryService, ObservationService
from retro_ai_lab.understanding import Evidence, VariableKind
from retro_ai_lab.understanding.variables import find_candidates

BIG = 128 * 1024


def _feed(tracker: ChangeTracker, frame: int, **regions: bytearray) -> None:
    tracker.observe(MemorySnapshot(frame, {k: bytes(v) for k, v in regions.items()}))


def _mixed() -> ChangeTracker:
    """Two regions: bytes that move in play, one changed once, one changed only by a
    restore, a stretch changed only by the game's load, and bytes that never change."""
    t = ChangeTracker()
    ram = bytearray(4096)
    vram = bytearray(300)
    frame = 0
    for step in range(40):
        frame += 4
        ram[0] = (ram[0] + 37) % 256  # a counter that goes round
        ram[1] = (ram[1] + (ram[0] < 37)) % 256  # its top byte
        ram[10] = step % 2  # a blinker
        ram[20] = 3 if step == 25 else ram[20]  # once
        vram[7] = (vram[7] + 5) % 256
        if step == 12:
            t.expect_jump()
            ram[30] = 99  # only the restore changes it
        if step == 30:
            for i in range(1000, 1000 + 2000):  # the game loads: passed over (T-1090)
                ram[i] = 0x55
        _feed(t, frame, ram=ram, vram=vram)
    assert t.loads == 1 and t.transitions == 40 - 1 - 2
    return t


# ---------------------------------------------------------------- the mapping


def test_every_byte_as_before_in_the_same_order() -> None:
    t = _mixed()
    every = t.all_stats()
    assert isinstance(every, AllStats)
    keys = [("ram", i) for i in range(4096)] + [("vram", i) for i in range(300)]
    assert list(every) == keys and len(every) == len(keys)
    for key in keys:
        assert every[key] == t.stats(*key), key
    assert every.get(("ram", 4096)) is None and every.get(("rom", 0)) is None
    assert ("ram", 4095) in every and ("ram", 4096) not in every and ("ram", -1) not in every
    assert "ram" not in every and ("ram", "0") not in every
    with pytest.raises(KeyError):
        every[("ram", 5000)]
    # Going through all of them is the same as asking for each.
    assert dict(t.all_stats().items()) == {key: t.stats(*key) for key in keys}
    assert list(t.all_stats().values()) == [t.stats(*key) for key in keys]
    assert t.all_stats() == {key: t.stats(*key) for key in keys}


def test_the_moved_bytes_are_those_that_changed() -> None:
    t = _mixed()
    moved = t.all_stats().moved()
    assert list(moved) == [("ram", 0), ("ram", 1), ("ram", 10), ("ram", 20), ("vram", 7)]
    for key, st in moved.items():
        assert st == t.stats(*key) and st.changes > 0
    # Changed only by a restore or a load: not moved, and as the tracker says.
    for key in [("ram", 30), ("ram", 1000), ("ram", 2999)]:
        assert key not in moved and t.all_stats()[key] == t.stats(*key)
        assert t.stats(*key).changes == 0 and len(t.stats(*key).distinct) == 2


def test_only_what_is_asked_for_is_built(monkeypatch: pytest.MonkeyPatch) -> None:
    t = _mixed()
    built: list[int] = []
    one = diff_module._RegionStats.stats
    many = diff_module._RegionStats.stats_at

    def stats(self: object, offset: int) -> ByteStats:
        built.append(1)
        return one(self, offset)  # type: ignore[arg-type]

    def stats_at(self: object, offsets: np.ndarray) -> list[ByteStats]:  # type: ignore[type-arg]
        built.append(len(offsets))
        return many(self, offsets)  # type: ignore[arg-type]

    monkeypatch.setattr(diff_module._RegionStats, "stats", stats)
    monkeypatch.setattr(diff_module._RegionStats, "stats_at", stats_at)
    every = t.all_stats()
    assert sum(built) == 5  # the moved bytes, at once
    first = every[("ram", 500)]
    assert every[("ram", 500)] is first and every[("ram", 0)] is every.moved()[("ram", 0)]
    assert sum(built) == 6
    list(every)  # the keys alone build nothing
    assert sum(built) == 6
    every.items()
    assert sum(built) == 4096 + 300


def test_statistics_of_an_older_moment_say_so() -> None:
    t = ChangeTracker()
    ram = bytearray(64)
    for frame in range(5):
        ram[0] = frame
        _feed(t, frame, ram=ram)
    every = t.all_stats()
    before = every[("ram", 0)]
    ram[3] = 9
    _feed(t, 5, ram=ram)
    # What was built is of its moment; what was not cannot be any more.
    assert every[("ram", 0)] is before and before.changes == 4
    assert every.moved() == {("ram", 0): before}
    with pytest.raises(ConfigurationError, match="ask the tracker for them again"):
        every[("ram", 3)]
    with pytest.raises(ConfigurationError):
        every.items()
    again = t.all_stats()
    assert again[("ram", 3)].changes == 1 and again[("ram", 0)].changes == 4
    t.reset()
    with pytest.raises(ConfigurationError):
        again[("ram", 4)]
    assert len(t.all_stats()) == 0


def test_moved_items_of_any_mapping() -> None:
    t = _mixed()
    plain = dict(t.all_stats().items())
    assert list(moved_items(plain)) == list(t.all_stats().moved().items())
    assert list(moved_items({})) == []


# ------------------------------------------------------------ the guesses


def _play(game: str, seed: int, steps: int) -> ChangeTracker:
    adapter = default_registry().create("fake", game=game, seed=seed)
    adapter.connect()
    buttons = list(adapter.buttons())
    regions = [(r.name, r.size) for r in adapter.memory_regions()]
    rng = np.random.default_rng(seed)
    t = ChangeTracker()
    adapter.save_state("start")
    for step in range(steps):
        held = [b for b in buttons if rng.random() < 0.3]
        adapter.set_input(held)
        adapter.advance_frames(4)
        if step % 97 == 96:
            adapter.load_state("start")
            t.expect_jump()
        t.observe(
            MemorySnapshot(
                step, {name: adapter.read_memory(name, 0, size) for name, size in regions}
            )
        )
    adapter.disconnect()
    return t


def _random_big(seed: int) -> ChangeTracker:
    """128 KB with 3,000 moving bytes: counters with their top bytes, flags, noise."""
    rng = np.random.default_rng(seed)
    t = ChangeTracker()
    ram = np.zeros(BIG, dtype=np.uint8)
    moving = rng.choice(BIG - 1, 3000, replace=False)
    counters = moving[:40]
    flags = moving[40:400]
    noise = moving[400:]
    for frame in range(400):
        for c in counters:
            before = ram[c]
            ram[c] = (int(ram[c]) + 37) % 256
            if ram[c] < before:
                ram[c + 1] = (int(ram[c + 1]) + 1) % 256  # a pair
        hit = flags[rng.random(len(flags)) < 0.01]
        ram[hit] ^= 1
        some = noise[rng.random(len(noise)) < 0.6]
        ram[some] = rng.integers(0, 256, len(some), dtype=np.uint8)
        if frame == 200:
            t.expect_jump()
            ram[5000:5100] = 7
        t.observe(MemorySnapshot(frame, {"ram": ram.tobytes()}))
    return t


@pytest.mark.parametrize(
    "tracker",
    [
        pytest.param(lambda: _play("racer", 3, 900), id="racer"),
        pytest.param(lambda: _play("hopper", 0, 900), id="hopper"),
        pytest.param(lambda: _random_big(1), id="big"),
        pytest.param(_mixed, id="mixed"),
    ],
)
def test_the_same_guesses_as_from_every_byte(tracker: object) -> None:
    t = tracker()  # type: ignore[operator]
    lazy = find_candidates(t)
    every = find_candidates(t, stats=dict(t.all_stats().items()))
    assert lazy == every and len(lazy) > 0
    assert find_candidates(t, stats=t.all_stats()) == every


def test_the_big_memory_has_pairs_and_flags() -> None:
    found = find_candidates(_random_big(1))
    assert any(c.width == 2 for c in found)
    assert any(c.kind is VariableKind.FLAG for c in found)


# -------------------------------------------------------------- the review


class Lab:
    """The discovery service on the practice racer, with a 128 KB memory of the
    test's own in which few bytes move."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.bus = EventBus(on_error=lambda exc, event, handler: (_ for _ in ()).throw(exc))
        self.connection = ConnectionService(default_registry(), self.bus)
        self.observation = ObservationService(self.connection, self.bus)
        self.discovery = DiscoveryService(
            self.connection, self.observation, self.bus, review_every=10**9, experiment_every=None
        )
        self.ram = bytearray(BIG)
        self.connection.connect("fake", seed=1)
        capture = self.observation._capture
        assert capture is not None
        monkeypatch.setattr(
            capture, "capture", lambda frame: MemorySnapshot(frame, {"ram": bytes(self.ram)})
        )
        self.observation.observe()

    def play(self, steps: int) -> None:
        for step in range(steps):
            for i in range(200, 260):
                self.ram[i] = (self.ram[i] + 1 + i % 3) % 256
            self.ram[90000] = (step // 50) % 2  # a switch
            self.ram[90002] = min(255, step // 40)  # something that climbs now and then
            if step % 23 == 0:
                self.ram[70000 + step % 400] ^= 1  # bytes that changed once or twice
            self.observation.advance(4)


def _outcome(lab: Lab) -> tuple[object, ...]:
    k = lab.discovery.knowledge
    assert k is not None
    guesses = sorted((v.region, v.offset, v.kind.value, v.width, len(v.evidence)) for v in k)
    return guesses, lab.discovery.census()


def test_a_review_builds_what_moved_and_what_guesses_sit_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lab = Lab(monkeypatch)
    k = lab.discovery.knowledge
    assert k is not None
    for offset in range(100_000, 100_300):  # guesses on bytes that never move
        k.propose("ram", offset, kind=VariableKind.PROGRESS, evidence=[Evidence("t", "", 1.0)])
    lab.play(300)
    built: list[int] = []
    one = diff_module._RegionStats.stats
    many = diff_module._RegionStats.stats_at

    def stats(self: object, offset: int) -> ByteStats:
        built.append(1)
        return one(self, offset)  # type: ignore[arg-type]

    def stats_at(self: object, offsets: np.ndarray) -> list[ByteStats]:  # type: ignore[type-arg]
        built.append(len(offsets))
        return many(self, offsets)  # type: ignore[arg-type]

    monkeypatch.setattr(diff_module._RegionStats, "stats", stats)
    monkeypatch.setattr(diff_module._RegionStats, "stats_at", stats_at)
    lab.discovery.review()
    moved = len(lab.observation.tracker.all_stats().moved())
    built.clear()
    lab.discovery.review()
    assert 62 <= moved < 100
    assert moved <= sum(built) <= moved + len(k) + 10  # nowhere near 131,072
    built.clear()
    lab.discovery.census()
    lab.discovery.begin_go()
    assert sum(built) == 2 * moved


def test_a_review_comes_out_as_with_every_byte(monkeypatch: pytest.MonkeyPatch) -> None:
    outcomes = []
    full = ChangeTracker.all_stats

    def every_byte(self: ChangeTracker) -> dict[tuple[str, int], ByteStats]:
        return dict(full(self).items())

    for every in (False, True):
        with monkeypatch.context() as m:
            if every:  # every byte's statistics, as before T-1093
                m.setattr(ChangeTracker, "all_stats", every_byte)
            lab = Lab(m)
            k = lab.discovery.knowledge
            assert k is not None
            for offset in (100_000, 100_001, 90_002):
                k.propose("ram", offset, kind=VariableKind.LIVES, evidence=[Evidence("t", "", 1.0)])
            lab.play(1100)  # past STILL_AFTER (T-1091)
            lab.discovery.review()
            lab.discovery.begin_go()
            lab.play(60)
            credited = lab.discovery.credit_played()
            outcomes.append((_outcome(lab), sorted(v.offset for v in credited)))
            lab.connection.disconnect()
    assert outcomes[0] == outcomes[1]
    (guesses, census), credited = outcomes[0]
    assert len(guesses) > 10 and "Busiest" in census  # type: ignore[arg-type,operator]
