"""Memory change detection: which bytes changed between two snapshots.

The Game Understanding Engine (Phase 3) builds on three questions this module
answers cheaply and exactly:

* which bytes changed between two frames (:func:`diff_snapshots`);
* how each byte has behaved over a run (:class:`ChangeTracker`): how often it
  changes, whether it only counts up/down, and its value range;
* which bytes look like *noise* (change nearly every frame) versus *state*
  (change sometimes) versus *constants* (never).
"""

from __future__ import annotations

from collections import deque
from collections.abc import ItemsView, Iterable, Iterator, Mapping, ValuesView
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.observation.digits import DigitRun, DigitWatch, NumberStats, runs_in
from retro_ai_lab.observation.memory import MemorySnapshot


@dataclass(frozen=True, slots=True)
class ByteChange:
    region: str
    offset: int
    old: int
    new: int

    @property
    def delta(self) -> int:
        return self.new - self.old


class SnapshotDiff:
    """Byte-level differences from ``before`` to ``after``.

    The :class:`ByteChange` objects are built the first time :attr:`changes` is
    read (T-958). The tracker makes a diff on every step of the game and nothing
    on the AI's step reads it, while a game changes hundreds of bytes a step: an
    object per changed byte was the step's largest Python loop, for nobody.
    :attr:`changed_count`, :attr:`is_empty` and :meth:`offsets` answer from the
    arrays without building anything. A diff compares equal to another with the
    same frames and the same changes, however they were made.
    """

    __slots__ = ("_after_frame", "_before_frame", "_changes", "_pending")

    _before_frame: int
    _after_frame: int
    _changes: tuple[ByteChange, ...] | None
    _pending: tuple[tuple[str, bytes, bytes, NDArray[np.intp]], ...]

    def __init__(
        self,
        before_frame: int,
        after_frame: int,
        changes: tuple[ByteChange, ...] | None = None,
        *,
        pending: tuple[tuple[str, bytes, bytes, NDArray[np.intp]], ...] = (),
    ) -> None:
        if changes is not None and pending:
            raise ConfigurationError("A SnapshotDiff takes its changes or what to build them from.")
        object.__setattr__(self, "_before_frame", before_frame)
        object.__setattr__(self, "_after_frame", after_frame)
        object.__setattr__(self, "_changes", () if changes is None and not pending else changes)
        object.__setattr__(self, "_pending", pending)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(f"SnapshotDiff is immutable; cannot set {name!r}.")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"SnapshotDiff is immutable; cannot delete {name!r}.")

    @property
    def before_frame(self) -> int:
        return self._before_frame

    @property
    def after_frame(self) -> int:
        return self._after_frame

    @property
    def changes(self) -> tuple[ByteChange, ...]:
        """One :class:`ByteChange` per changed byte, in region then offset order."""
        changes = self._changes
        if changes is None:
            changes = tuple(
                ByteChange(name, i, a[i], b[i])
                for name, a, b, differ in self._pending
                for i in differ.tolist()
            )
            object.__setattr__(self, "_changes", changes)
            object.__setattr__(self, "_pending", ())
        return changes

    @property
    def changed_count(self) -> int:
        if self._changes is None:
            return sum(len(differ) for _, _, _, differ in self._pending)
        return len(self._changes)

    @property
    def is_empty(self) -> bool:
        return self.changed_count == 0

    def offsets(self, region: str) -> tuple[int, ...]:
        if self._changes is None:
            return tuple(
                i for name, _, _, differ in self._pending if name == region for i in differ.tolist()
            )
        return tuple(c.offset for c in self._changes if c.region == region)

    def by_region(self) -> dict[str, tuple[ByteChange, ...]]:
        out: dict[str, list[ByteChange]] = {}
        for c in self.changes:
            out.setdefault(c.region, []).append(c)
        return {k: tuple(v) for k, v in out.items()}

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SnapshotDiff):
            return NotImplemented
        return (self.before_frame, self.after_frame, self.changes) == (
            other.before_frame,
            other.after_frame,
            other.changes,
        )

    def __hash__(self) -> int:
        return hash((self.before_frame, self.after_frame, self.changes))

    def __repr__(self) -> str:
        return (
            f"SnapshotDiff(before_frame={self.before_frame}, after_frame={self.after_frame}, "
            f"changes={self.changes!r})"
        )


def diff_snapshots(before: MemorySnapshot, after: MemorySnapshot) -> SnapshotDiff:
    """Exact byte diff. Both snapshots must cover the same regions and sizes."""
    if before.region_names != after.region_names:
        raise ConfigurationError(
            f"Snapshots cover different regions: {before.region_names} vs {after.region_names}."
        )
    pending: list[tuple[str, bytes, bytes, NDArray[np.intp]]] = []
    for name in before.region_names:
        a = before.regions[name]
        b = after.regions[name]
        if len(a) != len(b):
            raise ConfigurationError(
                f"Region {name!r} changed size between snapshots ({len(a)} vs {len(b)})."
            )
        if a == b:
            continue
        # The bytes that differ are found in one array comparison (T-945); they
        # become objects only if someone reads them (T-958).
        differ = np.flatnonzero(
            np.frombuffer(a, dtype=np.uint8) != np.frombuffer(b, dtype=np.uint8)
        )
        pending.append((name, a, b, differ))
    return SnapshotDiff(before.frame, after.frame, pending=tuple(pending))


# A game gives its points in round sums (T-1130): 10, 20, 50, 100. A rise by a
# multiple of this is counted as one such.
ROUND = 10
SMALL_HOP = 8  # a thing on screen moves by at most this many between observations (T-911)
# The share of a byte's changes that must be small hops for it to be "smooth" (T-918):
# a thing that appears and is cleared makes one big hop each way per visit, so a
# short visit of six small steps is still three small hops in four.
SMOOTH_SHARE = 0.75


@dataclass(slots=True)
class ByteStats:
    """How one byte has behaved across every observed transition."""

    samples: int = 0  # transitions observed
    changes: int = 0  # transitions where the value changed
    ups: int = 0  # changed and increased
    downs: int = 0  # changed and decreased
    minimum: int = 255
    maximum: int = 0
    last: int | None = None
    distinct: set[int] = field(default_factory=set)
    wraps: int = 0  # went down by more than 128 (255 -> 0 style roll-over)
    carry_ins: int = 0  # changed in the same transition as the byte below wrapped
    unit_steps: int = 0  # changed by exactly +1 (counting a wrap as +1)
    max_step: int = 0  # largest upward step seen
    max_hop: int = 0  # largest step either way, a roll-over read as the short way round (T-911)
    min_hop: int = 0  # smallest step either way, 0 until the byte has changed (T-921)
    small_hops: int = 0  # changes by at most SMALL_HOP either way (T-914)
    unit_hops: int = 0  # changes by exactly one either way, roll-overs included (T-914)
    last_hop: int = 0  # the hop of the latest change (T-924)
    same_hops: int = 0  # changes whose hop equalled the previous change's hop (T-924)
    usual_hop: int = 0  # the hop last seen in two changes running (T-924)
    big_falls: int = 0  # falls by more than one, roll-overs apart (T-1097)
    look_falls: int = 0  # those of them no deeper than the frames of their look (T-1105)
    top_rises: int = 0  # rises that landed on, or above, the highest value seen before (T-1097)
    round_rises: int = 0  # rises by a multiple of ROUND, as points are given (T-1130)
    rises_in_a_row: int = 0  # rises straight after a rise, the look before (T-1130)
    ups_unseen: int = 0  # of the ups, those over steps nobody looked at (T-1281)
    # The rises and falls with the byte read as signed, -128 to 127 (T-1191): from 0 to
    # 255 is a fall of one so, as a count gone below nought at a game over reads.
    signed_ups: int = 0
    signed_downs: int = 0

    @property
    def change_rate(self) -> float:
        return self.changes / self.samples if self.samples else 0.0

    @property
    def monotonic_up(self) -> bool:
        return self.changes > 0 and self.downs == 0

    @property
    def monotonic_down(self) -> bool:
        return self.changes > 0 and self.ups == 0

    @property
    def constant(self) -> bool:
        return self.samples > 0 and self.changes == 0

    @property
    def resets(self) -> int:
        """Drops that were not roll-overs (a value being set back, e.g. on restart)."""
        return self.downs - self.wraps

    @property
    def monotonic_mod_wrap(self) -> bool:
        """Only ever went up, apart from roll-overs (counter-like)."""
        return self.changes > 0 and self.downs == self.wraps

    @property
    def smooth(self) -> bool:
        """Most changes were small hops: something moving, not noise (T-914, T-918)."""
        return self.changes > 0 and self.small_hops >= SMOOTH_SHARE * self.changes

    @property
    def mostly_up(self) -> bool:
        """Goes up apart from roll-overs and the odd reset (score-like)."""
        return self.ups > 0 and self.resets <= max(2.0, self.ups * 0.15)

    def to_dict(self) -> dict[str, Any]:
        return {
            "samples": self.samples,
            "changes": self.changes,
            "ups": self.ups,
            "downs": self.downs,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "distinct": len(self.distinct),
            "change_rate": round(self.change_rate, 4),
            "wraps": self.wraps,
            "carry_ins": self.carry_ins,
            "unit_steps": self.unit_steps,
            "max_step": self.max_step,
            "max_hop": self.max_hop,
            "min_hop": self.min_hop,
            "small_hops": self.small_hops,
            "unit_hops": self.unit_hops,
            "big_falls": self.big_falls,
            "look_falls": self.look_falls,
            "top_rises": self.top_rises,
            "round_rises": self.round_rises,
            "rises_in_a_row": self.rises_in_a_row,
            "ups_unseen": self.ups_unseen,
            "signed_ups": self.signed_ups,
            "signed_downs": self.signed_downs,
            "same_hops": self.same_hops,
            "usual_hop": self.usual_hop,
        }


Counts = NDArray[np.int64]


def _values(data: bytes) -> Counts:
    return np.frombuffer(data, dtype=np.uint8).astype(np.int64)


class _RegionStats:
    """Every byte's statistics of one region, one array per field (T-945).

    The user's log had the app's step at 140 ms against 30 ms of emulator; the
    tracker walked every byte of a 2 KB region in Python on every step, about
    5 ms of pure work at that scale and more under the interpreter lock. The
    same counting over arrays costs a fraction of a millisecond, and
    :class:`ByteStats` is built from the arrays when someone asks for a byte.
    """

    __slots__ = (
        "big_falls",
        "carry_ins",
        "changes",
        "downs",
        "last",
        "last_hop",
        "look_falls",
        "max_hop",
        "max_step",
        "maximum",
        "min_hop",
        "minimum",
        "rises_in_a_row",
        "rose",
        "round_rises",
        "same_hops",
        "samples",
        "seen",
        "signed_downs",
        "signed_ups",
        "size",
        "small_hops",
        "top_rises",
        "unit_hops",
        "unit_steps",
        "ups",
        "ups_unseen",
        "usual_hop",
        "wraps",
    )
    size: int
    samples: Counts
    changes: Counts
    ups: Counts
    downs: Counts
    minimum: Counts
    maximum: Counts
    last: Counts
    seen: NDArray[np.bool_]
    wraps: Counts
    carry_ins: Counts
    unit_steps: Counts
    max_step: Counts
    max_hop: Counts
    min_hop: Counts
    small_hops: Counts
    unit_hops: Counts
    big_falls: Counts
    look_falls: Counts
    top_rises: Counts
    round_rises: Counts
    rises_in_a_row: Counts
    ups_unseen: Counts
    signed_ups: Counts
    signed_downs: Counts
    rose: NDArray[np.bool_]
    last_hop: Counts
    same_hops: Counts
    usual_hop: Counts

    def __init__(self, data: bytes) -> None:
        values = _values(data)
        self.size = len(data)
        zeros = np.zeros(self.size, dtype=np.int64)
        self.samples = zeros.copy()
        self.changes = zeros.copy()
        self.ups = zeros.copy()
        self.downs = zeros.copy()
        self.wraps = zeros.copy()
        self.carry_ins = zeros.copy()
        self.unit_steps = zeros.copy()
        self.max_step = zeros.copy()
        self.max_hop = zeros.copy()
        self.min_hop = zeros.copy()
        self.small_hops = zeros.copy()
        self.unit_hops = zeros.copy()
        self.big_falls = zeros.copy()
        self.look_falls = zeros.copy()
        self.top_rises = zeros.copy()
        self.round_rises = zeros.copy()
        self.rises_in_a_row = zeros.copy()
        self.ups_unseen = zeros.copy()
        self.signed_ups = zeros.copy()
        self.signed_downs = zeros.copy()
        self.rose = np.zeros(self.size, dtype=bool)  # rose in the last counted transition
        self.last_hop = zeros.copy()
        self.same_hops = zeros.copy()
        self.usual_hop = zeros.copy()
        self.minimum = values.copy()
        self.maximum = values.copy()
        self.last = values
        self.seen = np.zeros((self.size, 256), dtype=bool)  # the distinct values of each byte
        self._note(values)

    def _note(self, values: Counts) -> None:
        self.last = values
        np.minimum(self.minimum, values, out=self.minimum)
        np.maximum(self.maximum, values, out=self.maximum)
        self.seen[np.arange(self.size), values] = True

    def move_on(self, data: bytes) -> None:
        """Take the values without counting a transition (a restore, T-935)."""
        self._note(_values(data))
        self.rose[:] = False  # a rise after a restore follows nothing

    def count(self, data: bytes, frames: int = 1, *, unseen: bool = False) -> None:
        """Count the transition from the last values to ``data``, ``frames`` frames on.
        ``unseen``: over steps that nobody looked at (T-1281)."""
        values = _values(data)
        delta = values - self.last
        changed = delta != 0
        away = np.abs(delta)
        hop = np.minimum(away, 256 - away)
        self.samples += 1
        self.changes += changed
        first = changed & (self.changes == 1)
        later = changed & (self.changes > 1)
        np.maximum(self.max_hop, np.where(changed, hop, 0), out=self.max_hop)
        self.min_hop = np.where(
            first, hop, np.where(later, np.minimum(self.min_hop, hop), self.min_hop)
        )
        self.small_hops += changed & (hop <= SMALL_HOP)
        self.unit_hops += changed & (hop == 1)
        same = later & (hop == self.last_hop)
        self.same_hops += same
        self.usual_hop = np.where(same, hop, self.usual_hop)
        self.last_hop = np.where(changed, hop, self.last_hop)
        up = delta > 0
        self.ups += up
        np.maximum(self.max_step, np.where(up, delta, 0), out=self.max_step)
        down = delta < 0
        self.downs += down
        wrapped = delta < -128  # 255 -> 0 style roll-over
        self.wraps += wrapped
        big_fall = down & ~wrapped & (delta < -1)
        self.big_falls += big_fall
        # A count lost one at a time, at most one a frame, can have fallen this far
        # between the two looks (T-1105).
        self.look_falls += big_fall & (delta >= -frames)
        self.top_rises += up & (values >= self.maximum)
        self.round_rises += up & (delta % ROUND == 0)  # points come in round sums (T-1130)
        if unseen:
            self.ups_unseen += up
        else:
            self.rises_in_a_row += up & self.rose
        # Read as signed (T-1191): 128 onwards are below nought, so 0 to 255 is a fall.
        signed = (values + 128) % 256 - (self.last + 128) % 256
        self.signed_ups += signed > 0
        self.signed_downs += signed < 0
        self.rose = np.zeros_like(up) if unseen else up
        self.unit_steps += (delta == 1) | (delta == -255)  # +1, a roll-over counted as +1
        carry = np.zeros(self.size, dtype=bool)
        carry[1:] = wrapped[:-1]  # the byte below rolled over in the same transition
        self.carry_ins += changed & carry
        self._note(values)

    def moved(self) -> NDArray[np.intp]:
        """The offsets of the bytes that have changed in a counted transition."""
        return np.flatnonzero(self.changes)

    def stats_at(self, offsets: NDArray[np.intp]) -> list[ByteStats]:
        """The statistics of the bytes at ``offsets``, built from the arrays in one
        pass (T-957, T-1093).

        The same objects :meth:`stats` builds one at a time; the review asked
        for all 2,048 at once and paid 20 ms in per-byte numpy calls. On a 128 KB
        memory every byte at once was 1.4 s on Boss's PC (T-1093), so the review
        asks for the bytes that moved.
        """
        rows, cols = np.nonzero(self.seen[offsets])
        starts = np.searchsorted(rows, np.arange(len(offsets) + 1))
        values = cols.tolist()
        distinct = [set(values[starts[i] : starts[i + 1]]) for i in range(len(offsets))]
        columns = zip(
            self.samples[offsets].tolist(),
            self.changes[offsets].tolist(),
            self.ups[offsets].tolist(),
            self.downs[offsets].tolist(),
            self.minimum[offsets].tolist(),
            self.maximum[offsets].tolist(),
            self.last[offsets].tolist(),
            self.wraps[offsets].tolist(),
            self.carry_ins[offsets].tolist(),
            self.unit_steps[offsets].tolist(),
            self.max_step[offsets].tolist(),
            self.max_hop[offsets].tolist(),
            self.min_hop[offsets].tolist(),
            self.small_hops[offsets].tolist(),
            self.unit_hops[offsets].tolist(),
            self.big_falls[offsets].tolist(),
            self.look_falls[offsets].tolist(),
            self.top_rises[offsets].tolist(),
            self.round_rises[offsets].tolist(),
            self.rises_in_a_row[offsets].tolist(),
            self.ups_unseen[offsets].tolist(),
            self.signed_ups[offsets].tolist(),
            self.signed_downs[offsets].tolist(),
            self.last_hop[offsets].tolist(),
            self.same_hops[offsets].tolist(),
            self.usual_hop[offsets].tolist(),
            distinct,
            strict=True,
        )
        return [
            ByteStats(
                samples=samples,
                changes=changes,
                ups=ups,
                downs=downs,
                minimum=minimum,
                maximum=maximum,
                last=last,
                distinct=seen,
                wraps=wraps,
                carry_ins=carry_ins,
                unit_steps=unit_steps,
                max_step=max_step,
                max_hop=max_hop,
                min_hop=min_hop,
                small_hops=small_hops,
                unit_hops=unit_hops,
                big_falls=big_falls,
                look_falls=look_falls,
                top_rises=top_rises,
                round_rises=round_rises,
                rises_in_a_row=rises_in_a_row,
                ups_unseen=ups_unseen,
                signed_ups=signed_ups,
                signed_downs=signed_downs,
                last_hop=last_hop,
                same_hops=same_hops,
                usual_hop=usual_hop,
            )
            for (
                samples,
                changes,
                ups,
                downs,
                minimum,
                maximum,
                last,
                wraps,
                carry_ins,
                unit_steps,
                max_step,
                max_hop,
                min_hop,
                small_hops,
                unit_hops,
                big_falls,
                look_falls,
                top_rises,
                round_rises,
                rises_in_a_row,
                ups_unseen,
                signed_ups,
                signed_downs,
                last_hop,
                same_hops,
                usual_hop,
                seen,
            ) in columns
        ]

    def stats(self, offset: int) -> ByteStats:
        return ByteStats(
            samples=int(self.samples[offset]),
            changes=int(self.changes[offset]),
            ups=int(self.ups[offset]),
            downs=int(self.downs[offset]),
            minimum=int(self.minimum[offset]),
            maximum=int(self.maximum[offset]),
            last=int(self.last[offset]),
            distinct=set(np.flatnonzero(self.seen[offset]).tolist()),
            wraps=int(self.wraps[offset]),
            carry_ins=int(self.carry_ins[offset]),
            unit_steps=int(self.unit_steps[offset]),
            max_step=int(self.max_step[offset]),
            max_hop=int(self.max_hop[offset]),
            min_hop=int(self.min_hop[offset]),
            small_hops=int(self.small_hops[offset]),
            unit_hops=int(self.unit_hops[offset]),
            big_falls=int(self.big_falls[offset]),
            look_falls=int(self.look_falls[offset]),
            top_rises=int(self.top_rises[offset]),
            round_rises=int(self.round_rises[offset]),
            rises_in_a_row=int(self.rises_in_a_row[offset]),
            ups_unseen=int(self.ups_unseen[offset]),
            signed_ups=int(self.signed_ups[offset]),
            signed_downs=int(self.signed_downs[offset]),
            last_hop=int(self.last_hop[offset]),
            same_hops=int(self.same_hops[offset]),
            usual_hop=int(self.usual_hop[offset]),
        )


# A snapshot in which at least LOAD_LEAST bytes, and LOAD_TIMES times as many as
# usually change in one, changed is the game loading, not playing (T-1090): Boss's
# Smash T.V. rewrote half its 128 KB at once and every byte of that became a guess.
# "Usually" is the median of the last USUAL_OF snapshots' changes, once there are
# USUAL_FROM of them.
LOAD_LEAST = 256
LOAD_TIMES = 16
USUAL_OF = 32
USUAL_FROM = 8


class ChangeTracker:
    """Accumulates per-byte statistics from a stream of snapshots."""

    def __init__(self) -> None:
        self._regions: dict[str, _RegionStats] = {}
        self._previous: MemorySnapshot | None = None
        self._observed = 0
        self._jumps = 0  # snapshots moved past without counting (restores, T-935)
        self._jump_expected = False
        self._loads = 0  # of those, the ones the game's own load made (T-1090)
        self._changed: deque[int] = deque(maxlen=USUAL_OF)  # bytes changed, last snapshots
        self._generation = 0  # moves on at every snapshot and reset (T-1093)
        self._digits = DigitWatch()  # numbers held one decimal digit a byte (T-1136)
        self._unseen = False  # the next snapshot follows steps nobody looked at (T-1281)

    @property
    def observed(self) -> int:
        """Snapshots fed so far."""
        return self._observed

    @property
    def transitions(self) -> int:
        """Transitions counted in the statistics (an expected jump is not one)."""
        return max(0, self._observed - 1 - self._jumps)

    @property
    def jump_expected(self) -> bool:
        return self._jump_expected

    @property
    def loads(self) -> int:
        """Snapshots moved past without counting because the game changed far more of
        its memory in them than it does in a step of play (T-1090)."""
        return self._loads

    def _is_load(self, changed: int) -> bool:
        if changed < LOAD_LEAST or len(self._changed) < USUAL_FROM:
            return False
        usual = sorted(self._changed)[len(self._changed) // 2]
        return changed >= LOAD_TIMES * usual

    def reset(self) -> None:
        self._generation += 1
        self._regions.clear()
        self._previous = None
        self._observed = 0
        self._jumps = 0
        self._jump_expected = False
        self._loads = 0
        self._changed.clear()
        self._digits.clear()
        self._unseen = False

    def expect_unseen(self) -> None:
        """Steps went by that nobody looked at: what the next snapshot shows to have
        gone up went up at some time in them (T-1281)."""
        self._unseen = True

    def expect_jump(self) -> None:
        """The next snapshot follows a restore (T-935): move on to it without counting.

        Putting the game back to a saved state makes every byte the game had
        changed since jump back at once. That is the AI's doing, not the game's,
        so the next ``observe`` returns the diff but adds no sample, change, up,
        down, hop or wrap to any byte; the one after it counts from the restored
        values. Before the first snapshot there is nothing to skip.
        """
        self._jump_expected = self._previous is not None

    def observe(self, snapshot: MemorySnapshot, *, frames: int = 1) -> SnapshotDiff | None:
        """Feed the next snapshot; returns the diff from the previous one, if any.

        ``frames`` says how many frames the game ran since the snapshot before
        (T-1105): a look is as long as the caller says, one frame where it says
        nothing. The frame a snapshot carries is its label and is not read here.
        """
        if not isinstance(snapshot, MemorySnapshot):
            raise ConfigurationError("ChangeTracker.observe needs a MemorySnapshot.")
        self._observed += 1
        self._generation += 1
        if self._previous is None:
            self._regions = {name: _RegionStats(data) for name, data in snapshot.regions.items()}
            self._previous = snapshot
            return None
        diff = diff_snapshots(self._previous, snapshot)  # checks the regions and sizes
        load = False
        if not self._jump_expected:  # a restore's changes are nobody's play
            changed = diff.changed_count
            load = self._is_load(changed)
            self._changed.append(changed)  # so a new way of playing becomes the usual
            self._loads += load
        if self._jump_expected or load:
            self._jump_expected = False
            self._jumps += 1
            for name, data in snapshot.regions.items():
                self._regions[name].move_on(data)
            if len(self._digits):
                self._digits.move_on(snapshot.regions)
        else:
            for name, data in snapshot.regions.items():
                self._regions[name].count(data, frames, unseen=self._unseen)
            if len(self._digits):
                self._digits.count(snapshot.regions, unseen=self._unseen)
        self._unseen = False
        self._previous = snapshot
        return diff

    def watch_digits(self) -> int:
        """Look for runs of bytes that hold one decimal digit each (T-1136) and read
        each as a number from now on, both ways round. Returns how many are read."""
        runs: list[DigitRun] = []
        moved: dict[DigitRun, int] = {}
        for name, region in self._regions.items():
            found = runs_in(name, region.changes, region.maximum, region.minimum)
            for run in found:
                moved[run] = int(region.changes[run.start : run.start + run.length].sum())
            runs.extend(found)
        previous = self._previous
        self._digits.watch(runs, None if previous is None else dict(previous.regions), moved)
        return len(self._digits)

    def digit_numbers(self) -> list[tuple[DigitRun, NumberStats]]:
        """The runs of digits read so far and how each one's number behaved."""
        return self._digits.items()

    # ------------------------------------------------------------ queries

    def stats(self, region: str, offset: int) -> ByteStats:
        """This byte's statistics so far, built from the arrays (a fresh object each time)."""
        found = self._regions.get(region)
        if found is None or not 0 <= offset < found.size:
            raise ConfigurationError(f"No statistics for {region}[{offset}].")
        return found.stats(offset)

    def all_stats(self) -> AllStats:
        """Every watched byte's statistics as they are now, each built when it is
        asked for (T-1093); :meth:`AllStats.moved` holds those of the bytes that
        changed."""
        return AllStats(self)

    def classify(
        self,
        *,
        noise_rate: float = 0.9,
        min_transitions: int = 2,
    ) -> dict[str, tuple[tuple[str, int], ...]]:
        """Split bytes into ``constant``, ``noise`` and ``state`` groups.

        A byte that changes in at least ``noise_rate`` of transitions is
        noise; one that never changes is constant; the rest is state and the
        interesting part for discovery. Needs ``min_transitions`` to say
        anything; before that every byte is reported as ``unknown``.
        """
        if not 0 < noise_rate <= 1:
            raise ConfigurationError("noise_rate must be in (0, 1].")
        groups: dict[str, list[tuple[str, int]]] = {
            "constant": [],
            "noise": [],
            "state": [],
            "unknown": [],
        }
        for name, region in self._regions.items():
            samples = region.samples
            changes = region.changes
            with np.errstate(divide="ignore", invalid="ignore"):
                rate = np.where(samples > 0, changes / np.maximum(samples, 1), 0.0)
            unknown = samples < min_transitions
            constant = ~unknown & (samples > 0) & (changes == 0)
            noise = ~unknown & ~constant & (rate >= noise_rate)
            state = ~unknown & ~constant & ~noise
            for group, mask in (
                ("unknown", unknown),
                ("constant", constant),
                ("noise", noise),
                ("state", state),
            ):
                groups[group].extend((name, offset) for offset in np.flatnonzero(mask).tolist())
        return {k: tuple(v) for k, v in groups.items()}

    def changed_in_all(self, diffs: Iterable[SnapshotDiff]) -> set[tuple[str, int]]:
        """Bytes that changed in *every* given diff (an intersection helper)."""
        result: set[tuple[str, int]] | None = None
        for d in diffs:
            keys = {(c.region, c.offset) for c in d.changes}
            result = keys if result is None else result & keys
        return result or set()


class AllStats(Mapping[tuple[str, int], ByteStats]):
    """Every watched byte's statistics at one moment, built when asked for (T-1093).

    Boss's Smash T.V. has 131,072 bytes of work memory. The review built the
    statistics of every one of them, a set of distinct values each, and looked
    through them all for guesses: 2.3 s of every review on his PC, though a
    byte that never changed is never a guess. This mapping holds the same
    keys in the same order as before, and builds a byte's statistics the first
    time it is asked for; :meth:`moved` holds the bytes that changed, built
    together at once.

    The statistics are of the moment they were taken. Asked for a byte not built
    yet once the tracker has seen another snapshot or been reset, they raise
    :class:`~retro_ai_lab.core.ConfigurationError` rather than give the newer
    numbers among the older: ask the tracker again. Going through all of them
    (:meth:`items`, :meth:`values`) builds the rest in one pass, as before.
    """

    __slots__ = ("_built", "_generation", "_moved", "_regions", "_tracker")

    def __init__(self, tracker: ChangeTracker) -> None:
        self._tracker = tracker
        self._generation = tracker._generation
        self._regions = dict(tracker._regions)
        self._built: dict[tuple[str, int], ByteStats] = {}
        moved: dict[tuple[str, int], ByteStats] = {}
        for name, region in self._regions.items():
            offsets = region.moved()
            for offset, stats in zip(offsets.tolist(), region.stats_at(offsets), strict=True):
                moved[(name, offset)] = stats
        self._built.update(moved)
        self._moved = moved

    def moved(self) -> Mapping[tuple[str, int], ByteStats]:
        """The bytes that have changed in a counted transition, region by region and
        lowest offset first."""
        return self._moved

    def _check(self) -> None:
        if self._tracker._generation != self._generation:
            raise ConfigurationError(
                "These statistics were taken before the tracker's latest snapshot; "
                "ask the tracker for them again."
            )

    def __getitem__(self, key: tuple[str, int]) -> ByteStats:
        found = self._built.get(key)
        if found is not None:
            return found
        try:
            name, offset = key
        except (TypeError, ValueError):
            raise KeyError(key) from None
        region = self._regions.get(name)
        if region is None or not isinstance(offset, int) or not 0 <= offset < region.size:
            raise KeyError(key)
        self._check()
        stats = region.stats(offset)
        self._built[key] = stats
        return stats

    def _build_all(self) -> None:
        if len(self._built) == len(self):
            return
        self._check()
        for name, region in self._regions.items():
            offsets = np.array(
                [o for o in range(region.size) if (name, o) not in self._built], dtype=np.intp
            )
            for offset, stats in zip(offsets.tolist(), region.stats_at(offsets), strict=True):
                self._built[(name, offset)] = stats

    def items(self) -> ItemsView[tuple[str, int], ByteStats]:
        self._build_all()
        return super().items()

    def values(self) -> ValuesView[ByteStats]:
        self._build_all()
        return super().values()

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, tuple) or len(key) != 2:
            return False
        name, offset = key
        region = self._regions.get(name) if isinstance(name, str) else None
        return region is not None and isinstance(offset, int) and 0 <= offset < region.size

    def __iter__(self) -> Iterator[tuple[str, int]]:
        for name, region in self._regions.items():
            for offset in range(region.size):
                yield (name, offset)

    def __len__(self) -> int:
        return sum(region.size for region in self._regions.values())


def moved_items(
    stats: Mapping[tuple[str, int], ByteStats],
) -> Iterable[tuple[tuple[str, int], ByteStats]]:
    """The bytes of ``stats`` that have changed: from :meth:`AllStats.moved` without
    building the rest, or picked out of any other mapping (T-1093)."""
    if isinstance(stats, AllStats):
        return stats.moved().items()
    return [(key, st) for key, st in stats.items() if st.changes > 0]


__all__ = [
    "SMALL_HOP",
    "SMOOTH_SHARE",
    "AllStats",
    "ByteChange",
    "ByteStats",
    "ChangeTracker",
    "SnapshotDiff",
    "diff_snapshots",
    "moved_items",
]
