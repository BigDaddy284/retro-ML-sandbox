"""Observation service: snapshots memory every frame while connected.

Driven by the play clock (or any caller that advances frames), it feeds a
:class:`SnapshotRing` and a :class:`ChangeTracker`, and publishes
:class:`MemoryObserved` so the UI and the understanding engine can react
without touching the emulator themselves.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from retro_ai_lab.core import ConfigurationError, EmulatorDisconnectedError, EmulatorError, Frame
from retro_ai_lab.core.events import EventBus
from retro_ai_lab.core.worklog import app_work
from retro_ai_lab.observation.diff import ChangeTracker, SnapshotDiff
from retro_ai_lab.observation.inputs import InputEvent, InputLog
from retro_ai_lab.observation.memory import MemoryCapture, MemorySnapshot, SnapshotRing
from retro_ai_lab.observation.screen import FrameDiff, ScreenTracker
from retro_ai_lab.services.connection import (
    ConnectionService,
    EmulatorConnected,
    EmulatorDisconnected,
)

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class MemoryObserved:
    snapshot: MemorySnapshot
    diff: SnapshotDiff | None  # None for the first snapshot after connect
    # The app had just put the game back to an earlier moment of the go (T-1004): how
    # the values moved since the last snapshot is its doing, not the game's.
    went_back: bool = False
    # This is the first snapshot since a saved state was loaded, by whoever loaded it
    # (T-1021): the checkpoint at the start of a go, a practise spot, a go put back, an
    # experiment or a search putting the game back where it was. Values back at their
    # first values in it were put there by the app.
    put_back: bool = False
    # Steps went by that nobody looked at since the snapshot before (T-1281): a light go
    # of practice looks at the whole memory now and then.
    unseen: bool = False


@dataclass(frozen=True, slots=True)
class ScreenObserved:
    frame: Frame
    diff: FrameDiff | None  # None for the first frame after connect


@dataclass(frozen=True, slots=True)
class InputRecorded:
    event: InputEvent


@dataclass(frozen=True, slots=True)
class ButtonsHeld:
    """What a go's step held, every step (T-874), unlike ``InputRecorded`` (changes only).

    Published by the episode runner before the step's reward is collected, so a
    reward on a button lands in the step that pressed it.
    """

    frame: int
    buttons: frozenset[str]
    source: str  # "ai" or "child"


@dataclass(frozen=True, slots=True)
class GroundCovered:
    """The AI's look at the screen found new ground (T-993): ``steps`` of the player's
    own size past the furthest it had been this go.

    Published by the episode runner after a look and before the step's reward is
    collected, so the pay lands in the step that got there.

    ``again`` are steps the go had been paid for before it was put back to a saved
    moment and is covering a second time (T-1028): nothing is paid for them, and a
    go played straight through would be paid them here.

    ``scrolls`` says whether the screen has been seen to scroll (T-1144). Where it
    never has, new ground is where the player walked on the one screen.
    """

    frame: int
    steps: int
    again: int = 0
    scrolls: bool = False


class ObservationService:
    def __init__(
        self,
        connection: ConnectionService,
        bus: EventBus,
        *,
        ring_capacity: int = 600,
    ) -> None:
        self._connection = connection
        self._bus = bus
        self._ring = SnapshotRing(ring_capacity)
        self._tracker = ChangeTracker()
        self._went_back = False  # the next snapshot follows a jump back in a go (T-1004)
        self._loads = 0  # the adapter's count of saved states loaded, at the last snapshot
        self._said_load = False  # the log told of the game loading (T-1090), once a connection
        self._screen = ScreenTracker()
        self._inputs = InputLog()
        self._frames_seen = 0
        self._capture: MemoryCapture | None = None
        self._enabled = False
        self._frame = 0
        self._skipped = 0  # frames since the last snapshot that nobody looked after (T-1265)
        self._errors = 0
        bus.subscribe(EmulatorConnected, self._on_connected)
        bus.subscribe(EmulatorDisconnected, self._on_disconnected)

    # ------------------------------------------------------------ queries

    @property
    def enabled(self) -> bool:
        """True while a connected emulator lets us read memory."""
        return self._enabled

    @property
    def ring(self) -> SnapshotRing:
        return self._ring

    @property
    def tracker(self) -> ChangeTracker:
        return self._tracker

    @property
    def screen(self) -> ScreenTracker:
        return self._screen

    @property
    def inputs(self) -> InputLog:
        return self._inputs

    @property
    def frames_seen(self) -> int:
        """Screen frames fed through :meth:`observe_frame` since connect."""
        return self._frames_seen

    @property
    def frame(self) -> int:
        """Frames counted since connect (what snapshots are tagged with)."""
        return self._frame

    @property
    def errors(self) -> int:
        return self._errors

    @property
    def latest(self) -> MemorySnapshot | None:
        return self._ring.latest

    # ------------------------------------------------------------ driving

    def snapshot_reads(self) -> tuple[tuple[str, int, int], ...]:
        """The memory reads one snapshot needs, to bundle into a ``step`` (T-823).

        Empty when observation is off or the plan cannot be made, so the
        caller sends a plain step and :meth:`advance` does the usual read.
        """
        if not self._enabled or self._capture is None or not self._connection.is_connected:
            return ()
        try:
            return self._capture.reads()
        except (EmulatorError, ConfigurationError):
            return ()

    def advance(
        self, frames: int = 1, *, snapshot: Sequence[bytes] | None = None
    ) -> MemoryObserved | None:
        """Record that ``frames`` frames passed, then snapshot if enabled.

        ``snapshot`` holds the bytes a bundled ``step`` already fetched, in
        :meth:`snapshot_reads` order; without it the service reads them now.
        """
        if frames < 0:
            raise ValueError("frames must be >= 0")
        self._frame += frames
        return self.observe(snapshot=snapshot, frames=frames)

    def skip(self, frames: int) -> None:
        """``frames`` frames passed and nobody looks at the memory after them (T-1265):
        they are counted, and the next snapshot knows it is that much later."""
        if frames < 0:
            raise ValueError("frames must be >= 0")
        self._frame += frames
        self._skipped += frames

    def expect_jump(self, *, back: bool = False) -> None:
        """The game was just put back to a saved state: the next snapshot's jump is
        not a change the game made (T-935).

        ``back`` says it was put back to an earlier moment of the go being played
        (T-1004): the next snapshot is then marked ``went_back``, and the
        understanding engine raises no event for it. A checkpoint or practise-spot
        restore is not marked: the restart it shows is still seen, as before.
        """
        self._tracker.expect_jump()
        self._went_back = back and self._tracker.jump_expected

    def observe(
        self, *, snapshot: Sequence[bytes] | None = None, frames: int = 1
    ) -> MemoryObserved | None:
        """Take a snapshot now. Returns None if observation is off or failed.

        ``frames`` is how long the game ran since the snapshot before (T-1105);
        :meth:`advance` says it, and a look asked for by itself is one frame long.
        """
        if not self._enabled or self._capture is None or not self._connection.is_connected:
            return None
        try:
            if snapshot is not None:
                captured = self._capture.from_reads(self._frame, snapshot)
            else:
                captured = self._capture.capture(self._frame)
        except EmulatorDisconnectedError:
            # The connection service has already announced the loss.
            return None
        except EmulatorError:
            # A glitchy read is counted but must not stop the game.
            self._errors += 1
            return None
        self._ring.append(captured)
        unseen = self._skipped > 0
        frames, self._skipped = frames + self._skipped, 0
        if unseen:
            self._tracker.expect_unseen()
        game_loads = self._tracker.loads
        with app_work.timed("observe: track"):
            diff = self._tracker.observe(captured, frames=frames)
        if self._tracker.loads > game_loads and not self._said_load:
            self._said_load = True
            assert diff is not None
            log.info(
                "The game changed %s bytes of its memory at once, far more than in a step "
                "of play: it is loading something, and that is not counted as the game "
                "changing them.",
                f"{diff.changed_count:,}",
            )
        loads = self._states_loaded()
        event = MemoryObserved(captured, diff, self._went_back, loads != self._loads, unseen=unseen)
        self._loads = loads
        self._went_back = False
        self._bus.publish(event)
        return event

    def _states_loaded(self) -> int:
        adapter = self._connection.adapter
        return adapter.states_loaded if adapter is not None else self._loads

    def observe_frame(self, frame: Frame) -> ScreenObserved | None:
        """Feed a captured screen frame (the game panel's pump calls this)."""
        if not self._connection.is_connected:
            return None
        self._frames_seen += 1
        diff = self._screen.observe(frame)
        event = ScreenObserved(frame, diff)
        self._bus.publish(event)
        return event

    def record_input(self, buttons: Iterable[str], source: str = "human") -> InputRecorded | None:
        """Record the held button set as of the current frame."""
        if not self._connection.is_connected:
            return None
        event = self._inputs.record(self._frame, buttons, source)
        if event is None:
            return None
        recorded = InputRecorded(event)
        self._bus.publish(recorded)
        return recorded

    # ------------------------------------------------------------- events

    def _on_connected(self, event: EmulatorConnected) -> None:
        self._ring.clear()
        self._tracker.reset()
        self._went_back = False
        self._loads = self._states_loaded()  # what was loaded before is not this game's
        self._said_load = False
        self._screen.reset()
        self._inputs.clear()
        self._frames_seen = 0
        self._frame = self._skipped = 0
        self._errors = 0
        self._enabled = event.capabilities.memory_read
        self._capture = MemoryCapture(self._connection) if self._enabled else None

    def _on_disconnected(self, event: EmulatorDisconnected) -> None:
        self._enabled = False
        self._capture = None


__all__ = ["InputRecorded", "MemoryObserved", "ObservationService", "ScreenObserved"]
