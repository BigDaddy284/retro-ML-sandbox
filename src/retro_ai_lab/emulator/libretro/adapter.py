"""A libretro core as the app's console (T-1270).

The core runs inside the app, so no picture has to come over from another program, which
is what takes most of a step of practice with BizHawk.
Buttons and memory go by the names BizHawk has for them, so that what the AI finds out
about a game on one holds on the other. Saves are kept here, by name, for as long as the
game runs; they are no other emulator's saves.
"""

from __future__ import annotations

import ctypes
import hashlib
import re
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from retro_ai_lab.core import (
    Button,
    Capabilities,
    ConfigurationError,
    Frame,
    GameInfo,
    MemoryRegion,
)
from retro_ai_lab.emulator.base import EmulatorAdapter
from retro_ai_lab.emulator.bizhawk.description import identifier
from retro_ai_lab.emulator.libretro.core import LibretroCore

FRAMES_A_SECOND = 60.0
# By the ending of the game's file: the console, and its work memory, as BizHawk has them.
CONSOLES = {
    "nes": ("NES", "RAM"),
    "sfc": ("SNES", "WRAM"),
    "smc": ("SNES", "WRAM"),
    "md": ("GEN", "68K RAM"),
    "gen": ("GEN", "68K RAM"),
    "smd": ("GEN", "68K RAM"),
    "gb": ("GB", "WRAM"),
    "gbc": ("GBC", "WRAM"),
    "sms": ("SMS", "Main RAM"),
    "gg": ("GG", "Main RAM"),
}
# Cores hold this console's memory as numbers of two bytes, lowest first; it has the
# highest first, and so has BizHawk.
PAIRS_CHANGED = frozenset({"GEN"})
# A pad's buttons have names of one word. "Turbo A" or "(FDS) Insert/Eject" are the core's.
_PAD_BUTTON = re.compile(r"(?:d-?pad\s+)?(\w+)", re.IGNORECASE)


class LibretroAdapter(EmulatorAdapter):
    name = "libretro"
    display_name = "Built-in emulator"

    def __init__(
        self,
        library: Path,
        game: Path,
        *,
        folder: Path,
        settings: Mapping[str, str] | None = None,
        load: Callable[[str], Any] = ctypes.CDLL,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__()
        self._library, self._file, self._folder = library, game, folder
        self._settings, self._load = settings, load
        self._clock, self._sleep = clock, sleep
        ending = game.suffix.lstrip(".").lower()
        self._system, self._memory_name = CONSOLES.get(ending, (ending.upper(), "RAM"))
        self._region = identifier(self._memory_name)
        self._core: LibretroCore | None = None
        self._begin()

    def _begin(self) -> None:
        self._names: dict[Button, str] = {}  # the app's buttons and the core's names
        self._held: frozenset[Button] = frozenset()
        self._slots: dict[str, tuple[bytes, Frame]] = {}
        self._put_back: Frame | None = None  # the picture of the save last loaded
        self._frames = 0
        self._speed = 1.0
        self._due = self._clock()  # when the next frame may begin

    @property
    def _running(self) -> LibretroCore:
        assert self._core is not None  # the base class lets nobody in before it is there
        return self._core

    def _do_connect(self, timeout_s: float) -> None:
        self._begin()
        core = LibretroCore(
            self._library, self._file, folder=self._folder, settings=self._settings, load=self._load
        )
        for text in core.buttons:
            if (found := _PAD_BUTTON.fullmatch(text.strip())) is not None:
                self._names[Button(identifier(found[1]), found[1])] = text
        self._hash = hashlib.sha1(self._file.read_bytes()).hexdigest().upper()
        self._size = len(core.memory())
        self._core = core

    def _do_disconnect(self) -> None:
        if self._core is not None:
            self._core.close()
            self._core = None

    def _do_capabilities(self) -> Capabilities:
        return Capabilities.all()

    def _do_game_info(self) -> GameInfo:
        return GameInfo(self._system, self._file.stem, rom_hash=self._hash)

    def _do_buttons(self) -> Sequence[Button]:
        return tuple(self._names)

    def _do_memory_regions(self) -> Sequence[MemoryRegion]:
        return (MemoryRegion(self._region, self._size, description=self._memory_name),)

    def _do_read_memory(self, region: str, offset: int, length: int) -> bytes:
        return self._do_read_many([(region, offset, length)])[0]

    def _do_read_many(self, reads: Sequence[tuple[str, int, int]]) -> Sequence[bytes]:
        memory = self._running.memory()
        if self._system in PAIRS_CHANGED:
            turned = bytearray(len(memory))
            turned[::2], turned[1::2] = memory[1::2], memory[::2]
            memory = bytes(turned)
        return [memory[offset : offset + length] for _, offset, length in reads]

    def _do_capture_frame(self) -> Frame:
        if self._put_back is not None:
            return self._put_back
        if not self._frames:  # nothing has been drawn yet
            self._do_advance_frames(1)
        width, height, pixels = self._running.screen()
        return Frame(width, height, 3, pixels, self._frames)

    def _do_set_input(self, pressed: frozenset[Button]) -> None:
        self._held = pressed

    def _do_watch_pad(self) -> frozenset[str]:
        return frozenset(b.name for b in self._held)  # no person holds a pad here

    def _do_advance_frames(self, n: int) -> None:
        core, held = self._running, [self._names[b] for b in self._held]
        self._due = max(self._due, self._clock()) + n / (FRAMES_A_SECOND * self._speed)
        for left in reversed(range(n)):
            core.run(held, picture=left == 0)
        self._put_back = None
        self._frames += n
        wait = self._due - self._clock()
        if wait > 0:
            self._sleep(wait)

    def _do_set_speed(self, multiplier: float) -> None:
        self._speed = multiplier

    def _do_save_state(self, slot: str) -> None:
        picture = self._do_capture_frame()  # first: with none yet, this plays a frame
        self._slots[slot] = (self._running.save(), picture)

    def _do_load_state(self, slot: str) -> None:
        if slot not in self._slots:
            raise ConfigurationError(f"No save state in slot {slot!r}.")
        saved, self._put_back = self._slots[slot]
        self._running.restore(saved)


__all__ = ["CONSOLES", "FRAMES_A_SECOND", "LibretroAdapter"]
