"""A libretro core as the app's console (T-1270).

The app runs the core itself, so a picture is there as soon as it is drawn; waiting for
BizHawk's is what takes most of a step of practice. The core runs in a process of its own
(T-1276), which may crash without taking the app along, unless ``own_process`` is false.
It is told a game and finds the core and a folder itself (T-1277), where it isn't told them.
Of a zip with several games it is told which: ``inside`` (T-1280).
Buttons and memory go by the names BizHawk has for them, so that what the AI finds out
about a game on one holds on the other. Saves are kept here, by name, for as long as the
game runs, and as a file where one is to last (T-1278); they are no other emulator's.
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import re
import struct
import tempfile
import time
import zlib
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any, ClassVar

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
from retro_ai_lab.emulator.libretro import cores, zipped
from retro_ai_lab.emulator.libretro.core import LibretroCore
from retro_ai_lab.emulator.libretro.process import CoreProcess

log = logging.getLogger(__name__)

FRAMES_A_SECOND = 60.0
# How far behind it may catch up, in seconds: as much as the play clock asks for at once.
LATE = 0.1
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
# A save's file: a number that tells it is whole, the picture's width, height and frame,
# the picture, and what the core saved.
_SAVE = struct.Struct("<IIIQ")
# A pad's buttons have names of one word. "Turbo A" or "(FDS) Insert/Eject" are the core's.
_PAD_BUTTON = re.compile(r"(?:d-?pad\s+)?(\w+)", re.IGNORECASE)


class LibretroAdapter(EmulatorAdapter):
    name = "libretro"
    display_name = "Built-in emulator"
    plays: ClassVar[tuple[str, ...]] = (*CONSOLES, zipped.ZIP)

    def __init__(
        self,
        library: Path | None = None,
        game: Path | None = None,
        *,
        inside: str | None = None,
        folder: Path | None = None,
        settings: Mapping[str, str] | None = None,
        load: Callable[[str], Any] = ctypes.CDLL,
        own_process: bool = True,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__()
        self._library, self._game, self._folder = library, game, folder
        self._settings, self._load, self._own_process = settings, load, own_process
        self._clock, self._sleep = clock, sleep
        self._inside = inside
        self._out: tempfile.TemporaryDirectory[str] | None = None  # a game out of its zip
        self._core: LibretroCore | CoreProcess | None = None
        self._begin()

    def _begin(self) -> None:
        self._names: dict[Button, str] = {}  # the app's buttons and the core's names
        self._held: frozenset[Button] = frozenset()
        self._slots: dict[str, tuple[bytes, Frame]] = {}
        self._saves: Path | None = None  # where their files are
        self._told_unkept = False
        self._put_back: Frame | None = None  # the picture of the save last loaded
        self._frames = 0
        self._speed = 1.0
        self._due = 0.0  # when the next frame may begin

    @property
    def _running(self) -> LibretroCore | CoreProcess:
        assert self._core is not None  # the base class lets nobody in before it is there
        return self._core

    def _open_game(self) -> Path:
        """The file of the game itself, taken out of its zip if it is in one (T-1280)."""
        if self._game is None:
            raise ConfigurationError("Pick a game file first.")
        if not self._game.is_file():
            raise ConfigurationError(f"There is no file {self._game}.")
        if not zipped.is_zip(self._game):
            return self._game
        inside = self._inside
        if inside is None:
            inside, *more = zipped.games_in(self._game)
            if more:
                raise ConfigurationError(
                    f"There are {len(more) + 1} games in {self._game.name}. Pick one of them."
                )
        self._out = tempfile.TemporaryDirectory(prefix="retro-ai-lab-", ignore_cleanup_errors=True)
        return zipped.take_out(self._game, inside, Path(self._out.name))

    def _put_away(self) -> None:
        if self._out is not None:
            self._out.cleanup()
            self._out = None

    def keep_states_in(self, folder: Path) -> None:
        """The core's own files go beside the save states of the other emulators."""
        self._folder = self._folder or folder / self.name

    def _do_connect(self, timeout_s: float) -> None:
        self._begin()
        self._put_away()
        try:
            self._start(self._open_game())
        except BaseException:
            self._put_away()
            raise

    def _start(self, game: Path) -> None:
        self._file = game
        ending = game.suffix.lstrip(".").lower()
        self._system, self._memory_name = CONSOLES.get(ending, (ending.upper(), "RAM"))
        self._region = identifier(self._memory_name)
        own = cores.own_cores()
        library = self._library or cores.find_core(self._file, cores.core_places(own))
        run_by: Callable[..., LibretroCore | CoreProcess] = LibretroCore
        if self._own_process:
            run_by = partial(CoreProcess, gone=self.mark_disconnected)
        folder = self._folder or own.parent / "states" / self.name
        core = run_by(
            library,
            self._file,
            folder=folder,
            settings=self._settings,
            load=self._load,
        )
        for text in core.buttons:
            if (found := _PAD_BUTTON.fullmatch(text.strip())) is not None:
                self._names[Button(identifier(found[1]), found[1])] = text
        self._hash = hashlib.sha1(self._file.read_bytes()).hexdigest().upper()
        self._size = len(core.memory())
        # A save is of one game in one core, and of that version of it.
        one = f"{self._hash}|{core.name}|{core.version}"
        self._saves = folder / "saves" / hashlib.sha1(one.encode()).hexdigest()[:16]
        self._core = core

    def _do_disconnect(self) -> None:
        if self._core is not None:
            self._core.close()
            self._core = None
        self._put_away()

    def _do_check_link(self) -> bool:
        return not isinstance(self._core, CoreProcess) or self._core.running()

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
        now = self._clock()
        if self._due > now:  # before, not after: a picture is seen as soon as it is drawn
            self._sleep(self._due - now)
        self._due = max(self._due, now - LATE) + n / (FRAMES_A_SECOND * self._speed)
        core.play(held, n)
        self._put_back = None
        self._frames += n

    def _do_set_speed(self, multiplier: float) -> None:
        self._speed = multiplier

    def _do_save_state(self, slot: str) -> None:
        picture = self._do_capture_frame()  # first: with none yet, this plays a frame
        self._slots[slot] = (self._running.save(), picture)

    def _do_keep_state(self, slot: str) -> None:
        assert self._saves is not None  # connected, so it is known
        if slot not in self._slots:
            raise ConfigurationError(f"No save state in slot {slot!r}.")
        saved, picture = self._slots[slot]
        held = _SAVE.pack(0, picture.width, picture.height, picture.number) + picture.pixels + saved
        held = struct.pack("<I", zlib.crc32(held[4:])) + held[4:]
        file = self._saves / f"{slot}.state"
        new = file.with_suffix(".new")  # the old one stays until this is whole
        try:
            self._saves.mkdir(parents=True, exist_ok=True)
            new.write_bytes(held)
            os.replace(new, file)
        except OSError as exc:
            if not self._told_unkept:
                log.warning("A save won't last until the next time: %s (%s).", file, exc)
            self._told_unkept = True

    def _do_load_state(self, slot: str) -> None:
        if slot not in self._slots:
            self._slots[slot] = self._kept(slot)
        saved, picture = self._slots[slot]
        self._running.restore(saved)
        self._put_back = picture

    def _kept(self, slot: str) -> tuple[bytes, Frame]:
        """The save of an earlier sitting."""
        assert self._saves is not None  # connected, so it is known
        none = ConfigurationError(f"No save state in slot {slot!r}.")
        try:
            held = (self._saves / f"{slot}.state").read_bytes()
        except OSError:
            raise none from None
        if len(held) < _SAVE.size:
            raise none
        whole, width, height, number = _SAVE.unpack_from(held)
        if whole != zlib.crc32(held[4:]):
            raise none
        end = _SAVE.size + width * height * 3
        return held[end:], Frame(width, height, 3, held[_SAVE.size : end], number)


__all__ = ["CONSOLES", "FRAMES_A_SECOND", "LibretroAdapter"]
