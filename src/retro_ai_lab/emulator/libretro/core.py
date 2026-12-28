"""One libretro core with one game in it, run from Python (T-1269).

A libretro core is an emulator in a single library file. All of them have the same few
functions: take a game, play one frame, save, load, say where the console's memory is. The
core asks for what it needs (the buttons, where to put the picture) by calling back. That
is all in the C language's own terms, so Python's ``ctypes`` can talk to it and nothing
has to be installed. The functions and numbers here are those of ``libretro.h``, API
version 1.

A library is in the program once, with one game's state in it, so a core runs one game at
a time. Nothing here knows the rest of the app; the adapter does.
"""

from __future__ import annotations

import ctypes as c
import os
from collections.abc import Callable, Iterable, Mapping
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from retro_ai_lab.core import ConfigurationError, EmulatorError

API_VERSION = 1
PAD = 1  # the ordinary pad, among the things a port can hold
WORK_RAM = 2  # the console's work memory, among the kinds a core is asked for
WORK_MEMORY = 1 << 2  # ... and among the marks on a part of its map
ON_TRIAL = 0x10000  # marks what libretro calls experimental

# What a core asks of the app, by number.
CAN_SAY_SAME, SYSTEM_FOLDER, PIXEL_FORMAT, DESCRIBE_BUTTONS = 3, 9, 10, 11
GET_SETTING, SETTINGS, SETTINGS_CHANGED, GET_LOG, SAVE_FOLDER = 15, 16, 17, 27, 31
MEMORY_MAP = 36 | ON_TRIAL


class Game(c.Structure):
    _fields_ = [
        ("path", c.c_char_p),
        ("data", c.c_void_p),
        ("size", c.c_size_t),
        ("meta", c.c_char_p),
    ]


class About(c.Structure):
    _fields_ = [
        ("name", c.c_char_p),
        ("version", c.c_char_p),
        ("extensions", c.c_char_p),
        ("need_fullpath", c.c_bool),
        ("block_extract", c.c_bool),
    ]


class Setting(c.Structure):
    _fields_ = [("key", c.c_char_p), ("value", c.c_char_p)]


class Described(c.Structure):
    _fields_ = [
        ("port", c.c_uint),
        ("device", c.c_uint),
        ("index", c.c_uint),
        ("id", c.c_uint),
        ("text", c.c_char_p),
    ]


class Part(c.Structure):
    _fields_ = [
        ("flags", c.c_uint64),
        ("ptr", c.c_void_p),
        ("offset", c.c_size_t),
        ("start", c.c_size_t),
        ("select", c.c_size_t),
        ("disconnect", c.c_size_t),
        ("len", c.c_size_t),
        ("space", c.c_char_p),
    ]


class Map(c.Structure):
    _fields_ = [("parts", c.POINTER(Part)), ("count", c.c_uint)]


# The real one takes any number of values after the text; they are left where they are.
WriteLog = c.CFUNCTYPE(None, c.c_int, c.c_char_p)


class Log(c.Structure):
    _fields_ = [("write", WriteLog)]


Environment = c.CFUNCTYPE(c.c_bool, c.c_uint, c.c_void_p)
ShowPicture = c.CFUNCTYPE(None, c.c_void_p, c.c_uint, c.c_uint, c.c_size_t)
PlaySound = c.CFUNCTYPE(None, c.c_int16, c.c_int16)
PlaySounds = c.CFUNCTYPE(c.c_size_t, c.c_void_p, c.c_size_t)
LookAtPads = c.CFUNCTYPE(None)
IsHeld = c.CFUNCTYPE(c.c_int16, c.c_uint, c.c_uint, c.c_uint, c.c_uint)

# Every function used, with what it takes and gives.
FUNCTIONS: dict[str, tuple[tuple[Any, ...], Any]] = {
    "api_version": ((), c.c_uint),
    "get_system_info": ((c.POINTER(About),), None),
    "set_environment": ((Environment,), None),
    "set_video_refresh": ((ShowPicture,), None),
    "set_audio_sample": ((PlaySound,), None),
    "set_audio_sample_batch": ((PlaySounds,), None),
    "set_input_poll": ((LookAtPads,), None),
    "set_input_state": ((IsHeld,), None),
    "init": ((), None),
    "load_game": ((c.POINTER(Game),), c.c_bool),
    "set_controller_port_device": ((c.c_uint, c.c_uint), None),
    "run": ((), None),
    "get_memory_data": ((c.c_uint,), c.c_void_p),
    "get_memory_size": ((c.c_uint,), c.c_size_t),
    "serialize_size": ((), c.c_size_t),
    "serialize": ((c.c_void_p, c.c_size_t), c.c_bool),
    "unserialize": ((c.c_void_p, c.c_size_t), c.c_bool),
    "unload_game": ((), None),
    "deinit": ((), None),
}

_running: set[Path] = set()  # the libraries with a game in them


class LibretroCore:
    """``library`` with ``game`` in it. ``folder`` is where the core may keep files.
    ``settings`` are choices other than the core's own, by the names it has for them."""

    def __init__(
        self,
        library: Path,
        game: Path,
        *,
        folder: Path,
        settings: Mapping[str, str] | None = None,
        load: Callable[[str], Any] = c.CDLL,
    ) -> None:
        self._open = False
        for path in (library, game):
            if not path.is_file():
                raise ConfigurationError(f"There is no file {path}.")
        self._key = library.resolve()
        if self._key in _running:
            raise ConfigurationError(f"{library.name} is already playing a game.")
        self._call = self._functions(library, load)
        folder.mkdir(parents=True, exist_ok=True)
        self._folder = os.fsencode(folder)
        self._settings: dict[bytes, bytes] = {}  # as the core tells them
        self._chosen = {k.encode(): v.encode() for k, v in (settings or {}).items()}
        self._pad: dict[str, int] = {}  # the first pad's buttons: name and number
        self._held: frozenset[int] = frozenset()
        self._format = 0
        self._wanted = True
        self._picture: tuple[int, int, int, bytes] | None = None  # as the core holds it
        self._parts: list[tuple[int, int]] = []  # of work memory, by the core's map
        # The core keeps these for as long as it runs, so they must be kept here too.
        self._quiet = WriteLog(lambda level, text: None)
        self._backs = {
            "set_environment": Environment(self._answer),
            "set_video_refresh": ShowPicture(self._show),
            "set_audio_sample": PlaySound(lambda left, right: None),
            "set_audio_sample_batch": PlaySounds(lambda sounds, count: count),
            "set_input_poll": LookAtPads(lambda: None),
            "set_input_state": IsHeld(self._is_held),
        }
        about = About()
        self._call["get_system_info"](c.byref(about))
        self.name = _text(about.name)
        self.version = _text(about.version)
        self.extensions = tuple(e for e in _text(about.extensions).lower().split("|") if e)
        for name, back in self._backs.items():
            self._call[name](back)
        self._call["init"]()
        self._data = b"" if about.need_fullpath else game.read_bytes()
        given = Game(os.fsencode(game), None, len(self._data), None)
        if self._data:
            given.data = c.cast(c.c_char_p(self._data), c.c_void_p)
        if not self._call["load_game"](c.byref(given)):
            self._call["deinit"]()
            raise ConfigurationError(f"{self.name} can't play {game.name}.")
        self._call["set_controller_port_device"](0, PAD)
        self._open = True
        _running.add(self._key)

    @staticmethod
    def _functions(library: Path, load: Callable[[str], Any]) -> dict[str, Any]:
        try:
            loaded = load(str(library))
            out = {name: getattr(loaded, f"retro_{name}") for name in FUNCTIONS}
        except OSError as exc:
            raise ConfigurationError(f"{library.name} can't be loaded: {exc}") from exc
        except AttributeError as exc:
            raise ConfigurationError(f"{library.name} is no libretro core: {exc}") from exc
        for name, (takes, gives) in FUNCTIONS.items():
            out[name].argtypes, out[name].restype = list(takes), gives
        version = out["api_version"]()
        if version != API_VERSION:
            raise ConfigurationError(
                f"{library.name} is a core of version {version}; the app knows version "
                f"{API_VERSION}."
            )
        return out

    # ------------------------------------------------------------ playing

    @property
    def buttons(self) -> tuple[str, ...]:
        """The first pad's buttons, as the core names them."""
        return tuple(self._pad)

    def run(self, held: Iterable[str], *, picture: bool = True) -> None:
        """Play one frame with the buttons ``held``. Without its ``picture`` it is sooner
        done, and :meth:`screen` stays at the one before."""
        self._check_open()
        try:
            self._held = frozenset(self._pad[name] for name in held)
        except KeyError as exc:
            raise ConfigurationError(f"{self.name} has no button {exc.args[0]!r}.") from None
        self._wanted = picture
        self._call["run"]()

    def play(self, held: Iterable[str], frames: int) -> None:
        """Play so many frames with the buttons ``held``, the last with its picture."""
        held = tuple(held)
        for left in reversed(range(frames)):
            self.run(held, picture=left == 0)

    def screen(self) -> tuple[int, int, bytes]:
        """The width and height of the last picture taken, and its red, green and blue."""
        self._check_open()
        if self._picture is None:
            raise EmulatorError("The core has shown no picture yet.")
        width, height, pitch, raw = self._picture
        if self._format == 1:
            rows = np.frombuffer(raw, np.uint8).reshape(height, pitch)
            told, order = rows[:, : width * 4], (2, 1, 0)
        else:
            dots = np.frombuffer(raw, "<u2").reshape(height, pitch // 2)[:, :width]
            looked_up = _colours(6 if self._format == 2 else 5).take(dots)
            told, order = looked_up.view(np.uint8), (0, 1, 2)
        four = told.reshape(height, width, 4)
        out = np.empty((height, width, 3), np.uint8)
        for i, at in enumerate(order):  # one by one: far sooner done than all in one go
            out[:, :, i] = four[:, :, at]
        return width, height, out.tobytes()

    def memory(self) -> bytes:
        """The console's work memory."""
        self._check_open()
        where = self._call["get_memory_data"](WORK_RAM)
        if where:
            return c.string_at(where, self._call["get_memory_size"](WORK_RAM))
        return b"".join(c.string_at(at, size) for at, size in self._parts)

    def save(self) -> bytes:
        self._check_open()
        size = self._call["serialize_size"]()
        out = c.create_string_buffer(size)
        if not size or not self._call["serialize"](out, size):
            raise EmulatorError(f"{self.name} can't save this game.")
        return out.raw

    def restore(self, saved: bytes) -> None:
        self._check_open()
        if not self._call["unserialize"](c.create_string_buffer(saved, len(saved)), len(saved)):
            raise EmulatorError(f"{self.name} can't go back to that save.")

    def close(self) -> None:
        if not self._open:
            return
        self._open = False
        _running.discard(self._key)
        self._call["unload_game"]()
        self._call["deinit"]()

    def _check_open(self) -> None:
        if not self._open:
            raise EmulatorError("The core is closed.")

    # ------------------------------------------------------------ what the core calls

    def _answer(self, asked: int, where: int | None) -> bool:
        """The core asks for something, or tells something. False: the app doesn't know."""
        if where is None:
            return False
        if asked == CAN_SAY_SAME:
            c.cast(where, c.POINTER(c.c_bool))[0] = True
        elif asked == SETTINGS_CHANGED:
            c.cast(where, c.POINTER(c.c_bool))[0] = False
        elif asked in (SYSTEM_FOLDER, SAVE_FOLDER):
            c.cast(where, c.POINTER(c.c_char_p))[0] = self._folder
        elif asked == PIXEL_FORMAT:
            self._format = c.cast(where, c.POINTER(c.c_int))[0]
            return self._format in (0, 1, 2)
        elif asked == GET_LOG:  # some cores write to it without asking whether there is one
            c.cast(where, c.POINTER(Log))[0].write = self._quiet
        elif asked == SETTINGS:
            for one in _until(c.cast(where, c.POINTER(Setting)), "key"):
                _, _, choices = one.value.partition(b"; ")
                if choices:  # the first is the core's own
                    self._settings[one.key] = choices.split(b"|")[0]
        elif asked == GET_SETTING:
            one = c.cast(where, c.POINTER(Setting))[0]
            one.value = (self._settings | self._chosen).get(one.key)
            return one.value is not None
        elif asked == DESCRIBE_BUTTONS:
            told = _until(c.cast(where, c.POINTER(Described)), "text")
            self._pad = {_text(b.text): b.id for b in told if (b.port, b.device) == (0, PAD)}
        elif asked == MEMORY_MAP:
            told_map = c.cast(where, c.POINTER(Map))[0]
            parts = [told_map.parts[i] for i in range(told_map.count)]
            work = sorted((p for p in parts if p.flags & WORK_MEMORY), key=lambda p: p.start)
            self._parts = [(p.ptr + p.offset, p.len) for p in work if p.ptr]
        else:
            return False
        return True

    def _show(self, pixels: int | None, width: int, height: int, pitch: int) -> None:
        if pixels and self._wanted:  # none: the same as the last
            self._picture = (width, height, pitch, c.string_at(pixels, pitch * height))

    def _is_held(self, port: int, device: int, index: int, number: int) -> int:
        return int(port == 0 and device == PAD and number in self._held)


@cache
def _colours(green: int) -> np.ndarray[Any, np.dtype[np.uint32]]:
    """Red, green, blue and nothing, a byte each, for every colour of two bytes: five bits
    of red, ``green`` of green, five of blue. Looking a picture up here takes a third of
    the time of working it out (T-1276)."""
    dots = np.arange(1 << 16, dtype=np.uint32)
    out = np.zeros((1 << 16, 4), np.uint8)
    for i, (at, bits) in enumerate(((5 + green, 5), (5, green), (0, 5))):
        most = (1 << bits) - 1
        out[:, i] = (dots >> at & most) * 255 // most
    return out.view(np.uint32).reshape(-1)


def _text(raw: bytes | None) -> str:
    return (raw or b"").decode("utf-8", "replace")


def _until(rows: Any, last: str) -> Iterable[Any]:
    """The rows of a list that ends with one whose ``last`` is nothing."""
    i = 0
    while getattr(rows[i], last) is not None:
        yield rows[i]
        i += 1


__all__ = ["LibretroCore"]
