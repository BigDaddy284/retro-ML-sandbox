"""A core in Python with the functions of a libretro one, for the tests.

Its game: ``ram[0]`` counts frames, ``ram[1]`` the frames "right" was held for, ``ram[2]``
those the button described as "A" was. Its picture is 3 by 2: red, green, blue on the top
row; white, black, and red as strong as ``ram[1]`` on the bottom one.
"""

from __future__ import annotations

import ctypes as c
import os
import time
from collections.abc import Callable
from typing import Any

from retro_ai_lab.emulator.libretro import core as real

RIGHT, A = 7, 8
WIDTH, HEIGHT = 3, 2
MASK = 0x10000  # marks the questions still on trial in libretro's own list


class Function:
    """What ctypes makes of a function in a library: it can be called, and told types."""

    def __init__(self, does: Callable[..., Any]) -> None:
        self.does = does
        self.restype: Any = c.c_int
        self.argtypes: Any = None

    def __call__(self, *args: Any) -> Any:
        return self.does(*args)


class MadeUpCore:
    """``held_by`` says how it holds pixels: "1555", "8888" or "565"."""

    edition = b"1.0"

    def __init__(
        self,
        held_by: str = "565",
        *,
        takes: bool = True,
        full_path: bool = False,
        ram_by_map: bool = False,
        padding: int = 6,
        version: int = 1,
        lacks: str = "",
        picture: bool = True,
        saves: bool = True,
        more_buttons: tuple[bytes, ...] = (),
    ) -> None:
        self.more_buttons = more_buttons
        self.held_by, self.takes, self.full_path = held_by, takes, full_path
        self.ram_by_map, self.padding, self.version = ram_by_map, padding, version
        self.picture, self.saves = picture, saves
        self.ram = (c.c_uint8 * 64)()
        self.calls: list[str] = []
        self.answers: dict[str, Any] = {}  # what the app said to its questions
        self.given: tuple[bytes, bytes] | None = None  # the game's path and data
        self.same = False  # the next frame is as the last
        self.said: dict[str, Any] = {}
        for name in real.FUNCTIONS:
            if name != lacks:
                does = getattr(self, name, None) or self._setter(name)
                setattr(self, "retro_" + name, Function(does))

    def _setter(self, name: str) -> Callable[..., Any]:
        def keep(value: Any, *more: Any) -> None:
            self.calls.append(name)
            self.said[name] = (value, *more) if more else value

        return keep

    # what a core does

    def api_version(self) -> int:
        return self.version

    def get_system_info(self, at: Any) -> None:
        info = at._obj
        info.name, info.version, info.extensions = b"Made up", self.edition, b"bin|rom"
        info.need_fullpath = self.full_path

    def ask(self, number: int, thing: Any = None) -> bool:
        where = None if thing is None else c.cast(c.byref(thing), c.c_void_p)
        return bool(self.said["set_environment"](number, where))

    def init(self) -> None:
        self.calls.append("init")
        kinds = {"1555": 0, "8888": 1, "565": 2, "another way": 7}
        self.answers["format"] = self.ask(10, c.c_int(kinds[self.held_by]))
        folder = c.c_char_p()
        self.ask(9, folder)
        self.answers["system"] = folder.value
        self.ask(31, folder)
        self.answers["saves"] = folder.value
        wanted = (real.Setting * 3)(
            real.Setting(b"speed", b"How fast; slow|fast"), real.Setting(b"odd", b"nothing to say")
        )
        self.answers["settings"] = self.ask(16, wanted)
        for name in ("speed", "other", "odd"):
            one = real.Setting(name.encode(), None)
            self.answers[name] = (self.ask(15, one), one.value)
        log = real.Log()
        self.answers["log"] = self.ask(27, log)
        log.write(1, b"a line %d")  # cores write without looking whether they may
        self.answers["on trial"] = self.ask(99 | MASK, c.c_int())
        yes = c.c_bool(False)
        self.answers["can say the same"] = (self.ask(3, yes), yes.value)
        yes = c.c_bool(True)
        self.answers["settings changed"] = (self.ask(17, yes), yes.value)

    def load_game(self, at: Any) -> bool:
        game = at._obj
        data = c.string_at(game.data, game.size) if game.data else b""
        self.given = (game.path, data)
        names = [(0, RIGHT, b"D-Pad Right"), (0, A, b"A"), (1, A, b"Other pad's A"), (0, 99, b"?")]
        names += [(0, 14, text) for text in self.more_buttons]
        told = (real.Described * (len(names) + 1))()
        for i, (port, number, text) in enumerate(names):
            told[i] = real.Described(port, 1, 0, number, text)
        told[3].device = 2  # a mouse has no pad's buttons
        self.answers["described"] = self.ask(11, told)
        if self.ram_by_map:
            parts = (real.Part * 3)()
            self._other = (c.c_uint8 * 8)()
            parts[0].ptr, parts[0].len = c.addressof(self.ram), 0  # says nothing
            parts[1].flags, parts[1].ptr = real.WORK_MEMORY, c.addressof(self.ram)
            parts[1].offset, parts[1].len = 0, 64
            parts[2].ptr, parts[2].len = c.addressof(self._other), 8  # the cartridge's
            self._parts = parts
            self.ask(36 | MASK, real.Map(parts, 3))
        return self.takes

    def set_controller_port_device(self, port: int, device: int) -> None:
        self.said["pad"] = (port, device)

    def run(self) -> None:
        self.said["set_input_poll"]()
        held = self.said["set_input_state"]
        self.ram[0] = (self.ram[0] + 1) % 256
        self.ram[1] = (self.ram[1] + bool(held(0, 1, 0, RIGHT))) % 256
        self.ram[2] = (self.ram[2] + bool(held(0, 1, 0, A))) % 256
        self.ram[3] |= bool(held(1, 1, 0, RIGHT)) | bool(held(0, 2, 0, RIGHT)) << 1
        self.said["set_audio_sample"](0, 0)
        assert self.said["set_audio_sample_batch"](None, 7) == 7
        if not self.picture:
            return
        if self.same:
            self.said["set_video_refresh"](None, WIDTH, HEIGHT, 0)
            return
        red = self.ram[1] % 32 * 255 // 31
        colours = [
            [(255, 0, 0), (0, 255, 0), (0, 0, 255)],
            [(255, 255, 255), (0, 0, 0), (red, 0, 0)],
        ]
        rows = b"".join(b"".join(map(self.pixel, row)) + b"\xaa" * self.padding for row in colours)
        self.said["set_video_refresh"](rows, WIDTH, HEIGHT, len(rows) // HEIGHT)

    def pixel(self, colour: tuple[int, int, int]) -> bytes:
        red, green, blue = colour
        if self.held_by == "8888":
            return bytes((blue, green, red, 0x77))
        if self.held_by == "565":
            return (red >> 3 << 11 | green >> 2 << 5 | blue >> 3).to_bytes(2, "little")
        return (0x8000 | red >> 3 << 10 | green >> 3 << 5 | blue >> 3).to_bytes(2, "little")

    def get_memory_data(self, kind: int) -> int | None:
        return None if self.ram_by_map or kind != 2 else c.addressof(self.ram)

    def get_memory_size(self, kind: int) -> int:
        return 0 if self.ram_by_map or kind != 2 else 64

    def serialize_size(self) -> int:
        return 64 if self.saves else 0

    def serialize(self, where: Any, size: int) -> bool:
        c.memmove(where, self.ram, size)
        return self.saves

    def unserialize(self, where: Any, size: int) -> bool:
        c.memmove(self.ram, where, size)
        return self.saves

    def unload_game(self) -> None:
        self.calls.append("unload_game")

    def deinit(self) -> None:
        self.calls.append("deinit")


class Crashes(MadeUpCore):
    """Takes its process with it as soon as "A" is held."""

    def run(self) -> None:
        super().run()
        if self.ram[2]:
            os._exit(3)


class Hangs(MadeUpCore):
    """Plays no further once "A" is held."""

    def run(self) -> None:
        super().run()
        while self.ram[2]:
            time.sleep(0.01)


class SaysItsSpeed(MadeUpCore):
    """``ram[10]`` on: the "speed" it was told to play at, as text."""

    def load_game(self, at: Any) -> bool:
        _, speed = self.answers["speed"]
        for i, letter in enumerate(speed):
            self.ram[10 + i] = letter
        return super().load_game(at)


# What a process of its own can be told to load: a function that it finds by its name.


def made_up(path: str) -> MadeUpCore:
    return MadeUpCore()


def crashes(path: str) -> MadeUpCore:
    return Crashes()


def hangs(path: str) -> MadeUpCore:
    return Hangs()


def never_loads(path: str) -> MadeUpCore:
    time.sleep(60)
    return MadeUpCore()


def refuses_saves(path: str) -> MadeUpCore:
    return MadeUpCore(saves=False)


def breaks(path: str) -> MadeUpCore:
    raise KeyError("something nobody thought of")


def says_its_speed(path: str) -> MadeUpCore:
    return SaysItsSpeed()
