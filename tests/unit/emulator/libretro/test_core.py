"""T-1269: a libretro core with a game in it, run from Python."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from retro_ai_lab.core import ConfigurationError, EmulatorError
from retro_ai_lab.emulator.libretro.core import LibretroCore
from tests.unit.emulator.libretro.made_up_core import MadeUpCore

NONE: frozenset[str] = frozenset()
COLOURS = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255), (0, 0, 0)]


class Bench:
    """Starts made-up cores on files that are there, and lets go of them after a test."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.library, self.game = folder / "made_up_libretro.so", folder / "game.bin"
        self.library.write_bytes(b"code")
        self.game.write_bytes(b"the game")
        self.made: list[LibretroCore] = []

    def start(self, core: Any, **kw: Any) -> LibretroCore:
        own = self.folder / "own"
        out = LibretroCore(self.library, self.game, folder=own, load=lambda _: core, **kw)
        self.made.append(out)
        return out


@pytest.fixture
def bench(tmp_path: Path) -> Iterator[Bench]:
    out = Bench(tmp_path)
    yield out
    for core in out.made:
        core.close()


def pixels(core: LibretroCore) -> list[tuple[int, ...]]:
    width, height, raw = core.screen()
    assert (width, height) == (3, 2) and len(raw) == 3 * 2 * 3
    return [tuple(raw[i : i + 3]) for i in range(0, len(raw), 3)]


def test_it_starts_a_core_with_a_game(bench: Bench) -> None:
    made = MadeUpCore()
    core = bench.start(made)
    assert (core.name, core.version, core.extensions) == ("Made up", "1.0", ("bin", "rom"))
    path, data = made.given or (b"", b"")
    assert Path(path.decode()) == bench.game and data == b"the game"
    assert made.said["pad"] == (0, 1)  # an ordinary pad in the first port
    assert made.calls.index("set_environment") < made.calls.index("init")  # when it asks


def test_a_core_that_reads_the_file_itself_gets_its_path_alone(bench: Bench) -> None:
    made = MadeUpCore(full_path=True)
    bench.start(made)
    path, data = made.given or (b"", b"?")
    assert Path(path.decode()) == bench.game and data == b""


def test_it_answers_what_a_core_asks(bench: Bench) -> None:
    made = MadeUpCore()
    bench.start(made)
    own = str(bench.folder / "own").encode()
    assert (bench.folder / "own").is_dir()
    assert made.answers["system"] == made.answers["saves"] == own
    assert made.answers["format"] and made.answers["settings"] and made.answers["described"]
    assert made.answers["speed"] == (True, b"slow")  # the first named is the core's default
    assert made.answers["other"] == made.answers["odd"] == (False, None)
    assert made.answers["log"] and not made.answers["on trial"]
    assert made.answers["can say the same"] == (True, True)
    assert made.answers["settings changed"] == (True, False)


def test_a_setting_can_be_chosen(bench: Bench) -> None:
    made = MadeUpCore()
    bench.start(made, settings={"speed": "fast"})
    assert made.answers["speed"] == (True, b"fast")
    assert made.answers["odd"] == (False, None)


def test_the_buttons_are_the_first_pad_s_as_the_core_names_them(bench: Bench) -> None:
    core = bench.start(MadeUpCore())
    assert core.buttons == ("D-Pad Right", "A")


def test_a_frame_is_played_with_the_buttons_held(bench: Bench) -> None:
    core = bench.start(MadeUpCore())
    core.run(NONE)
    core.run(frozenset({"D-Pad Right"}))
    core.run(frozenset({"D-Pad Right", "A"}))
    core.run(NONE)
    assert core.memory()[:4] == bytes((4, 2, 1, 0))  # and no other pad or device holds them
    with pytest.raises(ConfigurationError, match="jump"):
        core.run(frozenset({"jump"}))
    assert core.memory()[0] == 4


@pytest.mark.parametrize("held_by", ["1555", "8888", "565"])
@pytest.mark.parametrize("padding", [0, 8])
def test_the_picture_is_red_green_and_blue(bench: Bench, held_by: str, padding: int) -> None:
    core = bench.start(MadeUpCore(held_by, padding=padding))
    core.run(NONE)
    assert pixels(core) == [*COLOURS, (0, 0, 0)]
    core.run(frozenset({"D-Pad Right"}))
    assert pixels(core)[-1][0] > 0 and pixels(core)[-1][1:] == (0, 0)


def test_a_way_to_hold_pixels_that_the_app_can_t_read_is_refused(bench: Bench) -> None:
    made = MadeUpCore("another way")
    bench.start(made)
    assert not made.answers["format"]  # the core then keeps to the first way, or won't start


def test_the_picture_can_be_left_out_and_the_last_one_stays(bench: Bench) -> None:
    made = MadeUpCore()
    core = bench.start(made)
    with pytest.raises(EmulatorError, match="picture"):
        core.screen()
    core.run(NONE)
    before = pixels(core)
    core.run(frozenset({"D-Pad Right"}), picture=False)
    assert pixels(core) == before
    made.same = True
    core.run(NONE)  # "the same as the last"
    assert pixels(core) == before
    made.same = False
    core.run(NONE)
    assert pixels(core) != before


@pytest.mark.parametrize("by_map", [False, True])
def test_the_memory_is_the_console_s(bench: Bench, by_map: bool) -> None:
    core = bench.start(MadeUpCore(ram_by_map=by_map))
    core.run(NONE)
    assert len(core.memory()) == 64 and core.memory()[:2] == bytes((1, 0))
    core.run(NONE)
    assert core.memory()[0] == 2


def test_a_save_puts_everything_back(bench: Bench) -> None:
    core = bench.start(MadeUpCore())
    core.run(frozenset({"A"}))
    saved, was = core.save(), core.memory()
    for _ in range(3):
        core.run(frozenset({"D-Pad Right"}))
    assert core.memory() != was
    core.restore(saved)
    assert core.memory() == was and isinstance(saved, bytes)


def test_a_core_that_cannot_save_says_so(bench: Bench) -> None:
    core = bench.start(MadeUpCore(saves=False))
    with pytest.raises(EmulatorError, match="save"):
        core.save()
    with pytest.raises(EmulatorError, match="save"):
        core.restore(b"x" * 64)


@pytest.mark.parametrize("which", ["library", "game"])
def test_a_missing_file_is_named(bench: Bench, which: str) -> None:
    path = getattr(bench, which)
    path.unlink()
    with pytest.raises(ConfigurationError, match=path.name):
        bench.start(MadeUpCore())


def test_what_is_no_core_is_said_to_be_none(bench: Bench) -> None:
    def broken(path: str) -> Any:
        raise OSError("invalid ELF header")

    with pytest.raises(ConfigurationError, match="can't be loaded: invalid ELF"):
        LibretroCore(bench.library, bench.game, folder=bench.folder, load=broken)
    with pytest.raises(ConfigurationError, match="no libretro core"):
        bench.start(MadeUpCore(lacks="run"))
    with pytest.raises(ConfigurationError, match="version 2"):
        bench.start(MadeUpCore(version=2))
    bench.start(MadeUpCore())  # none of them is in the way of the next


def test_a_game_the_core_won_t_take_is_named(bench: Bench) -> None:
    made = MadeUpCore(takes=False)
    with pytest.raises(ConfigurationError, match=r"Made up.*game\.bin"):
        bench.start(made)
    assert made.calls[-1] == "deinit" and "unload_game" not in made.calls
    bench.start(MadeUpCore())


def test_a_core_runs_once_at_a_time(bench: Bench) -> None:
    """A library is in the program once: a second game would be played over the first."""
    made = MadeUpCore()
    core = bench.start(made)
    with pytest.raises(ConfigurationError, match="already"):
        bench.start(MadeUpCore())
    core.close()
    assert made.calls[-2:] == ["unload_game", "deinit"]
    count = len(made.calls)
    core.close()  # again does nothing
    assert len(made.calls) == count
    for ask in (lambda: core.run(NONE), core.memory, core.save, core.screen):
        with pytest.raises(EmulatorError, match="closed"):
            ask()
    bench.start(MadeUpCore())


@pytest.mark.parametrize(("held_by", "green"), [("565", 6), ("1555", 5)])
def test_every_colour_of_two_bytes_is_told_right(bench: Bench, held_by: str, green: int) -> None:
    """T-1276: colours are looked up in a list made once. All 65,536 of them, as the sum has it."""
    core = bench.start(MadeUpCore(held_by))
    core._picture = (256, 256, 512, b"".join(n.to_bytes(2, "little") for n in range(1 << 16)))
    width, height, raw = core.screen()
    assert (width, height, len(raw)) == (256, 256, 3 << 16)
    most = (1 << green) - 1
    parts = ((5 + green, 31), (5, most), (0, 31))
    assert raw == bytes(
        (n >> at & full) * 255 // full for n in range(1 << 16) for at, full in parts
    )
