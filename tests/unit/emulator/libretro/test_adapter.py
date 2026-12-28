"""T-1270: a libretro core as the app's console."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from retro_ai_lab.core import Button, Capabilities, ConfigurationError, EmulatorError
from retro_ai_lab.emulator.base import EmulatorAdapter
from retro_ai_lab.emulator.libretro.adapter import FRAMES_A_SECOND, LATE, LibretroAdapter
from retro_ai_lab.testing.contract import AdapterContract
from tests.unit.emulator.libretro.made_up_core import MadeUpCore

RIGHT, A = Button("right", "Right"), Button("a", "A")


class Clock:
    def __init__(self) -> None:
        self.now, self.slept = 100.0, 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        assert seconds > 0
        self.now += seconds
        self.slept += seconds


class Bench:
    def __init__(self, folder: Path) -> None:
        self.folder, self.clock = folder, Clock()
        self.cores: list[MadeUpCore] = []
        self.made: list[LibretroAdapter] = []

    def console(self, game: str = "Some Game.nes", **kw: Any) -> LibretroAdapter:
        library, rom = self.folder / "made_up_libretro.so", self.folder / game
        library.write_bytes(b"code")
        rom.write_bytes(b"the game")

        def load(path: str) -> MadeUpCore:
            assert path == str(library)
            self.cores.append(MadeUpCore(**kw))
            return self.cores[-1]

        out = LibretroAdapter(
            library,
            rom,
            folder=self.folder / "own",
            load=load,
            own_process=False,
            clock=self.clock,
            sleep=self.clock.sleep,
        )
        self.made.append(out)
        return out

    def connected(self, game: str = "Some Game.nes", **kw: Any) -> LibretroAdapter:
        out = self.console(game, **kw)
        out.connect()
        return out


@pytest.fixture
def bench(tmp_path: Path) -> Iterator[Bench]:
    out = Bench(tmp_path)
    yield out
    for adapter in out.made:
        adapter.disconnect()


class TestLibretroContract(AdapterContract):
    """What every console of the app's does, this one does."""

    @pytest.fixture(autouse=True)
    def _bench(self, tmp_path: Path) -> Iterator[None]:
        self.folder, self.benches = tmp_path, list[Bench]()
        yield
        for bench in self.benches:
            for adapter in bench.made:
                adapter.disconnect()

    def make_adapter(self, capabilities: Capabilities | None = None) -> EmulatorAdapter:
        own = self.folder / str(len(self.benches))  # a core of its own
        own.mkdir()
        self.benches.append(Bench(own))
        return self.benches[-1].console()


def test_it_says_what_it_is(bench: Bench) -> None:
    console = bench.connected()
    assert console.capabilities() == Capabilities.all()
    info = console.game_info()
    assert (info.system, info.title) == ("NES", "Some Game")
    assert info.rom_hash == hashlib.sha1(b"the game").hexdigest().upper()
    assert console.buttons() == (RIGHT, A)
    (region,) = console.memory_regions()
    assert (region.name, region.size) == ("ram", 64)


@pytest.mark.parametrize(
    ("ending", "system", "region"),
    [
        ("nes", "NES", "ram"),
        ("SFC", "SNES", "wram"),
        ("smc", "SNES", "wram"),
        ("md", "GEN", "n68k_ram"),
        ("gb", "GB", "wram"),
        ("gbc", "GBC", "wram"),
        ("sms", "SMS", "main_ram"),
        ("gg", "GG", "main_ram"),
        ("xyz", "XYZ", "ram"),
    ],
)
def test_the_console_goes_by_the_game_file(
    bench: Bench, ending: str, system: str, region: str
) -> None:
    console = bench.connected(f"A game.{ending}")
    assert console.game_info().system == system
    assert [r.name for r in console.memory_regions()] == [region]


def test_only_a_pad_s_buttons_are_offered(bench: Bench) -> None:
    more = (b"Turbo A", b"(FDS) Insert/Eject", b"L", b"Select", b"6", b"D-pad Up", b"Start")
    names = [b.name for b in bench.connected(more_buttons=more).buttons()]
    assert names == ["right", "a", "l", "select", "n6", "up", "start"]


def test_a_step_plays_reads_and_looks(bench: Bench) -> None:
    console = bench.connected()
    step = console.step(4, pressed=[RIGHT], reads=[("ram", 0, 2), ("ram", 1, 1)], screenshot=True)
    assert step.reads == (bytes((4, 4)), bytes((4,)))
    assert step.frame is not None and step.frame.size == (3, 2) and step.frame.number == 4
    assert step.frame.pixel(0, 0) == (255, 0, 0)
    console.step(2)  # what was held is held until told otherwise
    assert console.read_memory("ram", 0, 3) == bytes((6, 6, 0))
    console.set_input([])
    console.advance_frames(1)
    assert console.read_memory("ram", 0, 2) == bytes((7, 6))


def test_the_picture_is_of_now_also_after_a_step_that_did_not_ask(bench: Bench) -> None:
    console = bench.connected()
    console.step(1, pressed=[], screenshot=True)
    console.step(9, pressed=[RIGHT])
    red = console.capture_frame().pixel(2, 1)[0]
    assert red == pytest.approx(255 * 9 / 31, abs=1)


def test_a_picture_before_the_first_frame(bench: Bench) -> None:
    """The app looks as soon as it is connected."""
    console = bench.connected()
    assert console.capture_frame().size == (3, 2)
    assert console.read_memory("ram", 0, 1) == bytes((1,))  # a frame was played for it


def test_a_save_made_before_the_first_frame_is_of_its_picture(bench: Bench) -> None:
    console = bench.connected()
    console.save_state("one")
    before = console.read_memory("ram", 0, 2)
    console.load_state("one")
    assert console.read_memory("ram", 0, 2) == before


def test_saves_go_by_name_and_bring_their_picture_back(bench: Bench) -> None:
    console = bench.connected()
    console.step(5, pressed=[RIGHT])
    console.save_state("one")
    then = console.capture_frame()
    console.step(9, pressed=[RIGHT])
    console.save_state("two")
    assert console.capture_frame().pixels != then.pixels
    console.load_state("one")
    assert console.read_memory("ram", 0, 2) == bytes((5, 5))
    assert console.capture_frame().pixels == then.pixels
    console.save_state("three")  # ... which a save made there keeps
    console.step(1, pressed=[])
    assert console.capture_frame().pixels == then.pixels  # its own: nothing has moved yet
    console.step(1, pressed=[RIGHT])
    assert console.capture_frame().pixels != then.pixels
    console.load_state("two")
    assert console.read_memory("ram", 0, 2) == bytes((14, 14))
    console.load_state("three")
    assert console.capture_frame().pixels == then.pixels
    with pytest.raises(ConfigurationError, match="four"):
        console.load_state("four")


def test_pairs_of_bytes_are_put_right_for_a_mega_drive(bench: Bench) -> None:
    console = bench.connected("A game.md")
    console.step(3, pressed=[RIGHT])
    console.step(1, pressed=[A])
    assert console.read_memory("n68k_ram", 0, 4) == bytes((3, 4, 0, 1))
    assert console.read_memory("n68k_ram", 1, 1) == bytes((4,))


def test_who_keeps_the_time_is_not_held_up_as_well(bench: Bench) -> None:
    """T-1277: the play clock asks for the frames that are due, late and in lumps now and
    then. Waiting here too kept the picture at 10 a second."""
    console, clock = bench.connected(), bench.clock
    for frames in [1, 1, 6, 2, 1, 5, 6, 6, 1, 1] * 5:
        clock.now += frames / FRAMES_A_SECOND
        console.advance_frames(frames)
    assert clock.slept == 0.0


def test_a_picture_is_seen_as_soon_as_it_is_drawn(bench: Bench) -> None:
    console, clock = bench.connected(), bench.clock
    run, drawn = bench.cores[0].retro_run.does, []  # type: ignore[attr-defined]

    def told() -> None:
        drawn.append(clock.now)
        run()

    bench.cores[0].retro_run.does = told  # type: ignore[attr-defined]
    for _ in range(20):
        console.advance_frames(4)
        assert clock.now == drawn[-1]
    assert clock.slept > 0.0  # it waited, but before it drew


def test_it_runs_no_faster_than_asked(bench: Bench) -> None:
    console, clock = bench.connected(), bench.clock
    for speed in (1.0, 2.0):
        console.set_speed(speed)
        clock.now, clock.slept = clock.now + 10.0, 0.0  # the app was busy
        for _ in range(150):
            console.step(4)
        due = 149 * 4 / (FRAMES_A_SECOND * speed)
        assert clock.slept == pytest.approx(due - LATE)  # and it hurries no more than that


def test_it_doesn_t_wait_when_it_is_behind(bench: Bench) -> None:
    console = bench.connected()
    console.set_speed(64.0)
    console.step(1)
    bench.clock.slept = 0.0
    run = bench.cores[0].retro_run.does  # type: ignore[attr-defined]

    def slowly() -> None:
        bench.clock.now += 0.01
        run()

    bench.cores[0].retro_run.does = slowly  # type: ignore[attr-defined]
    for _ in range(20):
        console.step(4)
    assert bench.clock.slept == 0.0


def test_connecting_again_starts_the_game_afresh(bench: Bench) -> None:
    console = bench.connected()
    console.step(5, pressed=[RIGHT])
    console.save_state("one")
    console.disconnect()
    assert bench.cores[0].calls[-1] == "deinit"
    console.connect()
    assert len(bench.cores) == 2 and console.read_memory("ram", 0, 2) == bytes((0, 0))
    with pytest.raises(ConfigurationError, match="one"):
        console.load_state("one")
    console.step(1)
    assert console.read_memory("ram", 0, 2) == bytes((1, 0))  # nothing is held any more


def test_what_is_wrong_with_the_files_is_said_on_connecting(bench: Bench) -> None:
    console = bench.console(takes=False)
    with pytest.raises((ConfigurationError, EmulatorError), match="can't play"):
        console.connect()
    assert not console.is_connected


def test_the_person_s_pad_is_what_was_set(bench: Bench) -> None:
    console = bench.connected()
    console.set_input([A])
    assert console.step(1, watch=True).pressed == frozenset({"a"})
