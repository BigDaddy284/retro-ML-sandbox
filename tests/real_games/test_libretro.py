"""T-1269, T-1270, T-1276: a real libretro core, where stable-retro is installed and brings one."""

from __future__ import annotations

import gzip
from collections.abc import Iterator
from pathlib import Path

import pytest

from retro_ai_lab.emulator.libretro import LibretroAdapter, LibretroCore

GAME = "Airstriker-Genesis-v0"  # comes with stable-retro and is free


# The game reads an odd address, which a real console, and the core, would stop at.
LENIENT = {"genesis_plus_gx_addr_error": "disabled"}


@pytest.fixture
def files() -> tuple[Path, Path]:
    retro = pytest.importorskip("stable_retro")
    home = Path(retro.__file__).parent
    library = next((home / "cores").glob("genesis_plus_gx_libretro.*"), None)
    rom = next((home / "data" / "stable" / GAME).glob("rom.md"), None)
    if library is None or rom is None:
        pytest.skip("this stable-retro has no Genesis core or game")
    return library, rom


@pytest.fixture
def core(files: tuple[Path, Path], tmp_path: Path) -> Iterator[LibretroCore]:
    library, rom = files
    out = LibretroCore(library, rom, folder=tmp_path, settings=LENIENT)
    out.restore(gzip.decompress((rom.parent / "Level1.state").read_bytes()))
    yield out
    out.close()


def test_a_real_core_plays_shows_and_goes_back(core: LibretroCore) -> None:
    assert core.name == "Genesis Plus GX" and "md" in core.extensions
    names = {name.lower() for name in core.buttons}
    assert {"d-pad left", "d-pad right", "d-pad up", "d-pad down", "a", "b", "c", "start"} <= names
    seen: set[bytes] = set()
    for frame in range(600):
        core.run({"D-Pad Left", "B"} if frame % 20 < 10 else {"D-Pad Right"})
        if frame % 100 == 99:
            width, height, pixels = core.screen()
            assert (width, height) == (320, 224)
            seen.add(pixels)
    assert len(seen) == 6  # it plays on: no two pictures are the same
    memory = core.memory()
    assert len(memory) == 65536
    assert int.from_bytes(memory[592:594], "little") in range(10, 200, 10)  # the score
    saved, after = core.save(), []
    for _ in range(2):
        core.restore(saved)
        for frame in range(120):
            core.run({core.buttons[frame // 10 % 4]}, picture=False)
        after.append(core.memory())
    assert after[0] == after[1] != memory
    assert core.screen() == (width, height, pixels)  # none was taken since


@pytest.mark.parametrize("own_process", [False, True])
def test_a_real_core_is_a_console_to_the_app(
    files: tuple[Path, Path], tmp_path: Path, own_process: bool
) -> None:
    console = LibretroAdapter(*files, folder=tmp_path, settings=LENIENT, own_process=own_process)
    console.connect()
    try:
        assert console.game_info().system == "GEN"
        buttons = {b.name: b for b in console.buttons()}
        assert {"up", "down", "left", "right", "a", "b", "c", "start"} <= set(buttons)
        assert [(r.name, r.size) for r in console.memory_regions()] == [("n68k_ram", 65536)]
        console.set_speed(64.0)
        menus = {120: "start", 150: "b", 180: "b", 210: "b", 240: "b"}  # from switching it on
        for step in range(301):
            console.step(4, pressed=[buttons[menus[step]]] if step in menus else [])
        console.save_state("start")
        ends = []
        for _ in range(2):
            console.load_state("start")
            for step in range(120):
                move = buttons["left" if step % 10 < 5 else "right"]
                last = console.step(4, pressed=[move, buttons["b"]], screenshot=True)
            assert last.frame is not None and last.frame.size == (320, 224)
            ends.append((last.frame.pixels, console.read_memory("n68k_ram", 0, 65536)))
        assert ends[0] == ends[1]
        assert int.from_bytes(ends[0][1][592:594], "big") in range(10, 500, 10)  # the score
    finally:
        console.disconnect()
