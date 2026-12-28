"""T-1277: which core plays a game, and where it is looked for."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.emulator.libretro.adapter import CONSOLES, LibretroAdapter
from retro_ai_lab.emulator.libretro.core import LibretroCore
from retro_ai_lab.emulator.libretro.cores import CORES, core_file, core_places, find_core
from tests.unit.emulator.libretro.made_up_core import made_up


def put(folder: Path, name: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / core_file(name)
    out.write_bytes(b"code")
    return out


def test_every_console_the_app_knows_has_a_core() -> None:
    assert set(CORES) == set(CONSOLES)
    assert all(CORES.values())


@pytest.mark.parametrize(
    ("platform", "name"),
    [
        ("win32", "fceumm_libretro.dll"),
        ("linux", "fceumm_libretro.so"),
        ("darwin", "fceumm_libretro.dylib"),
    ],
)
def test_a_core_is_a_file_named_as_the_system_has_it(platform: str, name: str) -> None:
    assert core_file("fceumm", platform) == name


def test_the_core_is_found_whatever_the_case_of_the_games_ending(tmp_path: Path) -> None:
    core = put(tmp_path / "cores", "fceumm")
    assert find_core(Path("Some Game.NES"), (tmp_path / "none", tmp_path / "cores")) == core


def test_the_first_choice_of_core_wins_over_the_first_place(tmp_path: Path) -> None:
    first, second = CORES["nes"][:2]
    put(tmp_path / "a", second)
    best = put(tmp_path / "b", first)
    assert find_core(Path("g.nes"), (tmp_path / "a", tmp_path / "b")) == best


def test_another_core_of_the_console_will_do(tmp_path: Path) -> None:
    other = put(tmp_path, CORES["nes"][1])
    assert find_core(Path("g.nes"), (tmp_path,)) == other


def test_a_folder_named_like_the_core_is_none(tmp_path: Path) -> None:
    (tmp_path / core_file("fceumm")).mkdir()
    with pytest.raises(ConfigurationError):
        find_core(Path("g.nes"), (tmp_path,))


def test_a_missing_core_is_named_and_so_is_where_it_goes(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError) as told:
        find_core(Path("g.nes"), (tmp_path / "mine", tmp_path / "theirs"))
    assert core_file("fceumm") in str(told.value)
    assert str(tmp_path / "mine") in str(told.value)
    assert "RetroArch" in str(told.value)


@pytest.mark.parametrize("game", ["g.zip", "g", "g.txt"])
def test_a_file_of_no_console_it_knows_is_refused(game: str, tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match=r"can't play .*\.nes"):
        find_core(Path(game), (tmp_path,))


def test_on_windows_it_looks_where_retroarch_keeps_them(tmp_path: Path) -> None:
    places = core_places(
        tmp_path / "own",
        platform="win32",
        environ={"APPDATA": "C:/Users/b/AppData/Roaming", "ProgramFiles(x86)": "C:/PF86"},
    )
    assert places == (
        tmp_path / "own",
        Path("C:/Users/b/AppData/Roaming/RetroArch/cores"),
        Path("C:/RetroArch-Win64/cores"),
        Path("C:/RetroArch/cores"),
        Path("C:/PF86/Steam/steamapps/common/RetroArch/cores"),
    )


def test_with_nothing_told_about_the_folders_the_fixed_ones_are_left(tmp_path: Path) -> None:
    assert core_places(tmp_path, platform="win32", environ={}) == (
        tmp_path,
        Path("C:/RetroArch-Win64/cores"),
        Path("C:/RetroArch/cores"),
    )


@pytest.mark.parametrize(
    ("platform", "among"),
    [
        ("linux", "/home/b/.config/retroarch/cores"),
        ("linux", "/usr/lib/libretro"),
        ("darwin", "/home/b/Library/Application Support/RetroArch/cores"),
    ],
)
def test_elsewhere_too(platform: str, among: str, tmp_path: Path) -> None:
    places = core_places(tmp_path, platform=platform, environ={"HOME": "/home/b"})
    assert places[0] == tmp_path
    assert Path(among) in places


# ------------------------------------------------------------ in the adapter


def test_no_game_picked_is_said_in_plain_words() -> None:
    with pytest.raises(ConfigurationError, match="Pick a game file first"):
        LibretroAdapter().connect()


def test_a_game_that_is_gone_is_said_before_its_core_is_looked_for(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="There is no file"):
        LibretroAdapter(game=tmp_path / "gone.nes").connect()


def test_the_adapter_says_which_core_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RETRO_AI_LAB_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr("retro_ai_lab.emulator.libretro.cores.core_places", lambda own, **_: (own,))
    game = tmp_path / "g.nes"
    game.write_bytes(b"the game")
    with pytest.raises(ConfigurationError) as told:
        LibretroAdapter(game=game).connect()
    assert str(tmp_path / "data" / "cores") in str(told.value)


@pytest.fixture
def played(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """What a core is started with, for a game whose core is in the app's own folder."""
    monkeypatch.setenv("RETRO_AI_LAB_DATA_DIR", str(tmp_path / "data"))
    put(tmp_path / "data" / "cores", "fceumm")
    (tmp_path / "g.nes").write_bytes(b"the game")
    told: dict[str, Any] = {}

    def process(library: Path, game: Path, **kw: Any) -> LibretroCore:
        told.update(kw, library=library, game=game)
        return LibretroCore(library, game, folder=kw["folder"], load=made_up)

    monkeypatch.setattr("retro_ai_lab.emulator.libretro.adapter.CoreProcess", process)
    return told


def test_told_the_game_alone_it_plays_in_a_process_of_its_own(
    tmp_path: Path, played: dict[str, Any]
) -> None:
    console = LibretroAdapter(game=tmp_path / "g.nes")
    console.connect()
    console.disconnect()
    assert played["library"] == tmp_path / "data" / "cores" / core_file("fceumm")
    assert played["game"] == tmp_path / "g.nes"
    assert played["folder"] == tmp_path / "data" / "states" / "libretro"


def test_the_cores_files_go_where_the_app_keeps_states(
    tmp_path: Path, played: dict[str, Any]
) -> None:
    console = LibretroAdapter(game=tmp_path / "g.nes")
    console.keep_states_in(tmp_path / "kept")
    console.connect()
    console.disconnect()
    assert played["folder"] == tmp_path / "kept" / "libretro"


def test_a_folder_it_was_told_stays(tmp_path: Path, played: dict[str, Any]) -> None:
    console = LibretroAdapter(game=tmp_path / "g.nes", folder=tmp_path / "mine")
    console.keep_states_in(tmp_path / "kept")
    console.connect()
    console.disconnect()
    assert played["folder"] == tmp_path / "mine"
