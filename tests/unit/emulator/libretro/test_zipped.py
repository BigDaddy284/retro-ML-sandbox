"""T-1280: a game from inside a zip."""

from __future__ import annotations

import io
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.emulator.libretro import zipped
from retro_ai_lab.emulator.libretro.adapter import LibretroAdapter
from retro_ai_lab.emulator.libretro.zipped import games_in, take_out
from tests.unit.emulator.libretro.made_up_core import MadeUpCore


def pack(at: Path, **more: bytes) -> Path:
    """A zip of files with these names; a double underscore stands for a dot."""
    with zipfile.ZipFile(at, "w", zipfile.ZIP_DEFLATED) as out:
        for name, data in more.items():
            out.writestr(name.replace("__", "."), data)
    return at


def test_the_games_in_a_zip_are_found_wherever_they_are(tmp_path: Path) -> None:
    file = tmp_path / "a.zip"
    with zipfile.ZipFile(file, "w") as out:
        for name in ("readme.txt", "roms/B game.SFC", "a game.nes", "roms.nes/", "c.zip"):
            out.writestr(name, b"" if name.endswith("/") else b"x")
    assert games_in(file) == ("a game.nes", "roms/B game.SFC")


def test_what_a_mac_puts_beside_a_file_is_no_game(tmp_path: Path) -> None:
    file = tmp_path / "a.zip"
    with zipfile.ZipFile(file, "w") as out:
        out.writestr("a.nes", b"x")
        out.writestr("__MACOSX/._a.nes", b"x")
    assert games_in(file) == ("a.nes",)


def test_no_game_in_it(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match=r"There is no game in a\.zip.*\.nes"):
        games_in(pack(tmp_path / "a.zip", readme__txt=b"x"))


@pytest.mark.parametrize("data", [b"", b"not a zip at all"])
def test_no_zip(data: bytes, tmp_path: Path) -> None:
    (tmp_path / "a.zip").write_bytes(data)
    with pytest.raises(ConfigurationError, match=r"Couldn't open a\.zip"):
        games_in(tmp_path / "a.zip")


def test_a_zip_that_is_gone(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match=r"Couldn't open gone\.zip"):
        games_in(tmp_path / "gone.zip")


def test_one_is_taken_out(tmp_path: Path) -> None:
    file = pack(tmp_path / "a.zip", one__nes=b"first", two__nes=b"second")
    (tmp_path / "out").mkdir()
    got = take_out(file, "two.nes", tmp_path / "out")
    assert got == tmp_path / "out" / "two.nes" and got.read_bytes() == b"second"


@pytest.mark.parametrize(
    ("name", "lands"),
    [
        ("../../evil.nes", "evil.nes"),
        ("/etc/evil.nes", "evil.nes"),
        ("..\\..\\evil.nes", "evil.nes"),
        ("C:\\Windows\\evil.nes", "evil.nes"),
        ("What: a game?.nes", "What_ a game_.nes"),
    ],
)
def test_no_name_leads_out_of_the_folder(name: str, lands: str, tmp_path: Path) -> None:
    file = tmp_path / "a.zip"
    with zipfile.ZipFile(file, "w") as out:
        out.writestr(name, b"x")
    folder = tmp_path / "deep" / "out"
    folder.mkdir(parents=True)
    (inside,) = games_in(file)
    assert take_out(file, inside, folder) == folder / lands
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == [file, folder / lands]


def test_a_spoiled_one_is_said(tmp_path: Path) -> None:
    file = pack(tmp_path / "a.zip", one__nes=bytes(range(256)) * 20)
    held = bytearray(file.read_bytes())
    held[60] ^= 0xFF
    file.write_bytes(held)
    with pytest.raises(ConfigurationError, match=r"Couldn't take one\.nes out of a\.zip"):
        take_out(file, "one.nes", tmp_path)


def test_a_password_is_said(tmp_path: Path) -> None:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as made:
        made.writestr("one.nes", b"x")
    held = bytearray(out.getvalue())
    held[6] |= 1  # "encrypted", in both places that say so
    held[held.index(b"PK\x01\x02") + 8] |= 1
    (tmp_path / "a.zip").write_bytes(held)
    with pytest.raises(ConfigurationError, match="password"):
        take_out(tmp_path / "a.zip", "one.nes", tmp_path)


def test_far_too_big_is_not_taken_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(zipped, "MOST_BYTES", 1000)
    file = pack(tmp_path / "a.zip", big__nes=bytes(1001), fits__nes=bytes(1000))
    with pytest.raises(ConfigurationError, match="too big"):
        take_out(file, "big.nes", tmp_path)
    assert take_out(file, "fits.nes", tmp_path).stat().st_size == 1000


# ------------------------------------------------------------ in the adapter


class Player:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.library = folder / "made_up_libretro.so"
        self.library.write_bytes(b"code")
        self.cores: list[MadeUpCore] = []
        self.made: list[LibretroAdapter] = []

    def play(self, game: Path, inside: str | None = None, **kw: bool) -> LibretroAdapter:
        def load(_: str) -> MadeUpCore:
            self.cores.append(MadeUpCore(**kw))  # type: ignore[arg-type]
            return self.cores[-1]

        out = LibretroAdapter(
            self.library,
            game,
            inside=inside,
            folder=self.folder / "own",
            load=load,
            own_process=False,
        )
        self.made.append(out)
        out.connect()
        return out

    def opened(self) -> Path:
        """The file the last core was told to play."""
        given = self.cores[-1].given
        assert given is not None
        return Path(given[0].decode())


@pytest.fixture
def player(tmp_path: Path) -> Iterator[Player]:
    out = Player(tmp_path)
    yield out
    for console in out.made:
        console.disconnect()


def test_a_game_is_the_same_zipped_or_not(player: Player, tmp_path: Path) -> None:
    (tmp_path / "Some Game.md").write_bytes(b"the game")
    plain = player.play(tmp_path / "Some Game.md")
    known = plain.game_info(), plain.memory_regions()
    plain.disconnect()
    file = pack(tmp_path / "Another name.zip", **{"in/Some Game__md": b"the game"})
    packed = player.play(file)
    assert (packed.game_info(), packed.memory_regions()) == known


def test_what_was_taken_out_is_gone_when_the_game_is_closed(player: Player, tmp_path: Path) -> None:
    file = pack(tmp_path / "a.zip", one__nes=b"the game")
    was = file.read_bytes()
    console = player.play(file, full_path=True)
    game = player.opened()
    assert game.read_bytes() == b"the game" and tmp_path not in game.parents
    console.disconnect()
    assert not game.parent.exists()
    assert file.read_bytes() == was
    console.connect()  # and it opens again
    assert player.opened().read_bytes() == b"the game"


def test_nothing_is_left_when_the_core_refuses(player: Player, tmp_path: Path) -> None:
    file = pack(tmp_path / "a.zip", one__nes=b"the game")
    with pytest.raises(Exception, match="can't play"):
        player.play(file, full_path=True, takes=False)
    assert not player.opened().parent.exists()


def test_the_one_that_was_picked_is_played(player: Player, tmp_path: Path) -> None:
    file = pack(tmp_path / "a.zip", one__nes=b"first", two__sfc=b"second")
    info = player.play(file, "two.sfc").game_info()
    assert (info.system, info.title) == ("SNES", "two")


def test_several_and_none_picked_is_said(player: Player, tmp_path: Path) -> None:
    file = pack(tmp_path / "a.zip", one__nes=b"first", two__nes=b"second")
    with pytest.raises(ConfigurationError, match=r"There are 2 games in a\.zip"):
        player.play(file)


def test_the_chooser_shows_zips() -> None:
    assert "zip" in LibretroAdapter.plays
