"""Games inside a zip (T-1280): which there are, and taking one out to play it."""

from __future__ import annotations

import re
import zipfile
import zlib
from pathlib import Path, PureWindowsPath

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.emulator.libretro.cores import CORES

ZIP = "zip"
MOST_BYTES = 100_000_000  # the biggest game of these consoles is a tenth of that
_NOT_IN_A_NAME = re.compile(r'[<>:"|?*\x00-\x1f]')  # on Windows


def is_zip(file: Path) -> bool:
    return file.suffix.lower() == "." + ZIP


def games_in(file: Path) -> tuple[str, ...]:
    """The games in the zip ``file``, by the names they have in there."""
    try:
        with zipfile.ZipFile(file) as pack:
            names = pack.namelist()
    except (OSError, zipfile.BadZipFile) as exc:
        raise ConfigurationError(f"Couldn't open {file.name}: {exc}.") from exc
    games = sorted(
        name
        for name in names
        if PureWindowsPath(name).suffix.lstrip(".").lower() in CORES
        and not name.endswith("/")
        and not name.startswith("__MACOSX/")  # a Mac's notes about the files beside it
    )
    if not games:
        raise ConfigurationError(
            f"There is no game in {file.name}. The built-in emulator plays files that end in "
            f"{', '.join('.' + ending for ending in CORES)}."
        )
    return tuple(games)


def take_out(file: Path, name: str, folder: Path) -> Path:
    """Put the game ``name`` of the zip ``file`` in ``folder``, by the last part of its
    name alone: a zip may name places it has no business in."""
    last = PureWindowsPath(name).name
    try:
        with zipfile.ZipFile(file) as pack, pack.open(name) as inside:
            game = inside.read(MOST_BYTES + 1)
        if len(game) > MOST_BYTES:
            raise OSError("it is too big to be a game")
        out = folder / _NOT_IN_A_NAME.sub("_", last)
        out.write_bytes(game)
    except RuntimeError as exc:  # zipfile's word for a password, or a way of packing
        why = "it needs a password" if "password" in str(exc) else str(exc)
        raise ConfigurationError(f"Couldn't take {last} out of {file.name}: {why}.") from exc
    except (OSError, EOFError, KeyError, zipfile.BadZipFile, zlib.error) as exc:
        raise ConfigurationError(f"Couldn't take {last} out of {file.name}: {exc}.") from exc
    return out


__all__ = ["ZIP", "games_in", "is_zip", "take_out"]
