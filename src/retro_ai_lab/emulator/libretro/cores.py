"""Which libretro core plays a game, and where one is looked for (T-1277).

No core comes with the app: each has a licence of its own, and some forbid selling. They
are looked for in a folder of the app's and where RetroArch keeps them, which uses the
same files. One that is missing is downloaded from those who make them, if a person asks
for it (T-1279).
"""

from __future__ import annotations

import io
import os
import platform as computer
import sys
import urllib.request
import zipfile
import zlib
from collections.abc import Callable, Mapping, Sequence
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib.error import URLError

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.core.paths import default_data_dir

CORES_FOLDER = "cores"  # beside the brains and the ways
# By the ending of the game's file, the cores for its console, the first choice first.
CORES = {
    "nes": ("fceumm", "nestopia", "mesen"),
    "sfc": ("snes9x", "bsnes"),
    "smc": ("snes9x", "bsnes"),
    "md": ("genesis_plus_gx", "picodrive"),
    "gen": ("genesis_plus_gx", "picodrive"),
    "smd": ("genesis_plus_gx", "picodrive"),
    "gb": ("gambatte", "sameboy"),
    "gbc": ("gambatte", "sameboy"),
    "sms": ("genesis_plus_gx", "picodrive"),
    "gg": ("genesis_plus_gx",),
}
SITE = "https://buildbot.libretro.com/nightly"
# By system and kind of processor, the folder of the site its cores are in.
_ON_SITE = {
    ("win32", "amd64"): "windows/x86_64",
    ("linux", "x86_64"): "linux/x86_64",
    ("darwin", "x86_64"): "apple/osx/x86_64",
    ("darwin", "arm64"): "apple/osx/arm64",
}
MOST_BYTES = 100_000_000  # the biggest core for these consoles is a tenth of that
PATIENCE = 30.0  # seconds the site may say nothing


class MissingCoreError(ConfigurationError):
    """No core for the game's console is there. ``core`` is the one to get."""

    def __init__(self, core: str, folder: Path) -> None:
        self.core = core
        super().__init__(
            f"{core_file(core)} is missing, the file that plays this console's games. "
            f"Put it in {folder}, or get it in RetroArch."
        )


def core_file(name: str, platform: str = sys.platform) -> str:
    """The file core ``name`` is in."""
    ending = {"win32": "dll", "darwin": "dylib"}.get(platform, "so")
    return f"{name}_libretro.{ending}"


def own_cores() -> Path:
    """The app's own folder for cores."""
    return default_data_dir() / CORES_FOLDER


def core_places(
    own: Path, *, platform: str = sys.platform, environ: Mapping[str, str] | None = None
) -> tuple[Path, ...]:
    """The folders to look in: ``own`` first, then RetroArch's."""
    told = os.environ if environ is None else environ
    places = [own]
    if platform == "win32":
        if roaming := told.get("APPDATA"):
            places.append(Path(roaming) / "RetroArch" / "cores")
        places += [Path("C:/RetroArch-Win64/cores"), Path("C:/RetroArch/cores")]
        if programs := told.get("ProgramFiles(x86)"):
            places.append(Path(programs) / "Steam/steamapps/common/RetroArch/cores")
    elif home := told.get("HOME"):
        if platform == "darwin":
            places.append(Path(home) / "Library/Application Support/RetroArch/cores")
        else:
            places.append(Path(home) / ".config/retroarch/cores")
    if platform not in ("win32", "darwin"):
        places += [Path("/usr/lib/libretro"), Path("/usr/lib/x86_64-linux-gnu/libretro")]
    return tuple(places)


def find_core(game: Path, places: Sequence[Path]) -> Path:
    """The best core there is for ``game``'s console."""
    names = CORES.get(game.suffix.lstrip(".").lower())
    if names is None:
        raise ConfigurationError(
            f"The built-in emulator can't play {game.name}. It plays files that end in "
            f"{', '.join('.' + ending for ending in CORES)}."
        )
    for name in names:
        for place in places:
            if (found := place / core_file(name)).is_file():
                return found
    raise MissingCoreError(names[0], places[0])


def fetch_core(
    name: str,
    folder: Path | None = None,
    *,
    platform: str = sys.platform,
    machine: str | None = None,
    ask: Callable[..., Any] = urllib.request.urlopen,
) -> Path:
    """Download core ``name`` into ``folder``, the app's own if none is named. Only for a
    person who asked for it: the app does not go online by itself."""
    file = core_file(name, platform)
    kind = (platform, (machine or computer.machine()).lower())
    if kind not in _ON_SITE:
        raise ConfigurationError(f"There is no download for this kind of computer: {file}.")
    request = urllib.request.Request(
        f"{SITE}/{_ON_SITE[kind]}/latest/{file}.zip", headers={"User-Agent": "RetroAILab"}
    )
    out = (own_cores() if folder is None else folder) / file
    new = out.with_name(file + ".new")  # nothing half written goes by the core's name
    try:
        with ask(request, timeout=PATIENCE) as page:
            if not page.geturl().startswith("https://"):
                raise OSError("the site sent the app on to a page that is not safe")
            pack = page.read(MOST_BYTES + 1)
        if len(pack) > MOST_BYTES:
            raise OSError("it is too big to be the file")
        with zipfile.ZipFile(io.BytesIO(pack)) as opened, opened.open(file) as inside:
            core = inside.read(MOST_BYTES + 1)
        if len(core) > MOST_BYTES:
            raise OSError("it is too big to be the file")
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            new.write_bytes(core)
            os.replace(new, out)
        finally:
            new.unlink(missing_ok=True)
    except (OSError, HTTPException, zipfile.BadZipFile, zlib.error, KeyError) as exc:
        why = exc.reason if isinstance(exc, URLError) else exc
        raise ConfigurationError(f"Couldn't download {file}: {why}.") from exc
    return out


__all__ = [
    "CORES",
    "CORES_FOLDER",
    "SITE",
    "MissingCoreError",
    "core_file",
    "core_places",
    "fetch_core",
    "find_core",
    "own_cores",
]
