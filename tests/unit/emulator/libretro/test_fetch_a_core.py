"""T-1279: a missing core is downloaded when a person asks for it."""

from __future__ import annotations

import io
import urllib.error
import zipfile
from pathlib import Path
from typing import Any

import pytest

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.emulator.libretro import cores
from retro_ai_lab.emulator.libretro.cores import MissingCoreError, core_file, fetch_core, find_core


def zipped(**files: bytes) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as pack:
        for name, data in files.items():
            pack.writestr(name.replace("__", "."), data)
    return out.getvalue()


class Site:
    """Stands for the internet: what it is asked, and what it answers."""

    def __init__(self, answer: bytes | Exception, ends_at: str | None = None) -> None:
        self.answer, self.ends_at = answer, ends_at
        self.asked: list[str] = []

    def __call__(self, request: Any, timeout: float) -> Any:
        assert timeout > 0
        self.asked.append(request.full_url)
        if isinstance(self.answer, Exception):
            raise self.answer
        page = io.BytesIO(self.answer)
        page.geturl = lambda: self.ends_at or request.full_url  # type: ignore[attr-defined]
        return page


def fetch(site: Site, folder: Path, platform: str = "win32", machine: str = "AMD64") -> Path:
    return fetch_core("fceumm", folder, platform=platform, machine=machine, ask=site)


GOOD = zipped(fceumm_libretro__dll=b"the core")


def test_the_one_file_is_taken_and_put_in_the_folder(tmp_path: Path) -> None:
    site = Site(zipped(readme__txt=b"hello", fceumm_libretro__dll=b"the core"))
    got = fetch(site, tmp_path / "cores")
    assert got == tmp_path / "cores" / "fceumm_libretro.dll"
    assert got.read_bytes() == b"the core"
    assert list((tmp_path / "cores").iterdir()) == [got]
    assert site.asked == [
        "https://buildbot.libretro.com/nightly/windows/x86_64/latest/fceumm_libretro.dll.zip"
    ]


@pytest.mark.parametrize(
    ("platform", "machine", "where"),
    [
        ("linux", "x86_64", "linux/x86_64/latest/fceumm_libretro.so.zip"),
        ("darwin", "arm64", "apple/osx/arm64/latest/fceumm_libretro.dylib.zip"),
        ("darwin", "x86_64", "apple/osx/x86_64/latest/fceumm_libretro.dylib.zip"),
    ],
)
def test_every_system_has_its_own(platform: str, machine: str, where: str, tmp_path: Path) -> None:
    site = Site(zipped(**{core_file("fceumm", platform): b"the core"}))
    assert fetch(site, tmp_path, platform, machine).name == core_file("fceumm", platform)
    assert site.asked[0].endswith("/nightly/" + where)


@pytest.mark.parametrize(("platform", "machine"), [("linux", "riscv64"), ("sunos5", "x86_64")])
def test_a_computer_it_has_none_for(platform: str, machine: str, tmp_path: Path) -> None:
    site = Site(GOOD)
    with pytest.raises(ConfigurationError, match="no download for this kind of computer"):
        fetch(site, tmp_path, platform, machine)
    assert site.asked == []


@pytest.mark.parametrize(
    "answer",
    [
        urllib.error.URLError("no internet"),
        urllib.error.HTTPError("https://x", 404, "Not Found", None, None),  # type: ignore[arg-type]
        TimeoutError("too slow"),
        b"<html>a page that asks for a password</html>",
        zipped(other__dll=b"another core"),
        GOOD[:-30],
        GOOD.replace(b"PK\x03\x04", b"PK\x03\x05"),
    ],
)
def test_what_goes_wrong_is_said_and_leaves_nothing(
    answer: bytes | Exception, tmp_path: Path
) -> None:
    with pytest.raises(ConfigurationError, match=r"Couldn't download fceumm_libretro\.dll"):
        fetch(Site(answer), tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_no_internet_is_said_without_the_programs_words(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError) as told:
        fetch(Site(urllib.error.URLError("no internet")), tmp_path)
    assert str(told.value) == "Couldn't download fceumm_libretro.dll: no internet."


def test_a_core_already_there_is_not_harmed_by_a_failure(tmp_path: Path) -> None:
    (tmp_path / "fceumm_libretro.dll").write_bytes(b"yesterday's")
    with pytest.raises(ConfigurationError):
        fetch(Site(b"nonsense"), tmp_path)
    assert (tmp_path / "fceumm_libretro.dll").read_bytes() == b"yesterday's"


def test_a_full_disk_leaves_nothing_half_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    writes = Path.write_bytes

    def half(self: Path, data: bytes) -> int:
        writes(self, data[:3])
        raise OSError("no space left on device")

    monkeypatch.setattr(Path, "write_bytes", half)
    with pytest.raises(ConfigurationError, match="no space left"):
        fetch(Site(GOOD), tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_it_is_not_sent_on_to_where_others_can_listen(tmp_path: Path) -> None:
    site = Site(GOOD, ends_at="http://buildbot.libretro.com/x.zip")
    with pytest.raises(ConfigurationError, match="Couldn't download"):
        fetch(site, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_more_than_a_core_can_be_is_not_taken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cores, "MOST_BYTES", 1000)
    small = zipped(fceumm_libretro__dll=bytes(1001))  # small as it comes, too big unpacked
    assert len(small) < 1000
    with pytest.raises(ConfigurationError, match="too big"):
        fetch(Site(small), tmp_path)
    with pytest.raises(ConfigurationError, match="too big"):
        fetch(Site(bytes(1001)), tmp_path)
    fetch(Site(zipped(fceumm_libretro__dll=bytes(1000))), tmp_path)


def test_a_missing_core_says_which(tmp_path: Path) -> None:
    with pytest.raises(MissingCoreError) as told:
        find_core(Path("g.sfc"), (tmp_path,))
    assert told.value.core == "snes9x"
