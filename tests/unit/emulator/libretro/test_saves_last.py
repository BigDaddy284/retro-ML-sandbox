"""T-1278: a save of the built-in emulator is there the next day."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest

from retro_ai_lab.core import Button, ConfigurationError
from retro_ai_lab.emulator.base import EmulatorAdapter
from retro_ai_lab.emulator.fake import FakeEmulatorAdapter
from retro_ai_lab.emulator.libretro.adapter import LibretroAdapter
from retro_ai_lab.storage import WayStore
from retro_ai_lab.training import Mode
from retro_ai_lab.training.service import way_slot
from tests.unit.emulator.libretro.made_up_core import MadeUpCore
from tests.unit.training import test_service as in_service
from tests.unit.training.test_service import Lab

lab = in_service.lab  # the practice racer behind the real services (pytest fixture)

RIGHT = Button("right", "Right")


class Sitting:
    """One console after another, each as the app makes it when it is started anew."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.library, self.game = folder / "made_up_libretro.so", folder / "Game.nes"
        self.library.write_bytes(b"code")
        self.game.write_bytes(b"the game")
        self.console: LibretroAdapter | None = None

    def start(self, core: Any = MadeUpCore) -> LibretroAdapter:
        self.end()
        self.console = LibretroAdapter(
            self.library,
            self.game,
            folder=self.folder / "own",
            load=lambda _: core(),
            own_process=False,
        )
        self.console.connect()
        self.console.set_speed(64.0)
        return self.console

    def end(self) -> None:
        if self.console is not None:
            self.console.disconnect()

    def files(self) -> list[Path]:
        return [p for p in (self.folder / "own").rglob("*") if p.is_file()]


@pytest.fixture
def sitting(tmp_path: Path) -> Any:
    out = Sitting(tmp_path)
    yield out
    out.end()


def kept(console: EmulatorAdapter, slot: str) -> None:
    console.save_state(slot)
    console.keep_state(slot)


def look(console: LibretroAdapter) -> tuple[bytes, bytes]:
    return console.read_memory("ram", 0, 64), console.capture_frame().pixels


def test_a_save_is_there_the_next_day_with_its_picture(sitting: Sitting) -> None:
    today = sitting.start()
    today.step(7, pressed=[RIGHT])
    kept(today, "way")
    saved = look(today)
    today.step(5)
    later = look(today)
    assert later != saved
    tomorrow = sitting.start()
    tomorrow.step(1)
    tomorrow.load_state("way")
    assert look(tomorrow) == saved
    tomorrow.step(5, pressed=[RIGHT])
    assert look(tomorrow)[0] == later[0]


def test_the_last_save_of_a_name_counts(sitting: Sitting) -> None:
    today = sitting.start()
    for _ in range(3):
        today.step(4)
        kept(today, "way")
    saved = look(today)
    tomorrow = sitting.start()
    tomorrow.load_state("way")
    assert look(tomorrow) == saved
    assert len(sitting.files()) == 1


def test_every_name_has_a_save_of_its_own(sitting: Sitting) -> None:
    today, saved = sitting.start(), {}
    for name in ("a", "b"):
        today.step(4)
        kept(today, name)
        saved[name] = look(today)
    assert saved["a"] != saved["b"]
    tomorrow = sitting.start()
    for name in ("a", "b"):
        tomorrow.load_state(name)
        assert look(tomorrow) == saved[name]


def newer() -> MadeUpCore:
    out = MadeUpCore()
    out.edition = b"2.0"
    return out


def test_another_game_has_none_of_it(sitting: Sitting) -> None:
    kept(sitting.start(), "way")
    sitting.game.write_bytes(b"another")
    with pytest.raises(ConfigurationError, match="No save state in slot 'way'"):
        sitting.start().load_state("way")
    sitting.game.write_bytes(b"the game")
    sitting.start().load_state("way")  # and it did not cost the first game its own


def test_nor_has_another_version_of_the_core(sitting: Sitting) -> None:
    kept(sitting.start(), "way")
    with pytest.raises(ConfigurationError, match="No save state in slot 'way'"):
        sitting.start(newer).load_state("way")


@pytest.mark.parametrize("left", [0, 3, 40, -1])
def test_a_spoiled_file_is_no_save(sitting: Sitting, left: int) -> None:
    kept(sitting.start(), "way")
    (file,) = sitting.files()
    file.write_bytes(file.read_bytes()[:left])
    with pytest.raises(ConfigurationError, match="No save state in slot 'way'"):
        sitting.start().load_state("way")


def test_a_file_with_a_changed_byte_is_no_save(sitting: Sitting) -> None:
    kept(sitting.start(), "way")
    (file,) = sitting.files()
    held = bytearray(file.read_bytes())
    held[-1] ^= 1
    file.write_bytes(held)
    with pytest.raises(ConfigurationError, match="No save state in slot 'way'"):
        sitting.start().load_state("way")


def test_a_save_that_cant_be_written_still_works_today(
    sitting: Sitting, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    today = sitting.start()

    def full(*_: Any) -> int:
        raise OSError("no space left on device")

    monkeypatch.setattr(Path, "write_bytes", full)
    with caplog.at_level(logging.WARNING):
        kept(today, "way")
        saved = look(today)
        today.step(3)
        kept(today, "other")
    monkeypatch.undo()  # there is room again
    kept(today, "third")
    today.load_state("way")
    assert look(today) == saved
    assert [file.name for file in sitting.files()] == ["third.state"]
    assert [r.message for r in caplog.records if "no space left" in r.message] != []
    assert len(caplog.records) == 1  # said once, not at every save


def test_the_old_save_stays_until_the_new_one_is_whole(
    sitting: Sitting, monkeypatch: pytest.MonkeyPatch
) -> None:
    today = sitting.start()
    kept(today, "way")
    saved = look(today)
    today.step(3)
    writes = Path.write_bytes

    def half(self: Path, data: bytes) -> int:
        writes(self, data[: len(data) // 2])
        raise OSError("the power went")

    with monkeypatch.context() as during:
        during.setattr(Path, "write_bytes", half)
        kept(today, "way")
    tomorrow = sitting.start()
    tomorrow.load_state("way")
    assert look(tomorrow) == saved


def test_what_is_in_memory_is_not_read_again(sitting: Sitting) -> None:
    today = sitting.start()
    kept(today, "way")
    for file in sitting.files():
        file.unlink()
    today.load_state("way")


def test_a_save_nobody_needs_tomorrow_is_not_written(sitting: Sitting) -> None:
    """The AI saves many times a minute, over a million bytes each time."""
    sitting.start().save_state("go")
    assert sitting.files() == []


def test_an_emulator_that_keeps_all_its_saves_may_be_asked_too() -> None:
    fake = FakeEmulatorAdapter()
    fake.connect()
    kept(fake, "way")
    fake.load_state("way")


def test_there_must_be_a_save_to_keep(sitting: Sitting) -> None:
    with pytest.raises(ConfigurationError, match="No save state in slot 'way'"):
        sitting.start().keep_state("way")


def test_the_start_of_a_remembered_way_is_the_save_that_lasts(
    lab: Lab, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []
    monkeypatch.setattr(FakeEmulatorAdapter, "_do_keep_state", lambda _, slot: asked.append(slot))
    lab.training._ways = WayStore(tmp_path / "ways")
    lab.connect()
    lab.training.start(Mode.INDEPENDENT)
    assert lab.training.game_id is not None
    assert asked == [way_slot(lab.training.game_id)]
    lab.training.stop()
