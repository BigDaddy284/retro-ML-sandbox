"""T-1277: an emulator that opens the game itself asks which."""

from __future__ import annotations

import threading
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QInputDialog
from pytestqt.qtbot import QtBot

from retro_ai_lab.core import Button, Capabilities, ConfigurationError, GameInfo
from retro_ai_lab.emulator.base import EmulatorAdapter
from retro_ai_lab.emulator.fake import FakeEmulatorAdapter
from retro_ai_lab.emulator.libretro.cores import MissingCoreError
from retro_ai_lab.emulator.registry import AdapterRegistry
from retro_ai_lab.services import ConnectionState
from retro_ai_lab.ui import connect_bar
from retro_ai_lab.ui.connect_bar import STATUS_IDLE, ConnectBar
from retro_ai_lab.ui.context import AppContext


class OpensGames(EmulatorAdapter):
    name = "opens"
    display_name = "Opens games"
    plays: ClassVar[tuple[str, ...]] = ("nes", "sfc")

    def __init__(self, game: Path | None = None, inside: str | None = None) -> None:
        super().__init__()
        self.game = game if inside is None else Path(inside)

    def _do_connect(self, timeout_s: float) -> None: ...

    def _do_disconnect(self) -> None: ...

    def _do_capabilities(self) -> Capabilities:
        return Capabilities(input=True)

    def _do_game_info(self) -> GameInfo:
        assert self.game is not None
        return GameInfo("NES", self.game.stem)

    def _do_buttons(self) -> Sequence[Button]:
        return [Button("a", "A")]


class Chooser:
    """Stands for the system's window to choose a file."""

    def __init__(self) -> None:
        self.answer = ""
        self.asked: list[tuple[str, str]] = []  # the folder it opened in, the kinds of file

    def __call__(self, parent: object, title: str, folder: str, kinds: str) -> tuple[str, str]:
        self.asked.append((folder, kinds))
        return self.answer, kinds


@pytest.fixture
def chooser(monkeypatch: pytest.MonkeyPatch) -> Chooser:
    out = Chooser()
    monkeypatch.setattr(QFileDialog, "getOpenFileName", out)
    return out


@pytest.fixture
def bar(qtbot: QtBot, chooser: Chooser) -> ConnectBar:
    registry = AdapterRegistry()
    registry.register(FakeEmulatorAdapter)
    registry.register(OpensGames)
    out = ConnectBar(AppContext(registry=registry))
    qtbot.addWidget(out)
    out.show()
    return out


def press(qtbot: QtBot, bar: ConnectBar) -> None:
    qtbot.mouseClick(bar.connect_button, Qt.MouseButton.LeftButton)


def connected(bar: ConnectBar) -> bool:
    return bar._context.connection.state is ConnectionState.CONNECTED


def test_connect_asks_for_a_game_and_opens_it(
    qtbot: QtBot, bar: ConnectBar, chooser: Chooser
) -> None:
    bar.select_adapter("opens")
    chooser.answer = "/games/Some Game.nes"
    press(qtbot, bar)
    qtbot.waitUntil(lambda: bar.status_text == "Connected to Some Game.")
    assert chooser.asked == [("", "Games (*.nes *.sfc)")]


def zipped(at: Path, *names: str) -> Path:
    with zipfile.ZipFile(at, "w") as pack:
        for name in names:
            pack.writestr(name, b"the game")
    return at


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Stands for the window that asks which of the games in a zip."""
    out: dict[str, Any] = {"answer": ("", False), "games": []}

    def ask(parent: object, title: str, label: str, items: Sequence[str], *_: Any) -> Any:
        out["games"].append(list(items))
        return out["answer"]

    monkeypatch.setattr(QInputDialog, "getItem", ask)
    return out


def test_a_zip_with_one_game_opens_at_once(
    qtbot: QtBot, bar: ConnectBar, chooser: Chooser, asked: dict[str, Any], tmp_path: Path
) -> None:
    bar.select_adapter("opens")
    chooser.answer = str(zipped(tmp_path / "Pack.zip", "readme.txt", "in/One.nes"))
    press(qtbot, bar)
    qtbot.waitUntil(lambda: bar.status_text == "Connected to One.")
    assert asked["games"] == []


def test_of_several_in_a_zip_a_person_picks(
    qtbot: QtBot, bar: ConnectBar, chooser: Chooser, asked: dict[str, Any], tmp_path: Path
) -> None:
    bar.select_adapter("opens")
    chooser.answer = str(zipped(tmp_path / "Pack.zip", "Two.nes", "One.nes"))
    press(qtbot, bar)  # and picks none
    assert asked["games"] == [["One.nes", "Two.nes"]]
    assert not bar.busy and bar.status_text == STATUS_IDLE
    asked["answer"] = ("Two.nes", True)
    press(qtbot, bar)
    qtbot.waitUntil(lambda: bar.status_text == "Connected to Two.")


def test_a_zip_with_no_game_is_said(
    qtbot: QtBot, bar: ConnectBar, chooser: Chooser, tmp_path: Path
) -> None:
    bar.select_adapter("opens")
    chooser.answer = str(zipped(tmp_path / "Pack.zip", "readme.txt"))
    press(qtbot, bar)
    assert bar.status_text.startswith("Couldn't connect: There is no game in Pack.zip")
    assert not bar.busy and bar.connect_button.isEnabled()


def test_no_file_chosen_and_nothing_happens(
    qtbot: QtBot, bar: ConnectBar, chooser: Chooser
) -> None:
    bar.select_adapter("opens")
    press(qtbot, bar)
    assert len(chooser.asked) == 1
    assert not bar.busy
    assert bar.status_text == STATUS_IDLE
    assert bar.connect_button.isEnabled()


def test_an_emulator_with_its_game_open_is_not_asked_about(
    qtbot: QtBot, bar: ConnectBar, chooser: Chooser
) -> None:
    bar.select_adapter("fake")
    press(qtbot, bar)
    qtbot.waitUntil(lambda: connected(bar))
    assert chooser.asked == []


def test_the_next_time_it_opens_where_the_last_game_was(
    qtbot: QtBot, bar: ConnectBar, chooser: Chooser, tmp_path: Path
) -> None:
    bar.select_adapter("opens")
    chooser.answer = str(tmp_path / "One.nes")
    press(qtbot, bar)
    qtbot.waitUntil(lambda: connected(bar))
    bar.disconnect_now()
    qtbot.waitUntil(lambda: bar.connect_button.isEnabled())
    chooser.answer = ""  # looked, and chose none
    press(qtbot, bar)
    press(qtbot, bar)
    assert [folder for folder, _ in chooser.asked] == ["", str(tmp_path), str(tmp_path)]


def test_reconnect_takes_the_same_game_without_asking(
    qtbot: QtBot, bar: ConnectBar, chooser: Chooser
) -> None:
    bar.select_adapter("opens")
    chooser.answer = "/games/Some Game.nes"
    press(qtbot, bar)
    qtbot.waitUntil(lambda: connected(bar))
    bar._context.connection.adapter.mark_disconnected()  # type: ignore[union-attr]
    bar._context.connection.check()
    qtbot.waitUntil(lambda: bar.offering_reconnect)
    press(qtbot, bar)
    qtbot.waitUntil(lambda: bar.status_text == "Connected to Some Game.")
    assert len(chooser.asked) == 1


def test_a_long_message_leaves_room_for_the_buttons(qtbot: QtBot, bar: ConnectBar) -> None:
    before = bar.minimumSizeHint().width()
    bar._status.setText("words " * 60)
    assert bar.minimumSizeHint().width() <= before


def test_a_message_has_the_whole_bar_while_nothing_is_connected(
    qtbot: QtBot, bar: ConnectBar
) -> None:
    bar.resize(1000, 40)  # how wide the buttons are depends on the system's letters
    qtbot.waitUntil(lambda: bar._status.geometry().right() > bar.width() - 20)
    bar.select_adapter("fake")
    press(qtbot, bar)
    qtbot.waitUntil(lambda: bar._caps.geometry().right() > bar.width() - 20)
    assert bar._caps.isVisible() and bar._status.geometry().right() < bar._caps.x()
    bar.disconnect_now()
    qtbot.waitUntil(lambda: not bar._caps.isVisible())


def test_the_built_in_emulator_is_in_the_list(qtbot: QtBot) -> None:
    out = ConnectBar(AppContext())
    qtbot.addWidget(out)
    out.select_adapter("libretro")
    assert out.selected_adapter == "libretro"


# ------------------------------------------------- a core that is missing (T-1279)


class NeedsACore(OpensGames):
    name = "needs"
    display_name = "Needs a core"
    there: ClassVar[set[str]] = set()

    def _do_connect(self, timeout_s: float) -> None:
        if not self.there:
            raise MissingCoreError("fceumm", Path("/cores"))


class Fetches:
    def __init__(self) -> None:
        self.asked: list[str] = []
        self.fails: str | None = None
        self.go = threading.Event()
        self.go.set()

    def __call__(self, name: str) -> Path:
        assert threading.current_thread() is not threading.main_thread()
        self.asked.append(name)
        assert self.go.wait(5)
        if self.fails:
            raise ConfigurationError(self.fails)
        NeedsACore.there.add(name)
        return Path("/cores") / name


@pytest.fixture
def fetches(monkeypatch: pytest.MonkeyPatch) -> Fetches:
    out = Fetches()
    monkeypatch.setattr(NeedsACore, "there", set())
    monkeypatch.setattr(connect_bar, "fetch_core", out)
    return out


@pytest.fixture
def short(qtbot: QtBot, chooser: Chooser, fetches: Fetches) -> ConnectBar:
    """The bar after a game was picked whose core is missing."""
    registry = AdapterRegistry()
    registry.register(NeedsACore)
    registry.register(FakeEmulatorAdapter)
    out = ConnectBar(AppContext(registry=registry))
    qtbot.addWidget(out)
    out.show()
    assert not out.download_button.isVisible()
    chooser.answer = "/games/Some Game.nes"
    press(qtbot, out)
    qtbot.waitUntil(lambda: out.download_button.isVisible())
    return out


def test_a_missing_core_is_offered_and_not_fetched_unasked(
    short: ConnectBar, fetches: Fetches
) -> None:
    assert fetches.asked == []
    assert "fceumm_libretro" in short.status_text
    assert "buildbot.libretro.com" in short.download_button.toolTip()


def test_pressed_it_fetches_and_opens_the_game(
    qtbot: QtBot, short: ConnectBar, fetches: Fetches, chooser: Chooser
) -> None:
    fetches.go.clear()
    qtbot.mouseClick(short.download_button, Qt.MouseButton.LeftButton)
    assert short.status_text.startswith("Downloading fceumm_libretro")
    assert not short.download_button.isEnabled() and not short.connect_button.isEnabled()
    fetches.go.set()
    qtbot.waitUntil(lambda: short.status_text == "Connected to Some Game.")
    assert fetches.asked == ["fceumm"]
    assert len(chooser.asked) == 1  # the game picked before
    assert not short.download_button.isVisible()


def test_the_app_can_be_closed_while_it_comes(
    qtbot: QtBot, short: ConnectBar, fetches: Fetches
) -> None:
    fetches.go.clear()
    qtbot.mouseClick(short.download_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: fetches.asked == ["fceumm"])
    (thread,) = [t for t in threading.enumerate() if t.name == "fetch-core"]
    assert thread.daemon  # the program does not wait for it
    fetches.go.set()
    qtbot.waitUntil(lambda: connected(short))


def test_a_download_that_fails_is_said_and_can_be_tried_again(
    qtbot: QtBot, short: ConnectBar, fetches: Fetches
) -> None:
    fetches.fails = "Couldn't download it: no internet."
    qtbot.mouseClick(short.download_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: short.status_text == fetches.fails)
    assert short.download_button.isVisible() and short.download_button.isEnabled()
    assert short.connect_button.isEnabled()
    fetches.fails = None
    qtbot.mouseClick(short.download_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: short.status_text == "Connected to Some Game.")


def test_another_console_picked_and_the_offer_goes(short: ConnectBar) -> None:
    short.select_adapter("fake")
    assert not short.download_button.isVisible()


def test_another_try_takes_the_offer_away_until_it_is_known(
    qtbot: QtBot, short: ConnectBar, chooser: Chooser
) -> None:
    NeedsACore.there.add("put there by hand")
    press(qtbot, short)
    assert not short.download_button.isVisible()
    qtbot.waitUntil(lambda: connected(short))
    assert not short.download_button.isVisible()
