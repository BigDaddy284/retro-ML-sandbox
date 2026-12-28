"""Connect / disconnect controls with a plain-English capability display."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Slot
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QPushButton,
    QWidget,
)

from retro_ai_lab.core import Capabilities, ConfigurationError
from retro_ai_lab.emulator.libretro.cores import MissingCoreError, core_file, fetch_core
from retro_ai_lab.emulator.libretro.zipped import games_in, is_zip
from retro_ai_lab.services import (
    ConnectionFailed,
    ConnectionState,
    ConnectionStateChanged,
    EmulatorConnected,
    EmulatorDisconnected,
)
from retro_ai_lab.ui.context import AppContext
from retro_ai_lab.ui.worker import report

CAPABILITY_LABELS: dict[str, str] = {
    "screen_capture": "see the screen",
    "memory_read": "look inside the game",
    "input": "press buttons",
    "frame_advance": "step one frame at a time",
    "speed_control": "change speed",
    "save_states": "save and rewind",
}
assert set(CAPABILITY_LABELS) == set(Capabilities.names())

STATUS_IDLE = "Pick a console and press Connect."
STATUS_CONNECTING = "Connecting…"


class _ConnectSignals(QObject):
    done = Signal(object)  # the exception, or None on success


class _ConnectTask(QRunnable):
    """Runs ``ConnectionService.connect`` off the GUI thread."""

    def __init__(self, context: AppContext, name: str, options: dict[str, Any]) -> None:
        super().__init__()
        self.signals = _ConnectSignals()
        self._context = context
        self._name = name
        self._options = options

    def run(self) -> None:
        try:
            self._context.connection.connect(self._name, **self._options)
        except Exception as exc:
            self.signals.done.emit(exc)
        else:
            self.signals.done.emit(None)


class _Fetch:
    """Downloads a missing emulator core off the GUI thread (T-1279). In a thread the app
    does not wait for: it may be closed while a slow site is still sending."""

    def __init__(self, core: str) -> None:
        self.signals = _ConnectSignals()
        self._core = core

    def run(self) -> None:
        try:
            fetch_core(self._core)
        except Exception as exc:
            report(self.signals.done, exc)
        else:
            report(self.signals.done, None)


class ConnectBar(QWidget):
    """Adapter picker, Connect/Disconnect buttons, status and capabilities."""

    def __init__(self, context: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("connect_bar")
        self._context = context
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._busy = False
        self._last_error: str | None = None
        self._last_request: tuple[str, dict[str, Any]] | None = None
        self._games = ""  # the folder of the last game picked
        self._missing: str | None = None  # the core the last game picked needs

        self._picker = QComboBox(self)
        self._picker.setObjectName("adapter_picker")
        for name, display in context.connection.available_adapters():
            self._picker.addItem(display, name)
        self._picker.currentIndexChanged.connect(lambda _: self._offer(None))

        self._connect = QPushButton("Connect", self)
        self._connect.setObjectName("connect_button")
        self._connect.clicked.connect(self._on_connect_clicked)
        self._disconnect = QPushButton("Disconnect", self)
        self._disconnect.setObjectName("disconnect_button")
        self._disconnect.clicked.connect(self.disconnect_now)

        self._download = QPushButton("Download it", self)
        self._download.setObjectName("download_button")
        self._download.setToolTip(
            "Gets this one free file from the people who make it, at buildbot.libretro.com, "
            "and opens your game."
        )
        self._download.clicked.connect(self._on_download_clicked)
        self._download.hide()

        self._status = QLabel(STATUS_IDLE, self)
        self._status.setObjectName("connect_status")
        self._status.setWordWrap(True)
        self._caps = QLabel("", self)
        self._caps.setObjectName("capability_strip")
        self._caps.setWordWrap(True)
        self._caps.hide()  # with nothing to say, its room is for the message beside it

        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.addWidget(QLabel("Console:", self))
        layout.addWidget(self._picker)
        layout.addWidget(self._connect)
        layout.addWidget(self._disconnect)
        layout.addWidget(self._download)
        layout.addWidget(self._status, 1)
        layout.addWidget(self._caps, 2)

        bridge = context.bridge
        unsubscribe = (
            bridge.subscribe(ConnectionStateChanged, self._on_state),
            bridge.subscribe(EmulatorConnected, self._on_connected),
            bridge.subscribe(EmulatorDisconnected, self._on_disconnected),
            bridge.subscribe(ConnectionFailed, self._on_failed),
        )
        self.destroyed.connect(lambda *_: [off() for off in unsubscribe])
        self._apply_state(context.connection.state)

    # --------------------------------------------------------------- API

    @property
    def selected_adapter(self) -> str | None:
        data = self._picker.currentData()
        return str(data) if data is not None else None

    def select_adapter(self, name: str) -> None:
        index = self._picker.findData(name)
        if index < 0:
            raise ValueError(f"No adapter {name!r} in the picker.")
        self._picker.setCurrentIndex(index)

    @property
    def status_text(self) -> str:
        return self._status.text()

    @property
    def capability_text(self) -> str:
        return self._caps.text()

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def busy(self) -> bool:
        return self._busy

    @property
    def connect_button(self) -> QPushButton:
        return self._connect

    @property
    def disconnect_button(self) -> QPushButton:
        return self._disconnect

    @property
    def download_button(self) -> QPushButton:
        return self._download

    def connect_now(self, name: str | None = None, **options: Any) -> bool:
        """Start connecting in the background. Returns False if not possible now."""
        if self._busy or self._context.connection.state is not ConnectionState.DISCONNECTED:
            return False
        adapter = name or self.selected_adapter
        if adapter is None:
            self._status.setText("There is no console to connect to.")
            return False
        self._busy = True
        self._last_error = None
        self._offer(None)
        self._last_request = (adapter, dict(options))
        self._connect.setText("Connect")
        self._status.setText(STATUS_CONNECTING)
        self._update_buttons()
        task = _ConnectTask(self._context, adapter, options)
        task.signals.done.connect(self._on_task_done)
        self._pool.start(task)
        return True

    @Slot()
    def disconnect_now(self) -> None:
        self._context.connection.disconnect()

    def reconnect(self) -> bool:
        """Connect again with the same console and options as last time."""
        if self._last_request is None:
            return self.connect_now()
        name, options = self._last_request
        return self.connect_now(name, **options)

    @property
    def offering_reconnect(self) -> bool:
        return self._connect.text() == "Reconnect"

    # ------------------------------------------------------------ internal

    def _on_connect_clicked(self) -> None:
        if self.offering_reconnect:
            self.reconnect()
            return
        adapter = self.selected_adapter
        kinds = self._context.connection.games_of(adapter) if adapter else ()
        if not kinds:
            self.connect_now()
        elif (game := self._pick_game(kinds)) is not None:
            self.connect_now(**game)

    def _pick_game(self, kinds: tuple[str, ...]) -> dict[str, Any] | None:
        """What to connect with for the game a person picks, for an emulator that opens it
        itself (T-1277). Of a zip with several games they pick which (T-1280)."""
        wanted = f"Games ({' '.join('*.' + kind for kind in kinds)})"
        picked, _ = QFileDialog.getOpenFileName(self, "Pick a game", self._games, wanted)
        if not picked:
            return None
        file = Path(picked)
        self._games = str(file.parent)
        if not is_zip(file):
            return {"game": file}
        try:
            games = games_in(file)
        except ConfigurationError as exc:
            self._status.setText(f"Couldn't connect: {exc}")
            return None
        name, sure = games[0], True
        if len(games) > 1:
            label = f"There are {len(games)} games in {file.name}:"
            name, sure = QInputDialog.getItem(self, "Pick a game", label, games, 0, False)
        return {"game": file, "inside": name} if sure else None

    def _on_task_done(self, error: object) -> None:
        self._busy = False
        if isinstance(error, Exception):
            self._last_error = str(error) or error.__class__.__name__
        if isinstance(error, MissingCoreError):
            self._offer(error.core)
        self._update_buttons()

    def _offer(self, core: str | None) -> None:
        """Offer to download ``core``, or no longer offer anything (T-1279)."""
        self._missing = core
        self._download.setVisible(core is not None)

    def _on_download_clicked(self) -> None:
        if self._busy or self._missing is None:
            return
        self._busy = True
        self._status.setText(f"Downloading {core_file(self._missing)}…")
        self._update_buttons()
        fetch = _Fetch(self._missing)
        fetch.signals.done.connect(self._on_fetched)
        threading.Thread(target=fetch.run, name="fetch-core", daemon=True).start()

    def _on_fetched(self, error: object) -> None:
        self._busy = False
        self._update_buttons()
        if isinstance(error, Exception):
            self._last_error = str(error) or error.__class__.__name__
            self._status.setText(self._last_error)
        else:
            self.reconnect()

    def _on_state(self, event: ConnectionStateChanged) -> None:
        self._apply_state(event.new)

    def _apply_state(self, state: ConnectionState) -> None:
        if state is ConnectionState.CONNECTING:
            self._status.setText(STATUS_CONNECTING)
        elif state is ConnectionState.DISCONNECTED and self._status.text() == STATUS_CONNECTING:
            self._status.setText(STATUS_IDLE)
        self._update_buttons()

    def _update_buttons(self) -> None:
        state = self._context.connection.state
        self._connect.setEnabled(not self._busy and state is ConnectionState.DISCONNECTED)
        self._disconnect.setEnabled(state is ConnectionState.CONNECTED)
        self._download.setEnabled(not self._busy)
        self._picker.setEnabled(not self._busy and state is ConnectionState.DISCONNECTED)

    def _on_connected(self, event: EmulatorConnected) -> None:
        self._status.setText(f"Connected to {event.game_info.title}.")
        self._caps.setText(describe_capabilities(event.capabilities))
        self._caps.show()

    def _on_disconnected(self, event: EmulatorDisconnected) -> None:
        self._caps.setText("")
        self._caps.hide()
        if event.expected:
            self._status.setText(STATUS_IDLE)
        else:
            self._status.setText(
                f"Lost the connection: {event.reason} Press Reconnect to try again."
            )
            self._connect.setText("Reconnect")

    def _on_failed(self, event: ConnectionFailed) -> None:
        self._status.setText(f"Couldn't connect: {event.reason}")


def describe_capabilities(caps: Capabilities) -> str:
    """One child-friendly line: 'Can: see the screen. Can't: save and rewind.'"""
    can = [label for name, label in CAPABILITY_LABELS.items() if caps.supports(name)]
    cannot = [label for name, label in CAPABILITY_LABELS.items() if not caps.supports(name)]
    parts = []
    if can:
        parts.append("Can: " + ", ".join(can) + ".")
    if cannot:
        parts.append("Can't: " + ", ".join(cannot) + ".")
    return " ".join(parts)


__all__ = [
    "CAPABILITY_LABELS",
    "STATUS_CONNECTING",
    "STATUS_IDLE",
    "ConnectBar",
    "describe_capabilities",
]
