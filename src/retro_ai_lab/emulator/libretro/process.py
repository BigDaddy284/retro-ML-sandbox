"""A libretro core in a process of its own (T-1276).

A core is somebody else's machine code. In the app's process its crash is the app's, and
the hours of training with it. Here :class:`CoreProcess` starts a second process that
runs the core, and has the calls of :class:`LibretroCore`; what the core refuses comes
back as the same error. A process that is gone, or does not answer within ``patience``,
ends the connection as an emulator that was closed does.

The second process is the app's own program, started with an option that is not shown
(a packaged app has no Python to start). It calls back on a socket of this computer alone
and says a word made up for it, which it was given where other people's programs can't
read it; whoever does not know the word is hung up on before anything they send is read
as more than bytes. Messages are pickled Python values with their length in front.
"""

from __future__ import annotations

import contextlib
import ctypes
import hmac
import os
import pickle
import secrets
import signal
import socket
import struct
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from retro_ai_lab.cli import CHECK_CORE, PLAY_CORE
from retro_ai_lab.core import (
    ConfigurationError,
    EmulatorDisconnectedError,
    EmulatorError,
    RetroAILabError,
)
from retro_ai_lab.emulator.libretro.core import LibretroCore

WORD = "RETRO_AI_LAB_CORE_WORD"  # where the second process finds the word
PATIENCE = 10.0  # seconds the core may take for anything asked of it
GOES_BY_ITSELF = 2.0  # seconds a core that is told to close has for it
HERE = "127.0.0.1"
_LENGTH = struct.Struct("<Q")


def _new_word() -> str:
    return secrets.token_hex(32)


def _command(port: int) -> list[str]:
    app = [] if getattr(sys, "frozen", False) else ["-m", "retro_ai_lab"]
    return [sys.executable, *app, PLAY_CORE, str(port)]


def _read(link: socket.socket, size: int) -> bytearray:
    out = bytearray(size)
    left = memoryview(out)
    while left:
        got = link.recv_into(left)
        if not got:
            raise EOFError
        left = left[got:]
    return out


def _tell(link: socket.socket, what: Any) -> None:
    data = pickle.dumps(what, pickle.HIGHEST_PROTOCOL)
    link.sendall(_LENGTH.pack(len(data)) + data)


def _hear(link: socket.socket) -> Any:
    return pickle.loads(_read(link, _LENGTH.unpack(_read(link, _LENGTH.size))[0]))


class CoreProcess:
    """``library`` with ``game`` in it, in a process of its own: :class:`LibretroCore`
    from the outside. ``gone`` is called once if the process is lost."""

    def __init__(
        self,
        library: Path,
        game: Path,
        *,
        folder: Path,
        settings: Mapping[str, str] | None = None,
        load: Callable[[str], Any] = ctypes.CDLL,
        patience: float = PATIENCE,
        gone: Callable[[], None] = lambda: None,
    ) -> None:
        self._patience, self._gone = patience, gone
        self._link: socket.socket | None = None
        self._memory: bytes | None = None  # as they were last sent, until it plays on
        self._screen: tuple[int, int, bytes] | None = None
        self._looked = False  # at the picture of what was played last
        word = _new_word()
        with socket.create_server((HERE, 0)) as door:
            env = dict(os.environ, PYINSTALLER_SUPPRESS_SPLASH_SCREEN="1", **{WORD: word})
            if not getattr(sys, "frozen", False):
                home = str(Path(__file__).resolve().parents[3])
                env["PYTHONPATH"] = os.pathsep.join(filter(None, (home, env.get("PYTHONPATH"))))
            self._child = subprocess.Popen(
                _command(door.getsockname()[1]),
                env=env,
                stdin=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            try:
                self._link = self._let_in(door, word)
                self._link.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self._link.settimeout(patience)
                # A packaged app has a loader of its own, which can't be sent by its name.
                told = self._ask(
                    "start",
                    library,
                    game,
                    folder,
                    dict(settings or {}),
                    None if load is ctypes.CDLL else load,
                )
            except BaseException:
                self._stop()
                raise
        self.name, self.version, self.extensions, self.buttons = told

    def _let_in(self, door: socket.socket, word: str) -> socket.socket:
        """The core's process, which calls and says the word."""
        until = time.monotonic() + self._patience
        door.settimeout(0.1)
        while time.monotonic() < until:
            if self._child.poll() is not None:
                raise self._lost()
            try:
                link, _ = door.accept()
            except TimeoutError:
                continue
            link.settimeout(1.0)
            with contextlib.suppress(OSError, EOFError):
                if hmac.compare_digest(bytes(_read(link, len(word))), word.encode()):
                    return link
            link.close()
        raise self._slow()

    # ------------------------------------------------------------ playing

    def play(self, held: Iterable[str], frames: int) -> None:
        """Play so many frames with the buttons ``held``, the last with its picture."""
        looked, self._looked = self._looked, False
        self._memory = self._screen = None
        self._memory, self._screen = self._ask("play", list(held), frames, looked)

    def screen(self) -> tuple[int, int, bytes]:
        self._looked = True
        if self._screen is None:
            self._screen = self._ask("screen")
        return self._screen

    def memory(self) -> bytes:
        if self._memory is None:
            self._memory = self._ask("memory")
        return self._memory

    def save(self) -> bytes:
        out: bytes = self._ask("save")
        return out

    def restore(self, saved: bytes) -> None:
        self._memory = self._screen = None
        self._ask("restore", saved)

    def running(self) -> bool:
        """Whether the process is there, without asking it anything."""
        if self._link is not None and self._child.poll() is not None:
            self._lost()
        return self._link is not None

    def close(self) -> None:
        if self._link is None:
            return
        with contextlib.suppress(OSError):
            self._send(("close", ()))
            self._link.shutdown(socket.SHUT_WR)
        with contextlib.suppress(subprocess.TimeoutExpired):
            self._child.wait(GOES_BY_ITSELF)
        self._stop()

    # ------------------------------------------------------------ the link

    def _send(self, message: tuple[str, tuple[Any, ...]]) -> None:
        assert self._link is not None
        _tell(self._link, message)

    def _ask(self, what: str, *args: Any) -> Any:
        if self._link is None:
            raise EmulatorDisconnectedError("The emulator core is closed.")
        try:
            self._send((what, args))
            answer = _hear(self._link)
        except TimeoutError:
            raise self._slow() from None
        except (OSError, EOFError):
            raise self._lost() from None
        if isinstance(answer, RetroAILabError):
            raise answer
        return answer

    def _slow(self) -> EmulatorDisconnectedError:
        self._stop()
        self._gone()
        return EmulatorDisconnectedError(
            f"The emulator core has not answered for {self._patience:g} seconds, so the app "
            "stopped it."
        )

    def _lost(self) -> EmulatorDisconnectedError:
        with contextlib.suppress(subprocess.TimeoutExpired):
            self._child.wait(1.0)  # its end of the link goes a moment before it does
        code = self._child.poll()
        self._stop()
        self._gone()
        return EmulatorDisconnectedError(
            f"The emulator core stopped by itself (code {code}). The app is not affected; "
            "connect again to go on."
        )

    def _stop(self) -> None:
        """Whatever it is doing: it is no more after this."""
        if self._link is not None:
            self._link.close()
            self._link = None
        if self._child.poll() is None:
            self._child.kill()
        self._child.wait()


# ---------------------------------------------------------------- the second process


def _do(core: LibretroCore, what: str, args: tuple[Any, ...]) -> Any:
    """What the core answers. Playing brings the memory, and the picture where the one
    before was looked at: each question more is a wait for two processes to wake up."""
    if what != "play":
        return getattr(core, what)(*args)
    held, frames, looked = args
    core.play(held, frames)
    return core.memory(), core.screen() if looked else None


def serve(port: int) -> int:
    """What the second process does: run a core for whoever started it, until they close
    it or are gone."""
    with contextlib.suppress(ValueError):  # Ctrl+C is for the app, which closes this one
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    core: LibretroCore | None = None
    try:
        with socket.create_connection((HERE, port), PATIENCE) as link:
            link.settimeout(None)
            link.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            link.sendall(os.environ.pop(WORD, "").encode())
            while True:
                what, args = _hear(link)
                if what == "close":
                    return 0
                answer: Any
                try:
                    if what == "start":
                        library, game, folder, settings, load = args
                        core = LibretroCore(
                            library,
                            game,
                            folder=folder,
                            settings=settings,
                            load=load or ctypes.CDLL,
                        )
                        answer = (core.name, core.version, core.extensions, core.buttons)
                    else:
                        assert core is not None
                        answer = _do(core, what, args)
                except RetroAILabError as exc:
                    answer = exc
                except Exception as exc:
                    answer = EmulatorError(f"The emulator core failed: {exc!r}")
                _tell(link, answer)
    except (OSError, EOFError):  # the app is gone, or was never there
        return 1
    finally:
        if core is not None:
            core.close()


def check() -> int:
    """Whether a second process can be started and answers: 0 if so. It is asked for a
    file that is not there, and says so."""
    nowhere = Path("no such file")
    try:
        CoreProcess(nowhere, nowhere, folder=nowhere)
    except ConfigurationError:
        return 0
    except (EmulatorError, OSError):
        return 1
    return 1


__all__ = ["CHECK_CORE", "PATIENCE", "PLAY_CORE", "CoreProcess", "check", "serve"]
