"""``BizHawkSimulator``: a Python stand-in for EmuHawk running the bridge.

It speaks the protocol of ARCHITECTURE.md §5 over a real TCP socket, with
the Toy Racer behind it, so the adapter and everything above it can be
tested without an emulator, and so faults can be injected that a real
emulator would only show by accident: never answering, speaking another
protocol version, sending garbage, or dropping the link after N requests.
"""

from __future__ import annotations

import base64
import contextlib
import json
import socket
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from retro_ai_lab.core import ConfigurationError
from retro_ai_lab.emulator.bizhawk.image import encode_png
from retro_ai_lab.emulator.bizhawk.protocol import DEFAULT_HOST, PROTOCOL_VERSION
from retro_ai_lab.emulator.fake.toy_racer import BUTTONS, RAM_SIZE, ToyRacer

SYSTEM = "TOY"
ROM_NAME = "Toy Racer"
BIZHAWK_VERSION = "simulator"
DOMAIN = "RAM"
PAD = tuple(b.label for b in BUTTONS)  # the labels an EmuHawk pad would list
_ACCEPT_POLL_S = 0.05

Handler = Callable[[dict[str, Any]], dict[str, Any]]


class BizHawkSimulator:
    """Context manager: ``with BizHawkSimulator() as sim: adapter(port=sim.port)``."""

    def __init__(
        self,
        *,
        host: str = DEFAULT_HOST,
        port: int = 0,
        seed: int = 0,
        script_version: int = PROTOCOL_VERSION,
        answer: bool = True,
        garbage: bool = False,
        drop_after: int | None = None,
        no_game: bool = False,
        screenshot: str | None = "png",
        short_reads: bool = False,
        frame_delay_s: float = 0.0,
        whole: bool = True,
    ) -> None:
        if drop_after is not None and drop_after < 0:
            raise ConfigurationError("drop_after must be >= 0 or None.")
        self._host = host
        self._port = port
        self._game = ToyRacer(seed)
        self._script_version = script_version
        self._whole = whole  # says it sends every answer whole (T-1087)
        self._answer = answer
        self._garbage = garbage
        self._drop_after = drop_after
        self._no_game = no_game
        if screenshot not in (None, "png", "garbage"):
            raise ConfigurationError("screenshot must be 'png', 'garbage' or None.")
        self._screenshot = screenshot
        self.image_files: list[str] = []  # paths the app asked screenshots into (T-825)
        self.write_image_files = True
        self._short_reads = short_reads
        if frame_delay_s < 0:
            raise ConfigurationError("frame_delay_s must be >= 0.")
        self._frame_delay_s = frame_delay_s  # how long a frame takes (T-853)
        self._server: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._connections = 0
        self._requests: list[dict[str, Any]] = []
        self._paused = False
        self._free_run = False
        self._client: socket.socket | None = None
        self._closing = False
        self._held: dict[str, bool] = dict.fromkeys(PAD, False)
        self.real_pad: tuple[str, ...] = ()  # what the simulated person holds (T-887), as names
        self._speed: int | None = None
        self._states: dict[str, bytes] = {}

    # ---------------------------------------------------------- lifecycle

    def __enter__(self) -> BizHawkSimulator:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def start(self) -> None:
        if self._server is not None:
            return
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((self._host, self._port))
        server.listen(1)
        server.settimeout(_ACCEPT_POLL_S)
        self._server = server
        self._port = server.getsockname()[1]
        self._stop.clear()
        self._thread = threading.Thread(target=self._serve, name="bizhawk-simulator", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.drop_client()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        if self._server is not None:
            self._server.close()
            self._server = None

    def drop_client(self) -> None:
        """Close the app's connection without a ``bye``, like a crash would."""
        with self._lock:
            client, self._client = self._client, None
        if client is not None:
            with contextlib.suppress(OSError):
                client.shutdown(socket.SHUT_RDWR)
            client.close()

    # ------------------------------------------------------------ queries

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        return self._port

    @property
    def game(self) -> ToyRacer:
        return self._game

    @property
    def connections(self) -> int:
        """How many times the app has connected."""
        with self._lock:
            return self._connections

    @property
    def requests(self) -> tuple[dict[str, Any], ...]:
        """Every request received, in order."""
        with self._lock:
            return tuple(self._requests)

    @property
    def paused(self) -> bool:
        with self._lock:
            return self._paused

    @property
    def free_run(self) -> bool:
        with self._lock:
            return self._free_run

    @property
    def speed(self) -> int | None:
        """The last speed asked for, in percent."""
        with self._lock:
            return self._speed

    @property
    def slots(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._states))

    @property
    def held(self) -> dict[str, bool]:
        """Every pad button and whether the app holds it down."""
        with self._lock:
            return dict(self._held)

    # ------------------------------------------------------------ serving

    def _serve(self) -> None:
        assert self._server is not None
        while not self._stop.is_set():
            try:
                client, _ = self._server.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            with self._lock:
                self._connections += 1
                self._client = client
            try:
                self._session(client)
            finally:
                with self._lock:
                    if self._client is client:
                        self._client = None
                    self._paused = False
                    self._held = dict.fromkeys(PAD, False)
                client.close()

    def _session(self, client: socket.socket) -> None:
        client.settimeout(_ACCEPT_POLL_S)
        buffer = bytearray()
        served = 0
        while not self._stop.is_set():
            cut = buffer.find(b"\n")
            if cut < 0:
                try:
                    chunk = client.recv(65536)
                except TimeoutError:
                    continue
                except OSError:
                    return
                if not chunk:
                    return
                buffer += chunk
                continue
            line = bytes(buffer[:cut])
            del buffer[: cut + 1]
            if self._drop_after is not None and served >= self._drop_after:
                return
            served += 1
            reply = self._reply(line)
            if reply is None:
                continue
            try:
                client.sendall(reply)
            except OSError:
                return
            if self._closing:
                self._closing = False
                return

    def _reply(self, line: bytes) -> bytes | None:
        try:
            request = json.loads(line.decode("utf-8"))
        except ValueError:
            request = None
        if not isinstance(request, dict):
            return _encode({"id": None, "ok": False, "error": "That was not a JSON object."})
        with self._lock:
            self._requests.append(request)
        if not self._answer:
            return None
        if self._garbage:
            return b"this is not json\n"
        request_id = request.get("id")
        cmd = request.get("cmd")
        handler = self._handlers().get(str(cmd))
        if handler is None:
            return _encode({"id": request_id, "ok": False, "error": f"Unknown command {cmd!r}."})
        try:
            body = handler(request)
        except ConfigurationError as exc:
            return _encode({"id": request_id, "ok": False, "error": str(exc)})
        return _encode({"id": request_id, "ok": True, "frame": self._game.state.frame, **body})

    def _handlers(self) -> dict[str, Handler]:
        return {
            "hello": self._hello,
            "ping": lambda _r: {},
            "bye": self._bye,
            "mode": self._mode,
            "screenshot": self._screenshot_cmd,
            "input": self._input,
            "read": self._read,
            "step": self._step,
            "speed": self._speed_cmd,
            "save": self._save,
            "load": self._load,
        }

    def _hello(self, request: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._paused = not self._free_run
        return {
            "script": self._script_version,
            "bizhawk": BIZHAWK_VERSION,
            "system": "NULL" if self._no_game else SYSTEM,
            "rom": "" if self._no_game else ROM_NAME,
            "hash": f"toyracer-{self._game.seed}",
            "domains": [{"name": DOMAIN, "size": RAM_SIZE}],
            "buttons": list(PAD),
            "commands": sorted(self._handlers()),
            **({"whole": True} if self._whole else {}),
        }

    def _bye(self, request: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._paused = False
            self._held = dict.fromkeys(PAD, False)
        self._closing = True
        return {}

    def _read(self, request: dict[str, Any]) -> dict[str, Any]:
        reads = request.get("reads")
        if not isinstance(reads, list) or not all(isinstance(r, dict) for r in reads):
            raise ConfigurationError("'reads' must be a list of {domain, addr, len}.")
        out = []
        for item in reads:
            domain, addr, length = item.get("domain"), item.get("addr"), item.get("len")
            if domain != DOMAIN:
                raise ConfigurationError(f"Unknown memory domain '{domain}'.")
            if not all(
                isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in (addr, length)
            ):
                raise ConfigurationError("A read needs a whole-number address and length.")
            if addr + length > RAM_SIZE:
                raise ConfigurationError(
                    f"Read of {length} bytes at {addr} is outside '{DOMAIN}' (size {RAM_SIZE})."
                )
            data = self._game.ram[addr : addr + length]
            if self._short_reads:
                data = data[:-1]
            out.append(b64(data))
        return {"reads": out}

    def _step(self, request: dict[str, Any]) -> dict[str, Any]:
        frames = request.get("frames")
        if isinstance(frames, bool) or not isinstance(frames, int) or not 1 <= frames <= 3600:
            raise ConfigurationError("'frames' must be a whole number from 1 to 3600.")
        watch = request.get("watch")
        if watch is not None and not isinstance(watch, bool):
            raise ConfigurationError("'watch' must be true or false.")
        if watch and "buttons" in request:
            raise ConfigurationError("A step cannot hold the pad and watch it at once.")
        if "buttons" in request:
            self._input(request)
        if watch:  # the pad is left to the person (T-887)
            pressed = tuple(b.name for b in BUTTONS if b.name in self.real_pad)
        else:
            with self._lock:
                pressed = tuple(b.name for b in BUTTONS if self._held.get(b.label, False))
        for _ in range(frames):
            if self._frame_delay_s:
                time.sleep(self._frame_delay_s)
            self._game.step(pressed)
        body: dict[str, Any] = {}
        if "reads" in request:
            body.update(self._read(request))
        if request.get("screenshot") is True:
            body.update(self._screenshot_cmd(request))
        if watch:
            body["pressed"] = [b.label for b in BUTTONS if b.name in pressed]
        return body

    def _speed_cmd(self, request: dict[str, Any]) -> dict[str, Any]:
        percent = request.get("percent")
        if isinstance(percent, bool) or not isinstance(percent, int | float) or percent <= 0:
            raise ConfigurationError("'percent' must be a number above zero.")
        with self._lock:
            self._speed = max(1, round(percent))
        return {}

    def _save(self, request: dict[str, Any]) -> dict[str, Any]:
        slot = _slot(request)
        with self._lock:
            self._states[slot] = self._game.snapshot()
        return {}

    def _load(self, request: dict[str, Any]) -> dict[str, Any]:
        slot = _slot(request)
        with self._lock:
            snapshot = self._states.get(slot)
        if snapshot is None:
            return {"loaded": False}
        self._game.restore(snapshot)
        return {"loaded": True}

    def _input(self, request: dict[str, Any]) -> dict[str, Any]:
        buttons = request.get("buttons")
        if not isinstance(buttons, dict):
            raise ConfigurationError("'buttons' must be a table of button names to true or false.")
        for name, value in buttons.items():
            if name not in PAD:
                raise ConfigurationError(f"This pad has no button '{name}'.")
            if not isinstance(value, bool):
                raise ConfigurationError(f"Button '{name}' must be true or false.")
        with self._lock:
            self._held = dict.fromkeys(PAD, False)
            self._held.update(buttons)
        return {}

    def _screenshot_cmd(self, request: dict[str, Any]) -> dict[str, Any]:
        if self._screenshot is None:
            return {"image": None}
        if self._screenshot == "garbage":
            return {"image": "not base64 at all!"}
        path = request.get("image_file")
        if path is not None:
            if not isinstance(path, str) or not path.endswith(".png"):
                raise ConfigurationError("'image_file' must be a path ending in .png.")
            if self.write_image_files:
                Path(path).write_bytes(encode_png(self._game.render()))
            self.image_files.append(path)
            return {"image_file": path}
        return {"image": b64(encode_png(self._game.render()))}

    def _mode(self, request: dict[str, Any]) -> dict[str, Any]:
        free_run = request.get("free_run")
        if not isinstance(free_run, bool):
            raise ConfigurationError("'free_run' must be true or false.")
        with self._lock:
            self._free_run = free_run
            self._paused = not free_run
        return {}


def _slot(request: dict[str, Any]) -> str:
    slot = request.get("slot")
    if not isinstance(slot, str) or not slot or not slot.replace("_", "").isalnum():
        raise ConfigurationError("'slot' must be a name of letters, digits and underscores.")
    return slot


def _encode(body: dict[str, Any]) -> bytes:
    return (json.dumps(body, separators=(",", ":")) + "\n").encode("utf-8")


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


__all__ = ["BIZHAWK_VERSION", "ROM_NAME", "SYSTEM", "BizHawkSimulator"]
