"""Wire format of the BizHawk bridge (ARCHITECTURE.md §5).

One JSON object per line in each direction. The app numbers its requests;
the script answers each in order with the same ``id`` and ``ok`` true or
false. Bytes travel as base64. Everything the script could get wrong is
turned into :class:`~retro_ai_lab.core.ProtocolError` here, and anything the
socket does wrong into :class:`~retro_ai_lab.core.EmulatorDisconnectedError`
or :class:`~retro_ai_lab.core.EmulatorError`, so the adapter only deals in
the app's own errors.

:class:`Link` also times every call and writes a one-line summary to the
log every few seconds (T-819), so a log from the user's PC says what each
command costs.
"""

from __future__ import annotations

import contextlib
import json
import logging
import select
import socket
import time
from collections.abc import Callable, Mapping
from typing import Any

from retro_ai_lab.core import EmulatorDisconnectedError, EmulatorError, ProtocolError
from retro_ai_lab.core.worklog import CallStats

PROTOCOL_VERSION = 3  # bumped with the bridge scripts whenever their answers change (T-891)
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 43110
MAX_LINE = 16 * 1024 * 1024  # a screenshot in base64 is well under this
_CHUNK = 65536


def encode_request(request_id: int, cmd: str, **fields: Any) -> bytes:
    """One request line, newline included."""
    if "id" in fields or "cmd" in fields:
        raise ProtocolError("Request fields can't be called 'id' or 'cmd'.")
    body = {"id": request_id, "cmd": cmd, **fields}
    return (json.dumps(body, separators=(",", ":"), ensure_ascii=True) + "\n").encode("ascii")


def decode_response(line: bytes, expected_id: int) -> dict[str, Any]:
    """Parse one response line and check it answers request ``expected_id``.

    Returns the whole object. ``ok`` false is reported as an
    :class:`EmulatorError` carrying the script's message.
    """
    try:
        data = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ProtocolError("The emulator sent something that was not JSON.") from exc
    if not isinstance(data, dict):
        raise ProtocolError("The emulator sent a JSON value that was not an object.")
    if data.get("id") != expected_id:
        raise ProtocolError(
            f"The emulator answered request {data.get('id')!r} instead of {expected_id}."
        )
    ok = data.get("ok")
    if ok is True:
        return data
    if ok is False:
        raise EmulatorError(str(data.get("error") or "The emulator refused the request."))
    raise ProtocolError("The emulator's answer had no 'ok' field.")


def _late_answer(line: bytes, expected_id: int) -> int | None:
    """The id of a well-formed answer to an earlier request than ``expected_id``, else None."""
    try:
        data = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    answered = data.get("id")
    if isinstance(answered, bool) or not isinstance(answered, int) or answered >= expected_id:
        return None
    return answered


class LineChannel:
    """Newline-framed messages over a connected socket, with a read buffer."""

    def __init__(self, sock: socket.socket) -> None:
        self._sock = sock
        self._buffer = bytearray()
        self._open = True
        self._heard = 0  # bytes received so far (T-1087)

    @property
    def heard(self) -> int:
        """How many bytes have arrived over the channel so far (T-1087)."""
        return self._heard

    def _line(self) -> bytes | None:
        """A whole line from the buffer, if one is there."""
        cut = self._buffer.find(b"\n")
        if cut < 0:
            if len(self._buffer) > MAX_LINE:
                self.close()
                raise ProtocolError("The emulator sent a message that was far too long.")
            return None
        line = bytes(self._buffer[:cut])
        del self._buffer[: cut + 1]
        return line

    def take_waiting(self) -> bytes | None:
        """A whole line from what has already arrived, without waiting (T-1087).

        Everything the socket holds now is read in first. A thread kept from
        running (another thread holding Python's lock in a long call) can find its
        answer here after its wait is up: it came in time, and was only not read.
        """
        line = self._line()
        if line is not None:
            return line
        while True:
            try:
                readable, _, _ = select.select([self._sock], [], [], 0)
                if not readable:
                    return self._line()
                chunk = self._sock.recv(_CHUNK)
            except OSError as exc:
                self.close()
                raise EmulatorDisconnectedError("The emulator went away.") from exc
            if not chunk:
                self.close()
                raise EmulatorDisconnectedError("The emulator closed the connection.")
            self._heard += len(chunk)
            self._buffer += chunk
            line = self._line()
            if line is not None:
                return line

    @property
    def is_open(self) -> bool:
        return self._open

    def send_line(self, line: bytes) -> None:
        try:
            self._sock.sendall(line)
        except OSError as exc:
            self.close()
            raise EmulatorDisconnectedError("The emulator went away.") from exc

    def receive_line(self, timeout_s: float) -> bytes:
        """The next line without its newline; waits at most ``timeout_s``."""
        while True:
            line = self._line()
            if line is not None:
                return line
            self._sock.settimeout(timeout_s)
            try:
                chunk = self._sock.recv(_CHUNK)
            except TimeoutError as exc:
                raise EmulatorError(
                    f"The emulator did not answer within {timeout_s:g} seconds."
                ) from exc
            except OSError as exc:
                self.close()
                raise EmulatorDisconnectedError("The emulator went away.") from exc
            if not chunk:
                self.close()
                raise EmulatorDisconnectedError("The emulator closed the connection.")
            self._heard += len(chunk)
            self._buffer += chunk

    def peer_closed(self) -> bool:
        """Has the other end gone, without our sending anything to find out?

        A socket that is readable yet yields no bytes has been closed by its
        peer. Unread data waiting is not a closed peer. A channel we closed
        ourselves counts as closed.
        """
        if not self._open:
            return True
        try:
            readable, _, _ = select.select([self._sock], [], [], 0)
            if not readable:
                return False
            return self._sock.recv(1, socket.MSG_PEEK) == b""
        except OSError:
            return True

    def close(self) -> None:
        if not self._open:
            return
        self._open = False
        with contextlib.suppress(OSError):
            self._sock.shutdown(socket.SHUT_RDWR)
        self._sock.close()


log = logging.getLogger(__name__)

REPORT_EVERY_S = 5.0


class Link:
    """Numbered request/response calls over a :class:`LineChannel`.

    Every call is timed. Once ``report_every_s`` of calls have gone by, the
    next call writes a summary line to the log and starts a new window.
    """

    def __init__(
        self,
        channel: LineChannel,
        *,
        timeout_s: float,
        report_every_s: float = REPORT_EVERY_S,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._channel = channel
        self._timeout_s = timeout_s
        self._next_id = 1
        self._report_every_s = report_every_s
        self._clock = clock
        self._stats: dict[str, CallStats] = {}
        self._totals: dict[str, CallStats] = {}
        self._window_started = clock()

    @property
    def stats(self) -> Mapping[str, CallStats]:
        """Per-command timings for the current window."""
        return dict(self._stats)

    @property
    def totals(self) -> Mapping[str, CallStats]:
        """Per-command timings since the link opened (never reset, T-830)."""
        return dict(self._totals)

    def summary(self, *, lifetime: bool = False) -> str:
        """One line, slowest command (by total time) first.

        ``lifetime`` describes every call since the link opened instead of
        the current window.
        """
        stats = self._totals if lifetime else self._stats
        if not stats:
            return "no calls"
        ordered = sorted(stats.items(), key=lambda item: item[1].total_s, reverse=True)
        return "; ".join(stats.describe(name) for name, stats in ordered)

    @property
    def is_open(self) -> bool:
        return self._channel.is_open

    @property
    def timeout_s(self) -> float:
        return self._timeout_s

    def call(self, cmd: str, *, timeout_s: float | None = None, **fields: Any) -> dict[str, Any]:
        """Send ``cmd`` and return the script's answer (an ``ok`` response)."""
        if not self._channel.is_open:
            raise EmulatorDisconnectedError()
        request_id = self._next_id
        self._next_id += 1
        started = self._clock()
        wait = self._timeout_s if timeout_s is None else timeout_s
        channel = self._channel
        try:
            channel.send_line(encode_request(request_id, cmd, **fields))
            # The wait is for the emulator falling silent, not for this thread
            # getting round to reading (T-1087): when it is up, what has already
            # arrived is looked at once more, and bytes that came meanwhile start
            # it again. Only a whole wait with nothing heard is no answer.
            quiet_since, heard = started, channel.heard
            while True:
                remaining = wait - (self._clock() - quiet_since)
                line: bytes | None = None
                if remaining > 0:
                    try:
                        line = channel.receive_line(remaining)
                    except (EmulatorDisconnectedError, ProtocolError):
                        raise
                    except EmulatorError:
                        line = None  # the wait ran out: look at what has come, below
                if line is None:
                    line = channel.take_waiting()
                    if line is None:
                        if channel.heard != heard:
                            quiet_since, heard = self._clock(), channel.heard
                            continue
                        raise EmulatorError(f"The emulator did not answer within {wait:g} seconds.")
                late = _late_answer(line, request_id)
                if late is not None:
                    # The answer to a call that already gave up (T-854): one slow
                    # answer costs that call, not the link.
                    log.info("Skipped the emulator's late answer to request %d.", late)
                    continue
                try:
                    return decode_response(line, request_id)
                except ProtocolError:
                    self._channel.close()
                    raise
        finally:
            self._record(cmd, self._clock() - started)

    def note(self, name: str, elapsed_s: float) -> None:
        """Record a timing the emulator reported about a call, under its own name (T-890)."""
        self._stats.setdefault(name, CallStats()).add(elapsed_s)
        self._totals.setdefault(name, CallStats()).add(elapsed_s)

    def _record(self, cmd: str, elapsed_s: float) -> None:
        self._stats.setdefault(cmd, CallStats()).add(elapsed_s)
        self._totals.setdefault(cmd, CallStats()).add(elapsed_s)
        now = self._clock()
        window = now - self._window_started
        if self._report_every_s > 0 and window >= self._report_every_s:
            log.info("Emulator link, last %.0f s: %s", window, self.summary())
            self._stats = {}
            self._window_started = now

    def peer_closed(self) -> bool:
        return self._channel.peer_closed()

    def close(self) -> None:
        self._channel.close()


BIZHAWK_HINT = (
    "Open retro_ai_lab.lua in EmuHawk's Lua Console (Tools > Lua Console > Open Script) "
    "and try again."
)


def open_link(
    host: str,
    port: int,
    *,
    timeout_s: float,
    call_timeout_s: float | None = None,
    emulator: str = "BizHawk",
    hint: str = BIZHAWK_HINT,
) -> Link:
    """Connect to the bridge; failures become child-readable errors.

    ``timeout_s`` is for connecting; calls wait ``call_timeout_s`` (the same
    when not given).
    """
    # A refused connection surfaces as ConnectionRefusedError on Linux but as a
    # timeout on Windows (which keeps retrying until the deadline), so every
    # failure to connect gets the same advice.
    try:
        sock = socket.create_connection((host, port), timeout=timeout_s)
    except OSError as exc:
        raise EmulatorError(f"Couldn't find {emulator} on port {port}. {hint}") from exc
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return Link(
        LineChannel(sock), timeout_s=timeout_s if call_timeout_s is None else call_timeout_s
    )


__all__ = [
    "BIZHAWK_HINT",
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "MAX_LINE",
    "PROTOCOL_VERSION",
    "LineChannel",
    "Link",
    "decode_response",
    "encode_request",
    "open_link",
]
