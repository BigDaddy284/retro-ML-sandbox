"""T-1087: the link to BizHawk survives a moment when the app is busy.

Boss's log of 1 Dec (Smash T.V.): three disconnects in two minutes, each while
the app's window was busy for 3 to 5 seconds. The bridge script sent an answer
once on a socket that does not wait; what did not fit was lost, so the answer
never ended and its first part ran into the next one. The script now sends
every answer whole, and the app takes an answer that has arrived before it says
the emulator did not answer.
"""

from __future__ import annotations

import base64
import json
import socket
import threading
import time
from pathlib import Path

import pytest

from retro_ai_lab.core import Button, EmulatorDisconnectedError, EmulatorError, ProtocolError
from retro_ai_lab.emulator.bizhawk import BizHawkAdapter, BizHawkSimulator
from retro_ai_lab.emulator.bizhawk.protocol import LineChannel, Link
from tests.unit.emulator.bizhawk.lua_host import LuaScriptHost


def _temp_here(monkeypatch: pytest.MonkeyPatch, folder: Path) -> None:
    for name in ("TEMP", "TMP", "TMPDIR"):
        monkeypatch.setenv(name, str(folder))


# ------------------------------------------------------------------ the script


def test_every_answer_arrives_whole_on_a_socket_that_takes_a_little_at_a_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _temp_here(monkeypatch, tmp_path)
    with LuaScriptHost() as host:
        host.send_room = 37  # the app's side takes 37 bytes a send, hello included
        adapter = BizHawkAdapter(port=host.port, call_timeout_s=5.0, image_transfer="socket")
        adapter.connect(timeout_s=5.0)
        assert adapter.is_connected
        ram = next(r for r in adapter.memory_regions() if r.name == "ram")
        before = host.partial_sends
        for _ in range(3):
            result = adapter.step(
                2, pressed={Button("up", "Up")}, reads=[("ram", 0, ram.size)], screenshot=True
            )
            assert result.reads == (host.game.ram,)
            assert result.frame is not None and result.frame.number == host.frames
        assert adapter.read_memory("ram", 0, ram.size) == host.game.ram
        answer = adapter._call("step", frames=1, screenshot=True)
        assert base64.b64decode(answer["image"])[:8] == b"\x89PNG\r\n\x1a\n"
        adapter.save_state("lap_1")
        adapter.load_state("lap_1")
        # Each answer with a picture or the whole memory went in many sends.
        assert host.partial_sends - before > 20
        assert adapter.is_connected
        adapter.disconnect()
        assert host.error is None


def test_the_script_waits_while_the_app_is_not_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The app's threads held up for a moment: nothing goes, then the rest goes."""
    _temp_here(monkeypatch, tmp_path)
    with LuaScriptHost() as host:
        adapter = BizHawkAdapter(port=host.port, call_timeout_s=5.0, image_transfer="socket")
        adapter.connect(timeout_s=5.0)
        host.send_room = 500
        host.taking = False
        timer = threading.Timer(0.4, lambda: setattr(host, "taking", True))
        timer.start()
        try:
            started = time.monotonic()
            answer = adapter._call("step", frames=1, screenshot=True)
            took = time.monotonic() - started
        finally:
            timer.cancel()
        assert base64.b64decode(answer["image"])[:8] == b"\x89PNG\r\n\x1a\n"
        assert took >= 0.35  # it was waited for, not dropped
        assert host.send_waits > 0
        assert adapter.read_memory("ram", 0, 4) == host.game.ram[:4]  # nothing ran over
        adapter.disconnect()
        assert host.error is None


def test_a_socket_that_never_takes_more_lets_the_app_go_after_the_wait() -> None:
    """EmuHawk is not held for ever by an app that has stopped reading."""
    with LuaScriptHost(send_wait_s=0.3) as host:
        adapter = BizHawkAdapter(port=host.port, call_timeout_s=5.0)
        adapter.connect(timeout_s=5.0)
        host.send_room = 10
        host.taking = False
        started = time.monotonic()
        with pytest.raises(EmulatorDisconnectedError):
            adapter._call("step", frames=1, screenshot=True, image_file="")
        assert time.monotonic() - started < 3.0
        assert any(b"did not take an answer for 0.3 s" in line for line in host.log)
        # The script goes on: the app connects again and is answered.
        host.taking = True
        host.send_room = None
        again = BizHawkAdapter(port=host.port, call_timeout_s=5.0)
        again.connect(timeout_s=5.0)
        assert again.read_memory("ram", 0, 4) == host.game.ram[:4]
        again.disconnect()
        assert host.error is None


def test_the_script_waits_thirty_seconds_unless_told_otherwise() -> None:
    script = (
        Path(__file__).parents[4] / "src/retro_ai_lab/emulator/bizhawk/retro_ai_lab.lua"
    ).read_text(encoding="utf-8")
    assert "local SEND_WAIT_S = tonumber(RETRO_AI_LAB_SEND_WAIT_S) or 30\n" in script


# ---------------------------------------------------------------- the versions


def test_bizhawks_script_says_it_sends_whole_and_one_that_does_not_is_refused() -> None:
    with LuaScriptHost() as host:
        adapter = BizHawkAdapter(port=host.port, call_timeout_s=5.0)
        adapter.connect(timeout_s=5.0)
        assert adapter._hello["whole"] is True
        adapter.disconnect()
    with BizHawkSimulator(whole=False) as sim:
        adapter = BizHawkAdapter(port=sim.port)
        with pytest.raises(ProtocolError, match="an older bridge script") as refused:
            adapter.connect(timeout_s=1.0)
        assert "answers were always sent whole" in str(refused.value)
        assert "open the one that came with this app" in str(refused.value)
        assert not adapter.is_connected
    with BizHawkSimulator() as sim:
        adapter = BizHawkAdapter(port=sim.port)
        adapter.connect(timeout_s=1.0)
        assert adapter.is_connected
        adapter.disconnect()


# ------------------------------------------------------------- the app's wait


def _answer(request_id: int, **fields: object) -> bytes:
    return json.dumps({"id": request_id, "ok": True, **fields}).encode() + b"\n"


class Late:
    """A clock for a thread that got to read only after its wait was up: once
    ``armed``, the call starts at 0 and every later look says 100 s."""

    def __init__(self) -> None:
        self.armed = False
        self.calls = 0

    def __call__(self) -> float:
        if not self.armed:
            return 0.0
        self.calls += 1
        return 0.0 if self.calls == 1 else 100.0


def test_an_answer_that_came_in_time_is_taken_when_the_thread_reads_late() -> None:
    ours, theirs = socket.socketpair()
    try:
        late = Late()
        link = Link(LineChannel(ours), timeout_s=5.0, clock=late)
        late.armed = True
        theirs.sendall(_answer(1, frame=7))
        assert link.call("ping")["frame"] == 7
        assert link.is_open
    finally:
        ours.close()
        theirs.close()


def test_an_answer_that_never_came_still_times_out() -> None:
    ours, theirs = socket.socketpair()
    try:
        late = Late()
        link = Link(LineChannel(ours), timeout_s=5.0, clock=late)
        late.armed = True
        started = time.monotonic()
        with pytest.raises(EmulatorError, match="did not answer within 5 seconds"):
            link.call("ping")
        assert time.monotonic() - started < 1.0  # by its clock the wait was already up
        link = Link(LineChannel(ours), timeout_s=0.3)
        started = time.monotonic()
        with pytest.raises(EmulatorError, match=r"did not answer within 0\.3 seconds"):
            link.call("ping")
        assert 0.25 < time.monotonic() - started < 2.0
    finally:
        ours.close()
        theirs.close()


def test_an_answer_still_arriving_keeps_the_wait_going() -> None:
    """Bytes coming in for longer than the wait: the emulator is answering."""
    ours, theirs = socket.socketpair()
    line = _answer(1, data="x" * 400)
    pieces = [line[i : i + 50] for i in range(0, len(line), 50)]

    def trickle() -> None:
        for piece in pieces:
            time.sleep(0.15)
            theirs.sendall(piece)

    writer = threading.Thread(target=trickle)
    try:
        link = Link(LineChannel(ours), timeout_s=0.4)
        writer.start()
        started = time.monotonic()
        assert link.call("ping")["data"] == "x" * 400
        assert time.monotonic() - started > 0.4 * 2  # well past one wait
    finally:
        writer.join()
        ours.close()
        theirs.close()


def test_part_of_an_answer_waiting_when_the_thread_reads_late_starts_the_wait_again() -> None:
    """The thread got to read after its wait was up and found half an answer: the
    emulator is answering, so the rest is waited for."""
    ours, theirs = socket.socketpair()
    line = _answer(1, frame=9)
    rest = threading.Timer(0.3, lambda: theirs.sendall(line[10:]))
    try:
        late = Late()
        link = Link(LineChannel(ours), timeout_s=5.0, clock=late)
        late.armed = True
        theirs.sendall(line[:10])
        rest.start()
        assert link.call("ping")["frame"] == 9
    finally:
        rest.join()
        ours.close()
        theirs.close()


def test_a_part_answer_then_silence_times_out_and_counts_what_was_heard() -> None:
    ours, theirs = socket.socketpair()
    try:
        channel = LineChannel(ours)
        link = Link(channel, timeout_s=0.3)
        theirs.sendall(b'{"id": 1, "ok": tr')
        started = time.monotonic()
        with pytest.raises(EmulatorError, match="did not answer"):
            link.call("ping")
        assert 0.25 < time.monotonic() - started < 2.0
        assert channel.heard == len(b'{"id": 1, "ok": tr')
    finally:
        ours.close()
        theirs.close()


def test_taking_what_has_come_does_not_wait() -> None:
    ours, theirs = socket.socketpair()
    try:
        channel = LineChannel(ours)
        started = time.monotonic()
        assert channel.take_waiting() is None
        theirs.sendall(b"one\ntw")
        time.sleep(0.05)
        assert channel.take_waiting() == b"one"
        assert channel.take_waiting() is None
        theirs.sendall(b"o\n")
        time.sleep(0.05)
        assert channel.take_waiting() == b"two"
        assert time.monotonic() - started < 1.0
        assert channel.heard == 8
        theirs.close()
        time.sleep(0.05)
        with pytest.raises(EmulatorDisconnectedError):
            channel.take_waiting()
    finally:
        ours.close()
