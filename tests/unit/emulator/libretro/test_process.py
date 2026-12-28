"""T-1276: a core in a process of its own, which may die without taking the app along."""

from __future__ import annotations

import ctypes
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from retro_ai_lab.cli import main
from retro_ai_lab.core import (
    Button,
    Capabilities,
    ConfigurationError,
    EmulatorDisconnectedError,
    EmulatorError,
)
from retro_ai_lab.emulator.base import EmulatorAdapter
from retro_ai_lab.emulator.libretro import process
from retro_ai_lab.emulator.libretro.adapter import LibretroAdapter
from retro_ai_lab.emulator.libretro.process import CoreProcess
from retro_ai_lab.testing.contract import AdapterContract
from tests.unit.emulator.libretro import made_up_core as cores

ROOT = Path(__file__).resolve().parents[4]
RIGHT, A = Button("right", "Right"), Button("a", "A")


@pytest.fixture(autouse=True)
def _the_tests_can_be_found(monkeypatch: pytest.MonkeyPatch) -> None:
    """The other process loads the made-up core by its name."""
    monkeypatch.setenv("PYTHONPATH", str(ROOT))


def files(folder: Path) -> tuple[Path, Path]:
    library, game = folder / "made_up_libretro.so", folder / "Some Game.nes"
    library.write_bytes(b"code")
    game.write_bytes(b"the game")
    return library, game


Start = Callable[..., CoreProcess]


@pytest.fixture
def start(tmp_path: Path) -> Iterator[Start]:
    made: list[CoreProcess] = []

    def starts(load: Any = cores.made_up, **kw: Any) -> CoreProcess:
        made.append(CoreProcess(*files(tmp_path), folder=tmp_path / "own", load=load, **kw))
        return made[-1]

    yield starts
    for core in made:
        core.close()


def ended(core: CoreProcess) -> bool:
    return core._child.poll() is not None


# ---------------------------------------------------------------- as without a process


def test_it_plays_shows_and_goes_back_as_the_core_itself_does(start: Start) -> None:
    core = start()
    assert core._child.pid != os.getpid()
    assert (core.name, core.version, core.extensions) == ("Made up", "1.0", ("bin", "rom"))
    assert core.buttons == ("D-Pad Right", "A")
    assert len(core.memory()) == 64
    core.play(["D-Pad Right"], 4)
    assert tuple(core.memory()[:3]) == (4, 4, 0)
    width, height, pixels = core.screen()
    assert (width, height, len(pixels)) == (3, 2, 18) and pixels[15] == 4 * 255 // 31
    saved = core.save()
    core.play(["A"], 2)
    assert tuple(core.memory()[:3]) == (6, 4, 2)
    core.restore(saved)
    assert tuple(core.memory()[:3]) == (4, 4, 0)
    core.play([], 1)
    assert core.screen()[2] == pixels  # as strong a red as then


def asked_of(core: CoreProcess) -> list[str]:
    """What it is asked for from here on."""
    out: list[str] = []
    ask = core._ask

    def counting(what: str, *args: Any) -> Any:
        out.append(what)
        return ask(what, *args)

    core._ask = counting  # type: ignore[method-assign]
    return out


def test_what_did_not_change_is_not_sent_again(start: Start) -> None:
    core = start()
    asked = asked_of(core)
    core.play([], 1)
    for _ in range(3):
        core.memory()
        core.screen()
    assert asked == ["play", "screen"]  # the memory came with it
    core.restore(core.save())
    for _ in range(3):
        core.memory()
        core.screen()
    assert asked[2:] == ["save", "restore", "memory", "screen"]


def test_the_picture_comes_along_where_the_last_one_was_looked_at(start: Start) -> None:
    core = start()
    core.play([], 1)
    core.screen()
    asked = asked_of(core)
    core.play(["D-Pad Right"], 3)  # this one's comes along, and is not looked at
    assert asked == ["play"] and core._screen is not None
    core.play(["D-Pad Right"], 1)
    assert core._screen is None
    assert core.screen()[2][15] == 4 * 255 // 31
    core.play(["D-Pad Right"], 1)
    assert core.screen()[2][15] == 5 * 255 // 31
    assert asked == ["play", "play", "screen", "play"]


def test_two_games_run_at_once_from_one_core_file(start: Start) -> None:
    one, other = start(), start()
    one.play(["A"], 3)
    other.play([], 1)
    assert (one.memory()[2], other.memory()[2]) == (3, 0)


class TestContractInAProcessOfItsOwn(AdapterContract):
    """What every console of the app's does, this one does."""

    @pytest.fixture(autouse=True)
    def _folder(self, tmp_path: Path) -> Iterator[None]:
        self.folder, self.made = tmp_path, list[EmulatorAdapter]()
        yield
        for adapter in self.made:
            adapter.disconnect()

    def make_adapter(self, capabilities: Capabilities | None = None) -> EmulatorAdapter:
        self.made.append(console(self.folder))
        return self.made[-1]


def console(folder: Path, load: Any = cores.made_up) -> LibretroAdapter:
    return LibretroAdapter(*files(folder), folder=folder / "own", load=load, own_process=True)


def test_the_settings_reach_the_core(start: Start) -> None:
    assert start(cores.says_its_speed).memory()[10:14] == b"slow"  # the core's own
    assert start(cores.says_its_speed, settings={"speed": "fast"}).memory()[10:14] == b"fast"


# ---------------------------------------------------------------- what the core refuses


def test_a_file_that_is_not_there_is_told_as_without_a_process(tmp_path: Path) -> None:
    library, game = files(tmp_path)
    game.unlink()
    with pytest.raises(ConfigurationError, match=r"There is no file .*Some Game\.nes"):
        CoreProcess(library, game, folder=tmp_path, load=cores.made_up)


def test_a_file_that_is_no_core_is_told_as_without_a_process(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match=r"made_up_libretro\.so can't be loaded"):
        CoreProcess(*files(tmp_path), folder=tmp_path)


def test_after_a_refusal_it_plays_on(start: Start) -> None:
    core = start(cores.refuses_saves)
    with pytest.raises(EmulatorError, match="Made up can't save this game") as told:
        core.save()
    assert not isinstance(told.value, EmulatorDisconnectedError)
    with pytest.raises(ConfigurationError, match="no button 'Fire'"):
        core.play(["Fire"], 1)
    core.play([], 1)
    assert core.memory()[0] == 1


def test_an_error_nobody_thought_of_is_told_too(start: Start) -> None:
    with pytest.raises(EmulatorError, match=r"KeyError.*nobody thought of"):
        start(cores.breaks)


# ---------------------------------------------------------------- a core that dies


def test_a_core_that_crashes_ends_the_connection_and_not_the_app(tmp_path: Path) -> None:
    adapter = console(tmp_path, cores.crashes)
    adapter.connect()
    adapter.step(4, pressed=[RIGHT])
    child = adapter._running._child  # type: ignore[union-attr]
    with pytest.raises(EmulatorDisconnectedError, match=r"The emulator core stopped .*code 3"):
        adapter.step(4, pressed=[A])
    assert child.poll() == 3
    assert not adapter.is_connected
    with pytest.raises(EmulatorDisconnectedError):
        adapter.read_memory("ram", 0, 1)
    adapter.disconnect()
    adapter.connect()  # and it can be started again
    adapter.step(4, pressed=[RIGHT])
    adapter.disconnect()


def test_a_core_that_does_not_answer_is_stopped(start: Start) -> None:
    gone: list[bool] = []
    core = start(cores.hangs, patience=2, gone=lambda: gone.append(True))
    before = time.monotonic()
    with pytest.raises(EmulatorDisconnectedError, match=r"not answered for 2 seconds"):
        core.play(["A"], 1)
    assert time.monotonic() - before < 5
    assert ended(core) and gone == [True]
    with pytest.raises(EmulatorDisconnectedError):
        core.memory()
    assert gone == [True]


def test_a_core_that_never_loads_is_given_up(tmp_path: Path) -> None:
    before = time.monotonic()
    with pytest.raises(EmulatorDisconnectedError, match="not answered"):
        CoreProcess(*files(tmp_path), folder=tmp_path, load=cores.never_loads, patience=2)
    assert time.monotonic() - before < 20


def test_a_process_that_ends_before_it_calls_is_not_waited_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        process, "_command", lambda port: [sys.executable, "-c", "raise SystemExit(7)"]
    )
    before = time.monotonic()
    with pytest.raises(EmulatorDisconnectedError, match=r"stopped by itself \(code 7\)"):
        CoreProcess(*files(tmp_path), folder=tmp_path, patience=60)
    assert time.monotonic() - before < 30


def test_the_app_s_patience() -> None:
    assert process.PATIENCE == 10


def test_a_link_that_is_checked_while_nothing_is_played(tmp_path: Path) -> None:
    adapter = console(tmp_path)
    adapter.connect()
    assert adapter.check_link()
    adapter._running._child.kill()  # type: ignore[union-attr]
    adapter._running._child.wait(10)  # type: ignore[union-attr]
    assert not adapter.check_link()


# ---------------------------------------------------------------- the end of it


def test_closing_ends_the_process(start: Start) -> None:
    core = start()
    core.close()
    assert core._child.poll() == 0  # it went by itself
    core.close()
    with pytest.raises(EmulatorError):
        core.play([], 1)


def test_a_core_that_hangs_when_it_is_closed_is_stopped(
    start: Start, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(process, "GOES_BY_ITSELF", 0.3)
    core = start(cores.hangs)
    core._send(("play", (["A"], 1, False)))  # it is at this when it is told to go
    core.close()
    assert ended(core)


def test_it_goes_when_the_app_is_gone(tmp_path: Path) -> None:
    library, game = files(tmp_path)
    app = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, sys; from pathlib import Path\n"
            "from retro_ai_lab.emulator.libretro.process import CoreProcess\n"
            "from tests.unit.emulator.libretro.made_up_core import made_up\n"
            "library, game, own = map(Path, sys.argv[1:])\n"
            "core = CoreProcess(library, game, folder=own, load=made_up)\n"
            "print(core._child.pid, flush=True)\n"
            "os._exit(1)\n",
            *map(str, (library, game, tmp_path)),
        ],
        env=dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "src")])),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    pid = int(app.stdout)
    until = time.monotonic() + 20
    while there_is(pid):
        assert time.monotonic() < until
        time.sleep(0.05)


def there_is(pid: int) -> bool:
    if sys.platform == "win32":
        told = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True, check=False
        )
        return str(pid) in told.stdout
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except OSError:
        return False
    return state != "Z"  # ended, and nobody has asked after it yet


# ---------------------------------------------------------------- nobody else


def test_who_does_not_know_the_word_is_not_let_in(
    start: Start, monkeypatch: pytest.MonkeyPatch
) -> None:
    heard: list[bytes] = []
    popen = subprocess.Popen

    def meddling(command: list[str], **kw: Any) -> Any:
        """Somebody else calls before the core's process does."""
        port = int(command[-1])
        assert kw["env"][process.WORD] not in " ".join(command)  # others can read that

        def call() -> None:
            with socket.create_connection(("127.0.0.1", port), 10) as other:
                other.sendall(b"0" * 64)
                heard.append(other.recv(100))

        caller = threading.Thread(target=call)
        caller.start()
        time.sleep(0.2)
        return popen(command, **kw)

    monkeypatch.setattr(process.subprocess, "Popen", meddling)
    core = start()
    core.play([], 1)
    assert core.memory()[0] == 1
    assert heard == [b""]  # hung up on


def test_it_listens_on_this_computer_alone(start: Start, monkeypatch: pytest.MonkeyPatch) -> None:
    at: list[tuple[str, int]] = []
    create = socket.create_server

    def looking(address: tuple[str, int]) -> socket.socket:
        at.append(address)
        return create(address)

    monkeypatch.setattr(process.socket, "create_server", looking)
    start()
    assert at == [("127.0.0.1", 0)]


def test_the_word_is_a_new_one_each_time() -> None:
    words = {process._new_word() for _ in range(5)}
    assert len(words) == 5 and {len(w) for w in words} == {64}


# ---------------------------------------------------------------- the command line


def test_the_packaged_app_starts_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    assert process._command(5000) == [
        sys.executable, "-m", "retro_ai_lab", process.PLAY_CORE, "5000",
    ]  # fmt: skip
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert process._command(5000) == [sys.executable, process.PLAY_CORE, "5000"]


def test_no_second_starting_window(start: Start, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    popen = subprocess.Popen

    def looking(command: list[str], **kw: Any) -> Any:
        seen.update(kw)
        return popen(command, **kw)

    monkeypatch.setattr(process.subprocess, "Popen", looking)
    start()
    assert seen["env"]["PYINSTALLER_SUPPRESS_SPLASH_SCREEN"] == "1"
    assert seen["creationflags"] == getattr(subprocess, "CREATE_NO_WINDOW", 0)


def test_the_app_can_be_asked_whether_it_can(monkeypatch: pytest.MonkeyPatch) -> None:
    assert main([process.CHECK_CORE]) == 0

    def cannot(*a: Any, **kw: Any) -> None:
        raise OSError("not here")

    monkeypatch.setattr(process.subprocess, "Popen", cannot)
    assert main([process.CHECK_CORE]) == 1


def test_the_packaged_app_s_own_loader_is_not_sent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The packaged app puts a class of its own in the place of ``ctypes.CDLL``, one that
    can't be found by its name."""

    class PackagedCDLL(ctypes.CDLL):
        pass

    monkeypatch.setattr(ctypes, "CDLL", PackagedCDLL)
    with pytest.raises(ConfigurationError, match=r"made_up_libretro\.so can't be loaded"):
        CoreProcess(*files(tmp_path), folder=tmp_path, load=PackagedCDLL)


def test_the_options_are_not_shown(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--help"]) == 0
    assert "core" not in capsys.readouterr().out


def test_a_process_nobody_waits_for_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    monkeypatch.setenv(process.WORD, "x" * 64)
    assert main([process.PLAY_CORE, str(port)]) == 1
