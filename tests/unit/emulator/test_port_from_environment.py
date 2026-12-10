"""T-1142: the emulator scripts read their port from the environment, as the guides say.

`docs/BIZHAWK.md` and `docs/MGBA.md` tell a person to set `RETRO_AI_LAB_PORT` before
starting the emulator to use another port, and Boss's PC does so to run several games
side by side. Both scripts read only a Lua global of that name, which nothing sets in
a real emulator, so every one of them listened on 43110. Now they read the
environment too: the global where one is set (the test hosts), else the variable,
else 43110.
"""

from __future__ import annotations

import socket
from pathlib import Path

import pytest
from lupa import lua54

from retro_ai_lab.emulator.bizhawk import BizHawkAdapter
from tests.unit.emulator.bizhawk.lua_host import LuaScriptHost
from tests.unit.emulator.mgba.lua_host import MgbaScriptHost

SRC = Path(__file__).resolve().parents[3] / "src/retro_ai_lab/emulator"
SCRIPTS = (SRC / "bizhawk/retro_ai_lab.lua", SRC / "mgba/retro_ai_lab.lua")
HOSTS = (LuaScriptHost, MgbaScriptHost)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.mark.parametrize("host_type", HOSTS, ids=["bizhawk", "mgba"])
def test_with_no_global_the_script_listens_where_the_environment_says(
    host_type: type[LuaScriptHost] | type[MgbaScriptHost], monkeypatch: pytest.MonkeyPatch
) -> None:
    port = free_port()
    monkeypatch.setenv("RETRO_AI_LAB_PORT", str(port))
    with host_type(port=None) as host:
        assert host.port == port
        adapter = BizHawkAdapter(port=port, call_timeout_s=5.0)
        adapter.connect(timeout_s=5.0)
        assert adapter.is_connected
        adapter.disconnect()


@pytest.mark.parametrize("host_type", HOSTS, ids=["bizhawk", "mgba"])
def test_a_global_set_wins_over_the_environment(
    host_type: type[LuaScriptHost] | type[MgbaScriptHost], monkeypatch: pytest.MonkeyPatch
) -> None:
    named, wanted = free_port(), free_port()
    monkeypatch.setenv("RETRO_AI_LAB_PORT", str(named))
    with host_type(port=wanted) as host:
        assert host.port == wanted


def port_line(script: Path) -> str:
    """The script's lines up to and including where it settles its port."""
    lines = script.read_text().splitlines()
    end = next(i for i, line in enumerate(lines) if line.startswith("local PORT ="))
    start = next(i for i, line in enumerate(lines) if line.startswith("local HOST ="))
    return "\n".join(lines[start : end + 1]) + "\nreturn PORT"


@pytest.mark.parametrize("script", SCRIPTS, ids=["bizhawk", "mgba"])
@pytest.mark.parametrize(
    ("value", "port"), [("43111", 43111), ("not a port", 43110), ("", 43110), (None, 43110)]
)
def test_the_port_is_the_environments_number_or_the_default(
    script: Path, value: str | None, port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    if value is None:
        monkeypatch.delenv("RETRO_AI_LAB_PORT", raising=False)
    else:
        monkeypatch.setenv("RETRO_AI_LAB_PORT", value)
    runtime = lua54.LuaRuntime(unpack_returned_tuples=False)
    assert runtime.execute(port_line(script)) == port


@pytest.mark.parametrize("script", SCRIPTS, ids=["bizhawk", "mgba"])
def test_without_an_os_library_the_default_port_stands(
    script: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RETRO_AI_LAB_PORT", "43111")
    runtime = lua54.LuaRuntime(unpack_returned_tuples=False)
    runtime.execute("os = nil")
    assert runtime.execute(port_line(script)) == 43110
