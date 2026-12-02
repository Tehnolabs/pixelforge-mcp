"""Protocol-level checks through fastmcp Client.

The checks run in memory and over a stdio subprocess.
"""

import os
import subprocess
import sys
from pathlib import Path

import fastmcp
import pytest
from fastmcp import Client
from fastmcp.client.transports import StdioTransport

from pixelforge_mcp import config as config_module
from pixelforge_mcp.config import VERSION, Config
from pixelforge_mcp.icons import WEBSITE_URL
from pixelforge_mcp.server import mcp

CREDENTIAL_VARS = (
    "GOOGLE_API_KEY",
    "GOOGLE_GENERATIVE_AI_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_CLOUD_PROJECT",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "GOOGLE_CLOUD_LOCATION",
    "GOOGLE_GENAI_USE_VERTEXAI",
    "GOOGLE_GENAI_USE_ENTERPRISE",
)


@pytest.fixture
def isolated_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Config:
    """Serve a config built from an empty tmp_path, not the working directory.

    The cached global is restored after the test, so nothing leaks into
    later tests.
    """
    for name in CREDENTIAL_VARS:
        monkeypatch.delenv(name, raising=False)
    isolated = Config.load(tmp_path / "config.yaml")
    monkeypatch.setattr(config_module, "_config", isolated)
    return isolated


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["auto", "legacy"])
async def test_server_info_reports_package_version(mode: str) -> None:
    """serverInfo carries PixelForge's version and website, not FastMCP's."""
    async with Client(mcp, mode=mode) as client:
        info = client.server_info
        assert info is not None
        assert info.name == "pixelforge-mcp"
        assert info.version == VERSION
        assert info.website_url == WEBSITE_URL


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["auto", "legacy"])
async def test_get_server_info_matches_server_info(
    mode: str, isolated_config: Config
) -> None:
    """The get_server_info tool reports the same version as the handshake."""
    async with Client(mcp, mode=mode) as client:
        result = await client.call_tool("get_server_info", {})
        assert result.structured_content is not None
        assert result.structured_content["server"]["version"] == VERSION
        assert client.server_info is not None
        assert client.server_info.version == VERSION


@pytest.mark.asyncio
async def test_stdio_launch_prints_no_banner(tmp_path: Path) -> None:
    """A stdio launch completes the handshake without the FastMCP banner.

    The banner also triggers FastMCP's PyPI update check, so its absence
    means startup makes no request to pypi.org. The update check is turned
    off in the child as well, so a regression cannot reach the network.
    """
    env = _child_env()
    stderr_log = tmp_path / "stderr.log"
    transport = StdioTransport(
        command=sys.executable,
        args=["-m", "pixelforge_mcp.server"],
        env=env,
        cwd=str(tmp_path),
        keep_alive=False,
        log_file=stderr_log,
    )
    async with Client(transport) as client:
        assert client.server_info is not None
        assert client.server_info.version == VERSION
        tools = await client.list_tools()
        assert any(tool.name == "get_server_info" for tool in tools)

    stderr = stderr_log.read_text()
    assert f"Starting pixelforge-mcp v{VERSION}" in stderr
    banner_title = f"FastMCP {fastmcp.__version__}"
    for marker in (banner_title, "Update available", "pip install --upgrade fastmcp"):
        assert marker not in stderr


def test_stdio_launch_writes_nothing_to_stdout(tmp_path: Path) -> None:
    """Stdout carries only protocol messages, so startup writes nothing there.

    With stdin closed the server starts, sees end of input and exits before
    any handshake, so any byte on stdout came from startup code.
    """
    result = subprocess.run(
        [sys.executable, "-m", "pixelforge_mcp.server"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        env=_child_env(),
        cwd=tmp_path,
        timeout=60,
        check=False,
    )
    assert result.stdout == b""
    assert f"Starting pixelforge-mcp v{VERSION}".encode() in result.stderr


def _child_env() -> dict[str, str]:
    """Environment for a server subprocess: no credentials, no update check."""
    env = {
        name: value
        for name, value in os.environ.items()
        if name not in CREDENTIAL_VARS and not name.startswith("FASTMCP_")
    }
    env["FASTMCP_CHECK_FOR_UPDATES"] = "off"
    return env
