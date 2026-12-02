"""Protocol-level checks through an in-memory fastmcp Client."""

from pathlib import Path

import pytest
from fastmcp import Client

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
