"""Protocol-level checks through fastmcp Client.

The checks run in memory and over a stdio subprocess.
"""

import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import fastmcp
import pytest
from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from mcp.types import CallToolResult, TextContent

from pixelforge_mcp import config as config_module
from pixelforge_mcp import server as server_module
from pixelforge_mcp.config import VERSION, Config
from pixelforge_mcp.icons import WEBSITE_URL
from pixelforge_mcp.server import mcp
from pixelforge_mcp.utils import history as history_module
from pixelforge_mcp.utils.api_client import GenerationResult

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


EXPECTED_TOOLS = 22
LATEST_PROTOCOL = "2026-07-28"
LEGACY_PROTOCOL = "2025-11-25"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "protocol"), [("auto", LATEST_PROTOCOL), ("legacy", LEGACY_PROTOCOL)]
)
async def test_handshake_and_tool_list(mode: str, protocol: str) -> None:
    """Both protocol eras negotiate and advertise every tool with an object schema."""
    async with Client(mcp, mode=mode) as client:
        assert client.protocol_version == protocol
        assert client.server_info is not None
        assert client.server_info.name == "pixelforge-mcp"
        assert client.server_info.version == VERSION
        tools = await client.list_tools()
    names = [tool.name for tool in tools]
    assert len(names) == EXPECTED_TOOLS
    assert len(set(names)) == EXPECTED_TOOLS
    for tool in tools:
        assert tool.input_schema["type"] == "object", tool.name
        assert isinstance(tool.input_schema.get("properties", {}), dict), tool.name


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["auto", "legacy"])
@pytest.mark.parametrize(
    ("tool", "arguments", "field"),
    [
        ("estimate_cost", {"operation": "generate", "number_of_images": "abc"}, None),
        ("generate_image", {}, "prompt"),
    ],
    ids=["wrong-type", "missing-required"],
)
async def test_argument_validation_is_error(
    mode: str, tool: str, arguments: dict[str, Any], field: str | None
) -> None:
    """FastMCP rejects bad arguments before the handler, as a plain-text error."""
    async with Client(mcp, mode=mode) as client:
        result = await client.call_tool(tool, arguments, raise_on_error=False)
    assert result.is_error is True
    assert result.structured_content is None
    assert isinstance(result.content[0], TextContent)
    assert (field or "number_of_images") in result.content[0].text


@pytest.mark.asyncio
async def test_stdio_smoke(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """The real server starts over stdio with no credentials and answers calls.

    The child runs in tmp_path, so config lookups and outputs stay out of
    the repository. It must not print the FastMCP banner, which would also
    run FastMCP's PyPI update check; the update check is turned off in the
    child as well, so a regression cannot reach the network. A non-JSON line
    on stdout is logged by the stdio client as a parse failure, so a stray
    print at import or startup fails the test.
    """
    stderr_log = tmp_path / "stderr.log"
    transport = StdioTransport(
        command=sys.executable,
        args=["-m", "pixelforge_mcp.server"],
        env=_child_env(),
        cwd=str(tmp_path),
        keep_alive=False,
        log_file=stderr_log,
    )
    with caplog.at_level(logging.WARNING, logger="mcp.client.stdio"):
        async with Client(transport) as client:
            assert client.protocol_version == LATEST_PROTOCOL
            assert client.server_info is not None
            assert client.server_info.name == "pixelforge-mcp"
            assert client.server_info.version == VERSION
            tools = await client.list_tools()
            assert len(tools) == EXPECTED_TOOLS
            result = await client.call_tool(
                "estimate_cost", {"operation": "generate"}, raise_on_error=False
            )
            assert result.is_error is False
            assert result.structured_content is not None
            assert result.structured_content["success"] is True

    assert not [r for r in caplog.records if "Failed to parse" in r.getMessage()]
    assert _server_children() == []
    assert sorted(p.name for p in tmp_path.iterdir()) == ["stderr.log"]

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


def _server_children() -> list[str]:
    """Live child processes of this test run that are PixelForge servers."""
    pgrep = shutil.which("pgrep")
    if pgrep is None:
        return []
    found = subprocess.run(
        [pgrep, "-P", str(os.getpid()), "-f", "pixelforge_mcp.server"],
        capture_output=True,
        text=True,
        check=False,
    )
    return found.stdout.split()


# ------------------------------------------------------------------
# Tool failures: isError=true with the {success, message} payload
# ------------------------------------------------------------------

MODES = ["auto", "legacy"]


@pytest.fixture
def output_config(isolated_config: Config, tmp_path: Path) -> Config:
    """Isolated config whose output directory is tmp_path."""
    isolated_config.storage.output_dir = tmp_path
    return isolated_config


@pytest.fixture
def fake_client(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """API client stand-in returned by get_api_client; no network calls."""
    client = Mock()
    monkeypatch.setattr(server_module, "get_api_client", lambda: client)
    monkeypatch.setattr(history_module, "get_history", lambda: Mock())
    return client


def _failed(result: CallToolResult) -> dict[str, Any]:
    """Assert an isError result carrying the failure payload in both blocks."""
    assert result.is_error is True
    payload = result.structured_content
    assert payload is not None
    assert payload["success"] is False
    assert isinstance(payload["message"], str) and payload["message"]
    assert "errors.pydantic.dev" not in payload["message"]
    assert isinstance(result.content[0], TextContent)
    assert json.loads(result.content[0].text) == payload
    return payload


def _quota_failure() -> GenerationResult:
    return GenerationResult(success=False, output="", error="quota")


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_invalid_enum_is_error(mode: str, isolated_config: Config) -> None:
    """A rejected value returns a short "Invalid input" message."""
    async with Client(mcp, mode=mode) as client:
        result = await client.call_tool(
            "estimate_cost", {"operation": "bogus"}, raise_on_error=False
        )
    payload = _failed(result)
    assert payload["message"].startswith("Invalid input: operation: ")
    assert "Value error," not in payload["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_missing_image_is_error(mode: str, isolated_config: Config) -> None:
    """A missing input file fails validation before any API call."""
    async with Client(mcp, mode=mode) as client:
        result = await client.call_tool(
            "analyze_image", {"image_path": "/missing.png"}, raise_on_error=False
        )
    payload = _failed(result)
    assert (
        payload["message"] == "Invalid input: image_path: Image not found: /missing.png"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_api_failures_are_errors(
    mode: str, output_config: Config, fake_client: Mock, tmp_path: Path
) -> None:
    """A failed client result reaches the caller verbatim with isError=true."""
    image = tmp_path / "in.png"
    image.touch()
    video = tmp_path / "in.mp4"
    video.touch()
    for method in ("generate", "generate_video", "edit_video", "evaluate_image"):
        setattr(fake_client, method, AsyncMock(return_value=_quota_failure()))

    calls: list[tuple[str, dict[str, Any]]] = [
        ("generate_image", {"prompt": "a red bicycle"}),
        ("generate_video", {"prompt": "a red bicycle"}),
        ("edit_video", {"video_path": str(video), "prompt": "make it blue"}),
        (
            "evaluate_image",
            {
                "image_paths": [str(image)],
                "questions": {"red": {"type": "noul", "instructions": "Is it red?"}},
            },
        ),
    ]
    async with Client(mcp, mode=mode) as client:
        for name, args in calls:
            result = await client.call_tool(name, args, raise_on_error=False)
            payload = _failed(result)
            if name == "generate_image":
                assert payload["message"] == "All image generations failed"
                assert payload["errors"] == ["quota"]
            else:
                assert payload["message"] == "quota", name


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_unknown_generation_id_is_error(
    mode: str, output_config: Config, fake_client: Mock
) -> None:
    """An unknown history ID is reported as an error result."""
    history = Mock()
    history.get_entry.return_value = None
    with patch.object(history_module, "get_history", return_value=history):
        async with Client(mcp, mode=mode) as client:
            result = await client.call_tool(
                "get_generation_details",
                {"generation_id": "nope"},
                raise_on_error=False,
            )
    payload = _failed(result)
    assert payload["message"] == "Generation 'nope' not found"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_batch_all_failed_is_error(
    mode: str, output_config: Config, fake_client: Mock
) -> None:
    """A batch with no image is an error; per-prompt results are kept."""
    fake_client.generate = AsyncMock(return_value=_quota_failure())
    async with Client(mcp, mode=mode) as client:
        result = await client.call_tool(
            "batch_generate", {"prompts": ["a", "b"]}, raise_on_error=False
        )
    payload = _failed(result)
    assert payload["message"] == "0/2 images generated: quota"
    assert payload["failed"] == 2
    assert [r["error"] for r in payload["results"]] == ["quota", "quota"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_batch_partial_success_is_not_error(
    mode: str, output_config: Config, fake_client: Mock
) -> None:
    """Two of three images is a partial success, reported with isError=false."""

    async def generate(**kwargs: Any) -> GenerationResult:
        if kwargs["prompt"] == "fails":
            return _quota_failure()
        return GenerationResult(success=True, output="ok")

    fake_client.generate = AsyncMock(side_effect=generate)
    async with Client(mcp, mode=mode) as client:
        result = await client.call_tool(
            "batch_generate",
            {"prompts": ["one", "fails", "three"]},
            raise_on_error=False,
        )
    assert result.is_error is False
    assert result.structured_content is not None
    assert result.structured_content["success"] is True
    assert result.structured_content["message"] == "2/3 images generated"
    assert result.structured_content["failed"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_generate_image_partial_failure_is_not_error(
    mode: str, output_config: Config, fake_client: Mock
) -> None:
    """generate_image with some images saved keeps isError=false."""
    outcomes = iter([True, False])

    async def generate(**kwargs: Any) -> GenerationResult:
        if next(outcomes):
            Path(kwargs["output_path"]).write_bytes(b"png")
            return GenerationResult(success=True, output="ok")
        return _quota_failure()

    fake_client.generate = AsyncMock(side_effect=generate)
    async with Client(mcp, mode=mode) as client:
        result = await client.call_tool(
            "generate_image",
            {"prompt": "a red bicycle", "number_of_images": 2},
            raise_on_error=False,
        )
    assert result.is_error is False
    payload = result.structured_content
    assert payload is not None
    assert payload["success"] is True
    assert payload["partial_failure"] is True
    assert payload["errors"] == ["quota"]
    assert len(payload["images"]) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_batch_without_credentials_carries_setup_hint(
    mode: str, output_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing credentials are an error result that still names the fix."""
    monkeypatch.setattr(server_module, "_client", None)
    async with Client(mcp, mode=mode) as client:
        result = await client.call_tool(
            "batch_generate", {"prompts": ["a red bicycle"]}, raise_on_error=False
        )
    payload = _failed(result)
    assert "No credentials found" in payload["message"]
    assert "GOOGLE_API_KEY" in payload["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_success_is_not_error(mode: str, isolated_config: Config) -> None:
    """Successful calls keep isError=false."""
    async with Client(mcp, mode=mode) as client:
        result = await client.call_tool(
            "estimate_cost", {"operation": "generate"}, raise_on_error=False
        )
    assert result.is_error is False
    assert result.structured_content is not None
    assert result.structured_content["success"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_unexpected_exception_is_masked(mode: str) -> None:
    """An exception that escapes a handler reaches the client without detail."""
    name = "raise_for_masking_test"

    def raise_for_masking_test() -> None:
        raise RuntimeError("internal detail /secret/path")

    mcp.tool(name=name)(raise_for_masking_test)
    try:
        async with Client(mcp, mode=mode) as client:
            result = await client.call_tool(name, {}, raise_on_error=False)
    finally:
        mcp.local_provider.remove_tool(name)
    assert result.is_error is True
    assert isinstance(result.content[0], TextContent)
    assert result.content[0].text == f"Error calling tool {name!r}"
