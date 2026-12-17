"""Protocol-level checks through fastmcp Client.

The checks run in memory and over a stdio subprocess.
"""

import asyncio
import base64
import io
import json
import logging
import os
import shutil
import struct
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import fastmcp
import jsonschema
import pytest
from fastmcp import Client, FastMCP
from fastmcp.client.transports import StdioTransport
from mcp.server.session import ServerSession
from mcp.shared.exceptions import MCPError
from mcp.types import CallToolResult, ResourceLink, TextContent
from PIL import Image

from pixelforge_mcp import config as config_module
from pixelforge_mcp import server as server_module
from pixelforge_mcp.catalog import TOOL_CATALOG, file_tools
from pixelforge_mcp.config import RESOURCE_LINKS_ENV, VERSION, Config
from pixelforge_mcp.icons import WEBSITE_URL
from pixelforge_mcp.server import mcp
from pixelforge_mcp.timeouts import (
    RETRY_ATTEMPTS,
    VIDEO_RETRY_ATTEMPTS,
    TimeoutSettings,
    worst_case_seconds,
)
from pixelforge_mcp.utils import history as history_module
from pixelforge_mcp.utils import transforms as transforms_module
from pixelforge_mcp.utils.api_client import GenerationResult, ImagenAPIClient
from pixelforge_mcp.utils.history import GenerationHistory
from pixelforge_mcp.utils.validation import (
    ADVANCED_EDIT_MODES,
    ANALYSIS_MODELS,
    ASPECT_RATIOS,
    COST_OPERATIONS,
    COST_TABLE,
    DECISION_MODELS,
    DEFAULT_MODEL,
    DIRECT_UPSCALE_SIZES,
    FLIP_DIRECTIONS,
    IMAGE_BACKGROUND_MODES,
    IMAGE_GROUNDING_MODES,
    IMAGE_MODELS,
    IMAGE_SIZES,
    LAYER_IMAGE_SIZES,
    MASK_MODES,
    MAX_BATCH_PROMPTS,
    MAX_COMPARE_IMAGES,
    MAX_COST_ESTIMATE_IMAGES,
    MAX_DECISION_QUESTIONS,
    MAX_DECOMPOSE_LAYERS,
    MAX_EVALUATE_IMAGES,
    MAX_HISTORY_PAGE,
    MAX_IMAGES_PER_CALL,
    MAX_REFERENCE_IMAGES,
    MAX_SEGMENT_OBJECTS,
    MAX_TEMPERATURE,
    MAX_THINKING_BUDGET,
    MAX_VIDEO_EXTEND_SECONDS,
    MAX_VIDEO_REFERENCE_IMAGES,
    MAX_VIDEO_SECONDS,
    MIN_COMPARE_IMAGES,
    MIN_DECOMPOSE_LAYERS,
    MIN_VIDEO_SECONDS,
    OUTPUT_FORMATS,
    PERSON_GENERATION_OPTIONS,
    PROMPT_STYLES,
    QUALITY_PRESETS,
    SAFETY_SETTINGS,
    SEGMENT_PLACEMENTS,
    SVG_IMAGE_SIZES,
    THINKING_LEVELS,
    TRANSFORM_OPERATIONS,
    UPSCALE_FACTORS,
    VIDEO_ASPECT_RATIOS,
    VIDEO_EDIT_TASKS,
    VIDEO_MODELS,
    VIDEO_RESOLUTIONS,
    WATERMARK_POSITIONS,
)
from tests.unit.images import write_image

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


EXPECTED_TOOLS = 25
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


# tools/list is fetched on every session. Before tool icons were cut to one
# 32x32 PNG it was about 675 KB, 589 KB of it repeated server icons.
TOOLS_LIST_BUDGET = 200_000
TOOL_ICON_BUDGET = 3_000


def _decoded_png_size(icon: Any) -> tuple[int, int]:
    """Decode a PNG data URI and return the IHDR width and height."""
    prefix = "data:image/png;base64,"
    assert icon.src.startswith(prefix), icon.src[:40]
    raw = base64.b64decode(icon.src[len(prefix) :], validate=True)
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")
    assert raw[12:16] == b"IHDR"
    width, height = struct.unpack(">II", raw[16:24])
    return width, height


def _assert_png_matches_declared_size(icon: Any) -> None:
    assert icon.sizes is not None and len(icon.sizes) == 1
    width, height = _decoded_png_size(icon)
    assert icon.sizes[0] == f"{width}x{height}"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["auto", "legacy"])
async def test_server_icons_are_data_uris_with_declared_sizes(mode: str) -> None:
    """serverInfo.icons: PNG 64x64, PNG 128x128, then SVG, all as data URIs."""
    async with Client(mcp, mode=mode) as client:
        assert client.server_info is not None
        icons = client.server_info.icons
    assert icons is not None
    assert [icon.mime_type for icon in icons] == [
        "image/png",
        "image/png",
        "image/svg+xml",
    ]
    assert [icon.sizes for icon in icons] == [["64x64"], ["128x128"], ["any"]]
    for icon in icons[:2]:
        _assert_png_matches_declared_size(icon)
    assert icons[2].src.startswith("data:image/svg+xml;base64,")


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["auto", "legacy"])
async def test_tool_icons_are_one_small_png(mode: str) -> None:
    """Every tool carries one 32x32 PNG data URI and no SVG."""
    async with Client(mcp, mode=mode) as client:
        tools = await client.list_tools()
    assert len(tools) == EXPECTED_TOOLS
    for tool in tools:
        assert tool.icons is not None and len(tool.icons) == 1, tool.name
        icon = tool.icons[0]
        assert icon.mime_type == "image/png", tool.name
        assert icon.sizes == ["32x32"], tool.name
        _assert_png_matches_declared_size(icon)
        dumped = [i.model_dump(mode="json", by_alias=True) for i in tool.icons]
        assert len(json.dumps(dumped)) < TOOL_ICON_BUDGET, tool.name


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["auto", "legacy"])
async def test_tools_list_stays_within_payload_budget(mode: str) -> None:
    """The serialized tools/list stays under its budget."""
    async with Client(mcp, mode=mode) as client:
        tools = await client.list_tools()
    size = sum(
        len(json.dumps(t.model_dump(mode="json", by_alias=True, exclude_none=True)))
        for t in tools
    )
    assert size < TOOLS_LIST_BUDGET


@pytest.mark.asyncio
async def test_tools_list_carries_cache_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    """On 2026-07-28, tools/list may be cached privately for an hour.

    Listing tools needs no credentials and never creates the API client.
    """
    for name in CREDENTIAL_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(server_module, "_client", None)
    async with Client(mcp) as client:
        assert client.protocol_version == LATEST_PROTOCOL
        result = await client.list_tools_mcp()
    assert server_module.CACHE_TTL_SEC == 3600
    assert result.ttl_ms == 3_600_000
    assert result.cache_scope == "private"
    assert len(result.tools) == EXPECTED_TOOLS
    assert server_module._client is None


@pytest.mark.asyncio
async def test_server_discover_carries_cache_hint() -> None:
    """server/discover gets the same hint as tools/list."""
    async with Client(mcp) as client:
        raw = await client.session.send_discover(LATEST_PROTOCOL)
    assert raw["ttlMs"] == 3_600_000
    assert raw["cacheScope"] == "private"


async def _raw_tools_list(
    client: Client[Any], monkeypatch: pytest.MonkeyPatch
) -> tuple[Any, dict[str, Any]]:
    """List tools and also return the raw result as the server sent it.

    The client session drops fields from later protocol revisions before it
    parses the result, so the parsed model alone cannot show what was sent.
    """
    dispatcher = client.session._dispatcher
    original = dispatcher.send_raw_request
    seen: dict[str, dict[str, Any]] = {}

    async def spy(method: str, params: Any, opts: Any = None) -> dict[str, Any]:
        raw: dict[str, Any] = await original(method, params, opts)
        seen[method] = dict(raw)
        return raw

    monkeypatch.setattr(dispatcher, "send_raw_request", spy)
    parsed = await client.list_tools_mcp()
    monkeypatch.undo()
    return parsed, seen["tools/list"]


@pytest.mark.asyncio
async def test_legacy_tools_list_is_unchanged_by_cache_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 2025-11-25 connection gets no hint on the wire and the same tools."""
    async with Client(mcp) as client:
        modern, modern_raw = await _raw_tools_list(client, monkeypatch)
    async with Client(mcp, mode="legacy") as client:
        assert client.protocol_version == LEGACY_PROTOCOL
        legacy, legacy_raw = await _raw_tools_list(client, monkeypatch)
    # The spy sees the hint where it is sent, so its absence below is real.
    assert modern_raw["ttlMs"] == 3_600_000
    assert modern_raw["cacheScope"] == "private"
    assert "ttlMs" not in legacy_raw
    assert "cacheScope" not in legacy_raw
    assert legacy.ttl_ms == 0
    assert [t.name for t in legacy.tools] == [t.name for t in modern.tools]


# (read_only, destructive, idempotent, open_world) per tool. None means the
# hint is not set and the spec default applies. Tools whose output_filename can
# replace an existing file stay destructive until overwriting becomes opt-in.
LOCAL_READ = (True, None, None, False)
REMOTE_READ = (True, None, None, True)
BILLED_WRITE = (False, False, False, True)
BILLED_OVERWRITE = (False, True, False, True)
LOCAL_OVERWRITE = (False, True, False, False)

EXPECTED_ANNOTATIONS: dict[str, tuple[bool | None, ...]] = {
    "estimate_cost": LOCAL_READ,
    "list_templates": LOCAL_READ,
    "apply_template": LOCAL_READ,
    "list_history": LOCAL_READ,
    "get_generation_details": LOCAL_READ,
    "list_available_models": LOCAL_READ,
    "get_server_info": LOCAL_READ,
    "analyze_image": REMOTE_READ,
    "extract_text": REMOTE_READ,
    "detect_objects": REMOTE_READ,
    "compare_images": REMOTE_READ,
    "evaluate_image": REMOTE_READ,
    "optimize_prompt": REMOTE_READ,
    "batch_generate": BILLED_WRITE,
    "generate_image": BILLED_OVERWRITE,
    "edit_image": BILLED_OVERWRITE,
    "remove_background": BILLED_OVERWRITE,
    "upscale_image": BILLED_OVERWRITE,
    "advanced_edit": BILLED_OVERWRITE,
    "generate_svg": BILLED_OVERWRITE,
    "decompose_layers": BILLED_OVERWRITE,
    "segment_objects": BILLED_OVERWRITE,
    "generate_video": BILLED_OVERWRITE,
    "edit_video": BILLED_OVERWRITE,
    "transform_image": LOCAL_OVERWRITE,
}

EXPECTED_GROUPS = {
    "generate_image": "generation",
    "edit_image": "generation",
    "remove_background": "generation",
    "transform_image": "generation",
    "upscale_image": "generation",
    "advanced_edit": "generation",
    "generate_svg": "generation",
    "decompose_layers": "generation",
    "segment_objects": "generation",
    "batch_generate": "generation",
    "generate_video": "video",
    "edit_video": "video",
    "analyze_image": "analysis",
    "extract_text": "analysis",
    "detect_objects": "analysis",
    "compare_images": "analysis",
    "evaluate_image": "analysis",
    "optimize_prompt": "utility",
    "list_templates": "utility",
    "apply_template": "utility",
    "estimate_cost": "utility",
    "list_available_models": "utility",
    "get_server_info": "utility",
    "list_history": "history",
    "get_generation_details": "history",
}

# Tools that call Google and are billed per call.
BILLED_TOOLS = {
    "generate_image",
    "edit_image",
    "remove_background",
    "upscale_image",
    "advanced_edit",
    "generate_svg",
    "decompose_layers",
    "segment_objects",
    "batch_generate",
    "generate_video",
    "edit_video",
    "analyze_image",
    "extract_text",
    "detect_objects",
    "compare_images",
    "evaluate_image",
    "optimize_prompt",
}


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["auto", "legacy"])
async def test_tool_annotations_match_table(mode: str) -> None:
    """Every tool publishes the hints from the mapping table on both eras."""
    async with Client(mcp, mode=mode) as client:
        tools = await client.list_tools()
    assert set(EXPECTED_ANNOTATIONS) == {tool.name for tool in tools}
    for tool in tools:
        annotations = tool.annotations
        assert annotations is not None, tool.name
        hints = (
            annotations.read_only_hint,
            annotations.destructive_hint,
            annotations.idempotent_hint,
            annotations.open_world_hint,
        )
        assert hints == EXPECTED_ANNOTATIONS[tool.name], tool.name


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["auto", "legacy"])
async def test_tool_tags_mark_billed_tools_and_group(mode: str) -> None:
    """Tags carry "billed" exactly on Google-calling tools, plus one group tag."""
    async with Client(mcp, mode=mode) as client:
        tools = await client.list_tools()
    assert set(EXPECTED_GROUPS) == {tool.name for tool in tools}
    # Every billed tool sends data to Google, and only those do.
    assert BILLED_TOOLS == {
        name for name, hints in EXPECTED_ANNOTATIONS.items() if hints[3] is True
    }
    for tool in tools:
        assert tool.meta is not None, tool.name
        tags = set(tool.meta["fastmcp"]["tags"])
        expected = {EXPECTED_GROUPS[tool.name]}
        if tool.name in BILLED_TOOLS:
            expected.add("billed")
        assert tags == expected, tool.name


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["auto", "legacy"])
async def test_catalog_matches_registered_tools(mode: str) -> None:
    """TOOL_CATALOG names every registered tool, and its tags are the tool's."""
    async with Client(mcp, mode=mode) as client:
        tools = await client.list_tools()
    assert set(TOOL_CATALOG) == {tool.name for tool in tools}
    for tool in tools:
        assert tool.meta is not None, tool.name
        info = TOOL_CATALOG[tool.name]
        assert info.group == EXPECTED_GROUPS[tool.name], tool.name
        assert info.billed == (tool.name in BILLED_TOOLS), tool.name


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["auto", "legacy"])
async def test_remove_background_advertises_rgba_transparency(mode: str) -> None:
    """remove_background advertises RGBA alpha on NB3 and transparent=false fallback."""
    async with Client(mcp, mode=mode) as client:
        tools = {tool.name: tool for tool in await client.list_tools()}
    tool = tools["remove_background"]
    desc = (tool.description or "").lower()
    assert "rgba" in desc
    assert "gemini-nano-banana-3" in desc
    assert "transparent" in tool.input_schema["properties"]
    assert tool.input_schema["properties"]["transparent"]["default"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["auto", "legacy"])
async def test_estimate_cost_advertises_every_operation(mode: str) -> None:
    """estimate_cost names all five operations and the per-clip video price."""
    async with Client(mcp, mode=mode) as client:
        tools = {tool.name: tool for tool in await client.list_tools()}
    tool = tools["estimate_cost"]
    properties = tool.input_schema["properties"]
    for operation in COST_OPERATIONS:
        assert f'"{operation}"' in properties["operation"]["description"]
    assert "5 s 720p clip" in properties["number_of_images"]["description"]
    assert "video" in (tool.description or "").splitlines()[0]


@pytest.mark.asyncio
async def test_billed_tag_can_hide_google_tools() -> None:
    """An operator can hide every billed tool by tag."""
    hidden = FastMCP("tag-probe")
    hidden.mount(mcp)
    hidden.disable(tags={"billed"})
    async with Client(hidden) as client:
        names = {tool.name for tool in await client.list_tools()}
    assert names == set(EXPECTED_ANNOTATIONS) - BILLED_TOOLS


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
    write_image(image)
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
        _png(Path(kwargs["output_path"]))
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


# ------------------------------------------------------------------
# Advertised inputSchema: enums, bounds and descriptions
# ------------------------------------------------------------------

THINKING_TOOLS = (
    "generate_image",
    "edit_image",
    "advanced_edit",
    "generate_svg",
    "decompose_layers",
    "segment_objects",
    "analyze_image",
    "extract_text",
    "detect_objects",
    "compare_images",
    "optimize_prompt",
)
OUTPUT_FORMAT_TOOLS = (
    "generate_image",
    "edit_image",
    "remove_background",
    "transform_image",
    "upscale_image",
    "advanced_edit",
    "batch_generate",
)

# (tool, parameter) -> allowed values from validation.py.
EXPECTED_ENUMS: dict[tuple[str, str], list[str]] = {
    ("generate_image", "aspect_ratio"): ASPECT_RATIOS,
    ("batch_generate", "aspect_ratio"): ASPECT_RATIOS,
    ("generate_svg", "aspect_ratio"): ASPECT_RATIOS,
    ("decompose_layers", "aspect_ratio"): ASPECT_RATIOS,
    ("generate_image", "image_size"): IMAGE_SIZES,
    ("edit_image", "image_size"): IMAGE_SIZES,
    ("generate_svg", "image_size"): SVG_IMAGE_SIZES,
    ("decompose_layers", "image_size"): LAYER_IMAGE_SIZES,
    ("segment_objects", "image_size"): LAYER_IMAGE_SIZES,
    ("generate_image", "background"): IMAGE_BACKGROUND_MODES,
    ("edit_image", "background"): IMAGE_BACKGROUND_MODES,
    ("upscale_image", "background"): IMAGE_BACKGROUND_MODES,
    ("upscale_image", "target_size"): DIRECT_UPSCALE_SIZES,
    ("advanced_edit", "mask_mode"): MASK_MODES,
    ("segment_objects", "placement"): SEGMENT_PLACEMENTS,
    ("generate_image", "quality"): list(QUALITY_PRESETS),
    ("batch_generate", "quality"): list(QUALITY_PRESETS),
    ("generate_image", "safety_setting"): SAFETY_SETTINGS,
    ("generate_image", "person_generation"): PERSON_GENERATION_OPTIONS,
    ("generate_image", "grounding"): IMAGE_GROUNDING_MODES,
    ("edit_image", "grounding"): IMAGE_GROUNDING_MODES,
    ("transform_image", "operation"): TRANSFORM_OPERATIONS,
    ("transform_image", "direction"): FLIP_DIRECTIONS,
    ("transform_image", "position"): WATERMARK_POSITIONS,
    ("upscale_image", "upscale_factor"): list(UPSCALE_FACTORS),
    ("advanced_edit", "edit_mode"): ADVANCED_EDIT_MODES,
    ("optimize_prompt", "style"): PROMPT_STYLES,
    ("estimate_cost", "operation"): COST_OPERATIONS,
    ("generate_video", "aspect_ratio"): VIDEO_ASPECT_RATIOS,
    ("edit_video", "aspect_ratio"): VIDEO_ASPECT_RATIOS,
    ("generate_video", "resolution"): VIDEO_RESOLUTIONS,
    ("edit_video", "resolution"): VIDEO_RESOLUTIONS,
    ("edit_video", "task"): VIDEO_EDIT_TASKS,
    **{(tool, "output_format"): OUTPUT_FORMATS for tool in OUTPUT_FORMAT_TOOLS},
    **{(tool, "thinking_level"): THINKING_LEVELS for tool in THINKING_TOOLS},
}

# (tool, parameter) -> expected JSON Schema bound keywords.
EXPECTED_BOUNDS: dict[tuple[str, str], dict[str, int | float]] = {
    ("generate_image", "temperature"): {"minimum": 0, "maximum": MAX_TEMPERATURE},
    ("edit_image", "temperature"): {"minimum": 0, "maximum": MAX_TEMPERATURE},
    ("generate_image", "number_of_images"): {
        "minimum": 1,
        "maximum": MAX_IMAGES_PER_CALL,
    },
    ("generate_image", "thinking_budget"): {
        "minimum": 0,
        "maximum": MAX_THINKING_BUDGET,
    },
    ("generate_image", "reference_images"): {"maxItems": MAX_REFERENCE_IMAGES},
    ("decompose_layers", "layers"): {
        "minItems": MIN_DECOMPOSE_LAYERS,
        "maxItems": MAX_DECOMPOSE_LAYERS,
    },
    ("segment_objects", "objects"): {
        "minItems": 1,
        "maxItems": MAX_SEGMENT_OBJECTS,
    },
    ("generate_video", "duration_seconds"): {
        "minimum": MIN_VIDEO_SECONDS,
        "maximum": MAX_VIDEO_SECONDS,
    },
    ("edit_video", "duration_seconds"): {
        "minimum": MIN_VIDEO_SECONDS,
        "maximum": MAX_VIDEO_EXTEND_SECONDS,
    },
    ("generate_video", "reference_images"): {"maxItems": MAX_VIDEO_REFERENCE_IMAGES},
    ("edit_video", "reference_images"): {"maxItems": MAX_VIDEO_REFERENCE_IMAGES},
    ("compare_images", "image_paths"): {
        "minItems": MIN_COMPARE_IMAGES,
        "maxItems": MAX_COMPARE_IMAGES,
    },
    ("evaluate_image", "image_paths"): {"minItems": 1, "maxItems": MAX_EVALUATE_IMAGES},
    ("evaluate_image", "questions"): {
        "minProperties": 1,
        "maxProperties": MAX_DECISION_QUESTIONS,
    },
    ("estimate_cost", "number_of_images"): {
        "minimum": 1,
        "maximum": MAX_COST_ESTIMATE_IMAGES,
    },
    ("batch_generate", "prompts"): {"minItems": 1, "maxItems": MAX_BATCH_PROMPTS},
    ("transform_image", "opacity"): {"minimum": 0, "maximum": 1},
    ("transform_image", "radius"): {"minimum": 0},
    ("transform_image", "factor"): {"minimum": 0},
    ("list_history", "limit"): {"minimum": 1, "maximum": MAX_HISTORY_PAGE},
    ("list_history", "offset"): {"minimum": 0},
}

MODEL_EXAMPLES: dict[str, list[str]] = {
    "generate_image": IMAGE_MODELS,
    "edit_image": IMAGE_MODELS,
    "remove_background": IMAGE_MODELS,
    "upscale_image": IMAGE_MODELS,
    "advanced_edit": IMAGE_MODELS,
    "generate_svg": IMAGE_MODELS,
    "decompose_layers": IMAGE_MODELS,
    "segment_objects": IMAGE_MODELS,
    "batch_generate": IMAGE_MODELS,
    "analyze_image": ANALYSIS_MODELS,
    "extract_text": ANALYSIS_MODELS,
    "detect_objects": ANALYSIS_MODELS,
    "compare_images": ANALYSIS_MODELS,
    "optimize_prompt": ANALYSIS_MODELS,
    "evaluate_image": DECISION_MODELS,
    "generate_video": VIDEO_MODELS,
    "edit_video": VIDEO_MODELS,
    "estimate_cost": list(COST_TABLE),
}


async def _schemas() -> dict[str, dict[str, Any]]:
    async with Client(mcp) as client:
        tools = await client.list_tools()
    return {tool.name: tool.input_schema for tool in tools}


def _branch(prop: dict[str, Any], json_type: str) -> dict[str, Any]:
    """The schema branch of a property that has the given JSON type.

    A required or defaulted parameter is the property itself; an Optional
    one is an anyOf of that type and null.
    """
    if "anyOf" not in prop:
        assert prop["type"] == json_type
        return prop
    branches = {b["type"]: b for b in prop["anyOf"]}
    assert set(branches) == {json_type, "null"}
    return branches[json_type]


@pytest.mark.asyncio
async def test_closed_sets_advertise_validation_lists() -> None:
    """Each closed-set parameter carries the enum from validation.py."""
    schemas = await _schemas()
    for (tool, param), values in EXPECTED_ENUMS.items():
        prop = schemas[tool]["properties"][param]
        assert "enum" not in prop or "anyOf" not in prop, (tool, param)
        assert _branch(prop, "string")["enum"] == list(values), (tool, param)
        default = prop.get("default")
        assert default is None or default in values, (tool, param)


@pytest.mark.asyncio
async def test_enums_appear_only_where_expected() -> None:
    """No parameter outside the table gets an enum, so model stays free-form."""
    schemas = await _schemas()
    found = {
        (tool, param)
        for tool, schema in schemas.items()
        for param, prop in schema.get("properties", {}).items()
        if "enum" in json.dumps(prop)
    }
    assert found == set(EXPECTED_ENUMS)


@pytest.mark.asyncio
async def test_model_stays_free_form_with_examples() -> None:
    """model is a plain string that lists the known IDs as examples."""
    schemas = await _schemas()
    with_model = {name for name, s in schemas.items() if "model" in s["properties"]}
    assert with_model == set(MODEL_EXAMPLES)
    for tool, models in MODEL_EXAMPLES.items():
        branch = _branch(schemas[tool]["properties"]["model"], "string")
        assert branch["examples"] == models, tool
        assert "enum" not in branch, tool


@pytest.mark.asyncio
async def test_bounds_are_advertised() -> None:
    """Numeric, list and object limits appear as JSON Schema keywords."""
    schemas = await _schemas()
    for (tool, param), bounds in EXPECTED_BOUNDS.items():
        prop = schemas[tool]["properties"][param]
        json_type = "array" if "Items" in "".join(bounds) else None
        if "Properties" in "".join(bounds):
            json_type = "object"
        if json_type is None:
            types = {b.get("type") for b in prop.get("anyOf", [prop])} - {"null"}
            (json_type,) = types
        branch = _branch(prop, json_type)
        actual = {key: branch.get(key) for key in bounds}
        assert actual == bounds, (tool, param)


@pytest.mark.asyncio
async def test_every_parameter_has_a_description() -> None:
    """Every property of every tool explains itself."""
    schemas = await _schemas()
    missing = [
        f"{tool}.{param}"
        for tool, schema in schemas.items()
        for param, prop in schema.get("properties", {}).items()
        if not str(prop.get("description", "")).strip()
    ]
    assert missing == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "error_type"),
    [
        ({"limit": 1000}, "less_than_equal"),
        ({"limit": 0}, "greater_than_equal"),
        ({"offset": -1}, "greater_than_equal"),
    ],
    ids=["limit-high", "limit-low", "offset"],
)
async def test_history_page_bounds_are_enforced_by_the_framework(
    arguments: dict[str, Any], error_type: str, fake_client: Mock
) -> None:
    """list_history has no input model, so FastMCP enforces its page bounds.

    A framework rejection carries no structured payload, unlike _fail().
    """
    async with Client(mcp) as client:
        result = await client.call_tool("list_history", arguments, raise_on_error=False)
    assert result.is_error is True
    assert result.structured_content is None
    assert isinstance(result.content[0], TextContent)
    assert error_type in result.content[0].text
    assert fake_client.mock_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "arguments", "message"),
    [
        (
            "generate_image",
            {"prompt": "x", "number_of_images": MAX_IMAGES_PER_CALL + 1},
            "number_of_images: Input should be less than or equal to",
        ),
        (
            "generate_image",
            {"prompt": "x", "reference_images": ["/a.png"] * 15},
            f"Maximum {MAX_REFERENCE_IMAGES} reference images allowed",
        ),
        ("batch_generate", {"prompts": []}, "No prompts provided"),
        (
            "batch_generate",
            {"prompts": ["x"] * (MAX_BATCH_PROMPTS + 1)},
            f"Maximum {MAX_BATCH_PROMPTS} prompts per batch",
        ),
        (
            "compare_images",
            {"image_paths": ["/a.png"]},
            f"At least {MIN_COMPARE_IMAGES} images required for comparison",
        ),
        (
            "evaluate_image",
            {"image_paths": ["/a.png"], "questions": {}},
            "At least 1 decision question is required",
        ),
        (
            "transform_image",
            {"operation": "blur", "radius": -1},
            "radius: Input should be greater than or equal to 0",
        ),
        (
            "transform_image",
            {"operation": "watermark", "text": "x", "opacity": 1.5},
            "opacity: Input should be less than or equal to 1",
        ),
    ],
    ids=[
        "image-count",
        "reference-images",
        "empty-batch",
        "large-batch",
        "one-compare-image",
        "no-questions",
        "negative-radius",
        "opacity",
    ],
)
async def test_advertised_limits_keep_the_tool_error_payload(
    tool: str,
    arguments: dict[str, Any],
    message: str,
    fake_client: Mock,
    tmp_path: Path,
) -> None:
    """Limits the tools already checked are advertised only, not enforced twice.

    The tool's own check answers with the usual payload, so the message and
    structured content are the same as before the schemas were published.
    """
    if tool == "transform_image":
        image = tmp_path / "in.png"
        write_image(image)
        arguments = {"image_path": str(image), **arguments}
    async with Client(mcp) as client:
        result = await client.call_tool(tool, arguments, raise_on_error=False)
    payload = _failed(result)
    assert message in payload["message"]
    assert fake_client.mock_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "field"),
    [
        ({"aspect_ratio": "7:3"}, "aspect_ratio"),
        ({"output_format": "tiff"}, "output_format"),
    ],
    ids=["aspect-ratio", "output-format"],
)
async def test_batch_generate_rejects_unknown_closed_set_values(
    arguments: dict[str, Any], field: str, fake_client: Mock
) -> None:
    """batch_generate checks its enums before any billed call."""
    fake_client.generate = AsyncMock()
    async with Client(mcp) as client:
        result = await client.call_tool(
            "batch_generate", {"prompts": ["x"], **arguments}, raise_on_error=False
        )
    payload = _failed(result)
    assert payload["message"].startswith(f"Invalid input: {field}: ")
    fake_client.generate.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (
            {"prompts": ["x"], "quality": "fast", "model": "gemini-3-pro-image"},
            "Invalid input: 'quality' and 'model' are mutually exclusive. "
            "Use one or the other.",
        ),
        (
            {"prompts": ["a red bicycle", " "]},
            "Invalid input: prompts[1]: Prompt cannot be empty",
        ),
    ],
    ids=["quality-and-model", "blank-prompt"],
)
async def test_batch_generate_invalid_input_is_error_before_any_call(
    arguments: dict[str, Any], message: str, fake_client: Mock
) -> None:
    """Invalid batches are isError results and never reach the API client."""
    async with Client(mcp) as client:
        result = await client.call_tool(
            "batch_generate", arguments, raise_on_error=False
        )
    payload = _failed(result)
    assert payload["message"] == message
    assert fake_client.mock_calls == []


@pytest.mark.asyncio
async def test_batch_generate_normalises_output_format_case(
    output_config: Config, fake_client: Mock
) -> None:
    """ "PNG" still works and reaches the client and the file name as "png"."""

    async def generate(**kwargs: Any) -> GenerationResult:
        Path(kwargs["output_path"]).write_bytes(b"png")
        return GenerationResult(success=True, output="ok")

    fake_client.generate = AsyncMock(side_effect=generate)
    async with Client(mcp) as client:
        result = await client.call_tool(
            "batch_generate",
            {"prompts": ["x"], "output_format": "PNG"},
            raise_on_error=False,
        )
    assert result.is_error is False
    kwargs = fake_client.generate.await_args.kwargs
    assert kwargs["output_format"] == "png"
    assert str(kwargs["output_path"]).endswith(".png")


@pytest.mark.asyncio
async def test_stray_direction_is_ignored_outside_flip(
    output_config: Config, tmp_path: Path
) -> None:
    """Only flip reads direction; a blur with a stray value still runs."""
    image = tmp_path / "in.png"
    Image.new("RGB", (8, 8), "white").save(image)
    async with Client(mcp) as client:
        blur = await client.call_tool(
            "transform_image",
            {"image_path": str(image), "operation": "blur", "direction": "diagonal"},
            raise_on_error=False,
        )
        flip = await client.call_tool(
            "transform_image",
            {"image_path": str(image), "operation": "flip", "direction": "diagonal"},
            raise_on_error=False,
        )
    assert blur.is_error is False
    assert "Invalid flip direction 'diagonal'" in _failed(flip)["message"]


@pytest.mark.asyncio
async def test_unknown_aspect_ratio_never_reaches_the_api(
    output_config: Config, fake_client: Mock
) -> None:
    """An aspect ratio outside the enum is an error, with no API call."""
    fake_client.generate = AsyncMock()
    async with Client(mcp) as client:
        result = await client.call_tool(
            "generate_image",
            {"prompt": "x", "aspect_ratio": "7:3"},
            raise_on_error=False,
        )
    payload = _failed(result)
    assert "aspect_ratio" in payload["message"]
    fake_client.generate.assert_not_called()


@pytest.mark.asyncio
async def test_unknown_watermark_position_is_rejected(
    output_config: Config, tmp_path: Path
) -> None:
    """A watermark position outside the list is now an error, not bottom-right."""
    image = tmp_path / "in.png"
    write_image(image)
    async with Client(mcp) as client:
        result = await client.call_tool(
            "transform_image",
            {
                "image_path": str(image),
                "operation": "watermark",
                "text": "x",
                "position": "middle",
            },
            raise_on_error=False,
        )
    payload = _failed(result)
    assert "watermark position" in payload["message"]


@pytest.mark.asyncio
async def test_case_variants_and_null_still_reach_the_handler(
    output_config: Config, fake_client: Mock
) -> None:
    """The lenient enums keep "PNG", "BALANCED" and an explicit null working."""

    async def generate(**kwargs: Any) -> GenerationResult:
        Path(kwargs["output_path"]).write_bytes(b"png")
        return GenerationResult(success=True, output="ok")

    fake_client.generate = AsyncMock(side_effect=generate)
    async with Client(mcp) as client:
        result = await client.call_tool(
            "generate_image",
            {
                "prompt": "x",
                "output_format": "PNG",
                "quality": "BALANCED",
                "image_size": None,
                "thinking_level": None,
            },
            raise_on_error=False,
        )
    assert result.is_error is False
    fake_client.generate.assert_awaited_once()
    kwargs = fake_client.generate.await_args.kwargs
    assert kwargs["output_format"] == "png"
    assert kwargs["model"] == QUALITY_PRESETS["balanced"]["model"]


# ------------------------------------------------------------------
# Progress notifications
# ------------------------------------------------------------------

ProgressEvent = tuple[float, float | None, str | None]


class _ProgressLog:
    """Progress handler that records every notification."""

    def __init__(self) -> None:
        self.events: list[ProgressEvent] = []

    async def __call__(
        self, progress: float, total: float | None, message: str | None
    ) -> None:
        self.events.append((progress, total, message))

    @property
    def values(self) -> list[float]:
        return [event[0] for event in self.events]


def _png(path: Path) -> Path:
    Image.new("RGB", (64, 64), "red").save(path)
    return path


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_batch_reports_one_step_per_image(
    mode: str, output_config: Config, fake_client: Mock
) -> None:
    """Every finished image is a step, failed ones included, up to the total."""

    async def generate(**kwargs: Any) -> GenerationResult:
        await asyncio.sleep(0.01)
        if kwargs["prompt"] == "b":
            raise RuntimeError("quota")
        _png(Path(kwargs["output_path"]))
        return GenerationResult(success=True, output="ok")

    fake_client.generate = AsyncMock(side_effect=generate)
    log = _ProgressLog()
    async with Client(mcp, mode=mode) as client:
        result = await client.call_tool(
            "batch_generate",
            {"prompts": ["a", "b", "c"]},
            progress_handler=log,
            raise_on_error=False,
        )
    assert result.is_error is False
    assert log.values == [1, 2, 3]
    assert {event[1] for event in log.events} == {3}
    assert log.events[-1][2] == "3/3 images generated"


@pytest.mark.asyncio
async def test_generate_image_reports_progress(
    output_config: Config, fake_client: Mock
) -> None:
    """Several images report one step each; one image reports start and end."""

    async def generate(**kwargs: Any) -> GenerationResult:
        Path(kwargs["output_path"]).write_bytes(b"png")
        return GenerationResult(success=True, output="ok")

    fake_client.generate = AsyncMock(side_effect=generate)
    fake_client.model_name = "configured-default-model"
    several = _ProgressLog()
    single = _ProgressLog()
    default = _ProgressLog()
    async with Client(mcp) as client:
        await client.call_tool(
            "generate_image",
            {"prompt": "a red bicycle", "number_of_images": 3},
            progress_handler=several,
        )
        await client.call_tool(
            "generate_image",
            {"prompt": "a red bicycle", "model": "gemini-3-pro-image"},
            progress_handler=single,
        )
        await client.call_tool(
            "generate_image", {"prompt": "a red bicycle"}, progress_handler=default
        )
    assert several.values == [1, 2, 3]
    assert {event[1] for event in several.events} == {3}
    assert single.events == [
        (0, 1, "Rendering with gemini-3-pro-image"),
        (1, 1, "1/1 images generated"),
    ]
    assert default.events[0] == (0, 1, "Rendering with configured-default-model")


@pytest.mark.asyncio
async def test_single_renders_report_start_and_end(
    output_config: Config, fake_client: Mock, tmp_path: Path
) -> None:
    """edit_image, remove_background, upscale_image and advanced_edit: 0/1, 1/1.

    Without a model argument the start step names the model that will run.
    """
    image = _png(tmp_path / "in.png")
    fake_client.model_name = "configured-default-model"
    for method in ("edit", "remove_background", "upscale", "advanced_edit"):
        setattr(fake_client, method, AsyncMock(return_value=_quota_failure()))
    start = {
        "edit_image": "Rendering with configured-default-model",
        "remove_background": "Removing background",
        "upscale_image": f"Rendering with {DEFAULT_MODEL}",
        "advanced_edit": f"Rendering with {DEFAULT_MODEL}",
    }

    calls: list[tuple[str, dict[str, Any]]] = [
        ("edit_image", {"input_image_path": str(image), "prompt": "make it blue"}),
        ("remove_background", {"image_path": str(image)}),
        ("upscale_image", {"image_path": str(image)}),
        (
            "advanced_edit",
            {
                "image_path": str(image),
                "prompt": "watercolor",
                "edit_mode": "style_transfer",
            },
        ),
    ]
    async with Client(mcp) as client:
        for name, args in calls:
            log = _ProgressLog()
            await client.call_tool(
                name, args, progress_handler=log, raise_on_error=False
            )
            assert log.events == [(0, 1, start[name]), (1, 1, "Finished")], name


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool, method, image_key, extra",
    [
        ("edit_image", "edit", "input_image_path", {"prompt": "make it blue"}),
        ("remove_background", "remove_background", "image_path", {}),
        ("upscale_image", "upscale", "image_path", {}),
        (
            "advanced_edit",
            "advanced_edit",
            "image_path",
            {"prompt": "watercolor", "edit_mode": "style_transfer"},
        ),
    ],
)
async def test_slow_single_renders_send_no_heartbeat(
    tool: str,
    method: str,
    image_key: str,
    extra: dict[str, Any],
    output_config: Config,
    fake_client: Mock,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Elapsed-second heartbeats would mix with the fixed 0/1 and 1/1 steps."""
    monkeypatch.setattr(server_module, "PROGRESS_HEARTBEAT_SEC", 0.02)

    async def render(**kwargs: Any) -> GenerationResult:
        await asyncio.sleep(0.15)
        return _quota_failure()

    fake_client.model_name = "configured-default-model"
    setattr(fake_client, method, AsyncMock(side_effect=render))
    args = {image_key: str(_png(tmp_path / "in.png")), **extra}

    log = _ProgressLog()
    async with Client(mcp) as client:
        await client.call_tool(tool, args, progress_handler=log, raise_on_error=False)
    assert log.values == [0, 1]
    assert [event[1] for event in log.events] == [1, 1]


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", ["generate_video", "edit_video"])
async def test_video_heartbeat_increases_and_stops(
    tool: str,
    output_config: Config,
    fake_client: Mock,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Video calls send growing elapsed seconds and nothing after the result."""
    monkeypatch.setattr(server_module, "PROGRESS_HEARTBEAT_SEC", 0.02)

    async def render(**kwargs: Any) -> GenerationResult:
        await asyncio.sleep(0.15)
        return _quota_failure()

    fake_client.generate_video = AsyncMock(side_effect=render)
    fake_client.edit_video = AsyncMock(side_effect=render)
    video = tmp_path / "in.mp4"
    video.touch()
    args: dict[str, Any] = {"prompt": "a red bicycle"}
    if tool == "edit_video":
        args["video_path"] = str(video)

    log = _ProgressLog()
    async with Client(mcp) as client:
        await client.call_tool(tool, args, progress_handler=log, raise_on_error=False)
        received = len(log.events)
        await asyncio.sleep(0.1)
    assert received >= 3
    assert len(log.events) == received
    assert all(b > a for a, b in zip(log.values, log.values[1:]))
    assert all(event[1] is None for event in log.events)
    assert all(
        event[2] and event[2].startswith("Rendering video") for event in log.events
    )


@pytest.mark.asyncio
async def test_no_progress_without_a_progress_token(
    output_config: Config, fake_client: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A request without a progressToken gets no progress notifications."""
    sent = AsyncMock()
    monkeypatch.setattr(ServerSession, "send_progress_notification", sent)
    fake_client.generate = AsyncMock(return_value=_quota_failure())
    async with Client(mcp) as client:
        # The low-level session sends no progressToken without a callback.
        await client.session.call_tool("batch_generate", {"prompts": ["a", "b"]})
        sent.assert_not_awaited()
        await client.call_tool(
            "batch_generate",
            {"prompts": ["a", "b"]},
            progress_handler=_ProgressLog(),
            raise_on_error=False,
        )
    assert sent.await_count == 2


@pytest.mark.asyncio
async def test_progress_failure_does_not_fail_the_tool(
    output_config: Config, fake_client: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A notification that cannot be sent is logged; the tool still returns."""
    monkeypatch.setattr(
        ServerSession,
        "send_progress_notification",
        AsyncMock(side_effect=RuntimeError("stream closed")),
    )

    async def generate(**kwargs: Any) -> GenerationResult:
        Path(kwargs["output_path"]).write_bytes(b"png")
        return GenerationResult(success=True, output="ok")

    fake_client.generate = AsyncMock(side_effect=generate)
    async with Client(mcp) as client:
        result = await client.call_tool(
            "generate_image", {"prompt": "x"}, progress_handler=_ProgressLog()
        )
    assert result.structured_content is not None
    assert result.structured_content["success"] is True


@pytest.mark.asyncio
async def test_client_timeout_cancels_every_batch_task(
    output_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cancelled batch cancels its API calls and logs nothing to history."""
    cancelled = 0

    async def generate(**kwargs: Any) -> GenerationResult:
        nonlocal cancelled
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled += 1
            raise
        return GenerationResult(success=True, output="ok")

    api = Mock()
    api.generate = AsyncMock(side_effect=generate)
    history = Mock()
    history.log.return_value = "entry"
    monkeypatch.setattr(server_module, "get_api_client", lambda: api)
    monkeypatch.setattr(history_module, "get_history", lambda: history)

    log = _ProgressLog()
    async with Client(mcp) as client:
        with pytest.raises(Exception, match="timed out"):
            await client.call_tool(
                "batch_generate",
                {"prompts": ["a", "b", "c"]},
                timeout=0.3,
                progress_handler=log,
            )
        for _ in range(100):
            if cancelled == 3:
                break
            await asyncio.sleep(0.02)
    assert cancelled == 3
    assert log.events == []
    history.log.assert_not_called()


@pytest.mark.asyncio
async def test_cancelled_batch_keeps_history_of_finished_images(
    output_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Images that finished before the cancellation stay in history."""
    cancelled = 0

    async def generate(**kwargs: Any) -> GenerationResult:
        nonlocal cancelled
        if kwargs["prompt"] == "a":
            Path(kwargs["output_path"]).write_bytes(b"png")
            return GenerationResult(success=True, output="ok")
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled += 1
            raise
        return GenerationResult(success=True, output="ok")

    api = Mock()
    api.generate = AsyncMock(side_effect=generate)
    history = Mock()
    history.log.return_value = "entry"
    monkeypatch.setattr(server_module, "get_api_client", lambda: api)
    monkeypatch.setattr(history_module, "get_history", lambda: history)

    async with Client(mcp) as client:
        with pytest.raises(Exception, match="timed out"):
            await client.call_tool(
                "batch_generate", {"prompts": ["a", "b", "c"]}, timeout=0.3
            )
        for _ in range(100):
            if cancelled == 2:
                break
            await asyncio.sleep(0.02)
    assert cancelled == 2
    assert history.log.call_count == 1


# ------------------------------------------------------------------
# Output files: an existing file is replaced only with overwrite=true
# ------------------------------------------------------------------

OUTPUT_TOOLS: dict[str, tuple[str | None, str]] = {
    # tool: (client method that bills, output extension)
    "generate_image": ("generate", ".png"),
    "edit_image": ("edit", ".png"),
    "remove_background": ("remove_background", ".png"),
    "transform_image": (None, ".png"),
    "upscale_image": ("upscale", ".png"),
    "advanced_edit": ("advanced_edit", ".png"),
    "generate_video": ("generate_video", ".mp4"),
    "edit_video": ("edit_video", ".mp4"),
}


def _output_tool_args(tool: str, inputs: Path) -> dict[str, Any]:
    """Minimal valid arguments for each tool that writes output_filename."""
    image = inputs / "in.png"
    if not image.exists():
        write_image(image)
    video = inputs / "in.mp4"
    video.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    return {
        "generate_image": {"prompt": "a red bicycle"},
        "edit_image": {"prompt": "make it blue", "input_image_path": str(image)},
        "remove_background": {"image_path": str(image)},
        "transform_image": {"image_path": str(image), "operation": "grayscale"},
        "upscale_image": {"image_path": str(image)},
        "advanced_edit": {
            "image_path": str(image),
            "prompt": "watercolor",
            "edit_mode": "style_transfer",
        },
        "generate_video": {"prompt": "a red bicycle"},
        "edit_video": {"video_path": str(video), "prompt": "make it blue"},
    }[tool]


@pytest.fixture
def input_dir(tmp_path: Path) -> Path:
    """Inputs live outside the output directory."""
    path = tmp_path / "inputs"
    path.mkdir()
    return path


@pytest.mark.asyncio
async def test_output_tools_advertise_overwrite_default_false() -> None:
    async with Client(mcp) as client:
        tools = {tool.name: tool for tool in await client.list_tools()}
    for name in OUTPUT_TOOLS:
        prop = tools[name].input_schema["properties"]["overwrite"]
        assert prop["type"] == "boolean", name
        assert prop["default"] is False, name
        assert "overwrite" not in tools[name].input_schema.get("required", []), name


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", sorted(OUTPUT_TOOLS))
async def test_existing_output_is_kept_without_overwrite(
    tool: str,
    output_config: Config,
    fake_client: Mock,
    tmp_path: Path,
    input_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A taken output_filename fails before any billed call or image work."""
    method, ext = OUTPUT_TOOLS[tool]
    existing = tmp_path / f"taken{ext}"
    existing.write_bytes(b"original")
    billed = AsyncMock(side_effect=AssertionError("billed call made"))
    if method:
        setattr(fake_client, method, billed)
    grayscale = Mock(side_effect=AssertionError("image work ran"))
    monkeypatch.setattr(transforms_module, "grayscale", grayscale)

    args = {**_output_tool_args(tool, input_dir), "output_filename": existing.name}
    async with Client(mcp) as client:
        result = await client.call_tool(tool, args, raise_on_error=False)

    payload = _failed(result)
    assert payload["message"] == (
        f"{existing.name} already exists in {tmp_path.resolve()}. "
        "Pass overwrite=true to replace it, or choose another output_filename."
    )
    assert existing.read_bytes() == b"original"
    billed.assert_not_awaited()
    grayscale.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", sorted(OUTPUT_TOOLS))
async def test_overwrite_true_replaces_the_file(
    tool: str,
    output_config: Config,
    fake_client: Mock,
    tmp_path: Path,
    input_dir: Path,
) -> None:
    method, ext = OUTPUT_TOOLS[tool]
    existing = tmp_path / f"taken{ext}"
    existing.write_bytes(b"original")

    async def render(**kwargs: Any) -> GenerationResult:
        out = Path(kwargs["output_path"])
        if ext == ".png":
            write_image(out)
            return GenerationResult(success=True, output="ok", data={})
        out.write_bytes(b"new video")
        return GenerationResult(
            success=True, output="ok", data={"video_path": str(out)}
        )

    if method:
        setattr(fake_client, method, AsyncMock(side_effect=render))

    args = {
        **_output_tool_args(tool, input_dir),
        "output_filename": existing.name,
        "overwrite": True,
    }
    async with Client(mcp) as client:
        result = await client.call_tool(tool, args, raise_on_error=False)

    assert result.is_error is False, result.structured_content
    assert existing.read_bytes() != b"original"


@pytest.mark.asyncio
async def test_generate_image_checks_every_numbered_name_first(
    output_config: Config, fake_client: Mock, tmp_path: Path
) -> None:
    """One taken name among n outputs fails the call with no API request."""
    (tmp_path / "pair_2.png").write_bytes(b"original")
    fake_client.generate = AsyncMock(side_effect=AssertionError("billed call made"))
    async with Client(mcp) as client:
        result = await client.call_tool(
            "generate_image",
            {
                "prompt": "a red bicycle",
                "output_filename": "pair.png",
                "number_of_images": 2,
            },
            raise_on_error=False,
        )
    payload = _failed(result)
    assert payload["message"].startswith("pair_2.png already exists")
    fake_client.generate.assert_not_awaited()
    assert not (tmp_path / "pair_1.png").exists()
    assert (tmp_path / "pair_2.png").read_bytes() == b"original"


@pytest.mark.asyncio
async def test_symlink_in_output_dir_cannot_redirect_a_write(
    output_config: Config, fake_client: Mock, tmp_path: Path
) -> None:
    """A link inside the output directory that points elsewhere is refused."""
    outside = tmp_path.parent / f"{tmp_path.name}-outside.png"
    outside.write_bytes(b"original")
    try:
        (tmp_path / "link.png").symlink_to(outside)
        fake_client.generate = AsyncMock(side_effect=AssertionError("billed"))
        async with Client(mcp) as client:
            result = await client.call_tool(
                "generate_image",
                {
                    "prompt": "a red bicycle",
                    "output_filename": "link.png",
                    "overwrite": True,
                },
                raise_on_error=False,
            )
        payload = _failed(result)
        assert "resolves outside the output directory" in payload["message"]
        assert outside.read_bytes() == b"original"
        fake_client.generate.assert_not_awaited()
    finally:
        outside.unlink()


@pytest.mark.asyncio
async def test_input_outside_allowlist_is_error(
    output_config: Config, fake_client: Mock, tmp_path: Path
) -> None:
    """With PIXELFORGE_ALLOWED_INPUT_DIRS set, other inputs are refused."""
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    output_config.storage.output_dir = (tmp_path / "out").resolve()
    output_config.storage.allowed_input_dirs = [allowed.resolve()]
    outside = write_image(tmp_path / "outside.png")
    async with Client(mcp) as client:
        result = await client.call_tool(
            "analyze_image", {"image_path": str(outside)}, raise_on_error=False
        )
    payload = _failed(result)
    assert "outside PIXELFORGE_ALLOWED_INPUT_DIRS" in payload["message"]


@pytest.mark.asyncio
async def test_output_dir_is_readable_with_allowlist(
    output_config: Config, fake_client: Mock, tmp_path: Path
) -> None:
    """A result in the output directory can be the next call's input."""
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    out = (tmp_path / "out").resolve()
    out.mkdir()
    output_config.storage.output_dir = out
    output_config.storage.allowed_input_dirs = [allowed.resolve()]
    generated = write_image(out / "gen.png", size=16)
    async with Client(mcp) as client:
        result = await client.call_tool(
            "transform_image",
            {"image_path": str(generated), "operation": "grayscale"},
            raise_on_error=False,
        )
    assert not result.is_error, result.structured_content


# ------------------------------------------------------------------
# Output files: calls in flight never share a path
# ------------------------------------------------------------------


def _freeze_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give every generated filename the same timestamp."""

    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> "FrozenDatetime":
            return cls(2026, 12, 17, 10, 0, 0, 123000)

    monkeypatch.setattr(server_module, "datetime", FrozenDatetime)


def _slow_generate(fake_client: Mock) -> AsyncMock:
    """A render that outlasts every claim, so all calls are in flight together."""

    async def generate(**kwargs: Any) -> GenerationResult:
        await asyncio.sleep(0.05)
        _png(Path(kwargs["output_path"]))
        return GenerationResult(success=True, output="ok")

    fake_client.model_name = "configured-default-model"
    fake_client.generate = AsyncMock(side_effect=generate)
    return fake_client.generate


@pytest.mark.asyncio
@pytest.mark.parametrize("images", [1, 2])
async def test_parallel_calls_with_generated_names_never_share_a_file(
    images: int,
    output_config: Config,
    fake_client: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calls started in the same millisecond still write different files."""
    _freeze_clock(monkeypatch)
    generate = _slow_generate(fake_client)
    async with Client(mcp) as client:
        results = await asyncio.gather(
            *(
                client.call_tool(
                    "generate_image",
                    {"prompt": f"bike {i}", "number_of_images": images},
                )
                for i in range(3)
            )
        )
    paths = [
        image["path"]
        for result in results
        for image in (result.structured_content or {})["images"]
    ]
    assert len(paths) == 3 * images
    assert len(set(paths)) == len(paths)
    assert all(Path(path).exists() for path in paths)
    assert generate.await_count == 3 * images


@pytest.mark.asyncio
@pytest.mark.parametrize("overwrite", [False, True])
async def test_a_path_in_use_by_another_call_fails_before_billing(
    overwrite: bool, output_config: Config, fake_client: Mock
) -> None:
    """Two calls for one output_filename: the second stops before its render."""
    generate = _slow_generate(fake_client)
    args = {"prompt": "bike", "output_filename": "same.png", "overwrite": overwrite}
    async with Client(mcp) as client:
        results = await asyncio.gather(
            *(
                client.call_tool("generate_image", args, raise_on_error=False)
                for _ in range(2)
            )
        )
    assert sorted(result.is_error for result in results) == [False, True]
    failed = next(result for result in results if result.is_error)
    assert _failed(failed)["message"] == (
        "same.png is being written by another call. Choose another output_filename."
    )
    assert generate.await_count == 1


@pytest.mark.asyncio
async def test_names_that_differ_only_in_case_share_one_reservation(
    output_config: Config, fake_client: Mock
) -> None:
    """On a case-insensitive filesystem Logo.png and logo.png are one file."""
    generate = _slow_generate(fake_client)
    async with Client(mcp) as client:
        results = await asyncio.gather(
            *(
                client.call_tool(
                    "generate_image",
                    {"prompt": "bike", "output_filename": name},
                    raise_on_error=False,
                )
                for name in ("Logo.png", "logo.png")
            )
        )
    assert sorted(result.is_error for result in results) == [False, True]
    failed = next(result for result in results if result.is_error)
    assert "is being written by another call" in _failed(failed)["message"]
    assert generate.await_count == 1


@pytest.mark.asyncio
async def test_a_failed_call_releases_its_path(
    output_config: Config, fake_client: Mock
) -> None:
    """A path whose call produced nothing is free for the next call."""
    outcomes = [_quota_failure(), GenerationResult(success=True, output="ok")]

    async def generate(**kwargs: Any) -> GenerationResult:
        outcome = outcomes.pop(0)
        if outcome.success:
            _png(Path(kwargs["output_path"]))
        return outcome

    fake_client.model_name = "configured-default-model"
    fake_client.generate = AsyncMock(side_effect=generate)
    args = {"prompt": "bike", "output_filename": "again.png"}
    async with Client(mcp) as client:
        first = await client.call_tool("generate_image", args, raise_on_error=False)
        second = await client.call_tool("generate_image", args, raise_on_error=False)
    assert first.is_error is True
    assert second.is_error is False


# ------------------------------------------------------------------
# Execution time limits
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_every_billed_tool_has_a_timeout_above_its_retry_budget() -> None:
    """Billed tools outlast their retry sequence; local tools have no limit."""
    settings = server_module.TIMEOUTS
    api_worst = worst_case_seconds(settings.http_timeout_sec, RETRY_ATTEMPTS)
    video_worst = worst_case_seconds(
        settings.video_http_timeout_sec, VIDEO_RETRY_ATTEMPTS
    )
    tools = {tool.name: tool for tool in await mcp.list_tools()}
    assert set(tools) == set(TOOL_CATALOG)
    for name, tool in tools.items():
        info = TOOL_CATALOG[name]
        if not info.billed:
            assert tool.timeout is None, name
            continue
        worst = video_worst if info.group == "video" else api_worst
        assert tool.timeout is not None, name
        assert tool.timeout > worst, name
    assert {name for name, t in tools.items() if t.timeout} == BILLED_TOOLS


@pytest.mark.parametrize("http,video", [(90, 300), (200, 300), (900, 300)])
def test_long_image_tools_cover_both_retry_budgets(
    http: float, video: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Their standard and long renders both time out in the SDK first."""
    settings = TimeoutSettings(http_timeout_sec=http, video_http_timeout_sec=video)
    monkeypatch.setattr(server_module, "TIMEOUTS", settings)
    worst = max(
        worst_case_seconds(http, RETRY_ATTEMPTS),
        worst_case_seconds(max(http, video), VIDEO_RETRY_ATTEMPTS),
    )
    for name in server_module.LONG_IMAGE_TOOLS:
        timeout = server_module.tool_timeout(name)
        assert timeout is not None and timeout > worst, name


LONG_IMAGE_TOOL_NAMES = [
    "advanced_edit",
    "decompose_layers",
    "edit_image",
    "generate_image",
    "generate_svg",
    "segment_objects",
    "upscale_image",
]


def test_long_image_tools_are_the_tools_that_can_send_a_long_render() -> None:
    """Every tool whose requests can get the 300 s x 2 budget is listed, no others."""
    assert server_module.LONG_IMAGE_TOOLS == frozenset(LONG_IMAGE_TOOL_NAMES)


@pytest.mark.asyncio
@pytest.mark.parametrize("name", LONG_IMAGE_TOOL_NAMES)
async def test_long_image_tool_is_registered_with_the_long_timeout(name: str) -> None:
    tool = await mcp.get_tool(name)
    assert tool is not None
    settings = server_module.TIMEOUTS
    assert tool.timeout == max(
        settings.api_tool_timeout_sec, settings.video_tool_timeout_sec
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_tool_timeout_is_a_readable_error(
    mode: str,
    output_config: Config,
    fake_client: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call past the tool limit fails with a message that mentions billing."""

    async def stalled(**kwargs: Any) -> GenerationResult:
        await asyncio.sleep(30)
        raise AssertionError("not cancelled")

    fake_client.optimize_prompt = stalled
    tool = await mcp.get_tool("optimize_prompt")
    assert tool is not None
    monkeypatch.setattr(tool, "timeout", 0.2)
    async with Client(mcp, mode=mode) as client:
        result = await client.call_tool(
            "optimize_prompt", {"prompt": "a cat"}, raise_on_error=False
        )
    payload = _failed(result)
    assert "optimize_prompt timed out after 0.2 s" in payload["message"]
    assert "billed" in payload["message"]


@pytest.mark.asyncio
async def test_tool_timeout_is_logged_to_history(
    output_config: Config,
    fake_client: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A file tool that times out is a failed history entry with an ID."""

    async def stalled(**kwargs: Any) -> GenerationResult:
        await asyncio.sleep(30)
        raise AssertionError("not cancelled")

    fake_client.generate = stalled
    history = GenerationHistory(output_config.storage.output_dir)
    monkeypatch.setattr(history_module, "get_history", lambda: history)
    tool = await mcp.get_tool("generate_image")
    assert tool is not None
    monkeypatch.setattr(tool, "timeout", 0.2)
    async with Client(mcp) as client:
        result = await client.call_tool(
            "generate_image", {"prompt": "a cat"}, raise_on_error=False
        )
    payload = _failed(result)
    (entry,) = history.list_entries()
    assert entry["id"] == payload["generation_id"]
    assert entry["success"] is False
    assert "timed out" in entry["error"]


@pytest.mark.asyncio
async def test_other_tool_crashes_stay_masked_with_timeout_middleware() -> None:
    """The timeout middleware rewrites only timeouts, not other failures."""
    name = "raise_mcp_error_for_masking_test"

    def raise_mcp_error_for_masking_test() -> None:
        raise MCPError(code=-32000, message="upstream proxy said no")

    mcp.tool(name=name)(raise_mcp_error_for_masking_test)
    try:
        async with Client(mcp) as client:
            result = await client.call_tool(name, {}, raise_on_error=False)
    finally:
        mcp.local_provider.remove_tool(name)
    assert result.is_error is True
    assert isinstance(result.content[0], TextContent)
    assert result.content[0].text == f"Error calling tool {name!r}"


@pytest.mark.asyncio
async def test_server_info_reports_timeouts(isolated_config: Config) -> None:
    async with Client(mcp) as client:
        result = await client.call_tool("get_server_info", {})
    assert result.structured_content is not None
    timeouts = result.structured_content["timeouts"]
    settings = server_module.TIMEOUTS
    assert timeouts == {
        "http_timeout_sec": settings.http_timeout_sec,
        "video_http_timeout_sec": settings.video_http_timeout_sec,
        "retry_attempts": RETRY_ATTEMPTS,
        "video_retry_attempts": VIDEO_RETRY_ATTEMPTS,
        "tool_timeout_sec": settings.api_tool_timeout_sec,
        "video_tool_timeout_sec": settings.video_tool_timeout_sec,
    }


# ------------------------------------------------------------------
# Blocking work runs in worker threads
# ------------------------------------------------------------------


def _png_response() -> Mock:
    """A generate_content response carrying one PNG."""
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), "teal").save(buf, format="PNG")
    part = Mock()
    part.inline_data = Mock(data=buf.getvalue())
    candidate = Mock()
    candidate.content.parts = [part]
    response = Mock(candidates=[candidate])
    response.prompt_feedback = None
    return response


@pytest.mark.asyncio
async def test_concurrent_generations_overlap_saves_and_local_tools_answer(
    output_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two generations save at the same time and list_templates still answers.

    Each save waits until both saves and the test have reached a barrier,
    then until the test releases it. Saves run on the event loop would never
    reach the barrier together, and list_templates could not answer while
    they are held.
    """
    api = ImagenAPIClient(api_key="test-key")
    sdk = Mock()
    sdk.aio.models.generate_content = AsyncMock(return_value=_png_response())
    api._genai_client = sdk
    history = GenerationHistory(output_config.storage.output_dir)
    monkeypatch.setattr(server_module, "get_api_client", lambda: api)
    monkeypatch.setattr(history_module, "get_history", lambda: history)

    both_saving = threading.Barrier(3, timeout=5)
    release = threading.Event()
    original = ImagenAPIClient._save_image

    def held_save(*args: Any, **kwargs: Any) -> None:
        both_saving.wait()
        assert release.wait(5)
        original(*args, **kwargs)

    monkeypatch.setattr(ImagenAPIClient, "_save_image", staticmethod(held_save))

    async with Client(mcp) as client:
        generations = [
            asyncio.create_task(
                client.call_tool(
                    "generate_image",
                    {"prompt": f"tile {name}", "output_filename": f"{name}.png"},
                )
            )
            for name in ("a", "b")
        ]
        await asyncio.to_thread(both_saving.wait)
        templates = await client.call_tool("list_templates", {})
        assert templates.structured_content["success"] is True
        assert not any(task.done() for task in generations)
        release.set()
        results = await asyncio.gather(*generations)

    for result in results:
        assert result.is_error is False
    out_dir = output_config.storage.output_dir
    assert (out_dir / "a.png").is_file() and (out_dir / "b.png").is_file()
    assert history.count(tool_filter="generate_image") == 2


@pytest.mark.asyncio
async def test_transform_runs_in_a_worker_thread(
    output_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """transform_image decodes, transforms and encodes off the event loop."""
    source = _png(output_config.storage.output_dir / "src.png")
    threads: list[int] = []
    original = transforms_module.grayscale

    def spy(img: Image.Image) -> Image.Image:
        threads.append(threading.get_ident())
        return original(img)

    monkeypatch.setattr(transforms_module, "grayscale", spy)

    async with Client(mcp) as client:
        result = await client.call_tool(
            "transform_image", {"image_path": str(source), "operation": "grayscale"}
        )

    assert result.is_error is False
    assert threads and threading.get_ident() not in threads


# ------------------------------------------------------------------
# Billed-call limits
# ------------------------------------------------------------------


def _saving_generate(
    delay: float = 0.0, active: list[str] | None = None, peak: list[int] | None = None
) -> AsyncMock:
    """A fake generate that writes its PNG; records which prompts overlap."""

    async def generate(**kwargs: Any) -> GenerationResult:
        prompt = kwargs["prompt"]
        if active is not None and peak is not None:
            active.append(prompt)
            peak.append(len(set(active)))
        try:
            await asyncio.sleep(delay)
            _png(Path(kwargs["output_path"]))
            return GenerationResult(success=True, output="ok")
        finally:
            if active is not None:
                active.remove(prompt)

    return AsyncMock(side_effect=generate)


def _limit_hit(result: CallToolResult) -> dict[str, Any]:
    payload = _failed(result)
    assert isinstance(payload["retry_after_seconds"], int)
    assert payload["retry_after_seconds"] > 0
    return payload


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_unit_limit_returns_an_error_result(
    mode: str, output_config: Config, fake_client: Mock
) -> None:
    """Over the unit budget: isError with retry_after_seconds, not JSON-RPC."""
    output_config.limits.max_billed_units_per_minute = 2
    fake_client.generate = _saving_generate(delay=0.01)
    async with Client(mcp, mode=mode) as client:
        first = await client.call_tool(
            "generate_image", {"prompt": "one"}, raise_on_error=False
        )
        assert first.is_error is False
        second = await client.call_tool(
            "generate_image",
            {"prompt": "two", "number_of_images": 2},
            raise_on_error=False,
        )
        payload = _limit_hit(second)
        assert payload["message"].startswith("Billed-unit limit reached")
        # Local tools and listing are untouched by the limit.
        cost = await client.call_tool("estimate_cost", {"operation": "generate"})
        assert cost.is_error is False
        assert len(await client.list_tools()) == EXPECTED_TOOLS
    assert fake_client.generate.await_count == 1


@pytest.mark.asyncio
async def test_every_billed_tool_passes_through_the_guard_and_no_local_tool(
    isolated_config: Config,
) -> None:
    """With the budget spent, every billed tool is refused and no local tool.

    Each refusal also conforms to the tool's advertised outputSchema. The
    Python client skips that check on error results, but the specification
    asks it of every structured result, so other clients may not.
    """
    isolated_config.limits.max_billed_units_per_minute = 1
    limiter = server_module.BILLED_CALL_GUARD.limiter
    assert not isinstance(limiter.charge("seed", 1, 1), server_module.Refusal)
    async with Client(mcp) as client:
        schemas = {tool.name: tool.output_schema for tool in await client.list_tools()}
        for name in TOOL_CATALOG:
            result = await client.call_tool(name, {}, raise_on_error=False)
            payload = result.structured_content
            refused = payload is not None and "limit reached" in str(
                payload.get("message")
            )
            assert refused == (name in BILLED_TOOLS), name
            if refused:
                assert payload is not None
                assert result.is_error is True, name
                assert "retry_after_seconds" in payload, name
                jsonschema.validate(payload, schemas[name])
    assert limiter.units_in_window() == 1


@pytest.mark.asyncio
async def test_call_over_the_whole_budget_carries_null_retry_after(
    isolated_config: Config, fake_client: Mock
) -> None:
    """Waiting cannot help: the key is still present, set to null."""
    isolated_config.limits.max_billed_units_per_minute = 2
    async with Client(mcp) as client:
        result = await client.call_tool(
            "generate_image",
            {"prompt": "too many", "number_of_images": 3},
            raise_on_error=False,
        )
        payload = _failed(result)
        assert payload["retry_after_seconds"] is None
        assert payload["message"].startswith("Billed-unit limit reached")
        schema = {t.name: t.output_schema for t in await client.list_tools()}[
            "generate_image"
        ]
        jsonschema.validate(payload, schema)
    fake_client.generate.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [1, 2])
async def test_concurrency_limit_counts_tool_calls(
    limit: int, output_config: Config, fake_client: Mock
) -> None:
    """With one slot, two generate_image calls run one after the other.

    Each call renders two images in parallel, so the fake API sees overlap
    inside one call either way; the check counts distinct calls (prompts).
    """
    output_config.limits.max_concurrent_billed_calls = limit
    active: list[str] = []
    peak: list[int] = []
    fake_client.generate = _saving_generate(delay=0.1, active=active, peak=peak)
    async with Client(mcp) as client:
        results = await asyncio.gather(
            *(
                client.call_tool(
                    "generate_image", {"prompt": prompt, "number_of_images": 2}
                )
                for prompt in ("first", "second")
            )
        )
    assert all(result.is_error is False for result in results)
    assert max(peak) == limit
    assert fake_client.generate.await_count == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_no_free_slot_is_an_error_and_refunds_units(
    mode: str,
    output_config: Config,
    fake_client: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call that waits past SLOT_WAIT_SEC fails and its units are returned."""
    output_config.limits.max_concurrent_billed_calls = 1
    monkeypatch.setattr(server_module, "SLOT_WAIT_SEC", 0.1)
    release = asyncio.Event()

    async def held(**kwargs: Any) -> GenerationResult:
        await release.wait()
        _png(Path(kwargs["output_path"]))
        return GenerationResult(success=True, output="ok")

    fake_client.generate = AsyncMock(side_effect=held)
    limiter = server_module.BILLED_CALL_GUARD.limiter
    async with Client(mcp, mode=mode) as client:
        running = asyncio.create_task(
            client.call_tool("generate_image", {"prompt": "slow"})
        )
        while limiter.active_calls == 0:
            await asyncio.sleep(0.01)
        refused = await client.call_tool(
            "batch_generate", {"prompts": ["a", "b", "c"]}, raise_on_error=False
        )
        payload = _limit_hit(refused)
        assert payload["message"].startswith("Concurrent billed-call limit reached")
        assert limiter.units_in_window() == 1
        templates = await client.call_tool("list_templates", {})
        assert templates.is_error is False
        release.set()
        assert (await running).is_error is False
    assert limiter.active_calls == 0


@pytest.mark.asyncio
async def test_zero_turns_both_limits_off(
    output_config: Config, fake_client: Mock
) -> None:
    output_config.limits.max_concurrent_billed_calls = 0
    output_config.limits.max_billed_units_per_minute = 0
    fake_client.generate = _saving_generate()
    async with Client(mcp) as client:
        for index in range(20):
            result = await client.call_tool(
                "generate_image", {"prompt": f"p{index}", "number_of_images": 4}
            )
            assert result.is_error is False


@pytest.mark.asyncio
async def test_server_info_reports_limits(isolated_config: Config) -> None:
    async with Client(mcp) as client:
        result = await client.call_tool("get_server_info", {})
    assert result.structured_content is not None
    limits = result.structured_content["limits"]
    assert limits["max_concurrent_billed_calls"] == 4
    assert limits["max_billed_units_per_minute"] == 60
    assert "second of video" in limits["unit"]


# ------------------------------------------------------------------
# Optional resource_link blocks (PIXELFORGE_RESOURCE_LINKS)
# ------------------------------------------------------------------

FILE_TOOLS = {
    *OUTPUT_TOOLS,
    "batch_generate",
    "generate_svg",
    "decompose_layers",
    "segment_objects",
}


def test_catalog_marks_every_file_tool() -> None:
    assert set(file_tools()) == FILE_TOOLS


def _rendering(**data: Any) -> AsyncMock:
    """A fake billed call that writes its output: a PNG, or bytes for video."""

    async def render(**kwargs: Any) -> GenerationResult:
        out = Path(kwargs["output_path"])
        if out.suffix == ".png":
            write_image(out)
            return GenerationResult(success=True, output="ok", data={})
        out.write_bytes(b"video bytes")
        return GenerationResult(
            success=True, output="ok", data={"video_path": str(out), **data}
        )

    return AsyncMock(side_effect=render)


def _text_and_links(result: CallToolResult) -> list[ResourceLink]:
    """Assert the JSON text block comes first and equals structuredContent."""
    assert result.is_error is False, result.structured_content
    first = result.content[0]
    assert isinstance(first, TextContent)
    assert json.loads(first.text) == result.structured_content
    links = result.content[1:]
    assert all(isinstance(link, ResourceLink) for link in links)
    return [link for link in links if isinstance(link, ResourceLink)]


def _assert_link(link: ResourceLink, mime_type: str) -> Path:
    uri = str(link.uri)
    assert uri.startswith("file://")
    path = Path(uri.removeprefix("file://"))
    assert path.is_absolute() and path.is_file()
    assert link.name == path.name
    assert link.mime_type == mime_type
    assert link.size == path.stat().st_size
    return path


async def _generate_two(mode: str) -> CallToolResult:
    async with Client(mcp, mode=mode) as client:
        return await client.call_tool(
            "generate_image", {"prompt": "a red bicycle", "number_of_images": 2}
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_resource_links_off_by_default(
    mode: str, output_config: Config, fake_client: Mock
) -> None:
    """Without the flag a file tool returns only the JSON text block."""
    fake_client.generate = _rendering()
    result = await _generate_two(mode)
    assert _text_and_links(result) == []
    assert len(result.content) == 1
    assert len(result.structured_content["images"]) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("value", ["0", "false", "", "off"])
async def test_resource_links_stay_off_for_false_values(
    mode: str,
    value: str,
    output_config: Config,
    fake_client: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(RESOURCE_LINKS_ENV, value)
    fake_client.generate = _rendering()
    result = await _generate_two(mode)
    assert len(result.content) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_generate_image_links_each_saved_image(
    mode: str,
    output_config: Config,
    fake_client: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the flag on: [text, link, link], structuredContent unchanged."""
    fake_client.generate = _rendering()
    plain = (await _generate_two(mode)).structured_content
    monkeypatch.setenv(RESOURCE_LINKS_ENV, "1")
    result = await _generate_two(mode)
    links = _text_and_links(result)
    assert len(links) == 2
    payload = result.structured_content
    assert payload is not None
    assert [str(_assert_link(link, "image/png")) for link in links] == [
        image["path"] for image in payload["images"]
    ]
    assert plain is not None
    without_paths = [
        {k: v for k, v in image.items() if k != "path"} for image in payload["images"]
    ]
    assert without_paths == [
        {k: v for k, v in image.items() if k != "path"} for image in plain["images"]
    ]
    # Only the paths and the per-call generation_id differ between the calls.
    varying = ("images", "generation_id")
    assert {k: v for k, v in payload.items() if k not in varying} == {
        k: v for k, v in plain.items() if k not in varying
    }
    assert payload["generation_id"] != plain["generation_id"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_resource_links_leave_the_output_schema_alone(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with Client(mcp, mode=mode) as client:
        before = {t.name: t.output_schema for t in await client.list_tools()}
    monkeypatch.setenv(RESOURCE_LINKS_ENV, "true")
    async with Client(mcp, mode=mode) as client:
        after = {t.name: t.output_schema for t in await client.list_tools()}
    assert before == after
    assert all(schema is not None for schema in after.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", sorted(OUTPUT_TOOLS))
async def test_every_output_tool_links_its_file(
    tool: str,
    output_config: Config,
    fake_client: Mock,
    input_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    method, ext = OUTPUT_TOOLS[tool]
    if method:
        setattr(fake_client, method, _rendering())
    monkeypatch.setenv(RESOURCE_LINKS_ENV, "yes")
    args = _output_tool_args(tool, input_dir)
    for mode in MODES:
        async with Client(mcp, mode=mode) as client:
            result = await client.call_tool(tool, args, raise_on_error=False)
        links = _text_and_links(result)
        assert len(links) == 1, mode
        mime_type = "video/mp4" if ext == ".mp4" else "image/png"
        path = _assert_link(links[0], mime_type)
        assert path.parent == output_config.storage.output_dir.resolve()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_batch_links_only_saved_images(
    mode: str,
    output_config: Config,
    fake_client: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def generate(**kwargs: Any) -> GenerationResult:
        if kwargs["prompt"] == "fails":
            return _quota_failure()
        _png(Path(kwargs["output_path"]))
        return GenerationResult(success=True, output="ok")

    fake_client.generate = AsyncMock(side_effect=generate)
    monkeypatch.setenv(RESOURCE_LINKS_ENV, "1")
    async with Client(mcp, mode=mode) as client:
        result = await client.call_tool(
            "batch_generate", {"prompts": ["one", "fails", "three"]}
        )
    links = _text_and_links(result)
    payload = result.structured_content
    assert payload is not None
    saved = [r["output_path"] for r in payload["results"] if r["success"]]
    assert len(saved) == 2
    assert [str(_assert_link(link, "image/png")) for link in links] == saved


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_failed_call_gets_no_links(
    mode: str,
    output_config: Config,
    fake_client: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_client.generate = AsyncMock(return_value=_quota_failure())
    monkeypatch.setenv(RESOURCE_LINKS_ENV, "1")
    async with Client(mcp, mode=mode) as client:
        result = await client.call_tool(
            "generate_image", {"prompt": "a red bicycle"}, raise_on_error=False
        )
    _failed(result)
    assert len(result.content) == 1


@pytest.mark.asyncio
async def test_video_in_cloud_storage_only_gets_no_link(
    output_config: Config,
    fake_client: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A video that only went to a gs:// URI has no local file to link."""
    fake_client.generate_video = AsyncMock(
        return_value=GenerationResult(
            success=True,
            output="ok",
            data={
                "video_path": str(output_config.storage.output_dir / "gone.mp4"),
                "video_uri": "gs://bucket/clip.mp4",
            },
        )
    )
    monkeypatch.setenv(RESOURCE_LINKS_ENV, "1")
    async with Client(mcp) as client:
        result = await client.call_tool("generate_video", {"prompt": "a red bicycle"})
    assert _text_and_links(result) == []
    assert result.structured_content["video_uri"] == "gs://bucket/clip.mp4"


@pytest.mark.asyncio
async def test_tools_without_files_get_no_links(
    isolated_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(RESOURCE_LINKS_ENV, "1")
    async with Client(mcp) as client:
        result = await client.call_tool("get_server_info", {})
    assert len(result.content) == 1


def _closable_api_client() -> Mock:
    """A cached API client stand-in whose aclose can be checked."""
    api_client = Mock(spec=ImagenAPIClient)
    api_client.aclose = AsyncMock()
    return api_client


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["auto", "legacy"])
async def test_lifespan_closes_cached_api_client(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Session teardown closes the cached API client and forgets it."""
    api_client = _closable_api_client()
    monkeypatch.setattr(server_module, "_client", api_client)

    async with Client(mcp, mode=mode):
        api_client.aclose.assert_not_awaited()

    api_client.aclose.assert_awaited_once()
    assert server_module._client is None


@pytest.mark.asyncio
async def test_lifespan_without_client_builds_none(
    isolated_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no API client created, teardown creates none and needs no credentials."""
    monkeypatch.setattr(server_module, "_client", None)
    build = Mock(side_effect=AssertionError("get_api_client called"))
    monkeypatch.setattr(server_module, "get_api_client", build)

    async with Client(mcp) as client:
        await client.list_tools()

    build.assert_not_called()
    assert server_module._client is None


@pytest.mark.asyncio
async def test_sequential_sessions_never_reuse_a_closed_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each session ends with no cached client, so the next one builds afresh."""
    first, second = _closable_api_client(), _closable_api_client()
    monkeypatch.setattr(server_module, "_client", first)

    async with Client(mcp):
        pass
    assert server_module._client is None
    first.aclose.assert_awaited_once()

    async with Client(mcp):
        monkeypatch.setattr(server_module, "_client", second)
    assert server_module._client is None
    second.aclose.assert_awaited_once()
    first.aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_teardown_closes_client_built_during_session(
    isolated_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A client built by get_api_client in a session is closed when it ends."""
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setattr(server_module, "_client", None)

    async with Client(mcp):
        built = server_module.get_api_client()
        sdk = built._get_genai_client()
        assert server_module.get_api_client() is built

    assert server_module._client is None
    assert built._genai_client is None
    async with Client(mcp):
        rebuilt = server_module.get_api_client()
        assert rebuilt is not built
        assert rebuilt._get_genai_client() is not sdk
    assert server_module._client is None


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["auto", "legacy"])
async def test_get_server_info_works_without_credentials(
    mode: str, isolated_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Startup, get_server_info and teardown need no credentials."""
    monkeypatch.setattr(server_module, "_client", None)

    async with Client(mcp, mode=mode) as client:
        result = await client.call_tool("get_server_info", {})

    assert result.is_error is False
    assert result.structured_content is not None
    assert result.structured_content["success"] is True
    assert server_module._client is None


@pytest.mark.asyncio
async def test_generate_svg_links_svg_and_preview_and_respects_overwrite(
    output_config: Config,
    fake_client: Mock,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """generate_svg links both image/svg+xml and image/png and refuses clobbering."""
    monkeypatch.setenv(RESOURCE_LINKS_ENV, "1")

    async def fake_svg(**kwargs: Any) -> GenerationResult:
        svg_path = Path(kwargs["svg_path"])
        preview_path = Path(kwargs["preview_path"])
        svg_path.write_bytes(b'<svg xmlns="http://www.w3.org/2000/svg"></svg>')
        write_image(preview_path)
        return GenerationResult(
            success=True,
            output=f"Layered SVG generated at {svg_path}",
            image_paths=[str(preview_path)],
            data={
                "model": "gemini-nano-banana-3",
                "image_size": "2K",
                "svg_path": str(svg_path),
                "svg_size_bytes": svg_path.stat().st_size,
                "preview_path": str(preview_path),
                "svg_fallback_only": False,
            },
        )

    fake_client.generate_svg = AsyncMock(side_effect=fake_svg)
    async with Client(mcp) as client:
        ok_res = await client.call_tool(
            "generate_svg",
            {"prompt": "Jazz poster", "output_filename": "jazz.svg"},
        )
        links = _text_and_links(ok_res)
        assert len(links) == 2
        _assert_link(links[0], "image/svg+xml")
        _assert_link(links[1], "image/png")

        # Second call without overwrite=true fails before calling the API again.
        refused = await client.call_tool(
            "generate_svg",
            {"prompt": "Jazz poster", "output_filename": "jazz.svg"},
            raise_on_error=False,
        )
        assert refused.is_error is True
        assert refused.structured_content is not None
        assert "already exists" in refused.structured_content["message"]
    assert fake_client.generate_svg.await_count == 1


@pytest.mark.asyncio
async def test_decompose_and_segment_refuse_overwrite_before_billing(
    output_config: Config,
    fake_client: Mock,
    input_dir: Path,
    tmp_path: Path,
) -> None:
    """Pre-claimed layer/cutout paths fail before any billed API call."""
    src = write_image(input_dir / "scene.png")
    (tmp_path / "poster_layer_1.png").write_bytes(b"taken")
    (tmp_path / "cut_0.png").write_bytes(b"taken")
    fake_client.decompose_layers = AsyncMock(side_effect=AssertionError("billed"))
    fake_client.segment_objects = AsyncMock(side_effect=AssertionError("billed"))

    async with Client(mcp) as client:
        dec = await client.call_tool(
            "decompose_layers",
            {
                "image_path": str(src),
                "layers": ["gate", "cat"],
                "output_prefix": "poster",
            },
            raise_on_error=False,
        )
        assert dec.is_error is True
        assert "already exists" in (dec.structured_content or {}).get("message", "")

        seg = await client.call_tool(
            "segment_objects",
            {
                "image_path": str(src),
                "objects": ["mug"],
                "output_prefix": "cut",
            },
            raise_on_error=False,
        )
        assert seg.is_error is True
        assert "already exists" in (seg.structured_content or {}).get("message", "")
