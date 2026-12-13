"""Typed tool results: outputSchema, structured content and skill fields.

Every tool advertises the schema of its result model (results.py), every
success validates against it through ``fastmcp.Client`` (which checks
structured content against the listed outputSchema) and through
``jsonschema``, and every field a bundled skill reads exists in that schema.

The advertised schemas are compared with ``fixtures/output_schemas.json``.
After an intended change to a result model, rewrite the fixture with:

    PIXELFORGE_UPDATE_SCHEMAS=1 pytest tests/unit/test_results.py
"""

import json
import os
import re
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

import jsonschema
import pytest
from fastmcp import Client
from mcp.types import CallToolResult

from pixelforge_mcp import config as config_module
from pixelforge_mcp import server as server_module
from pixelforge_mcp.catalog import TOOL_CATALOG
from pixelforge_mcp.config import Config
from pixelforge_mcp.results import RESULT_MODELS, result_schema
from pixelforge_mcp.server import mcp
from pixelforge_mcp.utils import history as history_module
from pixelforge_mcp.utils.api_client import GenerationResult, ImagenAPIClient
from pixelforge_mcp.utils.history import GenerationHistory
from tests.unit.images import write_image

ROOT = Path(__file__).resolve().parents[2]
SKILLS = ROOT / "plugins" / "pixelforge" / "skills"
SCHEMA_FIXTURE = Path(__file__).parent / "fixtures" / "output_schemas.json"
MODES = ["auto", "legacy"]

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
def output_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Config:
    """Config built from an empty tmp_path, writing into tmp_path/out."""
    for name in CREDENTIAL_VARS:
        monkeypatch.delenv(name, raising=False)
    config = Config.load(tmp_path / "config.yaml")
    config.storage.output_dir = tmp_path / "out"
    config.storage.output_dir.mkdir()
    monkeypatch.setattr(config_module, "_config", config)
    return config


@pytest.fixture
def history(output_config: Config, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A real history file in the output directory."""
    log = GenerationHistory(output_config.storage.output_dir)
    monkeypatch.setattr(history_module, "get_history", lambda: log)
    return log


def _image_call(output: str) -> AsyncMock:
    """Client method that writes a real image to output_path."""

    async def call(**kwargs: Any) -> GenerationResult:
        path = Path(kwargs["output_path"])
        write_image(path, fmt="PNG")
        return GenerationResult(
            success=True,
            output=f"{output} at {path}",
            data={"model": "gemini-nano-banana-2.1", "warnings": ["note"]},
        )

    return AsyncMock(side_effect=call)


def _video_call(task: str) -> AsyncMock:
    async def call(**kwargs: Any) -> GenerationResult:
        path = Path(kwargs["output_path"])
        path.write_bytes(b"\x00\x00\x00\x18ftypmp42")
        data: dict[str, Any] = {
            "model": "gemini-omni-1.2-flash",
            "task": task,
            "aspect_ratio": "16:9",
            "resolution": "720p",
            "duration_seconds": 5,
            "video_path": str(path),
            "size_bytes": path.stat().st_size,
        }
        if "video_path" in kwargs:
            data["source_video"] = str(kwargs["video_path"])
        return GenerationResult(success=True, output="Video ready", data=data)

    return AsyncMock(side_effect=call)


def _text_result(**data: Any) -> AsyncMock:
    return AsyncMock(return_value=GenerationResult(success=True, output="", data=data))


@pytest.fixture
def fake_client(monkeypatch: pytest.MonkeyPatch, history: GenerationHistory) -> Mock:
    """API client stand-in with a realistic success for every method."""
    client = Mock()
    client.model_name = "gemini-nano-banana-2.1"
    client.generate = _image_call("Image generated")
    client.edit = _image_call("Image edited")
    client.remove_background = _image_call("Background removed")

    async def upscale(**kwargs: Any) -> GenerationResult:
        write_image(kwargs["output_path"], size=8)
        return GenerationResult(
            success=True,
            output="Image upscaled",
            data={
                "upscale_factor": "x2",
                "model": "gemini-nano-banana-2.1",
                "method": "generative",
                "image_size": "2K",
                "source_size": [4, 4],
                "output_size": [8, 8],
                "image_path": str(kwargs["output_path"]),
                "warnings": [],
            },
        )

    async def advanced_edit(**kwargs: Any) -> GenerationResult:
        write_image(kwargs["output_path"])
        return GenerationResult(
            success=True,
            output="Advanced edit applied",
            data={
                "edit_mode": kwargs["edit_mode"],
                "model": "gemini-nano-banana-2.1",
                "method": "generative",
                "mask_used": False,
                "image_size": "1K",
                "image_path": str(kwargs["output_path"]),
            },
        )

    client.upscale = AsyncMock(side_effect=upscale)
    client.advanced_edit = AsyncMock(side_effect=advanced_edit)

    async def generate_svg(**kwargs: Any) -> GenerationResult:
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
                "image_size": kwargs.get("image_size", "2K"),
                "svg_path": str(svg_path),
                "svg_size_bytes": svg_path.stat().st_size,
                "preview_path": str(preview_path),
                "svg_fallback_only": False,
            },
        )

    async def decompose_layers(**kwargs: Any) -> GenerationResult:
        paths = [Path(p) for p in kwargs["output_paths"]]
        for p in paths:
            write_image(p)
        return GenerationResult(
            success=True,
            output=f"Decomposed image into {len(paths)} layer(s)",
            image_paths=[str(p) for p in paths],
            data={
                "model": "gemini-nano-banana-3",
                "image_size": kwargs.get("image_size", "2K"),
                "layer_count": len(paths),
                "method": "layer_decomposition",
            },
        )

    async def segment_objects(**kwargs: Any) -> GenerationResult:
        paths = [Path(p) for p in kwargs["output_paths"]]
        for p in paths:
            write_image(p)
        return GenerationResult(
            success=True,
            output=f"Segmented {len(paths)} object cutout(s)",
            image_paths=[str(p) for p in paths],
            data={
                "model": "gemini-nano-banana-3",
                "image_size": kwargs.get("image_size", "2K"),
                "background": "transparent",
                "object_count": len(paths),
                "method": "object_segmentation",
            },
        )

    client.generate_svg = AsyncMock(side_effect=generate_svg)
    client.decompose_layers = AsyncMock(side_effect=decompose_layers)
    client.segment_objects = AsyncMock(side_effect=segment_objects)
    client.generate_video = _video_call("generate")
    client.edit_video = _video_call("edit")
    client.analyze = _text_result(analysis="A red square.", image_path="x")
    client.extract_text = _text_result(
        extracted_text="HELLO",
        # Model-generated JSON: a block with an unexpected key, and a bare
        # string the server wraps as {"text": ...}.
        blocks=[{"text": "HELLO", "confidence": "high", "lang": "en"}, "WORLD"],
        raw_response="{}",
    )
    client.detect_objects = _text_result(
        detections=[{"label": "square", "box_2d": [0, 0, 1000, 1000]}],
        count=1,
    )
    client.compare_images = _text_result(analysis="Identical.")
    client.evaluate_image = AsyncMock(
        return_value=GenerationResult(
            success=True,
            output="Evaluated 1 decision question(s)",
            data={
                "model": "gemini-decision-1",
                "answers": {"red": {"type": "noul", "noul": 0.97}},
                "question_count": 1,
                "image_count": 1,
            },
        )
    )
    client.optimize_prompt = _text_result(
        original_prompt="a cat", enhanced_prompt="A tabby cat in soft light."
    )

    async def list_models() -> GenerationResult:
        return await ImagenAPIClient.list_models(Mock())

    client.list_models = list_models
    monkeypatch.setattr(server_module, "get_api_client", lambda: client)
    return client


def _success_calls(inputs: Path) -> list[tuple[str, dict[str, Any]]]:
    """One successful call per tool; get_generation_details is added later."""
    image = write_image(inputs / "in.png")
    second = write_image(inputs / "two.png")
    video = inputs / "in.mp4"
    video.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    return [
        ("generate_image", {"prompt": "a red bicycle", "number_of_images": 2}),
        ("edit_image", {"prompt": "make it blue", "input_image_path": str(image)}),
        ("remove_background", {"image_path": str(image)}),
        ("transform_image", {"image_path": str(image), "operation": "grayscale"}),
        ("upscale_image", {"image_path": str(image)}),
        (
            "advanced_edit",
            {
                "image_path": str(image),
                "prompt": "watercolor",
                "edit_mode": "style_transfer",
            },
        ),
        ("generate_svg", {"prompt": "minimalist jazz festival poster"}),
        (
            "decompose_layers",
            {"image_path": str(image), "layers": ["foreground subject", "title"]},
        ),
        (
            "segment_objects",
            {"image_path": str(image), "objects": ["red espresso machine"]},
        ),
        ("batch_generate", {"prompts": ["one", "two"]}),
        ("generate_video", {"prompt": "a red bicycle"}),
        ("edit_video", {"video_path": str(video), "prompt": "make it blue"}),
        ("analyze_image", {"image_path": str(image)}),
        ("extract_text", {"image_path": str(image)}),
        ("detect_objects", {"image_path": str(image)}),
        ("compare_images", {"image_paths": [str(image), str(second)]}),
        (
            "evaluate_image",
            {
                "image_paths": [str(image)],
                "questions": {"red": {"type": "noul", "instructions": "Is it red?"}},
            },
        ),
        ("optimize_prompt", {"prompt": "a cat"}),
        ("list_templates", {}),
        ("apply_template", {"template_name": "product_hero", "subject": "a watch"}),
        ("estimate_cost", {"operation": "generate"}),
        ("estimate_cost", {"operation": "generate", "model": "gemini-3-pro-image"}),
        ("list_available_models", {}),
        ("get_server_info", {}),
        ("list_history", {}),
    ]


async def _tool_schemas() -> dict[str, dict[str, Any]]:
    async with Client(mcp) as client:
        return {t.name: t.output_schema or {} for t in await client.list_tools()}


def _assert_conforms(
    name: str, result: CallToolResult, schemas: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    assert result.is_error is False, (name, result.structured_content)
    payload = result.structured_content
    assert payload is not None, name
    jsonschema.validate(payload, schemas[name])
    assert payload["success"] is True, name
    assert isinstance(payload["message"], str) and payload["message"], name
    return payload


# ------------------------------------------------------------------
# Advertised schemas
# ------------------------------------------------------------------


def test_every_tool_has_a_result_model() -> None:
    assert set(RESULT_MODELS) == set(TOOL_CATALOG)


@pytest.mark.asyncio
async def test_every_tool_lists_its_result_schema() -> None:
    """Each listed outputSchema is the tool's result model, fully inlined."""
    schemas = await _tool_schemas()
    assert set(schemas) == set(TOOL_CATALOG)
    for name, schema in schemas.items():
        assert schema == result_schema(name), name
        assert schema["type"] == "object", name
        assert {"success", "message"} <= set(schema["required"]), name
        assert set(schema["required"]) == {"success", "message"}, name
        text = json.dumps(schema)
        assert "$ref" not in text and "$defs" not in text, name


@pytest.mark.asyncio
async def test_output_schemas_match_fixture() -> None:
    """A result model change is deliberate: it also updates the fixture."""
    schemas = await _tool_schemas()
    if os.environ.get("PIXELFORGE_UPDATE_SCHEMAS") == "1":
        SCHEMA_FIXTURE.write_text(
            json.dumps(schemas, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    expected = json.loads(SCHEMA_FIXTURE.read_text(encoding="utf-8"))
    assert schemas == expected


@pytest.mark.asyncio
async def test_failure_payload_also_conforms() -> None:
    """{success: false, message} and a billed-call refusal fit every schema."""
    for name, schema in (await _tool_schemas()).items():
        jsonschema.validate({"success": False, "message": "quota"}, schema)
        for retry_after in (23, None):
            jsonschema.validate(
                {
                    "success": False,
                    "message": "limit reached",
                    "retry_after_seconds": retry_after,
                },
                schema,
            )


# ------------------------------------------------------------------
# Results through the protocol
# ------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_every_success_validates(
    mode: str, fake_client: Mock, tmp_path: Path
) -> None:
    """Every tool's success passes the client's own outputSchema check."""
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    schemas = await _tool_schemas()
    called: set[str] = set()
    payloads: dict[str, dict[str, Any]] = {}
    async with Client(mcp, mode=mode) as client:
        for name, args in _success_calls(inputs):
            result = await client.call_tool(name, args, raise_on_error=False)
            payloads[name] = _assert_conforms(name, result, schemas)
            called.add(name)
        entry_id = payloads["list_history"]["entries"][0]["id"]
        result = await client.call_tool(
            "get_generation_details", {"generation_id": entry_id}
        )
        payloads["get_generation_details"] = _assert_conforms(
            "get_generation_details", result, schemas
        )
        called.add("get_generation_details")
    assert called == set(TOOL_CATALOG)

    # Image tools: images[] everywhere, output_path kept where it was.
    for name in (
        "generate_image",
        "edit_image",
        "remove_background",
        "transform_image",
        "upscale_image",
        "advanced_edit",
    ):
        images = payloads[name]["images"]
        assert images and Path(images[0]["path"]).is_file(), name
        assert images[0]["mime_type"] == "image/png", name
    assert len(payloads["generate_image"]["images"]) == 2
    for name in ("transform_image", "upscale_image", "advanced_edit"):
        assert payloads[name]["output_path"] == payloads[name]["images"][0]["path"]
    assert payloads["transform_image"]["size_bytes"] == (
        payloads["transform_image"]["images"][0]["size_bytes"]
    )
    assert "output_path" not in payloads["generate_image"]

    # Lenient model JSON: extra keys survive, bare strings become objects.
    assert payloads["extract_text"]["blocks"] == [
        {"text": "HELLO", "confidence": "high", "lang": "en"},
        {"text": "WORLD"},
    ]
    assert payloads["detect_objects"]["count"] == 1
    assert payloads["evaluate_image"]["answers"]["red"]["noul"] == 0.97

    # Both estimate_cost shapes carry estimates[].
    assert payloads["estimate_cost"]["estimates"][0]["model"] == "gemini-3-pro-image"

    # get_generation_details keeps the entry under "entry" and the legacy
    # flattened keys, without letting the entry's success replace the tool's.
    details = payloads["get_generation_details"]
    assert details["entry"]["id"] == entry_id
    assert details["id"] == entry_id
    assert details["tool"] == details["entry"]["tool"]

    videos = payloads["generate_video"], payloads["edit_video"]
    for video in videos:
        assert Path(video["video_path"]).is_file()
    assert payloads["edit_video"]["source_video"].endswith("in.mp4")


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_billed_failures_are_error_results(
    mode: str, fake_client: Mock, tmp_path: Path
) -> None:
    """A failed API call is isError with {success: false, message}."""
    failure = AsyncMock(
        return_value=GenerationResult(success=False, output="", error="quota")
    )
    for method in (
        "generate",
        "edit",
        "remove_background",
        "upscale",
        "advanced_edit",
        "generate_svg",
        "decompose_layers",
        "segment_objects",
        "generate_video",
        "edit_video",
        "analyze",
        "extract_text",
        "detect_objects",
        "compare_images",
        "evaluate_image",
        "optimize_prompt",
    ):
        setattr(fake_client, method, failure)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    billed = {name for name, info in TOOL_CATALOG.items() if info.billed}
    seen: set[str] = set()
    async with Client(mcp, mode=mode) as client:
        for name, args in _success_calls(inputs):
            if name not in billed:
                continue
            result = await client.call_tool(name, args, raise_on_error=False)
            assert result.is_error is True, name
            payload = result.structured_content
            assert payload is not None, name
            assert payload["success"] is False, name
            # generate_image keeps per-image reasons in errors[].
            assert "quota" in json.dumps(payload), name
            seen.add(name)
    assert seen == billed


# ------------------------------------------------------------------
# Missing output files
# ------------------------------------------------------------------


def _claims_success(**kwargs: Any) -> GenerationResult:
    """A client result that says it saved a file it never wrote."""
    return GenerationResult(success=True, output="Image generated")


@pytest.mark.asyncio
async def test_missing_file_is_reported_not_dropped(
    fake_client: Mock, tmp_path: Path
) -> None:
    write_image(tmp_path / "in.png")
    fake_client.edit = AsyncMock(side_effect=_claims_success)
    async with Client(mcp) as client:
        result = await client.call_tool(
            "edit_image",
            {"prompt": "blue", "input_image_path": str(tmp_path / "in.png")},
            raise_on_error=False,
        )
    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["message"].startswith(
        "Output file missing after a successful call: "
    )


@pytest.mark.asyncio
async def test_missing_file_in_multi_image_is_a_partial_failure(
    fake_client: Mock,
) -> None:
    written = _image_call("Image generated")
    outcomes = iter([True, False])

    async def generate(**kwargs: Any) -> GenerationResult:
        if next(outcomes):
            result: GenerationResult = await written(**kwargs)
            return result
        return _claims_success()

    fake_client.generate = AsyncMock(side_effect=generate)
    async with Client(mcp) as client:
        result = await client.call_tool(
            "generate_image", {"prompt": "a red bicycle", "number_of_images": 2}
        )
    payload = result.structured_content
    assert payload is not None
    assert payload["partial_failure"] is True
    assert len(payload["images"]) == 1
    assert payload["errors"][0].startswith("Output file missing")


@pytest.mark.asyncio
async def test_missing_file_fails_the_batch_item(fake_client: Mock) -> None:
    written = _image_call("Image generated")

    async def generate(**kwargs: Any) -> GenerationResult:
        if kwargs["prompt"] == "lost":
            return _claims_success()
        result: GenerationResult = await written(**kwargs)
        return result

    fake_client.generate = AsyncMock(side_effect=generate)
    async with Client(mcp) as client:
        result = await client.call_tool("batch_generate", {"prompts": ["ok", "lost"]})
    payload = result.structured_content
    assert payload is not None
    assert payload["succeeded"] == 1
    lost = payload["results"][1]
    assert lost["success"] is False
    assert lost["output_path"] is None
    assert lost["error"].startswith("Output file missing")


@pytest.mark.asyncio
async def test_missing_video_file_is_an_error(fake_client: Mock) -> None:
    async def generate_video(**kwargs: Any) -> GenerationResult:
        return GenerationResult(
            success=True,
            output="Video ready",
            data={"model": "m", "task": "generate", "video_path": "/nope.mp4"},
        )

    fake_client.generate_video = AsyncMock(side_effect=generate_video)
    async with Client(mcp) as client:
        result = await client.call_tool(
            "generate_video", {"prompt": "a red bicycle"}, raise_on_error=False
        )
    assert result.is_error is True
    assert result.structured_content is not None
    assert "/nope.mp4" in result.structured_content["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "method"),
    [("edit_image", "edit"), ("remove_background", "remove_background")],
)
async def test_missing_image_file_is_logged_as_a_failure(
    fake_client: Mock,
    history: GenerationHistory,
    tmp_path: Path,
    tool: str,
    method: str,
) -> None:
    image = write_image(tmp_path / "in.png")
    setattr(fake_client, method, AsyncMock(side_effect=_claims_success))
    args: dict[str, Any] = (
        {"prompt": "blue", "input_image_path": str(image)}
        if tool == "edit_image"
        else {"image_path": str(image)}
    )
    async with Client(mcp) as client:
        result = await client.call_tool(tool, args, raise_on_error=False)
    assert result.is_error is True
    _assert_logged_failure(history, result, tool, "Output file missing")


def _assert_logged_failure(
    history: GenerationHistory, result: Any, tool: str, error: str
) -> None:
    """The failed call is one history entry with no output paths."""
    (entry,) = history.list_entries(tool_filter=tool)
    assert entry["success"] is False
    assert entry["output_paths"] == []
    assert entry["error"].startswith(error)
    assert result.structured_content["generation_id"] == entry["id"]


@pytest.mark.asyncio
async def test_missing_transform_file_is_logged_as_a_failure(
    fake_client: Mock,
    history: GenerationHistory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = write_image(tmp_path / "in.png")
    monkeypatch.setattr(ImagenAPIClient, "_save_image", staticmethod(Mock()))
    async with Client(mcp) as client:
        result = await client.call_tool(
            "transform_image",
            {"image_path": str(image), "operation": "grayscale"},
            raise_on_error=False,
        )
    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["message"].startswith("Output file missing")
    _assert_logged_failure(history, result, "transform_image", "Output file missing")


def _lost_video(**kwargs: Any) -> GenerationResult:
    return GenerationResult(
        success=True,
        output="Video ready",
        data={"model": "m", "task": "generate", "video_path": "/nope.mp4"},
    )


@pytest.mark.asyncio
async def test_missing_video_file_is_logged_as_a_failure(
    fake_client: Mock, history: GenerationHistory, tmp_path: Path
) -> None:
    video = tmp_path / "in.mp4"
    video.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    fake_client.generate_video = AsyncMock(side_effect=_lost_video)
    fake_client.edit_video = AsyncMock(side_effect=_lost_video)
    async with Client(mcp) as client:
        generated = await client.call_tool(
            "generate_video", {"prompt": "a red bicycle"}, raise_on_error=False
        )
        edited = await client.call_tool(
            "edit_video",
            {"video_path": str(video), "prompt": "make it blue"},
            raise_on_error=False,
        )
    assert generated.is_error is True
    assert edited.is_error is True
    _assert_logged_failure(history, generated, "generate_video", "Output file missing")
    _assert_logged_failure(history, edited, "edit_video", "Output file missing")


@pytest.mark.asyncio
async def test_video_kept_only_at_uri_logs_the_uri(
    fake_client: Mock, history: GenerationHistory
) -> None:
    async def generate_video(**kwargs: Any) -> GenerationResult:
        result = _lost_video()
        assert result.data is not None
        result.data["video_uri"] = "gs://bucket/clip.mp4"
        return result

    fake_client.generate_video = AsyncMock(side_effect=generate_video)
    async with Client(mcp) as client:
        result = await client.call_tool("generate_video", {"prompt": "a red bicycle"})
    assert result.structured_content is not None
    assert "video_path" not in result.structured_content
    entries = history.list_entries()
    assert len(entries) == 1
    assert entries[0]["output_paths"] == ["gs://bucket/clip.mp4"]
    assert entries[0]["success"] is True
    assert entries[0]["model"] == "m"
    assert result.structured_content["generation_id"] == entries[0]["id"]


@pytest.mark.asyncio
async def test_batch_item_from_an_exception_has_every_key(fake_client: Mock) -> None:
    written = _image_call("Image generated")

    async def generate(**kwargs: Any) -> GenerationResult:
        if kwargs["prompt"] == "boom":
            raise RuntimeError("quota")
        result: GenerationResult = await written(**kwargs)
        return result

    fake_client.generate = AsyncMock(side_effect=generate)
    async with Client(mcp) as client:
        result = await client.call_tool("batch_generate", {"prompts": ["ok", "boom"]})
    payload = result.structured_content
    assert payload is not None
    ok_item, failed = payload["results"]
    assert set(ok_item) == set(failed)
    assert failed["success"] is False
    assert failed["output_path"] is None
    assert failed["error"] == "quota"


# ------------------------------------------------------------------
# Fields the bundled skills read
# ------------------------------------------------------------------

# (skill file, tool, text quoted in the skill, schema path). A path step
# into a list goes to its items; "*" is a map value.
SKILL_FIELDS: list[tuple[str, str, str, str]] = [
    ("pixelforge-analyze/SKILL.md", "evaluate_image", "answers[qid]", "answers.*"),
    ("pixelforge-analyze/SKILL.md", "evaluate_image", "noul", "answers.*.noul"),
    ("pixelforge-analyze/SKILL.md", "evaluate_image", "choice", "answers.*.choice"),
    ("pixelforge-analyze/SKILL.md", "evaluate_image", "score", "answers.*.score"),
    (
        "pixelforge-analyze/SKILL.md",
        "evaluate_image",
        "confidence",
        "answers.*.confidence",
    ),
    (
        "pixelforge-analyze/SKILL.md",
        "evaluate_image",
        "probabilities",
        "answers.*.probabilities",
    ),
    ("pixelforge-analyze/SKILL.md", "analyze_image", "analysis", "analysis"),
    ("pixelforge-analyze/SKILL.md", "extract_text", "text", "text"),
    ("pixelforge-analyze/SKILL.md", "extract_text", "blocks", "blocks"),
    ("pixelforge-analyze/SKILL.md", "extract_text", "blocks[].text", "blocks.text"),
    (
        "pixelforge-analyze/SKILL.md",
        "extract_text",
        "blocks[].confidence",
        "blocks.confidence",
    ),
    (
        "pixelforge-analyze/SKILL.md",
        "detect_objects",
        "detections[].label",
        "detections.label",
    ),
    (
        "pixelforge-analyze/SKILL.md",
        "detect_objects",
        "detections[].box_2d",
        "detections.box_2d",
    ),
    (
        "pixelforge-analyze/SKILL.md",
        "detect_objects",
        "detections[].confidence",
        "detections.confidence",
    ),
    ("pixelforge-analyze/SKILL.md", "detect_objects", "detections", "detections"),
    ("pixelforge-analyze/SKILL.md", "detect_objects", "count", "count"),
    ("pixelforge-analyze/SKILL.md", "compare_images", "comparison", "comparison"),
    ("pixelforge-analyze/SKILL.md", "analyze_image", "message", "message"),
    ("pixelforge-analyze/SKILL.md", "analyze_image", "success: false", "success"),
    (
        "pixelforge-analyze/SKILL.md",
        "list_available_models",
        "analysis_models[].pricing_per_1m_tokens",
        "analysis_models",
    ),
    (
        "pixelforge-analyze/references/alt-text.md",
        "estimate_cost",
        "unit_cost_usd",
        "unit_cost_usd",
    ),
    (
        "pixelforge-analyze/references/alt-text.md",
        "estimate_cost",
        "number_of_images",
        "number_of_images",
    ),
    ("pixelforge-setup/SKILL.md", "get_server_info", "backend.name", "backend.name"),
    (
        "pixelforge-setup/SKILL.md",
        "get_server_info",
        "backend.project_id",
        "backend.project_id",
    ),
    (
        "pixelforge-setup/SKILL.md",
        "get_server_info",
        "backend.location",
        "backend.location",
    ),
    (
        "pixelforge-setup/SKILL.md",
        "get_server_info",
        "storage.output_directory",
        "storage.output_directory",
    ),
    (
        "pixelforge-setup/SKILL.md",
        "get_server_info",
        "storage.allowed_input_dirs",
        "storage.allowed_input_dirs",
    ),
    (
        "pixelforge-setup/SKILL.md",
        "get_server_info",
        "server.version",
        "server.version",
    ),
    ("pixelforge-setup/SKILL.md", "optimize_prompt", "message", "message"),
    (
        "pixelforge-diagrams/SKILL.md",
        "generate_image",
        "images[0].path",
        "images.path",
    ),
    ("pixelforge-diagrams/SKILL.md", "extract_text", "text", "text"),
    ("pixelforge-diagrams/SKILL.md", "extract_text", "blocks", "blocks"),
    (
        "pixelforge-diagrams/references/prompt-patterns.md",
        "extract_text",
        "blocks",
        "blocks",
    ),
    (
        "pixelforge-generate/SKILL.md",
        "optimize_prompt",
        "enhanced_prompt",
        "enhanced_prompt",
    ),
    ("pixelforge-generate/SKILL.md", "generate_image", "images[].path", "images.path"),
    ("pixelforge-generate/SKILL.md", "generate_image", "warnings", "warnings"),
    (
        "pixelforge-characters/SKILL.md",
        "generate_image",
        "images[0].path",
        "images.path",
    ),
    ("pixelforge-characters/SKILL.md", "edit_image", "images[0].path", "images.path"),
    (
        "pixelforge-characters/SKILL.md",
        "transform_image",
        "output_path",
        "output_path",
    ),
    (
        "pixelforge-characters/SKILL.md",
        "advanced_edit",
        "output_path",
        "output_path",
    ),
    ("pixelforge-edit/references/edit-prompts.md", "extract_text", "text", "text"),
    (
        "pixelforge-setup/references/credentials.md",
        "get_server_info",
        "backend.name",
        "backend.name",
    ),
    (
        "pixelforge-setup/references/credentials.md",
        "get_server_info",
        "backend.project_id",
        "backend.project_id",
    ),
    (
        "pixelforge-setup/references/credentials.md",
        "get_server_info",
        "backend.location",
        "backend.location",
    ),
    (
        "pixelforge-setup/references/credentials.md",
        "get_server_info",
        "vertex_ai.enabled",
        "vertex_ai.enabled",
    ),
    (
        "pixelforge-setup/references/credentials.md",
        "get_server_info",
        "vertex_ai.active",
        "vertex_ai.active",
    ),
    (
        "pixelforge-setup/references/credentials.md",
        "get_server_info",
        "storage.output_directory",
        "storage.output_directory",
    ),
    (
        "pixelforge-setup/references/credentials.md",
        "get_server_info",
        "storage.allowed_input_dirs",
        "storage.allowed_input_dirs",
    ),
    (
        "pixelforge-setup/references/credentials.md",
        "get_server_info",
        "server.version",
        "server.version",
    ),
    (
        "pixelforge-characters/SKILL.md",
        "generate_image",
        "details.reference_images_count",
        "details",
    ),
    ("pixelforge-web-assets/SKILL.md", "detect_objects", "box_2d", "detections.box_2d"),
]


def _non_null(schema: dict[str, Any]) -> dict[str, Any]:
    """The non-null branch of an Optional field."""
    for branch in schema.get("anyOf", []):
        if branch.get("type") != "null":
            return dict(branch)
    return schema


def _resolve(schema: dict[str, Any], path: str) -> dict[str, Any]:
    node = schema
    for step in path.split("."):
        node = _non_null(node)
        if node.get("type") == "array":
            node = _non_null(node["items"])
        if step == "*":
            node = node["additionalProperties"]
        else:
            node = node["properties"][step]
    return node


@pytest.mark.asyncio
async def test_skill_fields_exist_in_schemas() -> None:
    schemas = await _tool_schemas()
    for skill, tool, quoted, path in SKILL_FIELDS:
        text = (SKILLS / skill).read_text(encoding="utf-8")
        assert f"`{quoted}`" in text, (skill, quoted)
        try:
            _resolve(schemas[tool], path)
        except KeyError as e:
            pytest.fail(f"{skill}: {tool} has no field {path} ({e})")


# Backticked references in the skills that look like dotted or indexed
# result fields but are not: file names and an error-message placeholder.
NOT_RESULT_FIELDS = {"prompts[<i>]"}
_FIELD_REF = re.compile(
    r"`([a-z_][a-z0-9_]*(?:\[[^\]`]*\])?(?:\.[a-z_][a-z0-9_]*(?:\[[^\]`]*\])?)*)`"
)
_FILE_NAME = re.compile(r"\.(?:md|json|ya?ml|py|txt|png|jpe?g|webp|ico|svg|mp4)$")


def test_every_skill_field_reference_is_checked() -> None:
    covered = {(skill, quoted) for skill, _, quoted, _ in SKILL_FIELDS}
    unchecked: list[tuple[str, str]] = []
    for path in sorted(SKILLS.rglob("*.md")):
        skill = path.relative_to(SKILLS).as_posix()
        for ref in _FIELD_REF.findall(path.read_text(encoding="utf-8")):
            if "." not in ref and "[" not in ref:
                continue
            if _FILE_NAME.search(ref) or ref in NOT_RESULT_FIELDS:
                continue
            if (skill, ref) not in covered:
                unchecked.append((skill, ref))
    assert not unchecked, f"add these to SKILL_FIELDS: {sorted(set(unchecked))}"


# ------------------------------------------------------------------
# History: every call of a tool that writes files returns generation_id
# ------------------------------------------------------------------

HISTORY_TOOLS = sorted(name for name, info in TOOL_CATALOG.items() if info.writes_files)

# The client method each billed file tool calls.
FILE_TOOL_METHODS = {
    "generate_image": "generate",
    "edit_image": "edit",
    "remove_background": "remove_background",
    "upscale_image": "upscale",
    "advanced_edit": "advanced_edit",
    "generate_svg": "generate_svg",
    "decompose_layers": "decompose_layers",
    "segment_objects": "segment_objects",
    "batch_generate": "generate",
    "generate_video": "generate_video",
    "edit_video": "edit_video",
}


def _file_tool_calls(inputs: Path) -> list[tuple[str, dict[str, Any]]]:
    return [(n, a) for n, a in _success_calls(inputs) if n in HISTORY_TOOLS]


def _generation_ids(payload: dict[str, Any]) -> list[str]:
    """The IDs a result returns: one per batch item, else the top-level one."""
    items = payload.get("results")
    if items and all(item.get("generation_id") for item in items):
        assert "generation_id" not in payload
        return [item["generation_id"] for item in items]
    return [payload["generation_id"]]


async def _details(client: Client, generation_id: str) -> dict[str, Any]:
    result = await client.call_tool(
        "get_generation_details", {"generation_id": generation_id}
    )
    assert result.structured_content is not None
    entry: dict[str, Any] = result.structured_content["entry"]
    return entry


def test_history_covers_the_twelve_file_tools() -> None:
    assert len(HISTORY_TOOLS) == 12
    assert all(TOOL_CATALOG[name].writes_history for name in HISTORY_TOOLS)
    assert set(FILE_TOOL_METHODS) == set(HISTORY_TOOLS) - {"transform_image"}


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_every_file_tool_logs_its_success(
    mode: str, fake_client: Mock, history: GenerationHistory, tmp_path: Path
) -> None:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    schemas = await _tool_schemas()
    async with Client(mcp, mode=mode) as client:
        for name, args in _file_tool_calls(inputs):
            result = await client.call_tool(name, args)
            payload = _assert_conforms(name, result, schemas)
            # The JSON text copy carries the same ID.
            text = result.content[0]
            assert getattr(text, "type", None) == "text"
            assert json.loads(getattr(text, "text", "")) == payload
            ids = _generation_ids(payload)
            assert len(ids) == (2 if name == "batch_generate" else 1), name
            for generation_id in ids:
                assert re.fullmatch(r"[0-9a-f]{32}", generation_id), name
                entry = await _details(client, generation_id)
                assert entry["tool"] == name
                assert entry["success"] is True, name
                assert entry["error"] is None, name
                assert entry["output_paths"], name
                assert entry["timestamp"].endswith("+00:00"), name
            if "images" in payload and name not in ("batch_generate", "generate_svg"):
                entry = await _details(client, ids[0])
                assert entry["output_paths"] == [i["path"] for i in payload["images"]]
            if name == "generate_svg":
                entry = await _details(client, ids[0])
                assert entry["output_paths"] == [
                    payload["svg_path"],
                    payload["preview_image"]["path"],
                ]
            if name in ("generate_video", "edit_video"):
                entry = await _details(client, ids[0])
                assert entry["output_paths"] == [payload["video_path"]]
                assert entry["model"] == "gemini-omni-1.2-flash"
    edit = history.list_entries(tool_filter="edit_image")[0]
    assert edit["params"]["prompt"] == "make it blue"
    assert edit["model"] == "gemini-nano-banana-2.1"
    assert history.count() == 13  # batch_generate logs each of its 2 prompts


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["result", "exception"])
async def test_every_file_tool_logs_its_failure(
    failure: str,
    fake_client: Mock,
    history: GenerationHistory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed result and a raised error are both logged with the error."""
    if failure == "result":
        broken = AsyncMock(
            return_value=GenerationResult(success=False, output="", error="quota")
        )
    else:
        broken = AsyncMock(side_effect=RuntimeError("quota"))
    for method in set(FILE_TOOL_METHODS.values()):
        setattr(fake_client, method, broken)

    def no_transform(*args: Any) -> None:
        raise RuntimeError("quota")

    monkeypatch.setattr(server_module, "_transform_sync", no_transform)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    async with Client(mcp) as client:
        for name, args in _file_tool_calls(inputs):
            result = await client.call_tool(name, args, raise_on_error=False)
            assert result.is_error is True, name
            payload = result.structured_content
            assert payload is not None and payload["success"] is False, name
            ids = _generation_ids(payload)
            assert len(ids) == (2 if name == "batch_generate" else 1), name
            for generation_id in ids:
                entry = await _details(client, generation_id)
                assert entry["tool"] == name
                assert entry["success"] is False, name
                assert entry["output_paths"] == [], name
                assert "quota" in entry["error"], name
        page = await client.call_tool("list_history", {"limit": 100})
    assert page.structured_content is not None
    entries = page.structured_content["entries"]
    assert len(entries) == 13
    assert {e["success"] for e in entries} == {False}
    assert {e["tool"] for e in entries} == set(HISTORY_TOOLS)


@pytest.mark.asyncio
async def test_an_argument_fastmcp_rejects_is_logged_without_an_id(
    fake_client: Mock, history: GenerationHistory, tmp_path: Path
) -> None:
    """FastMCP's own argument errors raise through the middleware: logged, no ID."""
    source = write_image(tmp_path / "in.png")
    async with Client(mcp) as client:
        result = await client.call_tool(
            "transform_image",
            {"image_path": str(source), "operation": "grayscale", "params": {}},
            raise_on_error=False,
        )
    assert result.is_error is True
    assert result.structured_content is None
    text = getattr(result.content[0], "text", "")
    assert "generation_id" not in text
    (entry,) = history.list_entries()
    assert entry["tool"] == "transform_image"
    assert entry["success"] is False
    assert "params" in entry["error"]
    assert entry["params"]["operation"] == "grayscale"


@pytest.mark.asyncio
async def test_list_history_shows_successes_and_failures(
    fake_client: Mock, history: GenerationHistory
) -> None:
    async with Client(mcp) as client:
        ok_result = await client.call_tool("generate_image", {"prompt": "a"})
        fake_client.generate = AsyncMock(
            return_value=GenerationResult(success=False, output="", error="quota")
        )
        failed = await client.call_tool(
            "generate_image", {"prompt": "b"}, raise_on_error=False
        )
        page = await client.call_tool("list_history", {})
    assert page.structured_content is not None
    newest, oldest = page.structured_content["entries"]
    assert failed.structured_content is not None
    assert ok_result.structured_content is not None
    assert newest["id"] == failed.structured_content["generation_id"]
    assert newest["success"] is False
    assert newest["error"] == "All image generations failed: quota"
    assert oldest["id"] == ok_result.structured_content["generation_id"]
    assert oldest["success"] is True


@pytest.mark.asyncio
async def test_partial_generate_image_logs_its_errors(
    fake_client: Mock, history: GenerationHistory
) -> None:
    written = _image_call("Image generated")
    calls = 0

    async def generate(**kwargs: Any) -> GenerationResult:
        nonlocal calls
        calls += 1
        if calls == 2:
            return GenerationResult(success=False, output="", error="quota")
        result: GenerationResult = await written(**kwargs)
        return result

    fake_client.generate = AsyncMock(side_effect=generate)
    async with Client(mcp) as client:
        result = await client.call_tool(
            "generate_image", {"prompt": "a", "number_of_images": 2}
        )
    payload = result.structured_content
    assert payload is not None and payload["partial_failure"] is True
    (entry,) = history.list_entries()
    assert entry["id"] == payload["generation_id"]
    assert entry["success"] is True
    assert entry["error"] == "quota"
    assert entry["output_paths"] == [payload["images"][0]["path"]]


@pytest.mark.asyncio
async def test_invalid_input_is_logged(
    fake_client: Mock, history: GenerationHistory
) -> None:
    async with Client(mcp) as client:
        result = await client.call_tool(
            "generate_image", {"prompt": "   "}, raise_on_error=False
        )
    assert result.is_error is True
    assert result.structured_content is not None
    (entry,) = history.list_entries()
    assert entry["id"] == result.structured_content["generation_id"]
    assert entry["success"] is False
    assert entry["error"].startswith("Invalid input")
    assert entry["params"] == {"prompt": "   "}
    fake_client.generate.assert_not_called()


@pytest.mark.asyncio
async def test_batch_rejected_before_any_prompt_gets_one_id(
    fake_client: Mock, history: GenerationHistory
) -> None:
    async with Client(mcp) as client:
        result = await client.call_tool(
            "batch_generate", {"prompts": ["a", " "]}, raise_on_error=False
        )
    assert result.is_error is True
    payload = result.structured_content
    assert payload is not None
    (entry,) = history.list_entries()
    assert entry["id"] == payload["generation_id"]
    assert entry["tool"] == "batch_generate"
    assert entry["success"] is False


@pytest.mark.asyncio
async def test_billed_call_refusal_is_logged(
    fake_client: Mock, history: GenerationHistory, output_config: Config
) -> None:
    output_config.limits.max_billed_units_per_minute = 1
    async with Client(mcp) as client:
        result = await client.call_tool(
            "generate_image",
            {"prompt": "a", "number_of_images": 2},
            raise_on_error=False,
        )
    assert result.is_error is True
    payload = result.structured_content
    assert payload is not None and "retry_after_seconds" in payload
    (entry,) = history.list_entries()
    assert entry["id"] == payload["generation_id"]
    assert entry["success"] is False
    assert entry["params"]["number_of_images"] == 2
    fake_client.generate.assert_not_called()


@pytest.mark.asyncio
async def test_unknown_generation_id_is_an_error(history: GenerationHistory) -> None:
    async with Client(mcp) as client:
        result = await client.call_tool(
            "get_generation_details",
            {"generation_id": "0" * 32},
            raise_on_error=False,
        )
    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["success"] is False
    assert "not found" in result.structured_content["message"]


@pytest.mark.asyncio
async def test_local_tools_return_no_generation_id(
    history: GenerationHistory,
) -> None:
    async with Client(mcp) as client:
        result = await client.call_tool("list_templates", {})
    assert result.structured_content is not None
    assert "generation_id" not in result.structured_content
    assert history.count() == 0
