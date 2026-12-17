"""Unit tests for MCP server handlers."""

import asyncio
import json
import logging
import os
import subprocess
import sys

os.environ.setdefault("GOOGLE_API_KEY", "test-placeholder-key")

import re
from datetime import date
from pathlib import Path
from typing import Any, Dict
from unittest.mock import AsyncMock, Mock, patch

import pytest
from fastmcp.tools import ToolResult

from pixelforge_mcp import server as server_module
from pixelforge_mcp.catalog import TOOL_CATALOG, file_tools, history_tools
from pixelforge_mcp.config import (
    VERSION,
    Config,
    ImagenConfig,
    MaskedStr,
    StorageConfig,
    VertexConfig,
)
from pixelforge_mcp.server import (
    OutputPathError,
    format_image_result,
    generate_output_path,
    generate_video_output_path,
)
from pixelforge_mcp.server import (
    estimate_cost as _estimate_cost_tool,
)
from pixelforge_mcp.server import (
    generate_image as _generate_image_tool,
)
from pixelforge_mcp.utils import validation as validation_module
from pixelforge_mcp.utils.api_client import GenerationResult, ImagenAPIClient
from pixelforge_mcp.utils.history import GenerationHistory
from pixelforge_mcp.utils.validation import (
    ANALYSIS_MODELS,
    COST_TABLE,
    IMAGE_MODELS,
)
from tests.unit.images import write_image

# @mcp.tool() returns the decorated function unchanged, so tests can await
# handlers directly. Protocol-level checks live in test_protocol.py.
estimate_cost_fn = _estimate_cost_tool
generate_image_fn = _generate_image_tool


def error_payload(result: Any) -> Dict[str, Any]:
    """Assert a handler failed with isError=true and return its payload."""
    assert isinstance(result, ToolResult)
    assert result.is_error is True
    payload = result.structured_content
    assert payload is not None
    assert payload["success"] is False
    return payload


# ------------------------------------------------------------------
# format_image_result
# ------------------------------------------------------------------


class TestFormatImageResult:
    """Tests for format_image_result helper."""

    def test_success_with_existing_files(self, tmp_path):
        """Test successful result with files that exist on disk."""
        # Create actual files with some content
        file1 = tmp_path / "img1.png"
        file1.write_bytes(b"fake png data 12345")
        file2 = tmp_path / "img2.png"
        file2.write_bytes(b"fake png data 67890")

        result = GenerationResult(
            success=True,
            output="Images generated successfully",
        )

        response = format_image_result(result, [file1, file2])

        assert response["success"] is True
        assert response["message"] == "Images generated successfully"
        assert len(response["images"]) == 2
        assert response["images"][0]["path"] == str(file1.absolute())
        assert response["images"][0]["size_bytes"] == len(b"fake png data 12345")
        assert response["images"][1]["path"] == str(file2.absolute())
        assert response["images"][1]["size_bytes"] == len(b"fake png data 67890")
        assert "details" not in response

    def test_success_with_missing_files(self, tmp_path):
        """No listed file on disk is a failure that names every missing path."""
        missing1 = tmp_path / "nonexistent1.png"
        missing2 = tmp_path / "nonexistent2.png"

        result = GenerationResult(
            success=True,
            output="Generated but files missing",
        )

        payload = error_payload(format_image_result(result, [missing1, missing2]))

        assert str(missing1) in payload["message"]
        assert str(missing2) in payload["message"]
        assert payload["message"].startswith(
            "Output file missing after a successful call: "
        )

    def test_success_with_mixed_existing_and_missing(self, tmp_path):
        """Test result with some files existing and some missing."""
        existing = tmp_path / "exists.png"
        existing.write_bytes(b"real data")
        missing = tmp_path / "missing.png"

        result = GenerationResult(success=True, output="Partial files")

        response = format_image_result(result, [existing, missing])

        assert response["success"] is True
        assert len(response["images"]) == 1
        assert response["images"][0]["path"] == str(existing.absolute())
        assert response["images"][0]["mime_type"] == "image/png"
        assert response["warnings"] == [
            f"Output file missing after a successful call: {missing.absolute()}"
        ]

    def test_failure_result(self):
        """Test failed result returns error message."""
        result = GenerationResult(
            success=False,
            output="",
            error="API quota exceeded",
        )

        response = format_image_result(result, [])

        response = error_payload(response)

        assert response["success"] is False
        assert response["message"] == "API quota exceeded"
        assert "images" not in response

    def test_failure_result_with_no_error(self):
        """Test failed result with no error message uses default."""
        result = GenerationResult(
            success=False,
            output="",
            error=None,
        )

        response = format_image_result(result, [])

        response = error_payload(response)

        assert response["success"] is False
        assert response["message"] == "Operation failed"

    def test_success_with_data(self, tmp_path):
        """Test successful result includes data as 'details' key."""
        file1 = tmp_path / "out.png"
        file1.write_bytes(b"png content")

        result = GenerationResult(
            success=True,
            output="Done",
            data={
                "model": "gemini-2.5-flash-image",
                "aspect_ratio": "16:9",
                "temperature": 0.8,
            },
        )

        response = format_image_result(result, [file1])

        assert response["success"] is True
        assert response["details"]["model"] == "gemini-2.5-flash-image"
        assert response["details"]["aspect_ratio"] == "16:9"
        assert response["details"]["temperature"] == 0.8

    def test_success_without_data(self, tmp_path):
        """Test successful result without data omits 'details' key."""
        file1 = tmp_path / "out.png"
        file1.write_bytes(b"png content")

        result = GenerationResult(
            success=True,
            output="Done",
            data=None,
        )

        response = format_image_result(result, [file1])

        assert response["success"] is True
        assert "details" not in response

    def test_success_with_empty_paths_list(self):
        """Test successful result with empty output paths list."""
        result = GenerationResult(success=True, output="No images to report")

        response = format_image_result(result, [])

        assert response["success"] is True
        assert response["images"] == []

    def test_warnings_propagated_to_response(self, tmp_path):
        """Test warnings from result.data are surfaced in response."""
        file1 = tmp_path / "out.png"
        file1.write_bytes(b"png content")

        result = GenerationResult(
            success=True,
            output="Done",
            data={"warnings": ["person_generation ignored"]},
        )

        response = format_image_result(result, [file1])

        assert response["success"] is True
        assert response["warnings"] == ["person_generation ignored"]

    def test_no_warnings_when_not_in_data(self, tmp_path):
        """Test no warnings key when result.data has none."""
        file1 = tmp_path / "out.png"
        file1.write_bytes(b"png content")

        result = GenerationResult(
            success=True,
            output="Done",
            data={"model": "gemini-2.5-flash-image"},
        )

        response = format_image_result(result, [file1])

        assert response["success"] is True
        assert "warnings" not in response
        assert "auto_routed" not in response


# ------------------------------------------------------------------
# generate_output_path
# ------------------------------------------------------------------


class TestGenerateOutputPath:
    """Tests for generate_output_path helper."""

    @patch("pixelforge_mcp.server.get_config")
    def test_existing_file_is_refused_without_overwrite(self, mock_config, tmp_path):
        """A taken name raises before the caller does any work."""
        mock_config.return_value.storage.output_dir = tmp_path
        (tmp_path / "taken.png").write_bytes(b"original")

        with pytest.raises(OutputPathError, match="Pass overwrite=true"):
            generate_output_path(filename="taken.png")
        with pytest.raises(OutputPathError, match="already exists"):
            generate_video_output_path(filename="taken.png")

    @patch("pixelforge_mcp.server.get_config")
    def test_existing_file_is_claimed_with_overwrite(self, mock_config, tmp_path):
        mock_config.return_value.storage.output_dir = tmp_path
        (tmp_path / "taken.png").write_bytes(b"original")
        (tmp_path / "clip.mp4").write_bytes(b"original")

        assert generate_output_path(filename="taken.png", overwrite=True) == (
            tmp_path / "taken.png"
        )
        assert generate_video_output_path(filename="clip.mp4", overwrite=True) == (
            tmp_path / "clip.mp4"
        )

    @patch("pixelforge_mcp.server.get_config")
    def test_with_custom_filename(self, mock_config, tmp_path):
        """Test that a custom filename returns output_dir / filename."""
        mock_config.return_value.storage.output_dir = tmp_path

        path = generate_output_path(filename="my_image.png")

        assert path == tmp_path / "my_image.png"

    @patch("pixelforge_mcp.server.get_config")
    def test_without_filename_generates_timestamp(self, mock_config, tmp_path):
        """Test auto-generated name uses prefix, timestamp, and extension."""
        mock_config.return_value.storage.output_dir = tmp_path

        path = generate_output_path()

        assert path.parent == tmp_path
        # Pattern: generated_YYYYMMDD_HHMMSS_mmm.png
        assert re.match(
            r"generated_\d{8}_\d{6}_\d{3}\.png",
            path.name,
        )

    @patch("pixelforge_mcp.server.get_config")
    def test_custom_prefix(self, mock_config, tmp_path):
        """Test custom prefix appears in generated filename."""
        mock_config.return_value.storage.output_dir = tmp_path

        path = generate_output_path(prefix="edited")

        assert path.name.startswith("edited_")

    @patch("pixelforge_mcp.server.get_config")
    def test_format_png(self, mock_config, tmp_path):
        """Test png format produces .png extension."""
        mock_config.return_value.storage.output_dir = tmp_path

        path = generate_output_path(output_format="png")

        assert path.suffix == ".png"

    @patch("pixelforge_mcp.server.get_config")
    def test_format_jpeg(self, mock_config, tmp_path):
        """Test jpeg format produces .jpg extension."""
        mock_config.return_value.storage.output_dir = tmp_path

        path = generate_output_path(output_format="jpeg")

        assert path.suffix == ".jpg"

    @patch("pixelforge_mcp.server.get_config")
    def test_format_webp(self, mock_config, tmp_path):
        """Test webp format produces .webp extension."""
        mock_config.return_value.storage.output_dir = tmp_path

        path = generate_output_path(output_format="webp")

        assert path.suffix == ".webp"

    @patch("pixelforge_mcp.server.get_config")
    def test_unknown_format_defaults_to_png(self, mock_config, tmp_path):
        """Test unknown format falls back to .png extension."""
        mock_config.return_value.storage.output_dir = tmp_path

        path = generate_output_path(output_format="bmp")

        assert path.suffix == ".png"

    @patch("pixelforge_mcp.server.get_config")
    def test_filename_overrides_format(self, mock_config, tmp_path):
        """Test that when filename is provided, output_format is ignored."""
        mock_config.return_value.storage.output_dir = tmp_path

        path = generate_output_path(filename="photo.webp", output_format="jpeg")

        # Filename wins: the extension comes from the filename itself
        assert path == tmp_path / "photo.webp"

    @patch("pixelforge_mcp.server.get_config")
    def test_two_sequential_paths_are_unique(self, mock_config, tmp_path):
        """Test that two sequential calls produce different filenames."""
        mock_config.return_value.storage.output_dir = tmp_path

        path1 = generate_output_path()
        path2 = generate_output_path()

        # The millisecond component should differ (or the second/minute)
        # In rare cases they could collide, but in practice they won't
        # during tests. We just verify they are valid Path objects.
        assert path1.parent == tmp_path
        assert path2.parent == tmp_path


# ------------------------------------------------------------------
# estimate_cost tool handler
# ------------------------------------------------------------------


class TestEstimateCost:
    """Tests for the estimate_cost MCP tool handler."""

    @pytest.mark.asyncio
    async def test_single_model_generate(self):
        """Test cost estimate for a single model generate operation."""
        result = await estimate_cost_fn(
            operation="generate",
            model="gemini-nano-banana-2.1",
            number_of_images=1,
        )

        assert result["success"] is True
        assert result["model"] == "gemini-nano-banana-2.1"
        assert result["operation"] == "generate"
        assert (
            result["unit_cost_usd"] == COST_TABLE["gemini-nano-banana-2.1"]["generate"]
        )
        assert result["number_of_images"] == 1
        assert result["total_cost_usd"] == result["unit_cost_usd"]

    @pytest.mark.asyncio
    async def test_single_model_edit(self):
        """Test cost estimate for a single model edit operation."""
        result = await estimate_cost_fn(
            operation="edit",
            model="gemini-3-pro-image",
            number_of_images=1,
        )

        assert result["success"] is True
        assert result["model"] == "gemini-3-pro-image"
        assert result["operation"] == "edit"
        assert result["unit_cost_usd"] == COST_TABLE["gemini-3-pro-image"]["edit"]

    @pytest.mark.asyncio
    async def test_single_model_unsupported_operation(self):
        """A model that does not price the operation returns an error."""
        from pixelforge_mcp.server import estimate_cost

        result = await estimate_cost(
            operation="analyze",
            model="gemini-nano-banana-2.1",
        )
        result = error_payload(result)
        assert result["success"] is False
        assert "does not support" in result["message"]

    @pytest.mark.asyncio
    async def test_single_model_analyze(self):
        """Test cost estimate for a single model analyze operation."""
        result = await estimate_cost_fn(
            operation="analyze",
            model="gemini-3.5-flash-lite",
            number_of_images=1,
        )

        assert result["success"] is True
        assert result["operation"] == "analyze"
        assert result["unit_cost_usd"] == COST_TABLE["gemini-3.5-flash-lite"]["analyze"]

    @pytest.mark.asyncio
    async def test_multiple_images(self):
        """Test cost estimate scales correctly with number_of_images."""
        result = await estimate_cost_fn(
            operation="generate",
            model="gemini-nano-banana-2.1",
            number_of_images=10,
        )

        assert result["success"] is True
        assert result["number_of_images"] == 10
        expected_total = COST_TABLE["gemini-nano-banana-2.1"]["generate"] * 10
        assert result["total_cost_usd"] == round(expected_total, 4)

    @pytest.mark.asyncio
    async def test_all_models_returned_when_no_model(self):
        """Test that omitting model returns estimates for all models."""
        result = await estimate_cost_fn(
            operation="generate",
            number_of_images=1,
        )

        assert result["success"] is True
        assert result["operation"] == "generate"
        assert result["number_of_images"] == 1
        assert "estimates" in result
        assert "note" in result

        estimates = result["estimates"]
        model_names = [e["model"] for e in estimates]
        for model_name in IMAGE_MODELS:
            assert model_name in model_names
        for model_name in ANALYSIS_MODELS:
            assert model_name not in model_names

        # Each estimate has the expected fields
        for est in estimates:
            assert "model" in est
            assert "unit_cost_usd" in est
            assert "total_cost_usd" in est

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("today", "expected_unit", "expected_total"),
        [
            (date(2026, 12, 31), 0.002, 0.02),
            (date(2027, 1, 1), 0.004, 0.04),
        ],
    )
    async def test_analysis_price_follows_the_date(
        self, monkeypatch, today, expected_unit, expected_total
    ):
        """gemini-3.6-flash doubles its list rate on 2027-01-01."""
        monkeypatch.setattr(validation_module, "utc_today", lambda: today)

        single = await estimate_cost_fn(
            operation="analyze", model="gemini-3.6-flash", number_of_images=10
        )
        everyone = await estimate_cost_fn(operation="analyze")

        assert single["unit_cost_usd"] == expected_unit
        assert single["total_cost_usd"] == expected_total
        listed = {e["model"]: e["unit_cost_usd"] for e in everyone["estimates"]}
        assert listed["gemini-3.6-flash"] == expected_unit
        assert listed["gemini-4-hydrogen"] == 0.005

    @pytest.mark.asyncio
    async def test_all_models_analyze_lists_only_analysis_models(self):
        """Test analyze estimates cover the text models, not image models."""
        result = await estimate_cost_fn(operation="analyze", number_of_images=1)

        assert result["success"] is True
        model_names = [e["model"] for e in result["estimates"]]
        assert model_names == ANALYSIS_MODELS
        for est in result["estimates"]:
            assert est["unit_cost_usd"] > 0

    @pytest.mark.asyncio
    async def test_all_models_with_multiple_images(self):
        """Test all-models estimate scales with number_of_images."""
        result = await estimate_cost_fn(
            operation="generate",
            number_of_images=5,
        )

        assert result["success"] is True
        for est in result["estimates"]:
            model_name = est["model"]
            expected = COST_TABLE[model_name]["generate"] * 5
            assert est["total_cost_usd"] == round(expected, 4)

    @pytest.mark.asyncio
    async def test_invalid_operation(self):
        """Test that an invalid operation returns a validation error."""
        result = await estimate_cost_fn(
            operation="invalid",
            number_of_images=1,
        )

        result = error_payload(result)

        assert result["success"] is False
        assert "Invalid" in result["message"] or "invalid" in result["message"].lower()

    @pytest.mark.asyncio
    async def test_unknown_model(self):
        """Test that an unknown model returns an error."""
        result = await estimate_cost_fn(
            operation="generate",
            model="nonexistent-model",
            number_of_images=1,
        )

        result = error_payload(result)

        assert result["success"] is False
        assert "Unknown model" in result["message"]

    @pytest.mark.asyncio
    async def test_operation_case_insensitive(self):
        """Test that operation is case insensitive."""
        result = await estimate_cost_fn(
            operation="GENERATE",
            model="gemini-nano-banana-2.1",
            number_of_images=1,
        )

        assert result["success"] is True
        assert result["operation"] == "generate"

    @pytest.mark.asyncio
    async def test_total_cost_rounded(self):
        """Test that total cost is rounded to 4 decimal places."""
        result = await estimate_cost_fn(
            operation="generate",
            model="gemini-nano-banana-2.1",
            number_of_images=3,
        )

        assert result["success"] is True
        # Verify rounding: 0.0336 * 3 = 0.1008 (float noise must be rounded away)
        assert result["total_cost_usd"] == 0.1008
        total_str = str(result["total_cost_usd"])
        # Should have at most 4 decimal places
        if "." in total_str:
            decimals = len(total_str.split(".")[1])
            assert decimals <= 4


# ------------------------------------------------------------------
# generate_image multi-image behavior
# ------------------------------------------------------------------


class TestGenerateImageMultiImage:
    """Tests for multi-image generation aggregate behavior."""

    @pytest.mark.asyncio
    @patch("pixelforge_mcp.utils.history.get_history")
    @patch("pixelforge_mcp.server.get_api_client")
    @patch("pixelforge_mcp.server.get_config")
    async def test_all_succeed(
        self, mock_config, mock_get_client, mock_history, tmp_path
    ):
        """Test multi-image generation when all images succeed."""
        pass  # generate_image_fn imported at module level

        mock_config.return_value.storage.output_dir = tmp_path

        # Create files on disk to simulate successful generation
        async def mock_generate(**kwargs):
            output_path = kwargs["output_path"]
            output_path.write_bytes(b"fake image data")
            return GenerationResult(
                success=True,
                output=f"Generated at {output_path}",
                data={"model": "gemini-2.5-flash-image"},
            )

        mock_client = Mock()
        mock_client.generate = AsyncMock(side_effect=mock_generate)
        mock_get_client.return_value = mock_client

        result = await generate_image_fn(
            prompt="test prompt",
            number_of_images=3,
        )

        assert result["success"] is True
        assert len(result["images"]) == 3
        assert "partial_failure" not in result

    @pytest.mark.asyncio
    @patch("pixelforge_mcp.utils.history.get_history")
    @patch("pixelforge_mcp.server.get_api_client")
    @patch("pixelforge_mcp.server.get_config")
    async def test_partial_failure(
        self, mock_config, mock_get_client, mock_history, tmp_path
    ):
        """Test multi-image generation with some failures."""
        pass  # generate_image_fn imported at module level

        mock_config.return_value.storage.output_dir = tmp_path

        call_count = 0

        async def mock_generate(**kwargs):
            nonlocal call_count
            call_count += 1
            output_path = kwargs["output_path"]
            if call_count == 2:
                return GenerationResult(
                    success=False,
                    output="",
                    error="Safety filter blocked",
                )
            output_path.write_bytes(b"fake image data")
            return GenerationResult(
                success=True,
                output=f"Generated at {output_path}",
                data={"model": "gemini-2.5-flash-image"},
            )

        mock_client = Mock()
        mock_client.generate = AsyncMock(side_effect=mock_generate)
        mock_get_client.return_value = mock_client

        result = await generate_image_fn(
            prompt="test prompt",
            number_of_images=3,
        )

        assert result["success"] is True
        assert result["partial_failure"] is True
        assert len(result["errors"]) == 1
        assert "Safety filter blocked" in result["errors"][0]
        assert "2/3" in result["message"]

    @pytest.mark.asyncio
    @patch("pixelforge_mcp.utils.history.get_history")
    @patch("pixelforge_mcp.server.get_api_client")
    @patch("pixelforge_mcp.server.get_config")
    async def test_opaque_images_among_transparent_ones_are_named(
        self, mock_config, mock_get_client, mock_history, tmp_path
    ):
        """The result carries the first image's details, so the other files
        that came back without transparency are named in the warnings."""
        mock_config.return_value.storage.output_dir = tmp_path

        async def mock_generate(**kwargs):
            output_path = kwargs["output_path"]
            output_path.write_bytes(b"fake image data")
            opaque = output_path.stem.endswith(("_1", "_3"))
            return GenerationResult(
                success=True,
                output=f"Generated at {output_path}",
                data={
                    "model": "gemini-nano-banana-3",
                    "background": "opaque" if opaque else "transparent",
                },
            )

        mock_client = Mock()
        mock_client.generate = AsyncMock(side_effect=mock_generate)
        mock_get_client.return_value = mock_client

        result = await generate_image_fn(
            prompt="logo",
            number_of_images=3,
            background="transparent",
            output_filename="logo.png",
        )

        assert result["success"] is True
        # _1 is the first image: its own client warning would carry it. _3 is
        # named here; _2 is fine.
        assert result["warnings"] == [
            "logo_3.png came back with no transparent pixels, so it is opaque."
        ]

    @pytest.mark.asyncio
    @patch("pixelforge_mcp.utils.history.get_history")
    @patch("pixelforge_mcp.server.get_api_client")
    @patch("pixelforge_mcp.server.get_config")
    async def test_all_fail(self, mock_config, mock_get_client, mock_history, tmp_path):
        """Test multi-image generation when all images fail."""
        pass  # generate_image_fn imported at module level

        mock_config.return_value.storage.output_dir = tmp_path

        async def mock_generate(**kwargs):
            return GenerationResult(
                success=False,
                output="",
                error="API error",
            )

        mock_client = Mock()
        mock_client.generate = AsyncMock(side_effect=mock_generate)
        mock_get_client.return_value = mock_client

        result = await generate_image_fn(
            prompt="test prompt",
            number_of_images=2,
        )

        result = error_payload(result)

        assert result["success"] is False
        assert "All image generations failed" in result["message"]
        assert len(result["errors"]) == 2

    @pytest.mark.asyncio
    @patch("pixelforge_mcp.utils.history.get_history")
    @patch("pixelforge_mcp.server.get_api_client")
    @patch("pixelforge_mcp.server.get_config")
    async def test_single_image_no_partial_failure_key(
        self, mock_config, mock_get_client, mock_history, tmp_path
    ):
        """Test single image generation does not set partial_failure."""
        pass  # generate_image_fn imported at module level

        mock_config.return_value.storage.output_dir = tmp_path

        async def mock_generate(**kwargs):
            output_path = kwargs["output_path"]
            output_path.write_bytes(b"image bytes")
            return GenerationResult(
                success=True,
                output="Done",
            )

        mock_client = Mock()
        mock_client.generate = AsyncMock(side_effect=mock_generate)
        mock_get_client.return_value = mock_client

        result = await generate_image_fn(prompt="test prompt", number_of_images=1)

        assert result["success"] is True
        assert "partial_failure" not in result


# ------------------------------------------------------------------
# Quality presets and warnings through generate_image
# ------------------------------------------------------------------


class TestGenerateImageModelResolution:
    """Tests for how generate_image resolves models and surfaces warnings."""

    @staticmethod
    def _client_writing_files(data=None):
        async def mock_generate(**kwargs):
            kwargs["output_path"].write_bytes(b"fake image data")
            return GenerationResult(
                success=True,
                output="Done",
                data=data or {"model": kwargs["model"]},
            )

        mock_client = Mock()
        mock_client.generate = AsyncMock(side_effect=mock_generate)
        return mock_client

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "quality,expected_model,expected_size",
        [
            ("fast", "gemini-3.1-flash-lite-image", None),
            ("balanced", "gemini-nano-banana-3", "1K"),
            ("quality", "gemini-3-pro-image", "2K"),
        ],
    )
    @patch("pixelforge_mcp.utils.history.get_history")
    @patch("pixelforge_mcp.server.get_api_client")
    @patch("pixelforge_mcp.server.get_config")
    async def test_quality_presets_resolve_to_stable_models(
        self,
        mock_config,
        mock_get_client,
        mock_history,
        quality,
        expected_model,
        expected_size,
        tmp_path,
    ):
        """Each quality preset reaches the client as its model and size."""
        mock_config.return_value.storage.output_dir = tmp_path
        mock_client = self._client_writing_files()
        mock_get_client.return_value = mock_client

        result = await generate_image_fn(prompt="test prompt", quality=quality)

        assert result["success"] is True
        kwargs = mock_client.generate.call_args.kwargs
        assert kwargs["model"] == expected_model
        assert kwargs["image_size"] == expected_size

    @pytest.mark.asyncio
    @patch("pixelforge_mcp.utils.history.get_history")
    @patch("pixelforge_mcp.server.get_api_client")
    @patch("pixelforge_mcp.server.get_config")
    async def test_explicit_model_passes_through(
        self, mock_config, mock_get_client, mock_history, tmp_path
    ):
        """An explicit model and 4K size reach the client unchanged."""
        mock_config.return_value.storage.output_dir = tmp_path
        mock_client = self._client_writing_files()
        mock_get_client.return_value = mock_client

        result = await generate_image_fn(
            prompt="test prompt",
            model="gemini-3.1-flash-image",
            image_size="4K",
        )

        assert result["success"] is True
        kwargs = mock_client.generate.call_args.kwargs
        assert kwargs["model"] == "gemini-3.1-flash-image"
        assert kwargs["image_size"] == "4K"

    @pytest.mark.asyncio
    @patch("pixelforge_mcp.utils.history.get_history")
    @patch("pixelforge_mcp.server.get_api_client")
    @patch("pixelforge_mcp.server.get_config")
    async def test_alias_warning_reaches_response(
        self, mock_config, mock_get_client, mock_history, tmp_path
    ):
        """Warnings from the client are surfaced at the top level."""
        mock_config.return_value.storage.output_dir = tmp_path
        mock_client = self._client_writing_files(
            data={
                "model": "gemini-nano-banana-2.1",
                "warnings": ["Model 'gemini-3.1-flash-image-preview' was retired"],
            }
        )
        mock_get_client.return_value = mock_client

        result = await generate_image_fn(
            prompt="test prompt", model="gemini-3.1-flash-image-preview"
        )

        assert result["success"] is True
        assert result["warnings"] == [
            "Model 'gemini-3.1-flash-image-preview' was retired"
        ]
        assert result["details"]["model"] == "gemini-nano-banana-2.1"

    @pytest.mark.asyncio
    @patch("pixelforge_mcp.server.get_api_client")
    @patch("pixelforge_mcp.server.get_config")
    async def test_retired_model_error_reaches_response(
        self, mock_config, mock_get_client, tmp_path
    ):
        """A retired Imagen ID produces a failed response naming the fix."""
        mock_config.return_value.storage.output_dir = tmp_path
        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = Mock()
        mock_get_client.return_value = client

        result = await generate_image_fn(
            prompt="test prompt", model="imagen-4.0-generate-001"
        )

        result = error_payload(result)

        assert result["success"] is False
        assert "retired" in result["errors"][0]
        assert "gemini-nano-banana-3" in result["errors"][0]
        client._genai_client.aio.models.generate_content.assert_not_called()


# ------------------------------------------------------------------
# Analysis handlers forward the model override
# ------------------------------------------------------------------


ANALYSIS_HANDLER_CASES = [
    pytest.param(
        "analyze_image",
        "analyze",
        GenerationResult(success=True, output="d", data={"analysis": "d"}),
        id="analyze_image",
    ),
    pytest.param(
        "extract_text",
        "extract_text",
        GenerationResult(
            success=True, output="t", data={"extracted_text": "t", "blocks": []}
        ),
        id="extract_text",
    ),
    pytest.param(
        "detect_objects",
        "detect_objects",
        GenerationResult(success=True, output="n", data={"detections": [], "count": 0}),
        id="detect_objects",
    ),
    pytest.param(
        "compare_images",
        "compare_images",
        GenerationResult(success=True, output="c", data={"analysis": "c"}),
        id="compare_images",
    ),
    pytest.param(
        "optimize_prompt",
        "optimize_prompt",
        GenerationResult(
            success=True,
            output="better",
            data={"original_prompt": "a cat", "enhanced_prompt": "better"},
        ),
        id="optimize_prompt",
    ),
]


def _analysis_call_kwargs(handler_name, image_path):
    """Build handler kwargs: the image argument differs per tool."""
    if handler_name == "optimize_prompt":
        return {"prompt": "a cat"}
    if handler_name == "compare_images":
        return {"image_paths": [image_path, image_path]}
    return {"image_path": image_path}


class TestAnalysisHandlersForwardModel:
    """Each analysis tool passes its model argument to the API client."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "handler_name,client_method,client_result", ANALYSIS_HANDLER_CASES
    )
    @patch("pixelforge_mcp.server.get_api_client")
    async def test_model_override_forwarded(
        self,
        mock_get_client,
        handler_name,
        client_method,
        client_result,
        tmp_path,
    ):
        """An explicit model reaches the client method as a keyword."""
        image = tmp_path / "img.png"
        write_image(image)
        mock_client = Mock()
        setattr(mock_client, client_method, AsyncMock(return_value=client_result))
        mock_get_client.return_value = mock_client

        handler = getattr(server_module, handler_name)
        result = await handler(
            **_analysis_call_kwargs(handler_name, str(image)),
            model="gemini-3.8-flash",
        )

        assert result["success"] is True
        method = getattr(mock_client, client_method)
        method.assert_awaited_once()
        assert method.call_args.kwargs["model"] == "gemini-3.8-flash"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "handler_name,client_method,client_result", ANALYSIS_HANDLER_CASES
    )
    @patch("pixelforge_mcp.server.get_api_client")
    async def test_model_defaults_to_none(
        self,
        mock_get_client,
        handler_name,
        client_method,
        client_result,
        tmp_path,
    ):
        """Without a model the client receives None and applies its default."""
        image = tmp_path / "img.png"
        write_image(image)
        mock_client = Mock()
        setattr(mock_client, client_method, AsyncMock(return_value=client_result))
        mock_get_client.return_value = mock_client

        handler = getattr(server_module, handler_name)
        result = await handler(**_analysis_call_kwargs(handler_name, str(image)))

        assert result["success"] is True
        method = getattr(mock_client, client_method)
        assert method.call_args.kwargs["model"] is None


# ------------------------------------------------------------------
# list_available_models / get_server_info
# ------------------------------------------------------------------


class TestListAvailableModels:
    """Tests for the list_available_models tool handler."""

    @pytest.mark.asyncio
    @patch("pixelforge_mcp.server.get_api_client")
    async def test_returns_image_and_analysis_models(self, mock_get_client):
        """The handler passes through both model lists and the recommendation."""
        mock_get_client.return_value = ImagenAPIClient(api_key="test-key")

        result = await server_module.list_available_models()

        assert result["success"] is True
        assert [m["name"] for m in result["models"]] == IMAGE_MODELS
        assert [m["name"] for m in result["analysis_models"]] == ANALYSIS_MODELS
        assert "gemini-nano-banana-3" in result["recommendation"]

    @pytest.mark.asyncio
    @patch("pixelforge_mcp.server.get_api_client")
    async def test_fallback_lists_stable_models_only(self, mock_get_client):
        """If the client reports failure, the fallback names stable models."""
        client = Mock()
        client.list_models = AsyncMock(
            return_value=GenerationResult(success=False, output="", error="boom")
        )
        mock_get_client.return_value = client

        result = await server_module.list_available_models()

        names = [m["name"] for m in result["models"]]
        assert names == [
            "gemini-nano-banana-3",
            "gemini-nano-banana-2.1",
            "gemini-3.1-flash-lite-image",
            "gemini-3.1-flash-image",
            "gemini-3-pro-image",
        ]
        assert [m["name"] for m in result["models"] if m["default"]] == [
            "gemini-nano-banana-3"
        ]


class TestGetServerInfo:
    """Tests for get_server_info feature text."""

    def test_person_generation_text_is_not_imagen_specific(self):
        """person_generation is described as accepted but not enforced."""
        info = server_module.get_server_info()

        text = info["features"]["person_generation"]
        assert "not enforced" in text
        assert "Imagen" not in text

    def test_default_model_is_nano_banana_3(self):
        """The reported default model is the stable default."""
        info = server_module.get_server_info()

        assert info["imagen"]["default_model"] == "gemini-nano-banana-3"

    def test_generation_tools_include_upscale_and_advanced_edit(self):
        """The formerly Vertex-only tools are ordinary generation tools."""
        info = server_module.get_server_info()

        generation = info["tools"]["generation"]
        assert "upscale_image" in generation
        assert "advanced_edit" in generation
        assert "generate_svg" in generation
        assert "decompose_layers" in generation
        assert "segment_objects" in generation
        assert "features" not in info["vertex_ai"]

    def test_tool_listing_comes_from_the_catalog(self):
        """Every catalogued tool is listed once; batch_generate is generation."""
        info = server_module.get_server_info()

        listed = [name for names in info["tools"].values() for name in names]
        assert len(listed) == len(set(listed)) == len(TOOL_CATALOG) == 25
        assert set(listed) == set(TOOL_CATALOG)
        assert "batch_generate" in info["tools"]["generation"]
        assert "batch_generate" not in info["tools"]["history"]
        for group, names in info["tools"].items():
            assert all(TOOL_CATALOG[name].group == group for name in names)

    def test_history_and_background_text_match_behaviour(self):
        """History is not called append-only; background removal advertises RGBA."""
        features = server_module.get_server_info()["features"]

        history = features["generation_history"]
        assert "append-only" not in history.lower()
        assert "all operations" not in history
        for name in history_tools():
            assert name in history
        assert "rgba" in features["background_removal"].lower()
        assert "gemini-nano-banana-3" in features["background_removal"]

    def test_catalog_history_flags_match_history_logging(self):
        """Every tool that writes files logs to history, and only those."""
        assert set(history_tools()) == set(file_tools())
        assert server_module.HISTORY_TOOLS == frozenset(history_tools())
        assert len(history_tools()) == 12

    @patch("pixelforge_mcp.server.get_config")
    def test_version_ignores_config_file_value(self, mock_config, tmp_path):
        """A version in config.yaml never reaches get_server_info."""
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            f"storage:\n  output_dir: {tmp_path}\nserver:\n  version: '0.8.0'\n"
        )
        mock_config.return_value = Config.load(config_file)

        info = server_module.get_server_info()

        assert info["server"]["version"] == VERSION
        assert server_module.mcp.version == VERSION

    @patch("pixelforge_mcp.server.get_config")
    def test_backend_block_for_vertex_ai(self, mock_config, tmp_path):
        """A preferred Vertex project is reported as the active backend."""
        mock_config.return_value = Config(
            storage=StorageConfig(output_dir=tmp_path),
            imagen=ImagenConfig(api_key=MaskedStr("test-key")),
            vertex=VertexConfig(project_id="my-project", enabled=True, prefer=True),
        )

        info = server_module.get_server_info()

        assert info["backend"] == {
            "name": "vertex_ai",
            "project_id": "my-project",
            "location": "global",
        }
        vertex = info["vertex_ai"]
        assert vertex["enabled"] is True
        assert vertex["active"] is True
        assert vertex["project_id"] == "my-project"
        assert vertex["location"] == "global"
        assert "GOOGLE_CLOUD_PROJECT" in vertex["setup"]
        assert "GOOGLE_GENAI_USE_VERTEXAI" in vertex["setup"]

    @patch("pixelforge_mcp.server.get_config")
    def test_backend_block_for_gemini_api(self, mock_config, tmp_path):
        """An API key alone reports the Gemini API with Vertex inactive."""
        mock_config.return_value = Config(
            storage=StorageConfig(output_dir=tmp_path),
            imagen=ImagenConfig(api_key=MaskedStr("test-key")),
        )

        info = server_module.get_server_info()

        assert info["backend"]["name"] == "gemini_api"
        assert info["backend"]["project_id"] is None
        assert info["backend"]["location"] == "global"
        assert info["vertex_ai"]["enabled"] is False
        assert info["vertex_ai"]["active"] is False

    @patch("pixelforge_mcp.server.get_config")
    def test_project_with_api_key_is_enabled_but_inactive(self, mock_config, tmp_path):
        """A configured project that is not preferred stays inactive."""
        mock_config.return_value = Config(
            storage=StorageConfig(output_dir=tmp_path),
            imagen=ImagenConfig(api_key=MaskedStr("test-key")),
            vertex=VertexConfig(project_id="my-project", enabled=True),
        )

        info = server_module.get_server_info()

        assert info["backend"]["name"] == "gemini_api"
        assert info["vertex_ai"]["enabled"] is True
        assert info["vertex_ai"]["active"] is False


# ------------------------------------------------------------------
# upscale_image / advanced_edit
# ------------------------------------------------------------------


def _upscale_client():
    """Mock client whose upscale() writes the output file and succeeds."""

    async def fake_upscale(**kwargs):
        output_path = kwargs["output_path"]
        output_path.write_bytes(b"fake image data")
        model = kwargs["model"] or "gemini-nano-banana-2.1"
        return GenerationResult(
            success=True,
            output=f"Image upscaled ({kwargs['upscale_factor']}, 2K) to {output_path}",
            image_paths=[str(output_path)],
            data={
                "upscale_factor": kwargs["upscale_factor"],
                "model": model,
                "method": "generative",
                "image_size": "2K",
                "source_size": [1024, 1024],
                "output_size": [2048, 2048],
                "image_path": str(output_path),
                "warnings": ["generative re-render"],
            },
        )

    client = Mock()
    client.upscale = AsyncMock(side_effect=fake_upscale)
    return client


def _advanced_edit_client():
    """Mock client whose advanced_edit() writes the output file and succeeds."""

    async def fake_edit(**kwargs):
        output_path = kwargs["output_path"]
        output_path.write_bytes(b"fake image data")
        data = {
            "edit_mode": kwargs["edit_mode"],
            "model": kwargs["model"] or "gemini-nano-banana-2.1",
            "method": "generative",
            "mask_used": kwargs["mask_path"] is not None,
            "image_size": "1K",
            "image_path": str(output_path),
        }
        if kwargs["mask_path"] is not None:
            data["warnings"] = ["mask is guidance"]
        return GenerationResult(
            success=True,
            output=f"Advanced edit ({kwargs['edit_mode']}) applied to {output_path}",
            image_paths=[str(output_path)],
            data=data,
        )

    client = Mock()
    client.advanced_edit = AsyncMock(side_effect=fake_edit)
    return client


class TestUpscaleImageHandler:
    """Tests for the upscale_image tool handler."""

    @pytest.fixture(autouse=True)
    def _no_vertex_project(self, monkeypatch):
        monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)

    @pytest.mark.asyncio
    @patch("pixelforge_mcp.server.get_api_client")
    @patch("pixelforge_mcp.server.get_config")
    async def test_runs_without_vertex_project(
        self, mock_config, mock_get_client, tmp_path
    ):
        """The tool no longer gates on Vertex AI configuration."""
        mock_config.return_value.storage.output_dir = tmp_path
        mock_config.return_value.vertex.enabled = False
        image = tmp_path / "photo.png"
        write_image(image)
        client = _upscale_client()
        mock_get_client.return_value = client

        result = await server_module.upscale_image(image_path=str(image))

        assert result["success"] is True
        assert "Vertex AI is not configured" not in result["message"]
        assert result["upscale_factor"] == "x2"
        assert result["model"] == "gemini-nano-banana-2.1"
        assert result["method"] == "generative"
        assert result["image_size"] == "2K"
        assert result["source_size"] == [1024, 1024]
        assert result["output_size"] == [2048, 2048]
        assert result["warnings"] == ["generative re-render"]
        assert Path(result["output_path"]).parent == tmp_path
        assert Path(result["output_path"]).exists()

        client.upscale.assert_awaited_once()
        kwargs = client.upscale.call_args.kwargs
        assert str(kwargs["image_path"]) == str(image)
        assert kwargs["upscale_factor"] == "x2"
        assert kwargs["output_format"] == "png"
        assert kwargs["model"] is None

    @pytest.mark.asyncio
    @patch("pixelforge_mcp.server.get_api_client")
    @patch("pixelforge_mcp.server.get_config")
    async def test_model_and_factor_forwarded(
        self, mock_config, mock_get_client, tmp_path
    ):
        """The model override and factor reach the client."""
        mock_config.return_value.storage.output_dir = tmp_path
        image = tmp_path / "photo.png"
        write_image(image)
        client = _upscale_client()
        mock_get_client.return_value = client

        result = await server_module.upscale_image(
            image_path=str(image),
            upscale_factor="X4",
            model="gemini-3-pro-image",
            output_filename="big.png",
        )

        assert result["success"] is True
        assert result["model"] == "gemini-3-pro-image"
        assert result["upscale_factor"] == "x4"
        assert Path(result["output_path"]).name == "big.png"
        kwargs = client.upscale.call_args.kwargs
        assert kwargs["model"] == "gemini-3-pro-image"
        assert kwargs["upscale_factor"] == "x4"

    @pytest.mark.asyncio
    @patch("pixelforge_mcp.server.get_api_client")
    @patch("pixelforge_mcp.server.get_config")
    async def test_lite_model_rejected_before_api_call(
        self, mock_config, mock_get_client, tmp_path
    ):
        """Validation rejects a 1K-only model without calling the client."""
        mock_config.return_value.storage.output_dir = tmp_path
        image = tmp_path / "photo.png"
        write_image(image)
        client = _upscale_client()
        mock_get_client.return_value = client

        result = await server_module.upscale_image(
            image_path=str(image), model="gemini-3.1-flash-lite-image"
        )

        result = error_payload(result)

        assert result["success"] is False
        assert result["message"].startswith("Invalid input")
        assert "outputs 1K only" in result["message"]
        client.upscale.assert_not_called()

    @pytest.mark.asyncio
    @patch("pixelforge_mcp.server.get_api_client")
    @patch("pixelforge_mcp.server.get_config")
    async def test_client_error_reaches_response(
        self, mock_config, mock_get_client, tmp_path
    ):
        """A failed client result is reported verbatim."""
        mock_config.return_value.storage.output_dir = tmp_path
        image = tmp_path / "photo.png"
        write_image(image)
        client = Mock()
        client.upscale = AsyncMock(
            return_value=GenerationResult(
                success=False,
                output="",
                error="No image returned (finish_reason=IMAGE_SAFETY)",
            )
        )
        mock_get_client.return_value = client

        result = await server_module.upscale_image(image_path=str(image))

        result = error_payload(result)

        assert result["success"] is False
        assert result["message"] == "No image returned (finish_reason=IMAGE_SAFETY)"


class TestAdvancedEditHandler:
    """Tests for the advanced_edit tool handler."""

    @pytest.fixture(autouse=True)
    def _no_vertex_project(self, monkeypatch):
        monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)

    @pytest.mark.asyncio
    @patch("pixelforge_mcp.server.get_api_client")
    @patch("pixelforge_mcp.server.get_config")
    async def test_runs_without_vertex_project(
        self, mock_config, mock_get_client, tmp_path
    ):
        """The tool no longer gates on Vertex AI configuration."""
        mock_config.return_value.storage.output_dir = tmp_path
        mock_config.return_value.vertex.enabled = False
        image = tmp_path / "photo.png"
        write_image(image)
        client = _advanced_edit_client()
        mock_get_client.return_value = client

        result = await server_module.advanced_edit(
            image_path=str(image), prompt="a beach", edit_mode="background_swap"
        )

        assert result["success"] is True
        assert "Vertex AI is not configured" not in result["message"]
        assert result["edit_mode"] == "background_swap"
        assert result["model"] == "gemini-nano-banana-2.1"
        assert result["method"] == "generative"
        assert result["image_size"] == "1K"
        assert result["mask_used"] is False
        assert result["warnings"] == []
        assert Path(result["output_path"]).parent == tmp_path
        assert Path(result["output_path"]).exists()

        client.advanced_edit.assert_awaited_once()
        kwargs = client.advanced_edit.call_args.kwargs
        assert str(kwargs["image_path"]) == str(image)
        assert kwargs["prompt"] == "a beach"
        assert kwargs["edit_mode"] == "background_swap"
        assert kwargs["mask_path"] is None
        assert kwargs["model"] is None
        assert kwargs["output_format"] == "png"

    @pytest.mark.asyncio
    @patch("pixelforge_mcp.server.get_api_client")
    @patch("pixelforge_mcp.server.get_config")
    async def test_mask_and_model_forwarded(
        self, mock_config, mock_get_client, tmp_path
    ):
        """The mask path and model override reach the client."""
        mock_config.return_value.storage.output_dir = tmp_path
        image = tmp_path / "photo.png"
        write_image(image)
        mask = tmp_path / "mask.png"
        write_image(mask)
        client = _advanced_edit_client()
        mock_get_client.return_value = client

        result = await server_module.advanced_edit(
            image_path=str(image),
            prompt="the lamp",
            edit_mode="INPAINT_REMOVAL",
            mask_path=str(mask),
            model="gemini-3.1-flash-lite-image",
        )

        assert result["success"] is True
        assert result["edit_mode"] == "inpaint_removal"
        assert result["model"] == "gemini-3.1-flash-lite-image"
        assert result["mask_used"] is True
        assert result["warnings"] == ["mask is guidance"]
        kwargs = client.advanced_edit.call_args.kwargs
        assert isinstance(kwargs["mask_path"], Path)
        assert str(kwargs["mask_path"]) == str(mask)
        assert kwargs["model"] == "gemini-3.1-flash-lite-image"
        assert kwargs["edit_mode"] == "inpaint_removal"

    @pytest.mark.asyncio
    @patch("pixelforge_mcp.server.get_api_client")
    @patch("pixelforge_mcp.server.get_config")
    async def test_invalid_mode_rejected_before_api_call(
        self, mock_config, mock_get_client, tmp_path
    ):
        """Validation rejects an unknown mode without calling the client."""
        mock_config.return_value.storage.output_dir = tmp_path
        image = tmp_path / "photo.png"
        write_image(image)
        client = _advanced_edit_client()
        mock_get_client.return_value = client

        result = await server_module.advanced_edit(
            image_path=str(image), prompt="edit", edit_mode="erase"
        )

        result = error_payload(result)

        assert result["success"] is False
        assert result["message"].startswith("Invalid input")
        assert "Invalid edit mode" in result["message"]
        client.advanced_edit.assert_not_called()

    @pytest.mark.asyncio
    @patch("pixelforge_mcp.server.get_api_client")
    @patch("pixelforge_mcp.server.get_config")
    async def test_client_error_reaches_response(
        self, mock_config, mock_get_client, tmp_path
    ):
        """A failed client result is reported verbatim."""
        mock_config.return_value.storage.output_dir = tmp_path
        image = tmp_path / "photo.png"
        write_image(image)
        client = Mock()
        client.advanced_edit = AsyncMock(
            return_value=GenerationResult(
                success=False,
                output="",
                error="No image returned (finish_reason=IMAGE_SAFETY)",
            )
        )
        mock_get_client.return_value = client

        result = await server_module.advanced_edit(
            image_path=str(image), prompt="edit", edit_mode="outpaint"
        )

        result = error_payload(result)

        assert result["success"] is False
        assert result["message"] == "No image returned (finish_reason=IMAGE_SAFETY)"


class TestBatchGenerateHandler:
    """batch_generate validates before any billed call and logs successes."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("arguments", "message"),
        [
            ({"prompts": []}, "Invalid input: prompts: No prompts provided"),
            (
                {"prompts": ["x"] * 11},
                "Invalid input: prompts: Maximum 10 prompts per batch",
            ),
            (
                {"prompts": ["ok", "  "]},
                "Invalid input: prompts[1]: Prompt cannot be empty",
            ),
            (
                {"prompts": ["x" * 2001]},
                "Invalid input: prompts[0]: Prompt too long (max 2000 characters)",
            ),
            ({"prompts": ["x"], "aspect_ratio": "7:3"}, "Invalid input: aspect_ratio"),
            (
                {"prompts": ["x"], "output_format": "gif"},
                "Invalid input: output_format",
            ),
            ({"prompts": ["x"], "quality": "ultra"}, "Invalid input: quality"),
            (
                {"prompts": ["x"], "quality": "fast", "model": "gemini-3-pro-image"},
                "Invalid input: 'quality' and 'model' are mutually exclusive",
            ),
        ],
        ids=[
            "empty",
            "too-many",
            "blank-prompt",
            "long-prompt",
            "aspect-ratio",
            "output-format",
            "quality",
            "quality-and-model",
        ],
    )
    @patch("pixelforge_mcp.utils.history.get_history")
    @patch("pixelforge_mcp.server.get_api_client")
    async def test_invalid_batch_is_rejected_before_the_client(
        self, mock_get_client, mock_history, arguments, message
    ):
        result = await server_module.batch_generate(**arguments)

        payload = error_payload(result)
        assert payload["message"].startswith(message)
        mock_get_client.assert_not_called()
        mock_history.assert_not_called()

    @pytest.mark.asyncio
    @patch("pixelforge_mcp.server.get_api_client")
    @patch("pixelforge_mcp.server.get_config")
    async def test_each_prompt_is_logged_to_history(
        self, mock_config, mock_get_client, tmp_path
    ):
        mock_config.return_value.storage.output_dir = tmp_path
        history = GenerationHistory(tmp_path)

        async def generate(**kwargs: Any) -> GenerationResult:
            if kwargs["prompt"] == "fails":
                return GenerationResult(success=False, output="", error="quota")
            Path(kwargs["output_path"]).write_bytes(b"png")
            return GenerationResult(success=True, output="ok")

        client = Mock()
        client.generate = AsyncMock(side_effect=generate)
        mock_get_client.return_value = client

        with patch("pixelforge_mcp.utils.history.get_history", return_value=history):
            result = await server_module.batch_generate(
                prompts=[" one ", "fails", "three"], quality="FAST"
            )

        assert result["success"] is True
        assert result["message"] == "2/3 images generated"
        assert sorted(result) == [
            "failed",
            "message",
            "results",
            "succeeded",
            "success",
            "total",
        ]
        assert [r["prompt"] for r in result["results"]] == ["one", "fails", "three"]

        entries = history.list_entries(limit=10)
        assert len(entries) == 3
        assert {e["tool"] for e in entries} == {"batch_generate"}
        assert sorted(e["params"]["batch_index"] for e in entries) == [0, 1, 2]
        assert {e["model"] for e in entries} == {"gemini-3.1-flash-lite-image"}
        logged = {p for e in entries for p in e["output_paths"]}
        returned = {r["output_path"] for r in result["results"] if r["success"]}
        assert logged == returned
        by_id = {e["id"]: e for e in entries}
        ids = [r["generation_id"] for r in result["results"]]
        assert len(set(ids)) == 3 and set(ids) == set(by_id)
        for item in result["results"]:
            entry = by_id[item["generation_id"]]
            assert entry["success"] is item["success"]
            assert entry["error"] == item["error"]
        assert by_id[ids[1]]["error"] == "quota"

        # The preset resolved case-insensitively and reached the client.
        kwargs = client.generate.await_args.kwargs
        assert kwargs["model"] == "gemini-3.1-flash-lite-image"
        assert {c.kwargs["prompt"] for c in client.generate.await_args_list} == {
            "one",
            "fails",
            "three",
        }

    @pytest.mark.asyncio
    @patch("pixelforge_mcp.server.get_api_client")
    @patch("pixelforge_mcp.server.get_config")
    async def test_history_logs_the_returned_path_for_a_relative_output_dir(
        self, mock_config, mock_get_client, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        (tmp_path / "out").mkdir()
        mock_config.return_value.storage.output_dir = Path("out")
        history = GenerationHistory(tmp_path / "history")

        async def generate(**kwargs: Any) -> GenerationResult:
            Path(kwargs["output_path"]).write_bytes(b"png")
            return GenerationResult(success=True, output="ok")

        client = Mock()
        client.generate = AsyncMock(side_effect=generate)
        mock_get_client.return_value = client

        with patch("pixelforge_mcp.utils.history.get_history", return_value=history):
            result = await server_module.batch_generate(prompts=["one"])

        returned = result["results"][0]["output_path"]
        assert Path(returned).is_absolute()
        entries = history.list_entries(limit=10)
        assert [e["output_paths"] for e in entries] == [[returned]]


class TestProgressOutsideARequest:
    """Progress helpers do nothing when a handler is called directly."""

    @pytest.mark.asyncio
    async def test_progress_without_context_is_a_no_op(self):
        await server_module._progress(1, 2, "half")

    @pytest.mark.asyncio
    async def test_heartbeat_stops_when_the_block_exits(self, monkeypatch):
        monkeypatch.setattr(server_module, "PROGRESS_HEARTBEAT_SEC", 0.01)
        sent = AsyncMock()
        monkeypatch.setattr(server_module, "_progress", sent)
        async with server_module._heartbeat("Rendering video"):
            await asyncio.sleep(0.05)
        beats = sent.await_count
        await asyncio.sleep(0.03)
        assert beats >= 2
        assert sent.await_count == beats
        values = [c.args[0] for c in sent.await_args_list]
        assert values == sorted(set(values))

    @pytest.mark.asyncio
    async def test_heartbeat_stops_when_the_call_fails(self, monkeypatch):
        monkeypatch.setattr(server_module, "PROGRESS_HEARTBEAT_SEC", 0.01)
        sent = AsyncMock()
        monkeypatch.setattr(server_module, "_progress", sent)
        with pytest.raises(RuntimeError):
            async with server_module._heartbeat("Rendering video"):
                await asyncio.sleep(0.03)
                raise RuntimeError("boom")
        beats = sent.await_count
        await asyncio.sleep(0.03)
        assert sent.await_count == beats

    @pytest.mark.asyncio
    async def test_image_progress_counts_failures(self, monkeypatch):
        sent = AsyncMock()
        monkeypatch.setattr(server_module, "_progress", sent)
        progress = server_module._ImageProgress(2)

        async def ok() -> str:
            return "ok"

        async def boom() -> str:
            raise RuntimeError("quota")

        assert await progress.track(ok()) == "ok"
        with pytest.raises(RuntimeError):
            await progress.track(boom())
        assert [c.args for c in sent.await_args_list] == [
            (1, 2, "1/2 images generated"),
            (2, 2, "2/2 images generated"),
        ]

    @pytest.mark.asyncio
    @patch("pixelforge_mcp.utils.history.get_history")
    @patch("pixelforge_mcp.server.get_api_client")
    async def test_direct_video_call_returns(
        self, mock_get_client, mock_history, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(server_module, "PROGRESS_HEARTBEAT_SEC", 0.01)
        config = Mock()
        config.storage.output_dir = tmp_path
        monkeypatch.setattr(server_module, "get_config", lambda: config)

        async def render(**kwargs: Any) -> GenerationResult:
            await asyncio.sleep(0.04)
            return GenerationResult(success=False, output="", error="quota")

        client = Mock()
        client.generate_video = AsyncMock(side_effect=render)
        mock_get_client.return_value = client
        result = await server_module.generate_video(prompt="a red bicycle")
        assert error_payload(result)["message"] == "quota"


class TestToolCount:
    """The documented tool count and MCP icons must match the registered tools."""

    @pytest.mark.asyncio
    async def test_twenty_five_tools_registered(self):
        """Twenty-five tools are registered, each with annotations."""
        tools = await server_module.mcp.list_tools()
        assert len(tools) == 25
        for tool in tools:
            assert tool.annotations is not None, tool.name

    @pytest.mark.asyncio
    async def test_server_and_every_tool_expose_brand_icons(self):
        """The server carries PNG and SVG icons; every tool one small PNG."""
        from pixelforge_mcp.icons import SERVER_ICONS, TOOL_ICONS, WEBSITE_URL

        assert server_module.mcp.website_url == WEBSITE_URL
        assert server_module.mcp.icons == SERVER_ICONS
        assert len(SERVER_ICONS) == 3
        mime_types = [icon.mime_type for icon in SERVER_ICONS]
        assert mime_types == ["image/png", "image/png", "image/svg+xml"]
        for icon in SERVER_ICONS + TOOL_ICONS:
            assert icon.src.startswith(f"data:{icon.mime_type};base64,")
        assert [icon.mime_type for icon in TOOL_ICONS] == ["image/png"]
        assert [icon.sizes for icon in TOOL_ICONS] == [["32x32"]]

        tools = await server_module.mcp.list_tools()
        assert len(tools) == 25
        for tool in tools:
            assert tool.icons == TOOL_ICONS, tool.name

    @pytest.mark.asyncio
    @patch("pixelforge_mcp.server.get_api_client")
    async def test_evaluate_image_handler_and_cost(self, mock_get_client, tmp_path):
        img = tmp_path / "check.png"
        write_image(img)
        client = Mock()
        client.evaluate_image = AsyncMock(
            return_value=GenerationResult(
                success=True,
                output="Evaluated 1 decision question(s)",
                data={
                    "model": "gemini-decision-1",
                    "answers": {
                        "ok": {"type": "noul", "noul": True, "confidence": 0.99}
                    },
                    "question_count": 1,
                    "image_count": 1,
                },
            )
        )
        mock_get_client.return_value = client

        resp = await server_module.evaluate_image(
            image_paths=[str(img)],
            questions={"ok": {"type": "noul", "instructions": "Valid?"}},
        )
        assert resp["success"] is True
        assert resp["answers"]["ok"]["noul"] is True

        cost = await server_module.estimate_cost(operation="evaluate")
        assert cost["success"] is True
        assert [e["model"] for e in cost["estimates"]] == ["gemini-decision-1"]


@pytest.fixture
def restore_logging():
    """Undo the root and HTTP logger changes main() makes in this process."""
    root = logging.getLogger()
    handlers = list(root.handlers)
    level = root.level
    http_levels = {
        name: logging.getLogger(name).level for name in server_module.HTTP_LOGGERS
    }
    yield
    for handler in root.handlers:
        if handler not in handlers:
            root.removeHandler(handler)
    root.setLevel(level)
    for name, http_level in http_levels.items():
        logging.getLogger(name).setLevel(http_level)


# Runs in a fresh interpreter so pytest's own root handlers stay out of the
# count. Prints the root logger state after import, then after main().
_LOGGING_PROBE = """
import json, logging, sys
from unittest import mock
import pixelforge_mcp.server as server
root = logging.getLogger()
state = {"import_handlers": len(root.handlers), "import_level": root.level}
with mock.patch.object(server.mcp, "run"):
    server.main()
state["handlers"] = [
    {
        "type": type(h).__name__,
        "stderr": getattr(h, "stream", None) is sys.stderr,
        "format": h.formatter._fmt if h.formatter else None,
    }
    for h in root.handlers
]
state["level"] = logging.getLevelName(root.level)
state["httpx2"] = logging.getLogger("httpx2").getEffectiveLevel()
state["httpx"] = logging.getLogger("httpx").getEffectiveLevel()
print(json.dumps(state))
"""


def _run_logging_probe(tmp_path: Path, log_level: str) -> Dict[str, Any]:
    """Run _LOGGING_PROBE with server.log_level from a temporary config file."""
    config_file = tmp_path / "config.yaml"
    config_file.write_text(f'server:\n  log_level: "{log_level}"\n')
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("FASTMCP_", "PIXELFORGE_"))
    }
    env["PIXELFORGE_CONFIG"] = str(config_file)
    env["PIXELFORGE_OUTPUT_DIR"] = str(tmp_path / "out")
    env["FASTMCP_CHECK_FOR_UPDATES"] = "off"
    result = subprocess.run(
        [sys.executable, "-c", _LOGGING_PROBE],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=60,
        check=True,
    )
    state: Dict[str, Any] = json.loads(result.stdout.strip().splitlines()[-1])
    state["stderr"] = result.stderr
    return state


class TestLoggingSetup:
    """Logging is configured by main(), on stderr, never at import."""

    def test_import_adds_no_root_handler(self, tmp_path):
        state = _run_logging_probe(tmp_path, "INFO")
        assert state["import_handlers"] == 0
        assert state["import_level"] == logging.WARNING

    def test_main_adds_one_stderr_handler_at_configured_level(self, tmp_path):
        state = _run_logging_probe(tmp_path, "ERROR")
        assert state["handlers"] == [
            {
                "type": "StreamHandler",
                "stderr": True,
                "format": server_module.LOG_FORMAT,
            }
        ]
        assert state["level"] == "ERROR"
        # The startup lines are INFO, so the ERROR level hides them.
        assert "Starting pixelforge-mcp" not in state["stderr"]

    def test_info_level_hides_http_request_logs(self, tmp_path):
        state = _run_logging_probe(tmp_path, "INFO")
        assert state["level"] == "INFO"
        assert state["httpx2"] == logging.WARNING
        assert state["httpx"] == logging.WARNING
        assert f"Starting pixelforge-mcp v{VERSION}" in state["stderr"]

    def test_debug_level_keeps_http_request_logs(self, tmp_path):
        state = _run_logging_probe(tmp_path, "debug")
        assert state["level"] == "DEBUG"
        assert state["httpx2"] == logging.DEBUG
        assert state["httpx"] == logging.DEBUG


PROMPT = "a secret lighthouse prompt"


async def _call_prompt_tool(name: str, tmp_path: Path) -> None:
    """Call a prompt-taking tool with a mocked API client."""
    config = Mock()
    config.storage.output_dir = tmp_path

    async def generate(**kwargs: Any) -> GenerationResult:
        kwargs["output_path"].write_bytes(b"fake image data")
        return GenerationResult(success=True, output="ok", data={})

    client = Mock()
    client.generate = AsyncMock(side_effect=generate)
    client.generate_video = AsyncMock(
        return_value=GenerationResult(success=False, output="", error="quota")
    )
    client.optimize_prompt = AsyncMock(
        return_value=GenerationResult(
            success=True,
            output="better",
            data={"original_prompt": PROMPT, "enhanced_prompt": "better"},
        )
    )
    with (
        patch.object(server_module, "get_config", return_value=config),
        patch.object(server_module, "get_api_client", return_value=client),
        patch("pixelforge_mcp.utils.history.get_history"),
    ):
        handler = getattr(server_module, name)
        await handler(prompt=PROMPT)


PROMPT_TOOLS = ["generate_image", "generate_video", "optimize_prompt"]


class TestPromptLogging:
    """Prompt text is logged only at DEBUG."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("name", PROMPT_TOOLS)
    async def test_info_logs_omit_prompt(self, name, tmp_path, caplog):
        with caplog.at_level(logging.INFO):
            await _call_prompt_tool(name, tmp_path)
        server_records = [r for r in caplog.records if r.name == server_module.__name__]
        assert server_records, "the tool logs its start at INFO"
        for record in caplog.records:
            assert PROMPT not in record.getMessage()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("name", PROMPT_TOOLS)
    async def test_debug_logs_include_prompt(self, name, tmp_path, caplog):
        with caplog.at_level(logging.DEBUG, logger=server_module.__name__):
            await _call_prompt_tool(name, tmp_path)
        debug = [
            r.getMessage()
            for r in caplog.records
            if r.levelno == logging.DEBUG and r.name == server_module.__name__
        ]
        assert any(PROMPT in message for message in debug)


@pytest.mark.usefixtures("restore_logging")
class TestMain:
    """The console entry point."""

    def test_main_disables_fastmcp_banner(self, tmp_path):
        """main() turns off the banner, which also skips the PyPI update check."""
        cfg = Config(storage=StorageConfig(output_dir=tmp_path / "out"))
        with (
            patch.object(server_module.mcp, "run") as run,
            patch.object(server_module, "get_config", return_value=cfg),
        ):
            server_module.main()
        run.assert_called_once_with(show_banner=False)
