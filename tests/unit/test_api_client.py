"""Unit tests for API client using google-genai SDK."""

import base64
import io
import os
from datetime import date
from unittest.mock import AsyncMock, Mock, patch

import pytest
from google.genai import errors, types
from PIL import Image

from pixelforge_mcp.timeouts import DEFAULT_HTTP_TIMEOUT_SEC, VIDEO_RETRY_ATTEMPTS
from pixelforge_mcp.utils import validation as validation_module
from pixelforge_mcp.utils.api_client import (
    BACKEND_GEMINI_API,
    BACKEND_VERTEX_AI,
    COMPARE_IMAGES_PROMPT,
    DEFAULT_VERTEX_LOCATION,
    EDIT_MODE_INSTRUCTIONS,
    GENERATIVE_UPSCALE_WARNING,
    MASK_GUIDANCE_WARNING,
    MASK_INSTRUCTION,
    OCR_PROMPT,
    PILLOW_FORMAT_MAP,
    RETRY_ATTEMPTS,
    RETRY_STATUS_CODES,
    SAFETY_PRESETS,
    TEXT_MODEL,
    UPSCALE_INSTRUCTION,
    GenerationResult,
    ImagenAPIClient,
)
from pixelforge_mcp.utils.validation import (
    ANALYSIS_MODELS,
    DEPRECATED_MODEL_ALIASES,
    IMAGE_MODELS,
    RETIRED_MODELS,
    supported_aspect_ratios,
)

CREDENTIAL_ENV_VARS = (
    "GOOGLE_API_KEY",
    "GOOGLE_GENERATIVE_AI_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_CLOUD_PROJECT",
    "GOOGLE_CLOUD_LOCATION",
    "GOOGLE_GENAI_USE_VERTEXAI",
    "GOOGLE_GENAI_USE_ENTERPRISE",
)


def _png_bytes(size=(10, 10), color="red", fmt="PNG"):
    """Encode a solid-colour image (PNG by default) and return its bytes."""
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format=fmt)
    return buf.getvalue()


def _image_response(img_bytes):
    """Build a generate_content response carrying one inline image."""
    part = Mock()
    part.inline_data = Mock(data=img_bytes)
    candidate = Mock()
    candidate.content.parts = [part]
    candidate.finish_reason = types.FinishReason.STOP
    response = Mock(candidates=[candidate])
    response.prompt_feedback = None
    return response


def _no_image_response(finish_reason=types.FinishReason.IMAGE_SAFETY, parts=None):
    """Build a generate_content response without an image."""
    candidate = Mock()
    candidate.content.parts = parts
    candidate.finish_reason = finish_reason
    response = Mock(candidates=[candidate])
    response.prompt_feedback = None
    return response


def _client_returning(response):
    """Return (ImagenAPIClient, mock genai client) for a canned response."""
    mock_client = Mock()
    mock_client.aio.models.generate_content = AsyncMock(return_value=response)
    client = ImagenAPIClient(api_key="test-key")
    client._genai_client = mock_client
    return client, mock_client


class TestGenerationResult:
    """Tests for GenerationResult dataclass."""

    def test_create_successful_result(self):
        """Test creating a successful GenerationResult."""
        result = GenerationResult(
            success=True,
            output="Image generated successfully",
            error=None,
            image_paths=["/test.png"],
            data={"model": "gemini-2.5-flash-image"},
        )
        assert result.success is True
        assert result.output == "Image generated successfully"
        assert result.error is None
        assert result.image_paths == ["/test.png"]

    def test_create_failed_result(self):
        """Test creating a failed GenerationResult."""
        result = GenerationResult(success=False, output="", error="API key invalid")
        assert result.success is False
        assert result.error == "API key invalid"
        assert result.image_paths is None


class TestImagenAPIClient:
    """Tests for ImagenAPIClient."""

    def test_init_with_defaults(self):
        """Test initialization with default parameters."""
        client = ImagenAPIClient()
        assert client.model_name == "gemini-nano-banana-3"
        assert client.api_key is None
        assert client.log_images is False

    def test_init_with_custom_params(self):
        """Test initialization with custom parameters."""
        client = ImagenAPIClient(
            model_name="gemini-3-pro-image",
            api_key="test-key",
            log_images=True,
        )
        assert client.model_name == "gemini-3-pro-image"
        assert client.api_key == "test-key"
        assert client.log_images is True

    @pytest.mark.asyncio
    async def test_generate_success(self, tmp_path):
        """Test successful image generation via direct SDK."""
        # Create a real small PNG in memory
        test_img = Image.new("RGB", (10, 10), color="red")
        buf = __import__("io").BytesIO()
        test_img.save(buf, format="PNG")
        img_bytes = buf.getvalue()

        # Mock the genai client response
        mock_part = Mock()
        mock_part.inline_data = Mock(data=img_bytes)
        mock_candidate = Mock()
        mock_candidate.content.parts = [mock_part]
        mock_response = Mock(candidates=[mock_candidate])
        mock_response.prompt_feedback = None

        mock_client = Mock()
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client
        output_path = tmp_path / "test.png"

        result = await client.generate(
            prompt="test prompt",
            output_path=output_path,
            aspect_ratio="16:9",
            temperature=0.8,
            model="gemini-2.5-flash-image",
        )

        assert result.success is True
        assert result.image_paths == [str(output_path)]
        assert result.data["model"] == "gemini-2.5-flash-image"
        assert result.data["aspect_ratio"] == "16:9"
        assert output_path.exists()

    @pytest.mark.asyncio
    async def test_generate_failure_no_images(self, tmp_path):
        """A response without an image reports the finish reason."""
        client, _ = _client_returning(
            _no_image_response(types.FinishReason.IMAGE_SAFETY, parts=[])
        )
        output_path = tmp_path / "test.png"

        result = await client.generate(prompt="test", output_path=output_path)

        assert result.success is False
        assert result.error == "No image returned (finish_reason=IMAGE_SAFETY)"
        assert not output_path.exists()

    @pytest.mark.asyncio
    async def test_generate_exception(self, tmp_path):
        """Test generation with exception."""
        mock_client = Mock()
        mock_client.aio.models.generate_content = AsyncMock(
            side_effect=Exception("API error")
        )

        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client
        output_path = tmp_path / "test.png"

        result = await client.generate(prompt="test", output_path=output_path)

        assert result.success is False
        assert "API error" in result.error

    @pytest.mark.asyncio
    async def test_edit_success(self, tmp_path):
        """Test successful image editing via direct SDK."""
        test_img = Image.new("RGB", (10, 10), color="red")
        buf = io.BytesIO()
        test_img.save(buf, format="PNG")
        img_bytes = buf.getvalue()

        mock_part = Mock()
        mock_part.inline_data = Mock(data=img_bytes)
        mock_candidate = Mock()
        mock_candidate.content.parts = [mock_part]
        mock_response = Mock(candidates=[mock_candidate])
        mock_response.prompt_feedback = None

        mock_client = Mock()
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client

        input_path = tmp_path / "input.png"
        test_img.save(str(input_path))
        output_path = tmp_path / "output.png"

        result = await client.edit(
            prompt="add clouds",
            input_path=input_path,
            output_path=output_path,
            temperature=0.7,
        )

        assert result.success is True
        assert result.image_paths == [str(output_path)]
        assert output_path.exists()

        # Verify generate_content was called with image + prompt
        call_kwargs = mock_client.aio.models.generate_content.call_args[1]
        assert call_kwargs["contents"][1] == "add clouds"
        assert isinstance(call_kwargs["contents"][0], types.Part)
        assert call_kwargs["contents"][0].inline_data.mime_type == "image/png"

    @pytest.mark.asyncio
    async def test_edit_failure(self, tmp_path):
        """An edit response without an image reports the finish reason."""
        client, _ = _client_returning(
            _no_image_response(types.FinishReason.NO_IMAGE, parts=[])
        )

        input_path = tmp_path / "input.png"
        Image.new("RGB", (10, 10)).save(str(input_path))
        output_path = tmp_path / "output.png"

        result = await client.edit(
            prompt="add clouds", input_path=input_path, output_path=output_path
        )

        assert result.success is False
        assert result.error == "No image returned (finish_reason=NO_IMAGE)"
        assert not output_path.exists()

    @pytest.mark.asyncio
    async def test_analyze_success(self, tmp_path):
        """Test successful image analysis via direct SDK."""
        mock_part = Mock()
        mock_part.text = "A beautiful sunset over mountains"
        mock_part.inline_data = None
        mock_candidate = Mock()
        mock_candidate.content.parts = [mock_part]
        mock_response = Mock(candidates=[mock_candidate])
        mock_response.prompt_feedback = None

        mock_client = Mock()
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client

        image_path = tmp_path / "test.png"
        Image.new("RGB", (10, 10)).save(str(image_path))

        result = await client.analyze(image_path)

        assert result.success is True
        assert result.output == "A beautiful sunset over mountains"
        assert result.data["analysis"] == "A beautiful sunset over mountains"
        assert result.data["image_path"] == str(image_path)

    @pytest.mark.asyncio
    async def test_analyze_with_custom_prompt(self, tmp_path):
        """Test image analysis with a custom prompt."""
        mock_part = Mock()
        mock_part.text = "Text found: Hello World"
        mock_part.inline_data = None
        mock_candidate = Mock()
        mock_candidate.content.parts = [mock_part]
        mock_response = Mock(candidates=[mock_candidate])
        mock_response.prompt_feedback = None

        mock_client = Mock()
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client

        image_path = tmp_path / "test.png"
        Image.new("RGB", (10, 10)).save(str(image_path))

        custom_prompt = "Extract all visible text from this image"
        result = await client.analyze(image_path, prompt=custom_prompt)

        assert result.success is True
        assert result.output == "Text found: Hello World"

        # Verify custom prompt was passed in contents
        call_kwargs = mock_client.aio.models.generate_content.call_args[1]
        contents = call_kwargs["contents"]
        assert contents[-1] == custom_prompt

    @pytest.mark.asyncio
    async def test_analyze_failure(self, tmp_path):
        """Test failed image analysis with empty response."""
        mock_candidate = Mock()
        mock_candidate.content.parts = []
        mock_response = Mock(candidates=[mock_candidate])
        mock_response.prompt_feedback = None

        mock_client = Mock()
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client

        image_path = tmp_path / "test.png"
        Image.new("RGB", (10, 10)).save(str(image_path))

        result = await client.analyze(image_path)

        assert result.success is False
        assert result.error == "No analysis generated"

    @pytest.mark.asyncio
    async def test_list_models_success(self):
        """Test successful model listing with metadata."""
        client = ImagenAPIClient()

        result = await client.list_models()

        assert result.success is True
        assert "models" in result.data
        assert "recommendation" in result.data

        models = result.data["models"]
        assert isinstance(models, list)
        assert len(models) == 6

        model_names = [m["name"] for m in models]
        assert model_names == [
            "gemini-nano-banana-3",
            "gemini-nano-banana-2.1",
            "gemini-3.1-flash-lite-image",
            "gemini-3.1-flash-image",
            "gemini-3-pro-image",
            "gemini-2.5-flash-image",
        ]
        assert model_names == IMAGE_MODELS
        assert not any(name.startswith("imagen-") for name in model_names)
        assert not any(name.endswith("-preview") for name in model_names)

        for model in models:
            assert "name" in model
            assert "nickname" in model
            assert "speed" in model
            assert "quality" in model
            assert "description" in model
            assert "best_for" in model
            assert "capabilities" in model
            assert "temperature" in model
            assert "pricing" in model
            assert "note" not in model

    @pytest.mark.asyncio
    async def test_list_models_nano_banana_3_and_2_1_metadata(self):
        """Test Nano Banana 3 (default) and 2.1 model metadata."""
        client = ImagenAPIClient()
        result = await client.list_models()

        models = result.data["models"]
        nb3 = next(m for m in models if m["name"] == "gemini-nano-banana-3")
        assert nb3["nickname"] == "Nano Banana 3"
        assert nb3["default"] is True
        assert nb3["capabilities"]["alpha_transparency"] is True
        assert nb3["capabilities"]["layered_svg"] is True
        assert nb3["capabilities"]["layer_decomposition"] is True
        assert nb3["capabilities"]["hard_mask_editing"] is True
        assert nb3["capabilities"]["direct_upsampling"] == "2K/4K/8K"
        assert nb3["temperature"] is None
        assert nb3["pricing"]["8K"] == 0.3402
        assert "deprecated" not in nb3

        nb21 = next(m for m in models if m["name"] == "gemini-nano-banana-2.1")
        assert nb21["nickname"] == "Nano Banana 2.1"
        assert nb21["default"] is False
        assert nb21["quality"] == "excellent"
        assert nb21["capabilities"]["panoramic"] is True
        assert nb21["capabilities"]["reference_images"] == 14
        assert nb21["capabilities"]["resolution"] == "1K/2K/4K"
        assert nb21["capabilities"]["person_generation"] is False
        assert nb21["capabilities"]["grounding"]
        assert nb21["capabilities"]["thinking"]
        assert nb21["temperature"] == {"min": 0.0, "max": 2.0, "default": 1.0}
        assert nb21["pricing"]["1K"] == 0.0336
        assert nb21["pricing"]["2K"] == 0.0504
        assert nb21["pricing"]["4K"] == 0.113
        assert "deprecated" not in nb21

    @pytest.mark.asyncio
    async def test_list_models_only_default_is_nano_banana_3(self):
        """Test exactly one model is flagged default."""
        client = ImagenAPIClient()
        result = await client.list_models()

        defaults = [m["name"] for m in result.data["models"] if m["default"]]
        assert defaults == ["gemini-nano-banana-3"]

    @pytest.mark.asyncio
    async def test_list_models_flash_lite_is_1k_without_panoramic(self):
        """Test flash-lite reports 1K only, no panoramic, no grounding."""
        client = ImagenAPIClient()
        result = await client.list_models()

        lite = next(
            m
            for m in result.data["models"]
            if m["name"] == "gemini-3.1-flash-lite-image"
        )

        assert lite["nickname"] == "Nano Banana 2 Lite"
        assert lite["capabilities"]["panoramic"] is False
        assert lite["capabilities"]["grounding"] is False
        assert lite["capabilities"]["resolution"] == "1K"
        # Google gives no reference-image limit for this model.
        assert lite["capabilities"]["reference_images"] is None
        assert lite["pricing"]["1K"] == 0.0336
        assert lite["pricing"]["2K"] is None
        assert lite["pricing"]["4K"] is None

    @pytest.mark.asyncio
    async def test_list_models_flash_image_pricing_and_sizes(self):
        """Test gemini-3.1-flash-image reports the 0.5K tier and its prices."""
        client = ImagenAPIClient()
        result = await client.list_models()

        flash = next(
            m for m in result.data["models"] if m["name"] == "gemini-3.1-flash-image"
        )

        assert flash["capabilities"]["panoramic"] is True
        assert flash["capabilities"]["resolution"] == "0.5K/1K/2K/4K"
        assert flash["pricing"] == {
            "0.5K": 0.045,
            "1K": 0.067,
            "2K": 0.101,
            "4K": 0.151,
        }

    @pytest.mark.asyncio
    async def test_list_models_pro_metadata(self):
        """Test Nano Banana Pro metadata."""
        client = ImagenAPIClient()
        result = await client.list_models()

        pro = next(
            m for m in result.data["models"] if m["name"] == "gemini-3-pro-image"
        )

        assert pro["nickname"] == "Nano Banana Pro"
        assert pro["capabilities"]["reference_images"] == 6
        assert pro["capabilities"]["panoramic"] is False
        assert pro["pricing"]["1K"] == 0.134
        assert pro["pricing"]["2K"] == 0.134
        assert pro["pricing"]["4K"] == 0.24

    @pytest.mark.asyncio
    async def test_list_models_marks_legacy_model_deprecated(self):
        """Test deprecated image models name their replacements and shutdown dates."""
        client = ImagenAPIClient()
        result = await client.list_models()

        by_name = {m["name"]: m for m in result.data["models"]}
        legacy = by_name["gemini-2.5-flash-image"]
        assert legacy["deprecated"] is True
        assert legacy["replacement"] == "gemini-3.1-flash-lite-image"
        assert legacy["shutdown_date"] == "2027-03-15"
        assert legacy["default"] is False
        assert result.data["models"][-1]["name"] == "gemini-2.5-flash-image"

        nb2 = by_name["gemini-3.1-flash-image"]
        assert nb2["deprecated"] is True
        assert nb2["replacement"] == "gemini-nano-banana-3"
        assert nb2["pricing"]["0.5K"] == 0.045

        active = [
            m
            for m in result.data["models"]
            if m["name"] not in {"gemini-2.5-flash-image", "gemini-3.1-flash-image"}
        ]
        assert all(not m.get("deprecated") for m in active)

    @pytest.mark.asyncio
    async def test_list_models_includes_analysis_models(self):
        """Test list_models returns the text analysis models."""
        client = ImagenAPIClient()
        result = await client.list_models()

        assert "analysis_models" in result.data
        analysis = result.data["analysis_models"]
        assert [m["name"] for m in analysis] == ANALYSIS_MODELS
        assert [m["name"] for m in analysis] == [
            "gemini-3.5-flash-lite",
            "gemini-3.6-flash",
            "gemini-3.8-flash",
            "gemini-4-hydrogen",
            "gemini-4-neon",
            "gemini-4-carbon",
        ]

        defaults = [m["name"] for m in analysis if m["default"]]
        assert defaults == ["gemini-3.5-flash-lite"]

        for model in analysis:
            assert "nickname" in model
            assert "description" in model
            assert "best_for" in model
            assert "thinking_levels" in model
            assert set(model["pricing_per_1m_tokens"]) == {"input", "output"}

        by_name = {m["name"]: m for m in analysis}
        assert by_name["gemini-3.5-flash-lite"]["pricing_per_1m_tokens"] == {
            "input": 0.30,
            "output": 2.50,
        }
        assert by_name["gemini-3.8-flash"]["pricing_per_1m_tokens"] == {
            "input": 0.75,
            "output": 3.75,
        }
        assert by_name["gemini-4-hydrogen"]["pricing_per_1m_tokens"] == {
            "input": 1.50,
            "output": 7.50,
        }
        assert by_name["gemini-4-carbon"]["pricing_per_1m_tokens"] == {
            "input": 4.00,
            "output": 20.00,
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("today", "rates", "note"),
        [
            (
                date(2026, 12, 31),
                {"input": 0.75, "output": 3.75},
                "List rates rise to $1.50/$7.50 on 2027-01-01.",
            ),
            (
                date(2027, 1, 1),
                {"input": 1.5, "output": 7.5},
                "List rates rose to $1.50/$7.50 on 2027-01-01.",
            ),
        ],
    )
    async def test_list_models_prices_follow_the_date(
        self, monkeypatch, today, rates, note
    ):
        """gemini-3.6-flash and gemini-3.8-flash double their rates on 2027-01-01."""
        monkeypatch.setattr(validation_module, "utc_today", lambda: today)

        result = await ImagenAPIClient().list_models()

        by_name = {m["name"]: m for m in result.data["analysis_models"]}
        for name in ("gemini-3.6-flash", "gemini-3.8-flash"):
            assert by_name[name]["pricing_per_1m_tokens"] == rates
            assert note in by_name[name]["description"]
        assert by_name["gemini-4-hydrogen"]["pricing_per_1m_tokens"] == {
            "input": 1.5,
            "output": 7.5,
        }
        assert "rise" not in by_name["gemini-4-hydrogen"]["description"]

    @pytest.mark.asyncio
    async def test_list_models_recommendation_names_presets(self):
        """Test the recommendation points at the stable models."""
        client = ImagenAPIClient()
        result = await client.list_models()

        recommendation = result.data["recommendation"]
        assert "gemini-3.1-flash-lite-image" in recommendation
        assert "gemini-nano-banana-3" in recommendation
        assert "gemini-3-pro-image" in recommendation
        assert "gemini-3.5-flash-lite" in recommendation
        assert "gemini-3.8-flash" in recommendation
        assert "imagen" not in recommendation.lower()

    @pytest.mark.asyncio
    async def test_list_models_person_generation_capability(self):
        """Test no model reports API-level person_generation control."""
        client = ImagenAPIClient()
        result = await client.list_models()

        for model in result.data["models"]:
            assert model["capabilities"]["person_generation"] is False

    @pytest.mark.asyncio
    async def test_generate_model_override(self, tmp_path):
        """Test model override is passed to SDK call."""
        test_img = Image.new("RGB", (10, 10), color="red")
        buf = __import__("io").BytesIO()
        test_img.save(buf, format="PNG")

        mock_part = Mock()
        mock_part.inline_data = Mock(data=buf.getvalue())
        mock_candidate = Mock()
        mock_candidate.content.parts = [mock_part]
        mock_response = Mock(candidates=[mock_candidate])
        mock_response.prompt_feedback = None

        mock_client = Mock()
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client

        await client.generate(
            prompt="test",
            output_path=tmp_path / "test.png",
            model="gemini-3-pro-image",
        )

        # Verify the model was passed to the SDK call
        call_kwargs = mock_client.aio.models.generate_content.call_args[1]
        assert call_kwargs["model"] == "gemini-3-pro-image"


class TestSafetySettings:
    """Tests for safety settings conversion."""

    def test_build_safety_strict(self):
        """Test strict safety preset builds correct settings."""
        settings = ImagenAPIClient._build_safety_settings("preset:strict")
        assert settings is not None
        assert len(settings) == 4

    def test_build_safety_relaxed(self):
        """Test relaxed safety preset builds correct settings."""
        settings = ImagenAPIClient._build_safety_settings("preset:relaxed")
        assert settings is not None
        assert len(settings) == 4

    def test_build_safety_none_input(self):
        """Test None input returns None."""
        assert ImagenAPIClient._build_safety_settings(None) is None

    def test_build_safety_non_preset(self):
        """Test non-preset string returns None."""
        assert ImagenAPIClient._build_safety_settings("custom:value") is None

    def test_build_safety_invalid_preset(self):
        """Test invalid preset name returns None."""
        assert ImagenAPIClient._build_safety_settings("preset:invalid") is None


class TestSaveImage:
    """Tests for _save_image static method."""

    def test_save_png(self, tmp_path):
        """Test saving image as PNG."""
        img = Image.new("RGB", (100, 100), color="red")
        output_path = tmp_path / "test.png"

        ImagenAPIClient._save_image(img, output_path, "png")

        assert output_path.exists()
        with Image.open(str(output_path)) as saved:
            assert saved.format == "PNG"

    def test_save_jpeg(self, tmp_path):
        """Test saving image as JPEG."""
        img = Image.new("RGB", (100, 100), color="red")
        output_path = tmp_path / "test.jpg"

        ImagenAPIClient._save_image(img, output_path, "jpeg")

        assert output_path.exists()
        with Image.open(str(output_path)) as saved:
            assert saved.format == "JPEG"

    def test_save_webp(self, tmp_path):
        """Test saving image as WebP."""
        img = Image.new("RGB", (100, 100), color="red")
        output_path = tmp_path / "test.webp"

        ImagenAPIClient._save_image(img, output_path, "webp")

        assert output_path.exists()
        with Image.open(str(output_path)) as saved:
            assert saved.format == "WEBP"

    def test_save_jpeg_converts_rgba_with_white_bg(self, tmp_path):
        """Test JPEG saving composites RGBA onto white background."""
        img = Image.new("RGBA", (100, 100), color=(255, 0, 0, 0))
        output_path = tmp_path / "test.jpg"

        ImagenAPIClient._save_image(img, output_path, "jpeg")

        assert output_path.exists()
        with Image.open(str(output_path)) as saved:
            assert saved.mode == "RGB"
            # Fully transparent red should become white (not black)
            pixel = saved.getpixel((50, 50))
        assert pixel == (255, 255, 255)

    def test_save_creates_parent_dirs(self, tmp_path):
        """Test saving creates parent directories."""
        output_path = tmp_path / "subdir" / "deep" / "test.png"
        img = Image.new("RGB", (100, 100), color="red")

        ImagenAPIClient._save_image(img, output_path, "png")

        assert output_path.exists()


class TestEditWithModel:
    """Tests for edit with model override."""

    @pytest.mark.asyncio
    async def test_edit_with_model_override(self, tmp_path):
        """Test edit passes model override to generate_content."""
        test_img = Image.new("RGB", (10, 10), color="red")
        buf = io.BytesIO()
        test_img.save(buf, format="PNG")
        img_bytes = buf.getvalue()

        mock_part = Mock()
        mock_part.inline_data = Mock(data=img_bytes)
        mock_candidate = Mock()
        mock_candidate.content.parts = [mock_part]
        mock_response = Mock(candidates=[mock_candidate])
        mock_response.prompt_feedback = None

        mock_client = Mock()
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client

        input_path = tmp_path / "input.png"
        test_img.save(str(input_path))
        output_path = tmp_path / "output.png"

        result = await client.edit(
            prompt="add clouds",
            input_path=input_path,
            output_path=output_path,
            model="gemini-3-pro-image",
        )

        assert result.success is True
        # Verify the model was passed to the SDK call
        call_kwargs = mock_client.aio.models.generate_content.call_args[1]
        assert call_kwargs["model"] == "gemini-3-pro-image"

    @pytest.mark.asyncio
    async def test_edit_without_model_uses_default(self, tmp_path):
        """Test edit without model uses the client default."""
        test_img = Image.new("RGB", (10, 10), color="red")
        buf = io.BytesIO()
        test_img.save(buf, format="PNG")
        img_bytes = buf.getvalue()

        mock_part = Mock()
        mock_part.inline_data = Mock(data=img_bytes)
        mock_candidate = Mock()
        mock_candidate.content.parts = [mock_part]
        mock_response = Mock(candidates=[mock_candidate])
        mock_response.prompt_feedback = None

        mock_client = Mock()
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

        client = ImagenAPIClient(
            model_name="gemini-2.5-flash-image", api_key="test-key"
        )
        client._genai_client = mock_client

        input_path = tmp_path / "input.png"
        test_img.save(str(input_path))
        output_path = tmp_path / "output.png"

        result = await client.edit(
            prompt="add clouds",
            input_path=input_path,
            output_path=output_path,
        )

        assert result.success is True
        assert result.data["model"] == "gemini-2.5-flash-image"


class TestConstants:
    """Tests for api_client constants."""

    def test_pillow_format_map(self):
        """Test Pillow format map has all formats."""
        assert PILLOW_FORMAT_MAP["png"] == "PNG"
        assert PILLOW_FORMAT_MAP["jpeg"] == "JPEG"
        assert PILLOW_FORMAT_MAP["webp"] == "WEBP"

    def test_text_model_constant(self):
        """Test text model is defined."""
        from pixelforge_mcp.utils.api_client import TEXT_MODEL

        assert TEXT_MODEL == "gemini-3.5-flash-lite"

    def test_safety_presets(self):
        """Test safety presets are defined."""
        assert "strict" in SAFETY_PRESETS
        assert "relaxed" in SAFETY_PRESETS
        assert "none" in SAFETY_PRESETS


class TestJsonParsing:
    """Tests for _parse_json_from_text helper."""

    def test_parse_plain_json(self):
        """Test parsing plain JSON."""
        result = ImagenAPIClient._parse_json_from_text('{"text": "hello"}')
        assert result == {"text": "hello"}

    def test_parse_json_with_code_fence(self):
        """Test parsing JSON wrapped in markdown code fences."""
        text = '```json\n{"text": "hello"}\n```'
        result = ImagenAPIClient._parse_json_from_text(text)
        assert result == {"text": "hello"}

    def test_parse_json_array(self):
        """Test parsing JSON array."""
        text = '[{"label": "cat", "box_2d": [10, 20, 30, 40]}]'
        result = ImagenAPIClient._parse_json_from_text(text)
        assert isinstance(result, list)
        assert len(result) == 1

    def test_parse_invalid_json(self):
        """Test invalid JSON returns None."""
        result = ImagenAPIClient._parse_json_from_text("not json at all")
        assert result is None

    def test_parse_empty_string(self):
        """Test empty string returns None."""
        result = ImagenAPIClient._parse_json_from_text("")
        assert result is None


class TestGenerateAlwaysUsesSDK:
    """Tests verifying generate always routes through direct SDK."""

    @pytest.mark.asyncio
    async def test_generate_uses_sdk_even_without_extended_params(self, tmp_path):
        """Test basic generate call goes through SDK (no dual path)."""
        test_img = Image.new("RGB", (10, 10), color="blue")
        buf = __import__("io").BytesIO()
        test_img.save(buf, format="PNG")

        mock_part = Mock()
        mock_part.inline_data = Mock(data=buf.getvalue())
        mock_candidate = Mock()
        mock_candidate.content.parts = [mock_part]
        mock_response = Mock(candidates=[mock_candidate])
        mock_response.prompt_feedback = None

        mock_client = Mock()
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client

        result = await client.generate(
            prompt="simple test",
            output_path=tmp_path / "out.png",
        )

        assert result.success is True
        # Verify SDK was called (not gemini-imagen)
        mock_client.aio.models.generate_content.assert_called_once()


class TestExtractText:
    """Tests for extract_text method."""

    @pytest.mark.asyncio
    async def test_extract_text_success_json(self, tmp_path):
        """Test successful text extraction with valid JSON response."""
        client = ImagenAPIClient(api_key="test-key")
        image_path = tmp_path / "test.png"
        image_path.touch()

        json_response = (
            '{"text": "Hello World", '
            '"blocks": [{"text": "Hello World", "confidence": "high"}]}'
        )
        client._call_text_model_with_image = AsyncMock(return_value=json_response)

        result = await client.extract_text(image_path)

        assert result.success is True
        assert result.output == "Hello World"
        assert result.data["extracted_text"] == "Hello World"
        assert len(result.data["blocks"]) == 1
        assert result.data["blocks"][0]["confidence"] == "high"
        assert result.data["raw_response"] == json_response
        assert result.data["image_path"] == str(image_path)
        client._call_text_model_with_image.assert_called_once_with(
            image_path, OCR_PROMPT
        )

    @pytest.mark.asyncio
    async def test_extract_text_fallback_raw_text(self, tmp_path):
        """Test text extraction falls back to raw text when JSON parsing fails."""
        client = ImagenAPIClient(api_key="test-key")
        image_path = tmp_path / "test.png"
        image_path.touch()

        raw_response = "Some plain text without JSON"
        client._call_text_model_with_image = AsyncMock(return_value=raw_response)

        result = await client.extract_text(image_path)

        assert result.success is True
        assert result.output == raw_response
        assert result.data["extracted_text"] == raw_response
        assert result.data["blocks"] == []
        assert result.data["raw_response"] == raw_response

    @pytest.mark.asyncio
    async def test_extract_text_exception(self, tmp_path):
        """Test text extraction handles exceptions."""
        client = ImagenAPIClient(api_key="test-key")
        image_path = tmp_path / "test.png"
        image_path.touch()

        client._call_text_model_with_image = AsyncMock(
            side_effect=Exception("API error")
        )

        result = await client.extract_text(image_path)

        assert result.success is False
        assert "API error" in result.error


class TestDetectObjects:
    """Tests for detect_objects method."""

    @pytest.mark.asyncio
    async def test_detect_objects_list_result(self, tmp_path):
        """Test detection with JSON array response."""
        client = ImagenAPIClient(api_key="test-key")
        image_path = tmp_path / "test.png"
        image_path.touch()

        json_response = (
            '[{"label": "cat", "box_2d": [100, 200, 300, 400], '
            '"confidence": "high"}, '
            '{"label": "dog", "box_2d": [500, 600, 700, 800], '
            '"confidence": "medium"}]'
        )
        client._call_text_model_with_image = AsyncMock(return_value=json_response)

        result = await client.detect_objects(image_path)

        assert result.success is True
        assert result.output == "Detected 2 object(s)"
        assert result.data["count"] == 2
        assert len(result.data["detections"]) == 2
        assert result.data["detections"][0]["label"] == "cat"
        assert result.data["detections"][1]["label"] == "dog"

    @pytest.mark.asyncio
    async def test_detect_objects_dict_result(self, tmp_path):
        """Test detection wraps a dict response in a list."""
        client = ImagenAPIClient(api_key="test-key")
        image_path = tmp_path / "test.png"
        image_path.touch()

        json_response = (
            '{"label": "cat", "box_2d": [100, 200, 300, 400], ' '"confidence": "high"}'
        )
        client._call_text_model_with_image = AsyncMock(return_value=json_response)

        result = await client.detect_objects(image_path)

        assert result.success is True
        assert result.output == "Detected 1 object(s)"
        assert result.data["count"] == 1
        assert result.data["detections"][0]["label"] == "cat"

    @pytest.mark.asyncio
    async def test_detect_objects_with_target(self, tmp_path):
        """Test detection with specific objects parameter."""
        client = ImagenAPIClient(api_key="test-key")
        image_path = tmp_path / "test.png"
        image_path.touch()

        json_response = (
            '[{"label": "cat", "box_2d": [100, 200, 300, 400], '
            '"confidence": "high"}]'
        )
        client._call_text_model_with_image = AsyncMock(return_value=json_response)

        result = await client.detect_objects(image_path, objects="cats and dogs")

        assert result.success is True
        # Verify the prompt used the specific target
        call_args = client._call_text_model_with_image.call_args
        prompt_used = call_args[0][1]
        assert "cats and dogs" in prompt_used

    @pytest.mark.asyncio
    async def test_detect_objects_empty(self, tmp_path):
        """Test detection with non-JSON response returns empty detections."""
        client = ImagenAPIClient(api_key="test-key")
        image_path = tmp_path / "test.png"
        image_path.touch()

        client._call_text_model_with_image = AsyncMock(
            return_value="No objects found in this image"
        )

        result = await client.detect_objects(image_path)

        assert result.success is True
        assert result.data["detections"] == []
        assert result.data["count"] == 0
        assert result.data["raw_response"] == "No objects found in this image"

    @pytest.mark.asyncio
    async def test_detect_objects_exception(self, tmp_path):
        """Test detection handles exceptions."""
        client = ImagenAPIClient(api_key="test-key")
        image_path = tmp_path / "test.png"
        image_path.touch()

        client._call_text_model_with_image = AsyncMock(
            side_effect=Exception("Connection error")
        )

        result = await client.detect_objects(image_path)

        assert result.success is False
        assert "Connection error" in result.error


class TestCompareImages:
    """Tests for compare_images method."""

    @pytest.mark.asyncio
    async def test_compare_images_default_prompt(self, tmp_path):
        """Test compare_images uses default prompt when none provided."""
        client = ImagenAPIClient(api_key="test-key")

        mock_result = GenerationResult(
            success=True,
            output="The images are very similar",
            data={"analysis": "The images are very similar"},
        )
        client._analyze_with_images = AsyncMock(return_value=mock_result)

        image_paths = [tmp_path / "img1.png", tmp_path / "img2.png"]

        result = await client.compare_images(image_paths)

        assert result.success is True
        assert result.output == "The images are very similar"
        client._analyze_with_images.assert_called_once_with(
            image_paths, COMPARE_IMAGES_PROMPT
        )

    @pytest.mark.asyncio
    async def test_compare_images_custom_prompt(self, tmp_path):
        """Test compare_images uses custom prompt when provided."""
        client = ImagenAPIClient(api_key="test-key")

        mock_result = GenerationResult(
            success=True,
            output="Custom comparison result",
            data={"analysis": "Custom comparison result"},
        )
        client._analyze_with_images = AsyncMock(return_value=mock_result)

        image_paths = [tmp_path / "img1.png", tmp_path / "img2.png"]
        custom_prompt = "Which image has more blue?"

        result = await client.compare_images(image_paths, prompt=custom_prompt)

        assert result.success is True
        client._analyze_with_images.assert_called_once_with(image_paths, custom_prompt)


class TestOptimizePrompt:
    """Tests for optimize_prompt method."""

    @pytest.mark.asyncio
    async def test_optimize_with_style(self):
        """Test prompt optimization with a style parameter."""
        client = ImagenAPIClient(api_key="test-key")
        client._call_text_model = AsyncMock(
            return_value='"A photorealistic sunset over mountains"'
        )

        result = await client.optimize_prompt(
            prompt="sunset over mountains", style="photorealistic"
        )

        assert result.success is True
        assert result.output == "A photorealistic sunset over mountains"
        assert result.data["original_prompt"] == "sunset over mountains"
        assert result.data["enhanced_prompt"] == (
            "A photorealistic sunset over mountains"
        )
        assert result.data["style"] == "photorealistic"

        # Verify style instruction was included in the meta prompt
        call_args = client._call_text_model.call_args[0][0]
        assert "photorealistic" in call_args

    @pytest.mark.asyncio
    async def test_optimize_without_style(self):
        """Test prompt optimization without a style parameter."""
        client = ImagenAPIClient(api_key="test-key")
        client._call_text_model = AsyncMock(
            return_value="Enhanced: a vivid sunset with dramatic lighting"
        )

        result = await client.optimize_prompt(prompt="sunset")

        assert result.success is True
        assert result.output == "Enhanced: a vivid sunset with dramatic lighting"
        assert result.data["original_prompt"] == "sunset"
        assert result.data["style"] is None

    @pytest.mark.asyncio
    async def test_optimize_empty_response(self):
        """Test prompt optimization fails on empty response."""
        client = ImagenAPIClient(api_key="test-key")
        client._call_text_model = AsyncMock(return_value="")

        result = await client.optimize_prompt(prompt="sunset")

        assert result.success is False
        assert result.error == "Prompt optimization failed"

    @pytest.mark.asyncio
    async def test_optimize_exception(self):
        """Test prompt optimization handles exceptions."""
        client = ImagenAPIClient(api_key="test-key")
        client._call_text_model = AsyncMock(
            side_effect=Exception("Rate limit exceeded")
        )

        result = await client.optimize_prompt(prompt="sunset")

        assert result.success is False
        assert "Rate limit exceeded" in result.error


class TestRemoveBackground:
    """Tests for remove_background method."""

    @pytest.mark.asyncio
    async def test_remove_bg_success(self, tmp_path):
        """Test successful background removal via direct SDK."""
        test_img = Image.new("RGB", (10, 10), color="red")
        buf = io.BytesIO()
        test_img.save(buf, format="PNG")
        img_bytes = buf.getvalue()

        mock_part = Mock()
        mock_part.inline_data = Mock(data=img_bytes)
        mock_candidate = Mock()
        mock_candidate.content.parts = [mock_part]
        mock_response = Mock(candidates=[mock_candidate])
        mock_response.prompt_feedback = None

        mock_client = Mock()
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client

        image_path = tmp_path / "input.png"
        test_img.save(str(image_path))
        output_path = tmp_path / "output.png"

        result = await client.remove_background(image_path, output_path)

        assert result.success is True
        assert "Background removed" in result.output
        assert result.image_paths == [str(output_path)]
        assert result.data["image_path"] == str(output_path)
        assert output_path.exists()

    @pytest.mark.asyncio
    async def test_remove_bg_transparent_default_and_white_fallback(self, tmp_path):
        """Default uses native transparency; transparent=False uses plain white."""
        client = ImagenAPIClient(api_key="test-key")
        edit = AsyncMock(
            return_value=GenerationResult(success=True, output="", data={})
        )
        with patch.object(client, "edit", edit):
            await client.remove_background(
                tmp_path / "input.png", tmp_path / "output.png"
            )
        assert edit.call_args.kwargs["background"] == "transparent"
        prompt_t = edit.call_args.kwargs["prompt"].lower()
        assert "checkerboard" not in prompt_t
        assert "white background" not in prompt_t

        edit.reset_mock()
        with patch.object(client, "edit", edit):
            await client.remove_background(
                tmp_path / "input.png", tmp_path / "output.png", transparent=False
            )
        prompt_w = edit.call_args.kwargs["prompt"]
        assert "transparen" not in prompt_w.lower()
        assert "pure-white background" in prompt_w
        assert edit.call_args.kwargs["background"] == "opaque"

    @pytest.mark.asyncio
    async def test_remove_bg_format_conversion(self, tmp_path):
        """Test background removal with format conversion."""
        test_img = Image.new("RGB", (10, 10), color="red")
        buf = io.BytesIO()
        test_img.save(buf, format="PNG")
        img_bytes = buf.getvalue()

        mock_part = Mock()
        mock_part.inline_data = Mock(data=img_bytes)
        mock_candidate = Mock()
        mock_candidate.content.parts = [mock_part]
        mock_response = Mock(candidates=[mock_candidate])
        mock_response.prompt_feedback = None

        mock_client = Mock()
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client

        image_path = tmp_path / "input.png"
        test_img.save(str(image_path))
        output_path = tmp_path / "output.jpg"

        result = await client.remove_background(
            image_path, output_path, output_format="jpeg"
        )

        assert result.success is True

    @pytest.mark.asyncio
    async def test_remove_bg_failure(self, tmp_path):
        """A response without an image passes the edit error through."""
        client, _ = _client_returning(
            _no_image_response(types.FinishReason.IMAGE_SAFETY, parts=[])
        )

        image_path = tmp_path / "input.png"
        Image.new("RGB", (10, 10)).save(str(image_path))
        output_path = tmp_path / "output.png"

        result = await client.remove_background(image_path, output_path)

        assert result.success is False
        assert result.error == "No image returned (finish_reason=IMAGE_SAFETY)"
        assert result.data is None

    @pytest.mark.asyncio
    async def test_remove_bg_exception(self, tmp_path):
        """Test background removal handles exceptions."""
        mock_client = Mock()
        mock_client.aio.models.generate_content = AsyncMock(
            side_effect=Exception("Service unavailable")
        )

        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client

        image_path = tmp_path / "input.png"
        Image.new("RGB", (10, 10)).save(str(image_path))
        output_path = tmp_path / "output.png"

        result = await client.remove_background(image_path, output_path)

        assert result.success is False
        assert "Service unavailable" in result.error


class TestCallTextModel:
    """Tests for _call_text_model private method."""

    @pytest.mark.asyncio
    async def test_call_text_model_success(self):
        """Test successful text model call."""
        mock_part = Mock()
        mock_part.text = "Generated response text"
        mock_candidate = Mock()
        mock_candidate.content.parts = [mock_part]
        mock_response = Mock(candidates=[mock_candidate])
        mock_response.prompt_feedback = None

        mock_client = Mock()
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client

        result = await client._call_text_model("test prompt")

        assert result == "Generated response text"
        call_kwargs = mock_client.aio.models.generate_content.call_args[1]
        assert call_kwargs["model"] == TEXT_MODEL
        assert call_kwargs["contents"] == "test prompt"
        assert call_kwargs["config"].temperature is None

    @pytest.mark.asyncio
    async def test_call_text_model_empty(self):
        """Test text model returns empty string when no candidates."""
        mock_response = Mock(candidates=[])
        mock_response.prompt_feedback = None

        mock_client = Mock()
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client

        result = await client._call_text_model("test prompt")

        assert result == ""

    @pytest.mark.asyncio
    async def test_call_text_model_empty_parts(self):
        """Test text model returns empty string when parts list is empty."""
        mock_candidate = Mock()
        mock_candidate.content.parts = []
        mock_response = Mock(candidates=[mock_candidate])
        mock_response.prompt_feedback = None

        mock_client = Mock()
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client

        result = await client._call_text_model("test prompt")

        assert result == ""


class TestCallTextModelWithImage:
    """Tests for _call_text_model_with_image private method."""

    @pytest.mark.asyncio
    async def test_with_image_success(self, tmp_path):
        """Test successful text model call with image."""
        # Create a real small image for PIL.Image.open
        test_img = Image.new("RGB", (10, 10), color="blue")
        image_path = tmp_path / "test.png"
        test_img.save(str(image_path))

        mock_part = Mock()
        mock_part.text = "Description of the image"
        mock_candidate = Mock()
        mock_candidate.content.parts = [mock_part]
        mock_response = Mock(candidates=[mock_candidate])
        mock_response.prompt_feedback = None

        mock_client = Mock()
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client

        result = await client._call_text_model_with_image(
            image_path, "Describe this image"
        )

        assert result == "Description of the image"
        call_kwargs = mock_client.aio.models.generate_content.call_args[1]
        assert call_kwargs["model"] == TEXT_MODEL
        # Contents should be [image, prompt]
        contents = call_kwargs["contents"]
        assert len(contents) == 2
        assert isinstance(contents[0], types.Part)
        assert contents[0].inline_data.data == image_path.read_bytes()
        assert contents[1] == "Describe this image"

    @pytest.mark.asyncio
    async def test_with_image_empty(self, tmp_path):
        """Test text model with image returns empty on no candidates."""
        test_img = Image.new("RGB", (10, 10), color="green")
        image_path = tmp_path / "test.png"
        test_img.save(str(image_path))

        mock_response = Mock(candidates=[])
        mock_response.prompt_feedback = None

        mock_client = Mock()
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client

        result = await client._call_text_model_with_image(image_path, "Describe this")

        assert result == ""

    @pytest.mark.asyncio
    async def test_with_image_none_text(self, tmp_path):
        """Test text model with image returns empty when text is None."""
        test_img = Image.new("RGB", (10, 10), color="red")
        image_path = tmp_path / "test.png"
        test_img.save(str(image_path))

        mock_part = Mock()
        mock_part.text = None
        mock_candidate = Mock()
        mock_candidate.content.parts = [mock_part]
        mock_response = Mock(candidates=[mock_candidate])
        mock_response.prompt_feedback = None

        mock_client = Mock()
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client

        result = await client._call_text_model_with_image(image_path, "Describe this")

        assert result == ""


class TestPersonGenerationWarnOnly:
    """Tests for person_generation warn-only behavior on Gemini models."""

    @pytest.mark.asyncio
    async def test_gemini_preserves_model_with_person_generation(self, tmp_path):
        """person_generation on Gemini stays on Gemini (no auto-routing)."""
        test_img = Image.new("RGB", (10, 10), color="red")
        buf = io.BytesIO()
        test_img.save(buf, format="PNG")

        mock_part = Mock()
        mock_part.inline_data = Mock(data=buf.getvalue())
        mock_candidate = Mock()
        mock_candidate.content.parts = [mock_part]
        mock_response = Mock(candidates=[mock_candidate])
        mock_response.prompt_feedback = None

        mock_client = Mock()
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client
        output_path = tmp_path / "out.png"

        result = await client.generate(
            prompt="test image",
            output_path=output_path,
            person_generation="block",
        )

        assert result.success is True
        # Stayed on Gemini — generate_content called, NOT generate_images
        mock_client.aio.models.generate_content.assert_called_once()

    @pytest.mark.asyncio
    async def test_gemini_warns_on_person_generation(self, tmp_path):
        """person_generation on Gemini produces a warning."""
        test_img = Image.new("RGB", (10, 10), color="red")
        buf = io.BytesIO()
        test_img.save(buf, format="PNG")

        mock_part = Mock()
        mock_part.inline_data = Mock(data=buf.getvalue())
        mock_candidate = Mock()
        mock_candidate.content.parts = [mock_part]
        mock_response = Mock(candidates=[mock_candidate])
        mock_response.prompt_feedback = None

        mock_client = Mock()
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client
        output_path = tmp_path / "out.png"

        result = await client.generate(
            prompt="test image",
            output_path=output_path,
            person_generation="block",
        )

        assert result.success is True
        assert result.data is not None
        assert "warnings" in result.data
        assert len(result.data["warnings"]) == 1
        warning = result.data["warnings"][0]
        assert "person_generation='block'" in warning
        assert "not enforced" in warning
        assert "Imagen" not in warning
        assert "imagen" not in warning
        assert result.data["person_generation"] is None


class TestAdvancedEdit:
    """Tests for mode-driven editing via generate_content."""

    @staticmethod
    def _write_png(path, size=(10, 10), color="red"):
        """Write a small real PNG to ``path``."""
        Image.new("RGB", size, color=color).save(str(path))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", sorted(EDIT_MODE_INSTRUCTIONS))
    async def test_mode_template_wraps_prompt(self, tmp_path, mode):
        """Each mode sends the source image plus its instruction template."""
        image_path = tmp_path / "input.png"
        self._write_png(image_path)
        output_path = tmp_path / "edited.png"
        client, mock_client = _client_returning(_image_response(_png_bytes()))

        result = await client.advanced_edit(
            image_path=image_path,
            prompt="a red balloon",
            edit_mode=mode,
            output_path=output_path,
        )

        assert result.success is True
        assert output_path.exists()
        mock_client.aio.models.generate_content.assert_awaited_once()
        kwargs = mock_client.aio.models.generate_content.call_args.kwargs
        assert kwargs["model"] == "gemini-nano-banana-3"
        source, instruction = kwargs["contents"]
        assert isinstance(source, types.Part)
        assert source.inline_data.mime_type == "image/png"
        assert instruction == EDIT_MODE_INSTRUCTIONS[mode].format(
            prompt="a red balloon"
        )
        assert "a red balloon" in instruction

        data = result.data
        assert data["edit_mode"] == mode
        assert data["model"] == "gemini-nano-banana-3"
        assert data["method"] == "generative"
        assert data["mask_used"] is False
        assert data["image_size"] == "1K"
        assert data["image_path"] == str(output_path)
        assert "warnings" not in data

    @pytest.mark.asyncio
    async def test_mask_is_second_image_followed_by_instruction(self, tmp_path):
        """A mask goes after the source image, then the mask instruction."""
        image_path = tmp_path / "input.png"
        mask_path = tmp_path / "mask.png"
        self._write_png(image_path)
        self._write_png(mask_path, color="white")
        client, mock_client = _client_returning(_image_response(_png_bytes()))

        result = await client.advanced_edit(
            image_path=image_path,
            prompt="the object",
            edit_mode="inpaint_removal",
            output_path=tmp_path / "edited.png",
            mask_path=mask_path,
        )

        assert result.success is True
        contents = mock_client.aio.models.generate_content.call_args.kwargs["contents"]
        assert len(contents) == 4
        assert isinstance(contents[0], types.Part)
        assert isinstance(contents[1], types.Part)
        assert contents[0].inline_data.data == image_path.read_bytes()
        assert contents[1].inline_data.data == mask_path.read_bytes()
        assert contents[2] == MASK_INSTRUCTION
        assert contents[3] == EDIT_MODE_INSTRUCTIONS["inpaint_removal"].format(
            prompt="the object"
        )
        assert result.data["mask_used"] is True
        assert result.data["warnings"] == [MASK_GUIDANCE_WARNING]

    @pytest.mark.asyncio
    async def test_outpaint_leaves_aspect_ratio_free(self, tmp_path):
        """Outpainting must not pin the output to the source aspect ratio."""
        image_path = tmp_path / "input.png"
        self._write_png(image_path, size=(1600, 900))
        client, mock_client = _client_returning(_image_response(_png_bytes()))

        result = await client.advanced_edit(
            image_path=image_path,
            prompt="more sky",
            edit_mode="outpaint",
            output_path=tmp_path / "edited.png",
        )

        assert result.success is True
        config = mock_client.aio.models.generate_content.call_args.kwargs["config"]
        assert config.image_config.aspect_ratio is None
        assert config.image_config.image_size == "2K"

    @pytest.mark.asyncio
    async def test_other_modes_pin_aspect_ratio_to_source(self, tmp_path):
        """Non-outpaint modes keep the source's nearest supported ratio."""
        image_path = tmp_path / "input.png"
        self._write_png(image_path, size=(1600, 900))
        client, mock_client = _client_returning(_image_response(_png_bytes()))

        result = await client.advanced_edit(
            image_path=image_path,
            prompt="a beach",
            edit_mode="background_swap",
            output_path=tmp_path / "edited.png",
        )

        assert result.success is True
        config = mock_client.aio.models.generate_content.call_args.kwargs["config"]
        assert config.image_config.aspect_ratio == "16:9"
        assert config.image_config.image_size == "2K"
        assert config.response_modalities == ["IMAGE"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "size,expected",
        [
            ((10, 10), "1K"),
            ((1024, 10), "1K"),
            ((1500, 10), "2K"),
            ((10, 3000), "4K"),
        ],
    )
    async def test_image_size_matches_source_tier(self, tmp_path, size, expected):
        """The output tier is the smallest that covers the source's long edge."""
        image_path = tmp_path / "input.png"
        self._write_png(image_path, size=size)
        client, mock_client = _client_returning(_image_response(_png_bytes()))

        result = await client.advanced_edit(
            image_path=image_path,
            prompt="a hat",
            edit_mode="inpaint_insertion",
            output_path=tmp_path / "edited.png",
        )

        assert result.success is True
        config = mock_client.aio.models.generate_content.call_args.kwargs["config"]
        assert config.image_config.image_size == expected
        assert result.data["image_size"] == expected

    @pytest.mark.asyncio
    async def test_lite_model_drops_to_1k(self, tmp_path):
        """A 1K-only model gets 1K even when the source is larger."""
        image_path = tmp_path / "input.png"
        self._write_png(image_path, size=(1500, 10))
        client, mock_client = _client_returning(_image_response(_png_bytes()))

        result = await client.advanced_edit(
            image_path=image_path,
            prompt="watercolor",
            edit_mode="style_transfer",
            output_path=tmp_path / "edited.png",
            model="gemini-3.1-flash-lite-image",
        )

        assert result.success is True
        kwargs = mock_client.aio.models.generate_content.call_args.kwargs
        assert kwargs["model"] == "gemini-3.1-flash-lite-image"
        assert kwargs["config"].image_config.image_size == "1K"
        assert result.data["image_size"] == "1K"
        assert result.data["model"] == "gemini-3.1-flash-lite-image"

    @pytest.mark.asyncio
    async def test_non_panoramic_model_gets_nearest_standard_ratio(self, tmp_path):
        """A 5:1 source on the lite model is pinned to 21:9 with a warning."""
        image_path = tmp_path / "input.png"
        self._write_png(image_path, size=(1500, 300))
        client, mock_client = _client_returning(_image_response(_png_bytes()))

        result = await client.advanced_edit(
            image_path=image_path,
            prompt="edit",
            edit_mode="background_swap",
            output_path=tmp_path / "edited.png",
            model="gemini-3.1-flash-lite-image",
        )

        assert result.success is True
        config = mock_client.aio.models.generate_content.call_args.kwargs["config"]
        assert config.image_config.aspect_ratio == "21:9"
        warnings = result.data["warnings"]
        assert any("1500x300" in w and "21:9" in w for w in warnings)

    @pytest.mark.asyncio
    async def test_unknown_mode_fails_without_api_call(self, tmp_path):
        """An unknown edit mode returns a failed result and skips the API."""
        image_path = tmp_path / "input.png"
        self._write_png(image_path)
        client, mock_client = _client_returning(_image_response(_png_bytes()))

        result = await client.advanced_edit(
            image_path=image_path,
            prompt="edit",
            edit_mode="not_a_mode",
            output_path=tmp_path / "edited.png",
        )

        assert result.success is False
        assert result.error == "Unknown edit mode: not_a_mode"
        mock_client.aio.models.generate_content.assert_not_called()

    @pytest.mark.asyncio
    async def test_retired_model_fails_without_api_call(self, tmp_path):
        """A retired Imagen ID returns the migration error and skips the API."""
        image_path = tmp_path / "input.png"
        self._write_png(image_path)
        client, mock_client = _client_returning(_image_response(_png_bytes()))

        result = await client.advanced_edit(
            image_path=image_path,
            prompt="edit",
            edit_mode="background_swap",
            output_path=tmp_path / "edited.png",
            model="imagen-4.0-generate-001",
        )

        assert result.success is False
        assert "retired" in result.error
        assert "gemini-nano-banana-3" in result.error
        mock_client.aio.models.generate_content.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_image_reports_finish_reason(self, tmp_path):
        """A response without an image surfaces the finish reason."""
        image_path = tmp_path / "input.png"
        self._write_png(image_path)
        client, _ = _client_returning(
            _no_image_response(types.FinishReason.IMAGE_PROHIBITED_CONTENT)
        )

        result = await client.advanced_edit(
            image_path=image_path,
            prompt="edit",
            edit_mode="product_image",
            output_path=tmp_path / "edited.png",
        )

        assert result.success is False
        assert result.error == (
            "No image returned (finish_reason=IMAGE_PROHIBITED_CONTENT)"
        )

    @pytest.mark.asyncio
    async def test_api_error_is_classified(self, tmp_path):
        """API exceptions are mapped to user-facing messages."""
        image_path = tmp_path / "input.png"
        self._write_png(image_path)
        client, mock_client = _client_returning(None)
        mock_client.aio.models.generate_content = AsyncMock(
            side_effect=Exception("429 RESOURCE_EXHAUSTED: quota exceeded")
        )

        result = await client.advanced_edit(
            image_path=image_path,
            prompt="edit",
            edit_mode="background_swap",
            output_path=tmp_path / "edited.png",
        )

        assert result.success is False
        assert result.error.startswith("Rate limit exceeded")
        assert "quota exceeded" in result.error


class TestModelResolution:
    """Tests for retired model rejection and deprecated alias rewriting."""

    @staticmethod
    def _mock_image_client():
        """Build a mock genai client whose generate_content returns an image."""
        buf = io.BytesIO()
        Image.new("RGB", (10, 10), color="red").save(buf, format="PNG")

        mock_part = Mock()
        mock_part.inline_data = Mock(data=buf.getvalue())
        mock_candidate = Mock()
        mock_candidate.content.parts = [mock_part]
        mock_response = Mock(candidates=[mock_candidate])
        mock_response.prompt_feedback = None

        mock_client = Mock()
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)
        return mock_client

    @staticmethod
    def _write_input(path):
        Image.new("RGB", (10, 10), color="blue").save(str(path))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("retired_model", sorted(RETIRED_MODELS))
    async def test_generate_rejects_retired_imagen_model(self, tmp_path, retired_model):
        """Retired Imagen IDs fail fast with a migration error and no SDK call."""
        mock_client = self._mock_image_client()
        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client

        result = await client.generate(
            prompt="test",
            output_path=tmp_path / "out.png",
            model=retired_model,
        )

        assert result.success is False
        assert "retired" in result.error
        assert retired_model in result.error
        assert "gemini-nano-banana-3" in result.error
        assert "2026-" in result.error
        assert not (tmp_path / "out.png").exists()
        mock_client.aio.models.generate_content.assert_not_called()
        mock_client.models.generate_images.assert_not_called()

    @pytest.mark.asyncio
    async def test_generate_rejects_retired_default_model(self, tmp_path):
        """A retired model set as the client default is rejected too."""
        mock_client = self._mock_image_client()
        client = ImagenAPIClient(
            model_name="imagen-4.0-fast-generate-001", api_key="test-key"
        )
        client._genai_client = mock_client

        result = await client.generate(prompt="test", output_path=tmp_path / "o.png")

        assert result.success is False
        assert "retired" in result.error
        mock_client.aio.models.generate_content.assert_not_called()

    @pytest.mark.asyncio
    async def test_edit_rejects_retired_imagen_model(self, tmp_path):
        """edit() applies the same retired model rejection."""
        mock_client = self._mock_image_client()
        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client
        input_path = tmp_path / "input.png"
        self._write_input(input_path)

        result = await client.edit(
            prompt="add clouds",
            input_path=input_path,
            output_path=tmp_path / "out.png",
            model="imagen-4.0-generate-001",
        )

        assert result.success is False
        assert "retired" in result.error
        assert "gemini-nano-banana-3" in result.error
        mock_client.aio.models.generate_content.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "old_id,new_id",
        sorted(DEPRECATED_MODEL_ALIASES.items()),
    )
    async def test_generate_rewrites_preview_alias(self, tmp_path, old_id, new_id):
        """Shut-down preview IDs call the stable model and add a warning."""
        mock_client = self._mock_image_client()
        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client

        result = await client.generate(
            prompt="test",
            output_path=tmp_path / "out.png",
            model=old_id,
        )

        assert result.success is True
        call_kwargs = mock_client.aio.models.generate_content.call_args.kwargs
        assert call_kwargs["model"] == new_id
        assert result.data["model"] == new_id
        assert len(result.data["warnings"]) == 1
        assert old_id in result.data["warnings"][0]
        assert new_id in result.data["warnings"][0]

    @pytest.mark.asyncio
    async def test_generate_alias_and_person_generation_warnings_combine(
        self, tmp_path
    ):
        """Alias and person_generation warnings share one warnings list."""
        mock_client = self._mock_image_client()
        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client

        result = await client.generate(
            prompt="test",
            output_path=tmp_path / "out.png",
            model="gemini-3.1-flash-image-preview",
            person_generation="allow",
        )

        assert result.success is True
        warnings = result.data["warnings"]
        assert len(warnings) == 2
        assert "gemini-3.1-flash-image-preview" in warnings[0]
        assert "person_generation='allow'" in warnings[1]
        assert "Imagen" not in warnings[1]

    @pytest.mark.asyncio
    async def test_generate_stable_model_has_no_warnings_key(self, tmp_path):
        """Stable models without person_generation add no warnings key."""
        mock_client = self._mock_image_client()
        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client

        result = await client.generate(
            prompt="test",
            output_path=tmp_path / "out.png",
            model="gemini-3.1-flash-image",
        )

        assert result.success is True
        assert result.data["model"] == "gemini-3.1-flash-image"
        assert "warnings" not in result.data

    @pytest.mark.asyncio
    async def test_generate_default_model_is_nano_banana_3(self, tmp_path):
        """With no model set, generate_content gets gemini-nano-banana-3."""
        mock_client = self._mock_image_client()
        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client

        result = await client.generate(prompt="test", output_path=tmp_path / "o.png")

        assert result.success is True
        call_kwargs = mock_client.aio.models.generate_content.call_args.kwargs
        assert call_kwargs["model"] == "gemini-nano-banana-3"
        assert result.data["model"] == "gemini-nano-banana-3"

    @pytest.mark.asyncio
    async def test_generate_does_not_rewrite_legacy_stable_ids(self, tmp_path):
        """The deprecated gemini-2.5-flash-image still resolves unchanged."""
        mock_client = self._mock_image_client()
        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client

        result = await client.generate(
            prompt="test",
            output_path=tmp_path / "out.png",
            model="gemini-2.5-flash-image",
        )

        assert result.success is True
        call_kwargs = mock_client.aio.models.generate_content.call_args.kwargs
        assert call_kwargs["model"] == "gemini-2.5-flash-image"
        assert "warnings" not in result.data

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "old_id,new_id",
        sorted(DEPRECATED_MODEL_ALIASES.items()),
    )
    async def test_edit_rewrites_preview_alias(self, tmp_path, old_id, new_id):
        """edit() rewrites preview IDs and reports the substitution."""
        mock_client = self._mock_image_client()
        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client
        input_path = tmp_path / "input.png"
        self._write_input(input_path)

        result = await client.edit(
            prompt="add clouds",
            input_path=input_path,
            output_path=tmp_path / "out.png",
            model=old_id,
        )

        assert result.success is True
        call_kwargs = mock_client.aio.models.generate_content.call_args.kwargs
        assert call_kwargs["model"] == new_id
        assert result.data["model"] == new_id
        assert len(result.data["warnings"]) == 1
        assert old_id in result.data["warnings"][0]
        assert new_id in result.data["warnings"][0]

    @pytest.mark.asyncio
    async def test_edit_stable_model_has_no_warnings_key(self, tmp_path):
        """edit() with a stable model adds no warnings key."""
        mock_client = self._mock_image_client()
        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client
        input_path = tmp_path / "input.png"
        self._write_input(input_path)

        result = await client.edit(
            prompt="add clouds",
            input_path=input_path,
            output_path=tmp_path / "out.png",
        )

        assert result.success is True
        assert result.data["model"] == "gemini-nano-banana-3"
        assert "warnings" not in result.data


class TestAnalysisModelOverride:
    """Tests that analysis methods default to TEXT_MODEL and honor overrides."""

    @staticmethod
    def _text_client(text):
        mock_part = Mock()
        mock_part.text = text
        mock_candidate = Mock()
        mock_candidate.content.parts = [mock_part]
        mock_response = Mock(candidates=[mock_candidate])
        mock_response.prompt_feedback = None

        mock_client = Mock()
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)
        return mock_client

    @staticmethod
    def _image(tmp_path, name="img.png"):
        path = tmp_path / name
        Image.new("RGB", (10, 10), color="red").save(str(path))
        return path

    @pytest.mark.asyncio
    async def test_analyze_defaults_to_text_model(self, tmp_path):
        """analyze() calls gemini-3.5-flash-lite by default."""
        mock_client = self._text_client("a red square")
        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client

        result = await client.analyze(self._image(tmp_path))

        assert result.success is True
        call_kwargs = mock_client.aio.models.generate_content.call_args.kwargs
        assert call_kwargs["model"] == "gemini-3.5-flash-lite"

    @pytest.mark.asyncio
    async def test_analyze_honors_model_override(self, tmp_path):
        """analyze() passes a model override to the SDK."""
        mock_client = self._text_client("a red square")
        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client

        await client.analyze(self._image(tmp_path), model="gemini-3.8-flash")

        call_kwargs = mock_client.aio.models.generate_content.call_args.kwargs
        assert call_kwargs["model"] == "gemini-3.8-flash"

    @pytest.mark.asyncio
    async def test_extract_text_defaults_to_text_model(self, tmp_path):
        """extract_text() calls gemini-3.5-flash-lite by default."""
        mock_client = self._text_client('{"text": "hi", "blocks": []}')
        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client

        await client.extract_text(self._image(tmp_path))

        call_kwargs = mock_client.aio.models.generate_content.call_args.kwargs
        assert call_kwargs["model"] == "gemini-3.5-flash-lite"

    @pytest.mark.asyncio
    async def test_detect_objects_honors_model_override(self, tmp_path):
        """detect_objects() passes a model override to the SDK."""
        mock_client = self._text_client("[]")
        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client

        await client.detect_objects(self._image(tmp_path), model="gemini-3.8-flash")

        call_kwargs = mock_client.aio.models.generate_content.call_args.kwargs
        assert call_kwargs["model"] == "gemini-3.8-flash"

    @pytest.mark.asyncio
    async def test_compare_images_honors_model_override(self, tmp_path):
        """compare_images() passes a model override to the SDK."""
        mock_client = self._text_client("they differ")
        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client

        await client.compare_images(
            [self._image(tmp_path, "a.png"), self._image(tmp_path, "b.png")],
            model="gemini-3.8-flash",
        )

        call_kwargs = mock_client.aio.models.generate_content.call_args.kwargs
        assert call_kwargs["model"] == "gemini-3.8-flash"

    @pytest.mark.asyncio
    async def test_optimize_prompt_defaults_and_overrides(self):
        """optimize_prompt() defaults to the text model and honors overrides."""
        mock_client = self._text_client("a vivid prompt")
        client = ImagenAPIClient(api_key="test-key")
        client._genai_client = mock_client

        await client.optimize_prompt("a cat")
        default_kwargs = mock_client.aio.models.generate_content.call_args.kwargs
        assert default_kwargs["model"] == "gemini-3.5-flash-lite"

        await client.optimize_prompt("a cat", model="gemini-3.8-flash")
        override_kwargs = mock_client.aio.models.generate_content.call_args.kwargs
        assert override_kwargs["model"] == "gemini-3.8-flash"


class TestUpscale:
    """Tests for generative upscale via generate_content."""

    @staticmethod
    def _write_png(path, size=(1024, 1024)):
        """Write a solid-colour PNG of the given size to ``path``."""
        Image.new("RGB", size, color="red").save(str(path))

    @pytest.mark.asyncio
    async def test_upscale_direct_upsampling_with_default_model(self, tmp_path):
        """Default NB3 sends image-only direct upsampling (task=UPSCALE, v1beta)."""
        image_path = tmp_path / "input.png"
        self._write_png(image_path)
        output_path = tmp_path / "upscaled.png"
        client, mock_client = _client_returning(
            _image_response(_png_bytes(size=(32, 32), color="green"))
        )

        result = await client.upscale(
            image_path=image_path, output_path=output_path, upscale_factor="x2"
        )

        assert result.success is True
        assert output_path.exists()
        assert result.image_paths == [str(output_path)]
        mock_client.aio.models.generate_content.assert_awaited_once()
        kwargs = mock_client.aio.models.generate_content.call_args.kwargs
        assert kwargs["model"] == "gemini-nano-banana-3"
        # Direct upsampling is image-only (no text prompt, no aspect_ratio)
        assert len(kwargs["contents"]) == 1
        source = kwargs["contents"][0]
        assert isinstance(source, types.Part)
        assert source.inline_data.data == image_path.read_bytes()
        config = kwargs["config"]
        assert config.response_modalities == ["IMAGE"]
        assert config.image_config.task == types.ImageTask.UPSCALE
        assert config.image_config.image_size == "2K"
        assert config.image_config.aspect_ratio is None
        assert config.http_options.api_version == "v1beta"
        assert config.http_options.timeout == 300_000

        data = result.data
        assert data["upscale_factor"] == "x2"
        assert data["model"] == "gemini-nano-banana-3"
        assert data["method"] == "direct_upsampling"
        assert data["image_size"] == "2K"
        assert data["source_size"] == [1024, 1024]
        assert data["output_size"] == [32, 32]
        assert data["image_path"] == str(output_path)
        assert data["warnings"] == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "size, factor, expected_size, warning",
        [
            # Tiers are scale factors: 2K doubles each edge, 4K and 8K
            # multiply it by four, and each caps the output area.
            ((1344, 756), "x2", "2K", None),
            ((1344, 756), "x4", "4K", None),
            ((800, 600), "x2", "2K", None),
            ((800, 600), "x4", "4K", None),
            (
                (1920, 1080),
                "x4",
                "4K",
                "x4 would need about 33.2 MP, but 4K output is capped at about "
                "16.8 MP (about 2.8x the source).",
            ),
            (
                (1100, 1100),
                "x4",
                "4K",
                "x4 would need about 19.4 MP, but 4K output is capped at about "
                "16.8 MP (about 3.7x the source).",
            ),
            (
                (3000, 500),
                "x2",
                "2K",
                "x2 would need about 6.0 MP, but 2K output is capped at about "
                "4.2 MP (about 1.7x the source).",
            ),
            ((1800, 1800), "x4", "8K", None),
            (
                (3000, 2000),
                "x2",
                "4K",
                "x2 would need about 24.0 MP, but 4K output is capped at about "
                "16.8 MP (about 1.7x the source).",
            ),
            (
                (3000, 2000),
                "x4",
                "8K",
                "x4 would need about 96.0 MP, but 8K output is capped at about "
                "67.1 MP (about 3.3x the source).",
            ),
        ],
    )
    async def test_upscale_factor_picks_the_tier_that_gives_that_factor(
        self, tmp_path, size, factor, expected_size, warning
    ):
        """x2 never lands in the 4K tier a source this small would quadruple in."""
        image_path = tmp_path / "input.png"
        self._write_png(image_path, size=size)
        client, mock_client = _client_returning(_image_response(_png_bytes()))

        result = await client.upscale(
            image_path=image_path,
            output_path=tmp_path / "upscaled.png",
            upscale_factor=factor,
        )

        assert result.success is True, result.error
        mock_client.aio.models.generate_content.assert_awaited_once()
        config = mock_client.aio.models.generate_content.call_args.kwargs["config"]
        assert config.image_config.image_size == expected_size
        assert result.data["image_size"] == expected_size
        assert result.data["warnings"] == ([warning] if warning else [])

    @pytest.mark.asyncio
    async def test_upscale_generative_fallback_on_nb21(self, tmp_path):
        """NB 2.1 uses generative re-render with instruction and aspect ratio."""
        image_path = tmp_path / "input.png"
        self._write_png(image_path, size=(1600, 900))
        client, mock_client = _client_returning(_image_response(_png_bytes()))

        result = await client.upscale(
            image_path=image_path,
            output_path=tmp_path / "upscaled.png",
            upscale_factor="x2",
            model="gemini-nano-banana-2.1",
        )

        assert result.success is True
        kwargs = mock_client.aio.models.generate_content.call_args.kwargs
        assert kwargs["model"] == "gemini-nano-banana-2.1"
        source, instruction = kwargs["contents"]
        assert isinstance(source, types.Part)
        assert instruction == UPSCALE_INSTRUCTION
        config = kwargs["config"]
        assert config.image_config.aspect_ratio == "16:9"
        assert config.image_config.image_size == "4K"
        assert result.data["method"] == "generative"
        assert result.data["warnings"] == [GENERATIVE_UPSCALE_WARNING]

    @pytest.mark.asyncio
    async def test_upscale_x4_targets_4k_with_model_override(self, tmp_path):
        """x4 from 1K asks for 4K and honours the model override."""
        image_path = tmp_path / "input.png"
        self._write_png(image_path)
        client, mock_client = _client_returning(_image_response(_png_bytes()))

        result = await client.upscale(
            image_path=image_path,
            output_path=tmp_path / "upscaled.png",
            upscale_factor="x4",
            model="gemini-3-pro-image",
        )

        assert result.success is True
        kwargs = mock_client.aio.models.generate_content.call_args.kwargs
        assert kwargs["model"] == "gemini-3-pro-image"
        assert kwargs["config"].image_config.image_size == "4K"
        assert result.data["image_size"] == "4K"
        assert result.data["model"] == "gemini-3-pro-image"

    @pytest.mark.asyncio
    async def test_upscale_cap_warning_is_reported_on_nb21(self, tmp_path):
        """x2 beyond 4K on NB 2.1 is capped at 4K with a warning."""
        image_path = tmp_path / "input.png"
        self._write_png(image_path, size=(3000, 10))
        client, _ = _client_returning(_image_response(_png_bytes()))

        result = await client.upscale(
            image_path=image_path,
            output_path=tmp_path / "upscaled.png",
            upscale_factor="x2",
            model="gemini-nano-banana-2.1",
        )

        assert result.success is True
        assert result.data["image_size"] == "4K"
        warnings = result.data["warnings"]
        assert warnings[0] == GENERATIVE_UPSCALE_WARNING
        assert "6000px" in warnings[1]
        assert "capped at 4K" in warnings[1]

    @pytest.mark.asyncio
    async def test_upscale_clamps_panoramic_ratio_for_pro_model(self, tmp_path):
        """gemini-3-pro-image has no panoramic output; 4:1 becomes 21:9."""
        image_path = tmp_path / "input.png"
        self._write_png(image_path, size=(2000, 500))
        client, mock_client = _client_returning(_image_response(_png_bytes()))

        result = await client.upscale(
            image_path=image_path,
            output_path=tmp_path / "upscaled.png",
            upscale_factor="x2",
            model="gemini-3-pro-image",
        )

        assert result.success is True
        config = mock_client.aio.models.generate_content.call_args.kwargs["config"]
        assert config.image_config.aspect_ratio == "21:9"
        warnings = result.data["warnings"]
        assert warnings[0] == GENERATIVE_UPSCALE_WARNING
        assert any("2000x500" in w and "21:9" in w for w in warnings)

    @pytest.mark.asyncio
    async def test_upscale_keeps_panoramic_ratio_for_nb21(self, tmp_path):
        """NB 2.1 honours 4:1, so no ratio warning is added."""
        image_path = tmp_path / "input.png"
        self._write_png(image_path, size=(2000, 500))
        client, mock_client = _client_returning(_image_response(_png_bytes()))

        result = await client.upscale(
            image_path=image_path,
            output_path=tmp_path / "upscaled.png",
            upscale_factor="x2",
            model="gemini-nano-banana-2.1",
        )

        assert result.success is True
        config = mock_client.aio.models.generate_content.call_args.kwargs["config"]
        assert config.image_config.aspect_ratio == "4:1"
        assert result.data["warnings"] == [GENERATIVE_UPSCALE_WARNING]

    @pytest.mark.asyncio
    async def test_upscale_rejects_1k_only_model(self, tmp_path):
        """A 1K-only model cannot reach 2K; the error names the alternatives."""
        image_path = tmp_path / "input.png"
        self._write_png(image_path)
        client, mock_client = _client_returning(_image_response(_png_bytes()))

        result = await client.upscale(
            image_path=image_path,
            output_path=tmp_path / "upscaled.png",
            upscale_factor="x2",
            model="gemini-3.1-flash-lite-image",
        )

        assert result.success is False
        assert result.error.startswith("gemini-3.1-flash-lite-image cannot output 2K")
        assert "gemini-nano-banana-3" in result.error
        assert "gemini-3-pro-image" in result.error
        mock_client.aio.models.generate_content.assert_not_called()

    @pytest.mark.asyncio
    async def test_upscale_rejects_retired_imagen_model(self, tmp_path):
        """A retired Imagen ID returns the migration error and skips the API."""
        image_path = tmp_path / "input.png"
        self._write_png(image_path)
        client, mock_client = _client_returning(_image_response(_png_bytes()))

        result = await client.upscale(
            image_path=image_path,
            output_path=tmp_path / "upscaled.png",
            upscale_factor="x2",
            model="imagen-4.0-generate-001",
        )

        assert result.success is False
        assert "retired" in result.error
        assert "gemini-nano-banana-3" in result.error
        mock_client.aio.models.generate_content.assert_not_called()

    @pytest.mark.asyncio
    async def test_upscale_rewrites_preview_alias_with_warning(self, tmp_path):
        """A shut-down preview ID is rewritten and the warning is appended."""
        image_path = tmp_path / "input.png"
        self._write_png(image_path)
        client, mock_client = _client_returning(_image_response(_png_bytes()))

        result = await client.upscale(
            image_path=image_path,
            output_path=tmp_path / "upscaled.png",
            upscale_factor="x2",
            model="gemini-3-pro-image-preview",
        )

        assert result.success is True
        kwargs = mock_client.aio.models.generate_content.call_args.kwargs
        assert kwargs["model"] == "gemini-3-pro-image"
        assert result.data["model"] == "gemini-3-pro-image"
        assert any("gemini-3-pro-image-preview" in w for w in result.data["warnings"])

    @pytest.mark.asyncio
    async def test_upscale_source_already_4k_fails_on_nb21(self, tmp_path):
        """A 4K source cannot be upscaled on a 4K-max model."""
        image_path = tmp_path / "input.png"
        self._write_png(image_path, size=(4096, 10))
        client, mock_client = _client_returning(_image_response(_png_bytes()))

        result = await client.upscale(
            image_path=image_path,
            output_path=tmp_path / "upscaled.png",
            upscale_factor="x2",
            model="gemini-nano-banana-2.1",
        )

        assert result.success is False
        assert "already 4096px" in result.error
        mock_client.aio.models.generate_content.assert_not_called()

    @pytest.mark.asyncio
    async def test_upscale_no_image_reports_finish_reason(self, tmp_path):
        """A response without an image surfaces the finish reason."""
        image_path = tmp_path / "input.png"
        self._write_png(image_path)
        output_path = tmp_path / "upscaled.png"
        client, _ = _client_returning(
            _no_image_response(types.FinishReason.IMAGE_SAFETY)
        )

        result = await client.upscale(
            image_path=image_path, output_path=output_path, upscale_factor="x4"
        )

        assert result.success is False
        assert result.error == "No image returned (finish_reason=IMAGE_SAFETY)"
        assert not output_path.exists()


class TestBackendSelection:
    """Backend detection and google-genai client construction."""

    @pytest.fixture(autouse=True)
    def _clear_credential_env(self, monkeypatch):
        for var in CREDENTIAL_ENV_VARS:
            monkeypatch.delenv(var, raising=False)

    def test_no_credentials_defaults_to_gemini_api(self):
        client = ImagenAPIClient()
        assert client.backend == BACKEND_GEMINI_API
        assert client.project_id is None
        assert client.location == DEFAULT_VERTEX_LOCATION == "global"

    def test_api_key_selects_gemini_api(self):
        client = ImagenAPIClient(api_key="test-key")
        assert client.backend == BACKEND_GEMINI_API

    def test_project_without_key_selects_vertex_ai(self):
        client = ImagenAPIClient(project_id="my-project")
        assert client.backend == BACKEND_VERTEX_AI
        assert client.project_id == "my-project"
        assert client.location == "global"

    def test_project_env_without_key_selects_vertex_ai(self, monkeypatch):
        monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "my-project")
        monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us")
        client = ImagenAPIClient()
        assert client.backend == BACKEND_VERTEX_AI
        assert client.project_id == "my-project"
        assert client.location == "us"

    @pytest.mark.parametrize(
        "var", ["GOOGLE_API_KEY", "GOOGLE_GENERATIVE_AI_API_KEY", "GEMINI_API_KEY"]
    )
    def test_key_env_with_project_selects_gemini_api(self, monkeypatch, var):
        monkeypatch.setenv(var, "env-key")
        client = ImagenAPIClient(project_id="my-project")
        assert client.backend == BACKEND_GEMINI_API

    def test_explicit_backend_overrides_detection(self):
        client = ImagenAPIClient(
            api_key="test-key", backend=BACKEND_VERTEX_AI, project_id="my-project"
        )
        assert client.backend == BACKEND_VERTEX_AI

    @pytest.mark.parametrize(
        "var", ["GOOGLE_GENAI_USE_VERTEXAI", "GOOGLE_GENAI_USE_ENTERPRISE"]
    )
    def test_sdk_switch_prefers_vertex_ai_over_key(self, monkeypatch, var):
        monkeypatch.setenv("GOOGLE_API_KEY", "env-key")
        monkeypatch.setenv(var, "true")
        client = ImagenAPIClient(project_id="my-project")
        assert client.backend == BACKEND_VERTEX_AI

    def test_sdk_switch_without_project_stays_on_gemini_api(self, monkeypatch):
        monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
        client = ImagenAPIClient(api_key="test-key")
        assert client.backend == BACKEND_GEMINI_API

    @patch("google.genai.Client")
    def test_gemini_client_pins_vertexai_false_despite_sdk_switch(
        self, mock_client_cls, monkeypatch
    ):
        """The SDK would reroute an API key to Vertex AI unless told not to."""
        monkeypatch.setenv("GOOGLE_GENAI_USE_ENTERPRISE", "true")
        client = ImagenAPIClient(api_key="test-key")

        client._get_genai_client()

        kwargs = mock_client_cls.call_args.kwargs
        assert kwargs["vertexai"] is False
        assert kwargs["api_key"] == "test-key"

    @patch("google.genai.Client")
    def test_vertex_client_construction(self, mock_client_cls):
        client = ImagenAPIClient(project_id="my-project", location="global")

        genai_client = client._get_genai_client()

        mock_client_cls.assert_called_once()
        kwargs = mock_client_cls.call_args.kwargs
        assert kwargs["vertexai"] is True
        assert kwargs["project"] == "my-project"
        assert kwargs["location"] == "global"
        assert "api_key" not in kwargs
        retry = kwargs["http_options"].retry_options
        assert retry.attempts == RETRY_ATTEMPTS == 5
        assert retry.http_status_codes == RETRY_STATUS_CODES
        assert 429 in retry.http_status_codes
        assert genai_client is mock_client_cls.return_value
        # The client is cached.
        assert client._get_genai_client() is genai_client
        mock_client_cls.assert_called_once()

    @patch("google.genai.Client")
    def test_gemini_client_construction(self, mock_client_cls):
        client = ImagenAPIClient(api_key="test-key")

        client._get_genai_client()

        kwargs = mock_client_cls.call_args.kwargs
        assert kwargs["api_key"] == "test-key"
        assert kwargs["vertexai"] is False
        assert "project" not in kwargs
        assert "location" not in kwargs
        assert kwargs["http_options"].retry_options.attempts == 5

    @patch("google.genai.Client")
    def test_gemini_client_uses_env_key(self, mock_client_cls, monkeypatch):
        monkeypatch.setenv("GOOGLE_GENERATIVE_AI_API_KEY", "env-key")
        client = ImagenAPIClient()

        client._get_genai_client()

        assert mock_client_cls.call_args.kwargs["api_key"] == "env-key"

    @patch("google.genai.Client")
    def test_vertex_without_project_raises(self, mock_client_cls):
        client = ImagenAPIClient(backend=BACKEND_VERTEX_AI)

        with pytest.raises(ValueError, match="GOOGLE_CLOUD_PROJECT"):
            client._get_genai_client()

        mock_client_cls.assert_not_called()

    @patch("google.genai.Client")
    def test_gemini_without_key_raises(self, mock_client_cls):
        client = ImagenAPIClient()

        with pytest.raises(ValueError, match="No credentials found"):
            client._get_genai_client()

        mock_client_cls.assert_not_called()

    def test_beta_api_version_routes_gemini_to_v1beta_and_vertex_to_default(self):
        gemini_client = ImagenAPIClient(api_key="test-key")
        vertex_client = ImagenAPIClient(project_id="my-project")

        assert gemini_client._beta_api_version() == "v1beta"
        assert vertex_client._beta_api_version() is None

    def test_http_options_optional_api_version(self):
        default_opts = ImagenAPIClient._http_options()
        beta_opts = ImagenAPIClient._http_options(api_version="v1beta")

        assert default_opts.api_version is None
        assert beta_opts.api_version == "v1beta"
        assert beta_opts.retry_options.attempts == RETRY_ATTEMPTS


class TestExtractImages:
    """Tests for _extract_images response handling."""

    def test_returns_inline_images(self):
        images, reason = ImagenAPIClient._extract_images(_image_response(_png_bytes()))
        assert len(images) == 1
        assert isinstance(images[0], Image.Image)
        assert reason is None

    @pytest.mark.parametrize("candidates", [None, []])
    def test_no_candidates(self, candidates):
        response = Mock(candidates=candidates)

        images, reason = ImagenAPIClient._extract_images(response)

        assert images == []
        assert reason == "No image returned (finish_reason=no candidates)"

    def test_candidate_without_content(self):
        candidate = Mock()
        candidate.content = None
        candidate.finish_reason = types.FinishReason.NO_IMAGE
        response = Mock(candidates=[candidate])

        images, reason = ImagenAPIClient._extract_images(response)

        assert images == []
        assert reason == "No image returned (finish_reason=NO_IMAGE)"

    def test_parts_none_with_image_safety(self):
        response = _no_image_response(types.FinishReason.IMAGE_SAFETY, parts=None)

        images, reason = ImagenAPIClient._extract_images(response)

        assert images == []
        assert reason == "No image returned (finish_reason=IMAGE_SAFETY)"

    def test_text_only_parts_append_text(self):
        part = Mock()
        part.inline_data = None
        part.text = "  I cannot create that image.  "
        response = _no_image_response(types.FinishReason.STOP, parts=[part])

        images, reason = ImagenAPIClient._extract_images(response)

        assert images == []
        assert reason == (
            "No image returned (finish_reason=STOP): I cannot create that image."
        )

    def test_inline_part_without_data_is_skipped(self):
        part = Mock()
        part.inline_data = Mock(data=None)
        part.text = None
        response = _no_image_response(types.FinishReason.STOP, parts=[part])

        images, reason = ImagenAPIClient._extract_images(response)

        assert images == []
        assert reason == "No image returned (finish_reason=STOP)"

    def test_undecodable_inline_data_is_reported(self):
        part = Mock()
        part.inline_data = Mock(data=b"notanimage")
        part.text = None
        response = _no_image_response(types.FinishReason.STOP, parts=[part])

        images, reason = ImagenAPIClient._extract_images(response)

        assert images == []
        assert reason == (
            "No image returned (finish_reason=STOP); 1 undecodable image part(s)"
        )

    def test_undecodable_part_does_not_hide_a_good_image(self):
        bad = Mock()
        bad.inline_data = Mock(data=b"notanimage")
        good = Mock()
        good.inline_data = Mock(data=_png_bytes())
        response = _no_image_response(types.FinishReason.STOP, parts=[bad, good])

        images, reason = ImagenAPIClient._extract_images(response)

        assert len(images) == 1
        assert reason is None

    def test_string_finish_reason(self):
        response = _no_image_response("IMAGE_OTHER", parts=[])

        _, reason = ImagenAPIClient._extract_images(response)

        assert reason == "No image returned (finish_reason=IMAGE_OTHER)"

    def test_missing_finish_reason(self):
        response = _no_image_response(None, parts=[])

        _, reason = ImagenAPIClient._extract_images(response)

        assert reason == "No image returned (finish_reason=unknown)"


class TestSdkImageSize:
    """Tool-facing size tiers map to the values the API accepts."""

    @pytest.mark.parametrize(
        "given,expected",
        [("0.5K", "512px"), ("1K", "1K"), ("2K", "2K"), ("4K", "4K"), (None, None)],
    )
    def test_maps_tool_sizes(self, given, expected):
        assert ImagenAPIClient._sdk_image_size(given) == expected

    @pytest.mark.asyncio
    async def test_generate_sends_512px_for_half_k(self, tmp_path):
        client, mock_client = _client_returning(_image_response(_png_bytes()))

        result = await client.generate(
            prompt="a cat",
            output_path=tmp_path / "out.png",
            image_size="0.5K",
            model="gemini-3.1-flash-image",
        )

        assert result.success is True
        config = mock_client.aio.models.generate_content.call_args.kwargs["config"]
        assert config.image_config.image_size == "512px"
        assert result.data["image_size"] == "0.5K"

    @pytest.mark.asyncio
    async def test_generate_passes_2k_through(self, tmp_path):
        client, mock_client = _client_returning(_image_response(_png_bytes()))

        result = await client.generate(
            prompt="a cat", output_path=tmp_path / "out.png", image_size="2K"
        )

        assert result.success is True
        config = mock_client.aio.models.generate_content.call_args.kwargs["config"]
        assert config.image_config.image_size == "2K"


class TestGeometryHelpers:
    """Aspect ratio, size tier, and upscale target selection."""

    @pytest.mark.parametrize(
        "width,height,expected",
        [
            (1024, 1024, "1:1"),
            (2048, 512, "4:1"),
            (1600, 900, "16:9"),
            (900, 1600, "9:16"),
            (3000, 2000, "3:2"),
            (0, 100, "1:1"),
            (100, 0, "1:1"),
        ],
    )
    def test_nearest_aspect_ratio(self, width, height, expected):
        assert ImagenAPIClient._nearest_aspect_ratio(width, height) == expected

    def test_nearest_aspect_ratio_is_symmetric_in_log_space(self):
        """A wide source and its tall mirror get mirrored ratios."""
        assert ImagenAPIClient._nearest_aspect_ratio(3100, 1000) == "4:1"
        assert ImagenAPIClient._nearest_aspect_ratio(1000, 3100) == "1:4"

    @pytest.mark.parametrize(
        "model,expected",
        [
            ("gemini-nano-banana-2.1", "4:1"),
            ("gemini-3.1-flash-image", "4:1"),
            ("gemini-3-pro-image", "21:9"),
            ("gemini-3.1-flash-lite-image", "21:9"),
            ("gemini-2.5-flash-image", "21:9"),
            ("custom-model", "4:1"),
            (None, "4:1"),
        ],
    )
    def test_nearest_aspect_ratio_respects_model_support(self, model, expected):
        assert ImagenAPIClient._nearest_aspect_ratio(2048, 512, model) == expected

    def test_tall_source_on_non_panoramic_model(self):
        ratio = ImagenAPIClient._nearest_aspect_ratio(512, 2048, "gemini-3-pro-image")
        assert ratio == "9:16"

    def test_aspect_ratio_warning_only_when_shape_drifts(self):
        warn = ImagenAPIClient._aspect_ratio_warning
        assert warn(1600, 900, "16:9", "m") is None
        assert warn(1040, 1000, "1:1", "m") is None
        assert warn(0, 10, "1:1", "m") is None
        warning = warn(2048, 512, "21:9", "gemini-3-pro-image")
        assert warning is not None
        assert "2048x512" in warning
        assert "21:9" in warning
        assert "gemini-3-pro-image" in warning

    @pytest.mark.asyncio
    async def test_list_models_panoramic_flags_match_aspect_support(self):
        """The metadata shown to users agrees with the ratio clamp."""
        result = await ImagenAPIClient(api_key="test-key").list_models()

        for model in result.data["models"]:
            expected = "4:1" in supported_aspect_ratios(model["name"])
            assert model["capabilities"]["panoramic"] is expected, model["name"]

    @pytest.mark.parametrize(
        "edge,expected",
        [
            (1, "1K"),
            (512, "1K"),
            (1024, "1K"),
            (1025, "2K"),
            (2048, "2K"),
            (2049, "4K"),
            (4096, "4K"),
            (9000, "4K"),
        ],
    )
    def test_size_tier_for_edge(self, edge, expected):
        assert ImagenAPIClient._size_tier_for_edge(edge) == expected

    @pytest.mark.parametrize(
        "size, factor, allow_8k, expected",
        [
            ((100, 100), "x2", False, ("2K", None, None)),
            ((1024, 1024), "x2", False, ("2K", None, None)),
            ((1344, 756), "x2", False, ("2K", None, None)),
            ((1344, 756), "x4", False, ("4K", None, None)),
            ((800, 600), "x4", False, ("4K", None, None)),
            ((2000, 1500), "x2", False, ("4K", None, None)),
            ((2000, 1100), "x2", True, ("4K", None, None)),
            ((2000, 1100), "x4", True, ("8K", None, None)),
            (
                (2000, 1100),
                "x4",
                False,
                (
                    "4K",
                    "x4 would need about 35.2 MP, but 4K output is capped at about "
                    "16.8 MP (about 2.8x the source).",
                    None,
                ),
            ),
            ((4096, 300), "x4", True, ("8K", None, None)),
            (
                (8192, 8192),
                "x2",
                True,
                (
                    None,
                    None,
                    "Image is already 67.1 MP; direct upsampling outputs at most "
                    "about 67.1 MP (8K).",
                ),
            ),
            (
                (9000, 8000),
                "x2",
                True,
                (
                    None,
                    None,
                    "Image is already 72.0 MP; direct upsampling outputs at most "
                    "about 67.1 MP (8K).",
                ),
            ),
        ],
    )
    def test_direct_upscale_target(self, size, factor, allow_8k, expected):
        assert (
            ImagenAPIClient._direct_upscale_target(*size, factor, allow_8k=allow_8k)
            == expected
        )

    def test_direct_upscale_target_never_picks_1k(self):
        tier, _, error = ImagenAPIClient._direct_upscale_target(64, 64, "x2")

        assert (tier, error) == ("2K", None)

    def test_upscale_target_x2_from_1k(self):
        assert ImagenAPIClient._upscale_target(1024, 1024, "x2") == ("2K", None, None)

    def test_upscale_target_x4_from_1k(self):
        assert ImagenAPIClient._upscale_target(1024, 1024, "x4") == ("4K", None, None)

    def test_upscale_target_x2_from_512(self):
        assert ImagenAPIClient._upscale_target(512, 512, "x2") == ("1K", None, None)

    def test_upscale_target_uses_long_edge(self):
        assert ImagenAPIClient._upscale_target(100, 1024, "x2") == ("2K", None, None)

    def test_upscale_target_caps_at_4k_with_warning(self):
        tier, warning, error = ImagenAPIClient._upscale_target(3000, 2000, "x2")

        assert tier == "4K"
        assert error is None
        assert "6000px" in warning
        assert "capped at 4K (4096px)" in warning

    def test_upscale_target_rejects_source_at_4k(self):
        tier, warning, error = ImagenAPIClient._upscale_target(4096, 1000, "x2")

        assert tier is None
        assert warning is None
        assert "already 4096px" in error
        assert "4K (4096px)" in error


class TimeoutException(Exception):  # noqa: N818 - mirrors the transport's name
    """Stand-in for the HTTP transport's timeout base class.

    google-genai's transport (httpx2) is a transitive dependency, so the
    tests build timeouts that ``_is_timeout`` matches by class name instead
    of importing it.
    """


class ReadTimeout(TimeoutException):
    """Stand-in for a read timeout."""


class ConnectTimeout(TimeoutException):
    """Stand-in for a connect timeout."""


class TestClassifyError:
    """Tests for _classify_error messages."""

    @staticmethod
    def _client_error(code, status, message):
        body = {"error": {"code": code, "message": message, "status": status}}
        return errors.ClientError(code, body)

    @pytest.mark.parametrize("casing", ["Publisher Model", "Publisher model"])
    def test_vertex_regional_not_found_adds_location_hint(self, casing):
        """Both casings seen from the API get the location hint."""
        err = self._client_error(
            404,
            "NOT_FOUND",
            f"{casing} `projects/my-project/locations/us-central1/publishers/"
            "google/models/gemini-nano-banana-2.1` was not found or your "
            "project does not have access to it.",
        )

        message = ImagenAPIClient._classify_error(err)

        assert message.startswith(casing)
        assert "GOOGLE_CLOUD_LOCATION=global" in message

    def test_vertex_global_not_found_names_unknown_model(self):
        """At global the location hint is wrong; the model ID is the problem."""
        err = self._client_error(
            404,
            "NOT_FOUND",
            "Publisher Model `projects/my-project/locations/global/publishers/"
            "google/models/gemini-does-not-exist` was not found or your "
            "project does not have access to it.",
        )

        message = ImagenAPIClient._classify_error(err)

        assert "GOOGLE_CLOUD_LOCATION" not in message
        assert "unknown or retired" in message
        assert "list_available_models" in message

    def test_plain_exception_not_found_keeps_text(self):
        err = Exception(
            "404 NOT_FOUND. Publisher model `projects/my-project/locations/"
            "us-central1/publishers/google/models/gemini-nano-banana-2.1` "
            "was not found or your project does not have access to it."
        )

        message = ImagenAPIClient._classify_error(err)

        assert message.startswith("404 NOT_FOUND")
        assert "GOOGLE_CLOUD_LOCATION=global" in message

    def test_quota_error_keeps_api_text(self):
        """A quota of 0 is an account limit; the text must survive."""
        err = self._client_error(
            429,
            "RESOURCE_EXHAUSTED",
            "Quota exceeded for aiplatform.googleapis.com/"
            "online_prediction_requests_per_base_model, limit: 0",
        )

        message = ImagenAPIClient._classify_error(err)

        assert message.startswith("Rate limit exceeded after 5 attempts")
        assert "RESOURCE_EXHAUSTED" in message
        assert "limit: 0" in message
        assert "quota increase" in message

    def test_resource_exhausted_text_is_rate_limit(self):
        err = Exception("429 RESOURCE_EXHAUSTED: quota exceeded")

        message = ImagenAPIClient._classify_error(err)

        assert message.startswith("Rate limit exceeded")
        assert "quota exceeded" in message

    def test_permission_denied_points_at_project_setup(self):
        err = self._client_error(
            403,
            "PERMISSION_DENIED",
            "Vertex AI API has not been used in project 123456789012 before "
            "or it is disabled.",
        )

        message = ImagenAPIClient._classify_error(err)

        assert message.startswith("Permission denied (PERMISSION_DENIED)")
        assert "has not been used in project" in message
        assert "roles/aiplatform.user" in message

    def test_invalid_api_key(self):
        err = self._client_error(
            400,
            "INVALID_ARGUMENT",
            "API key not valid. Please pass a valid API key.",
        )

        message = ImagenAPIClient._classify_error(err)

        assert message.startswith("Invalid API key:")
        assert "API key not valid" in message

    def test_invalid_argument_keeps_detail(self):
        err = self._client_error(
            400,
            "INVALID_ARGUMENT",
            "Unable to submit request because image_size 2K is not supported",
        )

        message = ImagenAPIClient._classify_error(err)

        assert message.startswith("Invalid request (INVALID_ARGUMENT)")
        assert "image_size 2K is not supported" in message

    def test_server_error_keeps_code_and_text(self):
        body = {
            "error": {"code": 503, "message": "overloaded", "status": "UNAVAILABLE"}
        }
        err = errors.ServerError(503, body)

        assert ImagenAPIClient._classify_error(err) == "503 UNAVAILABLE: overloaded"

    def test_other_errors_pass_through(self):
        assert ImagenAPIClient._classify_error(Exception("boom")) == "boom"


class TestGemini4AnalysisClient:
    """Tests for Gemini 4 analysis models, thinking_level, and text aliases."""

    @pytest.mark.asyncio
    async def test_analyze_sends_thinking_level_to_sdk(self, tmp_path):
        img_path = tmp_path / "sample.png"
        Image.new("RGB", (16, 16), "blue").save(img_path)

        client = ImagenAPIClient(api_key="test-key")
        mock_sdk = Mock()
        mock_response = Mock()
        mock_response.prompt_feedback = None
        mock_part = Mock()
        mock_part.text = "Detailed Gemini 4 Neon OCR output"
        mock_candidate = Mock()
        mock_candidate.finish_reason = "STOP"
        mock_candidate.content.parts = [mock_part]
        mock_response.candidates = [mock_candidate]
        mock_sdk.aio.models.generate_content = AsyncMock(return_value=mock_response)
        client._genai_client = mock_sdk

        result = await client.analyze(
            img_path,
            prompt="Read dense diagram labels",
            model="gemini-4-neon",
            thinking_level="xhigh",
        )

        assert result.success is True
        call_kwargs = mock_sdk.aio.models.generate_content.call_args.kwargs
        assert call_kwargs["model"] == "gemini-4-neon"
        assert (
            call_kwargs["config"].thinking_config.thinking_level
            == types.ThinkingLevel.XHIGH
        )

    @pytest.mark.asyncio
    async def test_deprecated_analysis_alias_rewrites_model_and_warns(self, tmp_path):
        img_path = tmp_path / "sample.png"
        Image.new("RGB", (16, 16), "green").save(img_path)

        client = ImagenAPIClient(api_key="test-key")
        mock_sdk = Mock()
        mock_response = Mock()
        mock_response.prompt_feedback = None
        mock_part = Mock()
        mock_part.text = "Analysis via Neon"
        mock_candidate = Mock()
        mock_candidate.finish_reason = "STOP"
        mock_candidate.content.parts = [mock_part]
        mock_response.candidates = [mock_candidate]
        mock_sdk.aio.models.generate_content = AsyncMock(return_value=mock_response)
        client._genai_client = mock_sdk

        result = await client.analyze(
            img_path,
            model="gemini-3.1-pro-preview",
            thinking_level="high",
        )

        assert result.success is True
        call_kwargs = mock_sdk.aio.models.generate_content.call_args.kwargs
        assert call_kwargs["model"] == "gemini-4-neon"
        assert result.data is not None
        assert any("gemini-4-neon" in w for w in result.data.get("warnings", []))

    @pytest.mark.asyncio
    async def test_optimize_prompt_supports_thinking_level_and_alias(self):
        client = ImagenAPIClient(api_key="test-key")
        mock_sdk = Mock()
        mock_response = Mock()
        mock_response.prompt_feedback = None
        mock_part = Mock()
        mock_part.text = "A crisp dramatic cinematic sunset over jagged sea cliffs"
        mock_candidate = Mock()
        mock_candidate.finish_reason = "STOP"
        mock_candidate.content.parts = [mock_part]
        mock_response.candidates = [mock_candidate]
        mock_sdk.aio.models.generate_content = AsyncMock(return_value=mock_response)
        client._genai_client = mock_sdk

        result = await client.optimize_prompt(
            prompt="sunset cliffs",
            model="gemini-3-flash-preview",
            thinking_level="medium",
        )

        assert result.success is True
        call_kwargs = mock_sdk.aio.models.generate_content.call_args.kwargs
        assert call_kwargs["model"] == "gemini-3.6-flash"
        assert (
            call_kwargs["config"].thinking_config.thinking_level
            == types.ThinkingLevel.MEDIUM
        )
        assert result.data is not None
        assert any("gemini-3.6-flash" in w for w in result.data.get("warnings", []))


class TestNanoBanana21CapabilitiesClient:
    """Tests for image thinking_level, web_and_image grounding, and reference_video."""

    @staticmethod
    def _mock_image_response_with_grounding() -> Mock:
        buf = io.BytesIO()
        Image.new("RGB", (16, 16), "orange").save(buf, format="PNG")
        part = Mock()
        part.inline_data = Mock()
        part.inline_data.data = buf.getvalue()
        part.inline_data.mime_type = "image/png"

        web_chunk = Mock()
        web_chunk.web = types.GroundingChunkWeb(
            uri="https://mars.nasa.gov/", title="NASA Mars"
        )
        web_chunk.image = None

        img_chunk = Mock()
        img_chunk.web = None
        img_chunk.image = types.GroundingChunkImage(
            image_uri="https://mars.nasa.gov/rover.jpg", title="Rover Photo"
        )

        candidate = Mock()
        candidate.finish_reason = "STOP"
        candidate.content.parts = [part]
        candidate.grounding_metadata = Mock()
        candidate.grounding_metadata.grounding_chunks = [web_chunk, img_chunk]

        resp = Mock()
        resp.prompt_feedback = None
        resp.candidates = [candidate]
        return resp

    @pytest.mark.asyncio
    async def test_generate_sends_thinking_level_grounding_and_video(self, tmp_path):
        client = ImagenAPIClient(api_key="test-key")
        mock_sdk = Mock()
        mock_sdk.aio.models.generate_content = AsyncMock(
            return_value=self._mock_image_response_with_grounding()
        )
        client._genai_client = mock_sdk

        vid = tmp_path / "clip.mp4"
        vid.write_bytes(b"\x00\x00\x00\x18ftypmp42")
        out = tmp_path / "grounded.png"

        result = await client.generate(
            prompt="Create an infographic of the Mars rover",
            output_path=out,
            thinking_level="high",
            grounding="web_and_image",
            reference_video=str(vid),
        )

        assert result.success is True
        assert out.exists()
        call_kwargs = mock_sdk.aio.models.generate_content.call_args.kwargs
        cfg = call_kwargs["config"]
        assert cfg.thinking_config.thinking_level == types.ThinkingLevel.HIGH
        search_types = cfg.tools[0].google_search.search_types
        assert search_types.web_search is not None
        assert search_types.image_search is not None
        # Video Part precedes the text prompt
        assert isinstance(call_kwargs["contents"][0], types.Part)
        assert call_kwargs["contents"][-1] == "Create an infographic of the Mars rover"
        assert result.data["grounding_sources"] == [
            {"type": "web", "uri": "https://mars.nasa.gov/", "title": "NASA Mars"},
            {
                "type": "image",
                "uri": "https://mars.nasa.gov/rover.jpg",
                "title": "Rover Photo",
            },
        ]


class TestDecision1Client:
    """Tests for ImagenAPIClient.evaluate_image (gemini-decision-1)."""

    @pytest.mark.asyncio
    async def test_evaluate_image_calls_decisions_create_v1beta(self, tmp_path):
        img = tmp_path / "shot.png"
        Image.new("RGB", (12, 12), "red").save(img)

        noul_ans = Mock()
        noul_ans.type = "noul"
        noul_ans.noul = True
        noul_ans.confidence = 0.97
        noul_ans.choice = None
        noul_ans.score = None
        noul_ans.probabilities = None
        noul_ans.legend = None

        score_ans = Mock()
        score_ans.type = "score"
        score_ans.noul = None
        score_ans.choice = None
        score_ans.score = 2
        score_ans.confidence = 0.91
        score_ans.probabilities = [0.02, 0.07, 0.91]
        score_ans.legend = None

        decision_resp = Mock()
        decision_resp.prompt_feedback = None
        decision_resp.answers = {"has_logo": noul_ans, "quality": score_ans}

        mock_sdk = Mock()
        mock_sdk.aio.decisions.create = AsyncMock(return_value=decision_resp)

        client = ImagenAPIClient(api_key="test-key", backend=BACKEND_GEMINI_API)
        client._genai_client = mock_sdk

        questions = {
            "has_logo": {"type": "noul", "instructions": "Logo present?"},
            "quality": {
                "type": "score",
                "instructions": "Rate quality",
                "criteria": ["Low", "Medium", "High"],
            },
        }
        result = await client.evaluate_image(
            image_paths=[img],
            questions=questions,
            context="Hero banner check",
        )

        assert result.success is True
        call_kwargs = mock_sdk.aio.decisions.create.call_args.kwargs
        assert call_kwargs["model"] == "models/gemini-decision-1"
        assert call_kwargs["api_version"] == "v1beta"
        assert call_kwargs["input"][0]["type"] == "image"
        assert call_kwargs["input"][1] == {"type": "text", "text": "Hero banner check"}
        assert result.data["answers"]["has_logo"]["noul"] is True
        assert result.data["answers"]["quality"]["score"] == 2

    @pytest.mark.asyncio
    async def test_evaluate_image_vertex_guard_returns_actionable_error(self, tmp_path):
        img = tmp_path / "shot.png"
        Image.new("RGB", (12, 12), "red").save(img)

        client = ImagenAPIClient(backend=BACKEND_VERTEX_AI, project_id="demo-proj")
        result = await client.evaluate_image(
            image_paths=[img],
            questions={"q1": {"type": "noul", "instructions": "Check?"}},
        )

        assert result.success is False
        assert "Vertex AI" in result.error
        assert "gemini-4-hydrogen" in result.error


class TestOmniVideoClient:
    """Tests for generate_video and edit_video via Interactions API."""

    @pytest.mark.asyncio
    async def test_generate_video_stateless_interaction_and_mp4_save(self, tmp_path):
        mp4_bytes = b"\x00\x00\x00\x18ftypmp42fake-mp4-payload"
        vid_content = Mock()
        vid_content.type = "video"
        vid_content.data = base64.b64encode(mp4_bytes).decode("ascii")
        vid_content.uri = None

        interaction = Mock()
        interaction.status = "completed"
        interaction.errors = None
        interaction.output_video = vid_content
        interaction.steps = None

        mock_sdk = Mock()
        mock_sdk.aio.interactions.create = AsyncMock(return_value=interaction)

        client = ImagenAPIClient(api_key="test-key", backend=BACKEND_GEMINI_API)
        client._video_client = mock_sdk

        out = tmp_path / "clip.mp4"
        result = await client.generate_video(
            prompt="An anvil glowing with rising pixel sparks and subtle forge hum",
            output_path=out,
            resolution="4K",
            duration_seconds=6,
            model="gemini-omni-1.1-flash",
        )

        assert result.success is True
        assert out.read_bytes() == mp4_bytes
        call_kwargs = mock_sdk.aio.interactions.create.call_args.kwargs
        assert call_kwargs["model"] == "gemini-omni-1.2-flash"
        assert call_kwargs["store"] is False
        assert call_kwargs["api_version"] == "v1beta"
        assert call_kwargs["generation_config"] == {
            "video_config": {"task": "text_to_video"}
        }
        assert "response_modalities" not in call_kwargs
        assert call_kwargs["response_format"] == {
            "type": "video",
            "aspect_ratio": "16:9",
            "resolution": "4k",
            "duration": "6s",
            "delivery": "inline",
        }
        assert any("gemini-omni-1.2-flash" in w for w in result.data["warnings"])

    @pytest.mark.asyncio
    async def test_retired_veo_model_rejected_with_migration_error(self, tmp_path):
        client = ImagenAPIClient(api_key="test-key")
        result = await client.generate_video(
            prompt="Ocean waves",
            output_path=tmp_path / "out.mp4",
            model="veo-3.1-generate-preview",
        )
        assert result.success is False
        assert "veo-3.1-generate-preview" in result.error
        assert "gemini-omni-1.2-flash" in result.error

    @pytest.mark.asyncio
    async def test_edit_video_vertex_gcs_uri_delivery(self, tmp_path):
        src = tmp_path / "in.mp4"
        src.write_bytes(b"\x00\x00\x00\x18ftypmp42")

        vid_content = Mock()
        vid_content.type = "video"
        vid_content.data = None
        vid_content.uri = "gs://demo-bucket/extended.mp4"

        interaction = Mock()
        interaction.status = "completed"
        interaction.errors = None
        interaction.output_video = vid_content
        interaction.steps = None

        mock_sdk = Mock()
        mock_sdk.aio.interactions.create = AsyncMock(return_value=interaction)

        client = ImagenAPIClient(backend=BACKEND_VERTEX_AI, project_id="demo-proj")
        client._video_client = mock_sdk

        result = await client.edit_video(
            video_path=src,
            prompt="Extend the shot as the camera pulls back",
            output_path=tmp_path / "unused.mp4",
            task="extend",
            duration_seconds=5,
            gcs_uri="gs://demo-bucket/extended.mp4",
        )

        assert result.success is True
        call_kwargs = mock_sdk.aio.interactions.create.call_args.kwargs
        assert call_kwargs["api_version"] is None
        assert "response_modalities" not in call_kwargs
        assert call_kwargs["response_format"]["delivery"] == "uri"
        assert result.data["video_uri"] == "gs://demo-bucket/extended.mp4"


class TestTimeouts:
    """Per-attempt HTTP timeouts, the video retry budget and timeout errors."""

    def test_http_options_set_per_attempt_timeout_in_ms(self):
        opts = ImagenAPIClient._http_options()

        assert opts.timeout == int(DEFAULT_HTTP_TIMEOUT_SEC * 1000) == 90_000
        assert opts.retry_options.attempts == RETRY_ATTEMPTS

    def test_http_options_accept_timeout_and_attempts(self):
        opts = ImagenAPIClient._http_options(timeout_sec=12.5, attempts=2)

        assert opts.timeout == 12_500
        assert opts.retry_options.attempts == 2

    @patch("google.genai.Client")
    def test_main_client_uses_configured_http_timeout(self, mock_client_cls):
        client = ImagenAPIClient(api_key="test-key", http_timeout_sec=45)

        client._get_genai_client()

        opts = mock_client_cls.call_args.kwargs["http_options"]
        assert opts.timeout == 45_000
        assert opts.retry_options.attempts == RETRY_ATTEMPTS

    @pytest.mark.parametrize(
        "kwargs",
        [{"api_key": "test-key"}, {"project_id": "my-project"}],
        ids=["gemini_api", "vertex_ai"],
    )
    @patch("google.genai.Client")
    def test_video_client_has_its_own_retry_budget(self, mock_client_cls, kwargs):
        client = ImagenAPIClient(video_http_timeout_sec=200, **kwargs)

        video = client._get_video_client()

        opts = mock_client_cls.call_args.kwargs["http_options"]
        assert opts.timeout == 200_000
        assert opts.retry_options.attempts == VIDEO_RETRY_ATTEMPTS == 2
        assert opts.retry_options.http_status_codes == RETRY_STATUS_CODES
        # Cached, and separate from the image and text client.
        assert client._get_video_client() is video
        client._get_genai_client()
        assert mock_client_cls.call_count == 2

    @patch("google.genai.Client")
    def test_video_client_without_credentials_raises(
        self, mock_client_cls, monkeypatch
    ):
        for name in CREDENTIAL_ENV_VARS:
            monkeypatch.delenv(name, raising=False)
        client = ImagenAPIClient()

        with pytest.raises(ValueError, match="No credentials found"):
            client._get_video_client()

        mock_client_cls.assert_not_called()

    @pytest.mark.parametrize(
        "error",
        [
            ReadTimeout(""),
            ConnectTimeout("connect"),
            TimeoutError(),
        ],
        ids=["read", "connect", "builtin"],
    )
    def test_classify_error_names_the_timeout_and_billing(self, error):
        message = ImagenAPIClient._classify_error(error)

        assert "timed out" in message
        assert "billed" in message
        assert "PIXELFORGE_HTTP_TIMEOUT_SEC" in message

    def test_classify_error_matches_the_real_transport_timeouts(self):
        httpx2 = pytest.importorskip("httpx2")

        for error in (httpx2.ReadTimeout(""), httpx2.ConnectTimeout("connect")):
            assert "timed out" in ImagenAPIClient._classify_error(error)

    def test_classify_error_leaves_other_errors_alone(self):
        assert "timed out" not in ImagenAPIClient._classify_error(ValueError("x"))

    @pytest.mark.asyncio
    async def test_generate_reports_timeout(self, tmp_path):
        client = ImagenAPIClient(api_key="test-key")
        sdk = Mock()
        sdk.aio.models.generate_content = AsyncMock(side_effect=ReadTimeout(""))
        client._genai_client = sdk

        result = await client.generate(prompt="a cat", output_path=tmp_path / "o.png")

        assert result.success is False
        assert "timed out" in result.error and "billed" in result.error

    @pytest.mark.asyncio
    async def test_analyze_reports_timeout(self, tmp_path):
        img = tmp_path / "in.png"
        Image.new("RGB", (8, 8), "red").save(img)
        client = ImagenAPIClient(api_key="test-key")
        sdk = Mock()
        sdk.aio.models.generate_content = AsyncMock(side_effect=ReadTimeout(""))
        client._genai_client = sdk

        result = await client.analyze(img)

        assert result.success is False
        assert "timed out" in result.error and "billed" in result.error

    @pytest.mark.asyncio
    async def test_evaluate_image_reports_timeout(self, tmp_path):
        img = tmp_path / "in.png"
        Image.new("RGB", (8, 8), "red").save(img)
        client = ImagenAPIClient(api_key="test-key", backend=BACKEND_GEMINI_API)
        sdk = Mock()
        sdk.aio.decisions.create = AsyncMock(side_effect=ReadTimeout(""))
        client._genai_client = sdk

        result = await client.evaluate_image(
            image_paths=[img],
            questions={"red": {"type": "noul", "instructions": "Is it red?"}},
        )

        assert result.success is False
        assert "timed out" in result.error and "billed" in result.error

    @pytest.mark.asyncio
    async def test_generate_video_rate_limit_reports_video_attempts(self, tmp_path):
        body = {
            "error": {
                "code": 429,
                "message": "quota",
                "status": "RESOURCE_EXHAUSTED",
            }
        }
        client = ImagenAPIClient(api_key="test-key", backend=BACKEND_GEMINI_API)
        video_sdk = Mock()
        video_sdk.aio.interactions.create = AsyncMock(
            side_effect=errors.ClientError(429, body)
        )
        client._video_client = video_sdk

        result = await client.generate_video(
            prompt="waves", output_path=tmp_path / "o.mp4"
        )

        assert result.success is False
        assert f"after {VIDEO_RETRY_ATTEMPTS} attempts" in result.error

    @pytest.mark.asyncio
    async def test_edit_video_rate_limit_reports_video_attempts(self, tmp_path):
        src = tmp_path / "in.mp4"
        src.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)
        body = {
            "error": {
                "code": 429,
                "message": "quota",
                "status": "RESOURCE_EXHAUSTED",
            }
        }
        client = ImagenAPIClient(api_key="test-key", backend=BACKEND_GEMINI_API)
        video_sdk = Mock()
        video_sdk.aio.interactions.create = AsyncMock(
            side_effect=errors.ClientError(429, body)
        )
        client._video_client = video_sdk

        result = await client.edit_video(
            video_path=src, prompt="brighter", output_path=tmp_path / "o.mp4"
        )

        assert result.success is False
        assert f"after {VIDEO_RETRY_ATTEMPTS} attempts" in result.error

    def test_image_rate_limit_reports_image_attempts(self):
        body = {
            "error": {
                "code": 429,
                "message": "quota",
                "status": "RESOURCE_EXHAUSTED",
            }
        }
        message = ImagenAPIClient._classify_error(errors.ClientError(429, body))

        assert f"after {RETRY_ATTEMPTS} attempts" in message

    @pytest.mark.asyncio
    async def test_generate_video_reports_timeout_on_video_client(self, tmp_path):
        client = ImagenAPIClient(api_key="test-key", backend=BACKEND_GEMINI_API)
        video_sdk = Mock()
        video_sdk.aio.interactions.create = AsyncMock(side_effect=ReadTimeout(""))
        client._video_client = video_sdk
        client._genai_client = Mock(side_effect=AssertionError("wrong client"))

        result = await client.generate_video(
            prompt="waves", output_path=tmp_path / "o.mp4"
        )

        assert result.success is False
        assert "timed out" in result.error and "billed" in result.error
        kwargs = video_sdk.aio.interactions.create.call_args.kwargs
        assert kwargs["timeout"] == client.video_http_timeout_sec


def _sdk_client() -> Mock:
    """A stand-in genai.Client whose async and sync closes can be checked."""
    sdk = Mock()
    sdk.aio.aclose = AsyncMock()
    sdk.close = Mock()
    return sdk


class TestAclose:
    """ImagenAPIClient.aclose closes every google-genai client it created."""

    @pytest.mark.asyncio
    async def test_closes_async_and_sync_client_once(self):
        client = ImagenAPIClient(api_key="test-key")
        sdk = _sdk_client()
        client._genai_client = sdk

        await client.aclose()
        await client.aclose()

        sdk.aio.aclose.assert_awaited_once()
        sdk.close.assert_called_once()
        assert client._genai_client is None

    @pytest.mark.asyncio
    async def test_closes_video_client_too(self):
        client = ImagenAPIClient(api_key="test-key")
        sdk, video_sdk = _sdk_client(), _sdk_client()
        client._genai_client = sdk
        client._video_client = video_sdk

        await client.aclose()

        for each in (sdk, video_sdk):
            each.aio.aclose.assert_awaited_once()
            each.close.assert_called_once()
        assert client._genai_client is None
        assert client._video_client is None

    @pytest.mark.asyncio
    async def test_no_client_created_needs_no_credentials(self, monkeypatch):
        for name in (
            "GOOGLE_API_KEY",
            "GOOGLE_GENERATIVE_AI_API_KEY",
            "GEMINI_API_KEY",
            "GOOGLE_CLOUD_PROJECT",
        ):
            monkeypatch.delenv(name, raising=False)
        client = ImagenAPIClient()

        with patch.object(
            client, "_build_genai_client", side_effect=AssertionError("built")
        ):
            await client.aclose()

        assert client._genai_client is None
        assert client._video_client is None

    @pytest.mark.asyncio
    async def test_failed_close_still_closes_the_rest(self):
        client = ImagenAPIClient(api_key="test-key")
        sdk, video_sdk = _sdk_client(), _sdk_client()
        sdk.aio.aclose = AsyncMock(side_effect=RuntimeError("pool gone"))
        client._genai_client = sdk
        client._video_client = video_sdk

        await client.aclose()

        sdk.close.assert_called_once()
        video_sdk.aio.aclose.assert_awaited_once()
        video_sdk.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_closes_a_real_unused_sdk_client(self):
        client = ImagenAPIClient(api_key="test-key", backend=BACKEND_GEMINI_API)
        sdk = client._get_genai_client()

        await client.aclose()
        await client.aclose()

        assert client._genai_client is None
        assert client._get_genai_client() is not sdk
        await client.aclose()


class TestNanoBanana3Client:
    """Tests for Nano Banana 3 API client features, v1beta routing, and safety."""

    @pytest.mark.asyncio
    async def test_nb3_omits_temperature_and_warns_only_on_non_default(self, tmp_path):
        client, mock_sdk = _client_returning(_image_response(_png_bytes()))

        res_default = await client.generate(
            prompt="sunset",
            output_path=tmp_path / "a.png",
            temperature=0.7,
        )
        assert res_default.success is True
        cfg = mock_sdk.aio.models.generate_content.call_args.kwargs["config"]
        assert cfg.temperature is None
        assert "warnings" not in res_default.data

        res_custom = await client.generate(
            prompt="sunset",
            output_path=tmp_path / "b.png",
            temperature=1.4,
        )
        assert res_custom.success is True
        cfg2 = mock_sdk.aio.models.generate_content.call_args.kwargs["config"]
        assert cfg2.temperature is None
        assert any("temperature" in w for w in res_custom.data["warnings"])

    @pytest.mark.asyncio
    async def test_nb3_background_custom_dimensions_and_v1beta_routing(self, tmp_path):
        client, mock_sdk = _client_returning(_image_response(_png_bytes()))
        res = await client.generate(
            prompt="game icon",
            output_path=tmp_path / "icon.png",
            custom_dimensions="1200x630",
            background="transparent",
        )
        assert res.success is True
        cfg = mock_sdk.aio.models.generate_content.call_args.kwargs["config"]
        assert cfg.image_config.image_size == "1200x630"
        assert cfg.image_config.aspect_ratio is None
        assert cfg.image_config.background == types.Background.TRANSPARENT
        assert cfg.http_options.api_version == "v1beta"

        # On Vertex AI, api_version is left None (uses v1 global)
        vertex_client = ImagenAPIClient(backend=BACKEND_VERTEX_AI, project_id="proj-1")
        vertex_client._genai_client = mock_sdk
        res_v = await vertex_client.generate(
            prompt="icon",
            output_path=tmp_path / "icon_v.png",
            background="transparent",
        )
        assert res_v.success is True
        cfg_v = mock_sdk.aio.models.generate_content.call_args.kwargs["config"]
        assert cfg_v.http_options.api_version is None

    @pytest.mark.asyncio
    async def test_extract_images_skips_thought_parts(self):
        thought_bytes = _png_bytes(size=(4, 4), color="blue")
        final_bytes = _png_bytes(size=(16, 16), color="green")
        thought_part = types.Part(
            inline_data=types.Blob(data=thought_bytes, mime_type="image/png"),
            thought=True,
        )
        final_part = types.Part(
            inline_data=types.Blob(data=final_bytes, mime_type="image/png"),
            thought=False,
        )
        resp = types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(parts=[thought_part, final_part]),
                    finish_reason=types.FinishReason.STOP,
                )
            ]
        )
        images, reason = ImagenAPIClient._extract_images(resp)
        assert reason is None
        assert len(images) == 1
        assert images[0].size == (16, 16)

    @pytest.mark.asyncio
    async def test_upscale_8k_rejects_sub_2k_input_without_api_call(self, tmp_path):
        small = tmp_path / "small.png"
        Image.new("RGB", (1024, 1024), color="red").save(small, "PNG")
        client, mock_sdk = _client_returning(_image_response(_png_bytes()))

        res = await client.upscale(
            image_path=small,
            output_path=tmp_path / "out.png",
            target_size="8K",
        )
        assert res.success is False
        assert "2K input" in res.error
        mock_sdk.aio.models.generate_content.assert_not_called()

    @pytest.mark.asyncio
    async def test_advanced_edit_hard_mask_tags_base_and_mask_parts(self, tmp_path):
        base = tmp_path / "base.png"
        mask = tmp_path / "mask.png"
        Image.new("RGB", (600, 600), color="red").save(base, "PNG")
        Image.new("L", (600, 600), 255).save(mask, "PNG")
        client, mock_sdk = _client_returning(_image_response(_png_bytes()))

        res = await client.advanced_edit(
            image_path=base,
            prompt="brass lamp",
            edit_mode="inpaint_insertion",
            output_path=tmp_path / "out.png",
            mask_path=mask,
            mask_mode="hard",
        )
        assert res.success is True
        kwargs = mock_sdk.aio.models.generate_content.call_args.kwargs
        base_part, mask_part, text = kwargs["contents"]
        assert base_part.image_metadata.reference_type == (
            types.ImageReferenceType.BASE_IMAGE
        )
        assert mask_part.image_metadata.reference_type == (
            types.ImageReferenceType.MASK
        )
        assert "brass lamp" in text
        assert kwargs["config"].image_config is None
        assert kwargs["config"].http_options.api_version == "v1beta"
        assert res.data["method"] == "hard_mask"
        assert res.data["mask_mode"] == "hard"
        assert "warnings" not in res.data

    @pytest.mark.asyncio
    async def test_generate_svg_saves_svg_and_preview_without_pillow(self, tmp_path):
        svg_payload = b'<svg xmlns="http://www.w3.org/2000/svg"><text>HI</text></svg>'
        png_payload = _png_bytes(size=(32, 32), color="yellow")
        resp = types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(
                        parts=[
                            types.Part(
                                inline_data=types.Blob(
                                    data=svg_payload, mime_type="image/svg+xml"
                                )
                            ),
                            types.Part(
                                inline_data=types.Blob(
                                    data=png_payload, mime_type="image/png"
                                )
                            ),
                        ]
                    ),
                    finish_reason=types.FinishReason.STOP,
                )
            ]
        )
        client, mock_sdk = _client_returning(resp)
        svg_path = tmp_path / "poster.svg"
        preview_path = tmp_path / "poster_preview.png"

        res = await client.generate_svg(
            prompt="Jazz poster",
            svg_path=svg_path,
            preview_path=preview_path,
            aspect_ratio="3:4",
        )
        assert res.success is True
        assert svg_path.read_bytes() == svg_payload
        assert preview_path.read_bytes() == png_payload
        assert res.data["svg_fallback_only"] is False
        cfg = mock_sdk.aio.models.generate_content.call_args.kwargs["config"]
        assert cfg.image_config.task == types.ImageTask.SVG_LAYERING
        assert cfg.http_options.timeout == 300_000

    @pytest.mark.asyncio
    async def test_generate_svg_handles_png_only_fallback(self, tmp_path):
        png_payload = _png_bytes(size=(32, 32), color="green")
        client, _ = _client_returning(_image_response(png_payload))
        svg_path = tmp_path / "fallback.svg"
        preview_path = tmp_path / "fallback_preview.png"

        res = await client.generate_svg(
            prompt="Complex poster",
            svg_path=svg_path,
            preview_path=preview_path,
        )
        assert res.success is True
        assert not svg_path.exists()
        assert preview_path.exists()
        assert res.data["svg_fallback_only"] is True
        assert any("image/svg+xml" in w for w in res.data["warnings"])

    @pytest.mark.asyncio
    async def test_generate_svg_reencodes_a_non_png_preview(self, tmp_path):
        jpeg_payload = _png_bytes(size=(32, 32), color="green", fmt="JPEG")
        blob = types.Blob(data=jpeg_payload, mime_type="image/jpeg")
        resp = types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(parts=[types.Part(inline_data=blob)])
                )
            ]
        )
        client, _ = _client_returning(resp)
        preview_path = tmp_path / "poster_preview.png"

        res = await client.generate_svg(
            prompt="Poster",
            svg_path=tmp_path / "poster.svg",
            preview_path=preview_path,
        )
        assert res.success is True
        with Image.open(preview_path) as preview:
            assert preview.format == "PNG"

    @staticmethod
    def _svg_with_preview(preview: bytes, mime_type: str):
        """Build a response holding an SVG part and one raster preview part."""
        svg = types.Blob(data=b"<svg/>", mime_type="image/svg+xml")
        raster = types.Blob(data=preview, mime_type=mime_type)
        return types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(
                        parts=[
                            types.Part(inline_data=svg),
                            types.Part(inline_data=raster),
                        ]
                    ),
                    finish_reason=types.FinishReason.STOP,
                )
            ]
        )

    @pytest.mark.asyncio
    async def test_generate_svg_keeps_the_svg_when_the_preview_is_unreadable(
        self, tmp_path
    ):
        """A preview that cannot be decoded costs the preview, not the billed SVG."""
        client, _ = _client_returning(
            self._svg_with_preview(b"this is not an image", "image/png")
        )
        svg_path = tmp_path / "poster.svg"
        preview_path = tmp_path / "poster_preview.png"

        res = await client.generate_svg(
            prompt="Poster", svg_path=svg_path, preview_path=preview_path
        )

        assert res.success is True, res.error
        assert svg_path.read_bytes() == b"<svg/>"
        assert not preview_path.exists()
        assert res.image_paths == []
        assert "preview_path" not in res.data
        assert res.data["svg_path"] == str(svg_path)
        assert res.data["warnings"] == [
            "The model's preview image could not be decoded, so only the SVG "
            "was saved."
        ]

    @pytest.mark.asyncio
    async def test_generate_svg_fails_when_nothing_usable_was_returned(self, tmp_path):
        """No SVG and an unreadable preview is a failure, not an empty success."""
        raster = types.Blob(data=b"this is not an image", mime_type="image/png")
        response = types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(parts=[types.Part(inline_data=raster)]),
                    finish_reason=types.FinishReason.STOP,
                )
            ]
        )
        client, _ = _client_returning(response)
        svg_path = tmp_path / "poster.svg"
        preview_path = tmp_path / "poster_preview.png"

        res = await client.generate_svg(
            prompt="Poster", svg_path=svg_path, preview_path=preview_path
        )

        assert res.success is False
        assert res.error == (
            "The model returned no SVG and its preview image could not be decoded."
        )
        assert not svg_path.exists()
        assert not preview_path.exists()

    @pytest.mark.asyncio
    async def test_generate_svg_saves_a_cmyk_preview_as_rgb_png(self, tmp_path):
        """Pillow cannot write CMYK as PNG, so the preview is converted first."""
        buffer = io.BytesIO()
        Image.new("CMYK", (16, 16), color=(0, 255, 255, 0)).save(buffer, "JPEG")
        client, _ = _client_returning(
            self._svg_with_preview(buffer.getvalue(), "image/jpeg")
        )
        preview_path = tmp_path / "poster_preview.png"

        res = await client.generate_svg(
            prompt="Poster",
            svg_path=tmp_path / "poster.svg",
            preview_path=preview_path,
        )

        assert res.success is True, res.error
        assert res.image_paths == [str(preview_path)]
        with Image.open(preview_path) as preview:
            assert (preview.format, preview.mode) == ("PNG", "RGB")

    @pytest.mark.asyncio
    async def test_decompose_layers_and_segment_objects_save_multiple_pngs(
        self, tmp_path
    ):
        src = tmp_path / "scene.png"
        Image.new("RGB", (64, 64), color="blue").save(src, "PNG")
        p0 = _png_bytes(size=(16, 16), color="red")
        p1 = _png_bytes(size=(16, 16), color="green")
        p2 = _png_bytes(size=(16, 16), color="yellow")
        multi_resp = types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(
                        parts=[
                            types.Part(
                                inline_data=types.Blob(data=b, mime_type="image/png")
                            )
                            for b in (p0, p1, p2)
                        ]
                    ),
                    finish_reason=types.FinishReason.STOP,
                )
            ]
        )
        client, mock_sdk = _client_returning(multi_resp)
        layer_paths = [tmp_path / f"scene_layer_{i}.png" for i in range(3)]
        dec = await client.decompose_layers(
            image_path=src,
            layers=["gate", "cat"],
            output_paths=layer_paths,
        )
        assert dec.success is True
        assert dec.data["layer_count"] == 3
        assert all(p.exists() for p in layer_paths)
        dec_cfg = mock_sdk.aio.models.generate_content.call_args.kwargs["config"]
        assert dec_cfg.image_config.background is None  # AUTO keeps Layer 0 opaque

        seg_paths = [tmp_path / f"cut_{i}.png" for i in range(3)]
        seg = await client.segment_objects(
            image_path=src,
            objects=["chair", "lamp", "plant"],
            output_paths=seg_paths,
        )
        assert seg.success is True
        assert seg.data["object_count"] == 3
        assert all(p.exists() for p in seg_paths)
        seg_cfg = mock_sdk.aio.models.generate_content.call_args.kwargs["config"]
        assert seg_cfg.image_config.background == types.Background.TRANSPARENT

    @staticmethod
    def _noise_png(side=64):
        """An incompressible PNG, so cutting its bytes short breaks the decode."""
        buf = io.BytesIO()
        Image.frombytes("RGB", (side, side), os.urandom(side * side * 3)).save(
            buf, "PNG"
        )
        return buf.getvalue()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool", ["decompose_layers", "segment_objects"])
    async def test_a_corrupt_later_image_leaves_no_file_behind(self, tmp_path, tool):
        """Every image is decoded before the first one is written, so a
        truncated second image cannot leave the first on disk with no history
        entry and a name the retry then refuses."""
        src = tmp_path / "scene.png"
        Image.new("RGB", (64, 64), color="blue").save(src, "PNG")
        good = self._noise_png()
        truncated = self._noise_png()[:300]
        response = types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(
                        parts=[
                            types.Part(
                                inline_data=types.Blob(data=b, mime_type="image/png")
                            )
                            for b in (good, truncated)
                        ]
                    ),
                    finish_reason=types.FinishReason.STOP,
                )
            ]
        )
        client, _ = _client_returning(response)
        out = tmp_path / "out"
        out.mkdir()
        paths = [out / "first.png", out / "second.png"]

        if tool == "decompose_layers":
            res = await client.decompose_layers(
                image_path=src, layers=["gate"], output_paths=paths
            )
        else:
            res = await client.segment_objects(
                image_path=src, objects=["chair", "lamp"], output_paths=paths
            )

        assert res.success is False
        assert "Image 2 of 2 from the model could not be decoded" in res.error
        assert res.error.endswith("nothing was saved")
        assert list(out.iterdir()) == []

    def test_a_failed_write_removes_the_files_this_call_wrote(self, tmp_path):
        """A later write that fails (here: its name is a directory) takes the
        earlier files of the same call with it."""
        images = [Image.new("RGB", (8, 8), "red"), Image.new("RGB", (8, 8), "blue")]
        (tmp_path / "second.png").mkdir()
        paths = [tmp_path / "first.png", tmp_path / "second.png"]

        with pytest.raises(OSError):
            ImagenAPIClient._save_multi_images_sync(
                images, paths, "_layer_", "gemini-nano-banana-3", "layer"
            )

        assert [p.name for p in tmp_path.iterdir()] == ["second.png"]

    def test_a_cleanup_never_removes_a_file_it_did_not_write(self, tmp_path):
        """Only the paths this call saved are removed, not the neighbours."""
        neighbour = tmp_path / "keep.png"
        neighbour.write_bytes(b"mine")
        images = [Image.new("RGB", (8, 8), "red"), Image.new("RGB", (8, 8), "blue")]
        (tmp_path / "second.png").mkdir()
        paths = [tmp_path / "first.png", tmp_path / "second.png"]

        with pytest.raises(OSError):
            ImagenAPIClient._save_multi_images_sync(
                images, paths, "_layer_", "gemini-nano-banana-3", "layer"
            )

        assert sorted(p.name for p in tmp_path.iterdir()) == ["keep.png", "second.png"]
        assert neighbour.read_bytes() == b"mine"

    def test_a_cmyk_image_is_saved_as_rgb_png(self, tmp_path):
        """Pillow cannot write CMYK as PNG; it is converted like the SVG preview."""
        saved = ImagenAPIClient._save_multi_images_sync(
            [Image.new("CMYK", (8, 8), (0, 255, 255, 0))],
            [tmp_path / "layer.png"],
            "_layer_",
            "gemini-nano-banana-3",
            "layer",
        )

        with Image.open(saved[0]) as img:
            assert (img.format, img.mode) == ("PNG", "RGB")

    @pytest.mark.asyncio
    async def test_argon_alias_resolves_to_carbon_with_warning(self):
        resolved, warning = ImagenAPIClient._resolve_analysis_alias("gemini-4-argon")
        assert resolved == "gemini-4-carbon"
        assert warning is not None
        assert "gemini-4-argon" in warning
        assert "gemini-4-carbon" in warning


def _rgba_png_bytes(*, transparent_pixel, alpha=255):
    """A small RGBA PNG: opaque at ``alpha``, with one fully clear pixel if asked."""
    image = Image.new("RGBA", (8, 8), (255, 0, 0, alpha))
    if transparent_pixel:
        image.putpixel((0, 0), (0, 0, 0, 0))
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


OPAQUE_RESPONSE_WARNING = (
    "A transparent background was requested, but the image the model returned "
    "has no transparent pixels, so the saved file is opaque. The call was "
    "billed; retrying may give a different result."
)


class TestTransparencyIsVerified:
    """A transparent background is reported only when the file has transparency."""

    @pytest.mark.parametrize(
        ("make", "expected"),
        [
            (lambda: Image.new("RGBA", (4, 4), (1, 2, 3, 255)), False),
            (lambda: Image.new("RGBA", (4, 4), (1, 2, 3, 254)), True),
            (lambda: Image.new("RGB", (4, 4), (1, 2, 3)), False),
            (lambda: Image.new("LA", (4, 4), (9, 0)), True),
            (lambda: Image.new("L", (4, 4), 9), False),
        ],
        ids=["opaque_rgba", "faint_alpha", "rgb", "la_clear", "gray"],
    )
    def test_has_transparency(self, make, expected):
        assert ImagenAPIClient._has_transparency(make()) is expected

    def test_a_palette_png_with_a_transparent_index_counts(self):
        palette = Image.new("RGBA", (4, 4), (255, 0, 0, 0)).convert("P")
        palette.info["transparency"] = 0
        assert ImagenAPIClient._has_transparency(palette) is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("body", "found", "warned"),
        [
            (_rgba_png_bytes(transparent_pixel=True), "transparent", False),
            (_rgba_png_bytes(transparent_pixel=False), "opaque", True),
            (_png_bytes(), "opaque", True),
        ],
        ids=["clear_pixel", "alpha_all_255", "rgb"],
    )
    async def test_generate_reports_what_came_back(self, tmp_path, body, found, warned):
        client, _ = _client_returning(_image_response(body))

        res = await client.generate(
            prompt="icon", output_path=tmp_path / "a.png", background="transparent"
        )

        assert res.success is True
        assert res.data["background"] == found
        assert res.data.get("warnings", []) == (
            [OPAQUE_RESPONSE_WARNING] if warned else []
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("requested", ["opaque", "auto"])
    async def test_other_modes_are_not_checked(self, tmp_path, requested):
        client, _ = _client_returning(_image_response(_png_bytes()))

        res = await client.generate(
            prompt="icon", output_path=tmp_path / "a.png", background=requested
        )

        assert res.data["background"] == requested
        assert "warnings" not in res.data

    @pytest.mark.asyncio
    async def test_edit_reports_what_came_back(self, tmp_path):
        source = tmp_path / "in.png"
        Image.new("RGB", (16, 16), "red").save(source)
        client, _ = _client_returning(_image_response(_png_bytes()))

        res = await client.edit(
            prompt="cut it out",
            input_path=source,
            output_path=tmp_path / "out.png",
            background="transparent",
        )

        assert res.success is True
        assert res.data["background"] == "opaque"
        assert res.data["warnings"] == [OPAQUE_RESPONSE_WARNING]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("body", "transparent", "found", "warned"),
        [
            (_rgba_png_bytes(transparent_pixel=True), True, "transparent", False),
            (_png_bytes(), True, "opaque", True),
            (_png_bytes(), False, "opaque", False),
        ],
        ids=["cutout", "no_alpha_came_back", "white_background"],
    )
    async def test_remove_background_reports_what_came_back(
        self, tmp_path, body, transparent, found, warned
    ):
        source = tmp_path / "in.png"
        Image.new("RGB", (16, 16), "red").save(source)
        client, _ = _client_returning(_image_response(body))

        res = await client.remove_background(
            source, tmp_path / "out.png", transparent=transparent
        )

        assert res.success is True
        assert res.data["background"] == found
        assert res.data.get("warnings", []) == (
            [OPAQUE_RESPONSE_WARNING] if warned else []
        )

    @pytest.mark.asyncio
    async def test_upscale_reports_what_came_back(self, tmp_path):
        source = tmp_path / "in.png"
        Image.new("RGB", (1000, 600), "red").save(source)
        client, _ = _client_returning(_image_response(_png_bytes()))

        res = await client.upscale(
            image_path=source,
            output_path=tmp_path / "out.png",
            background="transparent",
        )

        assert res.success is True
        assert res.data["background"] == "opaque"
        assert OPAQUE_RESPONSE_WARNING in res.data["warnings"]

    @staticmethod
    def _multi_response(bodies):
        return types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(
                        parts=[
                            types.Part(
                                inline_data=types.Blob(data=b, mime_type="image/png")
                            )
                            for b in bodies
                        ]
                    ),
                    finish_reason=types.FinishReason.STOP,
                )
            ]
        )

    @pytest.mark.asyncio
    async def test_segment_objects_names_the_cutouts_without_alpha(self, tmp_path):
        source = tmp_path / "scene.png"
        Image.new("RGB", (64, 64), "blue").save(source)
        client, _ = _client_returning(
            self._multi_response(
                [_rgba_png_bytes(transparent_pixel=True), _png_bytes()]
            )
        )

        res = await client.segment_objects(
            image_path=source,
            objects=["chair", "lamp"],
            output_paths=[tmp_path / "cut_0.png", tmp_path / "cut_1.png"],
        )

        assert res.success is True
        assert res.data["background"] == "opaque"
        assert res.data["warnings"] == [
            "Cutout 2 has no transparent pixels; it is opaque."
        ]

    @pytest.mark.asyncio
    async def test_segment_objects_keeps_transparent_when_every_cutout_has_alpha(
        self, tmp_path
    ):
        source = tmp_path / "scene.png"
        Image.new("RGB", (64, 64), "blue").save(source)
        client, _ = _client_returning(
            self._multi_response([_rgba_png_bytes(transparent_pixel=True)])
        )

        res = await client.segment_objects(
            image_path=source,
            objects=["chair"],
            output_paths=[tmp_path / "cut_0.png"],
        )

        assert res.data["background"] == "transparent"
        assert "warnings" not in res.data

    @pytest.mark.asyncio
    async def test_decompose_layers_checks_the_foreground_layers_only(self, tmp_path):
        """Layer 0 is the opaque background plate by design; a foreground layer
        with no alpha is named, with the object it should hold."""
        source = tmp_path / "scene.png"
        Image.new("RGB", (64, 64), "blue").save(source)
        client, _ = _client_returning(
            self._multi_response(
                [
                    _png_bytes(),
                    _rgba_png_bytes(transparent_pixel=True),
                    _png_bytes(),
                ]
            )
        )

        res = await client.decompose_layers(
            image_path=source,
            layers=["gate", "cat"],
            output_paths=[tmp_path / f"layer_{i}.png" for i in range(3)],
        )

        assert res.success is True
        assert res.data["warnings"] == [
            "Layer 2 (cat) has no transparent pixels; it is opaque."
        ]


class TestLongRenderBudget:
    """A 4K or 8K render gets 300 s x 2 attempts on every tool that can send one.

    The standard budget is 90 s x 5: a slow 4K render would exhaust it five
    times over, and every attempt is billed.
    """

    @staticmethod
    async def _render(client, tool, tier, tmp_path):
        """Run one render of ``tool`` that resolves to the size ``tier``."""
        output = tmp_path / "out.png"
        if tool == "generate":
            return await client.generate(
                prompt="p", output_path=output, image_size=tier
            )
        source = tmp_path / "source.png"
        size = {
            "edit": {"2K": (64, 64), "4K": (64, 64), "8K": (64, 64)},
            "upscale": {"2K": (1000, 600), "4K": (1600, 900)},  # x2 lands on tier
            "advanced_edit": {"1K": (800, 600), "4K": (3000, 2000)},
        }[tool][tier]
        Image.new("RGB", size, color="red").save(source)
        if tool == "edit":
            return await client.edit(
                prompt="p", input_path=source, output_path=output, image_size=tier
            )
        if tool == "upscale":
            return await client.upscale(
                image_path=source,
                output_path=output,
                upscale_factor="x2",
                model="gemini-nano-banana-2.1",
            )
        return await client.advanced_edit(
            image_path=source,
            prompt="p",
            edit_mode="style_transfer",
            output_path=output,
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "tool, tier, api_version",
        [
            ("generate", "4K", "v1beta"),
            ("generate", "8K", "v1beta"),
            ("edit", "4K", "v1beta"),
            ("edit", "8K", "v1beta"),
            ("upscale", "4K", None),
            ("advanced_edit", "4K", None),
        ],
    )
    async def test_long_render_gets_300s_and_two_attempts(
        self, tmp_path, tool, tier, api_version
    ):
        client, mock_client = _client_returning(_image_response(_png_bytes()))

        result = await self._render(client, tool, tier, tmp_path)

        assert result.success is True, result.error
        config = mock_client.aio.models.generate_content.call_args.kwargs["config"]
        assert config.http_options.timeout == 300_000
        assert config.http_options.retry_options.attempts == 2
        assert config.http_options.api_version == api_version

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "tool, tier",
        [
            ("generate", "1K"),
            ("edit", "2K"),
            ("upscale", "2K"),
            ("advanced_edit", "1K"),
        ],
    )
    async def test_standard_render_keeps_the_client_budget(self, tmp_path, tool, tier):
        client, mock_client = _client_returning(_image_response(_png_bytes()))

        result = await self._render(client, tool, tier, tmp_path)

        assert result.success is True, result.error
        config = mock_client.aio.models.generate_content.call_args.kwargs["config"]
        assert config.http_options is None

    @pytest.mark.asyncio
    async def test_hard_mask_edit_keeps_the_standard_budget(self, tmp_path):
        """Hard masks are capped at 2K, so they never need the long budget."""
        base = tmp_path / "base.png"
        mask = tmp_path / "mask.png"
        Image.new("RGB", (600, 600), color="red").save(base)
        Image.new("L", (600, 600), 255).save(mask)
        client, mock_client = _client_returning(_image_response(_png_bytes()))

        result = await client.advanced_edit(
            image_path=base,
            prompt="brass lamp",
            edit_mode="inpaint_insertion",
            output_path=tmp_path / "out.png",
            mask_path=mask,
            mask_mode="hard",
        )

        assert result.success is True, result.error
        config = mock_client.aio.models.generate_content.call_args.kwargs["config"]
        assert config.http_options.timeout == 90_000
        assert config.http_options.retry_options.attempts == 5
        assert config.http_options.api_version == "v1beta"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "tool, tier, attempts",
        [
            ("generate", "4K", 2),
            ("generate", "8K", 2),
            ("edit", "4K", 2),
            ("edit", "8K", 2),
            ("upscale", "4K", 2),
            ("advanced_edit", "4K", 2),
            ("generate", "1K", 5),
            ("edit", "2K", 5),
            ("upscale", "2K", 5),
            ("advanced_edit", "1K", 5),
        ],
    )
    async def test_rate_limit_message_counts_the_attempts_the_render_had(
        self, tmp_path, tool, tier, attempts
    ):
        client, mock_client = _client_returning(_image_response(_png_bytes()))
        mock_client.aio.models.generate_content = AsyncMock(
            side_effect=errors.ClientError(
                429,
                {
                    "error": {
                        "code": 429,
                        "message": "quota",
                        "status": "RESOURCE_EXHAUSTED",
                    }
                },
            )
        )

        result = await self._render(client, tool, tier, tmp_path)

        assert result.success is False
        assert f"after {attempts} attempts" in result.error
