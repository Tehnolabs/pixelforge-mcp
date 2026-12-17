"""Unit tests for input validation."""

from datetime import date
from pathlib import Path

import pytest
from PIL import Image
from pydantic import ValidationError

from pixelforge_mcp import config as config_module
from pixelforge_mcp.config import Config, ImagenConfig, StorageConfig
from pixelforge_mcp.utils import validation as validation_module
from pixelforge_mcp.utils.api_client import SAFETY_PRESETS
from pixelforge_mcp.utils.validation import (
    ADVANCED_EDIT_MODES,
    ANALYSIS_MODELS,
    ASPECT_RATIOS,
    COST_TABLE,
    DECISION_MODELS,
    DEFAULT_ANALYSIS_MODEL,
    DEFAULT_DECISION_MODEL,
    DEFAULT_MODEL,
    DEPRECATED_ANALYSIS_ALIASES,
    DEPRECATED_MODEL_ALIASES,
    DEPRECATED_VIDEO_ALIASES,
    FLIP_DIRECTIONS,
    FORMAT_EXTENSIONS,
    IMAGE_MODELS,
    IMAGE_SIZE_PIXELS,
    IMAGE_SIZES,
    MAX_BATCH_PROMPTS,
    MODEL_IMAGE_SIZES,
    MODEL_THINKING_LEVELS,
    OUTPUT_FORMATS,
    PANORAMIC_MODELS,
    PANORAMIC_RATIOS,
    PERSON_GENERATION_OPTIONS,
    PROMPT_STYLES,
    QUALITY_PRESETS,
    RETIRED_MODELS,
    RETIRED_VIDEO_MODELS,
    SAFETY_SETTINGS,
    SDK_IMAGE_SIZE_VALUES,
    THINKING_LEVELS,
    VIDEO_MODELS,
    WATERMARK_POSITIONS,
    AdvancedEditInput,
    AnalyzeImageInput,
    BatchGenerateInput,
    CompareImagesInput,
    DecomposeLayersInput,
    DetectObjectsInput,
    EditImageInput,
    EditVideoInput,
    EstimateCostInput,
    EvaluateImageInput,
    ExtractTextInput,
    GenerateImageInput,
    GenerateSvgInput,
    GenerateVideoInput,
    OptimizePromptInput,
    RemoveBackgroundInput,
    SegmentObjectsInput,
    TransformImageInput,
    UpscaleImageInput,
    _validate_image_path,
    _validate_video_file_path,
    _validate_video_reference,
    check_model_image_size,
    check_model_thinking_level,
    price_change_note,
    supported_aspect_ratios,
    supported_image_sizes,
    token_rates,
    unit_cost,
    validate_hard_mask_pair,
)
from tests.unit.images import write_image


class TestGenerateImageInput:
    """Tests for GenerateImageInput validation."""

    def test_valid_input_with_defaults(self):
        """Test valid input with default values."""
        input_data = GenerateImageInput(prompt="a beautiful sunset")

        assert input_data.prompt == "a beautiful sunset"
        assert input_data.output_filename is None
        assert input_data.aspect_ratio == "1:1"
        assert input_data.temperature == 0.7
        assert input_data.model is None
        assert input_data.safety_setting == "preset:strict"
        assert input_data.image_size is None
        assert input_data.number_of_images == 1
        assert input_data.output_format == "png"
        assert input_data.person_generation is None

    def test_valid_input_with_custom_values(self):
        """Test valid input with custom values."""
        input_data = GenerateImageInput(
            prompt="test prompt",
            output_filename="test.png",
            aspect_ratio="16:9",
            temperature=0.9,
            model="custom-model",
            safety_setting="preset:relaxed",
        )

        assert input_data.prompt == "test prompt"
        assert input_data.output_filename == "test.png"
        assert input_data.aspect_ratio == "16:9"
        assert input_data.temperature == 0.9
        assert input_data.model == "custom-model"
        assert input_data.safety_setting == "preset:relaxed"

    def test_empty_prompt_rejected(self):
        """Test empty prompt is rejected."""
        with pytest.raises(ValidationError, match="Prompt cannot be empty"):
            GenerateImageInput(prompt="")

    def test_whitespace_prompt_rejected(self):
        """Test whitespace-only prompt is rejected."""
        with pytest.raises(ValidationError, match="Prompt cannot be empty"):
            GenerateImageInput(prompt="   ")

    def test_long_prompt_rejected(self):
        """Test overly long prompt is rejected."""
        long_prompt = "a" * 2001
        with pytest.raises(ValidationError, match="Prompt too long"):
            GenerateImageInput(prompt=long_prompt)

    def test_max_length_prompt_accepted(self):
        """Test prompt at max length is accepted."""
        max_prompt = "a" * 2000
        input_data = GenerateImageInput(prompt=max_prompt)
        assert len(input_data.prompt) == 2000

    def test_panoramic_aspect_ratios_accepted(self):
        """Test panoramic aspect ratios are accepted by GenerateImageInput."""
        for ratio in ["1:4", "4:1", "1:8", "8:1"]:
            input_data = GenerateImageInput(prompt="test", aspect_ratio=ratio)
            assert input_data.aspect_ratio == ratio

    def test_invalid_aspect_ratio(self):
        """Test invalid aspect ratio is rejected."""
        with pytest.raises(ValidationError, match="Invalid aspect ratio"):
            GenerateImageInput(prompt="test", aspect_ratio="5:5")

    def test_all_aspect_ratios_valid(self):
        """Test all defined aspect ratios are accepted."""
        for ratio in ASPECT_RATIOS:
            input_data = GenerateImageInput(prompt="test", aspect_ratio=ratio)
            assert input_data.aspect_ratio == ratio

    def test_temperature_too_low(self):
        """Test temperature below 0 is rejected."""
        with pytest.raises(ValidationError):
            GenerateImageInput(prompt="test", temperature=-0.1)

    def test_temperature_too_high(self):
        """Test temperature above 2 is rejected."""
        with pytest.raises(ValidationError):
            GenerateImageInput(prompt="test", temperature=2.1)

    def test_temperature_boundaries(self):
        """Test temperature at boundaries is accepted."""
        # 0.0
        input_data = GenerateImageInput(prompt="test", temperature=0.0)
        assert input_data.temperature == 0.0

        # 2.0
        input_data = GenerateImageInput(prompt="test", temperature=2.0)
        assert input_data.temperature == 2.0

    def test_filename_with_path_separator_rejected(self):
        """Test filename with path separators is rejected."""
        with pytest.raises(ValidationError, match="cannot contain path separators"):
            GenerateImageInput(prompt="test", output_filename="../test.png")

        with pytest.raises(ValidationError, match="cannot contain path separators"):
            GenerateImageInput(prompt="test", output_filename="dir/test.png")

    def test_filename_with_invalid_characters_rejected(self):
        """Test filename with invalid characters is rejected."""
        with pytest.raises(ValidationError, match="can only contain"):
            GenerateImageInput(prompt="test", output_filename="test@file.png")

    def test_filename_auto_extension(self):
        """Test filename automatically gets .png extension if missing."""
        input_data = GenerateImageInput(prompt="test", output_filename="myimage")
        assert input_data.output_filename == "myimage.png"

    def test_filename_with_valid_extensions(self):
        """Test filenames with valid extensions are accepted."""
        for ext in [".png", ".jpg", ".jpeg", ".webp"]:
            input_data = GenerateImageInput(prompt="test", output_filename=f"test{ext}")
            assert input_data.output_filename == f"test{ext}"

    def test_filename_with_mixed_case_extension(self):
        """Test filename with mixed case extension."""
        input_data = GenerateImageInput(prompt="test", output_filename="test.PNG")
        assert input_data.output_filename == "test.PNG"


class TestGenerateImageSize:
    """Tests for image_size validation."""

    def test_valid_image_sizes(self):
        """Test all valid image sizes are accepted on models that support them."""
        for size in IMAGE_SIZES:
            model = "gemini-3.1-flash-image" if size == "0.5K" else None
            input_data = GenerateImageInput(prompt="test", image_size=size, model=model)
            assert input_data.image_size == size

    def test_image_size_case_insensitive(self):
        """Test image_size accepts lowercase and normalizes to uppercase."""
        input_data = GenerateImageInput(prompt="test", image_size="4k")
        assert input_data.image_size == "4K"

        input_data = GenerateImageInput(prompt="test", image_size="2k")
        assert input_data.image_size == "2K"

    def test_half_k_size_accepted(self):
        """Test 0.5K (gemini-3.1-flash-image only) is accepted and normalized."""
        assert "0.5K" in IMAGE_SIZES
        input_data = GenerateImageInput(
            prompt="test", model="gemini-3.1-flash-image", image_size="0.5k"
        )
        assert input_data.image_size == "0.5K"

    def test_invalid_image_size_rejected(self):
        """Test invalid image sizes are rejected."""
        with pytest.raises(ValidationError, match="Invalid image size"):
            GenerateImageInput(prompt="test", image_size="16K")

    def test_none_image_size_accepted(self):
        """Test None image_size is accepted (uses API default)."""
        input_data = GenerateImageInput(prompt="test", image_size=None)
        assert input_data.image_size is None

    def test_default_image_size_is_none(self):
        """Test default image_size is None (API uses 1K)."""
        input_data = GenerateImageInput(prompt="test")
        assert input_data.image_size is None


class TestGenerateNumberOfImages:
    """Tests for number_of_images validation."""

    def test_default_is_one(self):
        """Test default number_of_images is 1."""
        input_data = GenerateImageInput(prompt="test")
        assert input_data.number_of_images == 1

    def test_valid_range(self):
        """Test valid range 1-4 is accepted."""
        for n in [1, 2, 3, 4]:
            input_data = GenerateImageInput(prompt="test", number_of_images=n)
            assert input_data.number_of_images == n

    def test_zero_rejected(self):
        """Test 0 images is rejected."""
        with pytest.raises(ValidationError):
            GenerateImageInput(prompt="test", number_of_images=0)

    def test_five_rejected(self):
        """Test 5 images is rejected (max is 4)."""
        with pytest.raises(ValidationError):
            GenerateImageInput(prompt="test", number_of_images=5)

    def test_negative_rejected(self):
        """Test negative number is rejected."""
        with pytest.raises(ValidationError):
            GenerateImageInput(prompt="test", number_of_images=-1)


class TestGenerateOutputFormat:
    """Tests for output_format validation."""

    def test_default_is_png(self):
        """Test default output format is png."""
        input_data = GenerateImageInput(prompt="test")
        assert input_data.output_format == "png"

    def test_all_valid_formats(self):
        """Test all valid formats are accepted."""
        for fmt in OUTPUT_FORMATS:
            input_data = GenerateImageInput(prompt="test", output_format=fmt)
            assert input_data.output_format == fmt

    def test_format_case_insensitive(self):
        """Test format is case insensitive."""
        input_data = GenerateImageInput(prompt="test", output_format="JPEG")
        assert input_data.output_format == "jpeg"

        input_data = GenerateImageInput(prompt="test", output_format="WebP")
        assert input_data.output_format == "webp"

    def test_invalid_format_rejected(self):
        """Test invalid formats are rejected."""
        with pytest.raises(ValidationError, match="Invalid output format"):
            GenerateImageInput(prompt="test", output_format="bmp")

        with pytest.raises(ValidationError, match="Invalid output format"):
            GenerateImageInput(prompt="test", output_format="gif")


class TestGeneratePersonGeneration:
    """Tests for person_generation validation."""

    def test_default_is_none(self):
        """Test default person_generation is None."""
        input_data = GenerateImageInput(prompt="test")
        assert input_data.person_generation is None

    def test_all_valid_options(self):
        """Test all valid person_generation options."""
        for option in PERSON_GENERATION_OPTIONS:
            input_data = GenerateImageInput(prompt="test", person_generation=option)
            assert input_data.person_generation == option

    def test_case_insensitive(self):
        """Test person_generation is case insensitive."""
        input_data = GenerateImageInput(prompt="test", person_generation="ALLOW")
        assert input_data.person_generation == "allow"

        input_data = GenerateImageInput(prompt="test", person_generation="Adults_Only")
        assert input_data.person_generation == "adults_only"

    def test_invalid_option_rejected(self):
        """Test invalid person_generation is rejected."""
        with pytest.raises(ValidationError, match="Invalid person generation"):
            GenerateImageInput(prompt="test", person_generation="block_all")


class TestGenerateAllNewParams:
    """Tests for using all new params together."""

    def test_all_new_params_combined(self):
        """Test all new Phase 1 params work together."""
        input_data = GenerateImageInput(
            prompt="test prompt",
            image_size="4K",
            number_of_images=3,
            output_format="webp",
            person_generation="allow",
        )
        assert input_data.image_size == "4K"
        assert input_data.number_of_images == 3
        assert input_data.output_format == "webp"
        assert input_data.person_generation == "allow"


class TestQualityPresets:
    """Tests for quality preset validation."""

    def test_quality_preset_valid(self):
        """Test quality='fast' is accepted."""
        data = GenerateImageInput(prompt="test", quality="fast")
        assert data.quality == "fast"

    def test_quality_preset_all_valid(self):
        """Test all valid quality presets are accepted."""
        for preset in QUALITY_PRESETS:
            data = GenerateImageInput(prompt="test", quality=preset)
            assert data.quality == preset

    def test_quality_presets_resolve_to_stable_models(self):
        """Test presets map to the stable models and sizes."""
        assert QUALITY_PRESETS["fast"] == {
            "model": "gemini-3.1-flash-lite-image",
            "image_size": None,
        }
        assert QUALITY_PRESETS["balanced"] == {
            "model": "gemini-nano-banana-3",
            "image_size": "1K",
        }
        assert QUALITY_PRESETS["quality"] == {
            "model": "gemini-3-pro-image",
            "image_size": "2K",
        }

    def test_quality_presets_use_supported_models(self):
        """Test every preset points at a listed image model."""
        for name, preset in QUALITY_PRESETS.items():
            assert preset["model"] in IMAGE_MODELS, name
            assert preset["model"] in COST_TABLE, name
            size = preset["image_size"]
            assert size is None or size in IMAGE_SIZES, name

    def test_quality_preset_case_insensitive(self):
        """Test quality is case insensitive."""
        data = GenerateImageInput(prompt="test", quality="BALANCED")
        assert data.quality == "balanced"

    def test_quality_preset_invalid(self):
        """Test quality='ultra' is rejected."""
        with pytest.raises(ValidationError, match="Invalid quality preset"):
            GenerateImageInput(prompt="test", quality="ultra")

    def test_quality_and_model_exclusive(self):
        """Test both quality and model set raises ValidationError."""
        with pytest.raises(ValidationError, match="mutually exclusive"):
            GenerateImageInput(
                prompt="test",
                quality="fast",
                model="gemini-2.5-flash-image",
            )

    def test_quality_without_model_ok(self):
        """Test quality alone works fine without model."""
        data = GenerateImageInput(prompt="test", quality="quality")
        assert data.quality == "quality"
        assert data.model is None

    def test_quality_default_is_none(self):
        """Test default quality is None."""
        data = GenerateImageInput(prompt="test")
        assert data.quality is None

    def test_fast_preset_rejects_sizes_lite_cannot_output(self):
        """quality='fast' resolves to the 1K-only lite model."""
        with pytest.raises(ValidationError, match="cannot output 2K"):
            GenerateImageInput(prompt="test", quality="fast", image_size="2K")
        with pytest.raises(ValidationError, match=r"cannot output 0\.5K"):
            GenerateImageInput(prompt="test", quality="fast", image_size="0.5K")

    def test_fast_preset_accepts_1k(self):
        data = GenerateImageInput(prompt="test", quality="fast", image_size="1K")
        assert data.image_size == "1K"

    def test_presets_with_fixed_size_ignore_caller_size(self):
        """'quality' pins 2K, so a 4K request is accepted and overridden."""
        data = GenerateImageInput(prompt="test", quality="quality", image_size="4K")
        assert data.quality == "quality"


class TestBatchGenerateInput:
    """batch_generate shares the generate_image rules for its settings."""

    def test_defaults(self):
        data = BatchGenerateInput(prompts=["  a red bicycle  "])
        assert data.prompts == ["a red bicycle"]
        assert data.model is None
        assert data.aspect_ratio == "1:1"
        assert data.output_format == "png"
        assert data.quality is None

    def test_empty_list_rejected(self):
        with pytest.raises(ValidationError, match="No prompts provided"):
            BatchGenerateInput(prompts=[])

    def test_too_many_prompts_rejected(self):
        with pytest.raises(
            ValidationError, match=f"Maximum {MAX_BATCH_PROMPTS} prompts per batch"
        ):
            BatchGenerateInput(prompts=["x"] * (MAX_BATCH_PROMPTS + 1))

    def test_count_is_checked_before_the_prompts(self):
        """An oversized batch of blank prompts reports its size."""
        with pytest.raises(ValidationError) as exc:
            BatchGenerateInput(prompts=[" "] * (MAX_BATCH_PROMPTS + 1))
        errors = exc.value.errors()
        assert len(errors) == 1
        assert "prompts per batch" in errors[0]["msg"]

    def test_blank_prompt_rejected_with_its_index(self):
        with pytest.raises(ValidationError) as exc:
            BatchGenerateInput(prompts=["fine", "   "])
        errors = exc.value.errors()
        assert errors[0]["loc"] == ("prompts", 1)
        assert "Prompt cannot be empty" in errors[0]["msg"]

    def test_overlong_prompt_rejected_with_its_index(self):
        with pytest.raises(ValidationError) as exc:
            BatchGenerateInput(prompts=["x" * 2001])
        errors = exc.value.errors()
        assert errors[0]["loc"] == ("prompts", 0)
        assert "max 2000 characters" in errors[0]["msg"]

    def test_prompt_at_limit_accepted(self):
        assert BatchGenerateInput(prompts=["x" * 2000]).prompts == ["x" * 2000]

    def test_unknown_output_format_rejected(self):
        with pytest.raises(ValidationError, match="Invalid output format"):
            BatchGenerateInput(prompts=["x"], output_format="gif")

    def test_output_format_normalised(self):
        assert BatchGenerateInput(prompts=["x"], output_format="PNG").output_format == (
            "png"
        )

    def test_unknown_aspect_ratio_rejected(self):
        with pytest.raises(ValidationError, match="Invalid aspect ratio"):
            BatchGenerateInput(prompts=["x"], aspect_ratio="7:3")

    def test_panoramic_ratio_accepted_on_any_model(self):
        """Same policy as GenerateImageInput: no panoramic gate per model."""
        data = BatchGenerateInput(
            prompts=["x"], aspect_ratio="1:8", model="gemini-3-pro-image"
        )
        assert data.aspect_ratio == "1:8"

    def test_quality_and_model_mutually_exclusive(self):
        with pytest.raises(ValidationError, match="mutually exclusive"):
            BatchGenerateInput(
                prompts=["x"], quality="fast", model="gemini-3-pro-image"
            )

    @pytest.mark.parametrize("preset", list(QUALITY_PRESETS))
    def test_quality_preset_any_case(self, preset):
        data = BatchGenerateInput(prompts=["x"], quality=preset.upper())
        assert data.quality == preset

    def test_unknown_quality_rejected(self):
        with pytest.raises(ValidationError, match="Invalid quality preset"):
            BatchGenerateInput(prompts=["x"], quality="ultra")

    def test_blank_model_means_default(self):
        """A blank model is no model, so it does not clash with quality."""
        data = BatchGenerateInput(prompts=["x"], model="  ", quality="fast")
        assert data.model is None
        assert data.quality == "fast"


class TestEditImageInput:
    """Tests for EditImageInput validation."""

    def test_valid_input(self, tmp_path):
        """Test valid edit input."""
        image_path = tmp_path / "test.png"
        write_image(image_path)

        input_data = EditImageInput(
            prompt="add clouds",
            input_image_path=str(image_path),
            temperature=0.8,
        )

        assert input_data.prompt == "add clouds"
        assert Path(input_data.input_image_path) == image_path.absolute()
        assert input_data.temperature == 0.8
        assert input_data.output_filename is None

    def test_empty_prompt_rejected(self):
        """Test empty prompt is rejected."""
        with pytest.raises(ValidationError, match="Prompt cannot be empty"):
            EditImageInput(prompt="", input_image_path="/test.png")

    def test_long_prompt_rejected(self):
        """Test overly long prompt is rejected."""
        long_prompt = "a" * 2001
        with pytest.raises(ValidationError, match="Prompt too long"):
            EditImageInput(prompt=long_prompt, input_image_path="/test.png")

    def test_nonexistent_image_rejected(self):
        """Test non-existent input image is rejected."""
        with pytest.raises(ValidationError, match="not found"):
            EditImageInput(prompt="test", input_image_path="/nonexistent/image.png")

    def test_directory_path_rejected(self, tmp_path):
        """Test directory path is rejected as input image."""
        with pytest.raises(ValidationError, match="not a file"):
            EditImageInput(prompt="test", input_image_path=str(tmp_path))

    def test_invalid_image_format_rejected(self, tmp_path):
        """Test invalid image format is rejected."""
        text_file = tmp_path / "test.txt"
        text_file.touch()

        with pytest.raises(ValidationError, match="Invalid image format"):
            EditImageInput(prompt="test", input_image_path=str(text_file))

    def test_temperature_validation(self, tmp_path):
        """Test temperature validation in edit input."""
        image_path = tmp_path / "test.png"
        write_image(image_path)

        with pytest.raises(ValidationError):
            EditImageInput(
                prompt="test",
                input_image_path=str(image_path),
                temperature=-0.1,
            )

        with pytest.raises(ValidationError):
            EditImageInput(
                prompt="test",
                input_image_path=str(image_path),
                temperature=2.1,
            )

    def test_model_param_accepted(self, tmp_path):
        """Test model parameter is accepted for edit."""
        image_path = tmp_path / "test.png"
        write_image(image_path)

        input_data = EditImageInput(
            prompt="add clouds",
            input_image_path=str(image_path),
            model="gemini-3-pro-image",
        )
        assert input_data.model == "gemini-3-pro-image"

    def test_model_default_is_none(self, tmp_path):
        """Test model default is None."""
        image_path = tmp_path / "test.png"
        write_image(image_path)

        input_data = EditImageInput(
            prompt="add clouds",
            input_image_path=str(image_path),
        )
        assert input_data.model is None

    def test_output_format_accepted(self, tmp_path):
        """Test output_format parameter for edit."""
        image_path = tmp_path / "test.png"
        write_image(image_path)

        for fmt in OUTPUT_FORMATS:
            input_data = EditImageInput(
                prompt="add clouds",
                input_image_path=str(image_path),
                output_format=fmt,
            )
            assert input_data.output_format == fmt

    def test_output_format_default_is_png(self, tmp_path):
        """Test output_format default is png."""
        image_path = tmp_path / "test.png"
        write_image(image_path)

        input_data = EditImageInput(
            prompt="add clouds",
            input_image_path=str(image_path),
        )
        assert input_data.output_format == "png"

    def test_invalid_output_format_rejected(self, tmp_path):
        """Test invalid output format is rejected for edit."""
        image_path = tmp_path / "test.png"
        write_image(image_path)

        with pytest.raises(ValidationError, match="Invalid output format"):
            EditImageInput(
                prompt="add clouds",
                input_image_path=str(image_path),
                output_format="bmp",
            )

    def test_edit_filename_path_traversal(self, tmp_path):
        """Test path traversal in edit output_filename is rejected."""
        image_path = tmp_path / "test.png"
        write_image(image_path)

        with pytest.raises(ValidationError, match="cannot contain path separators"):
            EditImageInput(
                prompt="add clouds",
                input_image_path=str(image_path),
                output_filename="../evil.png",
            )

    def test_edit_filename_with_slash(self, tmp_path):
        """Test slash in edit output_filename is rejected."""
        image_path = tmp_path / "test.png"
        write_image(image_path)

        with pytest.raises(ValidationError, match="cannot contain path separators"):
            EditImageInput(
                prompt="add clouds",
                input_image_path=str(image_path),
                output_filename="dir/evil.png",
            )

    def test_edit_filename_special_chars(self, tmp_path):
        """Test special characters in edit output_filename are rejected."""
        image_path = tmp_path / "test.png"
        write_image(image_path)

        with pytest.raises(ValidationError, match="can only contain"):
            EditImageInput(
                prompt="add clouds",
                input_image_path=str(image_path),
                output_filename="test@file.png",
            )

    def test_edit_filename_valid(self, tmp_path):
        """Test valid edit output_filename is accepted."""
        image_path = tmp_path / "test.png"
        write_image(image_path)

        input_data = EditImageInput(
            prompt="add clouds",
            input_image_path=str(image_path),
            output_filename="my_image.png",
        )
        assert input_data.output_filename == "my_image.png"


class TestAnalyzeImageInput:
    """Tests for AnalyzeImageInput validation."""

    def test_valid_input(self, tmp_path):
        """Test valid analyze input."""
        image_path = tmp_path / "test.jpg"
        write_image(image_path)

        input_data = AnalyzeImageInput(image_path=str(image_path))

        assert Path(input_data.image_path) == image_path.absolute()

    def test_nonexistent_image_rejected(self):
        """Test non-existent image is rejected."""
        with pytest.raises(ValidationError, match="not found"):
            AnalyzeImageInput(image_path="/nonexistent/image.png")

    def test_directory_path_rejected(self, tmp_path):
        """Test directory path is rejected."""
        with pytest.raises(ValidationError, match="not a file"):
            AnalyzeImageInput(image_path=str(tmp_path))

    def test_invalid_format_rejected(self, tmp_path):
        """Test invalid image format is rejected."""
        text_file = tmp_path / "test.txt"
        text_file.touch()

        with pytest.raises(ValidationError, match="Invalid image format"):
            AnalyzeImageInput(image_path=str(text_file))

    def test_all_valid_formats_accepted(self, tmp_path):
        """Test all valid image formats are accepted."""
        for ext in [".png", ".jpg", ".jpeg", ".webp"]:
            image_path = tmp_path / f"test{ext}"
            write_image(image_path)

            input_data = AnalyzeImageInput(image_path=str(image_path))
            assert Path(input_data.image_path).suffix.lower() == ext

    def test_none_prompt_accepted(self, tmp_path):
        """Test None prompt is accepted (uses default)."""
        image_path = tmp_path / "test.png"
        write_image(image_path)

        input_data = AnalyzeImageInput(image_path=str(image_path), prompt=None)
        assert input_data.prompt is None

    def test_valid_custom_prompt(self, tmp_path):
        """Test valid custom prompt is accepted."""
        image_path = tmp_path / "test.png"
        write_image(image_path)

        input_data = AnalyzeImageInput(
            image_path=str(image_path),
            prompt="Extract all text from this image",
        )
        assert input_data.prompt == "Extract all text from this image"

    def test_prompt_whitespace_stripped(self, tmp_path):
        """Test prompt whitespace is stripped."""
        image_path = tmp_path / "test.png"
        write_image(image_path)

        input_data = AnalyzeImageInput(
            image_path=str(image_path), prompt="  some prompt  "
        )
        assert input_data.prompt == "some prompt"

    def test_empty_prompt_rejected(self, tmp_path):
        """Test empty prompt string is rejected."""
        image_path = tmp_path / "test.png"
        write_image(image_path)

        with pytest.raises(ValidationError, match="Prompt cannot be empty"):
            AnalyzeImageInput(image_path=str(image_path), prompt="")

    def test_whitespace_only_prompt_rejected(self, tmp_path):
        """Test whitespace-only prompt is rejected."""
        image_path = tmp_path / "test.png"
        write_image(image_path)

        with pytest.raises(ValidationError, match="Prompt cannot be empty"):
            AnalyzeImageInput(image_path=str(image_path), prompt="   ")

    def test_long_prompt_rejected(self, tmp_path):
        """Test prompt over 2000 characters is rejected."""
        image_path = tmp_path / "test.png"
        write_image(image_path)

        with pytest.raises(ValidationError, match="Prompt too long"):
            AnalyzeImageInput(image_path=str(image_path), prompt="a" * 2001)

    def test_max_length_prompt_accepted(self, tmp_path):
        """Test prompt at exactly 2000 characters is accepted."""
        image_path = tmp_path / "test.png"
        write_image(image_path)

        input_data = AnalyzeImageInput(image_path=str(image_path), prompt="a" * 2000)
        assert len(input_data.prompt) == 2000


class TestAspectRatios:
    """Tests for aspect ratio constants."""

    def test_aspect_ratios_defined(self):
        """Test aspect ratios constant is defined."""
        assert isinstance(ASPECT_RATIOS, list)
        assert len(ASPECT_RATIOS) > 0

    def test_common_ratios_included(self):
        """Test common aspect ratios are included."""
        common_ratios = ["1:1", "16:9", "9:16", "4:3", "3:4"]
        for ratio in common_ratios:
            assert ratio in ASPECT_RATIOS, f"{ratio} should be in ASPECT_RATIOS"

    def test_panoramic_ratios_included(self):
        """Test panoramic aspect ratios are included."""
        panoramic_ratios = ["1:4", "4:1", "1:8", "8:1"]
        for ratio in panoramic_ratios:
            assert ratio in ASPECT_RATIOS, f"{ratio} should be in ASPECT_RATIOS"


class TestConstants:
    """Tests for validation constants."""

    def test_format_extensions_complete(self):
        """Test all output formats have an extension mapping."""
        for fmt in OUTPUT_FORMATS:
            assert fmt in FORMAT_EXTENSIONS

    def test_format_extensions_have_dot(self):
        """Test all extensions start with a dot."""
        for ext in FORMAT_EXTENSIONS.values():
            assert ext.startswith(".")

    def test_image_sizes_are_uppercase(self):
        """Test all image sizes are uppercase."""
        for size in IMAGE_SIZES:
            assert size == size.upper()

    def test_prompt_styles_defined(self):
        """Test prompt styles list is populated."""
        assert len(PROMPT_STYLES) > 0
        assert "photorealistic" in PROMPT_STYLES
        assert "cinematic" in PROMPT_STYLES

    def test_cost_table_has_all_models(self):
        """Test cost table covers image, analysis, decision, and video models."""
        all_models = IMAGE_MODELS + ANALYSIS_MODELS + DECISION_MODELS + VIDEO_MODELS
        for model_name in all_models:
            assert model_name in COST_TABLE, f"{model_name} missing from COST_TABLE"
        assert set(COST_TABLE) == set(all_models)

    def test_image_models_have_generate_and_edit(self):
        """Test image models price generate and edit, but not analyze."""
        for model_name in IMAGE_MODELS:
            costs = COST_TABLE[model_name]
            assert "generate" in costs, f"{model_name} missing generate"
            assert "edit" in costs, f"{model_name} missing edit"
            assert "analyze" not in costs, f"{model_name} should not price analyze"

    def test_analysis_models_only_have_analyze(self):
        """Test analysis models price analyze only."""
        for model_name in ANALYSIS_MODELS:
            assert set(COST_TABLE[model_name]) == {"analyze"}, model_name

    def test_cost_table_prices(self):
        """Test cost table holds the stable-model 1K prices."""
        assert COST_TABLE["gemini-nano-banana-2.1"]["generate"] == 0.0336
        assert COST_TABLE["gemini-3.1-flash-lite-image"]["generate"] == 0.0336
        assert COST_TABLE["gemini-3.1-flash-image"]["generate"] == 0.067
        assert COST_TABLE["gemini-3-pro-image"]["generate"] == 0.134
        assert COST_TABLE["gemini-2.5-flash-image"]["generate"] == 0.039
        assert COST_TABLE["gemini-3.5-flash-lite"]["analyze"] == 0.001
        assert COST_TABLE["gemini-3.8-flash"]["analyze"] == 0.004

    def test_default_models(self):
        """Test default image and analysis models are listed."""
        assert DEFAULT_MODEL == "gemini-nano-banana-3"
        assert DEFAULT_MODEL in IMAGE_MODELS
        assert DEFAULT_ANALYSIS_MODEL == "gemini-3.5-flash-lite"
        assert DEFAULT_ANALYSIS_MODEL in ANALYSIS_MODELS

    def test_retired_and_aliased_models_not_listed(self):
        """Test retired and aliased IDs are not offered as models."""
        for model_name in list(RETIRED_MODELS) + list(DEPRECATED_MODEL_ALIASES):
            assert model_name not in IMAGE_MODELS
            assert model_name not in COST_TABLE

    def test_replacements_are_listed_image_models(self):
        """Test every alias and retirement points at a listed image model."""
        for replacement in DEPRECATED_MODEL_ALIASES.values():
            assert replacement in IMAGE_MODELS
        for replacement in RETIRED_MODELS.values():
            assert replacement in IMAGE_MODELS

    def test_deprecated_aliases(self):
        """Test preview IDs map to the replacements Google names."""
        assert DEPRECATED_MODEL_ALIASES == {
            "gemini-3-pro-image-preview": "gemini-3-pro-image",
            "gemini-3.1-flash-image-preview": "gemini-nano-banana-3",
        }

    def test_retired_models_are_imagen_4_and_shutdown_previews(self):
        """Test retired image model IDs include Imagen 4 and shut-down previews."""
        assert set(RETIRED_MODELS) == {
            "imagen-4.0-generate-001",
            "imagen-4.0-fast-generate-001",
            "imagen-4.0-ultra-generate-001",
            "gemini-2.5-flash-image-preview",
            "gemini-2.0-flash-preview-image-generation",
        }


# ------------------------------------------------------------------
# Phase 2+ new input model tests
# ------------------------------------------------------------------


class TestReferenceImages:
    """Tests for reference_images on GenerateImageInput."""

    def test_default_is_none(self):
        """Test default reference_images is None."""
        data = GenerateImageInput(prompt="test")
        assert data.reference_images is None

    def test_valid_references(self, tmp_path):
        """Test valid reference images are accepted."""
        imgs = []
        for i in range(3):
            p = tmp_path / f"ref{i}.png"
            write_image(p)
            imgs.append(str(p))
        data = GenerateImageInput(prompt="test", reference_images=imgs)
        assert len(data.reference_images) == 3

    def test_too_many_references_rejected(self, tmp_path):
        """Test more than 14 reference images is rejected."""
        imgs = []
        for i in range(15):
            p = tmp_path / f"ref{i}.png"
            write_image(p)
            imgs.append(str(p))
        with pytest.raises(ValidationError, match="Maximum 14"):
            GenerateImageInput(prompt="test", reference_images=imgs)

    def test_nonexistent_reference_rejected(self):
        """Test non-existent reference image is rejected."""
        with pytest.raises(ValidationError, match="not found"):
            GenerateImageInput(
                prompt="test",
                reference_images=["/nonexistent/ref.png"],
            )

    def test_empty_list_becomes_none(self):
        """Test empty list is normalized to None."""
        data = GenerateImageInput(prompt="test", reference_images=[])
        assert data.reference_images is None


class TestOptimizePromptInput:
    """Tests for OptimizePromptInput validation."""

    def test_valid_input(self):
        """Test valid prompt optimization input."""
        data = OptimizePromptInput(prompt="a cat on a chair")
        assert data.prompt == "a cat on a chair"
        assert data.style is None

    def test_valid_style(self):
        """Test valid style is accepted."""
        for style in PROMPT_STYLES:
            data = OptimizePromptInput(prompt="test", style=style)
            assert data.style == style

    def test_style_case_insensitive(self):
        """Test style is case insensitive."""
        data = OptimizePromptInput(prompt="test", style="CINEMATIC")
        assert data.style == "cinematic"

    def test_invalid_style_rejected(self):
        """Test invalid style is rejected."""
        with pytest.raises(ValidationError, match="Invalid style"):
            OptimizePromptInput(prompt="test", style="cubism")

    def test_empty_prompt_rejected(self):
        """Test empty prompt is rejected."""
        with pytest.raises(ValidationError, match="Prompt cannot be empty"):
            OptimizePromptInput(prompt="")


class TestExtractTextInput:
    """Tests for ExtractTextInput validation."""

    def test_valid_input(self, tmp_path):
        """Test valid OCR input."""
        img = tmp_path / "screenshot.png"
        write_image(img)
        data = ExtractTextInput(image_path=str(img))
        assert Path(data.image_path) == img.absolute()

    def test_nonexistent_rejected(self):
        """Test non-existent image is rejected."""
        with pytest.raises(ValidationError, match="not found"):
            ExtractTextInput(image_path="/nonexistent.png")


class TestDetectObjectsInput:
    """Tests for DetectObjectsInput validation."""

    def test_valid_input(self, tmp_path):
        """Test valid detection input."""
        img = tmp_path / "photo.jpg"
        write_image(img)
        data = DetectObjectsInput(image_path=str(img))
        assert data.objects is None

    def test_with_specific_objects(self, tmp_path):
        """Test specific objects parameter."""
        img = tmp_path / "photo.jpg"
        write_image(img)
        data = DetectObjectsInput(image_path=str(img), objects="cats and dogs")
        assert data.objects == "cats and dogs"


class TestCompareImagesInput:
    """Tests for CompareImagesInput validation."""

    def test_valid_two_images(self, tmp_path):
        """Test valid comparison with 2 images."""
        imgs = []
        for i in range(2):
            p = tmp_path / f"img{i}.png"
            write_image(p)
            imgs.append(str(p))
        data = CompareImagesInput(image_paths=imgs)
        assert len(data.image_paths) == 2

    def test_single_image_rejected(self, tmp_path):
        """Test single image is rejected."""
        p = tmp_path / "img.png"
        write_image(p)
        with pytest.raises(ValidationError, match="At least 2"):
            CompareImagesInput(image_paths=[str(p)])

    def test_too_many_rejected(self, tmp_path):
        """Test more than 10 images is rejected."""
        imgs = []
        for i in range(11):
            p = tmp_path / f"img{i}.png"
            write_image(p)
            imgs.append(str(p))
        with pytest.raises(ValidationError, match="Maximum 10"):
            CompareImagesInput(image_paths=imgs)

    def test_with_custom_prompt(self, tmp_path):
        """Test comparison with custom prompt."""
        imgs = [str(tmp_path / f"img{i}.png") for i in range(2)]
        for p in imgs:
            write_image(p)
        data = CompareImagesInput(image_paths=imgs, prompt="color differences")
        assert data.prompt == "color differences"


class TestRemoveBackgroundInput:
    """Tests for RemoveBackgroundInput validation."""

    def test_valid_input(self, tmp_path):
        """Test valid background removal input."""
        img = tmp_path / "product.jpg"
        write_image(img)
        data = RemoveBackgroundInput(image_path=str(img))
        assert data.output_format == "png"

    def test_nonexistent_rejected(self):
        """Test non-existent image is rejected."""
        with pytest.raises(ValidationError, match="not found"):
            RemoveBackgroundInput(image_path="/nonexistent.png")

    def test_removebg_filename_path_traversal(self, tmp_path):
        """Test path traversal in remove background output_filename is rejected."""
        img = tmp_path / "product.jpg"
        write_image(img)

        with pytest.raises(ValidationError, match="cannot contain path separators"):
            RemoveBackgroundInput(
                image_path=str(img),
                output_filename="../evil.png",
            )

    def test_removebg_filename_with_slash(self, tmp_path):
        """Test slash in remove background output_filename is rejected."""
        img = tmp_path / "product.jpg"
        write_image(img)

        with pytest.raises(ValidationError, match="cannot contain path separators"):
            RemoveBackgroundInput(
                image_path=str(img),
                output_filename="dir/evil.png",
            )

    def test_removebg_filename_special_chars(self, tmp_path):
        """Test special characters in remove background output_filename are rejected."""
        img = tmp_path / "product.jpg"
        write_image(img)

        with pytest.raises(ValidationError, match="can only contain"):
            RemoveBackgroundInput(
                image_path=str(img),
                output_filename="test@file.png",
            )

    def test_removebg_filename_valid(self, tmp_path):
        """Test valid remove background output_filename is accepted."""
        img = tmp_path / "product.jpg"
        write_image(img)

        data = RemoveBackgroundInput(
            image_path=str(img),
            output_filename="my_image.png",
        )
        assert data.output_filename == "my_image.png"


class TestEstimateCostInput:
    """Tests for EstimateCostInput validation."""

    def test_valid_operations(self):
        """Test all valid operations."""
        for op in ["generate", "edit", "analyze"]:
            data = EstimateCostInput(operation=op)
            assert data.operation == op

    def test_operation_case_insensitive(self):
        """Test operation is case insensitive."""
        data = EstimateCostInput(operation="GENERATE")
        assert data.operation == "generate"

    def test_invalid_operation_rejected(self):
        """Test invalid operation is rejected."""
        with pytest.raises(ValidationError, match="Invalid operation"):
            EstimateCostInput(operation="resize")

    def test_default_values(self):
        """Test default model and number_of_images."""
        data = EstimateCostInput(operation="generate")
        assert data.model is None
        assert data.number_of_images == 1


class TestPriceSchedule:
    """List rates that change on a date apply from that date on."""

    @pytest.mark.parametrize(
        ("model", "operation", "today", "expected"),
        [
            ("gemini-3.6-flash", "analyze", date(2026, 12, 31), 0.002),
            ("gemini-3.6-flash", "analyze", date(2027, 1, 1), 0.004),
            ("gemini-3.8-flash", "analyze", date(2026, 12, 31), 0.004),
            ("gemini-3.8-flash", "analyze", date(2027, 1, 1), 0.008),
            ("gemini-4-hydrogen", "analyze", date(2027, 6, 1), 0.005),
            ("gemini-nano-banana-3", "generate", date(2027, 6, 1), 0.0336),
        ],
    )
    def test_unit_cost_follows_the_date(self, model, operation, today, expected):
        assert unit_cost(model, operation, today) == expected

    @pytest.mark.parametrize(
        ("model", "today", "expected"),
        [
            ("gemini-3.6-flash", date(2026, 12, 31), {"input": 0.75, "output": 3.75}),
            ("gemini-3.6-flash", date(2027, 1, 1), {"input": 1.5, "output": 7.5}),
            ("gemini-3.8-flash", date(2027, 1, 1), {"input": 1.5, "output": 7.5}),
            ("gemini-3.5-flash-lite", date(2027, 1, 1), {"input": 0.3, "output": 2.5}),
        ],
    )
    def test_token_rates_follow_the_date(self, model, today, expected):
        base = {"gemini-3.5-flash-lite": {"input": 0.3, "output": 2.5}}.get(
            model, {"input": 0.75, "output": 3.75}
        )
        assert token_rates(model, base, today) == expected

    @pytest.mark.parametrize(
        ("model", "today", "expected"),
        [
            (
                "gemini-3.6-flash",
                date(2026, 12, 31),
                "List rates rise to $1.50/$7.50 on 2027-01-01.",
            ),
            (
                "gemini-3.6-flash",
                date(2027, 1, 1),
                "List rates rose to $1.50/$7.50 on 2027-01-01.",
            ),
            ("gemini-4-hydrogen", date(2026, 12, 31), None),
        ],
    )
    def test_price_change_note(self, model, today, expected):
        base = {"input": 0.75, "output": 3.75}
        assert price_change_note(model, base, today) == expected

    def test_the_clock_is_read_when_no_date_is_given(self, monkeypatch):
        """The suite pins the day to 2026-12-17; patching it moves the price."""
        assert unit_cost("gemini-3.6-flash", "analyze") == 0.002
        monkeypatch.setattr(validation_module, "utc_today", lambda: date(2027, 1, 1))
        assert unit_cost("gemini-3.6-flash", "analyze") == 0.004


class TestAnalysisModelOverride:
    """Tests for the model override on analysis inputs."""

    @staticmethod
    def _build(input_cls, tmp_path, **extra):
        img = tmp_path / "img.png"
        write_image(img)
        if input_cls is OptimizePromptInput:
            return input_cls(prompt="a cat", **extra)
        if input_cls is CompareImagesInput:
            img2 = tmp_path / "img2.png"
            write_image(img2)
            return input_cls(image_paths=[str(img), str(img2)], **extra)
        return input_cls(image_path=str(img), **extra)

    @pytest.mark.parametrize(
        "input_cls",
        [
            AnalyzeImageInput,
            ExtractTextInput,
            DetectObjectsInput,
            CompareImagesInput,
            OptimizePromptInput,
        ],
    )
    def test_model_defaults_to_none(self, input_cls, tmp_path):
        """Test the analysis model override is optional."""
        data = self._build(input_cls, tmp_path)
        assert data.model is None

    @pytest.mark.parametrize(
        "input_cls",
        [
            AnalyzeImageInput,
            ExtractTextInput,
            DetectObjectsInput,
            CompareImagesInput,
            OptimizePromptInput,
        ],
    )
    @pytest.mark.parametrize("model_name", ANALYSIS_MODELS)
    def test_model_override_accepted(self, input_cls, model_name, tmp_path):
        """Test every analysis model is accepted as an override."""
        data = self._build(input_cls, tmp_path, model=model_name)
        assert data.model == model_name

    def test_model_field_documents_default(self):
        """Test the field description names the default analysis model."""
        description = AnalyzeImageInput.model_fields["model"].description
        assert DEFAULT_ANALYSIS_MODEL in description


class TestModelImageSizeCombos:
    """Tests for per-model image_size support."""

    def test_sdk_values_cover_every_size(self):
        """Every tool-facing size maps to an API value; 0.5K becomes 512px."""
        assert set(SDK_IMAGE_SIZE_VALUES) == set(IMAGE_SIZES)
        assert SDK_IMAGE_SIZE_VALUES["0.5K"] == "512px"
        assert SDK_IMAGE_SIZE_VALUES["1K"] == "1K"
        assert SDK_IMAGE_SIZE_VALUES["4K"] == "4K"

    def test_size_pixels(self):
        """Pixel widths per tier."""
        assert IMAGE_SIZE_PIXELS == {
            "0.5K": 512,
            "1K": 1024,
            "2K": 2048,
            "4K": 4096,
            "8K": 8192,
        }

    def test_model_sizes_use_known_models_and_sizes(self):
        """Every entry names a listed model and only valid sizes."""
        for model, sizes in MODEL_IMAGE_SIZES.items():
            assert model in IMAGE_MODELS
            assert sizes
            assert set(sizes) <= set(IMAGE_SIZES)
        assert MODEL_IMAGE_SIZES["gemini-3.1-flash-lite-image"] == ["1K"]
        assert "0.5K" in MODEL_IMAGE_SIZES["gemini-3.1-flash-image"]
        assert "0.5K" not in MODEL_IMAGE_SIZES["gemini-nano-banana-2.1"]
        assert "4K" in MODEL_IMAGE_SIZES["gemini-nano-banana-2.1"]
        assert "4K" in MODEL_IMAGE_SIZES["gemini-3-pro-image"]

    def test_supported_image_sizes_unknown_model(self):
        """Unknown models are not constrained."""
        assert supported_image_sizes("custom-model") is None
        assert supported_image_sizes("gemini-3-pro-image") == ["1K", "2K", "4K"]

    def test_check_model_image_size_skips_missing_values(self):
        """No model or no size means nothing to check."""
        check_model_image_size(None, "2K")
        check_model_image_size("gemini-3.1-flash-lite-image", None)
        check_model_image_size("custom-model", "4K")

    def test_lite_rejects_2k(self):
        """gemini-3.1-flash-lite-image is 1K only."""
        with pytest.raises(ValidationError, match="cannot output 2K") as exc_info:
            GenerateImageInput(
                prompt="test", model="gemini-3.1-flash-lite-image", image_size="2K"
            )
        assert "Supported sizes: 1K" in str(exc_info.value)

    def test_nano_banana_rejects_half_k(self):
        """gemini-nano-banana-2.1 has no 512px tier."""
        with pytest.raises(ValidationError, match=r"cannot output 0\.5K"):
            GenerateImageInput(
                prompt="test", model="gemini-nano-banana-2.1", image_size="0.5K"
            )

    def test_flash_image_accepts_half_k(self):
        """gemini-3.1-flash-image supports the 512px tier."""
        data = GenerateImageInput(
            prompt="test", model="gemini-3.1-flash-image", image_size="0.5k"
        )
        assert data.image_size == "0.5K"

    def test_check_is_case_normalised(self):
        """Lowercase sizes are normalised before the model check."""
        with pytest.raises(ValidationError, match="cannot output 4K"):
            GenerateImageInput(
                prompt="test", model="gemini-3.1-flash-lite-image", image_size="4k"
            )

    def test_unknown_model_accepts_any_size(self):
        """Unknown models defer to the API."""
        data = GenerateImageInput(prompt="test", model="custom-model", image_size="4K")
        assert data.image_size == "4K"

    def test_size_without_model_is_accepted(self):
        """No explicit model means no combination to validate."""
        data = GenerateImageInput(prompt="test", image_size="4K")
        assert data.model is None
        assert data.image_size == "4K"


class TestUpscaleImageInput:
    """Tests for UpscaleImageInput validation."""

    def test_defaults(self, tmp_path):
        img = tmp_path / "photo.png"
        write_image(img)

        data = UpscaleImageInput(image_path=str(img))

        assert data.upscale_factor == "x2"
        assert data.model is None
        assert data.output_filename is None
        assert data.output_format == "png"
        assert data.image_path == str(img.absolute())

    def test_factor_is_case_insensitive(self, tmp_path):
        img = tmp_path / "photo.png"
        write_image(img)

        data = UpscaleImageInput(image_path=str(img), upscale_factor="X4")

        assert data.upscale_factor == "x4"

    def test_invalid_factor_rejected(self, tmp_path):
        img = tmp_path / "photo.png"
        write_image(img)

        with pytest.raises(ValidationError, match="must be 'x2' or 'x4'"):
            UpscaleImageInput(image_path=str(img), upscale_factor="x3")

    def test_nonexistent_image_rejected(self):
        with pytest.raises(ValidationError, match="not found"):
            UpscaleImageInput(image_path="/nonexistent.png")

    def test_lite_model_rejected(self, tmp_path):
        img = tmp_path / "photo.png"
        write_image(img)

        with pytest.raises(ValidationError, match="outputs 1K only") as exc_info:
            UpscaleImageInput(image_path=str(img), model="gemini-3.1-flash-lite-image")
        assert DEFAULT_MODEL in str(exc_info.value)
        assert "gemini-3-pro-image" in str(exc_info.value)

    def test_legacy_1k_model_rejected(self, tmp_path):
        img = tmp_path / "photo.png"
        write_image(img)

        with pytest.raises(ValidationError, match="outputs 1K only"):
            UpscaleImageInput(image_path=str(img), model="gemini-2.5-flash-image")

    @pytest.mark.parametrize(
        "model",
        ["gemini-3-pro-image", "gemini-nano-banana-2.1", "gemini-3.1-flash-image"],
    )
    def test_high_resolution_models_accepted(self, tmp_path, model):
        img = tmp_path / "photo.png"
        write_image(img)

        data = UpscaleImageInput(image_path=str(img), model=model)

        assert data.model == model

    def test_blank_model_means_default(self, tmp_path):
        img = tmp_path / "photo.png"
        write_image(img)

        data = UpscaleImageInput(image_path=str(img), model="   ")

        assert data.model is None

    def test_unknown_model_passes_through(self, tmp_path):
        img = tmp_path / "photo.png"
        write_image(img)

        data = UpscaleImageInput(image_path=str(img), model=" custom-model ")

        assert data.model == "custom-model"

    def test_model_field_documents_default(self):
        description = UpscaleImageInput.model_fields["model"].description
        assert DEFAULT_MODEL in description

    def test_filename_path_traversal_rejected(self, tmp_path):
        img = tmp_path / "photo.png"
        write_image(img)

        with pytest.raises(ValidationError, match="cannot contain path separators"):
            UpscaleImageInput(image_path=str(img), output_filename="../evil.png")


class TestAdvancedEditInput:
    """Tests for AdvancedEditInput validation."""

    @staticmethod
    def _image(tmp_path, name="photo.png"):
        img = tmp_path / name
        write_image(img)
        return img

    def test_valid_without_mask(self, tmp_path):
        img = self._image(tmp_path)

        data = AdvancedEditInput(
            image_path=str(img), prompt="a beach", edit_mode="background_swap"
        )

        assert data.mask_path is None
        assert data.model is None
        assert data.edit_mode == "background_swap"
        assert data.output_format == "png"

    @pytest.mark.parametrize("mode", ADVANCED_EDIT_MODES)
    def test_every_mode_accepted(self, tmp_path, mode):
        img = self._image(tmp_path)

        data = AdvancedEditInput(image_path=str(img), prompt="edit", edit_mode=mode)

        assert data.edit_mode == mode

    def test_mode_is_case_insensitive(self, tmp_path):
        img = self._image(tmp_path)

        data = AdvancedEditInput(
            image_path=str(img), prompt="edit", edit_mode="OUTPAINT"
        )

        assert data.edit_mode == "outpaint"

    def test_invalid_mode_rejected(self, tmp_path):
        img = self._image(tmp_path)

        with pytest.raises(ValidationError, match="Invalid edit mode"):
            AdvancedEditInput(image_path=str(img), prompt="edit", edit_mode="erase")

    def test_mask_path_is_validated_like_an_image(self, tmp_path):
        img = self._image(tmp_path)
        mask = self._image(tmp_path, "mask.png")

        data = AdvancedEditInput(
            image_path=str(img),
            prompt="the object",
            edit_mode="inpaint_removal",
            mask_path=str(mask),
        )

        assert data.mask_path == str(mask.absolute())

    def test_missing_mask_rejected(self, tmp_path):
        img = self._image(tmp_path)

        with pytest.raises(ValidationError, match="Image not found"):
            AdvancedEditInput(
                image_path=str(img),
                prompt="the object",
                edit_mode="inpaint_removal",
                mask_path=str(tmp_path / "missing.png"),
            )

    def test_mask_with_invalid_extension_rejected(self, tmp_path):
        img = self._image(tmp_path)
        mask = self._image(tmp_path, "mask.txt")

        with pytest.raises(ValidationError, match="Invalid image format"):
            AdvancedEditInput(
                image_path=str(img),
                prompt="the object",
                edit_mode="inpaint_removal",
                mask_path=str(mask),
            )

    def test_mask_directory_rejected(self, tmp_path):
        img = self._image(tmp_path)
        folder = tmp_path / "mask.png"
        folder.mkdir()

        with pytest.raises(ValidationError, match="not a file"):
            AdvancedEditInput(
                image_path=str(img),
                prompt="the object",
                edit_mode="inpaint_removal",
                mask_path=str(folder),
            )

    @pytest.mark.parametrize("model", IMAGE_MODELS)
    def test_any_image_model_accepted(self, tmp_path, model):
        img = self._image(tmp_path)

        data = AdvancedEditInput(
            image_path=str(img), prompt="edit", edit_mode="style_transfer", model=model
        )

        assert data.model == model

    def test_blank_model_means_default(self, tmp_path):
        img = self._image(tmp_path)

        data = AdvancedEditInput(
            image_path=str(img), prompt="edit", edit_mode="style_transfer", model=""
        )

        assert data.model is None

    def test_model_field_documents_default(self):
        description = AdvancedEditInput.model_fields["model"].description
        assert DEFAULT_MODEL in description

    def test_empty_prompt_rejected(self, tmp_path):
        img = self._image(tmp_path)

        with pytest.raises(ValidationError, match="Prompt cannot be empty"):
            AdvancedEditInput(image_path=str(img), prompt="   ", edit_mode="outpaint")

    def test_nonexistent_image_rejected(self):
        with pytest.raises(ValidationError, match="not found"):
            AdvancedEditInput(
                image_path="/nonexistent.png", prompt="edit", edit_mode="outpaint"
            )


class TestSupportedAspectRatios:
    """Per-model panoramic ratio support."""

    def test_panoramic_tables_name_known_values(self):
        assert PANORAMIC_MODELS <= set(IMAGE_MODELS)
        assert set(PANORAMIC_RATIOS) <= set(ASPECT_RATIOS)

    @pytest.mark.parametrize("model", sorted(PANORAMIC_MODELS))
    def test_panoramic_models_get_every_ratio(self, model):
        assert supported_aspect_ratios(model) == ASPECT_RATIOS

    @pytest.mark.parametrize(
        "model",
        ["gemini-3-pro-image", "gemini-3.1-flash-lite-image", "gemini-2.5-flash-image"],
    )
    def test_other_known_models_exclude_panoramic(self, model):
        ratios = supported_aspect_ratios(model)
        assert not set(ratios) & set(PANORAMIC_RATIOS)
        assert "21:9" in ratios
        assert "9:16" in ratios

    def test_unknown_or_missing_model_gets_every_ratio(self):
        assert supported_aspect_ratios("custom-model") == ASPECT_RATIOS
        assert supported_aspect_ratios(None) == ASPECT_RATIOS


class TestGemini4AnalysisAndThinkingValidation:
    """Validation for Gemini 4 analysis models, aliases, and thinking_level."""

    def _image(self, tmp_path: Path, name: str = "img.png") -> Path:
        p = tmp_path / name
        write_image(p)
        return p

    def test_gemini_4_models_present_in_analysis_models(self):
        expected = {
            "gemini-3.5-flash-lite",
            "gemini-3.6-flash",
            "gemini-3.8-flash",
            "gemini-4-hydrogen",
            "gemini-4-neon",
            "gemini-4-carbon",
        }
        assert expected <= set(ANALYSIS_MODELS)
        assert DEPRECATED_ANALYSIS_ALIASES["gemini-4-argon"] == "gemini-4-carbon"

    @pytest.mark.parametrize("model", ANALYSIS_MODELS)
    def test_all_analysis_models_accepted(self, tmp_path, model):
        img = self._image(tmp_path)
        data = AnalyzeImageInput(image_path=str(img), model=model)
        assert data.model == model

    @pytest.mark.parametrize("image_model", IMAGE_MODELS)
    def test_image_model_rejected_on_analysis_tools(self, tmp_path, image_model):
        img = self._image(tmp_path)
        img2 = self._image(tmp_path, "img2.png")
        with pytest.raises(ValidationError, match="image generation model"):
            AnalyzeImageInput(image_path=str(img), model=image_model)
        with pytest.raises(ValidationError, match="image generation model"):
            ExtractTextInput(image_path=str(img), model=image_model)
        with pytest.raises(ValidationError, match="image generation model"):
            DetectObjectsInput(image_path=str(img), model=image_model)
        with pytest.raises(ValidationError, match="image generation model"):
            CompareImagesInput(image_paths=[str(img), str(img2)], model=image_model)
        with pytest.raises(ValidationError, match="image generation model"):
            OptimizePromptInput(prompt="sunset", model=image_model)

    @pytest.mark.parametrize("alias", sorted(DEPRECATED_ANALYSIS_ALIASES))
    def test_deprecated_analysis_aliases_accepted_and_mapped(self, tmp_path, alias):
        img = self._image(tmp_path)
        target = DEPRECATED_ANALYSIS_ALIASES[alias]
        assert target in ANALYSIS_MODELS
        data = AnalyzeImageInput(image_path=str(img), model=alias)
        assert data.model == alias

    @pytest.mark.parametrize("level", ["low", "medium", "high", "xhigh"])
    def test_hydrogen_and_neon_support_low_to_xhigh_and_reject_minimal(
        self, tmp_path, level
    ):
        img = self._image(tmp_path)
        for model in ("gemini-4-hydrogen", "gemini-4-neon"):
            data = AnalyzeImageInput(
                image_path=str(img), model=model, thinking_level=level
            )
            assert data.thinking_level == level
            with pytest.raises(ValidationError, match="does not support"):
                AnalyzeImageInput(
                    image_path=str(img), model=model, thinking_level="minimal"
                )

    @pytest.mark.parametrize("model", ["gemini-4-argon", "gemini-4-carbon"])
    def test_argon_and_carbon_reject_minimal_and_xhigh(self, tmp_path, model):
        img = self._image(tmp_path)
        for valid in ("low", "medium", "high"):
            data = AnalyzeImageInput(
                image_path=str(img), model=model, thinking_level=valid
            )
            assert data.thinking_level == valid
        for invalid in ("minimal", "xhigh"):
            with pytest.raises(ValidationError, match="does not support"):
                AnalyzeImageInput(
                    image_path=str(img), model=model, thinking_level=invalid
                )

    def test_default_model_rejects_xhigh_thinking_level(self, tmp_path):
        img = self._image(tmp_path)
        with pytest.raises(ValidationError, match="does not support"):
            AnalyzeImageInput(image_path=str(img), thinking_level="xhigh")

    def test_unknown_thinking_level_rejected(self, tmp_path):
        img = self._image(tmp_path)
        with pytest.raises(ValidationError, match="Invalid thinking_level"):
            AnalyzeImageInput(image_path=str(img), thinking_level="ultra")

    def test_check_model_thinking_level_with_deprecated_alias(self):
        # gemini-3.1-pro-preview resolves to gemini-4-neon (no minimal)
        check_model_thinking_level("gemini-3.1-pro-preview", "xhigh")
        with pytest.raises(ValueError, match="gemini-4-neon"):
            check_model_thinking_level("gemini-3.1-pro-preview", "minimal")

    def test_model_thinking_levels_table_covers_analysis_models(self):
        for model in ANALYSIS_MODELS:
            assert model in MODEL_THINKING_LEVELS
            assert set(MODEL_THINKING_LEVELS[model]) <= set(THINKING_LEVELS)


class TestNanoBanana21CapabilitiesValidation:
    """Validation for Nano Banana 2.1 thinking_level, grounding, and reference_video."""

    def test_thinking_level_on_nano_banana_21(self):
        for level in ("minimal", "medium", "high"):
            data = GenerateImageInput(prompt="sunset", thinking_level=level)
            assert data.thinking_level == level
        with pytest.raises(ValidationError, match="does not support"):
            GenerateImageInput(prompt="sunset", thinking_level="low")
        with pytest.raises(ValidationError, match="does not support"):
            GenerateImageInput(prompt="sunset", thinking_level="xhigh")

    def test_thinking_level_rejected_on_pro_and_lite(self):
        with pytest.raises(ValidationError, match="does not support thinking_level"):
            GenerateImageInput(
                prompt="sunset", model="gemini-3-pro-image", thinking_level="high"
            )
        with pytest.raises(ValidationError, match="does not support thinking_level"):
            GenerateImageInput(
                prompt="sunset", quality="fast", thinking_level="minimal"
            )

    def test_thinking_level_and_budget_mutually_exclusive(self):
        with pytest.raises(ValidationError, match="mutually exclusive"):
            GenerateImageInput(
                prompt="sunset", thinking_level="high", thinking_budget=4096
            )

    def test_grounding_validation_per_image_model(self):
        assert (
            GenerateImageInput(prompt="sunset", grounding="web_and_image").grounding
            == "web_and_image"
        )
        assert (
            GenerateImageInput(
                prompt="sunset", model="gemini-3-pro-image", grounding="web"
            ).grounding
            == "web"
        )
        with pytest.raises(ValidationError, match="does not support"):
            GenerateImageInput(
                prompt="sunset",
                model="gemini-3-pro-image",
                grounding="web_and_image",
            )
        with pytest.raises(ValidationError, match="does not support search grounding"):
            GenerateImageInput(prompt="sunset", quality="fast", grounding="web")
        with pytest.raises(ValidationError, match="Invalid grounding mode"):
            GenerateImageInput(prompt="sunset", grounding="maps")

    def test_reference_video_local_and_youtube(self, tmp_path):
        vid = tmp_path / "clip.mp4"
        vid.write_bytes(b"\x00\x00\x00\x18ftypmp42")
        local_data = GenerateImageInput(prompt="frame style", reference_video=str(vid))
        assert local_data.reference_video == str(vid)

        yt_url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        yt_data = GenerateImageInput(prompt="frame style", reference_video=yt_url)
        assert yt_data.reference_video == yt_url

        with pytest.raises(ValidationError, match="YouTube https URLs"):
            GenerateImageInput(
                prompt="frame style", reference_video="https://example.com/clip.mp4"
            )
        with pytest.raises(ValidationError, match="does not support reference_video"):
            GenerateImageInput(
                prompt="frame style",
                model="gemini-3-pro-image",
                reference_video=yt_url,
            )

    def test_edit_image_accepts_new_capabilities(self, tmp_path):
        img = tmp_path / "src.png"
        write_image(img)
        data = EditImageInput(
            prompt="match lighting",
            input_image_path=str(img),
            thinking_level="medium",
            grounding="web_and_image",
            reference_video="https://youtu.be/dQw4w9WgXcQ",
        )
        assert data.thinking_level == "medium"
        assert data.grounding == "web_and_image"


class TestEvaluateImageInputValidation:
    """Validation for EvaluateImageInput (gemini-decision-1)."""

    def _img(self, tmp_path: Path, name: str = "a.png") -> str:
        p = tmp_path / name
        write_image(p)
        return str(p)

    def test_valid_noul_choice_and_score_questions(self, tmp_path):
        img = self._img(tmp_path)
        data = EvaluateImageInput(
            image_paths=[img],
            context="Brand hero banner brief",
            questions={
                "has_logo": {
                    "type": "noul",
                    "instructions": "Is the PixelForge anvil logo clearly visible?",
                    "criteria": {
                        "true_description": "Logo is present and legible",
                        "false_description": "Logo is missing or obscured",
                    },
                },
                "best_crop": {
                    "type": "choice",
                    "instructions": "Which framing dominates the composition?",
                    "criteria": {
                        "centered": "Subject centered in frame",
                        "rule_of_thirds": "Subject aligned to rule of thirds",
                    },
                },
                "sharpness": {
                    "type": "score",
                    "instructions": "Rate overall crispness of rendered text",
                    "criteria": ["Blurry", "Acceptable", "Crisp"],
                },
            },
        )
        assert len(data.questions) == 3
        assert data.model is None
        assert DEFAULT_DECISION_MODEL == "gemini-decision-1"

    def test_invalid_question_types_and_criteria_rejected(self, tmp_path):
        img = self._img(tmp_path)
        with pytest.raises(ValidationError, match="invalid type"):
            EvaluateImageInput(
                image_paths=[img],
                questions={"q1": {"type": "freeform", "instructions": "Describe"}},
            )
        with pytest.raises(ValidationError, match="2 to 255 option_id"):
            EvaluateImageInput(
                image_paths=[img],
                questions={
                    "q1": {
                        "type": "choice",
                        "instructions": "Pick one",
                        "criteria": {"only_one": "Single option"},
                    }
                },
            )
        with pytest.raises(ValidationError, match="2 to 255 rubric"):
            EvaluateImageInput(
                image_paths=[img],
                questions={
                    "q1": {
                        "type": "score",
                        "instructions": "Score",
                        "criteria": ["OnlyOneLevel"],
                    }
                },
            )
        with pytest.raises(ValidationError, match="Invalid decision model"):
            EvaluateImageInput(
                image_paths=[img],
                model="gemini-4-hydrogen",
                questions={"q1": {"type": "noul", "instructions": "Yes or no?"}},
            )

    def test_evaluate_cost_operation_accepted(self):
        data = EstimateCostInput(operation="evaluate", model="gemini-decision-1")
        assert data.operation == "evaluate"


class TestOmniVideoValidation:
    """Validation for GenerateVideoInput and EditVideoInput."""

    def test_generate_video_defaults_and_resolutions(self):
        data = GenerateVideoInput(prompt="Waves crashing at dusk", resolution="4k")
        assert data.aspect_ratio == "16:9"
        assert data.resolution == "4K"
        assert data.duration_seconds == 5

        named = GenerateVideoInput(prompt="Waves", output_filename="ocean-clip")
        assert named.output_filename == "ocean-clip.mp4"

    def test_frame_and_reference_exclusivity(self, tmp_path):
        f1 = tmp_path / "f1.png"
        f2 = tmp_path / "f2.png"
        write_image(f1)
        write_image(f2)

        with pytest.raises(ValidationError, match="requires 'first_frame_image'"):
            GenerateVideoInput(prompt="morph", last_frame_image=str(f2))

        with pytest.raises(ValidationError, match="cannot be combined"):
            GenerateVideoInput(
                prompt="morph",
                first_frame_image=str(f1),
                reference_images=[str(f2)],
            )

        with pytest.raises(ValidationError, match="Maximum 6 reference images"):
            GenerateVideoInput(prompt="cast", reference_images=[str(f1)] * 7)

    def test_edit_video_tasks_and_gcs_uri(self, tmp_path):
        clip = tmp_path / "source.mp4"
        clip.write_bytes(b"\x00\x00\x00\x18ftypmp42")
        data = EditVideoInput(
            video_path=str(clip),
            prompt="Continue camera pan across the skyline",
            task="extend",
            duration_seconds=8,
            gcs_uri="gs://my-bucket/outputs/clip.mp4",
        )
        assert data.task == "extend"
        assert data.duration_seconds == 8

        with pytest.raises(ValidationError, match="Invalid video task"):
            EditVideoInput(video_path=str(clip), prompt="x", task="trim")

        with pytest.raises(ValidationError, match="task='extend'"):
            EditVideoInput(
                video_path=str(clip),
                prompt="x",
                task="edit",
                duration_seconds=5,
            )

        with pytest.raises(ValidationError, match="gs://"):
            EditVideoInput(
                video_path=str(clip),
                prompt="x",
                gcs_uri="https://storage.googleapis.com/bucket/clip.mp4",
            )

    def test_video_models_and_retirements(self):
        assert VIDEO_MODELS == ["gemini-omni-1.2-flash"]
        assert DEPRECATED_VIDEO_ALIASES["gemini-omni-1.1-flash"] == (
            "gemini-omni-1.2-flash"
        )
        assert "veo-3.1-generate-preview" in RETIRED_VIDEO_MODELS
        assert EstimateCostInput(operation="video").operation == "video"


class TestSafetySetting:
    """safety_setting accepts the three presets and rejects anything else."""

    def test_presets_match_api_client(self):
        assert SAFETY_SETTINGS == [f"preset:{name}" for name in SAFETY_PRESETS]

    @pytest.mark.parametrize("value", SAFETY_SETTINGS)
    def test_every_preset_accepted(self, value):
        assert GenerateImageInput(prompt="x", safety_setting=value).safety_setting == (
            value
        )

    def test_case_is_normalised(self):
        data = GenerateImageInput(prompt="x", safety_setting=" Preset:Relaxed ")
        assert data.safety_setting == "preset:relaxed"

    @pytest.mark.parametrize("value", ["strict", "preset:off", "block_none", ""])
    def test_unknown_rejected(self, value):
        with pytest.raises(ValidationError, match="Invalid safety setting"):
            GenerateImageInput(prompt="x", safety_setting=value)


class TestTransformImageInput:
    """Closed sets and bounds on transform_image."""

    @pytest.fixture
    def image(self, tmp_path):
        img = tmp_path / "in.png"
        write_image(img)
        return str(img)

    def test_defaults(self, image):
        data = TransformImageInput(image_path=image, operation="blur")
        assert data.position == "bottom-right"
        assert data.opacity == 0.5
        assert data.direction is None

    @pytest.mark.parametrize("direction", FLIP_DIRECTIONS)
    def test_flip_directions(self, image, direction):
        data = TransformImageInput(
            image_path=image, operation="flip", direction=direction.upper()
        )
        assert data.direction == direction

    def test_unknown_direction_rejected(self, image):
        with pytest.raises(ValidationError, match="Invalid flip direction"):
            TransformImageInput(image_path=image, operation="flip", direction="up")

    def test_unknown_direction_rejected_for_uppercase_flip(self, image):
        with pytest.raises(ValidationError, match="Invalid flip direction"):
            TransformImageInput(image_path=image, operation="FLIP", direction="up")

    @pytest.mark.parametrize("operation", ["blur", "grayscale", "rotate"])
    def test_stray_direction_ignored_outside_flip(self, image, operation):
        """Only flip reads direction, so other operations accept any value."""
        data = TransformImageInput(
            image_path=image, operation=operation, direction="Diagonal"
        )
        assert data.direction == "diagonal"

    @pytest.fixture
    def large_png(self, tmp_path):
        """A real PNG with trailing bytes: 120 MB, the size of an 8K render."""
        png = write_image(tmp_path / "8k.png")
        with png.open("r+b") as f:
            f.truncate(120 * 1024 * 1024)
        return png

    def test_local_cap_covers_an_8k_rgba_render(self):
        side = IMAGE_SIZE_PIXELS["8K"]
        assert validation_module.MAX_LOCAL_INPUT_IMAGE_BYTES > side * side * 4

    def test_accepts_an_8k_sized_png(self, large_png):
        """transform_image only works locally, so the 100 MB request limit
        that caps the other tools does not apply to it."""
        data = TransformImageInput(
            image_path=str(large_png), operation="resize", width=4096
        )
        assert data.image_path == str(large_png.resolve())

    def test_other_tools_refuse_it_and_point_to_transform_image(self, large_png):
        with pytest.raises(
            ValidationError, match=r"larger than 70 MB.*shrink it with transform_image"
        ):
            AnalyzeImageInput(image_path=str(large_png))

    def test_still_has_a_cap(self, large_png, monkeypatch):
        monkeypatch.setattr(
            validation_module, "MAX_LOCAL_INPUT_IMAGE_BYTES", 100 * 1024 * 1024
        )
        with pytest.raises(ValidationError, match=r"larger than 100 MB"):
            TransformImageInput(image_path=str(large_png), operation="blur")

    @pytest.mark.parametrize("position", WATERMARK_POSITIONS)
    def test_watermark_positions(self, image, position):
        data = TransformImageInput(
            image_path=image, operation="watermark", text="x", position=position
        )
        assert data.position == position

    def test_unknown_position_rejected(self, image):
        with pytest.raises(ValidationError, match="Invalid watermark position"):
            TransformImageInput(
                image_path=image, operation="watermark", text="x", position="middle"
            )

    @pytest.mark.parametrize("opacity", [-0.1, 1.5])
    def test_opacity_out_of_range_rejected(self, image, opacity):
        with pytest.raises(ValidationError):
            TransformImageInput(
                image_path=image, operation="watermark", text="x", opacity=opacity
            )

    @pytest.mark.parametrize("field", ["radius", "factor"])
    def test_negative_radius_and_factor_rejected(self, image, field):
        with pytest.raises(ValidationError):
            TransformImageInput(image_path=image, operation="blur", **{field: -1.0})


class TestNanoBanana3Validation:
    """Validation rules for Nano Banana 3 options and native tools."""

    def test_generate_image_8k_only_on_nb3(self):
        data = GenerateImageInput(prompt="cat", image_size="8k")
        assert data.image_size == "8K"
        with pytest.raises(ValidationError, match="cannot output 8K"):
            GenerateImageInput(
                prompt="cat", model="gemini-nano-banana-2.1", image_size="8K"
            )

    def test_custom_dimensions_rules(self):
        data = GenerateImageInput(prompt="banner", custom_dimensions="1200X630")
        assert data.custom_dimensions == "1200x630"

        with pytest.raises(ValidationError, match="mutually exclusive"):
            GenerateImageInput(
                prompt="banner", image_size="2K", custom_dimensions="1200x630"
            )
        with pytest.raises(ValidationError, match="cannot be combined"):
            GenerateImageInput(
                prompt="banner", aspect_ratio="16:9", custom_dimensions="1200x630"
            )
        with pytest.raises(ValidationError, match="does not support custom_dimensions"):
            GenerateImageInput(
                prompt="banner",
                model="gemini-nano-banana-2.1",
                custom_dimensions="1200x630",
            )
        with pytest.raises(ValidationError, match="512x512"):
            GenerateImageInput(prompt="tiny", custom_dimensions="256x256")
        with pytest.raises(ValidationError, match="2048x2048"):
            GenerateImageInput(prompt="huge", custom_dimensions="4096x4096")
        with pytest.raises(ValidationError, match="1:8 and 8:1"):
            GenerateImageInput(prompt="thin", custom_dimensions="2500x200")

    def test_background_transparency_rules(self, tmp_path):
        img = tmp_path / "in.png"
        write_image(img)

        data = GenerateImageInput(prompt="icon", background="TRANSPARENT")
        assert data.background == "transparent"
        with pytest.raises(
            ValidationError, match="incompatible with output_format='jpeg'"
        ):
            GenerateImageInput(
                prompt="icon", background="transparent", output_format="jpeg"
            )
        with pytest.raises(ValidationError, match="does not support background"):
            GenerateImageInput(
                prompt="icon",
                model="gemini-nano-banana-2.1",
                background="transparent",
            )

        edit_ok = EditImageInput(
            prompt="recolor", input_image_path=str(img), background="transparent"
        )
        assert edit_ok.background == "transparent"

        # remove_background defaults to transparent=True
        rm_ok = RemoveBackgroundInput(image_path=str(img))
        assert rm_ok.transparent is True
        with pytest.raises(
            ValidationError, match="incompatible with output_format='jpeg'"
        ):
            RemoveBackgroundInput(image_path=str(img), output_format="jpeg")
        rm_white = RemoveBackgroundInput(
            image_path=str(img), output_format="jpeg", transparent=False
        )
        assert rm_white.transparent is False

    def test_upscale_target_size_and_background(self, tmp_path):
        img = tmp_path / "in.png"
        write_image(img)
        data = UpscaleImageInput(
            image_path=str(img), target_size="8k", background="transparent"
        )
        assert data.target_size == "8K"
        assert data.background == "transparent"
        with pytest.raises(ValidationError, match="cannot output 8K"):
            UpscaleImageInput(
                image_path=str(img), model="gemini-nano-banana-2.1", target_size="8K"
            )

    def test_hard_mask_validation(self, tmp_path):
        base = tmp_path / "base.png"
        mask = tmp_path / "mask.png"
        Image.new("RGB", (600, 600), (100, 120, 140)).save(base, "PNG")
        mask_img = Image.new("L", (600, 600), 0)
        mask_img.putpixel((10, 10), 255)
        mask_img.save(mask, "PNG")

        ok_data = AdvancedEditInput(
            image_path=str(base),
            prompt="swap mug",
            edit_mode="inpaint_insertion",
            mask_path=str(mask),
            mask_mode="hard",
        )
        assert ok_data.mask_mode == "hard"
        validate_hard_mask_pair(str(base), str(mask))

        # JPEG mask rejected at header check inside AdvancedEditInput
        jpg_mask = tmp_path / "mask.jpg"
        mask_img.convert("RGB").save(jpg_mask, "JPEG")
        with pytest.raises(ValidationError, match="lossless PNG mask"):
            AdvancedEditInput(
                image_path=str(base),
                prompt="swap",
                edit_mode="inpaint_insertion",
                mask_path=str(jpg_mask),
                mask_mode="hard",
            )

        # All-black mask rejected by off-loop pixel check
        black_mask = tmp_path / "black.png"
        Image.new("L", (600, 600), 0).save(black_mask, "PNG")
        with pytest.raises(ValueError, match="editable white pixels"):
            validate_hard_mask_pair(str(base), str(black_mask))

        # Transparent base image rejected by off-loop pixel check (RGBA and P+tRNS)
        rgba_base = tmp_path / "rgba.png"
        Image.new("RGBA", (600, 600), (100, 100, 100, 0)).save(rgba_base, "PNG")
        with pytest.raises(ValueError, match="opaque base image"):
            validate_hard_mask_pair(str(rgba_base), str(mask))

        palette_base = tmp_path / "palette_trns.png"
        p_img = Image.new("P", (600, 600), 0)
        p_img.putpalette([255, 0, 0] * 256)
        p_img.save(palette_base, "PNG", transparency=0)
        with pytest.raises(ValueError, match="opaque base image"):
            validate_hard_mask_pair(str(palette_base), str(mask))

        # Mismatched dimensions rejected
        small_mask = tmp_path / "small.png"
        m2 = Image.new("L", (512, 512), 255)
        m2.save(small_mask, "PNG")
        with pytest.raises(ValueError, match="must match"):
            validate_hard_mask_pair(str(base), str(small_mask))

        # Unreadable file raises ValueError (never raw OSError)
        with pytest.raises(ValueError, match="Cannot read mask image"):
            validate_hard_mask_pair(str(base), str(tmp_path / "missing.png"))

    def test_generate_svg_input(self, tmp_path):
        img = tmp_path / "poster.png"
        write_image(img)
        data = GenerateSvgInput(
            prompt="Jazz poster",
            input_image_path=str(img),
            output_filename="jazz_poster",
        )
        assert data.output_filename == "jazz_poster.svg"
        assert data.image_size == "2K"

        with pytest.raises(ValidationError, match="1K, 2K"):
            GenerateSvgInput(prompt="poster", image_size="4K")
        with pytest.raises(ValidationError, match="layered SVG"):
            GenerateSvgInput(prompt="poster", model="gemini-nano-banana-2.1")
        with pytest.raises(ValidationError, match="cannot be combined"):
            GenerateSvgInput(
                prompt="poster", aspect_ratio="3:4", custom_dimensions="1200x630"
            )

    def test_decompose_layers_and_segment_objects_inputs(self, tmp_path):
        img = tmp_path / "scene.png"
        markup = tmp_path / "marked.png"
        write_image(img)
        write_image(markup)

        dec = DecomposeLayersInput(
            image_path=str(img),
            layers=["torii gate", "cat", "title text"],
            output_prefix="kyoto",
        )
        assert dec.thinking_level == "high"
        assert dec.output_prefix == "kyoto"
        with pytest.raises(ValidationError, match="at least 2"):
            DecomposeLayersInput(image_path=str(img), layers=["only one"])
        with pytest.raises(ValidationError, match="layer decomposition"):
            DecomposeLayersInput(
                image_path=str(img),
                layers=["a", "b"],
                model="gemini-nano-banana-2.1",
            )

        seg = SegmentObjectsInput(
            image_path=str(img),
            objects=["red espresso machine"],
            markup_image_path=str(markup),
            placement="centered",
        )
        assert seg.placement == "centered"
        with pytest.raises(ValidationError, match="At least 1"):
            SegmentObjectsInput(image_path=str(img), objects=[])
        with pytest.raises(ValidationError, match="transparent object segmentation"):
            SegmentObjectsInput(
                image_path=str(img),
                objects=["mug"],
                model="gemini-nano-banana-2.1",
            )


class TestConfiguredDefaultImageModel:
    """A call without ``model`` is judged against imagen.default_model.

    generate_image, edit_image and remove_background send to the configured
    model, so a server that keeps an older default must not accept options
    only Nano Banana 3 can render.
    """

    OLDER = "gemini-nano-banana-2.1"

    @pytest.fixture(autouse=True)
    def older_default(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        config = Config(
            imagen=ImagenConfig(default_model=self.OLDER),
            storage=StorageConfig(output_dir=tmp_path / "out"),
        )
        monkeypatch.setattr(config_module, "_config", config)

    @pytest.mark.parametrize(
        "fields, message",
        [
            ({"image_size": "8K"}, "gemini-nano-banana-2.1 cannot output 8K"),
            (
                {"custom_dimensions": "1200x630"},
                "gemini-nano-banana-2.1 does not support custom_dimensions",
            ),
            (
                {"background": "transparent"},
                "gemini-nano-banana-2.1 does not support background='transparent'",
            ),
        ],
    )
    def test_generate_image_rejects_options_the_configured_model_lacks(
        self, fields, message
    ):
        with pytest.raises(ValidationError, match=message):
            GenerateImageInput(prompt="cat", **fields)

    @pytest.mark.parametrize(
        "fields, message",
        [
            ({"image_size": "8K"}, "gemini-nano-banana-2.1 cannot output 8K"),
            (
                {"background": "transparent"},
                "gemini-nano-banana-2.1 does not support background='transparent'",
            ),
        ],
    )
    def test_edit_image_rejects_options_the_configured_model_lacks(
        self, tmp_path, fields, message
    ):
        img = write_image(tmp_path / "in.png")
        with pytest.raises(ValidationError, match=message):
            EditImageInput(prompt="recolor", input_image_path=str(img), **fields)

    def test_remove_background_needs_transparent_false_on_the_configured_model(
        self, tmp_path
    ):
        img = write_image(tmp_path / "in.png")
        with pytest.raises(
            ValidationError,
            match="gemini-nano-banana-2.1 does not support background='transparent'",
        ):
            RemoveBackgroundInput(image_path=str(img))
        flat = RemoveBackgroundInput(image_path=str(img), transparent=False)
        assert flat.transparent is False

    def test_an_explicit_model_overrides_the_configured_default(self, tmp_path):
        img = write_image(tmp_path / "in.png")
        nb3 = "gemini-nano-banana-3"
        assert GenerateImageInput(prompt="cat", model=nb3, image_size="8K")
        assert EditImageInput(
            prompt="recolor", input_image_path=str(img), model=nb3, image_size="8K"
        )
        assert RemoveBackgroundInput(image_path=str(img), model=nb3).transparent


# ---------------------------------------------------------------------------
# Input file checks: location, allowlist, size and content
# ---------------------------------------------------------------------------


@pytest.fixture
def allow_only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Install a config whose input allowlist is the given directories."""

    def _install(*dirs: Path) -> Config:
        config = Config(
            storage=StorageConfig(
                output_dir=tmp_path / "out", allowed_input_dirs=list(dirs)
            )
        )
        monkeypatch.setattr(config_module, "_config", config)
        return config

    return _install


class TestInputFileChecks:
    """Image and video inputs are resolved, size-capped and content-checked."""

    def test_missing_file_is_a_value_error(self, tmp_path):
        with pytest.raises(ValueError, match="Image not found"):
            _validate_image_path(str(tmp_path / "missing.png"))

    def test_missing_file_is_a_validation_error(self, tmp_path):
        with pytest.raises(ValidationError, match="Image not found"):
            AnalyzeImageInput(image_path=str(tmp_path / "missing.png"))

    def test_symlink_loop_is_a_value_error(self, tmp_path):
        loop = tmp_path / "loop.png"
        loop.symlink_to(loop)
        with pytest.raises(ValueError, match="not found"):
            _validate_image_path(str(loop))

    def test_text_named_png_is_rejected(self, tmp_path):
        fake = tmp_path / "fake.png"
        fake.write_text("not an image")
        with pytest.raises(ValidationError, match="Not a readable PNG, JPEG or WEBP"):
            AnalyzeImageInput(image_path=str(fake))

    def test_empty_png_is_rejected(self, tmp_path):
        empty = tmp_path / "empty.png"
        empty.touch()
        with pytest.raises(ValueError, match="Not a readable PNG, JPEG or WEBP"):
            _validate_image_path(str(empty))

    def test_gif_renamed_to_png_is_rejected(self, tmp_path):
        gif = write_image(tmp_path / "anim.png", fmt="GIF")
        with pytest.raises(ValidationError, match="is a GIF image"):
            AnalyzeImageInput(image_path=str(gif))

    @pytest.mark.parametrize(
        "name, fmt", [("a.png", "PNG"), ("a.jpg", "JPEG"), ("a.webp", "WEBP")]
    )
    def test_real_images_are_accepted(self, tmp_path, name, fmt):
        image = write_image(tmp_path / name, fmt=fmt)
        assert _validate_image_path(str(image)) == str(image.resolve())

    def test_camera_jpeg_with_mpf_segment_is_accepted(self, tmp_path):
        # Pillow reports a JPEG carrying an MPF segment (common in phone
        # and camera photos) as MPO; it is still a JPEG.
        photo = tmp_path / "camera.jpg"
        frames = [Image.new("RGB", (8, 8), c) for c in ("red", "blue")]
        frames[0].save(photo, format="MPO", save_all=True, append_images=frames[1:])
        with Image.open(photo) as img:
            assert img.format == "MPO"
        assert _validate_image_path(str(photo)) == str(photo.resolve())

    def test_image_cap_covers_server_4k_png_output(self):
        # A photographic 4096 x 4096 RGB PNG barely compresses; its raw
        # pixel data is the worst case the server itself writes.
        side = IMAGE_SIZE_PIXELS["4K"]
        assert validation_module.MAX_INPUT_IMAGE_BYTES > side * side * 3

    def test_large_png_above_old_20mb_cap_is_accepted(self, tmp_path):
        image = write_image(tmp_path / "big4k.png")
        with image.open("r+b") as f:
            f.truncate(30 * 1024 * 1024)  # trailing bytes after IEND
        assert _validate_image_path(str(image)) == str(image.resolve())

    def test_oversized_image_is_rejected(self, tmp_path, monkeypatch):
        image = write_image(tmp_path / "big.png", size=64)
        monkeypatch.setattr(validation_module, "MAX_INPUT_IMAGE_BYTES", 10)
        with pytest.raises(ValidationError, match="larger than"):
            AnalyzeImageInput(image_path=str(image))

    def test_relative_image_path_comes_back_absolute(self, tmp_path, monkeypatch):
        write_image(tmp_path / "rel.png")
        monkeypatch.chdir(tmp_path)
        result = AnalyzeImageInput(image_path="rel.png")
        assert result.image_path == str((tmp_path / "rel.png").resolve())

    def test_allowlist_off_by_default(self, tmp_path, allow_only):
        allow_only()
        image = write_image(tmp_path / "anywhere.png")
        assert _validate_image_path(str(image)) == str(image.resolve())

    def test_image_inside_allowlist_is_accepted(self, tmp_path, allow_only):
        allowed = tmp_path / "allowed"
        allowed.mkdir()
        allow_only(allowed)
        image = write_image(allowed / "ok.png")
        assert _validate_image_path(str(image)) == str(image.resolve())

    def test_image_outside_allowlist_is_rejected(self, tmp_path, allow_only):
        allowed = tmp_path / "allowed"
        allowed.mkdir()
        allow_only(allowed)
        image = write_image(tmp_path / "outside.png")
        with pytest.raises(ValidationError, match="outside PIXELFORGE_ALLOWED"):
            AnalyzeImageInput(image_path=str(image))

    def test_output_dir_is_readable_with_allowlist(self, tmp_path, allow_only):
        allowed = tmp_path / "allowed"
        allowed.mkdir()
        config = allow_only(allowed)
        config.storage.output_dir.mkdir(parents=True, exist_ok=True)
        result = write_image(config.storage.output_dir / "gen.png")
        assert _validate_image_path(str(result)) == str(result.resolve())
        assert TransformImageInput(
            image_path=str(result), operation="grayscale"
        ).image_path == str(result.resolve())

    def test_symlink_out_of_allowlist_is_rejected(self, tmp_path, allow_only):
        allowed = tmp_path / "allowed"
        allowed.mkdir()
        allow_only(allowed)
        secret = write_image(tmp_path / "secret.png")
        link = allowed / "link.png"
        link.symlink_to(secret)
        with pytest.raises(ValueError, match="outside PIXELFORGE_ALLOWED"):
            _validate_image_path(str(link))

    def test_reference_images_honour_allowlist(self, tmp_path, allow_only):
        allowed = tmp_path / "allowed"
        allowed.mkdir()
        allow_only(allowed)
        outside = write_image(tmp_path / "ref.png")
        with pytest.raises(ValidationError, match="outside PIXELFORGE_ALLOWED"):
            GenerateImageInput(prompt="a cat", reference_images=[str(outside)])

    def test_relative_video_path_comes_back_absolute(self, tmp_path, monkeypatch):
        (tmp_path / "clip.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
        monkeypatch.chdir(tmp_path)
        data = EditVideoInput(video_path="clip.mp4", prompt="make it rain")
        assert data.video_path == str((tmp_path / "clip.mp4").resolve())
        assert Path(data.video_path).is_absolute()

    def test_relative_reference_video_comes_back_absolute(self, tmp_path, monkeypatch):
        (tmp_path / "ref.mov").write_bytes(b"\x00\x00\x00\x14ftypqt  ")
        monkeypatch.chdir(tmp_path)
        assert _validate_video_reference("ref.mov") == str(
            (tmp_path / "ref.mov").resolve()
        )

    def test_youtube_reference_is_unchanged(self):
        url = "https://youtu.be/abc123"
        assert _validate_video_reference(url) == url

    def test_video_outside_allowlist_is_rejected(self, tmp_path, allow_only):
        allowed = tmp_path / "allowed"
        allowed.mkdir()
        allow_only(allowed)
        clip = tmp_path / "clip.mp4"
        clip.write_bytes(b"\x00\x00\x00\x18ftypmp42")
        with pytest.raises(ValidationError, match="outside PIXELFORGE_ALLOWED"):
            EditVideoInput(video_path=str(clip), prompt="make it rain")

    def test_oversized_video_is_rejected(self, tmp_path, monkeypatch):
        clip = tmp_path / "clip.mp4"
        clip.write_bytes(b"\x00" * 64)
        monkeypatch.setattr(validation_module, "MAX_INPUT_VIDEO_BYTES", 10)
        with pytest.raises(ValueError, match="Video is larger than"):
            _validate_video_file_path(str(clip))

    def test_video_cap_leaves_room_for_base64(self):
        encoded = 4 * ((validation_module.MAX_INPUT_VIDEO_BYTES + 2) // 3)
        assert encoded < validation_module.MAX_INLINE_REQUEST_BYTES

    def test_edit_video_request_over_inline_limit_is_rejected(
        self, tmp_path, monkeypatch
    ):
        clip = tmp_path / "clip.mp4"
        clip.write_bytes(b"\x00" * 60)
        ref = write_image(tmp_path / "ref.png")
        monkeypatch.setattr(validation_module, "MAX_INLINE_REQUEST_BYTES", 100)
        with pytest.raises(ValidationError, match="too large to send together"):
            EditVideoInput(
                video_path=str(clip), prompt="make it rain", reference_images=[str(ref)]
            )

    def test_generate_video_frames_over_inline_limit_are_rejected(
        self, tmp_path, monkeypatch
    ):
        first = write_image(tmp_path / "first.png")
        monkeypatch.setattr(validation_module, "MAX_INLINE_REQUEST_BYTES", 10)
        with pytest.raises(ValidationError, match="too large to send together"):
            GenerateVideoInput(prompt="waves", first_frame_image=str(first))

    def test_evaluate_images_over_inline_limit_are_rejected(
        self, tmp_path, monkeypatch
    ):
        image = write_image(tmp_path / "a.png")
        monkeypatch.setattr(validation_module, "MAX_INLINE_REQUEST_BYTES", 10)
        with pytest.raises(ValidationError, match="too large to send together"):
            EvaluateImageInput(
                image_paths=[str(image)],
                questions={
                    "q": {
                        "type": "noul",
                        "instructions": "Is there a logo?",
                        "criteria": {
                            "true_description": "yes",
                            "false_description": "no",
                        },
                    }
                },
            )

    def test_missing_video_is_a_value_error(self, tmp_path):
        with pytest.raises(ValueError, match="Video file not found"):
            _validate_video_file_path(str(tmp_path / "missing.mp4"))


class TestOverwriteField:
    """Every model that takes output_filename also takes overwrite=False."""

    @pytest.mark.parametrize(
        "model",
        [
            GenerateImageInput,
            EditImageInput,
            RemoveBackgroundInput,
            TransformImageInput,
            UpscaleImageInput,
            AdvancedEditInput,
            GenerateVideoInput,
            EditVideoInput,
        ],
    )
    def test_overwrite_defaults_to_false(self, model):
        assert "output_filename" in model.model_fields
        assert model.model_fields["overwrite"].default is False
