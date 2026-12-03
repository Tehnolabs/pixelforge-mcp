"""Input validation for MCP tools."""

import re
from pathlib import Path
from typing import Annotated, Any, Dict, Iterable, List, Optional, TypedDict

from PIL import Image as PILImage
from pydantic import (
    AfterValidator,
    BaseModel,
    Field,
    field_validator,
    model_validator,
)

from pixelforge_mcp.config import ALLOWED_INPUT_DIRS_ENV, get_config

# Supported aspect ratios
ASPECT_RATIOS = [
    "1:1",
    "2:3",
    "3:2",
    "3:4",
    "4:3",
    "4:5",
    "5:4",
    "9:16",
    "16:9",
    "21:9",
    "1:4",
    "4:1",
    "1:8",
    "8:1",
]

# Ratios wider or taller than 21:9. Only some models honour them.
PANORAMIC_RATIOS = ["1:4", "4:1", "1:8", "8:1"]

# Models that honour the panoramic ratios (Gemini API docs, 2026-10). Other
# known models render a standard shape instead of failing.
PANORAMIC_MODELS = {"gemini-nano-banana-2.1", "gemini-3.1-flash-image"}

# Supported image sizes as exposed by the tools.
IMAGE_SIZES = ["0.5K", "1K", "2K", "4K"]

# Values the API expects for ImageConfig.image_size. Google documents the
# smallest tier as "512px"; "0.5K" is rejected by Vertex AI.
SDK_IMAGE_SIZE_VALUES: Dict[str, str] = {
    "0.5K": "512px",
    "1K": "1K",
    "2K": "2K",
    "4K": "4K",
}

# Longest output edge in pixels per size tier.
IMAGE_SIZE_PIXELS: Dict[str, int] = {
    "0.5K": 512,
    "1K": 1024,
    "2K": 2048,
    "4K": 4096,
}

# Sizes each model can output (Google model cards, 2026-10).
MODEL_IMAGE_SIZES: Dict[str, List[str]] = {
    "gemini-nano-banana-2.1": ["1K", "2K", "4K"],
    "gemini-3.1-flash-lite-image": ["1K"],
    "gemini-3.1-flash-image": ["0.5K", "1K", "2K", "4K"],
    "gemini-3-pro-image": ["1K", "2K", "4K"],
    "gemini-2.5-flash-image": ["1K"],
}


def supported_image_sizes(model: str) -> Optional[List[str]]:
    """Return the sizes a known model supports, or None for unknown models."""
    return MODEL_IMAGE_SIZES.get(model)


def check_model_image_size(model: Optional[str], image_size: Optional[str]) -> None:
    """Raise ValueError when a known model cannot output the requested size."""
    if not model or not image_size:
        return
    sizes = supported_image_sizes(model)
    if sizes is not None and image_size not in sizes:
        raise ValueError(
            f"{model} cannot output {image_size}. "
            f"Supported sizes: {', '.join(sizes)}"
        )


def supported_aspect_ratios(model: Optional[str]) -> List[str]:
    """Return the ratios a model honours; unknown models get the full list."""
    if model is None or model not in IMAGE_MODELS or model in PANORAMIC_MODELS:
        return list(ASPECT_RATIOS)
    return [ratio for ratio in ASPECT_RATIOS if ratio not in PANORAMIC_RATIOS]


# Supported output formats
OUTPUT_FORMATS = ["png", "jpeg", "webp"]

# Format to file extension mapping
FORMAT_EXTENSIONS = {
    "png": ".png",
    "jpeg": ".jpg",
    "webp": ".webp",
}

# Person generation values are accepted for compatibility but are not
# enforced by the Gemini API, which applies its own built-in restrictions.
PERSON_GENERATION_OPTIONS = ["allow", "adults_only", "block"]

# Safety presets accepted by generate_image. The api_client maps each
# preset name to a Gemini harm-block threshold.
SAFETY_SETTINGS = ["preset:strict", "preset:relaxed", "preset:none"]

# List and count limits shared by the input models and the tool schemas.
MAX_IMAGES_PER_CALL = 4
MAX_REFERENCE_IMAGES = 14
MAX_VIDEO_REFERENCE_IMAGES = 6
MAX_THINKING_BUDGET = 24576
MIN_COMPARE_IMAGES = 2
MAX_COMPARE_IMAGES = 10
MAX_EVALUATE_IMAGES = 10
MAX_DECISION_QUESTIONS = 100
MAX_BATCH_PROMPTS = 10
MAX_COST_ESTIMATE_IMAGES = 100
MAX_HISTORY_PAGE = 100
MAX_TEMPERATURE = 2.0
MIN_VIDEO_SECONDS = 3
MAX_VIDEO_SECONDS = 15
MAX_VIDEO_EXTEND_SECONDS = 10

# Prompt optimization style presets
PROMPT_STYLES = [
    "photorealistic",
    "illustration",
    "3d_render",
    "pixel_art",
    "watercolor",
    "oil_painting",
    "sketch",
    "anime",
    "cinematic",
    "product_photo",
    "architecture",
    "food",
    "fashion",
    "abstract",
]

# Stable Gemini image models (all served via generate_content)
IMAGE_MODELS: List[str] = [
    "gemini-nano-banana-2.1",
    "gemini-3.1-flash-lite-image",
    "gemini-3.1-flash-image",
    "gemini-3-pro-image",
    "gemini-2.5-flash-image",  # deprecated legacy
]

# Text models used by the analysis tools
ANALYSIS_MODELS: List[str] = [
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "gemini-4-argon",
    "gemini-4-carbon",
]

# Decision / structured visual QA models (Gemini Developer API v1beta).
DECISION_MODELS = [
    "gemini-decision-1",
]

DEFAULT_DECISION_MODEL = "gemini-decision-1"

DECISION_QUESTION_TYPES = ["noul", "choice", "score"]

# Video generation and editing models (Interactions API).
VIDEO_MODELS = [
    "gemini-omni-1.2-flash",
]

DEFAULT_VIDEO_MODEL = "gemini-omni-1.2-flash"

DEPRECATED_VIDEO_ALIASES: Dict[str, str] = {
    "gemini-omni-1.1-flash": "gemini-omni-1.2-flash",
}

RETIRED_VIDEO_MODELS: Dict[str, str] = {
    "veo-3.1-generate-preview": "gemini-omni-1.2-flash",
    "veo-3.1-fast-generate-preview": "gemini-omni-1.2-flash",
    "veo-3.1-lite-generate-preview": "gemini-omni-1.2-flash",
    "veo-3.0-generate-001": "gemini-omni-1.2-flash",
    "veo-3.0-fast-generate-001": "gemini-omni-1.2-flash",
    "veo-2.0-generate-001": "gemini-omni-1.2-flash",
    "gemini-omni-flash-preview": "gemini-omni-1.2-flash",
}

VIDEO_ASPECT_RATIOS = ["16:9", "9:16"]
VIDEO_RESOLUTIONS = ["360p", "720p", "1080p", "4K"]
SDK_VIDEO_RESOLUTIONS: Dict[str, str] = {
    "360p": "360p",
    "720p": "720p",
    "1080p": "1080p",
    "4K": "4k",
}
VIDEO_EDIT_TASKS = ["edit", "extend", "upscale"]

COST_OPERATIONS = ["generate", "edit", "analyze", "evaluate", "video"]

DEFAULT_MODEL = "gemini-nano-banana-2.1"
DEFAULT_ANALYSIS_MODEL = "gemini-3.5-flash-lite"

# Supported thinking levels across Gemini 3.5+, 3.8, and Gemini 4 models.
THINKING_LEVELS: List[str] = ["minimal", "low", "medium", "high", "xhigh"]

# Per-model supported thinking_level values (Gemini API & Vertex AI, 2026-11).
MODEL_THINKING_LEVELS: Dict[str, List[str]] = {
    "gemini-nano-banana-2.1": ["minimal", "medium", "high"],
    "gemini-3.1-flash-image": ["minimal", "medium", "high"],
    "gemini-3-pro-image": [],
    "gemini-3.1-flash-lite-image": [],
    "gemini-2.5-flash-image": [],
    "gemini-3.5-flash-lite": ["minimal", "low", "medium", "high"],
    "gemini-3.6-flash": ["minimal", "low", "medium", "high"],
    "gemini-3.8-flash": ["low", "medium", "high"],
    "gemini-4-hydrogen": ["low", "medium", "high", "xhigh"],
    "gemini-4-neon": ["low", "medium", "high", "xhigh"],
    "gemini-4-argon": ["low", "medium", "high"],
    "gemini-4-carbon": ["low", "medium", "high"],
}

# Grounding modes supported on image generation and editing tools.
IMAGE_GROUNDING_MODES: List[str] = ["web", "web_and_image"]

MODEL_IMAGE_GROUNDING: Dict[str, List[str]] = {
    "gemini-nano-banana-2.1": ["web", "web_and_image"],
    "gemini-3.1-flash-image": ["web", "web_and_image"],
    "gemini-3-pro-image": ["web"],
    "gemini-3.1-flash-lite-image": [],
    "gemini-2.5-flash-image": [],
}

# Video extensions and video-to-image reference model support.
VALID_VIDEO_EXTENSIONS: List[str] = [".mp4", ".mov", ".webm"]

VIDEO_MIME_TYPES: Dict[str, str] = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
}

VIDEO_REFERENCE_IMAGE_MODELS = {
    "gemini-nano-banana-2.1",
    "gemini-3.1-flash-image",
    "gemini-3.1-flash-lite-image",
}

YOUTUBE_URL_PREFIXES = (
    "https://www.youtube.com/",
    "https://youtube.com/",
    "https://m.youtube.com/",
    "https://youtu.be/",
)

# Preview IDs Google shut down on 2026-06-25, mapped to the stable
# replacements named on the Gemini API deprecations page.
DEPRECATED_MODEL_ALIASES: Dict[str, str] = {
    "gemini-3-pro-image-preview": "gemini-3-pro-image",
    "gemini-3.1-flash-image-preview": "gemini-nano-banana-2.1",
}

# Deprecated or retired text/multimodal model IDs mapped to active analysis models.
DEPRECATED_ANALYSIS_ALIASES: Dict[str, str] = {
    "gemini-2.5-flash-lite": "gemini-3.5-flash-lite",
    "gemini-2.5-flash": "gemini-3.5-flash-lite",
    "gemini-2.5-pro": "gemini-3.8-flash",
    "gemini-3-flash-preview": "gemini-3.6-flash",
    "gemini-3.5-flash": "gemini-3.6-flash",
    "gemini-3.7-flash": "gemini-3.8-flash",
    "gemini-3.1-pro-preview": "gemini-4-neon",
}

# Retired image generation models that return 404 on the Gemini API.
RETIRED_MODELS: Dict[str, str] = {
    "imagen-4.0-generate-001": "gemini-nano-banana-2.1",
    "imagen-4.0-fast-generate-001": "gemini-nano-banana-2.1",
    "imagen-4.0-ultra-generate-001": "gemini-nano-banana-2.1",
    "gemini-2.5-flash-image-preview": "gemini-nano-banana-2.1",
    "gemini-2.0-flash-preview-image-generation": "gemini-nano-banana-2.1",
}

RETIRED_MODEL_DATES: Dict[str, str] = {
    "imagen-4.0-generate-001": "2026-08-17",
    "imagen-4.0-fast-generate-001": "2026-08-17",
    "imagen-4.0-ultra-generate-001": "2026-08-17",
    "gemini-2.5-flash-image-preview": "2026-06-25",
    "gemini-2.0-flash-preview-image-generation": "2026-03-31",
}

# Cost per operation per model (USD).
# Image models: price per image at 1K for generate/edit.
# Analysis models: per-call estimate for a single image plus a short prompt
# (Gemini 4 Carbon and Argon reflect standard post-Nov-30 list rates).
COST_TABLE = {
    "gemini-nano-banana-2.1": {
        "generate": 0.0336,
        "edit": 0.0336,
    },
    "gemini-3.1-flash-lite-image": {
        "generate": 0.0336,
        "edit": 0.0336,
    },
    "gemini-3.1-flash-image": {
        "generate": 0.067,
        "edit": 0.067,
    },
    "gemini-3-pro-image": {
        "generate": 0.134,
        "edit": 0.134,
    },
    "gemini-2.5-flash-image": {
        "generate": 0.039,
        "edit": 0.039,
    },
    "gemini-3.5-flash-lite": {
        "analyze": 0.001,
    },
    "gemini-3.6-flash": {
        "analyze": 0.002,
    },
    "gemini-3.8-flash": {
        "analyze": 0.004,
    },
    "gemini-4-hydrogen": {
        "analyze": 0.005,
    },
    "gemini-4-neon": {
        "analyze": 0.010,
    },
    "gemini-4-argon": {
        "analyze": 0.014,
    },
    "gemini-4-carbon": {
        "analyze": 0.016,
    },
    "gemini-decision-1": {
        "evaluate": 0.0001,
    },
    "gemini-omni-1.2-flash": {
        "video": 0.35,
    },
}


class QualityPreset(TypedDict):
    """Model and image size pair behind a quality preset name."""

    model: str
    image_size: Optional[str]


# Quality presets map to model + image_size combinations
QUALITY_PRESETS: Dict[str, QualityPreset] = {
    "fast": {
        "model": "gemini-3.1-flash-lite-image",
        "image_size": None,
    },
    "balanced": {
        "model": "gemini-nano-banana-2.1",
        "image_size": "1K",
    },
    "quality": {
        "model": "gemini-3-pro-image",
        "image_size": "2K",
    },
}

# Valid image file extensions
VALID_IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg", ".webp"]

# Image formats accepted by content, as Pillow names them. Pillow opens
# many more (GIF, BMP, TIFF, ...), so the list is checked explicitly.
# Pillow reports a JPEG carrying an MPF (multi-picture) segment, common in
# camera and phone photos, as "MPO"; its first frame is an ordinary JPEG.
ALLOWED_IMAGE_FORMATS = ("PNG", "JPEG", "WEBP", "MPO")

# Gemini caps an inline request at 100 MB. Files sent inline are base64
# encoded, which adds a third, so the raw bytes of one request must stay
# under about 75 MB.
MAX_INLINE_REQUEST_BYTES = 100 * 1024 * 1024

# Input size caps. Most image tools decode the file and send a re-encoded
# image, so the image cap only has to admit the server's own 4K PNG output
# (about 50 MB for a photographic 4096 x 4096 RGB image). Videos are always
# sent inline; 70 MB encodes to about 93 MB, leaving room for the prompt.
MAX_INPUT_IMAGE_BYTES = 70 * 1024 * 1024
MAX_INPUT_VIDEO_BYTES = 70 * 1024 * 1024


def _megabytes(n: int) -> str:
    return f"{n // (1024 * 1024)} MB"


def _base64_size(n: int) -> int:
    return 4 * ((n + 2) // 3)


def check_inline_request_size(paths: Iterable[Optional[str]]) -> None:
    """Refuse files whose combined base64 encoding exceeds the request cap.

    For tools that send the raw file bytes inline (evaluate_image and the
    video tools), so an oversized request fails before any billed call.
    """
    total = 0
    for p in paths:
        if p is None:
            continue
        try:
            total += _base64_size(Path(p).stat().st_size)
        except OSError as e:
            raise ValueError(f"Cannot read input file: {p}") from e
    if total > MAX_INLINE_REQUEST_BYTES:
        raise ValueError(
            "Input files are too large to send together: encoded they come to "
            f"{total / (1024 * 1024):.0f} MB, over the "
            f"{_megabytes(MAX_INLINE_REQUEST_BYTES)} Gemini request limit"
        )


def _input_roots() -> List[Path]:
    """Directories inputs may come from; empty when no allowlist is set.

    The output directory is always included when the allowlist is set, so
    the server can read back files it wrote (generate, then edit).
    """
    storage = get_config().storage
    if not storage.allowed_input_dirs:
        return []
    return [*storage.allowed_input_dirs, storage.output_dir]


def _resolve_input(v: str, kind: str) -> Path:
    """Resolve an input path and check it against the server's allowlist.

    The path is made absolute with symlinks followed, so a link inside an
    allowed directory that points outside it is rejected. Every failure is
    a ValueError, which pydantic reports as a validation error.
    """
    try:
        path = Path(v).expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as e:  # missing file, symlink loop
        raise ValueError(f"{kind} not found: {v}") from e
    if not path.is_file():
        raise ValueError(f"Path is not a file: {v}")
    allowed = _input_roots()
    if allowed and not any(path.is_relative_to(d) for d in allowed):
        raise ValueError(f"{v} is outside {ALLOWED_INPUT_DIRS_ENV}")
    return path


def _validate_image_path(v: str) -> str:
    """Validate an input image by location, suffix, size and content.

    Returns the absolute, symlink-resolved path.
    """
    path = _resolve_input(v, "Image")
    if path.suffix.lower() not in VALID_IMAGE_EXTENSIONS:
        raise ValueError(f"Invalid image format: {path.suffix}")
    try:
        size = path.stat().st_size
    except OSError as e:
        raise ValueError(f"Cannot read image: {v}") from e
    if size > MAX_INPUT_IMAGE_BYTES:
        raise ValueError(
            f"Image is larger than {_megabytes(MAX_INPUT_IMAGE_BYTES)}: {v}"
        )
    try:
        # Reads the header only; the pixels are not decoded here.
        with PILImage.open(path) as img:
            detected = img.format
    except (OSError, PILImage.DecompressionBombError) as e:
        # UnidentifiedImageError is an OSError.
        raise ValueError(f"Not a readable PNG, JPEG or WEBP image: {v}") from e
    if detected not in ALLOWED_IMAGE_FORMATS:
        raise ValueError(f"{v} is a {detected} image, not PNG, JPEG or WEBP")
    return str(path)


def _validate_prompt_text(v: str) -> str:
    """Validate a prompt string (non-empty, max 2000 chars)."""
    v = v.strip()
    if not v:
        raise ValueError("Prompt cannot be empty")
    if len(v) > 2000:
        raise ValueError("Prompt too long (max 2000 characters)")
    return v


def _validate_optional_prompt(v: Optional[str]) -> Optional[str]:
    """Validate an optional prompt string."""
    if v is None:
        return v
    return _validate_prompt_text(v)


OVERWRITE_DESCRIPTION = (
    "Replace an existing file named output_filename in the output directory. "
    "Default false: the call fails before any work if the file exists."
)


def _validate_output_filename(v: Optional[str]) -> Optional[str]:
    """Validate an output filename (no path traversal, safe characters only)."""
    if v is None:
        return v
    if ".." in v or "/" in v or "\\" in v:
        raise ValueError("Filename cannot contain path separators")
    if not re.match(r"^[a-zA-Z0-9_\-\.]+$", v):
        raise ValueError(
            "Filename can only contain letters, numbers, " "underscore, hyphen, and dot"
        )
    if not v.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
        v = v + ".png"
    return v


def _validate_aspect_ratio(v: str) -> str:
    """Validate an image aspect ratio against ASPECT_RATIOS."""
    if v not in ASPECT_RATIOS:
        raise ValueError(
            f"Invalid aspect ratio. Must be one of: {', '.join(ASPECT_RATIOS)}"
        )
    return v


def _validate_quality(v: Optional[str]) -> Optional[str]:
    """Validate an optional quality preset name (any letter case)."""
    if v is None:
        return v
    v = v.lower()
    if v not in QUALITY_PRESETS:
        raise ValueError(
            f"Invalid quality preset. Must be one of: {', '.join(QUALITY_PRESETS)}"
        )
    return v


def _validate_output_format(v: str) -> str:
    """Validate output format (png, jpeg, webp)."""
    v = v.lower()
    if v not in OUTPUT_FORMATS:
        raise ValueError(
            f"Invalid output format. " f"Must be one of: {', '.join(OUTPUT_FORMATS)}"
        )
    return v


def _validate_analysis_model(v: Optional[str]) -> Optional[str]:
    """Validate an optional analysis model override.

    Rejects image-only and retired image model IDs up front while allowing
    listed analysis models, deprecated text aliases, and forward-compatible
    custom model names.
    """
    if v is None:
        return v
    v = v.strip()
    if not v:
        return None
    if v in IMAGE_MODELS or v in DEPRECATED_MODEL_ALIASES or v in RETIRED_MODELS:
        raise ValueError(
            f"'{v}' is an image generation model, not an analysis model. "
            f"Use one of: {', '.join(ANALYSIS_MODELS)}"
        )
    return v


def _validate_thinking_level(v: Optional[str]) -> Optional[str]:
    """Validate an optional thinking_level value."""
    if v is None:
        return v
    v = v.strip().lower()
    if not v:
        return None
    if v not in THINKING_LEVELS:
        raise ValueError(
            f"Invalid thinking_level '{v}'. "
            f"Must be one of: {', '.join(THINKING_LEVELS)}"
        )
    return v


def check_model_thinking_level(
    model: Optional[str],
    thinking_level: Optional[str],
    default_model: Optional[str] = None,
) -> None:
    """Raise ValueError when the resolved model does not support thinking_level."""
    if not thinking_level:
        return
    effective = model or default_model
    if not effective:
        return
    effective = DEPRECATED_ANALYSIS_ALIASES.get(effective, effective)
    effective = DEPRECATED_MODEL_ALIASES.get(effective, effective)
    supported = MODEL_THINKING_LEVELS.get(effective)
    if supported is None:
        return
    if not supported:
        raise ValueError(f"{effective} does not support thinking_level.")
    if thinking_level not in supported:
        raise ValueError(
            f"{effective} does not support thinking_level='{thinking_level}'. "
            f"Supported levels: {', '.join(supported)}"
        )


def _validate_image_grounding(v: Optional[str]) -> Optional[str]:
    """Validate optional grounding mode for image generation/editing."""
    if v is None:
        return None
    v = v.strip().lower()
    if not v:
        return None
    if v not in IMAGE_GROUNDING_MODES:
        raise ValueError(
            f"Invalid grounding mode '{v}'. "
            f"Must be one of: {', '.join(IMAGE_GROUNDING_MODES)}"
        )
    return v


def check_model_image_grounding(
    model: Optional[str],
    grounding: Optional[str],
    default_model: str = DEFAULT_MODEL,
) -> None:
    """Raise ValueError when the resolved image model rejects grounding."""
    if not grounding:
        return
    effective = DEPRECATED_MODEL_ALIASES.get(
        model or default_model, model or default_model
    )
    supported = MODEL_IMAGE_GROUNDING.get(effective)
    if supported is None:
        return
    if not supported:
        raise ValueError(
            f"{effective} does not support search grounding. "
            f"Use {DEFAULT_MODEL} or gemini-3-pro-image."
        )
    if grounding not in supported:
        raise ValueError(
            f"{effective} does not support grounding='{grounding}'. "
            f"Supported modes: {', '.join(supported)}"
        )


def is_youtube_url(value: str) -> bool:
    """Return True when value is an https YouTube URL."""
    return value.startswith(YOUTUBE_URL_PREFIXES)


def _validate_video_file_path(v: str) -> str:
    """Validate a local video by location, suffix (.mp4, .mov, .webm) and size.

    Returns the absolute, symlink-resolved path.
    """
    v = v.strip()
    if not v:
        raise ValueError("Video path cannot be empty")
    path = _resolve_input(v, "Video file")
    if path.suffix.lower() not in VALID_VIDEO_EXTENSIONS:
        raise ValueError(
            f"Invalid video format '{path.suffix}'. "
            f"Must be one of: {', '.join(VALID_VIDEO_EXTENSIONS)}"
        )
    try:
        size = path.stat().st_size
    except OSError as e:
        raise ValueError(f"Cannot read video: {v}") from e
    if size > MAX_INPUT_VIDEO_BYTES:
        raise ValueError(
            f"Video is larger than {_megabytes(MAX_INPUT_VIDEO_BYTES)}: {v}"
        )
    return str(path)


def _validate_video_reference(v: Optional[str]) -> Optional[str]:
    """Validate optional reference_video (local video file or YouTube URL)."""
    if v is None:
        return None
    v = v.strip()
    if not v:
        return None
    if v.startswith(("http://", "https://")):
        if not is_youtube_url(v):
            raise ValueError(
                "Remote reference_video URLs must be YouTube https URLs "
                "(https://www.youtube.com/... or https://youtu.be/...); "
                "pass a local .mp4/.mov/.webm path for other videos."
            )
        return v
    return _validate_video_file_path(v)


def check_model_video_reference(
    model: Optional[str],
    reference_video: Optional[str],
    default_model: str = DEFAULT_MODEL,
) -> None:
    """Raise ValueError when the resolved image model rejects reference_video."""
    if not reference_video:
        return
    effective = DEPRECATED_MODEL_ALIASES.get(
        model or default_model, model or default_model
    )
    if effective in IMAGE_MODELS and effective not in VIDEO_REFERENCE_IMAGE_MODELS:
        raise ValueError(
            f"{effective} does not support reference_video. "
            f"Use {DEFAULT_MODEL} instead."
        )


# ---------------------------------------------------------------------------
# Generation tools
# ---------------------------------------------------------------------------


class GenerateImageInput(BaseModel):
    """Input validation for image generation."""

    prompt: str = Field(..., description="Text description of the image to generate")
    output_filename: Optional[str] = Field(
        None, description="Custom filename for the generated image"
    )
    overwrite: bool = Field(
        False,
        description=OVERWRITE_DESCRIPTION,
    )
    aspect_ratio: str = Field(
        "1:1",
        description=(f"Image aspect ratio. Options: {', '.join(ASPECT_RATIOS)}"),
    )
    temperature: float = Field(
        0.7,
        description="Creativity level (0.0-2.0). Higher = more creative",
        ge=0.0,
        le=MAX_TEMPERATURE,
    )
    model: Optional[str] = Field(
        None, description=f"Model to use (default: {DEFAULT_MODEL})"
    )
    quality: Optional[str] = Field(
        None,
        description="Quality preset: 'fast' (cheapest, fastest), "
        "'balanced' (good quality, fast), or 'quality' (best output). "
        "Mutually exclusive with 'model'.",
    )
    safety_setting: str = Field(
        "preset:strict",
        description=f"Safety filter: {', '.join(SAFETY_SETTINGS)}",
    )
    image_size: Optional[str] = Field(
        None,
        description="Output resolution: 0.5K (gemini-3.1-flash-image only), "
        "1K (default), 2K, or 4K. 2K/4K are not supported by "
        "gemini-3.1-flash-lite-image.",
    )
    number_of_images: int = Field(
        1,
        description="Number of image variations to generate (1-4)",
        ge=1,
        le=MAX_IMAGES_PER_CALL,
    )
    output_format: str = Field(
        "png",
        description="Output format: png (default), jpeg, or webp",
    )
    person_generation: Optional[str] = Field(
        None,
        description="Accepted for compatibility. Not enforced by the "
        "Gemini API; Gemini applies its own built-in restrictions on "
        "identifiable people.",
    )
    reference_images: Optional[List[str]] = Field(
        None,
        description="Paths to reference images for style/character "
        "consistency. Up to 14 images on gemini-nano-banana-2.1 and "
        "gemini-3.1-flash-image; 6 on gemini-3-pro-image.",
    )
    thinking_budget: Optional[int] = Field(
        None,
        description="Thinking budget for extended reasoning (0-24576 tokens). "
        "Higher values = deeper reasoning. Mutually exclusive with thinking_level.",
        ge=0,
        le=MAX_THINKING_BUDGET,
    )
    thinking_level: Optional[str] = Field(
        None,
        description="Native thinking level: 'minimal', 'medium', or 'high' "
        "(supported on gemini-nano-banana-2.1 and gemini-3.1-flash-image). "
        "Mutually exclusive with thinking_budget.",
    )
    grounding: Optional[str] = Field(
        None,
        description="Search grounding mode: 'web' (Google Web Search) or "
        "'web_and_image' (Web + Google Image Search, supported on "
        "gemini-nano-banana-2.1 and gemini-3.1-flash-image).",
    )
    reference_video: Optional[str] = Field(
        None,
        description="Optional video-to-image reference: path to a local "
        ".mp4/.mov/.webm file or a YouTube https URL.",
    )

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, v: str) -> str:
        return _validate_prompt_text(v)

    @field_validator("aspect_ratio")
    @classmethod
    def validate_aspect_ratio(cls, v: str) -> str:
        return _validate_aspect_ratio(v)

    @field_validator("output_filename")
    @classmethod
    def validate_filename(cls, v: Optional[str]) -> Optional[str]:
        return _validate_output_filename(v)

    @field_validator("image_size")
    @classmethod
    def validate_image_size(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        v = v.upper()
        if v not in IMAGE_SIZES:
            raise ValueError(
                f"Invalid image size. " f"Must be one of: {', '.join(IMAGE_SIZES)}"
            )
        return v

    @field_validator("output_format")
    @classmethod
    def validate_output_format(cls, v: str) -> str:
        return _validate_output_format(v)

    @field_validator("safety_setting")
    @classmethod
    def validate_safety_setting(cls, v: str) -> str:
        v = v.strip().lower()
        if v not in SAFETY_SETTINGS:
            raise ValueError(
                f"Invalid safety setting. Must be one of: {', '.join(SAFETY_SETTINGS)}"
            )
        return v

    @field_validator("person_generation")
    @classmethod
    def validate_person_generation(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        v = v.lower()
        if v not in PERSON_GENERATION_OPTIONS:
            raise ValueError(
                f"Invalid person generation setting. "
                f"Must be one of: {', '.join(PERSON_GENERATION_OPTIONS)}"
            )
        return v

    @field_validator("reference_images")
    @classmethod
    def validate_reference_images(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        if v is None:
            return v
        if len(v) > MAX_REFERENCE_IMAGES:
            raise ValueError(f"Maximum {MAX_REFERENCE_IMAGES} reference images allowed")
        if len(v) == 0:
            return None
        return [_validate_image_path(p) for p in v]

    @field_validator("quality")
    @classmethod
    def validate_quality(cls, v: Optional[str]) -> Optional[str]:
        return _validate_quality(v)

    @field_validator("thinking_level")
    @classmethod
    def validate_thinking_level(cls, v: Optional[str]) -> Optional[str]:
        return _validate_thinking_level(v)

    @field_validator("grounding")
    @classmethod
    def validate_grounding(cls, v: Optional[str]) -> Optional[str]:
        return _validate_image_grounding(v)

    @field_validator("reference_video")
    @classmethod
    def validate_reference_video(cls, v: Optional[str]) -> Optional[str]:
        return _validate_video_reference(v)

    @model_validator(mode="after")
    def check_quality_model_exclusive(self) -> "GenerateImageInput":
        if self.quality and self.model:
            raise ValueError(
                "'quality' and 'model' are mutually " "exclusive. Use one or the other."
            )
        if self.thinking_level and self.thinking_budget is not None:
            raise ValueError(
                "'thinking_level' and 'thinking_budget' are mutually "
                "exclusive. Use one or the other."
            )
        # Check the model and size the server will send: a preset fixes the
        # model and may leave the caller's image_size in place.
        model = self.model
        image_size = self.image_size
        if self.quality:
            preset = QUALITY_PRESETS[self.quality]
            model = preset["model"]
            image_size = preset["image_size"] or self.image_size
        check_model_image_size(model, image_size)
        check_model_thinking_level(model, self.thinking_level, DEFAULT_MODEL)
        check_model_image_grounding(model, self.grounding, DEFAULT_MODEL)
        check_model_video_reference(model, self.reference_video, DEFAULT_MODEL)
        return self


class BatchGenerateInput(BaseModel):
    """Input validation for batch_generate (1-10 prompts, shared settings).

    Every prompt follows the generate_image prompt rules, and the shared
    settings follow the generate_image rules for the same fields, so an
    invalid batch is rejected before any billed call.
    """

    prompts: List[Annotated[str, AfterValidator(_validate_prompt_text)]] = Field(
        ..., description=f"Text prompts, 1-{MAX_BATCH_PROMPTS}"
    )
    model: Optional[str] = Field(
        None, description=f"Model for every image (default: {DEFAULT_MODEL})"
    )
    aspect_ratio: str = Field("1:1", description="Aspect ratio for every image")
    output_format: str = Field("png", description="Output format: png, jpeg, webp")
    quality: Optional[str] = Field(
        None,
        description="Quality preset: fast, balanced or quality. "
        "Mutually exclusive with 'model'.",
    )

    @field_validator("prompts", mode="before")
    @classmethod
    def validate_prompt_count(cls, v: Any) -> Any:
        # Checked before the items so an oversized batch of blank prompts
        # reports its size, and with the messages the tool has always used.
        if isinstance(v, list):
            if not v:
                raise ValueError("No prompts provided")
            if len(v) > MAX_BATCH_PROMPTS:
                raise ValueError(f"Maximum {MAX_BATCH_PROMPTS} prompts per batch")
        return v

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: Optional[str]) -> Optional[str]:
        return _validate_generative_model(v)

    @field_validator("aspect_ratio")
    @classmethod
    def validate_aspect_ratio(cls, v: str) -> str:
        return _validate_aspect_ratio(v)

    @field_validator("output_format")
    @classmethod
    def validate_output_format(cls, v: str) -> str:
        return _validate_output_format(v)

    @field_validator("quality")
    @classmethod
    def validate_quality(cls, v: Optional[str]) -> Optional[str]:
        return _validate_quality(v)

    @model_validator(mode="after")
    def check_quality_model_exclusive(self) -> "BatchGenerateInput":
        if self.quality and self.model:
            raise ValueError(
                "'quality' and 'model' are mutually exclusive. Use one or the other."
            )
        # Panoramic ratios stay accepted on every model, as in
        # GenerateImageInput: models without them render a standard shape.
        if self.quality:
            preset = QUALITY_PRESETS[self.quality]
            check_model_image_size(preset["model"], preset["image_size"])
        return self


class EditImageInput(BaseModel):
    """Input validation for image editing."""

    prompt: str = Field(..., description="Description of desired changes")
    input_image_path: str = Field(..., description="Path to the image to edit")
    output_filename: Optional[str] = Field(
        None, description="Custom filename for the edited image"
    )
    overwrite: bool = Field(
        False,
        description=OVERWRITE_DESCRIPTION,
    )
    temperature: float = Field(
        0.7, description="Creativity level (0.0-2.0)", ge=0.0, le=MAX_TEMPERATURE
    )
    model: Optional[str] = Field(
        None,
        description="Model to use for editing. "
        "gemini-nano-banana-2.1 (default) or gemini-3-pro-image "
        "for complex multi-turn edits.",
    )
    output_format: str = Field(
        "png",
        description="Output format: png (default), jpeg, or webp",
    )
    thinking_level: Optional[str] = Field(
        None,
        description="Native thinking level: 'minimal', 'medium', or 'high' "
        "(supported on gemini-nano-banana-2.1 and gemini-3.1-flash-image).",
    )
    grounding: Optional[str] = Field(
        None,
        description="Search grounding mode: 'web' or 'web_and_image'.",
    )
    reference_video: Optional[str] = Field(
        None,
        description="Optional video reference: local .mp4/.mov/.webm path "
        "or YouTube https URL.",
    )

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, v: str) -> str:
        return _validate_prompt_text(v)

    @field_validator("input_image_path")
    @classmethod
    def validate_input_path(cls, v: str) -> str:
        return _validate_image_path(v)

    @field_validator("output_filename")
    @classmethod
    def validate_filename(cls, v: Optional[str]) -> Optional[str]:
        return _validate_output_filename(v)

    @field_validator("output_format")
    @classmethod
    def validate_output_format(cls, v: str) -> str:
        return _validate_output_format(v)

    @field_validator("thinking_level")
    @classmethod
    def validate_thinking_level(cls, v: Optional[str]) -> Optional[str]:
        return _validate_thinking_level(v)

    @field_validator("grounding")
    @classmethod
    def validate_grounding(cls, v: Optional[str]) -> Optional[str]:
        return _validate_image_grounding(v)

    @field_validator("reference_video")
    @classmethod
    def validate_reference_video(cls, v: Optional[str]) -> Optional[str]:
        return _validate_video_reference(v)

    @model_validator(mode="after")
    def check_edit_capabilities(self) -> "EditImageInput":
        check_model_thinking_level(self.model, self.thinking_level, DEFAULT_MODEL)
        check_model_image_grounding(self.model, self.grounding, DEFAULT_MODEL)
        check_model_video_reference(self.model, self.reference_video, DEFAULT_MODEL)
        return self


# ---------------------------------------------------------------------------
# Analysis tools
# ---------------------------------------------------------------------------


class AnalyzeImageInput(BaseModel):
    """Input validation for image analysis."""

    image_path: str = Field(..., description="Path to the image to analyze")
    prompt: Optional[str] = Field(
        None,
        description="Custom analysis prompt (default: general description)",
    )
    model: Optional[str] = Field(
        None,
        description="Analysis model override. "
        f"Default {DEFAULT_ANALYSIS_MODEL}. "
        "Options include gemini-4-hydrogen, gemini-4-neon, gemini-4-argon, "
        "gemini-4-carbon, gemini-3.8-flash, and gemini-3.6-flash.",
    )
    use_grounding: bool = Field(
        False,
        description="Enable Google Search grounding for more accurate, "
        "factual analysis results",
    )
    thinking_level: Optional[str] = Field(
        None,
        description="Reasoning depth: minimal, low, medium, high, or xhigh "
        "(supported values depend on the model).",
    )

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, v: Optional[str]) -> Optional[str]:
        return _validate_optional_prompt(v)

    @field_validator("image_path")
    @classmethod
    def validate_image_path(cls, v: str) -> str:
        return _validate_image_path(v)

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: Optional[str]) -> Optional[str]:
        return _validate_analysis_model(v)

    @field_validator("thinking_level")
    @classmethod
    def validate_thinking_level(cls, v: Optional[str]) -> Optional[str]:
        return _validate_thinking_level(v)

    @model_validator(mode="after")
    def check_thinking_level_support(self) -> "AnalyzeImageInput":
        check_model_thinking_level(
            self.model, self.thinking_level, DEFAULT_ANALYSIS_MODEL
        )
        return self


class ExtractTextInput(BaseModel):
    """Input validation for OCR / text extraction."""

    image_path: str = Field(..., description="Path to the image to extract text from")
    model: Optional[str] = Field(
        None,
        description="Analysis model override. "
        f"Default {DEFAULT_ANALYSIS_MODEL}. "
        "Use gemini-4-neon or gemini-3.8-flash for dense or stylised OCR.",
    )
    use_grounding: bool = Field(
        False,
        description="Enable Google Search grounding for more accurate, "
        "factual analysis results",
    )
    thinking_level: Optional[str] = Field(
        None,
        description="Reasoning depth: minimal, low, medium, high, or xhigh "
        "(supported values depend on the model).",
    )

    @field_validator("image_path")
    @classmethod
    def validate_image_path(cls, v: str) -> str:
        return _validate_image_path(v)

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: Optional[str]) -> Optional[str]:
        return _validate_analysis_model(v)

    @field_validator("thinking_level")
    @classmethod
    def validate_thinking_level(cls, v: Optional[str]) -> Optional[str]:
        return _validate_thinking_level(v)

    @model_validator(mode="after")
    def check_thinking_level_support(self) -> "ExtractTextInput":
        check_model_thinking_level(
            self.model, self.thinking_level, DEFAULT_ANALYSIS_MODEL
        )
        return self


class DetectObjectsInput(BaseModel):
    """Input validation for object detection."""

    image_path: str = Field(..., description="Path to the image to detect objects in")
    objects: Optional[str] = Field(
        None,
        description="Specific objects to detect (e.g. 'cats and dogs'). "
        "If not provided, detects all visible objects.",
    )
    model: Optional[str] = Field(
        None,
        description="Analysis model override. "
        f"Default {DEFAULT_ANALYSIS_MODEL}. "
        "Use gemini-4-neon or gemini-3.8-flash for harder detection.",
    )
    use_grounding: bool = Field(
        False,
        description="Enable Google Search grounding for more accurate, "
        "factual analysis results",
    )
    thinking_level: Optional[str] = Field(
        None,
        description="Reasoning depth: minimal, low, medium, high, or xhigh "
        "(supported values depend on the model).",
    )

    @field_validator("image_path")
    @classmethod
    def validate_image_path(cls, v: str) -> str:
        return _validate_image_path(v)

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: Optional[str]) -> Optional[str]:
        return _validate_analysis_model(v)

    @field_validator("thinking_level")
    @classmethod
    def validate_thinking_level(cls, v: Optional[str]) -> Optional[str]:
        return _validate_thinking_level(v)

    @model_validator(mode="after")
    def check_thinking_level_support(self) -> "DetectObjectsInput":
        check_model_thinking_level(
            self.model, self.thinking_level, DEFAULT_ANALYSIS_MODEL
        )
        return self


class CompareImagesInput(BaseModel):
    """Input validation for image comparison."""

    image_paths: List[str] = Field(
        ..., description="Paths to 2 or more images to compare"
    )
    prompt: Optional[str] = Field(
        None,
        description="Comparison focus (e.g. 'color differences', "
        "'layout changes'). Default: general comparison.",
    )
    model: Optional[str] = Field(
        None,
        description="Analysis model override. "
        f"Default {DEFAULT_ANALYSIS_MODEL}. "
        "Use gemini-4-hydrogen, gemini-4-neon, or gemini-4-carbon "
        "for multi-image reasoning.",
    )
    use_grounding: bool = Field(
        False,
        description="Enable Google Search grounding for more accurate, "
        "factual analysis results",
    )
    thinking_level: Optional[str] = Field(
        None,
        description="Reasoning depth: minimal, low, medium, high, or xhigh "
        "(supported values depend on the model).",
    )

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, v: Optional[str]) -> Optional[str]:
        return _validate_optional_prompt(v)

    @field_validator("image_paths")
    @classmethod
    def validate_image_paths(cls, v: List[str]) -> List[str]:
        if len(v) < MIN_COMPARE_IMAGES:
            raise ValueError(
                f"At least {MIN_COMPARE_IMAGES} images required for comparison"
            )
        if len(v) > MAX_COMPARE_IMAGES:
            raise ValueError(f"Maximum {MAX_COMPARE_IMAGES} images for comparison")
        return [_validate_image_path(p) for p in v]

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: Optional[str]) -> Optional[str]:
        return _validate_analysis_model(v)

    @field_validator("thinking_level")
    @classmethod
    def validate_thinking_level(cls, v: Optional[str]) -> Optional[str]:
        return _validate_thinking_level(v)

    @model_validator(mode="after")
    def check_thinking_level_support(self) -> "CompareImagesInput":
        check_model_thinking_level(
            self.model, self.thinking_level, DEFAULT_ANALYSIS_MODEL
        )
        return self


def _validate_decision_questions(
    questions: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Validate structured questions for gemini-decision-1."""
    if not questions:
        raise ValueError("At least 1 decision question is required")
    if len(questions) > MAX_DECISION_QUESTIONS:
        raise ValueError(
            f"Maximum {MAX_DECISION_QUESTIONS} decision questions allowed per call"
        )

    normalized: Dict[str, Dict[str, Any]] = {}
    for qid, raw_spec in questions.items():
        clean_id = str(qid).strip()
        if not clean_id:
            raise ValueError("Question identifiers cannot be empty")
        if not isinstance(raw_spec, dict):
            raise ValueError(f"Question '{clean_id}' must be a dictionary")

        qtype = str(raw_spec.get("type", "")).strip().lower()
        if qtype not in DECISION_QUESTION_TYPES:
            raise ValueError(
                f"Question '{clean_id}' has invalid type '{qtype}'. "
                f"Must be one of: {', '.join(DECISION_QUESTION_TYPES)}"
            )

        instructions = raw_spec.get("instructions")
        if not isinstance(instructions, str) or not instructions.strip():
            raise ValueError(
                f"Question '{clean_id}' requires non-empty string 'instructions'"
            )
        instructions = _validate_prompt_text(instructions)

        spec: Dict[str, Any] = {
            "type": qtype,
            "instructions": instructions,
        }
        criteria = raw_spec.get("criteria")

        if qtype == "noul":
            if criteria is not None:
                if not isinstance(criteria, dict):
                    raise ValueError(
                        f"Noul question '{clean_id}' criteria must be a dictionary "
                        "with optional 'true_description' / 'false_description'"
                    )
                allowed_keys = {"true_description", "false_description"}
                unknown_keys = set(criteria) - allowed_keys
                if unknown_keys:
                    raise ValueError(
                        f"Noul question '{clean_id}' has unknown criteria keys: "
                        f"{', '.join(sorted(unknown_keys))}"
                    )
                clean_noul: Dict[str, str] = {}
                for k, val in criteria.items():
                    if val is not None:
                        if not isinstance(val, str) or not val.strip():
                            raise ValueError(
                                f"Noul question '{clean_id}' '{k}' must be non-empty"
                            )
                        clean_noul[k] = val.strip()
                if clean_noul:
                    spec["criteria"] = clean_noul
        elif qtype == "choice":
            if not isinstance(criteria, dict) or not (2 <= len(criteria) <= 255):
                raise ValueError(
                    f"Choice question '{clean_id}' requires 'criteria' as a dict "
                    "of 2 to 255 option_id -> description pairs"
                )
            clean_choices: Dict[str, str] = {}
            for opt_id, desc in criteria.items():
                opt_key = str(opt_id).strip()
                if not opt_key or not isinstance(desc, str) or not desc.strip():
                    raise ValueError(
                        f"Choice question '{clean_id}' options must have non-empty "
                        "keys and string descriptions"
                    )
                clean_choices[opt_key] = desc.strip()
            spec["criteria"] = clean_choices
        elif qtype == "score":
            if not isinstance(criteria, list) or not (2 <= len(criteria) <= 255):
                raise ValueError(
                    f"Score question '{clean_id}' requires 'criteria' as a list "
                    "of 2 to 255 rubric level strings"
                )
            clean_rubric: List[str] = []
            for item in criteria:
                if not isinstance(item, str) or not item.strip():
                    raise ValueError(
                        f"Score question '{clean_id}' rubric levels must be "
                        "non-empty strings"
                    )
                clean_rubric.append(item.strip())
            spec["criteria"] = clean_rubric

        normalized[clean_id] = spec
    return normalized


class EvaluateImageInput(BaseModel):
    """Input validation for structured visual QA via gemini-decision-1."""

    image_paths: List[str] = Field(
        ...,
        description="Paths to 1 to 10 local images evaluated as shared input",
    )
    questions: Dict[str, Dict[str, Any]] = Field(
        ...,
        description="1 to 100 structured questions keyed by question ID. "
        "Each question has 'type' ('noul', 'choice', or 'score'), "
        "'instructions', and type-specific 'criteria'.",
    )
    context: Optional[str] = Field(
        None,
        description="Optional shared context text evaluated with the images",
    )
    model: Optional[str] = Field(
        None,
        description=f"Decision model override (default: {DEFAULT_DECISION_MODEL})",
    )

    @field_validator("image_paths")
    @classmethod
    def validate_image_paths(cls, v: List[str]) -> List[str]:
        if len(v) < 1:
            raise ValueError("At least 1 image is required for evaluate_image")
        if len(v) > MAX_EVALUATE_IMAGES:
            raise ValueError(
                f"Maximum {MAX_EVALUATE_IMAGES} images allowed for evaluate_image"
            )
        return [_validate_image_path(p) for p in v]

    @field_validator("questions")
    @classmethod
    def validate_questions(
        cls, v: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Dict[str, Any]]:
        return _validate_decision_questions(v)

    @field_validator("context")
    @classmethod
    def validate_context(cls, v: Optional[str]) -> Optional[str]:
        return _validate_optional_prompt(v)

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        v = v.strip()
        if not v:
            return None
        stripped = v[len("models/") :] if v.startswith("models/") else v
        if stripped not in DECISION_MODELS:
            raise ValueError(
                f"Invalid decision model '{v}'. "
                f"Must be one of: {', '.join(DECISION_MODELS)}"
            )
        return stripped

    @model_validator(mode="after")
    def check_request_size(self) -> "EvaluateImageInput":
        check_inline_request_size(self.image_paths)
        return self


class RemoveBackgroundInput(BaseModel):
    """Input validation for background removal."""

    image_path: str = Field(
        ..., description="Path to the image to remove background from"
    )
    output_filename: Optional[str] = Field(
        None, description="Custom filename for the result"
    )
    overwrite: bool = Field(
        False,
        description=OVERWRITE_DESCRIPTION,
    )
    output_format: str = Field(
        "png",
        description="Output format: png (default), jpeg, or webp; all outputs "
        "are opaque",
    )

    @field_validator("image_path")
    @classmethod
    def validate_image_path(cls, v: str) -> str:
        return _validate_image_path(v)

    @field_validator("output_filename")
    @classmethod
    def validate_filename(cls, v: Optional[str]) -> Optional[str]:
        return _validate_output_filename(v)

    @field_validator("output_format")
    @classmethod
    def validate_output_format(cls, v: str) -> str:
        return _validate_output_format(v)


# Supported image transform operations
TRANSFORM_OPERATIONS = [
    "crop",
    "resize",
    "rotate",
    "flip",
    "blur",
    "sharpen",
    "grayscale",
    "watermark",
]

# Flip directions and watermark anchors for transform_image.
FLIP_DIRECTIONS = ["horizontal", "vertical"]
WATERMARK_POSITIONS = [
    "top-left",
    "top-right",
    "bottom-left",
    "bottom-right",
    "center",
]


class TransformImageInput(BaseModel):
    """Input validation for image transformations."""

    image_path: str = Field(..., description="Path to the image to transform")
    operation: str = Field(
        ...,
        description="Transform operation: crop, resize, rotate, flip, "
        "blur, sharpen, grayscale, or watermark",
    )
    output_filename: Optional[str] = Field(
        None, description="Custom filename for the result"
    )
    overwrite: bool = Field(
        False,
        description=OVERWRITE_DESCRIPTION,
    )
    output_format: str = Field("png", description="Output format: png, jpeg, or webp")

    # Operation-specific parameters
    x: Optional[int] = Field(None, description="Crop: x offset")
    y: Optional[int] = Field(None, description="Crop: y offset")
    width: Optional[int] = Field(None, description="Crop/resize: width in pixels")
    height: Optional[int] = Field(None, description="Crop/resize: height in pixels")
    maintain_aspect: bool = Field(True, description="Resize: maintain aspect ratio")
    degrees: Optional[float] = Field(None, description="Rotate: degrees")
    direction: Optional[str] = Field(
        None, description=f"Flip: {' or '.join(FLIP_DIRECTIONS)}"
    )
    radius: float = Field(2.0, description="Blur: radius", ge=0.0)
    factor: float = Field(2.0, description="Sharpen: factor (>1 = sharper)", ge=0.0)
    text: Optional[str] = Field(None, description="Watermark: text to overlay")
    position: str = Field(
        "bottom-right",
        description=f"Watermark position: {', '.join(WATERMARK_POSITIONS)}",
    )
    opacity: float = Field(
        0.5, description="Watermark opacity (0.0-1.0)", ge=0.0, le=1.0
    )

    @field_validator("image_path")
    @classmethod
    def validate_image_path(cls, v: str) -> str:
        return _validate_image_path(v)

    @field_validator("output_filename")
    @classmethod
    def validate_filename(cls, v: Optional[str]) -> Optional[str]:
        return _validate_output_filename(v)

    @field_validator("output_format")
    @classmethod
    def validate_output_format(cls, v: str) -> str:
        return _validate_output_format(v)

    @field_validator("operation")
    @classmethod
    def validate_operation(cls, v: str) -> str:
        v = v.lower()
        if v not in TRANSFORM_OPERATIONS:
            raise ValueError(
                f"Invalid operation. "
                f"Must be one of: {', '.join(TRANSFORM_OPERATIONS)}"
            )
        return v

    @field_validator("direction")
    @classmethod
    def normalize_direction(cls, v: Optional[str]) -> Optional[str]:
        return v.strip().lower() if v is not None else v

    @model_validator(mode="after")
    def validate_flip_direction(self) -> "TransformImageInput":
        # Only flip reads direction; other operations ignore a stray value.
        if (
            self.operation == "flip"
            and self.direction is not None
            and self.direction not in FLIP_DIRECTIONS
        ):
            raise ValueError(
                f"Invalid flip direction '{self.direction}'. "
                f"Must be one of: {', '.join(FLIP_DIRECTIONS)}"
            )
        return self

    @field_validator("position")
    @classmethod
    def validate_position(cls, v: str) -> str:
        v = v.strip().lower()
        if v not in WATERMARK_POSITIONS:
            raise ValueError(
                "Invalid watermark position. "
                f"Must be one of: {', '.join(WATERMARK_POSITIONS)}"
            )
        return v


# ---------------------------------------------------------------------------
# Utility tools
# ---------------------------------------------------------------------------


class OptimizePromptInput(BaseModel):
    """Input validation for prompt optimization."""

    prompt: str = Field(..., description="Basic prompt to enhance for better results")
    style: Optional[str] = Field(
        None,
        description="Target style: photorealistic, illustration, "
        "3d_render, pixel_art, watercolor, oil_painting, sketch, "
        "anime, cinematic, product_photo, architecture, food, "
        "fashion, abstract",
    )
    model: Optional[str] = Field(
        None,
        description="Analysis model override. "
        f"Default {DEFAULT_ANALYSIS_MODEL}. "
        "Use gemini-4-hydrogen or gemini-3.8-flash for richer prompt crafting.",
    )
    thinking_level: Optional[str] = Field(
        None,
        description="Reasoning depth: minimal, low, medium, high, or xhigh "
        "(supported values depend on the model).",
    )

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, v: str) -> str:
        return _validate_prompt_text(v)

    @field_validator("style")
    @classmethod
    def validate_style(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        v = v.lower()
        if v not in PROMPT_STYLES:
            raise ValueError(
                f"Invalid style. " f"Must be one of: {', '.join(PROMPT_STYLES)}"
            )
        return v

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: Optional[str]) -> Optional[str]:
        return _validate_analysis_model(v)

    @field_validator("thinking_level")
    @classmethod
    def validate_thinking_level(cls, v: Optional[str]) -> Optional[str]:
        return _validate_thinking_level(v)

    @model_validator(mode="after")
    def check_thinking_level_support(self) -> "OptimizePromptInput":
        check_model_thinking_level(
            self.model, self.thinking_level, DEFAULT_ANALYSIS_MODEL
        )
        return self


class EstimateCostInput(BaseModel):
    """Input validation for cost estimation."""

    operation: str = Field(
        ...,
        description="Operation type: generate, edit, analyze, evaluate, or video",
    )
    model: Optional[str] = Field(
        None,
        description=f"Model to estimate cost for. Default: {DEFAULT_MODEL}",
    )
    number_of_images: int = Field(
        1,
        description="Number of images, calls or clips (video is priced per "
        "default 5 s 720p clip)",
        ge=1,
        le=MAX_COST_ESTIMATE_IMAGES,
    )

    @field_validator("operation")
    @classmethod
    def validate_operation(cls, v: str) -> str:
        v = v.lower()
        if v not in COST_OPERATIONS:
            raise ValueError(
                f"Invalid operation. Must be one of: {', '.join(COST_OPERATIONS)}"
            )
        return v


# ---------------------------------------------------------------------------
# Template tools
# ---------------------------------------------------------------------------


class ListTemplatesInput(BaseModel):
    """Input validation for listing templates."""

    category: Optional[str] = Field(
        None,
        description="Filter by category: product_photography, social_media, "
        "illustration, portrait, architecture, food, fashion, "
        "abstract, logo, panoramic",
    )


class ApplyTemplateInput(BaseModel):
    """Input validation for applying a template."""

    template_name: str = Field(..., description="Template name (e.g., 'product_hero')")
    subject: str = Field(..., description="The subject to fill into the template")

    @field_validator("template_name")
    @classmethod
    def validate_template_name(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Template name cannot be empty")
        return v

    @field_validator("subject")
    @classmethod
    def validate_subject(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Subject cannot be empty")
        if len(v) > 500:
            raise ValueError("Subject too long (max 500 characters)")
        return v


# ---------------------------------------------------------------------------
# Generative upscale and mode-driven editing
# ---------------------------------------------------------------------------


UPSCALE_FACTORS: Dict[str, int] = {"x2": 2, "x4": 4}


def _validate_generative_model(v: Optional[str]) -> Optional[str]:
    """Normalise an optional model override (blank means default)."""
    if v is None:
        return v
    v = v.strip()
    if not v:
        return None
    return v


class UpscaleImageInput(BaseModel):
    """Input validation for generative image upscaling."""

    image_path: str = Field(..., description="Path to the image to upscale")
    upscale_factor: str = Field("x2", description="Upscale factor: 'x2' or 'x4'")
    model: Optional[str] = Field(
        None,
        description=f"Image model to re-render with (default: {DEFAULT_MODEL}). "
        "Must support 2K/4K output.",
    )
    output_filename: Optional[str] = Field(None, description="Custom output filename")
    overwrite: bool = Field(
        False,
        description=OVERWRITE_DESCRIPTION,
    )
    output_format: str = Field("png", description="Output format")

    @field_validator("image_path")
    @classmethod
    def validate_image_path(cls, v: str) -> str:
        return _validate_image_path(v)

    @field_validator("upscale_factor")
    @classmethod
    def validate_upscale_factor(cls, v: str) -> str:
        v = v.lower()
        if v not in UPSCALE_FACTORS:
            raise ValueError("Upscale factor must be 'x2' or 'x4'")
        return v

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: Optional[str]) -> Optional[str]:
        v = _validate_generative_model(v)
        if v is None:
            return v
        sizes = supported_image_sizes(v)
        if sizes is not None and sizes == ["1K"]:
            raise ValueError(
                f"{v} outputs 1K only and cannot upscale. "
                f"Use {DEFAULT_MODEL} or gemini-3-pro-image."
            )
        return v

    @field_validator("output_filename")
    @classmethod
    def validate_filename(cls, v: Optional[str]) -> Optional[str]:
        return _validate_output_filename(v)

    @field_validator("output_format")
    @classmethod
    def validate_output_format(cls, v: str) -> str:
        return _validate_output_format(v)


ADVANCED_EDIT_MODES = [
    "inpaint_removal",
    "inpaint_insertion",
    "outpaint",
    "background_swap",
    "style_transfer",
    "product_image",
]


class AdvancedEditInput(BaseModel):
    """Input validation for mode-driven editing with a Gemini image model."""

    image_path: str = Field(..., description="Path to the image to edit")
    prompt: str = Field(..., description="Edit instruction")
    edit_mode: str = Field(
        ...,
        description="Edit mode: inpaint_removal, inpaint_insertion, "
        "outpaint, background_swap, style_transfer, product_image",
    )
    mask_path: Optional[str] = Field(
        None,
        description="Optional mask image. White marks the region to change. "
        "It guides the model; the boundary is not pixel-exact.",
    )
    model: Optional[str] = Field(
        None, description=f"Image model to use (default: {DEFAULT_MODEL})"
    )
    output_filename: Optional[str] = Field(None, description="Custom output filename")
    overwrite: bool = Field(
        False,
        description=OVERWRITE_DESCRIPTION,
    )
    output_format: str = Field("png", description="Output format")
    thinking_level: Optional[str] = Field(
        None,
        description="Native thinking level: 'minimal', 'medium', or 'high' "
        "(supported on gemini-nano-banana-2.1 and gemini-3.1-flash-image).",
    )

    @field_validator("image_path")
    @classmethod
    def validate_image_path(cls, v: str) -> str:
        return _validate_image_path(v)

    @field_validator("mask_path")
    @classmethod
    def validate_mask_path(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        return _validate_image_path(v)

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: Optional[str]) -> Optional[str]:
        return _validate_generative_model(v)

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, v: str) -> str:
        return _validate_prompt_text(v)

    @field_validator("edit_mode")
    @classmethod
    def validate_edit_mode(cls, v: str) -> str:
        v = v.lower()
        if v not in ADVANCED_EDIT_MODES:
            raise ValueError(
                f"Invalid edit mode. "
                f"Must be one of: {', '.join(ADVANCED_EDIT_MODES)}"
            )
        return v

    @field_validator("output_filename")
    @classmethod
    def validate_filename(cls, v: Optional[str]) -> Optional[str]:
        return _validate_output_filename(v)

    @field_validator("output_format")
    @classmethod
    def validate_output_format(cls, v: str) -> str:
        return _validate_output_format(v)

    @field_validator("thinking_level")
    @classmethod
    def validate_thinking_level(cls, v: Optional[str]) -> Optional[str]:
        return _validate_thinking_level(v)

    @model_validator(mode="after")
    def check_advanced_edit_thinking(self) -> "AdvancedEditInput":
        check_model_thinking_level(self.model, self.thinking_level, DEFAULT_MODEL)
        return self


# ---------------------------------------------------------------------------
# Video generation and editing tools (gemini-omni-1.2-flash)
# ---------------------------------------------------------------------------


def _validate_video_output_filename(v: Optional[str]) -> Optional[str]:
    """Validate optional custom output filename for MP4 video files."""
    if v is None:
        return None
    if ".." in v or "/" in v or "\\" in v:
        raise ValueError("Filename cannot contain path separators")
    if not re.match(r"^[a-zA-Z0-9_\-\.]+$", v):
        raise ValueError(
            "Filename can only contain letters, numbers, underscore, hyphen, and dot"
        )
    suffix = Path(v).suffix.lower()
    if suffix and suffix != ".mp4":
        raise ValueError("Video output_filename must end in .mp4 (or omit extension)")
    if not suffix:
        return f"{v}.mp4"
    return v


def _validate_video_resolution(v: Optional[str]) -> Optional[str]:
    """Normalize and validate video output resolution."""
    if v is None:
        return None
    raw = v.strip()
    if not raw:
        return None
    normalized = "4K" if raw.upper() == "4K" else raw.lower()
    if normalized not in VIDEO_RESOLUTIONS:
        raise ValueError(
            f"Invalid video resolution '{v}'. "
            f"Must be one of: {', '.join(VIDEO_RESOLUTIONS)}"
        )
    return normalized


def _validate_gcs_uri(v: Optional[str]) -> Optional[str]:
    """Validate optional Vertex AI gs:// output URI."""
    if v is None:
        return None
    v = v.strip()
    if not v:
        return None
    if not v.startswith("gs://") or len(v) <= len("gs://"):
        raise ValueError("gcs_uri must be a valid Cloud Storage URI (gs://bucket/...)")
    return v


class GenerateVideoInput(BaseModel):
    """Input validation for video generation via gemini-omni-1.2-flash."""

    prompt: str = Field(
        ..., description="Text description of the video and audio scene to generate"
    )
    output_filename: Optional[str] = Field(
        None, description="Custom .mp4 filename in the output directory"
    )
    overwrite: bool = Field(
        False,
        description=OVERWRITE_DESCRIPTION,
    )
    aspect_ratio: str = Field(
        "16:9",
        description=f"Video aspect ratio: {', '.join(VIDEO_ASPECT_RATIOS)}",
    )
    resolution: str = Field(
        "720p",
        description=f"Video resolution: {', '.join(VIDEO_RESOLUTIONS)}",
    )
    duration_seconds: int = Field(
        5,
        description="Clip duration in seconds (3-15, default: 5)",
        ge=MIN_VIDEO_SECONDS,
        le=MAX_VIDEO_SECONDS,
    )
    first_frame_image: Optional[str] = Field(
        None,
        description="Optional starting frame image path (image-to-video or "
        "two-frame interpolation)",
    )
    last_frame_image: Optional[str] = Field(
        None,
        description="Optional ending frame image path (requires first_frame_image)",
    )
    reference_images: Optional[List[str]] = Field(
        None,
        description="Up to 6 reference image paths for character/style consistency "
        "(mutually exclusive with first_frame_image/last_frame_image)",
    )
    gcs_uri: Optional[str] = Field(
        None,
        description="Optional gs:// URI for Vertex AI output delivery",
    )
    model: Optional[str] = Field(
        None,
        description=f"Video model override (default: {DEFAULT_VIDEO_MODEL})",
    )

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, v: str) -> str:
        return _validate_prompt_text(v)

    @field_validator("output_filename")
    @classmethod
    def validate_filename(cls, v: Optional[str]) -> Optional[str]:
        return _validate_video_output_filename(v)

    @field_validator("aspect_ratio")
    @classmethod
    def validate_aspect_ratio(cls, v: str) -> str:
        if v not in VIDEO_ASPECT_RATIOS:
            raise ValueError(
                f"Invalid video aspect ratio '{v}'. "
                f"Must be one of: {', '.join(VIDEO_ASPECT_RATIOS)}"
            )
        return v

    @field_validator("resolution")
    @classmethod
    def validate_resolution(cls, v: str) -> str:
        res = _validate_video_resolution(v)
        assert res is not None
        return res

    @field_validator("first_frame_image", "last_frame_image")
    @classmethod
    def validate_frame_image(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        v = v.strip()
        if not v:
            return None
        return _validate_image_path(v)

    @field_validator("reference_images")
    @classmethod
    def validate_reference_images(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        if v is None:
            return None
        if len(v) == 0:
            return None
        if len(v) > MAX_VIDEO_REFERENCE_IMAGES:
            raise ValueError(
                f"Maximum {MAX_VIDEO_REFERENCE_IMAGES} reference images allowed "
                "for video generation"
            )
        return [_validate_image_path(p) for p in v]

    @field_validator("gcs_uri")
    @classmethod
    def validate_gcs(cls, v: Optional[str]) -> Optional[str]:
        return _validate_gcs_uri(v)

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: Optional[str]) -> Optional[str]:
        return _validate_generative_model(v)

    @model_validator(mode="after")
    def check_frame_and_reference_combinations(self) -> "GenerateVideoInput":
        if self.last_frame_image and not self.first_frame_image:
            raise ValueError(
                "'last_frame_image' requires 'first_frame_image' for "
                "two-frame interpolation"
            )
        if self.reference_images and (self.first_frame_image or self.last_frame_image):
            raise ValueError(
                "'reference_images' cannot be combined with "
                "'first_frame_image' or 'last_frame_image'"
            )
        check_inline_request_size(
            [
                self.first_frame_image,
                self.last_frame_image,
                *(self.reference_images or []),
            ]
        )
        return self


class EditVideoInput(BaseModel):
    """Input validation for video editing, extension, or upscaling."""

    video_path: str = Field(
        ..., description="Path to the local source video (.mp4, .mov, .webm)"
    )
    prompt: str = Field(
        ..., description="Instruction for editing, extending, or upscaling the clip"
    )
    task: str = Field(
        "edit",
        description=f"Video edit task: {', '.join(VIDEO_EDIT_TASKS)}",
    )
    output_filename: Optional[str] = Field(
        None, description="Custom .mp4 filename in the output directory"
    )
    overwrite: bool = Field(
        False,
        description=OVERWRITE_DESCRIPTION,
    )
    aspect_ratio: Optional[str] = Field(
        None,
        description=f"Optional target aspect ratio: {', '.join(VIDEO_ASPECT_RATIOS)}",
    )
    resolution: Optional[str] = Field(
        None,
        description=f"Optional target resolution: {', '.join(VIDEO_RESOLUTIONS)}",
    )
    duration_seconds: Optional[int] = Field(
        None,
        description="Extension length in seconds (3-10s for task='extend', "
        "up to 30s total clip duration)",
        ge=MIN_VIDEO_SECONDS,
        le=MAX_VIDEO_EXTEND_SECONDS,
    )
    reference_images: Optional[List[str]] = Field(
        None,
        description="Optional up to 6 reference image paths",
    )
    gcs_uri: Optional[str] = Field(
        None,
        description="Optional gs:// URI for Vertex AI output delivery",
    )
    model: Optional[str] = Field(
        None,
        description=f"Video model override (default: {DEFAULT_VIDEO_MODEL})",
    )

    @field_validator("video_path")
    @classmethod
    def validate_video_path(cls, v: str) -> str:
        return _validate_video_file_path(v)

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, v: str) -> str:
        return _validate_prompt_text(v)

    @field_validator("task")
    @classmethod
    def validate_task(cls, v: str) -> str:
        v = v.strip().lower()
        if v not in VIDEO_EDIT_TASKS:
            raise ValueError(
                f"Invalid video task '{v}'. "
                f"Must be one of: {', '.join(VIDEO_EDIT_TASKS)}"
            )
        return v

    @field_validator("output_filename")
    @classmethod
    def validate_filename(cls, v: Optional[str]) -> Optional[str]:
        return _validate_video_output_filename(v)

    @field_validator("aspect_ratio")
    @classmethod
    def validate_aspect_ratio(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        v = v.strip()
        if not v:
            return None
        if v not in VIDEO_ASPECT_RATIOS:
            raise ValueError(
                f"Invalid video aspect ratio '{v}'. "
                f"Must be one of: {', '.join(VIDEO_ASPECT_RATIOS)}"
            )
        return v

    @field_validator("resolution")
    @classmethod
    def validate_resolution(cls, v: Optional[str]) -> Optional[str]:
        return _validate_video_resolution(v)

    @field_validator("reference_images")
    @classmethod
    def validate_reference_images(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        if v is None or len(v) == 0:
            return None
        if len(v) > MAX_VIDEO_REFERENCE_IMAGES:
            raise ValueError(
                f"Maximum {MAX_VIDEO_REFERENCE_IMAGES} reference images allowed "
                "for video editing"
            )
        return [_validate_image_path(p) for p in v]

    @field_validator("gcs_uri")
    @classmethod
    def validate_gcs(cls, v: Optional[str]) -> Optional[str]:
        return _validate_gcs_uri(v)

    @model_validator(mode="after")
    def validate_edit_constraints(self) -> "EditVideoInput":
        if self.duration_seconds is not None and self.task != "extend":
            raise ValueError(
                "duration_seconds can only be set when task='extend' "
                "(edit and upscale preserve input clip duration)"
            )
        check_inline_request_size([self.video_path, *(self.reference_images or [])])
        return self

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: Optional[str]) -> Optional[str]:
        return _validate_generative_model(v)


# ---------------------------------------------------------------------------
# Tool parameter types
# ---------------------------------------------------------------------------
#
# The tool signatures in server.py use these types so that the advertised
# inputSchema carries the same allowed values and limits as the input models
# above. Every enum and bound comes from a list or constant in this module.
#
# Closed sets use one_of(), which publishes an enum without making FastMCP
# reject case variants ("PNG", "1k", "X2") that the input models normalise.
# Optional stays outside Annotated, so the enum sits on the string branch of
# anyOf and an explicit null stays valid.
#
# Limits that an input model or handler already checks use limits(), which
# only advertises them: the tool's own check keeps answering with its usual
# "Invalid input" payload. Only the list_history page bounds, which no input
# model covers, are real constraints that FastMCP enforces before the handler.


def one_of(values: Iterable[str]) -> Any:
    """Advertise an enum without rejecting case variants the validator accepts."""
    return Field(json_schema_extra={"enum": list(values)})


def model_examples(values: Iterable[str]) -> Any:
    """Advertise known model IDs while keeping the parameter a free-form string."""
    return Field(examples=list(values))


def limits(**keywords: int | float) -> Any:
    """Advertise JSON Schema limits that the tool's own validation enforces.

    Keys are JSON Schema keywords (minimum, maximum, minItems, maxItems,
    minProperties, maxProperties).
    """
    return Field(json_schema_extra=dict(keywords))


# Closed sets
AspectRatioParam = Annotated[str, one_of(ASPECT_RATIOS)]
OutputFormatParam = Annotated[str, one_of(OUTPUT_FORMATS)]
ImageSizeParam = Optional[Annotated[str, one_of(IMAGE_SIZES)]]
QualityParam = Optional[Annotated[str, one_of(QUALITY_PRESETS)]]
SafetySettingParam = Annotated[str, one_of(SAFETY_SETTINGS)]
PersonGenerationParam = Optional[Annotated[str, one_of(PERSON_GENERATION_OPTIONS)]]
ThinkingLevelParam = Optional[Annotated[str, one_of(THINKING_LEVELS)]]
ImageGroundingParam = Optional[Annotated[str, one_of(IMAGE_GROUNDING_MODES)]]
TransformOperationParam = Annotated[str, one_of(TRANSFORM_OPERATIONS)]
FlipDirectionParam = Optional[Annotated[str, one_of(FLIP_DIRECTIONS)]]
WatermarkPositionParam = Annotated[str, one_of(WATERMARK_POSITIONS)]
UpscaleFactorParam = Annotated[str, one_of(UPSCALE_FACTORS)]
AdvancedEditModeParam = Annotated[str, one_of(ADVANCED_EDIT_MODES)]
PromptStyleParam = Optional[Annotated[str, one_of(PROMPT_STYLES)]]
CostOperationParam = Annotated[str, one_of(COST_OPERATIONS)]
VideoAspectRatioParam = Annotated[str, one_of(VIDEO_ASPECT_RATIOS)]
OptionalVideoAspectRatioParam = Optional[VideoAspectRatioParam]
VideoResolutionParam = Annotated[str, one_of(VIDEO_RESOLUTIONS)]
OptionalVideoResolutionParam = Optional[VideoResolutionParam]
VideoEditTaskParam = Annotated[str, one_of(VIDEO_EDIT_TASKS)]

# Free-form model IDs: deprecated aliases and retired IDs must still reach the
# validators, which answer them with guidance instead of a schema error.
ImageModelParam = Optional[Annotated[str, model_examples(IMAGE_MODELS)]]
AnalysisModelParam = Optional[Annotated[str, model_examples(ANALYSIS_MODELS)]]
DecisionModelParam = Optional[Annotated[str, model_examples(DECISION_MODELS)]]
VideoModelParam = Optional[Annotated[str, model_examples(VIDEO_MODELS)]]
# estimate_cost prices every model in COST_TABLE.
CostModelParam = Optional[Annotated[str, model_examples(COST_TABLE)]]

# Numeric bounds
TemperatureParam = Annotated[float, limits(minimum=0.0, maximum=MAX_TEMPERATURE)]
ImageCountParam = Annotated[int, limits(minimum=1, maximum=MAX_IMAGES_PER_CALL)]
ThinkingBudgetParam = Optional[
    Annotated[int, limits(minimum=0, maximum=MAX_THINKING_BUDGET)]
]
VideoDurationParam = Annotated[
    int, limits(minimum=MIN_VIDEO_SECONDS, maximum=MAX_VIDEO_SECONDS)
]
VideoExtendDurationParam = Optional[
    Annotated[int, limits(minimum=MIN_VIDEO_SECONDS, maximum=MAX_VIDEO_EXTEND_SECONDS)]
]
CostImageCountParam = Annotated[
    int, limits(minimum=1, maximum=MAX_COST_ESTIMATE_IMAGES)
]
OpacityParam = Annotated[float, limits(minimum=0.0, maximum=1.0)]
NonNegativeFloatParam = Annotated[float, limits(minimum=0.0)]
HistoryLimitParam = Annotated[int, Field(ge=1, le=MAX_HISTORY_PAGE)]
HistoryOffsetParam = Annotated[int, Field(ge=0)]

# List and object bounds
ReferenceImagesParam = Optional[
    Annotated[List[str], limits(maxItems=MAX_REFERENCE_IMAGES)]
]
VideoReferenceImagesParam = Optional[
    Annotated[List[str], limits(maxItems=MAX_VIDEO_REFERENCE_IMAGES)]
]
CompareImagePathsParam = Annotated[
    List[str], limits(minItems=MIN_COMPARE_IMAGES, maxItems=MAX_COMPARE_IMAGES)
]
EvaluateImagePathsParam = Annotated[
    List[str], limits(minItems=1, maxItems=MAX_EVALUATE_IMAGES)
]
DecisionQuestionsParam = Annotated[
    Dict[str, Dict[str, Any]],
    limits(minProperties=1, maxProperties=MAX_DECISION_QUESTIONS),
]
BatchPromptsParam = Annotated[List[str], limits(minItems=1, maxItems=MAX_BATCH_PROMPTS)]
