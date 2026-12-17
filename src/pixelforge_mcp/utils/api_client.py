"""API client for Google Gemini image generation via google-genai SDK."""

import asyncio
import base64
import contextlib
import json
import logging
import math
import os
import secrets
import stat
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Dict, List, Optional, Tuple, cast

from PIL import Image, UnidentifiedImageError
from PIL.PngImagePlugin import PngInfo

from pixelforge_mcp.config import prefer_vertex_from_env
from pixelforge_mcp.timeouts import (
    DEFAULT_HTTP_TIMEOUT_SEC,
    DEFAULT_VIDEO_HTTP_TIMEOUT_SEC,
    HTTP_TIMEOUT_ENV,
    RETRY_ATTEMPTS,
    RETRY_EXP_BASE,
    RETRY_INITIAL_DELAY,
    RETRY_JITTER,
    RETRY_MAX_DELAY,
    RETRY_STATUS_CODES,
    VIDEO_HTTP_TIMEOUT_ENV,
    VIDEO_RETRY_ATTEMPTS,
)

from .validation import (
    ALPHA_TRANSPARENCY_MODELS,
    DEFAULT_ANALYSIS_MODEL,
    DEFAULT_DECISION_MODEL,
    DEFAULT_MODEL,
    DEFAULT_VIDEO_MODEL,
    DEPRECATED_ANALYSIS_ALIASES,
    DEPRECATED_MODEL_ALIASES,
    DEPRECATED_VIDEO_ALIASES,
    DIRECT_UPSCALE_MODELS,
    DIRECT_UPSCALE_TIERS,
    IMAGE_SIZE_PIXELS,
    MIN_8K_UPSCALE_AREA_PX,
    MIN_8K_UPSCALE_LONG_EDGE_PX,
    MODEL_THINKING_LEVELS,
    NO_TEMPERATURE_MODELS,
    RETIRED_MODEL_DATES,
    RETIRED_MODELS,
    RETIRED_VIDEO_MODELS,
    SDK_IMAGE_SIZE_VALUES,
    SDK_VIDEO_RESOLUTIONS,
    UPSCALE_FACTORS,
    UPSCALE_SHORTFALL_TOLERANCE,
    VIDEO_MIME_TYPES,
    is_youtube_url,
    price_change_note,
    supported_aspect_ratios,
    supported_image_sizes,
    token_rates,
)

if TYPE_CHECKING:
    from google.genai import types

logger = logging.getLogger(__name__)

# Per-1M-token rates of gemini-3.6-flash and gemini-3.8-flash before their
# announced increase (see PRICE_INCREASES in validation.py).
FLASH_BASE_RATES = {"input": 0.75, "output": 3.75}

# Backends. The Gemini API is selected by an API key; Vertex AI by a
# Google Cloud project with Application Default Credentials.
BACKEND_GEMINI_API = "gemini_api"
BACKEND_VERTEX_AI = "vertex_ai"

# The current Gemini image and text models are served from this Vertex AI
# location. Regional endpoints return 404 for them.
DEFAULT_VERTEX_LOCATION = "global"

# The retry policy and the per-attempt HTTP timeouts live in
# pixelforge_mcp.timeouts, next to the tool timeouts derived from them.

# A chosen aspect ratio within this factor of the source shape needs no warning.
ASPECT_RATIO_TOLERANCE = 1.05

UPSCALE_INSTRUCTION = (
    "Upscale this image to a higher resolution. Reproduce it exactly: the "
    "same composition, subjects, colors, lighting, text, and framing. Only "
    "add fine detail and sharpness. Do not add, remove, move, or restyle "
    "anything."
)

MASK_INSTRUCTION = (
    "The second image is a mask for the first image: white areas mark the "
    "region to change, black areas must stay exactly as they are."
)

# Mode-specific instructions for advanced_edit. {prompt} is the user's text.
EDIT_MODE_INSTRUCTIONS: Dict[str, str] = {
    "inpaint_removal": (
        "Remove the following from the image: {prompt}. Fill the vacated "
        "area so it blends seamlessly with the surroundings. Keep "
        "everything else exactly as it is."
    ),
    "inpaint_insertion": (
        "Add the following to the image: {prompt}. Integrate it naturally "
        "with matching lighting, perspective, scale, and shadows. Keep "
        "everything else exactly as it is."
    ),
    "outpaint": (
        "Extend the image beyond its current borders, continuing the scene "
        "naturally and consistently. {prompt}. Keep the original content "
        "unchanged in the center."
    ),
    "background_swap": (
        "Replace the background with: {prompt}. Keep the main subject "
        "exactly as it is, with clean edges and lighting that matches the "
        "new background."
    ),
    "style_transfer": (
        "Re-render the image in this style: {prompt}. Preserve the "
        "composition, subjects, and layout."
    ),
    "product_image": (
        "Create a professional product photograph of the main subject: "
        "{prompt}. Keep the product's shape, colors, labels, and "
        "proportions exactly as shown."
    ),
}

GENERATIVE_UPSCALE_WARNING = (
    "Generative upscale re-renders the image with a Gemini image model, so "
    "fine details can differ from the source. For exact pixel scaling use "
    "transform_image(operation='resize')."
)

MASK_GUIDANCE_WARNING = (
    "The mask guides the model semantically; the edited region is not " "pixel-exact."
)

OPAQUE_RESPONSE_WARNING = (
    "A transparent background was requested, but the image the model returned "
    "has no transparent pixels, so the saved file is opaque. The call was "
    "billed; retrying may give a different result."
)

PREVIEW_DECODE_WARNING = (
    "The model's preview image could not be decoded, so only the SVG was saved."
)

DEFAULT_ANALYSIS_PROMPT = (
    "Describe this image in detail, including objects, "
    "colors, composition, and mood."
)

OCR_PROMPT = (
    "Extract all visible text from this image. "
    "Return the result as a JSON object with these fields:\n"
    '- "text": the full extracted text as a single string\n'
    '- "blocks": a list of text blocks, each with "text" and '
    '"confidence" (high/medium/low)\n'
    "Return ONLY valid JSON, no markdown."
)

DETECT_OBJECTS_PROMPT_TEMPLATE = (
    "Detect {target} in this image. For each object found, return "
    "a JSON array where each element has:\n"
    '- "label": the object class name\n'
    '- "box_2d": [y_min, x_min, y_max, x_max] normalized to '
    "0-1000 scale\n"
    '- "confidence": "high", "medium", or "low"\n'
    "Return ONLY valid JSON, no markdown."
)

OPTIMIZE_PROMPT_TEMPLATE = (
    "You are an expert at writing prompts for AI image generation. "
    "Enhance the following prompt to produce better, more detailed "
    "images. Add specific details about:\n"
    "- Lighting and atmosphere\n"
    "- Composition and framing\n"
    "- Colors and textures\n"
    "- Style and artistic technique\n"
    "- Camera angle or perspective\n\n"
    "{style_instruction}"
    "Original prompt: {prompt}\n\n"
    "Return ONLY the enhanced prompt text, nothing else. "
    "Keep it under 500 characters."
)

COMPARE_IMAGES_PROMPT = (
    "Compare these images in detail. Analyze:\n"
    "- Visual differences and similarities\n"
    "- Color, composition, and style differences\n"
    "- Quality and resolution differences\n"
    "- Content and subject matter comparison\n"
    "Provide a structured analysis."
)

# Safety presets — maps user-friendly names to SDK threshold names
SAFETY_PRESETS = {
    "strict": "BLOCK_LOW_AND_ABOVE",
    "relaxed": "BLOCK_ONLY_HIGH",
    "none": "BLOCK_NONE",
}

# Pillow format names for save()
PILLOW_FORMAT_MAP = {
    "png": "PNG",
    "jpeg": "JPEG",
    "webp": "WEBP",
}

# MIME type for each input format Pillow detects. A camera JPEG that Pillow
# reports as MPO is sent as JPEG.
DETECTED_IMAGE_MIME_TYPES = {
    "PNG": "image/png",
    "JPEG": "image/jpeg",
    "MPO": "image/jpeg",
    "WEBP": "image/webp",
}

# JPEG output quality.
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
JPEG_QUALITY = 95

# Output tiers whose renders can outlast the standard 90 s attempt. A call at
# one of these sizes gets the long budget (video timeout, VIDEO_RETRY_ATTEMPTS).
LONG_RENDER_IMAGE_SIZES = ("4K", "8K")

# Default text model for analysis and prompt optimization (not an image model)
TEXT_MODEL = DEFAULT_ANALYSIS_MODEL


def write_atomically(path: Path, write: Callable[[IO[bytes]], object]) -> None:
    """Write ``path`` through a temporary file in the same directory.

    The file appears under its final name only once ``write`` has finished,
    so a failed or abandoned write never leaves a partial file that looks
    complete. The result has the mode a plain write would give it: the mode
    of the file it replaces, otherwise 0o666 less the umask. The temporary
    name has a fixed length, so any output name that fits the file system
    can be written. Runs blocking I/O: call it from a worker thread.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        tmp_path = path.parent / f".pixelforge-{secrets.token_hex(8)}.part"
        try:
            fd = os.open(
                tmp_path,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0),
                0o666,
            )
        except FileExistsError:
            continue
        break
    try:
        with os.fdopen(fd, "wb") as handle:
            write(handle)
        try:
            existing_mode = stat.S_IMODE(path.stat().st_mode)
        except FileNotFoundError:
            pass
        else:
            os.chmod(tmp_path, existing_mode)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def detected_image_mime_type(data: bytes) -> Tuple[str, Tuple[int, int]]:
    """MIME type and size of an encoded image, from its content.

    Pillow reads only the header here; nothing is decoded.
    """
    with Image.open(BytesIO(data)) as im:
        fmt = im.format or ""
        size = im.size
    mime = DETECTED_IMAGE_MIME_TYPES.get(fmt) or Image.MIME.get(fmt)
    if mime is None:
        raise ValueError(f"Unsupported image format: {fmt or 'unknown'}")
    return mime, size


class PreviewDecodeError(ValueError):
    """The model's SVG preview bytes are not a readable image."""


class ReturnedImageError(ValueError):
    """An image of a multi-image response cannot be decoded; none was saved."""


# Pillow modes the PNG encoder writes as they are; others are converted first.
PNG_WRITABLE_MODES = frozenset({"1", "L", "LA", "I", "I;16", "P", "RGB", "RGBA"})


@dataclass
class GenerationResult:
    """Result from image generation/editing/analysis."""

    success: bool
    output: str
    error: Optional[str] = None
    image_paths: Optional[List[str]] = None
    data: Optional[Dict[str, Any]] = None


class ImagenAPIClient:
    """Client for image generation via google-genai SDK.

    All methods use the google-genai SDK directly via generate_content
    (Gemini image and text models). Requests go to the Gemini API with an
    API key, or to Vertex AI with a Google Cloud project and Application
    Default Credentials.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        api_key: Optional[str] = None,
        log_images: bool = False,
        backend: Optional[str] = None,
        project_id: Optional[str] = None,
        location: Optional[str] = None,
        http_timeout_sec: float = DEFAULT_HTTP_TIMEOUT_SEC,
        video_http_timeout_sec: float = DEFAULT_VIDEO_HTTP_TIMEOUT_SEC,
    ):
        self.model_name = model_name
        self.api_key = api_key
        self.log_images = log_images
        self.project_id = project_id or os.getenv("GOOGLE_CLOUD_PROJECT")
        self.location = (
            location or os.getenv("GOOGLE_CLOUD_LOCATION") or DEFAULT_VERTEX_LOCATION
        )
        self.backend = backend or self._detect_backend()
        self.http_timeout_sec = http_timeout_sec
        self.video_http_timeout_sec = video_http_timeout_sec
        self._genai_client: Optional[Any] = None
        self._video_client: Optional[Any] = None

    def _resolved_api_key(self) -> Optional[str]:
        return (
            self.api_key
            or os.getenv("GOOGLE_API_KEY")
            or os.getenv("GOOGLE_GENERATIVE_AI_API_KEY")
            or os.getenv("GEMINI_API_KEY")
        )

    def _detect_backend(self) -> str:
        """Pick the backend from the project, the API key, and SDK switches.

        Vertex AI needs a project. It is chosen when no API key is set, or
        when GOOGLE_GENAI_USE_VERTEXAI / GOOGLE_GENAI_USE_ENTERPRISE is on.
        """
        if self.project_id and (
            prefer_vertex_from_env() or not self._resolved_api_key()
        ):
            return BACKEND_VERTEX_AI
        return BACKEND_GEMINI_API

    @staticmethod
    def _http_options(
        api_version: Optional[str] = None,
        *,
        timeout_sec: float = DEFAULT_HTTP_TIMEOUT_SEC,
        attempts: int = RETRY_ATTEMPTS,
    ) -> Any:
        """Bound each attempt and retry transient errors with backoff.

        ``HttpOptions.timeout`` is in milliseconds and applies to each
        attempt; a timed-out attempt is retried like a 5xx, so one call
        takes at most ``attempts`` timeouts plus the backoff between them.
        """
        from google.genai import types

        kwargs: Dict[str, Any] = {
            "timeout": int(timeout_sec * 1000),
            "retry_options": types.HttpRetryOptions(
                attempts=attempts,
                initial_delay=RETRY_INITIAL_DELAY,
                max_delay=RETRY_MAX_DELAY,
                exp_base=RETRY_EXP_BASE,
                jitter=RETRY_JITTER,
                http_status_codes=RETRY_STATUS_CODES,
            ),
        }
        if api_version is not None:
            kwargs["api_version"] = api_version
        return types.HttpOptions(**kwargs)

    def _beta_api_version(self) -> Optional[str]:
        """Return 'v1beta' on the Gemini Developer API, or None on Vertex AI.

        google-genai 3.x defaults the Gemini Developer API to v1, while
        endpoints such as Decisions, Interactions, and Nano Banana 3 beta
        image fields (background, task, 8K, custom WxH, image_metadata) are
        served on v1beta (and on Vertex AI through its default project/location
        prefix).
        """
        if self.backend == BACKEND_GEMINI_API:
            return "v1beta"
        return None

    def _nb3_http_options(
        self, *, long_timeout: bool = False, beta: bool = True
    ) -> Any:
        """Per-call HttpOptions for Nano Banana 3 v1beta / long-running tasks.

        ``beta=False`` keeps the SDK's default API version for a request that
        needs no beta field but still needs the long budget.
        """
        timeout_sec = (
            max(self.http_timeout_sec, self.video_http_timeout_sec)
            if long_timeout
            else self.http_timeout_sec
        )
        return self._http_options(
            api_version=self._beta_api_version() if beta else None,
            timeout_sec=timeout_sec,
            attempts=self._render_attempts(long_timeout),
        )

    @staticmethod
    def _render_attempts(long_render: bool) -> int:
        """Attempts one render gets: the same number its HttpOptions carry."""
        return VIDEO_RETRY_ATTEMPTS if long_render else RETRY_ATTEMPTS

    @staticmethod
    def _sdk_background(background: Optional[str]) -> Optional[Any]:
        """Map a tool-facing background mode string to types.Background."""
        if not background:
            return None
        from google.genai import types

        return getattr(types.Background, background.upper(), None)

    def _vertex_png_output_options(self) -> Optional[Any]:
        """Request PNG output via image_output_options on Vertex AI only.

        The SDK rejects image_output_options in Gemini Developer API mode.
        """
        if self.backend != BACKEND_VERTEX_AI:
            return None
        from google.genai import types

        return types.ImageConfigImageOutputOptions(mime_type="image/png")

    def _build_genai_client(self, http_options: Any) -> Any:
        """Create a google-genai client for the active backend."""
        from google import genai

        if self.backend == BACKEND_VERTEX_AI:
            if not self.project_id:
                raise ValueError(
                    "Vertex AI backend selected but no project is "
                    "configured. Set GOOGLE_CLOUD_PROJECT, and "
                    "GOOGLE_APPLICATION_CREDENTIALS for a service account."
                )
            return genai.Client(
                vertexai=True,
                project=self.project_id,
                location=self.location,
                http_options=http_options,
            )
        api_key = self._resolved_api_key()
        if not api_key:
            raise ValueError(
                "No credentials found. Set GOOGLE_API_KEY for the "
                "Gemini API, or GOOGLE_CLOUD_PROJECT with Application "
                "Default Credentials for Vertex AI."
            )
        # vertexai=False pins the Gemini API. Left unset, the SDK
        # reads GOOGLE_GENAI_USE_VERTEXAI / GOOGLE_GENAI_USE_ENTERPRISE
        # and would send the API key to Vertex AI instead.
        return genai.Client(
            vertexai=False,
            api_key=api_key,
            http_options=http_options,
        )

    def _get_genai_client(self) -> Any:
        """Get or create the client for image, text and decision requests."""
        if self._genai_client is None:
            self._genai_client = self._build_genai_client(
                self._http_options(timeout_sec=self.http_timeout_sec)
            )
        return self._genai_client

    def _get_video_client(self) -> Any:
        """Get or create the client for video (Interactions) requests.

        A separate client because ``interactions.create`` takes no per-call
        retry setting: video attempts run for minutes and each may be
        billed, so this client tries at most VIDEO_RETRY_ATTEMPTS times.
        """
        if self._video_client is None:
            self._video_client = self._build_genai_client(
                self._http_options(
                    timeout_sec=self.video_http_timeout_sec,
                    attempts=VIDEO_RETRY_ATTEMPTS,
                )
            )
        return self._video_client

    async def aclose(self) -> None:
        """Close the google-genai clients that were created. Safe to call twice.

        Each ``genai.Client`` holds an async and a sync HTTP client, and
        neither close covers the other, so both run. A client that was never
        created is skipped, so closing needs no credentials. A failed close is
        logged and the remaining clients are still closed.
        """
        clients = [c for c in (self._genai_client, self._video_client) if c is not None]
        self._genai_client = None
        self._video_client = None
        for client in clients:
            try:
                await client.aio.aclose()
            except Exception as e:
                logger.warning("Closing the async google-genai client failed: %s", e)
            try:
                client.close()
            except Exception as e:
                logger.warning("Closing the sync google-genai client failed: %s", e)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _retired_model_error(model: str) -> Optional["GenerationResult"]:
        """Return a failed result if the model was retired, else None."""
        replacement = RETIRED_MODELS.get(model)
        if replacement is None:
            return None
        retired_on = RETIRED_MODEL_DATES.get(model, "2026-08-17")
        return GenerationResult(
            success=False,
            output="",
            error=(
                f"Model '{model}' was retired by Google on {retired_on} and is "
                "no longer served by the Gemini API. "
                f"Use '{replacement}' instead (quality='balanced')."
            ),
        )

    @staticmethod
    def _resolve_deprecated_alias(model: str) -> Tuple[str, Optional[str]]:
        """Map a shut-down preview ID to its stable replacement.

        Returns the model to call and a warning when it was rewritten.
        """
        replacement = DEPRECATED_MODEL_ALIASES.get(model)
        if replacement is None:
            return model, None
        return replacement, (
            f"Model '{model}' was retired by Google on 2026-06-25. "
            f"Using '{replacement}' instead. "
            f"Update your configuration to use '{replacement}' directly."
        )

    @staticmethod
    def _resolve_analysis_alias(model: Optional[str]) -> Tuple[str, Optional[str]]:
        """Map a deprecated analysis/text model ID to its active replacement."""
        chosen = model or TEXT_MODEL
        replacement = DEPRECATED_ANALYSIS_ALIASES.get(chosen)
        if replacement is None:
            return chosen, None
        return replacement, (
            f"Model '{chosen}' is deprecated or retired. "
            f"Using '{replacement}' instead. "
            f"Update your configuration to use '{replacement}' directly."
        )

    @staticmethod
    def _retired_video_model_error(model: str) -> Optional["GenerationResult"]:
        """Return a failed result if a retired Veo or preview video ID is used."""
        replacement = RETIRED_VIDEO_MODELS.get(model)
        if replacement is None:
            return None
        return GenerationResult(
            success=False,
            output="",
            error=(
                f"Video model '{model}' was retired by Google and Veo "
                "models.generate_videos endpoints are shut down. "
                f"Use '{replacement}' via generate_video / edit_video instead."
            ),
        )

    @staticmethod
    def _resolve_video_alias(model: Optional[str]) -> Tuple[str, Optional[str]]:
        """Map deprecated Omni video model aliases to gemini-omni-1.2-flash."""
        chosen = model or DEFAULT_VIDEO_MODEL
        replacement = DEPRECATED_VIDEO_ALIASES.get(chosen)
        if replacement is None:
            return chosen, None
        return replacement, (
            f"Video model '{chosen}' is deprecated. "
            f"Using '{replacement}' instead. "
            f"Update your configuration to use '{replacement}' directly."
        )

    @staticmethod
    def _build_thinking_config(
        thinking_level: Optional[str] = None,
        thinking_budget: Optional[int] = None,
    ) -> Optional[Any]:
        """Build SDK ThinkingConfig from thinking_level or thinking_budget."""
        from google.genai import types

        if thinking_level:
            enum_val = getattr(types.ThinkingLevel, thinking_level.upper(), None)
            if enum_val is not None:
                return types.ThinkingConfig(thinking_level=enum_val)
        if thinking_budget is not None and thinking_budget > 0:
            return types.ThinkingConfig(thinking_budget=thinking_budget)
        return None

    @staticmethod
    def _build_image_grounding_tools(grounding: Optional[str]) -> Optional[List[Any]]:
        """Build GoogleSearch Tool list for 'web' or 'web_and_image' grounding."""
        if not grounding:
            return None
        from google.genai import types

        if grounding == "web_and_image":
            search_types = types.SearchTypes(
                web_search=types.WebSearch(),
                image_search=types.ImageSearch(),
            )
        else:
            search_types = types.SearchTypes(web_search=types.WebSearch())
        return [types.Tool(google_search=types.GoogleSearch(search_types=search_types))]

    @staticmethod
    def _extract_grounding_sources(response: Any) -> List[Dict[str, str]]:
        """Extract web and image grounding citations from a response."""
        sources: List[Dict[str, str]] = []
        candidates = getattr(response, "candidates", None)
        if not isinstance(candidates, (list, tuple)) or not candidates:
            return sources
        metadata = getattr(candidates[0], "grounding_metadata", None)
        if metadata is None:
            return sources
        chunks = getattr(metadata, "grounding_chunks", None)
        if not isinstance(chunks, (list, tuple)):
            return sources
        for chunk in chunks:
            web = getattr(chunk, "web", None)
            if web is not None:
                uri = getattr(web, "uri", None)
                title = getattr(web, "title", None)
                if isinstance(uri, str) and uri:
                    entry: Dict[str, str] = {"type": "web", "uri": uri}
                    if isinstance(title, str) and title:
                        entry["title"] = title
                    sources.append(entry)
            img = getattr(chunk, "image", None)
            if img is not None:
                uri = getattr(img, "image_uri", None) or getattr(
                    img, "source_uri", None
                )
                title = getattr(img, "title", None)
                if isinstance(uri, str) and uri:
                    img_entry: Dict[str, str] = {"type": "image", "uri": uri}
                    if isinstance(title, str) and title:
                        img_entry["title"] = title
                    sources.append(img_entry)
        return sources

    @staticmethod
    def _build_video_part(reference_video: str) -> Any:
        """Build a Part for a local video file or YouTube https URL.

        Reads the whole file: call it from a worker thread.
        """
        from google.genai import types

        if is_youtube_url(reference_video):
            return types.Part.from_uri(
                file_uri=reference_video,
                mime_type="video/mp4",
            )
        video_path = Path(reference_video)
        mime_type = VIDEO_MIME_TYPES.get(video_path.suffix.lower(), "video/mp4")
        return types.Part.from_bytes(
            data=video_path.read_bytes(),
            mime_type=mime_type,
        )

    @staticmethod
    def _build_safety_settings(
        safety_setting: Optional[str],
    ) -> Optional[List["types.SafetySetting"]]:
        """Convert preset string to SDK SafetySetting objects."""
        if not safety_setting or not safety_setting.startswith("preset:"):
            return None

        from google.genai import types

        preset_name = safety_setting[len("preset:") :]
        threshold_name = SAFETY_PRESETS.get(preset_name)
        if not threshold_name:
            return None

        threshold = getattr(types.HarmBlockThreshold, threshold_name, None)
        if not threshold:
            return None

        categories = [
            types.HarmCategory.HARM_CATEGORY_HARASSMENT,
            types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
            types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
            types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
        ]
        return [
            types.SafetySetting(category=cat, threshold=threshold) for cat in categories
        ]

    @staticmethod
    def _check_safety_block(response: Any) -> Optional["GenerationResult"]:
        """Check response for safety blocks; return a failed result or None."""
        try:
            feedback = getattr(response, "prompt_feedback", None)
            if feedback is None:
                return None
            block_reason = getattr(feedback, "block_reason", None)
            if block_reason is None:
                return None
            return GenerationResult(
                success=False,
                output="",
                error=f"Content blocked by safety filter: {block_reason}",
            )
        except Exception:
            return None

    @staticmethod
    def _is_timeout(e: BaseException) -> bool:
        """True for an HTTP timeout from the SDK's transport, or TimeoutError.

        Matched by class name, as google-genai's own retry code does, so the
        check covers httpx2 (what google-genai 3.x uses) and httpx without
        importing either.
        """
        if isinstance(e, TimeoutError):
            return True
        return "TimeoutException" in {c.__name__ for c in type(e).__mro__}

    @staticmethod
    def _classify_error(e: Exception, attempts: int = RETRY_ATTEMPTS) -> str:
        """Return a user-friendly error message for common API errors.

        google-genai raises ClientError/ServerError carrying ``code`` (HTTP
        status), ``status`` (API status name) and ``message`` (the API's
        own text); plain exceptions are matched on their text. The original
        text is kept so a quota or permission problem stays visible.
        ``attempts`` is how many times the failed call was tried, which
        differs for video requests (VIDEO_RETRY_ATTEMPTS).
        """
        code = getattr(e, "code", None)
        status = str(getattr(e, "status", None) or "")
        detail = str(getattr(e, "message", None) or e).strip()
        lower = f"{status} {detail}".lower()

        if ImagenAPIClient._is_timeout(e):
            return (
                "Request to Google timed out: every attempt reached the "
                f"per-attempt limit ({HTTP_TIMEOUT_ENV}, or "
                f"{VIDEO_HTTP_TIMEOUT_ENV} for video) and the retries ran out. "
                "The request may still have been processed and billed; check "
                "the output directory before retrying."
            )
        if code == 429 or "resource_exhausted" in lower:
            return (
                f"Rate limit exceeded after {attempts} attempts "
                f"({status or 'RESOURCE_EXHAUSTED'}): {detail[:300]} If this "
                "persists or the quota limit is 0, the project needs a quota "
                "increase; retrying will not help."
            )
        if code == 403 or "permission_denied" in lower:
            return (
                f"Permission denied ({status or 'PERMISSION_DENIED'}): "
                f"{detail[:300]} On Vertex AI, enable the Vertex AI API on the "
                "project and grant the identity roles/aiplatform.user. With an "
                "API key, check the key and that the Generative Language API "
                "is enabled."
            )
        if "publisher model" in lower and "not found" in lower:
            if "/locations/global/" in lower:
                return (
                    f"{detail} The model ID is unknown or retired on Vertex AI "
                    "(call list_available_models for current IDs), or the "
                    "project cannot access it yet."
                )
            return (
                f"{detail} The current Gemini image and text models are served "
                "from the 'global' Vertex AI location; set "
                "GOOGLE_CLOUD_LOCATION=global."
            )
        if "api key not valid" in lower or "api_key_invalid" in lower:
            return f"Invalid API key: {detail[:300]}"
        if code == 400 or "invalid_argument" in lower:
            return f"Invalid request ({status or 'INVALID_ARGUMENT'}): {detail[:300]}"
        if code:
            prefix = " ".join(str(part) for part in (code, status) if part)
            return f"{prefix}: {detail}"
        return detail

    @staticmethod
    def _extract_images(response: Any) -> Tuple[List[Image.Image], Optional[str]]:
        """Return non-thought raster images in a response, or the reason none came back.

        A response can carry no candidates, a candidate without content,
        or content whose parts are None (for example when generation was
        stopped by an image safety filter). Interim thought images
        (``part.thought == True``) and SVG parts are skipped.
        """
        candidate = response.candidates[0] if response.candidates else None
        content = getattr(candidate, "content", None) if candidate else None
        parts = getattr(content, "parts", None) or []

        images: List[Image.Image] = []
        undecodable = 0
        for part in parts:
            if getattr(part, "thought", None) is True:
                continue
            inline = getattr(part, "inline_data", None)
            if inline and inline.data:
                mime = getattr(inline, "mime_type", None)
                if isinstance(mime, str) and "svg" in mime.lower():
                    continue
                try:
                    images.append(Image.open(BytesIO(inline.data)))
                except UnidentifiedImageError:
                    undecodable += 1
        if images:
            return images, None

        finish = getattr(candidate, "finish_reason", None) if candidate else None
        finish_name = getattr(finish, "name", None)
        if not isinstance(finish_name, str):
            finish_name = str(finish) if isinstance(finish, str) else "unknown"
        if candidate is None:
            finish_name = "no candidates"
        reason = f"No image returned (finish_reason={finish_name})"
        if undecodable:
            reason += f"; {undecodable} undecodable image part(s)"
        for part in parts:
            if getattr(part, "thought", None) is True:
                continue
            text = getattr(part, "text", None)
            if text:
                reason += f": {text.strip()[:200]}"
                break
        return [], reason

    @staticmethod
    def _extract_svg_and_preview(
        response: Any,
    ) -> Tuple[Optional[bytes], Optional[bytes], Optional[str]]:
        """Extract (svg_bytes, preview_png_bytes, error_reason) from SVG_LAYERING.

        Inspects ``part.inline_data.mime_type`` directly so SVG XML bytes are
        never passed to Pillow. Skips ``part.thought`` parts.
        """
        candidate = response.candidates[0] if response.candidates else None
        content = getattr(candidate, "content", None) if candidate else None
        parts = getattr(content, "parts", None) or []

        svg_bytes: Optional[bytes] = None
        preview_bytes: Optional[bytes] = None
        for part in parts:
            if getattr(part, "thought", None) is True:
                continue
            inline = getattr(part, "inline_data", None)
            if not inline or not inline.data:
                continue
            raw = (
                bytes(inline.data)
                if isinstance(inline.data, (bytes, bytearray))
                else str(inline.data).encode("utf-8")
            )
            mime_raw = getattr(inline, "mime_type", None)
            mime = mime_raw.lower() if isinstance(mime_raw, str) else ""
            if "svg" in mime:
                if svg_bytes is None:
                    svg_bytes = raw
            elif mime.startswith("image/") or raw.startswith(PNG_SIGNATURE):
                if preview_bytes is None:
                    preview_bytes = raw

        if svg_bytes is not None or preview_bytes is not None:
            return svg_bytes, preview_bytes, None

        finish = getattr(candidate, "finish_reason", None) if candidate else None
        finish_name = getattr(finish, "name", None)
        if not isinstance(finish_name, str):
            finish_name = str(finish) if isinstance(finish, str) else "unknown"
        if candidate is None:
            finish_name = "no candidates"
        reason = f"No SVG or preview image returned (finish_reason={finish_name})"
        for part in parts:
            if getattr(part, "thought", None) is True:
                continue
            text = getattr(part, "text", None)
            if text:
                reason += f": {text.strip()[:200]}"
                break
        return None, None, reason

    @staticmethod
    def _sdk_image_size(image_size: Optional[str]) -> Optional[str]:
        """Map a tool-facing size (e.g. 0.5K) to the value the API expects."""
        if image_size is None:
            return None
        return SDK_IMAGE_SIZE_VALUES.get(image_size, image_size)

    @staticmethod
    def _ratio_value(ratio: str) -> float:
        w, h = ratio.split(":")
        return int(w) / int(h)

    @staticmethod
    def _nearest_aspect_ratio(
        width: int, height: int, model: Optional[str] = None
    ) -> str:
        """Pick the ratio closest to an image's shape among those the model honours.

        Distances are compared in log space so wide and tall sources are
        treated alike. Models without panoramic support get the nearest
        standard ratio; unknown models may use any ratio.
        """
        if width <= 0 or height <= 0:
            return "1:1"
        target = math.log(width / height)
        best = "1:1"
        best_diff = float("inf")
        for ratio in supported_aspect_ratios(model):
            diff = abs(math.log(ImagenAPIClient._ratio_value(ratio)) - target)
            if diff < best_diff:
                best, best_diff = ratio, diff
        return best

    @staticmethod
    def _aspect_ratio_warning(
        width: int, height: int, ratio: str, model: str
    ) -> Optional[str]:
        """Warn when the chosen ratio differs from the source shape."""
        if width <= 0 or height <= 0:
            return None
        source = math.log(width / height)
        drift = abs(math.log(ImagenAPIClient._ratio_value(ratio)) - source)
        if drift <= math.log(ASPECT_RATIO_TOLERANCE):
            return None
        return (
            f"Source is {width}x{height}; {model} renders at {ratio}, the "
            "nearest ratio it supports, so the output shape differs from the "
            "source."
        )

    @staticmethod
    def _size_tier_for_edge(long_edge: int) -> str:
        """Smallest 1K/2K/4K tier whose longest edge covers ``long_edge``."""
        tiers = ("1K", "2K", "4K")
        for tier in tiers:
            if long_edge <= IMAGE_SIZE_PIXELS[tier]:
                return tier
        return tiers[-1]

    @staticmethod
    def _save_raw_bytes(data: bytes, output_path: Path) -> int:
        """Write raw bytes atomically in a worker thread and return byte count."""
        write_atomically(output_path, lambda fh: fh.write(data))
        return len(data)

    @staticmethod
    def _has_transparency(image: Image.Image) -> bool:
        """True when the image has a transparent or translucent pixel.

        A palette or colour-key PNG carries its transparency outside the
        pixel bands, so it is expanded to RGBA first. Reads every pixel of
        the alpha band: call from a worker thread.
        """
        if "transparency" in image.info:
            image = image.convert("RGBA")
        if "A" not in image.getbands():
            return False
        # A single band, so Pillow returns one (min, max) pair.
        lowest, _ = cast("Tuple[int, int]", image.getchannel("A").getextrema())
        return lowest < 255

    async def _background_found(
        self, image: Image.Image, requested: Optional[str]
    ) -> Tuple[Optional[str], Optional[str]]:
        """The background mode to report for a returned image, and a warning.

        The model may ignore ``background="transparent"`` and send an opaque
        image; the result then reports ``opaque`` with a warning instead of
        claiming transparency the file does not have. Other modes are
        reported as requested.
        """
        if requested != "transparent":
            return requested, None
        if await asyncio.to_thread(self._has_transparency, image):
            return requested, None
        return "opaque", OPAQUE_RESPONSE_WARNING

    @classmethod
    def _save_png_preview(cls, data: bytes, output_path: Path) -> None:
        """Write a preview as PNG, re-encoding it when the model sent another format.

        PNG bytes are copied as they are. Anything else is decoded first and
        converted to a mode PNG can hold (a CMYK JPEG becomes RGB); bytes that
        cannot be decoded raise PreviewDecodeError before anything is written,
        while a failure to write the file propagates as it is.

        Blocking I/O and encoding: call from a worker thread.
        """
        if data.startswith(PNG_SIGNATURE):
            cls._save_raw_bytes(data, output_path)
            return
        try:
            source = Image.open(BytesIO(data))
            source.load()
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as e:
            raise PreviewDecodeError(str(e)) from e
        with source:
            image: Image.Image = source
            if source.mode not in PNG_WRITABLE_MODES:
                image = source.convert("RGBA" if "A" in source.getbands() else "RGB")
            cls._save_image(image, output_path, "png")

    @classmethod
    def _save_multi_images_sync(
        cls,
        images: Sequence[Image.Image],
        output_paths: Sequence[Path],
        suffix_prefix: str,
        model: str,
        index_key: str,
    ) -> List[str]:
        """Save extracted images into pre-claimed paths without clobbering extras.

        Every image is decoded before the first file is written, so a
        truncated later image raises ReturnedImageError with nothing on disk;
        a write that fails after that removes the files this call already
        wrote, so a failed call leaves no orphans and the retry finds its
        names free. Pillow reads lazily, which is why the decode is explicit.

        Blocking I/O and encoding: call from a worker thread.
        """
        ready: List[Image.Image] = []
        for idx, source in enumerate(images):
            try:
                source.load()
                image = source
                if source.mode not in PNG_WRITABLE_MODES:
                    image = source.convert(
                        "RGBA" if "A" in source.getbands() else "RGB"
                    )
            except (
                OSError,
                SyntaxError,
                ValueError,
                Image.DecompressionBombError,
            ) as e:
                raise ReturnedImageError(
                    f"Image {idx + 1} of {len(images)} from the model could not "
                    f"be decoded ({e}); nothing was saved"
                ) from e
            ready.append(image)

        written: List[Path] = []
        base = output_paths[0]
        stem = base.stem.removesuffix(f"{suffix_prefix}0")
        try:
            for idx, img in enumerate(ready):
                if idx < len(output_paths):
                    target = output_paths[idx]
                else:
                    target = base.parent / f"{stem}{suffix_prefix}{idx}.png"
                    while target.exists():
                        target = (
                            base.parent
                            / f"{stem}{suffix_prefix}{idx}_{secrets.token_hex(3)}.png"
                        )
                cls._save_image(
                    img,
                    target,
                    "png",
                    {"model": model, index_key: idx},
                )
                written.append(target)
        except BaseException:
            for path in written:
                with contextlib.suppress(OSError):
                    path.unlink()
            raise
        return [str(path) for path in written]

    @classmethod
    async def _save_multi_images(
        cls,
        images: Sequence[Image.Image],
        output_paths: Sequence[Path],
        suffix_prefix: str,
        model: str,
        index_key: str,
    ) -> List[str]:
        """Save extracted images in a worker thread without blocking the event loop."""
        return await asyncio.to_thread(
            cls._save_multi_images_sync,
            images,
            output_paths,
            suffix_prefix,
            model,
            index_key,
        )

    @staticmethod
    def _load_tagged_image_part(
        path: Path | str, reference_type: str
    ) -> Tuple[Any, Tuple[int, int]]:
        """Read a local image as a Part tagged with ImageMetadata.reference_type.

        Reads the whole file: call from a worker thread.
        """
        from google.genai import types

        data = Path(path).read_bytes()
        mime_type, size = detected_image_mime_type(data)
        ref_enum = getattr(types.ImageReferenceType, reference_type.upper())
        part = types.Part(
            inline_data=types.Blob(data=data, mime_type=mime_type),
            image_metadata=types.ImageMetadata(reference_type=ref_enum),
        )
        return part, size

    @staticmethod
    def _save_image(
        image: Image.Image,
        output_path: Path,
        output_format: str = "png",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Encode a PIL Image once, with its metadata, and write it.

        PNG carries each metadata value as a ``pixelforge:<key>`` text
        chunk; JPEG and WEBP carry the prompt as EXIF ImageDescription (270)
        and the model as Software (305). JPEG is saved at quality 95. The
        file is written atomically. Encoding is CPU-bound: call this from a
        worker thread.
        """
        pillow_format = PILLOW_FORMAT_MAP.get(output_format, "PNG")

        save_kwargs: Dict[str, Any] = {"format": pillow_format}
        if pillow_format == "JPEG":
            if image.mode in ("RGBA", "LA", "PA"):
                bg = Image.new("RGB", image.size, (255, 255, 255))
                bg.paste(image, mask=image.split()[-1])
                image = bg
            elif image.mode not in ("RGB", "L", "CMYK"):
                image = image.convert("RGB")
            save_kwargs["quality"] = JPEG_QUALITY
        if metadata:
            if pillow_format == "PNG":
                png_info = PngInfo()
                for key, value in metadata.items():
                    if value is not None:
                        png_info.add_text(f"pixelforge:{key}", str(value))
                save_kwargs["pnginfo"] = png_info
            else:
                exif = Image.Exif()
                if metadata.get("prompt") is not None:
                    exif[270] = str(metadata["prompt"])
                if metadata.get("model") is not None:
                    exif[305] = f"PixelForge MCP ({metadata['model']})"
                save_kwargs["exif"] = exif

        write_atomically(output_path, lambda fh: image.save(fh, **save_kwargs))

    @staticmethod
    def _load_image_part(path: Path | str) -> Tuple[Any, Tuple[int, int]]:
        """Read a local image as an SDK Part, with its size in pixels.

        The original bytes are sent; the MIME type comes from the format
        Pillow detects, not the file suffix. Reads the whole file: call it
        from a worker thread.
        """
        from google.genai import types

        data = Path(path).read_bytes()
        mime_type, size = detected_image_mime_type(data)
        return types.Part.from_bytes(data=data, mime_type=mime_type), size

    @classmethod
    async def _image_parts(
        cls, paths: Sequence[Path | str]
    ) -> List[Tuple[Any, Tuple[int, int]]]:
        """Load several images as SDK Parts in one worker thread."""
        if not paths:
            return []
        return await asyncio.to_thread(
            lambda: [cls._load_image_part(path) for path in paths]
        )

    async def _call_text_model(
        self,
        prompt: str,
        model: str = TEXT_MODEL,
        thinking_level: Optional[str] = None,
    ) -> str:
        """Call a Gemini text model and return the text response."""
        from google.genai import types

        resolved_model, _ = self._resolve_analysis_alias(model)
        client = self._get_genai_client()
        config_params: Dict[str, Any] = {
            "response_modalities": ["TEXT"],
        }
        thinking_cfg = self._build_thinking_config(thinking_level=thinking_level)
        if thinking_cfg is not None:
            config_params["thinking_config"] = thinking_cfg
        config = types.GenerateContentConfig(**config_params)
        response = await client.aio.models.generate_content(
            model=resolved_model, contents=prompt, config=config
        )

        # Check for safety blocks
        blocked = self._check_safety_block(response)
        if blocked is not None:
            raise RuntimeError(blocked.error)

        return self._extract_text_from_response(response)

    async def _analyze_with_images(
        self,
        image_paths: List[Path],
        prompt: str,
        model: Optional[str] = None,
        use_grounding: bool = False,
        thinking_level: Optional[str] = None,
    ) -> GenerationResult:
        """Analyze one or more images with a text prompt via SDK."""
        try:
            from google.genai import types

            resolved_model, alias_warning = self._resolve_analysis_alias(model)
            client = self._get_genai_client()

            # Build content: images + prompt
            content: List[Any] = [
                part for part, _ in await self._image_parts(image_paths)
            ]
            content.append(prompt)

            config_params: Dict[str, Any] = {
                "response_modalities": ["TEXT"],
            }
            if use_grounding:
                config_params["tools"] = [
                    types.Tool(google_search=types.GoogleSearch())
                ]
            thinking_cfg = self._build_thinking_config(thinking_level=thinking_level)
            if thinking_cfg is not None:
                config_params["thinking_config"] = thinking_cfg

            config = types.GenerateContentConfig(**config_params)
            response = await client.aio.models.generate_content(
                model=resolved_model, contents=content, config=config
            )

            # Check for safety blocks
            blocked = self._check_safety_block(response)
            if blocked is not None:
                return blocked

            text = self._extract_text_from_response(response)

            if text:
                data: Dict[str, Any] = {"analysis": text}
                if alias_warning:
                    data["warnings"] = [alias_warning]
                return GenerationResult(
                    success=True,
                    output=text,
                    data=data,
                )
            else:
                return GenerationResult(
                    success=False,
                    output="",
                    error="No analysis generated",
                )
        except Exception as e:
            error_msg = self._classify_error(e)
            logger.error(f"Analysis failed: {error_msg}", exc_info=True)
            return GenerationResult(success=False, output="", error=error_msg)

    @staticmethod
    def _extract_text_from_response(response: Any) -> str:
        """Extract text from a genai response, handling empty candidates."""
        if response.candidates and response.candidates[0].content.parts:
            return response.candidates[0].content.parts[0].text or ""
        return ""

    @staticmethod
    def _parse_json_from_text(text: str) -> Any:
        """Extract and parse JSON from model text output."""
        cleaned = text.strip()

        # Find the outermost JSON structure (earliest opening bracket)
        candidates = []
        for open_ch, close_ch in [("{", "}"), ("[", "]")]:
            start = cleaned.find(open_ch)
            end = cleaned.rfind(close_ch)
            if start != -1 and end > start:
                candidates.append((start, cleaned[start : end + 1]))

        # Try candidates in order of earliest start position
        candidates.sort(key=lambda c: c[0])
        for _, fragment in candidates:
            try:
                return json.loads(fragment)
            except json.JSONDecodeError:
                continue

        return None

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    async def _generate_via_sdk(
        self,
        prompt: str,
        output_path: Path,
        model: str,
        aspect_ratio: Optional[str] = None,
        temperature: Optional[float] = None,
        safety_setting: Optional[str] = None,
        image_size: Optional[str] = None,
        custom_dimensions: Optional[str] = None,
        background: Optional[str] = None,
        person_generation: Optional[str] = None,
        reference_images: Optional[List[str]] = None,
        output_format: str = "png",
        thinking_budget: Optional[int] = None,
        thinking_level: Optional[str] = None,
        grounding: Optional[str] = None,
        reference_video: Optional[str] = None,
        alias_warning: Optional[str] = None,
    ) -> GenerationResult:
        """Generate using google-genai SDK directly."""
        try:
            from google.genai import types

            client = self._get_genai_client()

            # Build ImageConfig
            image_config_params: Dict[str, Any] = {}
            if custom_dimensions:
                image_config_params["image_size"] = custom_dimensions
            else:
                if aspect_ratio:
                    image_config_params["aspect_ratio"] = aspect_ratio
                if image_size:
                    image_config_params["image_size"] = self._sdk_image_size(image_size)
            if background:
                bg_enum = self._sdk_background(background)
                if bg_enum is not None:
                    image_config_params["background"] = bg_enum
            # NOTE: person_generation is NOT passed to ImageConfig.
            # The Gemini API (generate_content) does not support it —
            # the SDK raises ValueError in _ImageConfig_to_mldev().

            # Build GenerateContentConfig
            config_params: Dict[str, Any] = {
                "response_modalities": ["IMAGE"],
            }
            temp_warning: Optional[str] = None
            if model in NO_TEMPERATURE_MODELS:
                # Nano Banana 3 rejects temperature with HTTP 400 INVALID_ARGUMENT.
                if temperature is not None and temperature != 0.7:
                    temp_warning = (
                        f"{model} does not accept 'temperature' (omitted); "
                        "use 'thinking_level' to tune quality and latency."
                    )
            elif temperature is not None:
                config_params["temperature"] = temperature
            if image_config_params:
                config_params["image_config"] = types.ImageConfig(**image_config_params)

            safety_settings = self._build_safety_settings(safety_setting)
            if safety_settings:
                config_params["safety_settings"] = safety_settings

            thinking_cfg = self._build_thinking_config(
                thinking_level=thinking_level,
                thinking_budget=thinking_budget,
            )
            if thinking_cfg is not None:
                config_params["thinking_config"] = thinking_cfg

            grounding_tools = self._build_image_grounding_tools(grounding)
            if grounding_tools is not None:
                config_params["tools"] = grounding_tools

            needs_beta = bool(background or custom_dimensions or image_size == "8K")
            long_timeout = image_size in LONG_RENDER_IMAGE_SIZES
            if needs_beta or long_timeout:
                config_params["http_options"] = self._nb3_http_options(
                    long_timeout=long_timeout
                )

            config = types.GenerateContentConfig(**config_params)

            # Build content with reference images / video
            contents: List[Any] = [
                part for part, _ in await self._image_parts(reference_images or [])
            ]
            if reference_video:
                contents.append(
                    await asyncio.to_thread(self._build_video_part, reference_video)
                )
            contents.append(prompt)

            # Call Gemini API
            response = await client.aio.models.generate_content(
                model=model, contents=contents, config=config
            )

            # Check for safety blocks
            blocked = self._check_safety_block(response)
            if blocked is not None:
                return blocked

            images, no_image_reason = self._extract_images(response)

            if images:
                reported_temp = None if model in NO_TEMPERATURE_MODELS else temperature
                effective_size = custom_dimensions or image_size
                await asyncio.to_thread(
                    self._save_image,
                    images[0],
                    output_path,
                    output_format or "png",
                    {
                        "prompt": prompt,
                        "model": model or self.model_name,
                        "aspect_ratio": None if custom_dimensions else aspect_ratio,
                        "temperature": reported_temp,
                        "timestamp": datetime.now().isoformat(),
                    },
                )
                background_found, transparency_warning = await self._background_found(
                    images[0], background
                )
                data: Dict[str, Any] = {
                    "model": model,
                    "aspect_ratio": None if custom_dimensions else aspect_ratio,
                    "temperature": reported_temp,
                    "image_size": effective_size,
                    "person_generation": None,
                    "reference_images_count": (
                        len(reference_images) if reference_images else 0
                    ),
                }
                if background:
                    data["background"] = background_found
                if thinking_level:
                    data["thinking_level"] = thinking_level
                if reference_video:
                    data["reference_video"] = reference_video
                grounding_sources = self._extract_grounding_sources(response)
                if grounding:
                    data["grounding"] = grounding
                    data["grounding_sources"] = grounding_sources
                elif grounding_sources:
                    data["grounding_sources"] = grounding_sources
                warnings: List[str] = []
                if alias_warning:
                    warnings.append(alias_warning)
                if temp_warning:
                    warnings.append(temp_warning)
                if person_generation:
                    warnings.append(
                        f"person_generation='{person_generation}' is accepted"
                        " for compatibility but is not enforced by the Gemini"
                        " API. Gemini applies built-in restrictions on"
                        " photorealistic identifiable people."
                    )
                if transparency_warning:
                    warnings.append(transparency_warning)
                if warnings:
                    data["warnings"] = warnings
                return GenerationResult(
                    success=True,
                    output=(f"Image generated successfully at {output_path}"),
                    image_paths=[str(output_path)],
                    data=data,
                )
            else:
                return GenerationResult(
                    success=False,
                    output="",
                    error=no_image_reason or "No images generated",
                )

        except Exception as e:
            error_msg = self._classify_error(
                e,
                attempts=self._render_attempts(image_size in LONG_RENDER_IMAGE_SIZES),
            )
            logger.error(f"SDK image generation failed: {error_msg}", exc_info=True)
            return GenerationResult(success=False, output="", error=error_msg)

    async def generate(
        self,
        prompt: str,
        output_path: Path,
        aspect_ratio: Optional[str] = None,
        temperature: Optional[float] = None,
        model: Optional[str] = None,
        safety_setting: Optional[str] = None,
        image_size: Optional[str] = None,
        custom_dimensions: Optional[str] = None,
        background: Optional[str] = None,
        person_generation: Optional[str] = None,
        reference_images: Optional[List[str]] = None,
        output_format: str = "png",
        thinking_budget: Optional[int] = None,
        thinking_level: Optional[str] = None,
        grounding: Optional[str] = None,
        reference_video: Optional[str] = None,
    ) -> GenerationResult:
        """Generate an image from a text prompt.

        Calls client.aio.models.generate_content(). Retired model IDs
        (see RETIRED_MODELS) return an error naming the replacement.
        Shut-down preview IDs are rewritten to their stable replacements
        with a warning.
        """
        use_model = model or self.model_name

        retired = self._retired_model_error(use_model)
        if retired is not None:
            return retired
        use_model, alias_warning = self._resolve_deprecated_alias(use_model)

        return await self._generate_via_sdk(
            prompt=prompt,
            output_path=output_path,
            model=use_model,
            aspect_ratio=aspect_ratio,
            temperature=temperature,
            safety_setting=safety_setting,
            image_size=image_size,
            custom_dimensions=custom_dimensions,
            background=background,
            person_generation=person_generation,
            reference_images=reference_images,
            output_format=output_format,
            thinking_budget=thinking_budget,
            thinking_level=thinking_level,
            grounding=grounding,
            reference_video=reference_video,
            alias_warning=alias_warning,
        )

    async def edit(
        self,
        prompt: str,
        input_path: Path,
        output_path: Path,
        temperature: Optional[float] = None,
        model: Optional[str] = None,
        output_format: str = "png",
        thinking_level: Optional[str] = None,
        grounding: Optional[str] = None,
        reference_video: Optional[str] = None,
        background: Optional[str] = None,
        image_size: Optional[str] = None,
    ) -> GenerationResult:
        """Edit an existing image with a text prompt via direct SDK."""
        use_model = model or self.model_name

        retired = self._retired_model_error(use_model)
        if retired is not None:
            return retired
        use_model, alias_warning = self._resolve_deprecated_alias(use_model)

        try:
            from google.genai import types

            client = self._get_genai_client()

            # Load input image
            input_part, _ = await asyncio.to_thread(self._load_image_part, input_path)
            contents: List[Any] = [input_part]
            if reference_video:
                contents.append(
                    await asyncio.to_thread(self._build_video_part, reference_video)
                )
            contents.append(prompt)

            # Build config
            config_params: Dict[str, Any] = {
                "response_modalities": ["IMAGE"],
            }
            temp_warning: Optional[str] = None
            if use_model in NO_TEMPERATURE_MODELS:
                if temperature is not None and temperature != 0.7:
                    temp_warning = (
                        f"{use_model} does not accept 'temperature' (omitted); "
                        "use 'thinking_level' to tune quality and latency."
                    )
            elif temperature is not None:
                config_params["temperature"] = temperature

            image_config_params: Dict[str, Any] = {}
            if image_size:
                image_config_params["image_size"] = self._sdk_image_size(image_size)
            if background:
                bg_enum = self._sdk_background(background)
                if bg_enum is not None:
                    image_config_params["background"] = bg_enum
            if image_config_params:
                config_params["image_config"] = types.ImageConfig(**image_config_params)

            thinking_cfg = self._build_thinking_config(thinking_level=thinking_level)
            if thinking_cfg is not None:
                config_params["thinking_config"] = thinking_cfg
            grounding_tools = self._build_image_grounding_tools(grounding)
            if grounding_tools is not None:
                config_params["tools"] = grounding_tools

            needs_beta = bool(background or image_size == "8K")
            long_timeout = image_size in LONG_RENDER_IMAGE_SIZES
            if needs_beta or long_timeout:
                config_params["http_options"] = self._nb3_http_options(
                    long_timeout=long_timeout
                )

            config = types.GenerateContentConfig(**config_params)

            # Call Gemini API with image + edit prompt
            response = await client.aio.models.generate_content(
                model=use_model,
                contents=contents,
                config=config,
            )

            # Check for safety blocks
            blocked = self._check_safety_block(response)
            if blocked is not None:
                return blocked

            images, no_image_reason = self._extract_images(response)

            if images:
                await asyncio.to_thread(
                    self._save_image, images[0], output_path, output_format
                )
                background_found, transparency_warning = await self._background_found(
                    images[0], background
                )
                edit_data: Dict[str, Any] = {
                    "model": use_model,
                    "temperature": (
                        None if use_model in NO_TEMPERATURE_MODELS else temperature
                    ),
                }
                if background:
                    edit_data["background"] = background_found
                if image_size:
                    edit_data["image_size"] = image_size
                if thinking_level:
                    edit_data["thinking_level"] = thinking_level
                if reference_video:
                    edit_data["reference_video"] = reference_video
                grounding_sources = self._extract_grounding_sources(response)
                if grounding:
                    edit_data["grounding"] = grounding
                    edit_data["grounding_sources"] = grounding_sources
                elif grounding_sources:
                    edit_data["grounding_sources"] = grounding_sources
                warnings: List[str] = []
                if alias_warning:
                    warnings.append(alias_warning)
                if temp_warning:
                    warnings.append(temp_warning)
                if transparency_warning:
                    warnings.append(transparency_warning)
                if warnings:
                    edit_data["warnings"] = warnings
                return GenerationResult(
                    success=True,
                    output=f"Image edited successfully at {output_path}",
                    image_paths=[str(output_path)],
                    data=edit_data,
                )
            else:
                return GenerationResult(
                    success=False,
                    output="",
                    error=no_image_reason or "No images generated",
                )

        except Exception as e:
            error_msg = self._classify_error(
                e,
                attempts=self._render_attempts(image_size in LONG_RENDER_IMAGE_SIZES),
            )
            logger.error(f"Image editing failed: {error_msg}", exc_info=True)
            return GenerationResult(success=False, output="", error=error_msg)

    # ------------------------------------------------------------------
    # Analysis tools
    # ------------------------------------------------------------------

    async def analyze(
        self,
        image_path: Path,
        prompt: Optional[str] = None,
        model: Optional[str] = None,
        use_grounding: bool = False,
        thinking_level: Optional[str] = None,
    ) -> GenerationResult:
        """Analyze an image and get a description via direct SDK."""
        kwargs: Dict[str, Any] = {}
        if model is not None:
            kwargs["model"] = model
        if use_grounding:
            kwargs["use_grounding"] = True
        if thinking_level is not None:
            kwargs["thinking_level"] = thinking_level
        result = await self._analyze_with_images(
            [image_path],
            prompt or DEFAULT_ANALYSIS_PROMPT,
            **kwargs,
        )
        # Add image_path to result data for backward compatibility
        if result.success and result.data:
            result.data["image_path"] = str(image_path)
        return result

    async def extract_text(
        self,
        image_path: Path,
        model: Optional[str] = None,
        use_grounding: bool = False,
        thinking_level: Optional[str] = None,
    ) -> GenerationResult:
        """Extract text from an image using OCR."""
        try:
            _, alias_warning = self._resolve_analysis_alias(model)
            kwargs: Dict[str, Any] = {}
            if model is not None:
                kwargs["model"] = model
            if use_grounding:
                kwargs["use_grounding"] = True
            if thinking_level is not None:
                kwargs["thinking_level"] = thinking_level
            text = await self._call_text_model_with_image(
                image_path, OCR_PROMPT, **kwargs
            )

            parsed = self._parse_json_from_text(text)
            if parsed:
                data: Dict[str, Any] = {
                    "extracted_text": parsed.get("text", ""),
                    "blocks": parsed.get("blocks", []),
                    "raw_response": text,
                    "image_path": str(image_path),
                }
                if alias_warning:
                    data["warnings"] = [alias_warning]
                return GenerationResult(
                    success=True,
                    output=parsed.get("text", text),
                    data=data,
                )
            else:
                # Fallback: return raw text if JSON parsing fails
                fallback_data: Dict[str, Any] = {
                    "extracted_text": text,
                    "blocks": [],
                    "raw_response": text,
                    "image_path": str(image_path),
                }
                if alias_warning:
                    fallback_data["warnings"] = [alias_warning]
                return GenerationResult(
                    success=True,
                    output=text,
                    data=fallback_data,
                )

        except Exception as e:
            error_msg = self._classify_error(e)
            logger.error(f"Text extraction failed: {error_msg}", exc_info=True)
            return GenerationResult(success=False, output="", error=error_msg)

    async def detect_objects(
        self,
        image_path: Path,
        objects: Optional[str] = None,
        model: Optional[str] = None,
        use_grounding: bool = False,
        thinking_level: Optional[str] = None,
    ) -> GenerationResult:
        """Detect objects in an image with bounding boxes."""
        try:
            _, alias_warning = self._resolve_analysis_alias(model)
            target = objects or "all visible objects"
            prompt = DETECT_OBJECTS_PROMPT_TEMPLATE.format(target=target)

            det_kwargs: Dict[str, Any] = {}
            if model is not None:
                det_kwargs["model"] = model
            if use_grounding:
                det_kwargs["use_grounding"] = True
            if thinking_level is not None:
                det_kwargs["thinking_level"] = thinking_level
            text = await self._call_text_model_with_image(
                image_path, prompt, **det_kwargs
            )

            parsed = self._parse_json_from_text(text)
            if parsed:
                detections = parsed if isinstance(parsed, list) else [parsed]
                data: Dict[str, Any] = {
                    "detections": detections,
                    "count": len(detections),
                    "image_path": str(image_path),
                }
                if alias_warning:
                    data["warnings"] = [alias_warning]
                return GenerationResult(
                    success=True,
                    output=f"Detected {len(detections)} object(s)",
                    data=data,
                )
            else:
                empty_data: Dict[str, Any] = {
                    "detections": [],
                    "count": 0,
                    "raw_response": text,
                    "image_path": str(image_path),
                }
                if alias_warning:
                    empty_data["warnings"] = [alias_warning]
                return GenerationResult(
                    success=True,
                    output=text,
                    data=empty_data,
                )

        except Exception as e:
            error_msg = self._classify_error(e)
            logger.error(f"Object detection failed: {error_msg}", exc_info=True)
            return GenerationResult(success=False, output="", error=error_msg)

    async def compare_images(
        self,
        image_paths: List[Path],
        prompt: Optional[str] = None,
        model: Optional[str] = None,
        use_grounding: bool = False,
        thinking_level: Optional[str] = None,
    ) -> GenerationResult:
        """Compare multiple images."""
        kwargs: Dict[str, Any] = {}
        if model is not None:
            kwargs["model"] = model
        if use_grounding:
            kwargs["use_grounding"] = True
        if thinking_level is not None:
            kwargs["thinking_level"] = thinking_level
        return await self._analyze_with_images(
            image_paths,
            prompt or COMPARE_IMAGES_PROMPT,
            **kwargs,
        )

    @staticmethod
    def _serialize_decision_answer(answer: Any) -> Dict[str, Any]:
        """Convert an SDK Decision Answer model or dict into a clean dict."""
        if isinstance(answer, dict):
            return dict(answer)
        atype = getattr(answer, "type", None)
        out: Dict[str, Any] = {}
        if atype is not None:
            out["type"] = atype
        for field in (
            "noul",
            "choice",
            "score",
            "confidence",
            "probabilities",
            "legend",
        ):
            val = getattr(answer, field, None)
            if val is not None:
                out[field] = val
        return out

    async def evaluate_image(
        self,
        image_paths: List[Path],
        questions: Dict[str, Dict[str, Any]],
        context: Optional[str] = None,
        model: Optional[str] = None,
    ) -> GenerationResult:
        """Evaluate structured noul/choice/score questions via gemini-decision-1."""
        chosen_model = model or DEFAULT_DECISION_MODEL
        if self.backend == BACKEND_VERTEX_AI:
            return GenerationResult(
                success=False,
                output="",
                error=(
                    f"{chosen_model} (evaluate_image) is currently served on the "
                    "Gemini Developer API (v1beta) only and is not yet available "
                    "on Vertex AI. Configure GOOGLE_API_KEY without "
                    "GOOGLE_GENAI_USE_VERTEXAI=true, or use analyze_image / "
                    "compare_images with model='gemini-4-hydrogen' on Vertex AI."
                ),
            )

        try:
            client = self._get_genai_client()
            input_blocks = await self._image_content_blocks(image_paths)
            if context:
                input_blocks.append({"type": "text", "text": context})

            api_model = (
                chosen_model
                if chosen_model.startswith("models/")
                else f"models/{chosen_model}"
            )
            response = await client.aio.decisions.create(
                model=api_model,
                input=input_blocks,
                questions=questions,
                api_version=self._beta_api_version(),
            )

            blocked = self._check_safety_block(response)
            if blocked is not None:
                return blocked

            raw_answers = getattr(response, "answers", None) or {}
            serialized: Dict[str, Dict[str, Any]] = {
                qid: self._serialize_decision_answer(ans)
                for qid, ans in raw_answers.items()
            }
            return GenerationResult(
                success=True,
                output=f"Evaluated {len(serialized)} decision question(s)",
                data={
                    "model": chosen_model,
                    "answers": serialized,
                    "question_count": len(serialized),
                    "image_count": len(image_paths),
                },
            )
        except Exception as e:
            error_msg = self._classify_error(e)
            logger.error(f"Decision evaluation failed: {error_msg}", exc_info=True)
            return GenerationResult(success=False, output="", error=error_msg)

    # ------------------------------------------------------------------
    # Utility tools
    # ------------------------------------------------------------------

    async def optimize_prompt(
        self,
        prompt: str,
        style: Optional[str] = None,
        model: Optional[str] = None,
        thinking_level: Optional[str] = None,
    ) -> GenerationResult:
        """Optimize a prompt for better image generation results."""
        try:
            _, alias_warning = self._resolve_analysis_alias(model)
            style_instruction = ""
            if style:
                style_instruction = (
                    f"Target style: {style}. Tailor the prompt "
                    f"specifically for {style} output.\n\n"
                )

            meta_prompt = OPTIMIZE_PROMPT_TEMPLATE.format(
                prompt=prompt, style_instruction=style_instruction
            )

            opt_kwargs: Dict[str, Any] = {}
            if model is not None:
                opt_kwargs["model"] = model
            if thinking_level is not None:
                opt_kwargs["thinking_level"] = thinking_level
            enhanced = await self._call_text_model(meta_prompt, **opt_kwargs)
            enhanced = enhanced.strip().strip('"')

            if enhanced:
                data: Dict[str, Any] = {
                    "original_prompt": prompt,
                    "enhanced_prompt": enhanced,
                    "style": style,
                }
                if alias_warning:
                    data["warnings"] = [alias_warning]
                return GenerationResult(
                    success=True,
                    output=enhanced,
                    data=data,
                )
            else:
                return GenerationResult(
                    success=False,
                    output="",
                    error="Prompt optimization failed",
                )

        except Exception as e:
            error_msg = self._classify_error(e)
            logger.error(f"Prompt optimization failed: {error_msg}", exc_info=True)
            return GenerationResult(success=False, output="", error=error_msg)

    async def remove_background(
        self,
        image_path: Path,
        output_path: Path,
        output_format: str = "png",
        transparent: bool = True,
        model: Optional[str] = None,
    ) -> GenerationResult:
        """Remove background from an image via direct SDK.

        Uses native RGBA alpha transparency on gemini-nano-banana-3 when
        ``transparent=True``, or falls back to a flat opaque white background
        when ``transparent=False``.
        """
        use_model = model or self.model_name
        resolved_model, _ = self._resolve_deprecated_alias(use_model)

        if transparent:
            prompt = (
                "Extract only the main subject onto a transparent background. "
                "Keep the subject at its original scale, position, lighting, "
                "and fine edge detail. Remove all other objects and the entire "
                "background."
            )
            background: Optional[str] = "transparent"
        else:
            prompt = (
                "Remove the background completely. Keep only the "
                "main subject, unchanged, on a plain pure-white "
                "background."
            )
            background = (
                "opaque" if resolved_model in ALPHA_TRANSPARENCY_MODELS else None
            )

        result = await self.edit(
            prompt=prompt,
            input_path=image_path,
            output_path=output_path,
            model=model,
            output_format=output_format,
            background=background,
        )
        # Adjust response for remove_background semantics
        if result.success:
            result.output = f"Background removed. Saved to {output_path}"
            prev = result.data or {}
            warnings = prev.get("warnings")
            result.data = {
                "image_path": str(output_path),
                "model": prev.get("model") or resolved_model,
                # What edit() found in the file, not what was asked for.
                "background": prev.get("background")
                or ("transparent" if transparent else "opaque"),
            }
            if warnings:
                result.data["warnings"] = warnings
        elif result.error == "No images generated":
            result.error = "Background removal failed"
        return result

    async def _call_text_model_with_image(
        self,
        image_path: Path,
        prompt: str,
        model: Optional[str] = None,
        use_grounding: bool = False,
        thinking_level: Optional[str] = None,
    ) -> str:
        """Call text model with a single image + prompt."""
        from google.genai import types

        resolved_model, _ = self._resolve_analysis_alias(model)
        client = self._get_genai_client()
        img, _ = await asyncio.to_thread(self._load_image_part, image_path)

        config_params: Dict[str, Any] = {
            "response_modalities": ["TEXT"],
        }
        if use_grounding:
            config_params["tools"] = [types.Tool(google_search=types.GoogleSearch())]
        thinking_cfg = self._build_thinking_config(thinking_level=thinking_level)
        if thinking_cfg is not None:
            config_params["thinking_config"] = thinking_cfg

        config = types.GenerateContentConfig(**config_params)
        response = await client.aio.models.generate_content(
            model=resolved_model,
            contents=[img, prompt],
            config=config,
        )

        # Check for safety blocks
        blocked = self._check_safety_block(response)
        if blocked is not None:
            raise RuntimeError(blocked.error)

        return self._extract_text_from_response(response)

    # ------------------------------------------------------------------
    # Generative upscale and mode-driven editing
    # ------------------------------------------------------------------
    # Imagen's dedicated upscale and edit models were retired by Google in
    # 2026. Both tools now re-render with a Gemini image model through
    # generate_content on whichever backend is configured.

    @staticmethod
    def _meets_8k_input(width: int, height: int) -> bool:
        """Whether a source is large enough for direct 8K upsampling.

        The API wants at least a 2K input: more than 2.1 MP or a longest edge
        of 4096px or more.
        """
        return (
            width * height > MIN_8K_UPSCALE_AREA_PX
            or max(width, height) >= MIN_8K_UPSCALE_LONG_EDGE_PX
        )

    @staticmethod
    def _upscale_target(
        width: int,
        height: int,
        upscale_factor: str,
    ) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """Choose the output size tier for a generative upscale.

        Returns (image_size, warning, error). The tier is the smallest of
        1K/2K/4K whose longest edge covers ``longest edge * factor``, capped
        at 4K. Direct upsampling works differently: see
        ``_direct_upscale_target``.
        """
        factor = UPSCALE_FACTORS[upscale_factor]
        long_edge = max(width, height)
        wanted = long_edge * factor
        tier = ImagenAPIClient._size_tier_for_edge(wanted)
        tier_px = IMAGE_SIZE_PIXELS[tier]
        if tier_px <= long_edge:
            return (
                None,
                None,
                f"Image is already {long_edge}px on its longest edge; the "
                "maximum output is 4K (4096px).",
            )
        warning = None
        if wanted > tier_px:
            warning = (
                f"{upscale_factor} would need {wanted}px; output is capped "
                f"at {tier} ({tier_px}px)."
            )
        return tier, warning, None

    @staticmethod
    def _direct_upscale_target(
        width: int,
        height: int,
        upscale_factor: str,
        *,
        allow_8k: bool = False,
    ) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """Choose the tier for a direct upsampling call.

        Returns (image_size, warning, error). A direct tier multiplies both
        edges by its own factor and caps the output area
        (``DIRECT_UPSCALE_TIERS``), so the tier is the one whose result is
        nearest ``upscale_factor`` times the source. 1K does not exist for
        direct upsampling, and 8K only when ``allow_8k`` says the source is
        large enough for it.
        """
        wanted = UPSCALE_FACTORS[upscale_factor]
        area = width * height
        tiers = ["2K", "4K", "8K"] if allow_8k else ["2K", "4K"]
        best_tier = tiers[0]
        best_scale = 0.0
        best_gap = math.inf
        for tier in tiers:
            linear, max_area = DIRECT_UPSCALE_TIERS[tier]
            scale = min(linear, math.sqrt(max_area / area))
            gap = abs(math.log(scale / wanted))
            if gap < best_gap:
                best_tier, best_scale, best_gap = tier, scale, gap
        max_area = DIRECT_UPSCALE_TIERS[tiers[-1]][1]
        if best_scale <= 1:
            return (
                None,
                None,
                f"Image is already {area / 1e6:.1f} MP; direct upsampling "
                f"outputs at most about {max_area / 1e6:.1f} MP ({tiers[-1]}).",
            )
        warning = None
        if best_scale < wanted * UPSCALE_SHORTFALL_TOLERANCE:
            cap = DIRECT_UPSCALE_TIERS[best_tier][1]
            warning = (
                f"{upscale_factor} would need about "
                f"{wanted * wanted * area / 1e6:.1f} MP, but {best_tier} output "
                f"is capped at about {cap / 1e6:.1f} MP "
                f"(about {best_scale:.1f}x the source)."
            )
        return best_tier, warning, None

    async def upscale(
        self,
        image_path: Path,
        output_path: Path,
        upscale_factor: str = "x2",
        output_format: str = "png",
        model: Optional[str] = None,
        target_size: Optional[str] = None,
        background: Optional[str] = None,
    ) -> GenerationResult:
        """Upscale via direct upsampling on Nano Banana 3 or generative fallback.

        On gemini-nano-banana-3, sends an image-only request with
        ``ImageConfig(task=ImageTask.UPSCALE, image_size="2K"|"4K"|"8K")`` via
        generateContent, preserving exact aspect ratio and composition with
        zero thinking tokens billed. Other models re-render with an upscale
        instruction capped at 4K.
        """
        use_model = model or DEFAULT_MODEL
        retired = self._retired_model_error(use_model)
        if retired is not None:
            return retired
        use_model, alias_warning = self._resolve_deprecated_alias(use_model)
        is_direct = use_model in DIRECT_UPSCALE_MODELS
        # Direct upsampling always gets the long budget; a generative re-render
        # gets it at 4K. Set again once the output tier is known.
        long_render = is_direct

        try:
            from google.genai import types

            source, (width, height) = await asyncio.to_thread(
                self._load_image_part, image_path
            )
            cap_warning: Optional[str] = None
            if target_size is not None:
                image_size = target_size.upper()
            else:
                # 8K only when the source is big enough for it; a smaller one
                # is capped at 4K instead of failing the call.
                if is_direct:
                    computed_size, cap_warning, error = self._direct_upscale_target(
                        width,
                        height,
                        upscale_factor,
                        allow_8k=self._meets_8k_input(width, height),
                    )
                else:
                    computed_size, cap_warning, error = self._upscale_target(
                        width, height, upscale_factor
                    )
                if error or computed_size is None:
                    return GenerationResult(success=False, output="", error=error)
                image_size = computed_size

            supported = supported_image_sizes(use_model)
            if supported is not None and image_size not in supported:
                return GenerationResult(
                    success=False,
                    output="",
                    error=(
                        f"{use_model} cannot output {image_size}. Use "
                        f"{DEFAULT_MODEL} or gemini-3-pro-image for upscaling."
                    ),
                )

            if is_direct:
                if image_size == "8K" and not self._meets_8k_input(width, height):
                    return GenerationResult(
                        success=False,
                        output="",
                        error=(
                            f"Direct 8K upsampling requires at least a 2K input "
                            f"(>2.1 MP or longest edge >= 4096px; got "
                            f"{width}x{height}). Upscale to 2K first, then "
                            "upscale the 2K output to 8K."
                        ),
                    )
                direct_image_cfg: Dict[str, Any] = {
                    "task": types.ImageTask.UPSCALE,
                    "image_size": self._sdk_image_size(image_size),
                }
                if background:
                    bg_enum = self._sdk_background(background)
                    if bg_enum is not None:
                        direct_image_cfg["background"] = bg_enum
                client = self._get_genai_client()
                config = types.GenerateContentConfig(
                    response_modalities=["IMAGE"],
                    image_config=types.ImageConfig(**direct_image_cfg),
                    http_options=self._nb3_http_options(long_timeout=True),
                )
                # Direct upsampling requires image-only input (no text prompt,
                # no aspect_ratio).
                response = await client.aio.models.generate_content(
                    model=use_model,
                    contents=[source],
                    config=config,
                )
            else:
                aspect_ratio = self._nearest_aspect_ratio(width, height, use_model)
                ratio_warning = self._aspect_ratio_warning(
                    width, height, aspect_ratio, use_model
                )
                client = self._get_genai_client()
                long_render = image_size in LONG_RENDER_IMAGE_SIZES
                generative_params: Dict[str, Any] = {
                    "response_modalities": ["IMAGE"],
                    "image_config": types.ImageConfig(
                        aspect_ratio=aspect_ratio,
                        image_size=self._sdk_image_size(image_size),
                    ),
                }
                if long_render:
                    generative_params["http_options"] = self._nb3_http_options(
                        long_timeout=True, beta=False
                    )
                config = types.GenerateContentConfig(**generative_params)
                response = await client.aio.models.generate_content(
                    model=use_model,
                    contents=[source, UPSCALE_INSTRUCTION],
                    config=config,
                )

            blocked = self._check_safety_block(response)
            if blocked is not None:
                return blocked

            images, no_image_reason = self._extract_images(response)
            if not images:
                return GenerationResult(
                    success=False,
                    output="",
                    error=no_image_reason or "Upscaling produced no output",
                )

            result_img = images[0]
            await asyncio.to_thread(
                self._save_image, result_img, output_path, output_format
            )
            background_found, transparency_warning = await self._background_found(
                result_img, background
            )
            warnings: List[str] = []
            if not is_direct:
                warnings.append(GENERATIVE_UPSCALE_WARNING)
            if cap_warning:
                warnings.append(cap_warning)
            if not is_direct and ratio_warning:
                warnings.append(ratio_warning)
            if alias_warning:
                warnings.append(alias_warning)
            if transparency_warning:
                warnings.append(transparency_warning)
            data: Dict[str, Any] = {
                "upscale_factor": upscale_factor,
                "model": use_model,
                "method": "direct_upsampling" if is_direct else "generative",
                "image_size": image_size,
                "source_size": [width, height],
                "output_size": list(result_img.size),
                "image_path": str(output_path),
                "warnings": warnings,
            }
            if background:
                data["background"] = background_found
            return GenerationResult(
                success=True,
                output=(
                    f"Image upscaled ({upscale_factor}, {image_size}) to "
                    f"{output_path}"
                ),
                image_paths=[str(output_path)],
                data=data,
            )

        except Exception as e:
            error_msg = self._classify_error(
                e, attempts=self._render_attempts(long_render)
            )
            logger.error(f"Upscaling failed: {error_msg}", exc_info=True)
            return GenerationResult(success=False, output="", error=error_msg)

    async def advanced_edit(
        self,
        image_path: Path,
        prompt: str,
        edit_mode: str,
        output_path: Path,
        mask_path: Optional[Path] = None,
        mask_mode: str = "soft",
        output_format: str = "png",
        model: Optional[str] = None,
        thinking_level: Optional[str] = None,
    ) -> GenerationResult:
        """Mode-driven editing (inpaint, outpaint, background swap, ...).

        Each mode wraps the prompt in an instruction tuned for that edit.
        When ``mask_path`` is provided with ``mask_mode="hard"`` on
        gemini-nano-banana-3, tags the base image and binary PNG mask with
        ``Part.image_metadata`` (``BASE_IMAGE`` / ``MASK``) so unmasked pixels
        are strongly preserved. Otherwise passes the mask as soft semantic
        guidance.
        """
        template = EDIT_MODE_INSTRUCTIONS.get(edit_mode)
        if template is None:
            return GenerationResult(
                success=False,
                output="",
                error=f"Unknown edit mode: {edit_mode}",
            )

        use_model = model or DEFAULT_MODEL
        retired = self._retired_model_error(use_model)
        if retired is not None:
            return retired
        use_model, alias_warning = self._resolve_deprecated_alias(use_model)
        use_hard_mask = bool(mask_path and mask_mode == "hard")
        # A soft-mask render at 4K gets the long budget; hard masks are capped
        # at the base image's own size and keep the standard one.
        long_render = False

        try:
            from google.genai import types

            ratio_warning: Optional[str] = None
            adv_config_params: Dict[str, Any] = {
                "response_modalities": ["IMAGE"],
            }

            if use_hard_mask and mask_path is not None:
                base_part, (width, height) = await asyncio.to_thread(
                    self._load_tagged_image_part, image_path, "BASE_IMAGE"
                )
                mask_part, _ = await asyncio.to_thread(
                    self._load_tagged_image_part, mask_path, "MASK"
                )
                image_size = self._size_tier_for_edge(max(width, height))
                # Hard mask outputs always match BASE_IMAGE dimensions;
                # passing 4K/8K returns HTTP 400.
                contents: List[Any] = [
                    base_part,
                    mask_part,
                    template.format(prompt=prompt),
                ]
                adv_config_params["http_options"] = self._nb3_http_options(
                    long_timeout=False
                )
            else:
                loaded = await self._image_parts(
                    [image_path, mask_path] if mask_path else [image_path]
                )
                source, (width, height) = loaded[0]

                # Match the source resolution where the model allows it.
                image_size = self._size_tier_for_edge(max(width, height))
                supported = supported_image_sizes(use_model)
                if supported is not None and image_size not in supported:
                    image_size = supported[-1]
                long_render = image_size in LONG_RENDER_IMAGE_SIZES
                if long_render:
                    adv_config_params["http_options"] = self._nb3_http_options(
                        long_timeout=True, beta=False
                    )

                image_config_params: Dict[str, Any] = {
                    "image_size": self._sdk_image_size(image_size),
                }
                if edit_mode != "outpaint":
                    aspect_ratio = self._nearest_aspect_ratio(width, height, use_model)
                    image_config_params["aspect_ratio"] = aspect_ratio
                    ratio_warning = self._aspect_ratio_warning(
                        width, height, aspect_ratio, use_model
                    )

                contents = [source]
                if mask_path:
                    contents.append(loaded[1][0])
                    contents.append(MASK_INSTRUCTION)
                contents.append(template.format(prompt=prompt))
                adv_config_params["image_config"] = types.ImageConfig(
                    **image_config_params
                )

            client = self._get_genai_client()
            thinking_cfg = self._build_thinking_config(thinking_level=thinking_level)
            if thinking_cfg is not None:
                adv_config_params["thinking_config"] = thinking_cfg
            config = types.GenerateContentConfig(**adv_config_params)
            response = await client.aio.models.generate_content(
                model=use_model, contents=contents, config=config
            )

            blocked = self._check_safety_block(response)
            if blocked is not None:
                return blocked

            images, no_image_reason = self._extract_images(response)
            if not images:
                return GenerationResult(
                    success=False,
                    output="",
                    error=no_image_reason or "Advanced edit produced no output",
                )

            result_img = images[0]
            await asyncio.to_thread(
                self._save_image, result_img, output_path, output_format
            )
            warnings: List[str] = []
            if mask_path and not use_hard_mask:
                warnings.append(MASK_GUIDANCE_WARNING)
            if ratio_warning:
                warnings.append(ratio_warning)
            if alias_warning:
                warnings.append(alias_warning)
            data: Dict[str, Any] = {
                "edit_mode": edit_mode,
                "model": use_model,
                "method": "hard_mask" if use_hard_mask else "generative",
                "mask_used": mask_path is not None,
                "image_size": image_size,
                "image_path": str(output_path),
            }
            if mask_path:
                data["mask_mode"] = "hard" if use_hard_mask else "soft"
            if warnings:
                data["warnings"] = warnings
            return GenerationResult(
                success=True,
                output=f"Advanced edit ({edit_mode}) applied to {output_path}",
                image_paths=[str(output_path)],
                data=data,
            )

        except Exception as e:
            error_msg = self._classify_error(
                e, attempts=self._render_attempts(long_render)
            )
            logger.error(f"Advanced edit failed: {error_msg}", exc_info=True)
            return GenerationResult(success=False, output="", error=error_msg)

    # ------------------------------------------------------------------
    # Nano Banana 3 native tools: SVG layering, layer decomposition, segmentation
    # ------------------------------------------------------------------

    async def generate_svg(
        self,
        prompt: str,
        svg_path: Path,
        preview_path: Path,
        input_image_path: Optional[Path] = None,
        aspect_ratio: Optional[str] = None,
        image_size: str = "2K",
        custom_dimensions: Optional[str] = None,
        thinking_level: Optional[str] = None,
        model: Optional[str] = None,
    ) -> GenerationResult:
        """Generate an editable layered SVG + composite PNG preview via NB3."""
        use_model = model or DEFAULT_MODEL
        retired = self._retired_model_error(use_model)
        if retired is not None:
            return retired
        use_model, alias_warning = self._resolve_deprecated_alias(use_model)

        try:
            from google.genai import types

            client = self._get_genai_client()
            contents: List[Any] = []
            if input_image_path is not None:
                input_part, _ = await asyncio.to_thread(
                    self._load_image_part, input_image_path
                )
                contents.append(input_part)
            contents.append(prompt)

            image_config_params: Dict[str, Any] = {
                "task": types.ImageTask.SVG_LAYERING,
                "image_size": custom_dimensions or image_size,
            }
            if aspect_ratio and not custom_dimensions:
                image_config_params["aspect_ratio"] = aspect_ratio

            config_params: Dict[str, Any] = {
                "response_modalities": ["TEXT", "IMAGE"],
                "image_config": types.ImageConfig(**image_config_params),
                "http_options": self._nb3_http_options(long_timeout=True),
            }
            thinking_cfg = self._build_thinking_config(thinking_level=thinking_level)
            if thinking_cfg is not None:
                config_params["thinking_config"] = thinking_cfg

            response = await client.aio.models.generate_content(
                model=use_model,
                contents=contents,
                config=types.GenerateContentConfig(**config_params),
            )

            blocked = self._check_safety_block(response)
            if blocked is not None:
                return blocked

            svg_bytes, preview_bytes, err_reason = self._extract_svg_and_preview(
                response
            )
            if err_reason:
                return GenerationResult(success=False, output="", error=err_reason)

            saved_svg_path: Optional[str] = None
            svg_size_bytes: Optional[int] = None
            saved_preview_path: Optional[str] = None
            warnings: List[str] = []
            if alias_warning:
                warnings.append(alias_warning)

            if svg_bytes is not None:
                svg_size_bytes = await asyncio.to_thread(
                    self._save_raw_bytes, svg_bytes, svg_path
                )
                saved_svg_path = str(svg_path)
            else:
                warnings.append(
                    "Model omitted the image/svg+xml part and returned only "
                    "the flattened composite PNG preview."
                )

            if preview_bytes is not None:
                try:
                    await asyncio.to_thread(
                        self._save_png_preview, preview_bytes, preview_path
                    )
                    saved_preview_path = str(preview_path)
                except PreviewDecodeError as e:
                    # The SVG is the billed deliverable: keep it, drop the preview.
                    logger.warning("SVG preview could not be decoded: %s", e)
                    if saved_svg_path is None:
                        return GenerationResult(
                            success=False,
                            output="",
                            error=(
                                "The model returned no SVG and its preview "
                                "image could not be decoded."
                            ),
                        )
                    warnings.append(PREVIEW_DECODE_WARNING)

            data: Dict[str, Any] = {
                "model": use_model,
                "image_size": custom_dimensions or image_size,
                "svg_fallback_only": saved_svg_path is None,
            }
            if aspect_ratio and not custom_dimensions:
                data["aspect_ratio"] = aspect_ratio
            if input_image_path is not None:
                data["source_image"] = str(input_image_path)
            if saved_svg_path is not None:
                data["svg_path"] = saved_svg_path
                data["svg_size_bytes"] = svg_size_bytes
            if saved_preview_path is not None:
                data["preview_path"] = saved_preview_path
            if warnings:
                data["warnings"] = warnings

            destination = saved_svg_path or saved_preview_path or str(svg_path)
            return GenerationResult(
                success=True,
                output=f"Layered SVG generated at {destination}",
                image_paths=[saved_preview_path] if saved_preview_path else [],
                data=data,
            )

        except Exception as e:
            error_msg = self._classify_error(e, attempts=VIDEO_RETRY_ATTEMPTS)
            logger.error("SVG generation failed: %s", error_msg, exc_info=True)
            return GenerationResult(success=False, output="", error=error_msg)

    async def decompose_layers(
        self,
        image_path: Path,
        layers: List[str],
        output_paths: List[Path],
        aspect_ratio: Optional[str] = None,
        image_size: str = "2K",
        thinking_level: str = "high",
        model: Optional[str] = None,
    ) -> GenerationResult:
        """Decompose an image into registered background + transparent RGBA layers."""
        use_model = model or DEFAULT_MODEL
        retired = self._retired_model_error(use_model)
        if retired is not None:
            return retired
        use_model, alias_warning = self._resolve_deprecated_alias(use_model)

        try:
            from google.genai import types

            source, (width, height) = await asyncio.to_thread(
                self._load_image_part, image_path
            )
            chosen_ratio = aspect_ratio or self._nearest_aspect_ratio(
                width, height, use_model
            )
            ratio_warning = (
                None
                if aspect_ratio
                else self._aspect_ratio_warning(width, height, chosen_ratio, use_model)
            )
            total_requested = len(layers) + 1
            fg_clauses = ", ".join(
                f"({i + 2}) {desc} isolated at its exact original position and "
                "size on a transparent background"
                for i, desc in enumerate(layers)
            )
            prompt = (
                f"Decompose this image into {total_requested} separate "
                "full-canvas registered layers in back-to-front order, keeping "
                "every element at its EXACT original pixel coordinates and "
                "scale (do not re-center, enlarge, or crop any layer): "
                "(1) the clean, fully inpainted opaque background with all "
                f"foreground subjects removed, and {fg_clauses}."
            )

            # Leave background unset (AUTO) so Layer 0 stays opaque while
            # Layers 1..N return transparent RGBA PNGs.
            image_config_params: Dict[str, Any] = {
                "aspect_ratio": chosen_ratio,
                "image_size": self._sdk_image_size(image_size),
            }
            vertex_png = self._vertex_png_output_options()
            if vertex_png is not None:
                image_config_params["image_output_options"] = vertex_png

            config_params: Dict[str, Any] = {
                "response_modalities": ["TEXT", "IMAGE"],
                "image_config": types.ImageConfig(**image_config_params),
                "http_options": self._nb3_http_options(long_timeout=True),
            }
            thinking_cfg = self._build_thinking_config(thinking_level=thinking_level)
            if thinking_cfg is not None:
                config_params["thinking_config"] = thinking_cfg

            client = self._get_genai_client()
            response = await client.aio.models.generate_content(
                model=use_model,
                contents=[source, prompt],
                config=types.GenerateContentConfig(**config_params),
            )

            blocked = self._check_safety_block(response)
            if blocked is not None:
                return blocked

            images, no_image_reason = self._extract_images(response)
            if not images:
                return GenerationResult(
                    success=False,
                    output="",
                    error=no_image_reason or "Layer decomposition produced no layers",
                )

            saved_paths = await self._save_multi_images(
                images,
                output_paths,
                suffix_prefix="_layer_",
                model=use_model,
                index_key="layer",
            )

            # Layer 0 is the opaque background plate; every other layer is
            # meant to be a transparent cutout.
            has_alpha = await asyncio.to_thread(
                lambda: [self._has_transparency(layer) for layer in images[1:]]
            )
            warnings: List[str] = []
            if len(images) != total_requested:
                warnings.append(
                    f"Requested {total_requested} layers (1 background + "
                    f"{len(layers)} foreground); model returned {len(images)}."
                )
            if ratio_warning:
                warnings.append(ratio_warning)
            if alias_warning:
                warnings.append(alias_warning)
            for idx, transparent in enumerate(has_alpha, start=1):
                if not transparent:
                    named = f" ({layers[idx - 1]})" if idx <= len(layers) else ""
                    warnings.append(
                        f"Layer {idx}{named} has no transparent pixels; "
                        "it is opaque."
                    )

            data: Dict[str, Any] = {
                "model": use_model,
                "image_size": image_size,
                "aspect_ratio": chosen_ratio,
                "layer_count": len(saved_paths),
                "method": "layer_decomposition",
            }
            if warnings:
                data["warnings"] = warnings
            return GenerationResult(
                success=True,
                output=f"Decomposed image into {len(saved_paths)} layer(s)",
                image_paths=saved_paths,
                data=data,
            )

        except Exception as e:
            error_msg = self._classify_error(e, attempts=VIDEO_RETRY_ATTEMPTS)
            logger.error("Layer decomposition failed: %s", error_msg, exc_info=True)
            return GenerationResult(success=False, output="", error=error_msg)

    async def segment_objects(
        self,
        image_path: Path,
        objects: List[str],
        output_paths: List[Path],
        markup_image_path: Optional[Path] = None,
        placement: str = "canvas_aligned",
        image_size: str = "2K",
        thinking_level: Optional[str] = None,
        model: Optional[str] = None,
    ) -> GenerationResult:
        """Extract 1 to N objects onto transparent RGBA PNGs via Nano Banana 3."""
        use_model = model or DEFAULT_MODEL
        retired = self._retired_model_error(use_model)
        if retired is not None:
            return retired
        use_model, alias_warning = self._resolve_deprecated_alias(use_model)
        long_timeout = len(objects) > 1 or image_size == "4K"

        try:
            from google.genai import types

            load_list = (
                [image_path, markup_image_path]
                if markup_image_path is not None
                else [image_path]
            )
            loaded = await self._image_parts(load_list)
            contents: List[Any] = [part for part, _ in loaded]

            placement_text = (
                "Center each isolated object on the canvas with even "
                "transparent margins and preserve all fine details."
                if placement == "centered"
                else "Keep each object at its original canvas position, scale, "
                "lighting, and fine edge detail."
            )
            if markup_image_path is not None:
                target_list = ", ".join(objects)
                prompt = (
                    "Image 1 is the clean original photo. Image 2 has visual "
                    "markup highlighting the target object(s). Extract ONLY "
                    f"the marked target ({target_list}) from Image 1 onto a "
                    f"transparent background. {placement_text} Do not include "
                    "the markup or any neighboring objects."
                )
            elif len(objects) == 1:
                prompt = (
                    f"Segment and extract only {objects[0]} onto a transparent "
                    f"background. {placement_text} Remove all other objects, "
                    "shadows on the surface, and the background."
                )
            else:
                numbered = ", ".join(
                    f"({i + 1}) {obj}" for i, obj in enumerate(objects)
                )
                prompt = (
                    f"Extract {len(objects)} separate transparent cutouts from "
                    f"this image, returning one image per object in order: "
                    f"{numbered}. {placement_text}"
                )
            contents.append(prompt)

            effective_thinking = thinking_level or (
                "high" if len(objects) > 1 else None
            )
            image_config_params: Dict[str, Any] = {
                "background": types.Background.TRANSPARENT,
                "image_size": self._sdk_image_size(image_size),
            }
            config_params: Dict[str, Any] = {
                "response_modalities": (
                    ["TEXT", "IMAGE"] if len(objects) > 1 else ["IMAGE"]
                ),
                "image_config": types.ImageConfig(**image_config_params),
                "http_options": self._nb3_http_options(long_timeout=long_timeout),
            }
            thinking_cfg = self._build_thinking_config(
                thinking_level=effective_thinking
            )
            if thinking_cfg is not None:
                config_params["thinking_config"] = thinking_cfg

            client = self._get_genai_client()
            response = await client.aio.models.generate_content(
                model=use_model,
                contents=contents,
                config=types.GenerateContentConfig(**config_params),
            )

            blocked = self._check_safety_block(response)
            if blocked is not None:
                return blocked

            images, no_image_reason = self._extract_images(response)
            if not images:
                return GenerationResult(
                    success=False,
                    output="",
                    error=no_image_reason or "Object segmentation produced no cutouts",
                )

            saved_paths = await self._save_multi_images(
                images,
                output_paths,
                suffix_prefix="_",
                model=use_model,
                index_key="object_index",
            )

            has_alpha = await asyncio.to_thread(
                lambda: [self._has_transparency(cutout) for cutout in images]
            )
            warnings: List[str] = []
            if len(images) != len(objects):
                warnings.append(
                    f"Requested {len(objects)} cutout(s); model returned "
                    f"{len(images)}."
                )
            if alias_warning:
                warnings.append(alias_warning)
            for idx, transparent in enumerate(has_alpha, start=1):
                if not transparent:
                    warnings.append(
                        f"Cutout {idx} has no transparent pixels; it is opaque."
                    )

            data: Dict[str, Any] = {
                "model": use_model,
                "image_size": image_size,
                # "transparent" only when every cutout has alpha; the warnings
                # above name the ones that do not.
                "background": "transparent" if all(has_alpha) else "opaque",
                "object_count": len(saved_paths),
                "method": "object_segmentation",
            }
            if warnings:
                data["warnings"] = warnings
            return GenerationResult(
                success=True,
                output=f"Segmented {len(saved_paths)} object cutout(s)",
                image_paths=saved_paths,
                data=data,
            )

        except Exception as e:
            error_msg = self._classify_error(
                e, attempts=VIDEO_RETRY_ATTEMPTS if long_timeout else RETRY_ATTEMPTS
            )
            logger.error("Object segmentation failed: %s", error_msg, exc_info=True)
            return GenerationResult(success=False, output="", error=error_msg)

    # ------------------------------------------------------------------
    # Video generation and editing (gemini-omni-1.2-flash Interactions API)
    # ------------------------------------------------------------------

    @staticmethod
    def _image_content_block(image_path: Path) -> Dict[str, Any]:
        """Encode a local image into an Interactions ImageContentParam dict.

        The MIME type comes from the format Pillow detects. Reads and
        base64-encodes the whole file: call it from a worker thread.
        """
        data = image_path.read_bytes()
        mime_type, _ = detected_image_mime_type(data)
        return {
            "type": "image",
            "data": base64.b64encode(data).decode("ascii"),
            "mime_type": mime_type,
        }

    @classmethod
    async def _image_content_blocks(
        cls, image_paths: Sequence[Path]
    ) -> List[Dict[str, Any]]:
        """Encode several local images as content blocks in one worker thread."""
        if not image_paths:
            return []
        return await asyncio.to_thread(
            lambda: [cls._image_content_block(path) for path in image_paths]
        )

    @staticmethod
    def _video_content_block(video_path: Path) -> Dict[str, Any]:
        """Encode a local video into an Interactions VideoContentParam dict.

        Reads and base64-encodes the whole file: call it from a worker
        thread.
        """
        ext = video_path.suffix.lower()
        mime_type = "video/mov" if ext == ".mov" else VIDEO_MIME_TYPES.get(ext)
        b64 = base64.b64encode(video_path.read_bytes()).decode("ascii")
        return {
            "type": "video",
            "data": b64,
            "mime_type": mime_type or "video/mp4",
        }

    @staticmethod
    def _extract_interaction_video(
        interaction: Any,
    ) -> Tuple[Optional[bytes], Optional[str], Optional[str]]:
        """Extract (video_bytes, video_uri, error_reason) from an Interaction.

        Inline video arrives base64-encoded and is decoded here: call it
        from a worker thread.
        """
        status = getattr(interaction, "status", None)
        errors = getattr(interaction, "errors", None)
        if status == "failed" or (isinstance(errors, (list, tuple)) and errors):
            err_parts = []
            if isinstance(errors, (list, tuple)):
                for err in errors:
                    msg = getattr(err, "message", None) or str(err)
                    err_parts.append(msg)
            detail = "; ".join(err_parts) if err_parts else f"status={status}"
            return None, None, f"Video interaction failed ({detail})"

        candidates: List[Any] = []
        direct = getattr(interaction, "output_video", None)
        if direct is not None:
            candidates.append(direct)

        steps = getattr(interaction, "steps", None)
        if isinstance(steps, (list, tuple)):
            for step in steps:
                step_content = getattr(step, "content", None)
                if isinstance(step_content, (list, tuple)):
                    for item in step_content:
                        if getattr(item, "type", None) == "video" or (
                            isinstance(item, dict) and item.get("type") == "video"
                        ):
                            candidates.append(item)

        for vid in candidates:
            raw_data = (
                vid.get("data") if isinstance(vid, dict) else getattr(vid, "data", None)
            )
            uri = vid.get("uri") if isinstance(vid, dict) else getattr(vid, "uri", None)
            if isinstance(raw_data, (bytes, bytearray)) and raw_data:
                return bytes(raw_data), uri if isinstance(uri, str) else None, None
            if isinstance(raw_data, str) and raw_data:
                return (
                    base64.b64decode(raw_data),
                    uri if isinstance(uri, str) else None,
                    None,
                )
            if isinstance(uri, str) and uri:
                return None, uri, None

        return (
            None,
            None,
            f"No video returned by interaction (status={status or 'unknown'})",
        )

    @classmethod
    def _save_interaction_video(
        cls, interaction: Any, output_path: Path
    ) -> Tuple[Optional[int], Optional[str], Optional[str]]:
        """Decode an Interaction's inline video and write it atomically.

        Returns (size_bytes, video_uri, error_reason); size_bytes is None
        when no inline video was returned. Blocking: call it from a worker
        thread.
        """
        video_bytes, video_uri, err_reason = cls._extract_interaction_video(interaction)
        if err_reason or video_bytes is None:
            return None, video_uri, err_reason
        payload = video_bytes
        write_atomically(output_path, lambda fh: fh.write(payload))
        return len(payload), video_uri, None

    async def generate_video(
        self,
        prompt: str,
        output_path: Path,
        aspect_ratio: str = "16:9",
        resolution: str = "720p",
        duration_seconds: int = 5,
        first_frame_image: Optional[Path] = None,
        last_frame_image: Optional[Path] = None,
        reference_images: Optional[List[Path]] = None,
        gcs_uri: Optional[str] = None,
        model: Optional[str] = None,
    ) -> GenerationResult:
        """Generate video with native stereo audio via gemini-omni-1.2-flash."""
        requested_model = model or DEFAULT_VIDEO_MODEL
        retired = self._retired_video_model_error(requested_model)
        if retired is not None:
            return retired
        use_model, alias_warning = self._resolve_video_alias(requested_model)

        if gcs_uri and self.backend != BACKEND_VERTEX_AI:
            return GenerationResult(
                success=False,
                output="",
                error=(
                    "gcs_uri output delivery requires the Vertex AI backend "
                    "(set GOOGLE_CLOUD_PROJECT). Omit gcs_uri on the Gemini "
                    "Developer API to save the MP4 locally."
                ),
            )

        try:
            client = self._get_video_client()
            input_blocks: List[Dict[str, Any]] = []
            if reference_images:
                task = "reference_to_video"
                input_blocks.extend(await self._image_content_blocks(reference_images))
            elif first_frame_image:
                task = "image_to_video"
                frames = [first_frame_image]
                if last_frame_image:
                    frames.append(last_frame_image)
                input_blocks.extend(await self._image_content_blocks(frames))
            else:
                task = "text_to_video"
            input_blocks.append({"type": "text", "text": prompt})

            sdk_res = SDK_VIDEO_RESOLUTIONS.get(resolution, resolution.lower())
            response_format: Dict[str, Any] = {
                "type": "video",
                "aspect_ratio": aspect_ratio,
                "resolution": sdk_res,
                "duration": f"{duration_seconds}s",
                "delivery": "uri" if gcs_uri else "inline",
            }
            if gcs_uri:
                response_format["gcs_uri"] = gcs_uri

            interaction = await client.aio.interactions.create(
                model=use_model,
                input=input_blocks,
                generation_config={"video_config": {"task": task}},
                response_format=response_format,
                store=False,
                api_version=self._beta_api_version(),
                timeout=self.video_http_timeout_sec,
            )

            size_bytes, video_uri, err_reason = await asyncio.to_thread(
                self._save_interaction_video, interaction, output_path
            )
            if err_reason:
                return GenerationResult(success=False, output="", error=err_reason)

            saved_path = str(output_path) if size_bytes is not None else None

            data: Dict[str, Any] = {
                "model": use_model,
                "task": task,
                "aspect_ratio": aspect_ratio,
                "resolution": resolution,
                "duration_seconds": duration_seconds,
            }
            if saved_path:
                data["video_path"] = saved_path
                data["size_bytes"] = size_bytes
            if video_uri:
                data["video_uri"] = video_uri
            if alias_warning:
                data["warnings"] = [alias_warning]

            destination = saved_path or video_uri or str(output_path)
            return GenerationResult(
                success=True,
                output=f"Video generated successfully at {destination}",
                data=data,
            )

        except Exception as e:
            error_msg = self._classify_error(e, attempts=VIDEO_RETRY_ATTEMPTS)
            logger.error(f"Video generation failed: {error_msg}", exc_info=True)
            return GenerationResult(success=False, output="", error=error_msg)

    async def edit_video(
        self,
        video_path: Path,
        prompt: str,
        output_path: Path,
        task: str = "edit",
        aspect_ratio: Optional[str] = None,
        resolution: Optional[str] = None,
        duration_seconds: Optional[int] = None,
        reference_images: Optional[List[Path]] = None,
        gcs_uri: Optional[str] = None,
        model: Optional[str] = None,
    ) -> GenerationResult:
        """Edit, extend, or upscale a video via gemini-omni-1.2-flash."""
        requested_model = model or DEFAULT_VIDEO_MODEL
        retired = self._retired_video_model_error(requested_model)
        if retired is not None:
            return retired
        use_model, alias_warning = self._resolve_video_alias(requested_model)

        if gcs_uri and self.backend != BACKEND_VERTEX_AI:
            return GenerationResult(
                success=False,
                output="",
                error=(
                    "gcs_uri output delivery requires the Vertex AI backend "
                    "(set GOOGLE_CLOUD_PROJECT). Omit gcs_uri on the Gemini "
                    "Developer API to save the MP4 locally."
                ),
            )

        try:
            client = self._get_video_client()
            input_blocks: List[Dict[str, Any]] = [
                await asyncio.to_thread(self._video_content_block, video_path),
            ]
            if reference_images:
                input_blocks.extend(await self._image_content_blocks(reference_images))
            input_blocks.append({"type": "text", "text": prompt})

            response_format: Dict[str, Any] = {
                "type": "video",
                "delivery": "uri" if gcs_uri else "inline",
            }
            if aspect_ratio:
                response_format["aspect_ratio"] = aspect_ratio
            if resolution:
                response_format["resolution"] = SDK_VIDEO_RESOLUTIONS.get(
                    resolution, resolution.lower()
                )
            if duration_seconds is not None:
                response_format["duration"] = f"{duration_seconds}s"
            if gcs_uri:
                response_format["gcs_uri"] = gcs_uri

            interaction = await client.aio.interactions.create(
                model=use_model,
                input=input_blocks,
                generation_config={"video_config": {"task": task}},
                response_format=response_format,
                store=False,
                api_version=self._beta_api_version(),
                timeout=self.video_http_timeout_sec,
            )

            size_bytes, video_uri, err_reason = await asyncio.to_thread(
                self._save_interaction_video, interaction, output_path
            )
            if err_reason:
                return GenerationResult(success=False, output="", error=err_reason)

            saved_path = str(output_path) if size_bytes is not None else None

            data: Dict[str, Any] = {
                "model": use_model,
                "task": task,
                "source_video": str(video_path),
            }
            if aspect_ratio:
                data["aspect_ratio"] = aspect_ratio
            if resolution:
                data["resolution"] = resolution
            if duration_seconds is not None:
                data["duration_seconds"] = duration_seconds
            if saved_path:
                data["video_path"] = saved_path
                data["size_bytes"] = size_bytes
            if video_uri:
                data["video_uri"] = video_uri
            if alias_warning:
                data["warnings"] = [alias_warning]

            destination = saved_path or video_uri or str(output_path)
            return GenerationResult(
                success=True,
                output=f"Video {task} completed at {destination}",
                data=data,
            )

        except Exception as e:
            error_msg = self._classify_error(e, attempts=VIDEO_RETRY_ATTEMPTS)
            logger.error(f"Video edit failed: {error_msg}", exc_info=True)
            return GenerationResult(success=False, output="", error=error_msg)

    # ------------------------------------------------------------------
    # Info tools
    # ------------------------------------------------------------------

    async def list_models(self) -> GenerationResult:
        """List available generation models with detailed metadata."""
        temperature = {"min": 0.0, "max": 2.0, "default": 1.0}
        models: List[Dict[str, Any]] = [
            {
                "name": "gemini-nano-banana-3",
                "nickname": "Nano Banana 3",
                "speed": "fast",
                "quality": "excellent",
                "default": True,
                "description": "Google's flagship multimodal image model "
                "(released 2026-12-08). Adds native RGBA transparency, layer "
                "decomposition, object segmentation, direct 2K/4K/8K "
                "upsampling, hard binary PNG mask editing, editable layered "
                "SVGs, custom WxH dimensions, and 8K output at the same "
                "1K-4K pricing as Nano Banana 2.1.",
                "best_for": [
                    "General-purpose generation and editing (default)",
                    "Transparent RGBA PNG cutouts and background removal",
                    "Editable layered SVGs (generate_svg) and raster layer "
                    "decomposition (decompose_layers)",
                    "Direct upsampling to 2K/4K/8K and binary PNG mask editing",
                    "Custom WxH pixel dimensions (512x512 to 2048x2048) and "
                    "panoramic ratios (1:4, 4:1, 1:8, 8:1)",
                    "Grounded generation (web + Google Image Search) and up to "
                    "14 reference images or reference video",
                ],
                "capabilities": {
                    "text_rendering": "excellent",
                    "complex_scenes": "excellent",
                    "editing": "multi-turn + binary mask",
                    "resolution": "1K/2K/4K/8K + custom WxH",
                    "alpha_transparency": True,
                    "layer_decomposition": True,
                    "object_segmentation": True,
                    "direct_upsampling": "2K/4K/8K",
                    "layered_svg": True,
                    "hard_mask_editing": True,
                    "person_generation": False,
                    "grounding": "web search + Google Image Search",
                    "thinking": "minimal/medium/high",
                    "panoramic": True,
                    "reference_images": 14,
                    "reference_video": True,
                },
                "temperature": None,
                "pricing": {
                    "0.5K": None,
                    "1K": 0.0336,
                    "2K": 0.0504,
                    "4K": 0.113,
                    "8K": 0.3402,
                },
            },
            {
                "name": "gemini-nano-banana-2.1",
                "nickname": "Nano Banana 2.1",
                "speed": "fast",
                "quality": "excellent",
                "default": False,
                "description": "High-efficiency previous flagship with "
                "grounding, thinking levels, panoramic ratios, and 1K-4K "
                "output. Remains active with no announced shutdown date.",
                "best_for": [
                    "High-volume generation and editing up to 4K",
                    "Panoramic aspect ratios (1:4, 4:1, 1:8, 8:1)",
                    "Grounded generation (web + Google Image Search)",
                    "Multi-turn editing and up to 14 reference images",
                ],
                "capabilities": {
                    "text_rendering": "excellent",
                    "complex_scenes": "excellent",
                    "editing": "multi-turn",
                    "resolution": "1K/2K/4K",
                    "person_generation": False,
                    "grounding": "web search + Google Image Search",
                    "thinking": "minimal/medium/high",
                    "panoramic": True,
                    "reference_images": 14,
                    "reference_video": True,
                },
                "temperature": dict(temperature),
                "pricing": {"0.5K": None, "1K": 0.0336, "2K": 0.0504, "4K": 0.113},
            },
            {
                "name": "gemini-3.1-flash-lite-image",
                "nickname": "Nano Banana 2 Lite",
                "speed": "fastest",
                "quality": "good",
                "default": False,
                "description": "Fastest and cheapest stable model. 1K output "
                "only, no panoramic ratios, no grounding. Not optimized for "
                "multiple reference inputs or multi-turn editing.",
                "best_for": [
                    "Rapid iteration and prototyping",
                    "High-volume, cost-sensitive generation",
                    "Standard aspect ratios at 1K",
                ],
                "capabilities": {
                    "text_rendering": "good",
                    "complex_scenes": "moderate",
                    "editing": "basic (not optimized for multi-turn)",
                    "resolution": "1K",
                    "person_generation": False,
                    "grounding": False,
                    "thinking": None,
                    "panoramic": False,
                    "reference_images": None,
                    "reference_video": True,
                },
                "temperature": dict(temperature),
                "pricing": {"0.5K": None, "1K": 0.0336, "2K": None, "4K": None},
            },
            {
                "name": "gemini-3.1-flash-image",
                "nickname": "Nano Banana 2",
                "speed": "fast",
                "quality": "excellent",
                "default": False,
                "description": "Deprecated previous-generation workhorse "
                "(deprecated 2026-10-06; still active with unique 0.5K tier). "
                "Prefer gemini-nano-banana-3 unless 0.5K is needed.",
                "best_for": [
                    "0.5K rapid iteration tier",
                    "Existing workflows migrating to gemini-nano-banana-3",
                ],
                "capabilities": {
                    "text_rendering": "excellent",
                    "complex_scenes": "excellent",
                    "editing": "multi-turn",
                    "resolution": "0.5K/1K/2K/4K",
                    "person_generation": False,
                    "grounding": "web search + Google Image Search",
                    "thinking": "minimal/medium/high",
                    "panoramic": True,
                    "reference_images": 14,
                    "reference_video": True,
                },
                "temperature": dict(temperature),
                "pricing": {"0.5K": 0.045, "1K": 0.067, "2K": 0.101, "4K": 0.151},
                "deprecated": True,
                "replacement": "gemini-nano-banana-3",
            },
            {
                "name": "gemini-3-pro-image",
                "nickname": "Nano Banana Pro",
                "speed": "moderate",
                "quality": "excellent",
                "default": False,
                "description": "Highest quality and best text rendering, "
                "with deep reasoning for complex prompts.",
                "best_for": [
                    "Highest text rendering accuracy",
                    "Complex multi-turn editing workflows",
                    "Deep reasoning on intricate prompts",
                    "Character and style consistency",
                ],
                "capabilities": {
                    "text_rendering": "excellent",
                    "complex_scenes": "excellent",
                    "editing": "advanced multi-turn",
                    "resolution": "1K/2K/4K",
                    "person_generation": False,
                    "grounding": "web search",
                    "thinking": "always on",
                    "panoramic": False,
                    "reference_images": 6,
                    "reference_video": False,
                },
                "temperature": dict(temperature),
                "pricing": {"0.5K": None, "1K": 0.134, "2K": 0.134, "4K": 0.24},
            },
            {
                "name": "gemini-2.5-flash-image",
                "nickname": "Nano Banana",
                "speed": "fast",
                "quality": "good",
                "default": False,
                "description": "Deprecated legacy model. Google has announced "
                "its shutdown on 2027-03-15.",
                "best_for": [
                    "Existing workflows that have not migrated yet",
                ],
                "capabilities": {
                    "text_rendering": "basic",
                    "complex_scenes": "moderate",
                    "editing": "basic",
                    "resolution": "1K",
                    "person_generation": False,
                    "grounding": False,
                    "thinking": False,
                    "panoramic": False,
                    "reference_images": 3,
                    "reference_video": False,
                },
                "temperature": dict(temperature),
                "pricing": {"0.5K": None, "1K": 0.039, "2K": None, "4K": None},
                "deprecated": True,
                "replacement": "gemini-3.1-flash-lite-image",
                "shutdown_date": "2027-03-15",
            },
        ]

        analysis_models: List[Dict[str, Any]] = [
            {
                "name": "gemini-3.5-flash-lite",
                "nickname": "Gemini 3.5 Flash-Lite",
                "default": True,
                "description": "Default for analyze_image, extract_text, "
                "detect_objects, compare_images, and optimize_prompt.",
                "best_for": [
                    "Everyday image description and prompt optimization",
                    "Low-cost, low-latency analysis",
                ],
                "thinking_levels": MODEL_THINKING_LEVELS["gemini-3.5-flash-lite"],
                "pricing_per_1m_tokens": {"input": 0.30, "output": 2.50},
            },
            {
                "name": "gemini-3.6-flash",
                "nickname": "Gemini 3.6 Flash",
                "default": False,
                "description": "Balanced Gemini 3.6 workhorse with free-tier "
                "availability and fast multimodal reasoning. "
                + (price_change_note("gemini-3.6-flash", FLASH_BASE_RATES) or ""),
                "best_for": [
                    "General screenshot and document understanding",
                    "Balanced speed and accuracy",
                ],
                "thinking_levels": MODEL_THINKING_LEVELS["gemini-3.6-flash"],
                "pricing_per_1m_tokens": token_rates(
                    "gemini-3.6-flash", FLASH_BASE_RATES
                ),
            },
            {
                "name": "gemini-3.8-flash",
                "nickname": "Gemini 3.8 Flash",
                "default": False,
                "description": "High-accuracy Gemini 3.8 analysis model for "
                "hard OCR and object detection. "
                + (price_change_note("gemini-3.8-flash", FLASH_BASE_RATES) or ""),
                "best_for": [
                    "Hard OCR and structured extraction",
                    "Precise object detection",
                ],
                "thinking_levels": MODEL_THINKING_LEVELS["gemini-3.8-flash"],
                "pricing_per_1m_tokens": token_rates(
                    "gemini-3.8-flash", FLASH_BASE_RATES
                ),
            },
            {
                "name": "gemini-4-hydrogen",
                "nickname": "Gemini 4 Hydrogen",
                "default": False,
                "description": "Gemini 4 daily-driver multimodal model with "
                "1M context and thinking levels up to xhigh.",
                "best_for": [
                    "Multi-image comparison and visual QA",
                    "Grounded visual fact-checking",
                ],
                "thinking_levels": MODEL_THINKING_LEVELS["gemini-4-hydrogen"],
                "pricing_per_1m_tokens": {"input": 1.50, "output": 7.50},
            },
            {
                "name": "gemini-4-neon",
                "nickname": "Gemini 4 Neon",
                "default": False,
                "description": "Fast frontier Gemini 4 model tuned for dense "
                "OCR, diagrams, charts, and UI screenshots.",
                "best_for": [
                    "Dense OCR, handwriting, and stylized text",
                    "Technical diagrams, charts, and UI diffing",
                ],
                "thinking_levels": MODEL_THINKING_LEVELS["gemini-4-neon"],
                "pricing_per_1m_tokens": {"input": 3.00, "output": 15.00},
            },
            {
                "name": "gemini-4-carbon",
                "nickname": "Gemini 4 Carbon",
                "default": False,
                "description": "Strongest Gemini 4 reasoning model for maximum "
                "visual comprehension and complex multi-image synthesis.",
                "best_for": [
                    "Hardest multimodal reasoning across 2-10 images",
                    "Nuanced design and architectural critique",
                ],
                "thinking_levels": MODEL_THINKING_LEVELS["gemini-4-carbon"],
                "pricing_per_1m_tokens": {"input": 4.00, "output": 20.00},
            },
        ]

        decision_models: List[Dict[str, Any]] = [
            {
                "name": "gemini-decision-1",
                "nickname": "Gemini Decision 1",
                "default": True,
                "backend": "gemini_api (v1beta only)",
                "description": "Calibrated structured visual QA model for "
                "evaluate_image (noul yes/no, choice A/B/N, and ordered score "
                "rubrics) with confidence probabilities and zero output-token "
                "billing.",
                "best_for": [
                    "Post-generation brief compliance checklists",
                    "A/B variant ranking across 1-10 images",
                    "Calibrated rubric scoring with confidence probabilities",
                ],
                "question_types": ["noul", "choice", "score"],
                "pricing_per_1m_tokens": {"input": 0.10, "output": 0.00},
            },
        ]

        video_models: List[Dict[str, Any]] = [
            {
                "name": "gemini-omni-1.2-flash",
                "nickname": "Gemini Omni 1.2 Flash",
                "default": True,
                "description": "Unified video + native stereo audio generation "
                "and editing model via the stateless Interactions API "
                "(replaces retired Veo 3.x models).",
                "best_for": [
                    "3-15s text-to-video and image-to-video with stereo audio",
                    "Two-frame interpolation and up to 6 reference images",
                    "Video editing, 3-10s clip extension (up to 30s), and upscaling",
                ],
                "resolutions": ["360p", "720p", "1080p", "4K"],
                "aspect_ratios": ["16:9", "9:16"],
                "duration_seconds": {"generate": "3-15", "extend": "3-10"},
                "pricing_usd_per_second": {"720p": 0.07},
            },
        ]

        return GenerationResult(
            success=True,
            output=f"Found {len(models)} available models",
            data={
                "models": models,
                "analysis_models": analysis_models,
                "decision_models": decision_models,
                "video_models": video_models,
                "recommendation": (
                    "Use quality presets: fast (gemini-3.1-flash-lite-image), "
                    "balanced (gemini-nano-banana-3, default), "
                    "quality (gemini-3-pro-image). "
                    "gemini-nano-banana-3 adds transparent RGBA PNGs, 8K and "
                    "custom WxH dimensions, direct upsampling, hard binary "
                    "masks, generate_svg, decompose_layers, and segment_objects. "
                    "Analysis tools default to gemini-3.5-flash-lite; pass "
                    "model='gemini-4-hydrogen' for daily Gemini 4 analysis, "
                    "'gemini-4-neon' or 'gemini-3.8-flash' for dense OCR, "
                    "'gemini-4-carbon' for deepest multimodal reasoning, "
                    "evaluate_image (gemini-decision-1) for calibrated QA, or "
                    "generate_video / edit_video (gemini-omni-1.2-flash) for video."
                ),
            },
        )
