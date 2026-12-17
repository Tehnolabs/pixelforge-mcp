"""Typed tool results: one pydantic model per result shape.

Each tool registers ``output_schema=result_schema(<Model>)``, so ``tools/list``
advertises a specific outputSchema, and each handler builds its success
payload with ``ok(<Model>(...))``, so the structured content always matches
that schema. Constructing the model checks the payload: a key the model does
not declare, or a value of the wrong type, fails in the handler instead of
reaching a validating client.

Only the keys a handler passes are emitted (``exclude_unset``), so optional
fields stay absent rather than ``null`` unless the handler sets them. Every
field other than ``success`` and ``message`` is optional, so the
``{"success": false, "message": ...}`` failure payload of ``_fail`` also
conforms, as does a billed-call refusal, whose ``retry_after_seconds`` is
declared here on every result. Failures go out as ``isError`` results; some
clients skip validating those, but the specification does not exempt them.

Lists and maps whose items come from model-generated JSON (OCR blocks,
detections, decision answers) or from local files (history entries,
templates, the model catalogue) keep lenient item schemas: the fields the
skills read are declared, and any other key is allowed.
"""

from typing import Any, Dict, List, Optional

from fastmcp.utilities.json_schema import compress_schema, dereference_refs
from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    """A shape the server builds itself: unknown keys are a bug."""

    model_config = ConfigDict(extra="forbid")


class _Lenient(BaseModel):
    """A shape read from model output or local files: unknown keys pass."""

    model_config = ConfigDict(extra="allow")


class ToolResultBase(_Strict):
    """Keys every tool result carries."""

    success: bool = Field(description="True on success; failures set isError too")
    message: str = Field(description="One-line summary, or the failure reason")
    warnings: List[str] = Field(
        default_factory=list,
        description="Non-fatal notes, such as a substituted model or ratio",
    )
    retry_after_seconds: Optional[int] = Field(
        default=None,
        description=(
            "Set on a call refused by the billed-call limits: seconds to "
            "wait before retrying, or null when the call alone exceeds the "
            "per-minute budget and waiting cannot help"
        ),
    )


class LoggedToolResult(ToolResultBase):
    """Result of a tool that writes files: every call is logged to history."""

    generation_id: Optional[str] = Field(
        default=None,
        description=(
            "ID of this call's history entry, on success and on failure; "
            "pass it to get_generation_details. batch_generate sets it only "
            "when no prompt ran and gives each results[] item its own"
        ),
    )


# ------------------------------------------------------------------
# Image tools
# ------------------------------------------------------------------


class SavedImage(_Strict):
    """An image file the tool wrote."""

    path: str = Field(description="Absolute path of the saved file")
    size_bytes: int = Field(description="File size in bytes")
    mime_type: Optional[str] = Field(
        default=None, description="image/png, image/jpeg or image/webp"
    )


class ImageToolResult(LoggedToolResult):
    """Result of an image tool: the saved images and the settings used."""

    images: List[SavedImage] = Field(
        default_factory=list,
        description="Every saved image; images[0].path is the main output",
    )
    output_path: Optional[str] = Field(
        default=None,
        description=(
            "Deprecated alias of images[0].path (transform_image, "
            "upscale_image, advanced_edit); read images[0].path instead"
        ),
    )
    size_bytes: Optional[int] = Field(
        default=None,
        description=(
            "Deprecated alias of images[0].size_bytes (transform_image); "
            "read images[0].size_bytes instead"
        ),
    )
    model: Optional[str] = Field(default=None, description="Image model used")
    image_size: Optional[str] = Field(default=None, description="Output size tier")
    method: Optional[str] = Field(
        default=None, description="How the output was made, e.g. generative"
    )
    details: Optional[Dict[str, Any]] = Field(
        default=None, description="Request settings reported by the API client"
    )
    grounding_sources: Optional[List[Dict[str, Any]]] = Field(
        default=None, description="Search sources when grounding was used"
    )
    partial_failure: Optional[bool] = Field(
        default=None, description="generate_image: some images failed"
    )
    errors: Optional[List[str]] = Field(
        default=None, description="generate_image: one message per failed image"
    )
    operation: Optional[str] = Field(
        default=None, description="transform_image: the operation applied"
    )
    upscale_factor: Optional[str] = Field(
        default=None, description="upscale_image: x2 or x4"
    )
    source_size: Optional[List[int]] = Field(
        default=None, description="upscale_image: source [width, height]"
    )
    output_size: Optional[List[int]] = Field(
        default=None, description="upscale_image: output [width, height]"
    )
    edit_mode: Optional[str] = Field(
        default=None, description="advanced_edit: the edit mode applied"
    )
    mask_used: Optional[bool] = Field(
        default=None, description="advanced_edit: a mask guided the edit"
    )
    mask_mode: Optional[str] = Field(
        default=None, description="advanced_edit: 'hard' (binary PNG) or 'soft'"
    )
    background: Optional[str] = Field(
        default=None,
        description="Background mode of the saved file ('auto', 'opaque', "
        "'transparent'); 'transparent' only when the file has transparent pixels",
    )
    layer_count: Optional[int] = Field(
        default=None,
        description="decompose_layers: number of saved raster layers (0 = background)",
    )
    object_count: Optional[int] = Field(
        default=None,
        description="segment_objects: number of saved transparent RGBA cutouts",
    )


class SvgToolResult(LoggedToolResult):
    """Result of generate_svg (editable layered SVG + composite PNG preview)."""

    svg_path: Optional[str] = Field(
        default=None,
        description=(
            "Absolute path of the saved .svg file (absent on PNG-only fallback)"
        ),
    )
    svg_size_bytes: Optional[int] = Field(
        default=None, description="Size of the saved .svg file in bytes"
    )
    preview_image: Optional[SavedImage] = Field(
        default=None, description="Flattened composite PNG preview"
    )
    images: List[SavedImage] = Field(
        default_factory=list,
        description="Saved raster preview image(s)",
    )
    svg_fallback_only: Optional[bool] = Field(
        default=None,
        description="True when the model returned only the composite PNG preview",
    )
    model: Optional[str] = Field(default=None, description="Image model used")
    image_size: Optional[str] = Field(
        default=None, description="Output resolution tier or custom WxH dimensions"
    )
    aspect_ratio: Optional[str] = Field(
        default=None, description="Aspect ratio used, if set"
    )
    source_image: Optional[str] = Field(
        default=None, description="Input image path when converting image to SVG"
    )


class BatchItem(_Strict):
    """One prompt of a batch."""

    index: int = Field(description="Position of the prompt in the request")
    prompt: str = Field(description="The prompt, cut to 100 characters")
    success: bool = Field(description="True when this image was saved")
    output_path: Optional[str] = Field(
        default=None, description="Absolute path of the saved image"
    )
    error: Optional[str] = Field(default=None, description="Why this image failed")
    generation_id: Optional[str] = Field(
        default=None, description="ID of this prompt's history entry"
    )


class BatchResult(LoggedToolResult):
    """Result of batch_generate."""

    results: List[BatchItem] = Field(
        default_factory=list, description="One entry per prompt, in order"
    )
    total: int = Field(default=0, description="Number of prompts")
    succeeded: int = Field(default=0, description="Images saved")
    failed: int = Field(default=0, description="Images that failed")


# ------------------------------------------------------------------
# Video tools
# ------------------------------------------------------------------


class VideoToolResult(LoggedToolResult):
    """Result of generate_video and edit_video."""

    model: Optional[str] = Field(default=None, description="Video model used")
    task: Optional[str] = Field(
        default=None, description="generate, edit, extend or upscale"
    )
    video_path: Optional[str] = Field(
        default=None, description="Absolute path of the saved MP4"
    )
    video_uri: Optional[str] = Field(
        default=None, description="gs:// URI when the video was written to GCS"
    )
    size_bytes: Optional[int] = Field(
        default=None, description="Size of the saved MP4 in bytes"
    )
    aspect_ratio: Optional[str] = Field(default=None, description="16:9 or 9:16")
    resolution: Optional[str] = Field(default=None, description="Output resolution")
    duration_seconds: Optional[int] = Field(
        default=None, description="Requested clip length in seconds"
    )
    source_video: Optional[str] = Field(
        default=None, description="edit_video: absolute path of the source"
    )


# ------------------------------------------------------------------
# Analysis tools
# ------------------------------------------------------------------


class AnalyzeImageResult(ToolResultBase):
    """Result of analyze_image."""

    analysis: Optional[str] = Field(default=None, description="The model's answer")
    image_path: Optional[str] = Field(
        default=None, description="Absolute path of the analyzed image"
    )


class TextBlock(_Lenient):
    """One OCR block, as the model returned it."""

    text: Any = Field(default=None, description="Text of the block")
    confidence: Any = Field(default=None, description="high, medium or low")


class ExtractTextResult(ToolResultBase):
    """Result of extract_text."""

    text: Optional[str] = Field(default=None, description="All extracted text")
    blocks: List[TextBlock] = Field(
        default_factory=list,
        description="Text blocks; empty when the reply was not parsed as JSON",
    )
    image_path: Optional[str] = Field(
        default=None, description="Absolute path of the image"
    )


class Detection(_Lenient):
    """One detected object, as the model returned it."""

    label: Any = Field(default=None, description="Object label")
    box_2d: Any = Field(
        default=None,
        description="[y_min, x_min, y_max, x_max] normalized to 0-1000",
    )
    confidence: Any = Field(default=None, description="high, medium or low")


class DetectObjectsResult(ToolResultBase):
    """Result of detect_objects."""

    detections: List[Detection] = Field(
        default_factory=list, description="Detected objects"
    )
    count: int = Field(default=0, description="Number of detections")
    image_path: Optional[str] = Field(
        default=None, description="Absolute path of the image"
    )


class CompareImagesResult(ToolResultBase):
    """Result of compare_images."""

    comparison: Optional[str] = Field(default=None, description="The comparison")
    image_count: int = Field(default=0, description="Number of images compared")


class DecisionAnswer(_Lenient):
    """One calibrated answer from the Decisions API."""

    type: Any = Field(default=None, description="noul, choice or score")
    noul: Any = Field(default=None, description="noul: calibrated yes/no belief")
    choice: Any = Field(default=None, description="choice: chosen option ID")
    score: Any = Field(default=None, description="score: chosen rubric level")
    confidence: Any = Field(default=None, description="Calibrated confidence")
    probabilities: Any = Field(default=None, description="Per-option probabilities")
    legend: Any = Field(default=None, description="Labels for the probabilities")


class EvaluateImageResult(ToolResultBase):
    """Result of evaluate_image."""

    model: Optional[str] = Field(default=None, description="Decision model used")
    answers: Dict[str, DecisionAnswer] = Field(
        default_factory=dict, description="Answers keyed by question ID"
    )
    question_count: int = Field(default=0, description="Questions answered")
    image_count: int = Field(default=0, description="Images evaluated")


# ------------------------------------------------------------------
# Utility tools
# ------------------------------------------------------------------


class OptimizePromptResult(ToolResultBase):
    """Result of optimize_prompt."""

    original_prompt: Optional[str] = Field(default=None, description="Input prompt")
    enhanced_prompt: Optional[str] = Field(
        default=None, description="The rewritten prompt"
    )
    style: Optional[str] = Field(default=None, description="Requested style")


class TemplateListResult(ToolResultBase):
    """Result of list_templates."""

    templates: List[Dict[str, Any]] = Field(
        default_factory=list, description="Templates from prompts.yaml"
    )
    count: int = Field(default=0, description="Number of templates listed")
    categories: List[str] = Field(
        default_factory=list, description="Every template category"
    )
    filter: Optional[str] = Field(default=None, description="Category filter used")


class ApplyTemplateResult(ToolResultBase):
    """Result of apply_template."""

    name: Optional[str] = Field(default=None, description="Template name")
    category: Optional[str] = Field(default=None, description="Template category")
    rendered_prompt: Optional[str] = Field(
        default=None, description="Ready-to-use prompt"
    )
    recommended_model: Optional[str] = Field(
        default=None, description="Model the template suits"
    )
    recommended_aspect_ratio: Optional[str] = Field(
        default=None, description="Aspect ratio the template suits"
    )
    available_templates: Optional[List[str]] = Field(
        default=None, description="Failure only: every template name"
    )


class CostEstimate(_Strict):
    """Price of one model for the requested operation."""

    model: str = Field(description="Model ID")
    unit_cost_usd: float = Field(description="Price per image, call or clip")
    total_cost_usd: float = Field(description="unit_cost_usd times the count")


class CostEstimateResult(ToolResultBase):
    """Result of estimate_cost."""

    operation: Optional[str] = Field(default=None, description="Priced operation")
    number_of_images: Optional[int] = Field(
        default=None, description="Images, calls or clips priced"
    )
    estimates: List[CostEstimate] = Field(
        default_factory=list, description="One entry per model priced"
    )
    model: Optional[str] = Field(
        default=None, description="Single-model request: the model"
    )
    unit_cost_usd: Optional[float] = Field(
        default=None, description="Single-model request: price per unit"
    )
    total_cost_usd: Optional[float] = Field(
        default=None, description="Single-model request: total price"
    )
    note: Optional[str] = Field(default=None, description="Pricing caveat")


class ModelCatalogResult(ToolResultBase):
    """Result of list_available_models."""

    models: List[Dict[str, Any]] = Field(
        default_factory=list, description="Image models"
    )
    analysis_models: List[Dict[str, Any]] = Field(
        default_factory=list, description="Analysis and text models"
    )
    decision_models: List[Dict[str, Any]] = Field(
        default_factory=list, description="Decision models (evaluate_image)"
    )
    video_models: List[Dict[str, Any]] = Field(
        default_factory=list, description="Video models"
    )
    recommendation: Optional[str] = Field(
        default=None, description="Model selection guidance"
    )
    note: Optional[str] = Field(default=None, description="Usage note")


# ------------------------------------------------------------------
# History tools
# ------------------------------------------------------------------


class HistoryEntry(_Lenient):
    """One generation history entry."""

    id: Optional[str] = Field(default=None, description="Generation ID")
    timestamp: Optional[str] = Field(default=None, description="ISO 8601 time")
    tool: Optional[str] = Field(default=None, description="Tool that ran")
    params: Optional[Dict[str, Any]] = Field(
        default=None, description="Main request parameters"
    )
    success: Optional[bool] = Field(
        default=None, description="Whether the generation succeeded"
    )
    output_paths: Optional[List[str]] = Field(
        default=None, description="Files the generation wrote"
    )
    model: Optional[str] = Field(default=None, description="Model used")
    error: Optional[str] = Field(default=None, description="Failure reason")


class HistoryPageResult(ToolResultBase):
    """Result of list_history."""

    entries: List[HistoryEntry] = Field(
        default_factory=list, description="Entries, newest first"
    )
    count: int = Field(default=0, description="Entries in this page")
    total: int = Field(default=0, description="Entries matching the filter")
    offset: int = Field(default=0, description="Entries skipped")
    limit: int = Field(default=0, description="Page size requested")


class HistoryEntryResult(ToolResultBase):
    """Result of get_generation_details.

    entry holds the history entry. Its keys other than success are also
    copied to the top level for one minor release; the entry's own success
    is only under entry.
    """

    entry: Optional[HistoryEntry] = Field(default=None, description="The history entry")
    id: Optional[str] = Field(default=None, description="Deprecated: entry.id")
    timestamp: Optional[str] = Field(
        default=None, description="Deprecated: entry.timestamp"
    )
    tool: Optional[str] = Field(default=None, description="Deprecated: entry.tool")
    params: Optional[Dict[str, Any]] = Field(
        default=None, description="Deprecated: entry.params"
    )
    output_paths: Optional[List[str]] = Field(
        default=None, description="Deprecated: entry.output_paths"
    )
    model: Optional[str] = Field(default=None, description="Deprecated: entry.model")
    error: Optional[str] = Field(default=None, description="Deprecated: entry.error")


# ------------------------------------------------------------------
# Server info
# ------------------------------------------------------------------


class ServerSection(_Strict):
    name: str = Field(description="Server name")
    version: str = Field(description="Running server version")
    log_level: str = Field(description="Log level")


class StorageSection(_Strict):
    output_directory: str = Field(description="Absolute output directory")
    allowed_input_dirs: List[str] = Field(
        description="Input allowlist; empty means any readable path"
    )


class ImagenSection(_Strict):
    default_model: str = Field(description="Default image model")
    default_aspect_ratio: str = Field(description="Default aspect ratio")
    default_temperature: float = Field(description="Default temperature")


class BackendSection(_Strict):
    name: str = Field(description="gemini_api or vertex_ai")
    project_id: Optional[str] = Field(description="Vertex AI project, if any")
    location: str = Field(description="Vertex AI location")


class TimeoutsSection(_Strict):
    http_timeout_sec: float = Field(
        description="Per-attempt limit for image, analysis and prompt requests"
    )
    video_http_timeout_sec: float = Field(
        description="Per-attempt limit for video requests"
    )
    retry_attempts: int = Field(description="Attempts per image or analysis call")
    video_retry_attempts: int = Field(description="Attempts per video call")
    tool_timeout_sec: float = Field(
        description="Tool limit for analysis, prompt, batch_generate and "
        "remove_background calls; the long image tools use the larger of this "
        "and video_tool_timeout_sec"
    )
    video_tool_timeout_sec: float = Field(
        description="Tool limit for generate_video and edit_video, and for "
        "the image tools that can run long renders"
    )


class LimitsSection(_Strict):
    max_concurrent_billed_calls: int = Field(
        description="Billed tool calls that may run at once; 0 means no limit"
    )
    max_billed_units_per_minute: int = Field(
        description="Billed units admitted per 60 seconds; 0 means no limit"
    )
    unit: str = Field(description="What one billed unit is")


class VertexSection(_Strict):
    enabled: bool = Field(description="A Vertex AI project is configured")
    active: bool = Field(description="Vertex AI is the active backend")
    project_id: Optional[str] = Field(description="Vertex AI project, if any")
    location: str = Field(description="Vertex AI location")
    setup: str = Field(description="How to enable Vertex AI")


class ServerInfoResult(ToolResultBase):
    """Result of get_server_info."""

    server: Optional[ServerSection] = None
    storage: Optional[StorageSection] = None
    imagen: Optional[ImagenSection] = None
    backend: Optional[BackendSection] = None
    tools: Optional[Dict[str, List[str]]] = Field(
        default=None, description="Tool names by group"
    )
    vertex_ai: Optional[VertexSection] = None
    timeouts: Optional[TimeoutsSection] = None
    limits: Optional[LimitsSection] = None
    features: Optional[Dict[str, str]] = Field(
        default=None, description="Feature overview"
    )


# ------------------------------------------------------------------
# Tool to model table and helpers
# ------------------------------------------------------------------

RESULT_MODELS: Dict[str, type[ToolResultBase]] = {
    "generate_image": ImageToolResult,
    "edit_image": ImageToolResult,
    "remove_background": ImageToolResult,
    "transform_image": ImageToolResult,
    "upscale_image": ImageToolResult,
    "advanced_edit": ImageToolResult,
    "generate_svg": SvgToolResult,
    "decompose_layers": ImageToolResult,
    "segment_objects": ImageToolResult,
    "batch_generate": BatchResult,
    "generate_video": VideoToolResult,
    "edit_video": VideoToolResult,
    "analyze_image": AnalyzeImageResult,
    "extract_text": ExtractTextResult,
    "detect_objects": DetectObjectsResult,
    "compare_images": CompareImagesResult,
    "evaluate_image": EvaluateImageResult,
    "optimize_prompt": OptimizePromptResult,
    "list_templates": TemplateListResult,
    "apply_template": ApplyTemplateResult,
    "estimate_cost": CostEstimateResult,
    "list_available_models": ModelCatalogResult,
    "get_server_info": ServerInfoResult,
    "list_history": HistoryPageResult,
    "get_generation_details": HistoryEntryResult,
}
"""The result model of every registered tool; a unit test checks the keys."""


def result_schema(tool: str) -> Dict[str, Any]:
    """The outputSchema of ``tool``: its result model, inlined, no titles."""
    schema = RESULT_MODELS[tool].model_json_schema(mode="serialization")
    return compress_schema(dereference_refs(schema), prune_titles=True)


def ok(result: ToolResultBase) -> Dict[str, Any]:
    """Structured content for a success: the keys the handler set, as JSON."""
    return result.model_dump(mode="json", exclude_unset=True)
