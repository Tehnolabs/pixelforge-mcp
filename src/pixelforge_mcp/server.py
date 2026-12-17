"""Main MCP server implementation for PixelForge."""

import asyncio
import contextlib
import logging
import sys
import unicodedata
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, TypeVar

import mcp.types as mt
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.server.dependencies import get_context
from fastmcp.server.lifespan import lifespan
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools import ToolResult
from mcp.shared.exceptions import MCPError
from mcp.types import ResourceLink, ToolAnnotations
from pydantic import ValidationError

from .catalog import (
    TOOL_CATALOG,
    file_tools,
    history_tools,
    tool_tags,
    tools_by_group,
)
from .config import VERSION, LimitsConfig, get_config, resource_links_enabled
from .guard import (
    BILLED_TOOLS,
    SLOT_WAIT_SEC,
    UNIT_DESCRIPTION,
    BilledCallLimiter,
    Refusal,
    billed_units,
)
from .icons import SERVER_ICONS, TOOL_ICONS, WEBSITE_URL
from .instructions import SERVER_INSTRUCTIONS
from .results import (
    AnalyzeImageResult,
    ApplyTemplateResult,
    BatchItem,
    BatchResult,
    CompareImagesResult,
    CostEstimate,
    CostEstimateResult,
    Detection,
    DetectObjectsResult,
    EvaluateImageResult,
    ExtractTextResult,
    HistoryEntry,
    HistoryEntryResult,
    HistoryPageResult,
    ImageToolResult,
    ModelCatalogResult,
    OptimizePromptResult,
    SavedImage,
    ServerInfoResult,
    SvgToolResult,
    TemplateListResult,
    TextBlock,
    VideoToolResult,
    ok,
    result_schema,
)
from .timeouts import RETRY_ATTEMPTS, VIDEO_RETRY_ATTEMPTS, TimeoutSettings
from .utils import history as history_module
from .utils.api_client import GenerationResult, ImagenAPIClient
from .utils.validation import (
    COST_TABLE,
    DEFAULT_MODEL,
    FORMAT_EXTENSIONS,
    QUALITY_PRESETS,
    VIDEO_MIME_TYPES,
    AdvancedEditInput,
    AdvancedEditModeParam,
    AnalysisModelParam,
    AnalyzeImageInput,
    ApplyTemplateInput,
    AspectRatioParam,
    BatchGenerateInput,
    BatchPromptsParam,
    CompareImagePathsParam,
    CompareImagesInput,
    CostImageCountParam,
    CostModelParam,
    CostOperationParam,
    DecisionModelParam,
    DecisionQuestionsParam,
    DecomposeLayersInput,
    DecomposeLayersParam,
    DetectObjectsInput,
    DirectUpscaleSizeParam,
    EditImageInput,
    EditVideoInput,
    EstimateCostInput,
    EvaluateImageInput,
    EvaluateImagePathsParam,
    ExtractTextInput,
    FlipDirectionParam,
    GenerateImageInput,
    GenerateSvgInput,
    GenerateVideoInput,
    HistoryLimitParam,
    HistoryOffsetParam,
    ImageBackgroundParam,
    ImageCountParam,
    ImageGroundingParam,
    ImageModelParam,
    ImageSizeParam,
    LayerImageSizeParam,
    ListTemplatesInput,
    MaskModeParam,
    NonNegativeFloatParam,
    OpacityParam,
    OptimizePromptInput,
    OptionalAspectRatioParam,
    OptionalVideoAspectRatioParam,
    OptionalVideoResolutionParam,
    OutputFormatParam,
    PersonGenerationParam,
    PromptStyleParam,
    QualityParam,
    ReferenceImagesParam,
    RemoveBackgroundInput,
    RequiredThinkingLevelParam,
    SafetySettingParam,
    SegmentObjectsInput,
    SegmentObjectsParam,
    SegmentPlacementParam,
    SvgImageSizeParam,
    TemperatureParam,
    ThinkingBudgetParam,
    ThinkingLevelParam,
    TransformImageInput,
    TransformOperationParam,
    UpscaleFactorParam,
    UpscaleImageInput,
    VideoAspectRatioParam,
    VideoDurationParam,
    VideoEditTaskParam,
    VideoExtendDurationParam,
    VideoModelParam,
    VideoReferenceImagesParam,
    VideoResolutionParam,
    WatermarkPositionParam,
    unit_cost,
    validate_hard_mask_pair,
)

# Logging is configured in main(), never at import, so code that imports or
# embeds the server keeps its own logging setup. Logs go to stderr: on the
# stdio transport, stdout carries JSON-RPC only.
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
# HTTP client loggers that write every request URL at INFO (on Vertex AI the
# URL names the project and location). Kept at WARNING unless the server runs
# at DEBUG.
HTTP_LOGGERS = ("httpx", "httpx2")
logger = logging.getLogger(__name__)

_T = TypeVar("_T")


# Per-attempt HTTP timeouts from the environment, and the tool timeouts
# derived from them. Read once at import (no filesystem access): FastMCP
# fixes each tool's timeout when the tool is registered.
TIMEOUTS = TimeoutSettings.from_env()


# Image tools that can run multi-minute renders (4K/8K, direct upsampling,
# layered SVG, layer decomposition, multi-object segmentation) on the long
# per-attempt budget. Their other calls keep the standard one, so the tool
# timeout covers whichever of the two is larger. A tool that can send a long
# render belongs here, and the attempts its error message reports follow the
# same flag in api_client.py.
LONG_IMAGE_TOOLS = frozenset(
    {
        "generate_image",
        "edit_image",
        "advanced_edit",
        "upscale_image",
        "generate_svg",
        "decompose_layers",
        "segment_objects",
    }
)


def tool_timeout(name: str) -> Optional[float]:
    """FastMCP timeout for a tool, in seconds; None for local tools.

    Every billed tool calls Google and gets a timeout longer than the usual
    worst case of its retry sequence, so a stalled request normally ends with
    the SDK's timeout message. The HTTP timeout bounds each connect, write
    and read wait, not a whole attempt, so this limit is the hard upper bound.
    """
    info = TOOL_CATALOG[name]
    if not info.billed:
        return None
    if info.group == "video":
        return TIMEOUTS.video_tool_timeout_sec
    if name in LONG_IMAGE_TOOLS:
        return max(TIMEOUTS.api_tool_timeout_sec, TIMEOUTS.video_tool_timeout_sec)
    return TIMEOUTS.api_tool_timeout_sec


# How long a client on the 2026-07-28 protocol may reuse a cacheable result
# (SEP-2549). The tool list and instructions are fixed at import, so a new tool
# set only arrives with a new process. FastMCP applies the hint to every
# cacheable method, resources/read included: if resources are ever added,
# return per-read hints from them or lower this value.
CACHE_TTL_SEC = 3600


@lifespan
async def app_lifespan(server: FastMCP[Any]) -> AsyncIterator[dict[str, Any]]:
    """Close the cached API client when the last session ends.

    The client stays lazy: it is built on the first tool call that needs it,
    never here, so startup and get_server_info need no credentials. FastMCP
    runs this teardown each time its session count drops to zero, so a later
    session in the same process builds a fresh client.
    """
    try:
        yield {}
    finally:
        await reset_api_client()


# Initialize FastMCP server
mcp = FastMCP(
    "pixelforge-mcp",
    version=VERSION,
    instructions=SERVER_INSTRUCTIONS,
    website_url=WEBSITE_URL,
    icons=SERVER_ICONS,
    cache_ttl=CACHE_TTL_SEC,
    cache_scope="private",
    # Every tool reports its own failures through _fail(); anything that
    # still escapes a handler is a bug, and its text stays in the logs.
    mask_error_details=True,
    lifespan=app_lifespan,
)


# Tools whose calls are logged to the generation history, success or failure.
HISTORY_TOOLS = frozenset(history_tools())


async def _log_history(**fields: Any) -> Optional[str]:
    """Append a history entry in a worker thread and return its ID.

    The history log rewrites its JSON file on every entry; the write stays
    off the event loop, and GenerationHistory serialises concurrent writers.
    A history that cannot be reached (for example a config that fails to
    load) only logs a warning and returns None: the tool result stands.
    """
    try:
        history = history_module.get_history()
        return await asyncio.to_thread(history.log, **fields)
    except Exception as e:
        logger.warning("Could not log %s to history: %s", fields.get("tool"), e)
        return None


def _history_model(payload: Dict[str, Any], arguments: Dict[str, Any]) -> Any:
    """The model a call used: from its result, else its arguments or preset."""
    details = payload.get("details")
    for value in (
        payload.get("model"),
        details.get("model") if isinstance(details, dict) else None,
        arguments.get("model"),
    ):
        if isinstance(value, str) and value:
            return value
    quality = arguments.get("quality")
    if isinstance(quality, str):
        preset = QUALITY_PRESETS.get(quality.strip().lower())
        if preset:
            return preset["model"]
    return None


def _history_error(payload: Dict[str, Any], success: bool) -> Optional[str]:
    """The failure reason, with per-image errors; None for a clean success."""
    errors = payload.get("errors")
    joined = "; ".join(str(e) for e in errors) if isinstance(errors, list) else ""
    if success:
        return joined or None
    message = str(payload.get("message") or payload.get("error") or "Unknown error")
    return f"{message}: {joined}" if joined else message


def _with_generation_id(result: ToolResult, generation_id: str) -> ToolResult:
    """``result`` with ``generation_id`` in structured content and its JSON copy.

    The first content block is the JSON text of the structured content; any
    blocks after it (resource links) are kept.
    """
    payload = {**(result.structured_content or {}), "generation_id": generation_id}
    text = ToolResult(structured_content=payload).content
    return ToolResult(
        content=[*text, *result.content[1:]],
        structured_content=payload,
        meta=result.meta,
        is_error=result.is_error,
    )


class HistoryMiddleware(Middleware):
    """Log every call of a tool that writes files and return its generation_id.

    It runs outside every other middleware, so successes, failures,
    validation errors, billed-call refusals and tool timeouts are all
    logged: ``success`` and ``error`` follow the result, the parameters are
    the call's non-null arguments, and the output paths are the saved files
    (or ``video_uri``) the result lists. ``generation_id`` is added to the
    structured content and its JSON text copy. batch_generate logs one
    entry per prompt itself; this only logs a batch that never reached its
    prompts. A cancelled call returns nothing and is not logged here. An
    exception that raises through (an argument FastMCP rejects before the
    handler runs, or a crash that mask_error_details hides) is logged and
    re-raised, so the client gets FastMCP's error without a generation_id.
    """

    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        name = context.message.name
        if name not in HISTORY_TOOLS:
            return await call_next(context)
        arguments = dict(context.message.arguments or {})
        params = {k: v for k, v in arguments.items() if v is not None}
        try:
            result = await call_next(context)
        except Exception as e:
            # The client gets FastMCP's own error; the history keeps the call.
            await _log_history(
                tool=name,
                params=params,
                success=False,
                model=_history_model({}, arguments),
                error=str(e) or type(e).__name__,
            )
            raise
        payload = result.structured_content
        if payload is None:
            return result
        items = payload.get("results")
        if isinstance(items, list) and any(
            isinstance(item, dict) and item.get("generation_id") for item in items
        ):
            return result
        success = not result.is_error and payload.get("success") is True
        output_paths = _saved_file_paths(payload)
        if payload.get("video_uri") and not payload.get("video_path"):
            output_paths.append(str(payload["video_uri"]))
        generation_id = await _log_history(
            tool=name,
            params=params,
            success=success,
            output_paths=output_paths,
            model=_history_model(payload, arguments),
            error=_history_error(payload, success),
        )
        if generation_id is None:
            return result
        return _with_generation_id(result, generation_id)


mcp.add_middleware(HistoryMiddleware())


def _tool_timeout_message(name: str, seconds: Optional[float]) -> str:
    limit = f" after {seconds:g} s" if seconds else ""
    return (
        f"{name} timed out{limit}, the server's limit for this tool. The "
        "request to Google may still have been processed and billed; check "
        "the output directory before retrying."
    )


class ToolTimeoutMiddleware(Middleware):
    """Turn a FastMCP tool timeout into a readable error result.

    With mask_error_details=True, FastMCP reports a tool that ran past its
    timeout only as "Error calling tool '<name>'". This keeps the masking
    for real crashes and returns the usual failure payload for a timeout,
    including the warning that the request may have been billed.
    """

    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        try:
            return await call_next(context)
        except ToolError as e:
            cause = e.__cause__
            if isinstance(cause, MCPError) and "timed out" in cause.message:
                name = context.message.name
                ctx = context.fastmcp_context
                tool = await ctx.fastmcp.get_tool(name) if ctx else None
                seconds = getattr(tool, "timeout", None)
                logger.warning(f"Tool {name!r} timed out")
                return _fail(_tool_timeout_message(name, seconds))
            raise


mcp.add_middleware(ToolTimeoutMiddleware())


def _billed_limits() -> LimitsConfig:
    """The billed-call limits in effect; the defaults if config fails to load.

    A config that cannot load makes the tool itself fail with its hint, so
    the guard only needs limits that keep it working.
    """
    try:
        return get_config().limits
    except Exception as e:
        logger.warning(f"Using default billed-call limits: {e}")
        return LimitsConfig()


def _refused(refusal: Refusal) -> ToolResult:
    """A refusal as a failure result whose payload always has the same keys.

    ``retry_after_seconds`` is present on every refusal: the seconds to
    wait, or null when the call alone exceeds the per-minute budget.
    """
    return _fail(refusal.message, retry_after_seconds=refusal.retry_after_seconds)


class BilledCallGuard(Middleware):
    """Apply the concurrency and unit-per-minute limits to billed tools.

    Tools marked billed in TOOL_CATALOG pass through; every other request,
    tools/list included, is untouched. A refused call returns the usual
    failure payload with isError=true and a ``retry_after_seconds`` hint
    (null when waiting cannot help), never a JSON-RPC error.
    """

    def __init__(self) -> None:
        self.limiter = BilledCallLimiter()

    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        name = context.message.name
        if name not in BILLED_TOOLS:
            return await call_next(context)
        limits = _billed_limits()
        units = billed_units(name, context.message.arguments)
        charge = self.limiter.charge(name, units, limits.max_billed_units_per_minute)
        if isinstance(charge, Refusal):
            logger.warning(f"Refused {name}: {charge.message}")
            return _refused(charge)
        acquired = False
        try:
            acquired = await self.limiter.acquire_slot(
                limits.max_concurrent_billed_calls, SLOT_WAIT_SEC
            )
        finally:
            # A call that never ran (no slot in time, or cancelled while
            # waiting) gets its units back.
            if not acquired:
                self.limiter.refund(charge)
        if not acquired:
            refusal = self.limiter.slot_refusal(
                name, limits.max_concurrent_billed_calls, SLOT_WAIT_SEC
            )
            logger.warning(f"Refused {name}: {refusal.message}")
            return _refused(refusal)
        try:
            return await call_next(context)
        finally:
            self.limiter.release_slot()


BILLED_CALL_GUARD = BilledCallGuard()
mcp.add_middleware(BILLED_CALL_GUARD)


# Tools whose successful results list saved files; only these get links.
FILE_TOOLS = frozenset(file_tools())


def _saved_file_paths(payload: Dict[str, Any]) -> List[str]:
    """Local files a successful result lists, in result order.

    Image tools list ``images[].path``, SVG tools also list ``svg_path``,
    batch_generate lists the ``output_path`` of each item that succeeded,
    and video tools list ``video_path`` (absent when the video only went to
    ``video_uri``, which gets no link).
    """
    paths: List[str] = []
    if payload.get("svg_path"):
        paths.append(str(payload["svg_path"]))
    for image in payload.get("images") or []:
        if isinstance(image, dict) and image.get("path"):
            paths.append(str(image["path"]))
    for item in payload.get("results") or []:
        if isinstance(item, dict) and item.get("success") and item.get("output_path"):
            paths.append(str(item["output_path"]))
    if payload.get("video_path"):
        paths.append(str(payload["video_path"]))
    return paths


def _file_links(paths: List[str]) -> List[ResourceLink]:
    """One file:// resource_link per listed file that is on disk."""
    links: List[ResourceLink] = []
    seen: set[str] = set()
    for raw in paths:
        path = Path(raw).absolute()
        if not path.is_file():
            continue
        uri = path.as_uri()
        if uri in seen:
            continue
        seen.add(uri)
        suffix = path.suffix.lower()
        links.append(
            ResourceLink(
                type="resource_link",
                uri=uri,
                name=path.name,
                mime_type=_IMAGE_MIME_TYPES.get(suffix) or VIDEO_MIME_TYPES.get(suffix),
                size=path.stat().st_size,
            )
        )
    return links


class ResourceLinkMiddleware(Middleware):
    """Add a resource_link block per saved file when PIXELFORGE_RESOURCE_LINKS is on.

    The JSON text block stays first and structuredContent is unchanged, so
    the outputSchema each tool advertises still holds. Failures, refusals
    and tools that write no files pass through untouched. The flag is read
    on every call and is off by default: the links point at local files
    that hosts must open themselves, since the server lists no resources.
    """

    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        result = await call_next(context)
        if context.message.name not in FILE_TOOLS or not resource_links_enabled():
            return result
        payload = result.structured_content
        if result.is_error or not payload or payload.get("success") is not True:
            return result
        links = _file_links(_saved_file_paths(payload))
        if not links:
            return result
        return ToolResult(
            content=[*result.content, *links],
            structured_content=payload,
            meta=result.meta,
            is_error=result.is_error,
        )


mcp.add_middleware(ResourceLinkMiddleware())


# Tool annotation presets. Hosts use these hints to decide when to ask for
# confirmation and which calls may run in parallel; they are advisory only.
# Reads that stay on this machine (config, templates, history, price tables).
LOCAL_READ = ToolAnnotations(read_only_hint=True, open_world_hint=False)
# Reads that send images or text to Google and are billed per call.
REMOTE_READ = ToolAnnotations(read_only_hint=True, open_world_hint=True)
# Billed generation that only ever writes new, timestamped files.
BILLED_WRITE = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=False,
    idempotent_hint=False,
    open_world_hint=True,
)
# Billed generation whose output_filename can replace an existing file.
BILLED_OVERWRITE = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=True,
    idempotent_hint=False,
    open_world_hint=True,
)
# Local image processing whose output_filename can replace an existing file.
LOCAL_OVERWRITE = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=True,
    idempotent_hint=False,
    open_world_hint=False,
)


# Initialize API client (will be set on first use)
_client: Optional[ImagenAPIClient] = None


def get_api_client() -> ImagenAPIClient:
    """Get or create API client instance."""
    global _client
    if _client is None:
        config = get_config()
        api_key = (
            config.imagen.api_key.get_secret_value() if config.imagen.api_key else None
        )
        _client = ImagenAPIClient(
            model_name=config.imagen.default_model,
            api_key=api_key,
            log_images=False,
            backend=config.backend,
            project_id=config.vertex.project_id,
            location=config.vertex.location,
            http_timeout_sec=TIMEOUTS.http_timeout_sec,
            video_http_timeout_sec=TIMEOUTS.video_http_timeout_sec,
        )
    return _client


async def reset_api_client() -> None:
    """Close and forget the cached API client; the next call builds a new one.

    Does nothing when no client was created, so it needs no credentials.
    """
    global _client
    client, _client = _client, None
    if client is not None:
        await client.aclose()


class OutputPathError(Exception):
    """An output path is taken, or would leave the output directory."""


class OutputPathTakenError(OutputPathError):
    """An output path exists, or another call is writing it right now."""


class _ClaimScope:
    """The output paths one tool call has reserved while it runs."""

    __slots__ = ("paths",)

    def __init__(self) -> None:
        self.paths: set[str] = set()


# Paths a running call has claimed, by `_claim_key`. An existing-file check
# alone cannot tell two overlapping calls apart: neither file exists until its
# render finishes, so both calls would pass it, both would be billed, and the
# second would replace the first. The registry is read and written on the
# event loop only, with no await between a check and its reservation.
_IN_FLIGHT_PATHS: Dict[str, _ClaimScope] = {}

# The scope of the tool call being handled. None outside a tool call (a
# handler called directly), where paths are checked but not reserved.
_claim_scope: ContextVar[Optional[_ClaimScope]] = ContextVar(
    "pixelforge_claim_scope", default=None
)

# Suffixes tried on a generated name before giving up.
GENERATED_NAME_ATTEMPTS = 100


def _claim_key(resolved: Path) -> str:
    """Registry key for a resolved path, with case and Unicode form folded.

    macOS and Windows keep output directories on case-insensitive
    filesystems by default, where ``Logo.png`` and ``logo.png`` (or an NFC
    and an NFD spelling of one name) are a single file, so the key must not
    tell them apart. Folding everywhere can only refuse two names that differ
    by case while another call is writing one of them.
    """
    return unicodedata.normalize("NFC", str(resolved).casefold())


def _release_claims(scope: _ClaimScope) -> None:
    """Free every path a finished call reserved."""
    for path in scope.paths:
        if _IN_FLIGHT_PATHS.get(path) is scope:
            del _IN_FLIGHT_PATHS[path]
    scope.paths.clear()


class OutputClaimMiddleware(Middleware):
    """Free a call's reserved output paths when the call ends.

    It runs inside every other middleware, next to the handler, so a call
    that a limit or validation refused never reserves anything. The paths
    are released whether the call succeeded, failed, timed out or was
    cancelled. A tool timeout does not stop a worker thread that is still
    writing a file, but the write is atomic: the later call sees the finished
    file or none.
    """

    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        if context.message.name not in FILE_TOOLS:
            return await call_next(context)
        scope = _ClaimScope()
        token = _claim_scope.set(scope)
        try:
            return await call_next(context)
        finally:
            _release_claims(scope)
            _claim_scope.reset(token)


mcp.add_middleware(OutputClaimMiddleware())


def _check_output_path(path: Path, overwrite: bool) -> Path:
    """Raise unless a tool may write ``path``; return the resolved path.

    Output names cannot contain separators, so the containment check only
    catches a symlink placed inside the output directory. A path another
    running call has reserved is refused whatever ``overwrite`` says; an
    existing file is kept unless the caller passed overwrite=true.
    """
    out_dir = get_config().storage.output_dir.resolve()
    resolved = path.resolve()
    if not resolved.is_relative_to(out_dir):
        raise OutputPathError(
            f"{path.name} resolves outside the output directory {out_dir}"
        )
    holder = _IN_FLIGHT_PATHS.get(_claim_key(resolved))
    if holder is not None and holder is not _claim_scope.get():
        raise OutputPathTakenError(
            f"{path.name} is being written by another call. "
            "Choose another output_filename."
        )
    if path.exists() and not overwrite:
        raise OutputPathTakenError(
            f"{path.name} already exists in {out_dir}. Pass overwrite=true "
            "to replace it, or choose another output_filename."
        )
    return resolved


def _reserve_output_paths(resolved: Sequence[Path]) -> None:
    """Reserve checked paths for the running call (nothing outside a call)."""
    scope = _claim_scope.get()
    if scope is None:
        return
    for path in resolved:
        key = _claim_key(path)
        _IN_FLIGHT_PATHS[key] = scope
        scope.paths.add(key)


def _claim_paths(paths: Sequence[Path], overwrite: bool) -> List[Path]:
    """Check that a tool may write every path, then reserve them for the call.

    All or nothing: one taken path leaves the others unreserved. Called
    before any billed work, so a taken name fails the call before it is
    charged.
    """
    _reserve_output_paths([_check_output_path(path, overwrite) for path in paths])
    return list(paths)


def _claim_output_path(path: Path, overwrite: bool) -> Path:
    """Check that a tool may write ``path`` and reserve it for the call."""
    return _claim_paths([path], overwrite)[0]


def _claim_generated_paths(
    paths_for: Callable[[str], Sequence[Path]], stem: str, overwrite: bool
) -> List[Path]:
    """Claim the paths ``paths_for(stem)`` names, with a free generated stem.

    A generated name carries a millisecond timestamp, so calls started in
    the same millisecond would pick the same one. While a path of the set is
    taken, ``_1``, ``_2`` and so on are added to the stem and the whole set
    is claimed again. Any other error, such as a path outside the output
    directory, is raised at once.
    """
    for attempt in range(GENERATED_NAME_ATTEMPTS):
        candidate = stem if attempt == 0 else f"{stem}_{attempt}"
        try:
            return _claim_paths(paths_for(candidate), overwrite)
        except OutputPathTakenError:
            continue
    raise OutputPathError(
        f"No free filename starting with {stem} after "
        f"{GENERATED_NAME_ATTEMPTS} tries. Choose an output_filename."
    )


def _generated_stem(prefix: str) -> str:
    """A filename stem made of ``prefix`` and the current time in milliseconds."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    return f"{prefix}_{timestamp}"


def generate_output_path(
    filename: Optional[str] = None,
    prefix: str = "generated",
    output_format: str = "png",
    overwrite: bool = False,
) -> Path:
    """Build and claim the output path for an image.

    Raises OutputPathError when a named file exists or is being written by
    another call (and overwrite is false for an existing one), so callers
    check it before any billed call. A generated name never collides: it
    gets a numeric suffix while another call holds it.
    """
    output_dir = get_config().storage.output_dir
    if filename:
        return _claim_output_path(output_dir / filename, overwrite)

    ext = FORMAT_EXTENSIONS.get(output_format, ".png")
    (path,) = _claim_generated_paths(
        lambda stem: [output_dir / f"{stem}{ext}"],
        _generated_stem(prefix),
        overwrite,
    )
    return path


def generate_svg_output_paths(
    filename: Optional[str] = None,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """Build and claim both the .svg and composite _preview.png output paths."""
    output_dir = get_config().storage.output_dir
    if filename:
        svg_path, preview_path = _claim_paths(
            [
                output_dir / filename,
                output_dir / f"{Path(filename).stem}_preview.png",
            ],
            overwrite,
        )
    else:
        svg_path, preview_path = _claim_generated_paths(
            lambda stem: [
                output_dir / f"{stem}.svg",
                output_dir / f"{stem}_preview.png",
            ],
            _generated_stem("svg"),
            overwrite,
        )
    return svg_path, preview_path


def _claim_series_paths(
    prefix: Optional[str],
    default_prefix: str,
    separator: str,
    count: int,
    overwrite: bool = False,
) -> List[Path]:
    """Build and claim ``count`` numbered PNG output paths before a billed call."""
    output_dir = get_config().storage.output_dir

    def series(stem: str) -> List[Path]:
        return [output_dir / f"{stem}{separator}{idx}.png" for idx in range(count)]

    if prefix:
        return _claim_paths(series(prefix), overwrite)
    return _claim_generated_paths(series, _generated_stem(default_prefix), overwrite)


def _fail(message: str, **extra: Any) -> ToolResult:
    """Return a tool failure as an MCP error result (isError=true).

    The structured content and the JSON text block both carry
    ``{"success": False, "message": ..., **extra}``, the same payload the
    tools returned before failures were flagged at the protocol level.
    """
    payload: Dict[str, Any] = {"success": False, "message": message, **extra}
    return ToolResult(structured_content=payload, is_error=True)


def _invalid(error: ValidationError) -> ToolResult:
    """Return a validation failure as a short "Invalid input" error result.

    Each problem reads ``field: message``; errors from model validators have
    no field and read as the bare message. List positions read as
    ``prompts[0]``. Documentation URLs and pydantic's "Value error, " prefix
    are left out.
    """
    parts = []
    for err in error.errors(include_url=False):
        msg = err["msg"].removeprefix("Value error, ")
        loc = ""
        for part in err["loc"]:
            if isinstance(part, int):
                loc += f"[{part}]"
            else:
                loc += f".{part}" if loc else str(part)
        parts.append(f"{loc}: {msg}" if loc else msg)
    return _fail("Invalid input: " + "; ".join(parts))


_IMAGE_MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".svg": "image/svg+xml",
}


def _missing_output(path: Path) -> str:
    """Message for an output file the API client reported but did not leave."""
    return f"Output file missing after a successful call: {path.absolute()}"


def _saved_image(path: Path) -> Optional[SavedImage]:
    """The saved file at ``path``, or None when it is not on disk."""
    if not path.is_file():
        return None
    return SavedImage(
        path=str(path.absolute()),
        size_bytes=path.stat().st_size,
        mime_type=_IMAGE_MIME_TYPES.get(path.suffix.lower()),
    )


def _json_objects(items: Any, key: str) -> List[Dict[str, Any]]:
    """A model-generated JSON list as objects; a bare value becomes {key: value}."""
    if items is None:
        return []
    if not isinstance(items, list):
        items = [items]
    return [item if isinstance(item, dict) else {key: item} for item in items]


# History entry keys get_generation_details also copies to the top level.
HISTORY_LEGACY_KEYS = (
    "id",
    "timestamp",
    "tool",
    "params",
    "output_paths",
    "model",
    "error",
)


def format_image_result(
    result: GenerationResult,
    output_paths: list[Path],
) -> Dict[str, Any] | ToolResult:
    """Format an image generation or edit result for the MCP response.

    A path the client reported as written but that is not on disk is never
    dropped silently: it becomes a warning, and when no listed file exists
    at all the call is a failure.
    """
    if not result.success:
        return _fail(result.error or "Operation failed")
    return _image_payload(result, output_paths)


def _image_payload(
    result: GenerationResult,
    output_paths: list[Path],
    details: bool = True,
    **extra: Any,
) -> Dict[str, Any] | ToolResult:
    """Success payload for an image result: saved files, details, warnings.

    ``details`` copies the client's data under ``details`` (and its
    ``grounding_sources`` to the top level). ``extra`` sets further
    ImageToolResult fields; its ``warnings`` follow the client's own.
    """
    images: List[SavedImage] = []
    missing: List[str] = []
    for p in output_paths:
        saved = _saved_image(p)
        if saved is None:
            missing.append(_missing_output(p))
        else:
            images.append(saved)
    if output_paths and not images:
        return _fail("; ".join(missing))

    data = result.data or {}
    always_warn = "warnings" in data or "warnings" in extra
    warnings = list(data.get("warnings") or []) + list(extra.pop("warnings", []))
    warnings += missing
    fields: Dict[str, Any] = {
        "success": True,
        "message": result.output,
        "images": images,
    }
    if result.data and details:
        fields["details"] = result.data
        if "grounding_sources" in result.data:
            fields["grounding_sources"] = result.data["grounding_sources"]
    if warnings or always_warn:
        fields["warnings"] = warnings
    fields.update(extra)
    return ok(ImageToolResult(**fields))


# ------------------------------------------------------------------
# Progress notifications
# ------------------------------------------------------------------

# Seconds between heartbeat notifications while a video request is pending.
PROGRESS_HEARTBEAT_SEC = 10.0


async def _progress(done: float, total: Optional[float], message: str) -> None:
    """Report progress when the client asked for it; otherwise do nothing.

    FastMCP sends ``notifications/progress`` only when the request carried a
    progressToken. Outside a request (direct calls in tests) there is no
    context and nothing is sent. Progress is best effort: a failed
    notification is logged and never fails the tool.
    """
    try:
        ctx = get_context()
    except RuntimeError:
        return
    try:
        await ctx.report_progress(progress=done, total=total, message=message)
    except Exception as e:
        logger.debug(f"Progress notification not sent: {e}")


def _rendering_message(model: str) -> str:
    """Start-step message for a single render with the model that will run it."""
    return f"Rendering with {model}"


class _ImageProgress:
    """Counts finished images across parallel generations.

    The generations run on one event loop, so the counter only grows and
    every notification carries a larger value than the one before.
    """

    def __init__(self, total: int) -> None:
        self.total = total
        self.done = 0

    async def track(self, call: Awaitable[_T]) -> _T:
        """Await one generation and count it, whether it succeeds or fails.

        Cancellation is not counted: CancelledError is not an Exception.
        """
        try:
            result = await call
        except Exception:
            await self._advance()
            raise
        await self._advance()
        return result

    async def _advance(self) -> None:
        self.done += 1
        await _progress(
            self.done, self.total, f"{self.done}/{self.total} images generated"
        )


@contextlib.asynccontextmanager
async def _heartbeat(message: str) -> AsyncIterator[None]:
    """Send increasing progress while one long API call is pending.

    The value is elapsed seconds with no total. The task is cancelled and
    awaited on every exit path, so no notification follows the result.
    """
    interval = PROGRESS_HEARTBEAT_SEC

    async def beat() -> None:
        elapsed = 0.0
        while True:
            await asyncio.sleep(interval)
            elapsed += interval
            await _progress(elapsed, None, f"{message} ({elapsed:g}s)")

    # create_task copies the context variables, so get_context() works there.
    task = asyncio.create_task(beat())
    try:
        yield
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


# ------------------------------------------------------------------
# Generation tools
# ------------------------------------------------------------------


@mcp.tool(
    icons=TOOL_ICONS,
    annotations=BILLED_OVERWRITE,
    tags=tool_tags("generate_image"),
    timeout=tool_timeout("generate_image"),
    output_schema=result_schema("generate_image"),
)
async def generate_image(
    prompt: str,
    output_filename: Optional[str] = None,
    overwrite: bool = False,
    aspect_ratio: AspectRatioParam = "1:1",
    temperature: TemperatureParam = 0.7,
    model: ImageModelParam = None,
    quality: QualityParam = None,
    safety_setting: SafetySettingParam = "preset:strict",
    image_size: ImageSizeParam = None,
    custom_dimensions: Optional[str] = None,
    background: ImageBackgroundParam = None,
    number_of_images: ImageCountParam = 1,
    output_format: OutputFormatParam = "png",
    person_generation: PersonGenerationParam = None,
    reference_images: ReferenceImagesParam = None,
    thinking_budget: ThinkingBudgetParam = None,
    thinking_level: ThinkingLevelParam = None,
    grounding: ImageGroundingParam = None,
    reference_video: Optional[str] = None,
) -> Dict[str, Any] | ToolResult:
    """Generate an image from a text prompt using Google Gemini.

    Only prompt is required. Use quality="fast", "balanced" or "quality"
    instead of choosing a model; add grounding="web_and_image" with
    thinking_level="high" for prompts about current, real-world subjects.

    Args:
        prompt: Text description of the image to generate
        output_filename: Custom filename (optional, auto-generated
            if not provided)
        overwrite: Replace an existing output_filename (default false: the
            call fails before any work when the file exists)
        aspect_ratio: Image dimensions (1:1, 16:9, 9:16, etc.)
        temperature: Creativity level 0.0-2.0 (omitted on
            gemini-nano-banana-3, which uses thinking_level instead)
        model: Model override. Options:
            - "gemini-nano-banana-3" (default): Flagship with native RGBA
              transparency, 8K and custom WxH dimensions, panoramic ratios,
              grounding, thinking levels, and video references
            - "gemini-nano-banana-2.1": Previous-gen all-rounder, 1K-4K
            - "gemini-3.1-flash-lite-image": Fastest, cheapest, 1K only
            - "gemini-3.1-flash-image": Deprecated previous-gen, 0.5K tier
            - "gemini-3-pro-image": Best text rendering, complex edits
        quality: Quality preset: "fast" (gemini-3.1-flash-lite-image),
            "balanced" (gemini-nano-banana-3), or "quality"
            (gemini-3-pro-image, 2K). Mutually exclusive with 'model'.
        safety_setting: Safety filter: "preset:strict" (default),
            "preset:relaxed", or "preset:none"
        image_size: Resolution: "0.5K" (gemini-3.1-flash-image only),
            "1K" (default), "2K", "4K", or "8K" (gemini-nano-banana-3 only).
            2K/4K/8K are not supported by gemini-3.1-flash-lite-image.
        custom_dimensions: Optional custom WIDTHxHEIGHT pixel dimensions
            (gemini-nano-banana-3 only, ~512x512 to ~2048x2048, aspect ratio
            1:8 to 8:1, e.g. "1200x630"). Mutually exclusive with image_size
            and non-default aspect_ratio.
        background: Background transparency mode (gemini-nano-banana-3 only):
            "auto", "opaque", or "transparent" (true RGBA PNG; incompatible
            with output_format="jpeg").
        number_of_images: Generate 1-4 variations (default: 1)
        output_format: File format: "png", "jpeg", or "webp"
        person_generation: Accepted for compatibility ("allow",
            "adults_only", "block"). Not enforced by the Gemini API;
            Gemini applies its own built-in restrictions on
            identifiable people.
        reference_images: Paths to reference images for style/character
            consistency (up to 14 images on gemini-nano-banana-3,
            gemini-nano-banana-2.1, and gemini-3.1-flash-image; 6 on
            gemini-3-pro-image)
        thinking_budget: Thinking budget for extended reasoning
            (0-24576 tokens). Mutually exclusive with thinking_level.
        thinking_level: Native thinking level: "minimal", "medium", or "high"
            (gemini-nano-banana-3, gemini-nano-banana-2.1, and
            gemini-3.1-flash-image).
        grounding: Search grounding: "web" or "web_and_image".
        reference_video: Optional local .mp4/.mov/.webm path or YouTube URL.

    Returns:
        Dictionary with generation result and image path(s)

    Example:
        generate_image(prompt="A sunset over mountains")

        generate_image(
            prompt="Isometric ceramic coffee cup game icon, isolated subject",
            background="transparent",
            image_size="2K"
        )

        generate_image(
            prompt="Minimalist SaaS open-graph banner",
            custom_dimensions="1200x630"
        )
    """
    logger.info(
        "Generating image: model=%s quality=%s image_size=%s count=%s",
        model or "default",
        quality or "none",
        custom_dimensions or image_size or "default",
        number_of_images,
    )
    logger.debug("Image prompt: %s", prompt[:50])

    try:
        input_kwargs: Dict[str, Any] = {
            "prompt": prompt,
            "output_filename": output_filename,
            "overwrite": overwrite,
            "temperature": temperature,
            "model": model,
            "quality": quality,
            "safety_setting": safety_setting,
            "image_size": image_size,
            "custom_dimensions": custom_dimensions,
            "background": background,
            "number_of_images": number_of_images,
            "output_format": output_format,
            "person_generation": person_generation,
            "reference_images": reference_images,
            "thinking_budget": thinking_budget,
            "thinking_level": thinking_level,
            "grounding": grounding,
            "reference_video": reference_video,
        }
        if aspect_ratio != "1:1" or custom_dimensions is None:
            input_kwargs["aspect_ratio"] = aspect_ratio
        inputs = GenerateImageInput(**input_kwargs)

        # Resolve quality preset
        resolved_model: Optional[str]
        resolved_image_size: Optional[str]
        if inputs.quality:
            preset = QUALITY_PRESETS[inputs.quality]
            resolved_model = preset["model"]
            resolved_image_size = preset["image_size"] or inputs.image_size
        else:
            resolved_model = inputs.model
            resolved_image_size = inputs.image_size

        client = get_api_client()
        n = inputs.number_of_images
        paths = []

        # Claim every path before any API call: one taken name fails the call.
        for i in range(n):
            suffix = f"_{i + 1}" if n > 1 else ""
            if inputs.output_filename and n > 1:
                p = Path(inputs.output_filename)
                name = f"{p.stem}{suffix}{p.suffix or '.png'}"
            elif inputs.output_filename:
                name = inputs.output_filename
            else:
                name = None

            path = generate_output_path(
                filename=name,
                prefix=f"generated{suffix}",
                output_format=inputs.output_format,
                overwrite=inputs.overwrite,
            )
            paths.append(path)

        # Generate all images in parallel
        async def _generate_one(path: Path) -> GenerationResult:
            gen_kwargs: Dict[str, Any] = {
                "prompt": inputs.prompt,
                "output_path": path,
                "aspect_ratio": (
                    None if inputs.custom_dimensions else inputs.aspect_ratio
                ),
                "temperature": inputs.temperature,
                "model": resolved_model,
                "safety_setting": inputs.safety_setting,
                "image_size": resolved_image_size,
                "person_generation": inputs.person_generation,
                "reference_images": inputs.reference_images,
                "output_format": inputs.output_format,
                "thinking_budget": inputs.thinking_budget,
            }
            if inputs.custom_dimensions is not None:
                gen_kwargs["custom_dimensions"] = inputs.custom_dimensions
            if inputs.background is not None:
                gen_kwargs["background"] = inputs.background
            if inputs.thinking_level is not None:
                gen_kwargs["thinking_level"] = inputs.thinking_level
            if inputs.grounding is not None:
                gen_kwargs["grounding"] = inputs.grounding
            if inputs.reference_video is not None:
                gen_kwargs["reference_video"] = inputs.reference_video
            return await progress.track(client.generate(**gen_kwargs))

        # One step per finished image; a single image also gets a start step.
        progress = _ImageProgress(n)
        if n == 1:
            await _progress(
                0, 1, _rendering_message(resolved_model or client.model_name)
            )
        raw_results = await asyncio.gather(
            *[_generate_one(p) for p in paths],
            return_exceptions=True,
        )

        # Process results
        errors: list[str] = []
        results: list[GenerationResult] = []
        for path, result in zip(paths, raw_results):
            if isinstance(result, BaseException):
                error = str(result)
            elif not result.success:
                error = result.error or "Unknown error"
            elif not path.is_file():
                # Reported as saved but not on disk: count it as failed.
                error = _missing_output(path)
            else:
                results.append(result)
                continue
            errors.append(error)
            results.append(GenerationResult(success=False, output="", error=error))

        # Aggregate: report success based on ALL results
        succeeded = [r for r in results if r.success]
        successful_paths = [p for p, r in zip(paths, results) if r.success]

        if not succeeded:
            return _fail("All image generations failed", errors=errors)

        partial: Dict[str, Any] = {}
        if errors and n > 1:
            partial = {
                "partial_failure": True,
                "errors": errors,
                "message": f"{len(succeeded)}/{n} images generated successfully",
            }
        if inputs.background == "transparent":
            # The payload carries the first image's own warnings; name the
            # other files whose transparency the client could not find.
            opaque = [
                path.name
                for path, result in zip(successful_paths[1:], succeeded[1:])
                if (result.data or {}).get("background") == "opaque"
            ]
            if opaque:
                partial["warnings"] = [
                    f"{name} came back with no transparent pixels, so it is opaque."
                    for name in opaque
                ]
        return _image_payload(succeeded[0], successful_paths, **partial)

    except OutputPathError as e:
        return _fail(str(e))
    except ValidationError as e:
        logger.error(f"Validation error: {e}")
        return _invalid(e)
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        return _fail(f"Error generating image: {str(e)}")


@mcp.tool(
    icons=TOOL_ICONS,
    annotations=BILLED_OVERWRITE,
    tags=tool_tags("edit_image"),
    timeout=tool_timeout("edit_image"),
    output_schema=result_schema("edit_image"),
)
async def edit_image(
    prompt: str,
    input_image_path: str,
    output_filename: Optional[str] = None,
    overwrite: bool = False,
    temperature: TemperatureParam = 0.7,
    model: ImageModelParam = None,
    output_format: OutputFormatParam = "png",
    thinking_level: ThinkingLevelParam = None,
    grounding: ImageGroundingParam = None,
    reference_video: Optional[str] = None,
    background: ImageBackgroundParam = None,
    image_size: ImageSizeParam = None,
) -> Dict[str, Any] | ToolResult:
    """Edit an existing image using a text prompt.

    Args:
        prompt: Description of the desired changes
        input_image_path: Path to the image to edit
        output_filename: Custom filename for edited image (optional)
        overwrite: Replace an existing output_filename (default false: the
            call fails before any work when the file exists)
        temperature: Creativity level 0.0-2.0 (omitted on
            gemini-nano-banana-3, which uses thinking_level instead)
        model: Model override. Default "gemini-nano-banana-3";
            "gemini-3-pro-image" is also available for complex edits.
        output_format: File format: "png", "jpeg", or "webp"
        thinking_level: Native thinking level: "minimal", "medium", or "high"
            (gemini-nano-banana-3, gemini-nano-banana-2.1, and
            gemini-3.1-flash-image).
        grounding: Search grounding: "web" or "web_and_image".
        reference_video: Optional local .mp4/.mov/.webm path or YouTube URL.
        background: Background transparency mode (gemini-nano-banana-3 only):
            "auto", "opaque", or "transparent" (preserves or adds RGBA alpha;
            incompatible with output_format="jpeg").
        image_size: Optional output resolution tier ("0.5K", "1K", "2K",
            "4K", or "8K", subject to the chosen model).

    Returns:
        Dictionary with editing result and new image path

    Example:
        edit_image(
            prompt="Turn the brass into weathered verdigris copper",
            input_image_path="/path/to/icon.png",
            background="transparent"
        )
    """
    logger.info(f"Editing image: {input_image_path}")

    try:
        inputs = EditImageInput(
            prompt=prompt,
            input_image_path=input_image_path,
            output_filename=output_filename,
            overwrite=overwrite,
            temperature=temperature,
            model=model,
            output_format=output_format,
            thinking_level=thinking_level,
            grounding=grounding,
            reference_video=reference_video,
            background=background,
            image_size=image_size,
        )

        output_path = generate_output_path(
            filename=inputs.output_filename,
            prefix="edited",
            output_format=inputs.output_format,
            overwrite=inputs.overwrite,
        )

        client = get_api_client()
        edit_kwargs: Dict[str, Any] = {
            "prompt": inputs.prompt,
            "input_path": Path(inputs.input_image_path),
            "output_path": output_path,
            "temperature": inputs.temperature,
            "model": inputs.model,
            "output_format": inputs.output_format,
        }
        if inputs.thinking_level is not None:
            edit_kwargs["thinking_level"] = inputs.thinking_level
        if inputs.grounding is not None:
            edit_kwargs["grounding"] = inputs.grounding
        if inputs.reference_video is not None:
            edit_kwargs["reference_video"] = inputs.reference_video
        if inputs.background is not None:
            edit_kwargs["background"] = inputs.background
        if inputs.image_size is not None:
            edit_kwargs["image_size"] = inputs.image_size
        await _progress(0, 1, _rendering_message(inputs.model or client.model_name))
        result = await client.edit(**edit_kwargs)
        await _progress(1, 1, "Finished")

        response = format_image_result(result, [output_path])
        if not isinstance(response, ToolResult):
            logger.info(f"Image edited: {output_path}")
        else:
            logger.error(f"Edit failed: {result.error}")
        return response

    except OutputPathError as e:
        return _fail(str(e))
    except ValidationError as e:
        logger.error(f"Validation error: {e}")
        return _invalid(e)
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        return _fail(f"Error editing image: {str(e)}")


@mcp.tool(
    icons=TOOL_ICONS,
    annotations=BILLED_OVERWRITE,
    tags=tool_tags("remove_background"),
    timeout=tool_timeout("remove_background"),
    output_schema=result_schema("remove_background"),
)
async def remove_background(
    image_path: str,
    output_filename: Optional[str] = None,
    overwrite: bool = False,
    output_format: OutputFormatParam = "png",
    transparent: bool = True,
    model: ImageModelParam = None,
) -> Dict[str, Any] | ToolResult:
    """Remove an image's background, returning a transparent RGBA PNG by default.

    Uses gemini-nano-banana-3 native alpha transparency when transparent=true
    (default), producing a true 4-channel RGBA PNG (or RGBA WebP). Set
    transparent=false for a flat opaque white background (required for JPEG
    output or earlier models).

    Args:
        image_path: Path to the image
        output_filename: Custom filename for result (optional)
        overwrite: Replace an existing output_filename (default false: the
            call fails before any work when the file exists)
        output_format: "png" (default, true RGBA alpha), "webp" (RGBA alpha),
            or "jpeg" (requires transparent=false)
        transparent: True (default) for native RGBA alpha transparency on
            gemini-nano-banana-3; false for a flat opaque white background
        model: Image model override (default gemini-nano-banana-3;
            transparent=true requires gemini-nano-banana-3)

    Returns:
        Dictionary with result and output image path

    Example:
        remove_background(image_path="/path/to/product.jpg")
    """
    logger.info(f"Removing background: {image_path}")

    try:
        inputs = RemoveBackgroundInput(
            image_path=image_path,
            output_filename=output_filename,
            overwrite=overwrite,
            output_format=output_format,
            transparent=transparent,
            model=model,
        )

        output_path = generate_output_path(
            filename=inputs.output_filename,
            prefix="nobg",
            output_format=inputs.output_format,
            overwrite=inputs.overwrite,
        )

        client = get_api_client()
        await _progress(0, 1, "Removing background")
        rm_kwargs: Dict[str, Any] = {
            "image_path": Path(inputs.image_path),
            "output_path": output_path,
            "output_format": inputs.output_format,
        }
        if not inputs.transparent:
            rm_kwargs["transparent"] = False
        if inputs.model is not None:
            rm_kwargs["model"] = inputs.model
        result = await client.remove_background(**rm_kwargs)
        await _progress(1, 1, "Finished")

        return format_image_result(result, [output_path])

    except OutputPathError as e:
        return _fail(str(e))
    except ValidationError as e:
        return _invalid(e)
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        return _fail(f"Error removing background: {str(e)}")


# Required arguments per transform operation, and the error when one is
# missing.
_TRANSFORM_REQUIRED: Dict[str, tuple[tuple[str, ...], str]] = {
    "crop": (("x", "y", "width", "height"), "crop requires x, y, width, height"),
    "resize": (("width", "height"), "resize requires width and height"),
    "rotate": (("degrees",), "rotate requires degrees"),
    "flip": (("direction",), "flip requires direction"),
    "watermark": (("text",), "watermark requires text"),
}


def _missing_transform_args(inputs: TransformImageInput) -> Optional[str]:
    """The error for an operation called without its required arguments."""
    required, message = _TRANSFORM_REQUIRED.get(inputs.operation, ((), ""))
    if any(getattr(inputs, name) is None for name in required):
        return message
    return None


def _need(value: Optional[_T], name: str) -> _T:
    """A required transform argument; checked before the worker thread starts."""
    if value is None:
        raise ValueError(f"{name} is required")
    return value


def _transform_sync(inputs: TransformImageInput, output_path: Path) -> None:
    """Open, transform and save an image. Blocking: runs in a worker thread.

    The caller has already checked the operation's required arguments with
    ``_missing_transform_args``.
    """
    from PIL import Image as PILImage

    from pixelforge_mcp.utils import transforms

    op = inputs.operation
    with PILImage.open(inputs.image_path) as source:
        img: PILImage.Image = source
        if op == "crop":
            img = transforms.crop(
                img,
                _need(inputs.x, "x"),
                _need(inputs.y, "y"),
                _need(inputs.width, "width"),
                _need(inputs.height, "height"),
            )
        elif op == "resize":
            img = transforms.resize(
                img,
                _need(inputs.width, "width"),
                _need(inputs.height, "height"),
                inputs.maintain_aspect,
            )
        elif op == "rotate":
            img = transforms.rotate(img, _need(inputs.degrees, "degrees"))
        elif op == "flip":
            img = transforms.flip(img, _need(inputs.direction, "direction"))
        elif op == "blur":
            img = transforms.blur(img, inputs.radius)
        elif op == "sharpen":
            img = transforms.sharpen(img, inputs.factor)
        elif op == "grayscale":
            img = transforms.grayscale(img)
        elif op == "watermark":
            img = transforms.watermark(
                img, _need(inputs.text, "text"), inputs.position, inputs.opacity
            )
        ImagenAPIClient._save_image(img, output_path, inputs.output_format)


@mcp.tool(
    icons=TOOL_ICONS,
    annotations=LOCAL_OVERWRITE,
    tags=tool_tags("transform_image"),
    output_schema=result_schema("transform_image"),
)
async def transform_image(
    image_path: str,
    operation: TransformOperationParam,
    output_filename: Optional[str] = None,
    overwrite: bool = False,
    output_format: OutputFormatParam = "png",
    x: Optional[int] = None,
    y: Optional[int] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    maintain_aspect: bool = True,
    degrees: Optional[float] = None,
    direction: FlipDirectionParam = None,
    radius: NonNegativeFloatParam = 2.0,
    factor: NonNegativeFloatParam = 2.0,
    text: Optional[str] = None,
    position: WatermarkPositionParam = "bottom-right",
    opacity: OpacityParam = 0.5,
) -> Dict[str, Any] | ToolResult:
    """Transform an image using Pillow operations.

    Args:
        image_path: Path to the image to transform
        operation: One of: crop, resize, rotate, flip, blur, sharpen,
            grayscale, watermark
        output_filename: Custom output filename (optional)
        overwrite: Replace an existing output_filename (default false: the
            call fails before any work when the file exists)
        output_format: Output format (png, jpeg, webp)
        x: Crop: left edge of the crop box in pixels (required for crop)
        y: Crop: top edge of the crop box in pixels (required for crop)
        width: Crop/resize: width in pixels (required for crop and resize)
        height: Crop/resize: height in pixels (required for crop and resize)
        maintain_aspect: Keep aspect ratio when resizing (default: True)
        degrees: Rotation angle in degrees
        direction: Flip direction ('horizontal' or 'vertical'), required
            for flip
        radius: Blur radius, 0 or more (default: 2.0)
        factor: Sharpness factor, 0 or more (default: 2.0, >1 = sharper)
        text: Watermark text, required for watermark
        position: Watermark position: top-left, top-right, bottom-left,
            bottom-right (default) or center
        opacity: Watermark opacity 0.0-1.0 (default: 0.5)

    Returns:
        Dictionary with transform result and output path
    """
    logger.info(f"Transforming image: {operation}")

    try:
        inputs = TransformImageInput(
            image_path=image_path,
            operation=operation,
            output_filename=output_filename,
            overwrite=overwrite,
            output_format=output_format,
            x=x,
            y=y,
            width=width,
            height=height,
            maintain_aspect=maintain_aspect,
            degrees=degrees,
            direction=direction,
            radius=radius,
            factor=factor,
            text=text,
            position=position,
            opacity=opacity,
        )

        op = inputs.operation
        missing = _missing_transform_args(inputs)
        if missing:
            return _fail(missing)
        # Claim the output before opening the source: a taken name fails
        # without any image work.
        output_path = generate_output_path(
            filename=inputs.output_filename,
            prefix=f"transformed_{op}",
            output_format=inputs.output_format,
            overwrite=inputs.overwrite,
        )

        # Decoding, the transform and the encode run in a worker thread.
        await asyncio.to_thread(_transform_sync, inputs, output_path)

        saved = _saved_image(output_path)
        if saved is None:
            return _fail(_missing_output(output_path))

        return ok(
            ImageToolResult(
                success=True,
                message=f"Image {op} applied successfully",
                images=[saved],
                output_path=saved.path,
                operation=op,
                size_bytes=saved.size_bytes,
            )
        )

    except OutputPathError as e:
        return _fail(str(e))
    except ValidationError as e:
        return _invalid(e)
    except Exception as e:
        logger.error(f"Transform error: {e}", exc_info=True)
        return _fail(f"Transform failed: {e}")


# ------------------------------------------------------------------
# Generative upscale and mode-driven editing
# ------------------------------------------------------------------


@mcp.tool(
    icons=TOOL_ICONS,
    annotations=BILLED_OVERWRITE,
    tags=tool_tags("upscale_image"),
    timeout=tool_timeout("upscale_image"),
    output_schema=result_schema("upscale_image"),
)
async def upscale_image(
    image_path: str,
    upscale_factor: UpscaleFactorParam = "x2",
    target_size: DirectUpscaleSizeParam = None,
    background: ImageBackgroundParam = None,
    model: ImageModelParam = None,
    output_filename: Optional[str] = None,
    overwrite: bool = False,
    output_format: OutputFormatParam = "png",
) -> Dict[str, Any] | ToolResult:
    """Upscale an image to 2K, 4K, or 8K with direct upsampling on Nano Banana 3.

    On gemini-nano-banana-3 (default), uses Google's native direct upsampling
    (task="UPSCALE"), preserving exact aspect ratio and composition with zero
    thinking tokens billed. Earlier models fall back to generative re-rendering
    capped at 4K. For exact pixel scaling use transform_image(operation="resize").

    Args:
        image_path: Path to the image to upscale
        upscale_factor: "x2" (double) or "x4" (quadruple). Ignored when
            target_size is set. On gemini-nano-banana-3 the tier follows the
            factor (2K doubles, 4K and 8K quadruple, each capped by output
            area, with a warning when the cap leaves the result short).
            Earlier models take the smallest 1K/2K/4K tier whose longest
            edge covers the scaled one, capped at 4K.
        target_size: Explicit target tier: "2K", "4K", or "8K" (optional;
            "8K" requires gemini-nano-banana-3 and at least a 2K input).
            On gemini-nano-banana-3, 2K doubles the image and 4K and 8K
            quadruple it, up to about 4.2, 16.8 and 67.1 megapixels.
        background: Optional background transparency mode ("auto", "opaque",
            or "transparent", gemini-nano-banana-3 only).
        model: Image model to use (default gemini-nano-banana-3).
            gemini-nano-banana-2.1 and gemini-3-pro-image support up to 4K.
        output_filename: Custom output filename (optional)
        overwrite: Replace an existing output_filename (default false: the
            call fails before any work when the file exists)
        output_format: Output format (png, jpeg, webp)

    Returns:
        Dictionary with the upscaled image path, size tier, and warnings
    """
    logger.info(
        "Upscaling image: factor=%s target_size=%s",
        upscale_factor,
        target_size or "auto",
    )

    try:
        inputs = UpscaleImageInput(
            image_path=image_path,
            upscale_factor=upscale_factor,
            target_size=target_size,
            background=background,
            model=model,
            output_filename=output_filename,
            overwrite=overwrite,
            output_format=output_format,
        )

        output_path = generate_output_path(
            filename=inputs.output_filename,
            prefix="upscaled",
            output_format=inputs.output_format,
            overwrite=inputs.overwrite,
        )

        client = get_api_client()
        upscale_kwargs: Dict[str, Any] = {
            "image_path": Path(inputs.image_path),
            "output_path": output_path,
            "upscale_factor": inputs.upscale_factor,
            "output_format": inputs.output_format,
            "model": inputs.model,
        }
        if inputs.target_size is not None:
            upscale_kwargs["target_size"] = inputs.target_size
        if inputs.background is not None:
            upscale_kwargs["background"] = inputs.background
        await _progress(0, 1, _rendering_message(inputs.model or DEFAULT_MODEL))
        result = await client.upscale(**upscale_kwargs)
        await _progress(1, 1, "Finished")

        if result.success:
            data = result.data or {}
            extra: Dict[str, Any] = {
                "output_path": str(output_path.absolute()),
                "upscale_factor": inputs.upscale_factor,
                "model": data.get("model"),
                "method": data.get("method"),
                "image_size": data.get("image_size"),
                "source_size": data.get("source_size"),
                "output_size": data.get("output_size"),
                "warnings": [],
            }
            if data.get("background"):
                extra["background"] = data["background"]
            return _image_payload(result, [output_path], details=False, **extra)
        else:
            return _fail(result.error or "Upscaling failed")

    except OutputPathError as e:
        return _fail(str(e))
    except ValidationError as e:
        return _invalid(e)
    except Exception as e:
        logger.error(f"Upscale error: {e}", exc_info=True)
        return _fail(str(e))


@mcp.tool(
    icons=TOOL_ICONS,
    annotations=BILLED_OVERWRITE,
    tags=tool_tags("advanced_edit"),
    timeout=tool_timeout("advanced_edit"),
    output_schema=result_schema("advanced_edit"),
)
async def advanced_edit(
    image_path: str,
    prompt: str,
    edit_mode: AdvancedEditModeParam,
    mask_path: Optional[str] = None,
    mask_mode: MaskModeParam = "soft",
    model: ImageModelParam = None,
    output_filename: Optional[str] = None,
    overwrite: bool = False,
    output_format: OutputFormatParam = "png",
    thinking_level: ThinkingLevelParam = None,
) -> Dict[str, Any] | ToolResult:
    """Edit an image with a specialized mode using a Gemini image model.

    Each mode wraps the prompt in an instruction tuned for that edit. When
    mask_path is supplied, mask_mode="hard" on gemini-nano-banana-3 tags the
    opaque base image and matching lossless binary PNG mask natively so
    unmasked black pixels stay preserved; mask_mode="soft" (default) uses
    semantic mask guidance.

    Args:
        image_path: Path to the image to edit
        prompt: What to remove, add, replace, or the style to apply
        edit_mode: One of: inpaint_removal, inpaint_insertion, outpaint,
            background_swap, style_transfer, product_image
        mask_path: Optional mask image (white = region to change, black = keep)
        mask_mode: Mask handling when mask_path is set: "soft" (semantic
            guidance, default) or "hard" (gemini-nano-banana-3 native binary
            PNG mask; base image must be opaque and <=2K with matching PNG
            mask dimensions)
        model: Image model to use (default gemini-nano-banana-3)
        output_filename: Custom output filename (optional)
        overwrite: Replace an existing output_filename (default false: the
            call fails before any work when the file exists)
        output_format: Output format (png, jpeg, webp)
        thinking_level: Native thinking level: "minimal", "medium", or "high"
            (gemini-nano-banana-3, gemini-nano-banana-2.1, and
            gemini-3.1-flash-image).

    Returns:
        Dictionary with the edited image path and warnings
    """
    logger.info("Advanced edit: mode=%s mask_mode=%s", edit_mode, mask_mode)

    try:
        inputs = AdvancedEditInput(
            image_path=image_path,
            prompt=prompt,
            edit_mode=edit_mode,
            mask_path=mask_path,
            mask_mode=mask_mode,
            model=model,
            output_filename=output_filename,
            overwrite=overwrite,
            output_format=output_format,
            thinking_level=thinking_level,
        )

        output_path = generate_output_path(
            filename=inputs.output_filename,
            prefix=f"advanced_{inputs.edit_mode}",
            output_format=inputs.output_format,
            overwrite=inputs.overwrite,
        )

        if inputs.mask_mode == "hard" and inputs.mask_path:
            try:
                await asyncio.to_thread(
                    validate_hard_mask_pair, inputs.image_path, inputs.mask_path
                )
            except ValueError as e:
                return _fail(f"Invalid input: {e}")

        client = get_api_client()
        adv_kwargs: Dict[str, Any] = {
            "image_path": Path(inputs.image_path),
            "prompt": inputs.prompt,
            "edit_mode": inputs.edit_mode,
            "output_path": output_path,
            "mask_path": Path(inputs.mask_path) if inputs.mask_path else None,
            "output_format": inputs.output_format,
            "model": inputs.model,
        }
        if inputs.mask_mode != "soft":
            adv_kwargs["mask_mode"] = inputs.mask_mode
        if inputs.thinking_level is not None:
            adv_kwargs["thinking_level"] = inputs.thinking_level
        await _progress(0, 1, _rendering_message(inputs.model or DEFAULT_MODEL))
        result = await client.advanced_edit(**adv_kwargs)
        await _progress(1, 1, "Finished")

        if result.success:
            data = result.data or {}
            extra: Dict[str, Any] = {
                "output_path": str(output_path.absolute()),
                "edit_mode": inputs.edit_mode,
                "model": data.get("model"),
                "method": data.get("method"),
                "image_size": data.get("image_size"),
                "mask_used": data.get("mask_used", False),
                "warnings": [],
            }
            if data.get("mask_mode"):
                extra["mask_mode"] = data["mask_mode"]
            return _image_payload(result, [output_path], details=False, **extra)
        else:
            return _fail(result.error or "Edit failed")

    except OutputPathError as e:
        return _fail(str(e))
    except ValidationError as e:
        return _invalid(e)
    except Exception as e:
        logger.error(f"Advanced edit error: {e}", exc_info=True)
        return _fail(str(e))


@mcp.tool(
    icons=TOOL_ICONS,
    annotations=BILLED_OVERWRITE,
    tags=tool_tags("generate_svg"),
    timeout=tool_timeout("generate_svg"),
    output_schema=result_schema("generate_svg"),
)
async def generate_svg(
    prompt: str,
    input_image_path: Optional[str] = None,
    aspect_ratio: OptionalAspectRatioParam = None,
    image_size: SvgImageSizeParam = "2K",
    custom_dimensions: Optional[str] = None,
    thinking_level: ThinkingLevelParam = None,
    model: ImageModelParam = None,
    output_filename: Optional[str] = None,
    overwrite: bool = False,
) -> Dict[str, Any] | ToolResult:
    """Generate an editable layered SVG + composite PNG preview via Nano Banana 3.

    Creates a self-contained SVG (image/svg+xml) with live editable <text>
    elements, named <g> layers, and embedded raster plates (up to 2K) alongside
    a flattened composite PNG preview. Pass input_image_path to convert an
    existing PNG, JPEG, or WebP poster/diagram into an editable layered SVG.

    Args:
        prompt: Design description (quote verbatim text copy and Google Fonts)
            or image-to-SVG conversion instructions
        input_image_path: Optional PNG, JPEG, or WebP image to convert to a
            layered SVG (I2SVG)
        aspect_ratio: Optional preset aspect ratio (mutually exclusive with
            custom_dimensions)
        image_size: Embedded raster resolution tier: "1K" or "2K" (default)
        custom_dimensions: Optional custom WIDTHxHEIGHT dimensions up to 2K
            (e.g. "1200x630"); mutually exclusive with aspect_ratio
        thinking_level: Native thinking level: "minimal", "medium" (default),
            or "high"
        model: Model override (default gemini-nano-banana-3)
        output_filename: Custom .svg filename (optional; preview is saved as
            <stem>_preview.png)
        overwrite: Replace existing output files (default false: fails before
            any work if either file exists)

    Returns:
        Dictionary with svg_path, preview_image, images, and warnings
    """
    logger.info(
        "Generating layered SVG: model=%s size=%s i2svg=%s",
        model or DEFAULT_MODEL,
        custom_dimensions or image_size,
        bool(input_image_path),
    )
    logger.debug("SVG prompt: %s", prompt[:50])

    try:
        inputs = GenerateSvgInput(
            prompt=prompt,
            input_image_path=input_image_path,
            aspect_ratio=aspect_ratio,
            image_size=image_size,
            custom_dimensions=custom_dimensions,
            thinking_level=thinking_level,
            model=model,
            output_filename=output_filename,
            overwrite=overwrite,
        )

        svg_path, preview_path = generate_svg_output_paths(
            filename=inputs.output_filename,
            overwrite=inputs.overwrite,
        )

        client = get_api_client()
        async with _heartbeat("Generating layered SVG"):
            result = await client.generate_svg(
                prompt=inputs.prompt,
                svg_path=svg_path,
                preview_path=preview_path,
                input_image_path=(
                    Path(inputs.input_image_path) if inputs.input_image_path else None
                ),
                aspect_ratio=inputs.aspect_ratio,
                image_size=inputs.image_size,
                custom_dimensions=inputs.custom_dimensions,
                thinking_level=inputs.thinking_level,
                model=inputs.model,
            )

        if not result.success:
            return _fail(result.error or "Layered SVG generation failed")

        data = result.data or {}
        warnings = list(data.get("warnings") or [])
        saved_svg: Optional[str] = None
        svg_size_bytes: Optional[int] = None
        if data.get("svg_path"):
            p = Path(data["svg_path"])
            if p.is_file():
                saved_svg = str(p.absolute())
                svg_size_bytes = p.stat().st_size
            else:
                warnings.append(_missing_output(p))

        preview_saved: Optional[SavedImage] = None
        images: List[SavedImage] = []
        if data.get("preview_path"):
            pp = Path(data["preview_path"])
            saved = _saved_image(pp)
            if saved is not None:
                preview_saved = saved
                images.append(saved)
            else:
                warnings.append(_missing_output(pp))

        if saved_svg is None and preview_saved is None:
            return _fail(
                "; ".join(warnings)
                or "Output files missing after successful SVG generation"
            )

        fields: Dict[str, Any] = {
            "success": True,
            "message": result.output,
            "model": data.get("model"),
            "image_size": data.get("image_size"),
            "svg_fallback_only": saved_svg is None,
            "images": images,
        }
        if saved_svg is not None:
            fields["svg_path"] = saved_svg
            fields["svg_size_bytes"] = svg_size_bytes
        if preview_saved is not None:
            fields["preview_image"] = preview_saved
        if data.get("aspect_ratio"):
            fields["aspect_ratio"] = data["aspect_ratio"]
        if data.get("source_image"):
            fields["source_image"] = data["source_image"]
        if warnings:
            fields["warnings"] = warnings
        return ok(SvgToolResult(**fields))

    except OutputPathError as e:
        return _fail(str(e))
    except ValidationError as e:
        return _invalid(e)
    except Exception as e:
        logger.error("SVG generation error: %s", e, exc_info=True)
        return _fail(str(e))


@mcp.tool(
    icons=TOOL_ICONS,
    annotations=BILLED_OVERWRITE,
    tags=tool_tags("decompose_layers"),
    timeout=tool_timeout("decompose_layers"),
    output_schema=result_schema("decompose_layers"),
)
async def decompose_layers(
    image_path: str,
    layers: DecomposeLayersParam,
    aspect_ratio: OptionalAspectRatioParam = None,
    image_size: LayerImageSizeParam = "2K",
    thinking_level: RequiredThinkingLevelParam = "high",
    model: ImageModelParam = None,
    output_prefix: Optional[str] = None,
    overwrite: bool = False,
) -> Dict[str, Any] | ToolResult:
    """Split an image into 3 to 6 registered raster PNG layers via Nano Banana 3.

    Returns Layer 0 as an opaque inpainted background plate and Layers 1..N as
    full-canvas transparent RGBA PNGs at their original pixel coordinates and
    scale. Each returned layer is billed as a separate image at the rendered
    resolution tier.

    Args:
        image_path: Path to the source image to decompose
        layers: 2 to 5 foreground subjects/elements in bottom-to-top order
            (Layer 0 is always the automatic inpainted background plate)
        aspect_ratio: Optional aspect ratio override (defaults to nearest
            ratio matching the source image)
        image_size: Output resolution tier: "1K", "2K" (default), or "4K"
        thinking_level: Thinking level: "minimal", "medium", or "high"
            (default "high" for tight spatial registration)
        model: Model override (default gemini-nano-banana-3)
        output_prefix: Optional filename stem for <prefix>_layer_0.png, ...
        overwrite: Replace existing layer files (default false: fails before
            any work if any claimed file exists)

    Returns:
        Dictionary with images[] (in back-to-front order), layer_count, and warnings
    """
    logger.info(
        "Decomposing image into %d layers: size=%s",
        len(layers) + 1,
        image_size,
    )

    try:
        inputs = DecomposeLayersInput(
            image_path=image_path,
            layers=layers,
            aspect_ratio=aspect_ratio,
            image_size=image_size,
            thinking_level=thinking_level,
            model=model,
            output_prefix=output_prefix,
            overwrite=overwrite,
        )

        claimed = _claim_series_paths(
            prefix=inputs.output_prefix,
            default_prefix="layers",
            separator="_layer_",
            count=len(inputs.layers) + 1,
            overwrite=inputs.overwrite,
        )

        client = get_api_client()
        async with _heartbeat("Decomposing image layers"):
            result = await client.decompose_layers(
                image_path=Path(inputs.image_path),
                layers=inputs.layers,
                output_paths=claimed,
                aspect_ratio=inputs.aspect_ratio,
                image_size=inputs.image_size,
                thinking_level=inputs.thinking_level,
                model=inputs.model,
            )

        if not result.success:
            return _fail(result.error or "Layer decomposition failed")

        data = result.data or {}
        written = [Path(p) for p in (result.image_paths or [])]
        return _image_payload(
            result,
            written or claimed,
            details=False,
            model=data.get("model"),
            image_size=data.get("image_size"),
            method=data.get("method"),
            layer_count=data.get("layer_count", len(written)),
        )

    except OutputPathError as e:
        return _fail(str(e))
    except ValidationError as e:
        return _invalid(e)
    except Exception as e:
        logger.error("Layer decomposition error: %s", e, exc_info=True)
        return _fail(str(e))


@mcp.tool(
    icons=TOOL_ICONS,
    annotations=BILLED_OVERWRITE,
    tags=tool_tags("segment_objects"),
    timeout=tool_timeout("segment_objects"),
    output_schema=result_schema("segment_objects"),
)
async def segment_objects(
    image_path: str,
    objects: SegmentObjectsParam,
    markup_image_path: Optional[str] = None,
    placement: SegmentPlacementParam = "canvas_aligned",
    image_size: LayerImageSizeParam = "2K",
    thinking_level: ThinkingLevelParam = None,
    model: ImageModelParam = None,
    output_prefix: Optional[str] = None,
    overwrite: bool = False,
) -> Dict[str, Any] | ToolResult:
    """Extract 1 to 6 named objects onto transparent RGBA PNGs via Nano Banana 3.

    Preserves fine edges such as hair, fur, foliage, and glass. For crowded
    scenes with similar items, pass markup_image_path (a copy of image_path
    with a bold red box, circle, or arrow around the target) while keeping
    image_path clean so markup pixels never bleed into the cutout.

    Args:
        image_path: Path to the clean source image
        objects: 1 to 6 named objects to extract onto transparent RGBA PNGs
        markup_image_path: Optional annotated copy highlighting the target
            object in crowded scenes
        placement: "canvas_aligned" (keep exact original position/scale for
            re-compositing, default) or "centered" (standalone product/icon)
        image_size: Output resolution tier: "1K", "2K" (default), or "4K"
        thinking_level: Thinking level: "minimal", "medium", or "high"
            (defaults to "high" when extracting multiple objects)
        model: Model override (default gemini-nano-banana-3)
        output_prefix: Optional filename stem for <prefix>_0.png, ...
        overwrite: Replace existing cutout files (default false: fails before
            any work if any claimed file exists)

    Returns:
        Dictionary with images[] (transparent RGBA cutouts), object_count, and warnings
    """
    logger.info(
        "Segmenting %d object(s): placement=%s size=%s",
        len(objects),
        placement,
        image_size,
    )

    try:
        inputs = SegmentObjectsInput(
            image_path=image_path,
            objects=objects,
            markup_image_path=markup_image_path,
            placement=placement,
            image_size=image_size,
            thinking_level=thinking_level,
            model=model,
            output_prefix=output_prefix,
            overwrite=overwrite,
        )

        claimed = _claim_series_paths(
            prefix=inputs.output_prefix,
            default_prefix="cutout",
            separator="_",
            count=len(inputs.objects),
            overwrite=inputs.overwrite,
        )

        client = get_api_client()
        async with _heartbeat("Segmenting objects"):
            result = await client.segment_objects(
                image_path=Path(inputs.image_path),
                objects=inputs.objects,
                output_paths=claimed,
                markup_image_path=(
                    Path(inputs.markup_image_path) if inputs.markup_image_path else None
                ),
                placement=inputs.placement,
                image_size=inputs.image_size,
                thinking_level=inputs.thinking_level,
                model=inputs.model,
            )

        if not result.success:
            return _fail(result.error or "Object segmentation failed")

        data = result.data or {}
        written = [Path(p) for p in (result.image_paths or [])]
        return _image_payload(
            result,
            written or claimed,
            details=False,
            model=data.get("model"),
            image_size=data.get("image_size"),
            background="transparent",
            method=data.get("method"),
            object_count=data.get("object_count", len(written)),
        )

    except OutputPathError as e:
        return _fail(str(e))
    except ValidationError as e:
        return _invalid(e)
    except Exception as e:
        logger.error("Object segmentation error: %s", e, exc_info=True)
        return _fail(str(e))


def _video_payload(message: str, data: Dict[str, Any]) -> Dict[str, Any] | ToolResult:
    """Success payload for generate_video and edit_video.

    A ``video_path`` the client reported but that is not on disk fails the
    call, unless the video also went to ``video_uri``; then it is a warning.
    """
    warnings = list(data.get("warnings") or [])
    video_path = data.get("video_path")
    if video_path and not Path(video_path).is_file():
        if not data.get("video_uri"):
            return _fail(_missing_output(Path(video_path)))
        warnings.append(_missing_output(Path(video_path)))
        video_path = None
    fields: Dict[str, Any] = {"success": True, "message": message}
    for key in (
        "model",
        "task",
        "source_video",
        "aspect_ratio",
        "resolution",
        "duration_seconds",
        "size_bytes",
        "video_uri",
    ):
        if key in data:
            fields[key] = data[key]
    if video_path:
        fields["video_path"] = video_path
    else:
        fields.pop("size_bytes", None)
    if warnings:
        fields["warnings"] = warnings
    return ok(VideoToolResult(**fields))


def generate_video_output_path(
    filename: Optional[str] = None,
    prefix: str = "video",
    overwrite: bool = False,
) -> Path:
    """Build and claim the output path for a generated or edited MP4 video."""
    output_dir = get_config().storage.output_dir
    if filename:
        return _claim_output_path(output_dir / filename, overwrite)
    (path,) = _claim_generated_paths(
        lambda stem: [output_dir / f"{stem}.mp4"],
        _generated_stem(prefix),
        overwrite,
    )
    return path


@mcp.tool(
    icons=TOOL_ICONS,
    annotations=BILLED_OVERWRITE,
    tags=tool_tags("generate_video"),
    timeout=tool_timeout("generate_video"),
    output_schema=result_schema("generate_video"),
)
async def generate_video(
    prompt: str,
    output_filename: Optional[str] = None,
    overwrite: bool = False,
    aspect_ratio: VideoAspectRatioParam = "16:9",
    resolution: VideoResolutionParam = "720p",
    duration_seconds: VideoDurationParam = 5,
    first_frame_image: Optional[str] = None,
    last_frame_image: Optional[str] = None,
    reference_images: VideoReferenceImagesParam = None,
    gcs_uri: Optional[str] = None,
    model: VideoModelParam = None,
) -> Dict[str, Any] | ToolResult:
    """Generate a 3-15s MP4 video with native stereo audio via gemini-omni-1.2-flash.

    Supports text-to-video, image-to-video (first_frame_image), two-frame
    interpolation (first_frame_image + last_frame_image), and up to 6
    subject/style reference_images via the stateless Interactions API.

    Args:
        prompt: Scene, motion, camera, and sound description
        output_filename: Optional custom .mp4 filename in the output directory
        overwrite: Replace an existing output_filename (default false: the
            call fails before any work when the file exists)
        aspect_ratio: "16:9" (default) or "9:16"
        resolution: "360p", "720p" (default), "1080p", or "4K"
        duration_seconds: Clip length in seconds, 3-15 (default: 5)
        first_frame_image: Optional starting frame image path
        last_frame_image: Optional ending frame image path (needs first_frame_image)
        reference_images: Optional up to 6 reference image paths
        gcs_uri: Optional gs:// output URI (Vertex AI backend only)
        model: Video model override (default: gemini-omni-1.2-flash)

    Returns:
        Dictionary with video path or GCS URI and metadata
    """
    logger.info(
        "Generating video: model=%s resolution=%s duration=%ss",
        model or "default",
        resolution,
        duration_seconds,
    )
    logger.debug("Video prompt: %s", prompt[:50])

    try:
        inputs = GenerateVideoInput(
            prompt=prompt,
            output_filename=output_filename,
            overwrite=overwrite,
            aspect_ratio=aspect_ratio,
            resolution=resolution,
            duration_seconds=duration_seconds,
            first_frame_image=first_frame_image,
            last_frame_image=last_frame_image,
            reference_images=reference_images,
            gcs_uri=gcs_uri,
            model=model,
        )

        output_path = generate_video_output_path(
            filename=inputs.output_filename,
            prefix="generated_video",
            overwrite=inputs.overwrite,
        )

        client = get_api_client()
        async with _heartbeat("Rendering video"):
            result = await client.generate_video(
                prompt=inputs.prompt,
                output_path=output_path,
                aspect_ratio=inputs.aspect_ratio,
                resolution=inputs.resolution,
                duration_seconds=inputs.duration_seconds,
                first_frame_image=(
                    Path(inputs.first_frame_image) if inputs.first_frame_image else None
                ),
                last_frame_image=(
                    Path(inputs.last_frame_image) if inputs.last_frame_image else None
                ),
                reference_images=(
                    [Path(p) for p in inputs.reference_images]
                    if inputs.reference_images
                    else None
                ),
                gcs_uri=inputs.gcs_uri,
                model=inputs.model,
            )

        if result.success and result.data:
            return _video_payload(result.output, result.data)
        else:
            return _fail(result.error or "Video generation failed")

    except OutputPathError as e:
        return _fail(str(e))
    except ValidationError as e:
        return _invalid(e)
    except Exception as e:
        logger.error(f"Video generation error: {e}", exc_info=True)
        return _fail(f"Error generating video: {str(e)}")


@mcp.tool(
    icons=TOOL_ICONS,
    annotations=BILLED_OVERWRITE,
    tags=tool_tags("edit_video"),
    timeout=tool_timeout("edit_video"),
    output_schema=result_schema("edit_video"),
)
async def edit_video(
    video_path: str,
    prompt: str,
    task: VideoEditTaskParam = "edit",
    output_filename: Optional[str] = None,
    overwrite: bool = False,
    aspect_ratio: OptionalVideoAspectRatioParam = None,
    resolution: OptionalVideoResolutionParam = None,
    duration_seconds: VideoExtendDurationParam = None,
    reference_images: VideoReferenceImagesParam = None,
    gcs_uri: Optional[str] = None,
    model: VideoModelParam = None,
) -> Dict[str, Any] | ToolResult:
    """Edit, extend (3-10s up to 30s), or upscale a video via gemini-omni-1.2-flash.

    Args:
        video_path: Path to the local source video (.mp4, .mov, .webm)
        prompt: Instruction describing the edit, continuation, or upscale
        task: "edit" (default), "extend", or "upscale"
        output_filename: Optional custom .mp4 filename in the output directory
        overwrite: Replace an existing output_filename (default false: the
            call fails before any work when the file exists)
        aspect_ratio: Optional target aspect ratio ("16:9" or "9:16")
        resolution: Optional target resolution ("360p", "720p", "1080p", "4K")
        duration_seconds: Optional 3-10s extension length when task="extend"
        reference_images: Optional up to 6 reference image paths
        gcs_uri: Optional gs:// output URI (Vertex AI backend only)
        model: Video model override (default: gemini-omni-1.2-flash)

    Returns:
        Dictionary with edited video path or GCS URI and metadata
    """
    logger.info(f"Editing video ({task}): {video_path}")

    try:
        inputs = EditVideoInput(
            video_path=video_path,
            prompt=prompt,
            task=task,
            output_filename=output_filename,
            overwrite=overwrite,
            aspect_ratio=aspect_ratio,
            resolution=resolution,
            duration_seconds=duration_seconds,
            reference_images=reference_images,
            gcs_uri=gcs_uri,
            model=model,
        )

        output_path = generate_video_output_path(
            filename=inputs.output_filename,
            prefix=f"{inputs.task}_video",
            overwrite=inputs.overwrite,
        )

        client = get_api_client()
        async with _heartbeat("Rendering video"):
            result = await client.edit_video(
                video_path=Path(inputs.video_path),
                prompt=inputs.prompt,
                output_path=output_path,
                task=inputs.task,
                aspect_ratio=inputs.aspect_ratio,
                resolution=inputs.resolution,
                duration_seconds=inputs.duration_seconds,
                reference_images=(
                    [Path(p) for p in inputs.reference_images]
                    if inputs.reference_images
                    else None
                ),
                gcs_uri=inputs.gcs_uri,
                model=inputs.model,
            )

        if result.success and result.data:
            return _video_payload(result.output, result.data)
        else:
            return _fail(result.error or "Video edit failed")

    except OutputPathError as e:
        return _fail(str(e))
    except ValidationError as e:
        return _invalid(e)
    except Exception as e:
        logger.error(f"Video edit error: {e}", exc_info=True)
        return _fail(f"Error editing video: {str(e)}")


# ------------------------------------------------------------------
# Analysis tools
# ------------------------------------------------------------------


@mcp.tool(
    icons=TOOL_ICONS,
    annotations=REMOTE_READ,
    tags=tool_tags("analyze_image"),
    timeout=tool_timeout("analyze_image"),
    output_schema=result_schema("analyze_image"),
)
async def analyze_image(
    image_path: str,
    prompt: Optional[str] = None,
    model: AnalysisModelParam = None,
    use_grounding: bool = False,
    thinking_level: ThinkingLevelParam = None,
) -> Dict[str, Any] | ToolResult:
    """Analyze an image and get a detailed description.

    Args:
        image_path: Path to the image to analyze
        prompt: Custom analysis prompt. Default: general description.
        model: Analysis model override. Default gemini-3.5-flash-lite.
            Options include gemini-4-hydrogen, gemini-4-neon, gemini-4-argon,
            gemini-4-carbon, gemini-3.8-flash, and gemini-3.6-flash.
        use_grounding: Enable Google Search grounding for more
            accurate, factual analysis results.
        thinking_level: Reasoning depth (minimal, low, medium, high, xhigh).

    Returns:
        Dictionary with analysis results

    Example:
        analyze_image(image_path="/path/to/photo.jpg")

        analyze_image(
            image_path="/path/to/photo.jpg",
            prompt="Write an alt-text description for accessibility"
        )
    """
    logger.info(f"Analyzing image: {image_path}")

    try:
        inputs = AnalyzeImageInput(
            image_path=image_path,
            prompt=prompt,
            model=model,
            use_grounding=use_grounding,
            thinking_level=thinking_level,
        )

        client = get_api_client()
        call_kwargs: Dict[str, Any] = {
            "prompt": inputs.prompt,
            "model": inputs.model,
            "use_grounding": inputs.use_grounding,
        }
        if inputs.thinking_level is not None:
            call_kwargs["thinking_level"] = inputs.thinking_level
        result = await client.analyze(
            Path(inputs.image_path),
            **call_kwargs,
        )

        if result.success and result.data:
            analyzed = AnalyzeImageResult(
                success=True,
                message="Image analyzed",
                analysis=result.data.get("analysis", result.output),
                image_path=inputs.image_path,
            )
            if result.data.get("warnings"):
                analyzed.warnings = result.data["warnings"]
            return ok(analyzed)
        else:
            return _fail(result.error or "Analysis failed")

    except ValidationError as e:
        return _invalid(e)
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        return _fail(f"Error analyzing image: {str(e)}")


@mcp.tool(
    icons=TOOL_ICONS,
    annotations=REMOTE_READ,
    tags=tool_tags("extract_text"),
    timeout=tool_timeout("extract_text"),
    output_schema=result_schema("extract_text"),
)
async def extract_text(
    image_path: str,
    model: AnalysisModelParam = None,
    use_grounding: bool = False,
    thinking_level: ThinkingLevelParam = None,
) -> Dict[str, Any] | ToolResult:
    """Extract text from an image using OCR.

    Uses Gemini's vision capabilities for high-quality text extraction.
    Works with screenshots, documents, signs, handwriting, etc.

    Args:
        image_path: Path to the image to extract text from
        model: Analysis model override. Default gemini-3.5-flash-lite.
            Use gemini-4-neon or gemini-3.8-flash for harder OCR.
        use_grounding: Enable Google Search grounding for more
            accurate, factual results.
        thinking_level: Reasoning depth (minimal, low, medium, high, xhigh).

    Returns:
        Dictionary with extracted text and text blocks

    Example:
        extract_text(image_path="/path/to/screenshot.png")
    """
    logger.info(f"Extracting text: {image_path}")

    try:
        inputs = ExtractTextInput(
            image_path=image_path,
            model=model,
            use_grounding=use_grounding,
            thinking_level=thinking_level,
        )

        client = get_api_client()
        call_kwargs: Dict[str, Any] = {
            "model": inputs.model,
            "use_grounding": inputs.use_grounding,
        }
        if inputs.thinking_level is not None:
            call_kwargs["thinking_level"] = inputs.thinking_level
        result = await client.extract_text(
            Path(inputs.image_path),
            **call_kwargs,
        )

        if result.success and result.data:
            blocks = [
                TextBlock.model_validate(b)
                for b in _json_objects(result.data.get("blocks"), "text")
            ]
            extracted = ExtractTextResult(
                success=True,
                message=f"Extracted {len(blocks)} text block(s)",
                text=str(result.data.get("extracted_text") or ""),
                blocks=blocks,
                image_path=inputs.image_path,
            )
            if result.data.get("warnings"):
                extracted.warnings = result.data["warnings"]
            return ok(extracted)
        else:
            return _fail(result.error or "Text extraction failed")

    except ValidationError as e:
        return _invalid(e)
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        return _fail(f"Error extracting text: {str(e)}")


@mcp.tool(
    icons=TOOL_ICONS,
    annotations=REMOTE_READ,
    tags=tool_tags("detect_objects"),
    timeout=tool_timeout("detect_objects"),
    output_schema=result_schema("detect_objects"),
)
async def detect_objects(
    image_path: str,
    objects: Optional[str] = None,
    model: AnalysisModelParam = None,
    use_grounding: bool = False,
    thinking_level: ThinkingLevelParam = None,
) -> Dict[str, Any] | ToolResult:
    """Detect objects in an image with bounding boxes.

    Uses Gemini's zero-shot object detection. Returns bounding box
    coordinates normalized to 0-1000 scale as [y_min, x_min, y_max,
    x_max].

    Args:
        image_path: Path to the image
        objects: Specific objects to detect (e.g. "cats and dogs").
            Default: detect all visible objects.
        model: Analysis model override. Default gemini-3.5-flash-lite.
            Use gemini-4-neon or gemini-3.8-flash for harder detection.
        use_grounding: Enable Google Search grounding for more
            accurate, factual results.
        thinking_level: Reasoning depth (minimal, low, medium, high, xhigh).

    Returns:
        Dictionary with detected objects and bounding boxes

    Example:
        detect_objects(image_path="/path/to/photo.jpg")

        detect_objects(
            image_path="/path/to/photo.jpg",
            objects="people and cars"
        )
    """
    logger.info(f"Detecting objects: {image_path}")

    try:
        inputs = DetectObjectsInput(
            image_path=image_path,
            objects=objects,
            model=model,
            use_grounding=use_grounding,
            thinking_level=thinking_level,
        )

        client = get_api_client()
        call_kwargs: Dict[str, Any] = {
            "objects": inputs.objects,
            "model": inputs.model,
            "use_grounding": inputs.use_grounding,
        }
        if inputs.thinking_level is not None:
            call_kwargs["thinking_level"] = inputs.thinking_level
        result = await client.detect_objects(
            Path(inputs.image_path),
            **call_kwargs,
        )

        if result.success and result.data:
            detections = [
                Detection.model_validate(d)
                for d in _json_objects(result.data.get("detections"), "label")
            ]
            detected = DetectObjectsResult(
                success=True,
                message=f"Detected {len(detections)} object(s)",
                detections=detections,
                count=len(detections),
                image_path=inputs.image_path,
            )
            if result.data.get("warnings"):
                detected.warnings = result.data["warnings"]
            return ok(detected)
        else:
            return _fail(result.error or "Detection failed")

    except ValidationError as e:
        return _invalid(e)
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        return _fail(f"Error detecting objects: {str(e)}")


@mcp.tool(
    icons=TOOL_ICONS,
    annotations=REMOTE_READ,
    tags=tool_tags("compare_images"),
    timeout=tool_timeout("compare_images"),
    output_schema=result_schema("compare_images"),
)
async def compare_images(
    image_paths: CompareImagePathsParam,
    prompt: Optional[str] = None,
    model: AnalysisModelParam = None,
    use_grounding: bool = False,
    thinking_level: ThinkingLevelParam = None,
) -> Dict[str, Any] | ToolResult:
    """Compare two or more images and analyze differences.

    Useful for A/B testing, design review, before/after comparison,
    and change detection.

    Args:
        image_paths: Paths to 2+ images to compare
        prompt: Comparison focus (e.g. "color differences").
            Default: general comparison.
        model: Analysis model override. Default gemini-3.5-flash-lite.
            Use gemini-4-hydrogen, gemini-4-neon, or gemini-4-carbon
            for multi-image reasoning.
        use_grounding: Enable Google Search grounding for more
            accurate, factual results.
        thinking_level: Reasoning depth (minimal, low, medium, high, xhigh).

    Returns:
        Dictionary with comparison analysis

    Example:
        compare_images(
            image_paths=["/path/to/v1.png", "/path/to/v2.png"]
        )

        compare_images(
            image_paths=["/path/a.jpg", "/path/b.jpg"],
            prompt="Which image has better composition?"
        )
    """
    logger.info(f"Comparing {len(image_paths)} images")

    try:
        inputs = CompareImagesInput(
            image_paths=image_paths,
            prompt=prompt,
            model=model,
            use_grounding=use_grounding,
            thinking_level=thinking_level,
        )

        client = get_api_client()
        call_kwargs: Dict[str, Any] = {
            "prompt": inputs.prompt,
            "model": inputs.model,
            "use_grounding": inputs.use_grounding,
        }
        if inputs.thinking_level is not None:
            call_kwargs["thinking_level"] = inputs.thinking_level
        result = await client.compare_images(
            [Path(p) for p in inputs.image_paths],
            **call_kwargs,
        )

        if result.success:
            data = result.data or {}
            compared = CompareImagesResult(
                success=True,
                message=f"Compared {len(inputs.image_paths)} images",
                comparison=data.get("analysis", result.output),
                image_count=len(inputs.image_paths),
            )
            if data.get("warnings"):
                compared.warnings = data["warnings"]
            return ok(compared)
        else:
            return _fail(result.error or "Comparison failed")

    except ValidationError as e:
        return _invalid(e)
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        return _fail(f"Error comparing images: {str(e)}")


@mcp.tool(
    icons=TOOL_ICONS,
    annotations=REMOTE_READ,
    tags=tool_tags("evaluate_image"),
    timeout=tool_timeout("evaluate_image"),
    output_schema=result_schema("evaluate_image"),
)
async def evaluate_image(
    image_paths: EvaluateImagePathsParam,
    questions: DecisionQuestionsParam,
    context: Optional[str] = None,
    model: DecisionModelParam = None,
) -> Dict[str, Any] | ToolResult:
    """Evaluate structured visual QA questions on 1-10 images via gemini-decision-1.

    Supports calibrated 'noul' (yes/no boolean), 'choice' (A/B/N categorical),
    and 'score' (ordered rubric) questions in a single batched pass with
    calibrated confidence probabilities and zero output-token billing.
    Currently served on the Gemini Developer API (v1beta) only.

    Args:
        image_paths: Paths to 1-10 local images evaluated together
        questions: 1-100 questions keyed by question ID. Each entry requires:
            - "type": "noul", "choice", or "score"
            - "instructions": human-readable criteria or question
            - "criteria": optional {"true_description", "false_description"}
              for "noul"; required {option_id: description} (2-255 items) for
              "choice"; required [level_0_desc, ...] (2-255 items) for "score"
        context: Optional shared text context (e.g. the generation brief)
        model: Decision model override (default: gemini-decision-1)

    Returns:
        Dictionary with calibrated answers keyed by question ID
    """
    logger.info(
        f"Evaluating {len(questions)} decision question(s) "
        f"on {len(image_paths)} image(s)"
    )

    try:
        inputs = EvaluateImageInput(
            image_paths=image_paths,
            questions=questions,
            context=context,
            model=model,
        )

        client = get_api_client()
        result = await client.evaluate_image(
            image_paths=[Path(p) for p in inputs.image_paths],
            questions=inputs.questions,
            context=inputs.context,
            model=inputs.model,
        )

        if result.success and result.data:
            return ok(
                EvaluateImageResult(
                    success=True,
                    message=result.output
                    or f"Evaluated {len(inputs.questions)} decision question(s)",
                    model=result.data.get("model", "gemini-decision-1"),
                    answers=result.data.get("answers", {}),
                    question_count=result.data.get("question_count", 0),
                    image_count=result.data.get("image_count", len(inputs.image_paths)),
                )
            )
        else:
            return _fail(result.error or "Image evaluation failed")

    except ValidationError as e:
        return _invalid(e)
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        return _fail(f"Error evaluating image: {str(e)}")


# ------------------------------------------------------------------
# Utility tools
# ------------------------------------------------------------------


@mcp.tool(
    icons=TOOL_ICONS,
    annotations=REMOTE_READ,
    tags=tool_tags("optimize_prompt"),
    timeout=tool_timeout("optimize_prompt"),
    output_schema=result_schema("optimize_prompt"),
)
async def optimize_prompt(
    prompt: str,
    style: PromptStyleParam = None,
    model: AnalysisModelParam = None,
    thinking_level: ThinkingLevelParam = None,
) -> Dict[str, Any] | ToolResult:
    """Enhance a basic prompt for dramatically better image results.

    Uses AI to add details about lighting, composition, colors,
    textures, and artistic techniques. The #1 way to improve
    generation quality.

    Args:
        prompt: Basic prompt to enhance
        style: Target style (optional): photorealistic, illustration,
            3d_render, pixel_art, watercolor, oil_painting, sketch,
            anime, cinematic, product_photo, architecture, food,
            fashion, abstract
        model: Text model override. Default gemini-3.5-flash-lite.
            Use gemini-4-hydrogen or gemini-3.8-flash for richer prompt crafting.
        thinking_level: Reasoning depth (minimal, low, medium, high, xhigh).

    Returns:
        Dictionary with original and enhanced prompts

    Example:
        optimize_prompt(prompt="a cat sitting on a chair")

        optimize_prompt(
            prompt="coffee shop interior",
            style="cinematic"
        )
    """
    logger.info(
        "Optimizing prompt: style=%s model=%s", style or "none", model or "default"
    )
    logger.debug("Prompt to optimize: %s", prompt[:50])

    try:
        inputs = OptimizePromptInput(
            prompt=prompt,
            style=style,
            model=model,
            thinking_level=thinking_level,
        )

        client = get_api_client()
        call_kwargs: Dict[str, Any] = {
            "prompt": inputs.prompt,
            "style": inputs.style,
            "model": inputs.model,
        }
        if inputs.thinking_level is not None:
            call_kwargs["thinking_level"] = inputs.thinking_level
        result = await client.optimize_prompt(**call_kwargs)

        if result.success and result.data:
            optimized = OptimizePromptResult(
                success=True,
                message="Prompt optimized",
                original_prompt=result.data.get("original_prompt", prompt),
                enhanced_prompt=result.data.get("enhanced_prompt", result.output),
                style=inputs.style,
            )
            if result.data.get("warnings"):
                optimized.warnings = result.data["warnings"]
            return ok(optimized)
        else:
            return _fail(result.error or "Prompt optimization failed")

    except ValidationError as e:
        return _invalid(e)
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        return _fail(f"Error optimizing prompt: {str(e)}")


@mcp.tool(
    icons=TOOL_ICONS,
    annotations=LOCAL_READ,
    tags=tool_tags("list_templates"),
    output_schema=result_schema("list_templates"),
)
async def list_templates(
    category: Optional[str] = None,
) -> Dict[str, Any] | ToolResult:
    """List available prompt templates for image generation.

    Args:
        category: Filter by category (product_photography, social_media,
            illustration, portrait, architecture, food, fashion,
            abstract, logo, panoramic). Omit for all.

    Returns:
        Dictionary with template list and categories
    """
    try:
        inputs = ListTemplatesInput(category=category)

        from pixelforge_mcp.utils.templates import get_template_library

        library = get_template_library()

        templates = library.list_templates(category=inputs.category)
        categories = library.list_categories()

        return ok(
            TemplateListResult(
                success=True,
                message=f"{len(templates)} template(s)",
                templates=templates,
                count=len(templates),
                categories=categories,
                filter=inputs.category,
            )
        )
    except ValidationError as e:
        return _invalid(e)
    except Exception as e:
        logger.error(f"Template listing failed: {e}", exc_info=True)
        return _fail(str(e))


@mcp.tool(
    icons=TOOL_ICONS,
    annotations=LOCAL_READ,
    tags=tool_tags("apply_template"),
    output_schema=result_schema("apply_template"),
)
async def apply_template(
    template_name: str,
    subject: str,
) -> Dict[str, Any] | ToolResult:
    """Apply a prompt template with a subject to generate a ready-to-use prompt.

    Args:
        template_name: Name of the template (e.g., 'product_hero',
            'instagram_post'). Use list_templates() to see all.
        subject: The subject to fill into the template
            (e.g., 'wireless headphones', 'coffee shop')

    Returns:
        Dictionary with rendered prompt and recommendations

    Example:
        apply_template(
            template_name="product_hero",
            subject="wireless headphones"
        )
    """
    try:
        inputs = ApplyTemplateInput(
            template_name=template_name,
            subject=subject,
        )

        from pixelforge_mcp.utils.templates import get_template_library

        library = get_template_library()

        result = library.apply_template(
            inputs.template_name,
            {"subject": inputs.subject},
        )

        if result:
            return ok(
                ApplyTemplateResult(
                    success=True,
                    message=f"Template '{result['name']}' applied",
                    name=result["name"],
                    category=result.get("category"),
                    rendered_prompt=result.get("rendered_prompt"),
                    recommended_model=result.get("recommended_model"),
                    recommended_aspect_ratio=result.get("recommended_aspect_ratio"),
                )
            )
        else:
            available = [t["name"] for t in library.list_templates()]
            return _fail(
                f"Template '{inputs.template_name}' not found",
                available_templates=available,
            )
    except ValidationError as e:
        return _invalid(e)
    except Exception as e:
        logger.error(f"Template application failed: {e}", exc_info=True)
        return _fail(str(e))


@mcp.tool(
    icons=TOOL_ICONS,
    annotations=LOCAL_READ,
    tags=tool_tags("estimate_cost"),
    output_schema=result_schema("estimate_cost"),
)
async def estimate_cost(
    operation: CostOperationParam,
    model: CostModelParam = None,
    number_of_images: CostImageCountParam = 1,
) -> Dict[str, Any] | ToolResult:
    """Estimate the cost of an image, analysis, evaluation or video operation.

    Shows pricing per model per operation to help with budgeting.

    Args:
        operation: "generate", "edit", "analyze", "evaluate", or "video"
        model: Model to estimate for (default: all models that
            support the operation). Image models price generate/edit
            per image at 1K; text models price analyze per call.
        number_of_images: Number of images, calls or clips, 1-100
            (default: 1); video is priced per default 5 s 720p clip

    Returns:
        Dictionary with cost estimates

    Example:
        estimate_cost(operation="generate")
        estimate_cost(
            operation="generate",
            model="gemini-3-pro-image",
            number_of_images=10
        )
    """
    try:
        inputs = EstimateCostInput(
            operation=operation,
            model=model,
            number_of_images=number_of_images,
        )

        if inputs.model:
            # Single model estimate
            costs = COST_TABLE.get(inputs.model)
            if not costs:
                return _fail(f"Unknown model: {inputs.model}")
            if inputs.operation not in costs:
                return _fail(
                    f"Model {inputs.model} does not support "
                    f"operation '{inputs.operation}'"
                )
            unit_price = unit_cost(inputs.model, inputs.operation)
            total = round(unit_price * inputs.number_of_images, 4)
            return ok(
                CostEstimateResult(
                    success=True,
                    message=(
                        f"{inputs.operation} x{inputs.number_of_images} on "
                        f"{inputs.model}: ${total} (approximate)"
                    ),
                    model=inputs.model,
                    operation=inputs.operation,
                    unit_cost_usd=unit_price,
                    number_of_images=inputs.number_of_images,
                    total_cost_usd=total,
                    estimates=[
                        CostEstimate(
                            model=inputs.model,
                            unit_cost_usd=unit_price,
                            total_cost_usd=total,
                        )
                    ],
                )
            )
        else:
            # All models comparison
            estimates: List[CostEstimate] = []
            for model_name, costs in COST_TABLE.items():
                if inputs.operation not in costs:
                    continue
                unit_price = unit_cost(model_name, inputs.operation)
                total = unit_price * inputs.number_of_images
                estimates.append(
                    CostEstimate(
                        model=model_name,
                        unit_cost_usd=unit_price,
                        total_cost_usd=round(total, 4),
                    )
                )
            return ok(
                CostEstimateResult(
                    success=True,
                    message=(
                        f"{inputs.operation} x{inputs.number_of_images}: "
                        f"{len(estimates)} model(s) priced"
                    ),
                    operation=inputs.operation,
                    number_of_images=inputs.number_of_images,
                    estimates=estimates,
                    note="Prices are approximate and may change.",
                )
            )

    except ValidationError as e:
        return _invalid(e)
    except Exception as e:
        return _fail(f"Error estimating cost: {str(e)}")


# ------------------------------------------------------------------
# History & batch tools
# ------------------------------------------------------------------


@mcp.tool(
    icons=TOOL_ICONS,
    annotations=LOCAL_READ,
    tags=tool_tags("list_history"),
    output_schema=result_schema("list_history"),
)
async def list_history(
    limit: HistoryLimitParam = 20,
    offset: HistoryOffsetParam = 0,
    tool_filter: Optional[str] = None,
) -> Dict[str, Any] | ToolResult:
    """List the generation history, newest first.

    Every call of generate_image, edit_image, remove_background,
    transform_image, upscale_image, advanced_edit, generate_video and
    edit_video is one entry, and batch_generate logs one entry per prompt.
    Failures are logged too, with success false and the error.

    Args:
        limit: Maximum entries to return, 1-100 (default: 20)
        offset: Skip this many entries, 0 or more (for pagination)
        tool_filter: Filter by tool name (generate_image, edit_image, etc.)

    Returns:
        Dictionary with history entries
    """
    try:
        history = history_module.get_history()

        def read_page() -> tuple[List[Dict[str, Any]], int]:
            entries = history.list_entries(
                limit=limit, offset=offset, tool_filter=tool_filter
            )
            return entries, history.count(tool_filter=tool_filter)

        # The first read loads the history file from disk.
        entries, total = await asyncio.to_thread(read_page)
        return ok(
            HistoryPageResult(
                success=True,
                message=f"{len(entries)} of {total} history entries",
                entries=[HistoryEntry.model_validate(e) for e in entries],
                count=len(entries),
                total=total,
                offset=offset,
                limit=limit,
            )
        )
    except Exception as e:
        logger.error(f"History listing failed: {e}", exc_info=True)
        return _fail(f"Error reading history: {e}")


@mcp.tool(
    icons=TOOL_ICONS,
    annotations=LOCAL_READ,
    tags=tool_tags("get_generation_details"),
    output_schema=result_schema("get_generation_details"),
)
async def get_generation_details(
    generation_id: str,
) -> Dict[str, Any] | ToolResult:
    """Get one history entry by its generation ID.

    Every tool that writes files returns a generation_id on success and on
    failure (batch_generate gives one per results[] item). Arguments the
    server rejects before the tool runs, and internal errors, are logged
    without returning an ID; list_history lists every entry. Entries are
    kept in .pixelforge_history.json in the output directory until that
    file is deleted. An unknown ID is an error result.

    Args:
        generation_id: The generation_id a tool returned, or an entry id
            from list_history

    Returns:
        Dictionary with generation details
    """
    try:
        entry = await asyncio.to_thread(
            history_module.get_history().get_entry, generation_id
        )
        if not entry:
            return _fail(f"Generation '{generation_id}' not found")
        # The entry's own "success" stays under "entry"; the other keys are
        # also copied to the top level for one minor release.
        legacy = {key: entry[key] for key in HISTORY_LEGACY_KEYS if key in entry}
        return ok(
            HistoryEntryResult(
                success=True,
                message=f"Generation '{generation_id}' found",
                entry=HistoryEntry.model_validate(entry),
                **legacy,
            )
        )
    except Exception as e:
        logger.error(f"History lookup failed: {e}", exc_info=True)
        return _fail(f"Error reading history: {e}")


@mcp.tool(
    icons=TOOL_ICONS,
    annotations=BILLED_WRITE,
    tags=tool_tags("batch_generate"),
    timeout=tool_timeout("batch_generate"),
    output_schema=result_schema("batch_generate"),
)
async def batch_generate(
    prompts: BatchPromptsParam,
    model: ImageModelParam = None,
    aspect_ratio: AspectRatioParam = "1:1",
    output_format: OutputFormatParam = "png",
    quality: QualityParam = None,
) -> Dict[str, Any] | ToolResult:
    """Generate multiple images in parallel from a list of prompts.

    Args:
        prompts: List of text prompts (1-10, each at most 2000 characters)
        model: Model to use for all generations (optional)
        aspect_ratio: Aspect ratio for all images (default: 1:1)
        output_format: Output format for all images (default: png)
        quality: Quality preset (fast, balanced, quality). Mutually exclusive
            with 'model'.

    Returns:
        Dictionary with per-prompt results
    """
    try:
        inputs = BatchGenerateInput(
            prompts=prompts,
            model=model,
            aspect_ratio=aspect_ratio,
            output_format=output_format,
            quality=quality,
        )
    except ValidationError as e:
        logger.error(f"Validation error: {e}")
        return _invalid(e)

    prompts = inputs.prompts
    logger.info(f"Batch generating {len(prompts)} images")

    # Resolve quality preset
    resolved_model = inputs.model
    resolved_image_size = None
    if inputs.quality:
        preset = QUALITY_PRESETS[inputs.quality]
        resolved_model = preset["model"]
        resolved_image_size = preset["image_size"]

    try:
        client = get_api_client()
    except Exception as e:
        logger.error(f"Batch setup failed: {e}", exc_info=True)
        return _fail(f"Error generating batch: {e}")

    async def _logged_item(
        i: int,
        prompt: str,
        output_path: Optional[str],
        error: Optional[str],
    ) -> BatchItem:
        """Log one prompt's outcome and return its item with the entry ID."""
        generation_id = await _log_history(
            tool="batch_generate",
            params={
                "prompt": prompt,
                "model": resolved_model,
                "aspect_ratio": inputs.aspect_ratio,
                "output_format": inputs.output_format,
                "quality": inputs.quality,
                "batch_index": i,
            },
            success=error is None,
            output_paths=[output_path] if output_path else [],
            model=resolved_model,
            error=error,
        )
        return BatchItem(
            index=i,
            prompt=prompt[:100],
            success=error is None,
            output_path=output_path,
            error=error,
            generation_id=generation_id,
        )

    async def _gen_one(i: int, prompt: str) -> BatchItem:
        path = generate_output_path(
            prefix=f"batch_{i + 1}",
            output_format=inputs.output_format,
        )
        result = await progress.track(
            client.generate(
                prompt=prompt,
                output_path=path,
                aspect_ratio=inputs.aspect_ratio,
                model=resolved_model,
                image_size=resolved_image_size,
                output_format=inputs.output_format,
            )
        )
        if result.success and path.is_file():
            return await _logged_item(i, prompt, str(path.absolute()), None)
        error = result.error if not result.success else _missing_output(path)
        return await _logged_item(i, prompt, None, error or "Unknown error")

    progress = _ImageProgress(len(prompts))
    results = await asyncio.gather(
        *[_gen_one(i, p) for i, p in enumerate(prompts)],
        return_exceptions=True,
    )

    # A prompt whose call raised is logged here, as a failure.
    processed: List[BatchItem] = []
    for i, r in enumerate(results):
        if isinstance(r, BaseException):
            processed.append(
                await _logged_item(i, prompts[i], None, str(r) or type(r).__name__)
            )
        else:
            processed.append(r)

    succeeded = sum(1 for r in processed if r.success)
    message = f"{succeeded}/{len(prompts)} images generated"
    batch = BatchResult(
        success=succeeded > 0,
        message=message,
        results=processed,
        total=len(prompts),
        succeeded=succeeded,
        failed=len(prompts) - succeeded,
    )

    # A batch with at least one image is a partial success, not an error.
    if succeeded == 0:
        first_error = next((r.error for r in processed if r.error), None)
        if first_error:
            message = f"{message}: {first_error}"
        summary = ok(batch)
        del summary["success"], summary["message"]
        return _fail(message, **summary)
    return ok(batch)


# ------------------------------------------------------------------
# Info tools
# ------------------------------------------------------------------


@mcp.tool(
    icons=TOOL_ICONS,
    annotations=LOCAL_READ,
    tags=tool_tags("list_available_models"),
    output_schema=result_schema("list_available_models"),
)
async def list_available_models() -> Dict[str, Any] | ToolResult:
    """List all available image generation models with capabilities.

    Returns model details including speed, quality, resolution
    support, and best use cases. Use this to pick the right model
    for your task.

    Returns:
        Dictionary with model details and selection guidance

    Example:
        list_available_models()
    """
    logger.info("Listing available models")

    try:
        client = get_api_client()
        result = await client.list_models()

        if result.success and result.data:
            return ok(
                ModelCatalogResult(
                    success=True,
                    message=result.output or "Model catalogue",
                    models=result.data.get("models", []),
                    analysis_models=result.data.get("analysis_models", []),
                    decision_models=result.data.get("decision_models", []),
                    video_models=result.data.get("video_models", []),
                    recommendation=result.data.get("recommendation", ""),
                    note=(
                        "Each model can be selected per-request "
                        "via the 'model' parameter in "
                        "generate_image() and edit_image()"
                    ),
                )
            )
        else:
            fallback: Dict[str, Any] = {
                "success": True,
                "message": "Built-in image model list",
                "models": [
                    {
                        "name": "gemini-nano-banana-3",
                        "description": "Flagship: RGBA alpha, 8K, custom WxH, "
                        "SVG, layers, direct upscale, binary masks",
                        "default": True,
                    },
                    {
                        "name": "gemini-nano-banana-2.1",
                        "description": "Previous-gen all-round, panoramic, grounded",
                        "default": False,
                    },
                    {
                        "name": "gemini-3.1-flash-lite-image",
                        "description": "Fastest and cheapest, 1K only",
                        "default": False,
                    },
                    {
                        "name": "gemini-3.1-flash-image",
                        "description": "Panoramic, grounded, 0.5K-4K",
                        "default": False,
                    },
                    {
                        "name": "gemini-3-pro-image",
                        "description": "Max text fidelity",
                        "default": False,
                    },
                ],
                "note": "Model switching available on every request",
            }
            return ok(ModelCatalogResult(**fallback))

    except Exception as e:
        logger.error(f"Error listing models: {e}", exc_info=True)
        return _fail(f"Error listing models: {str(e)}")


@mcp.tool(
    icons=TOOL_ICONS,
    annotations=LOCAL_READ,
    tags=tool_tags("get_server_info"),
    output_schema=result_schema("get_server_info"),
)
def get_server_info() -> Dict[str, Any] | ToolResult:
    """Get MCP server configuration, capabilities, and the tools by group.

    Returns:
        Dictionary with server info and feature overview
    """
    try:
        config = get_config()
    except Exception as e:
        logger.error(f"Configuration load failed: {e}", exc_info=True)
        return _fail(f"Error loading configuration: {e}")

    info: Dict[str, Any] = {
        "success": True,
        "message": f"{config.server.name} {VERSION} on the {config.backend} backend",
        "server": {
            "name": config.server.name,
            "version": VERSION,
            "log_level": config.server.log_level,
        },
        "storage": {
            "output_directory": str(config.storage.output_dir),
            # Empty: input files may come from any readable path.
            "allowed_input_dirs": [str(d) for d in config.storage.allowed_input_dirs],
        },
        "imagen": {
            "default_model": config.imagen.default_model,
            "default_aspect_ratio": (config.imagen.default_aspect_ratio),
            "default_temperature": config.imagen.default_temperature,
        },
        "backend": {
            "name": config.backend,
            "project_id": config.vertex.project_id,
            "location": config.vertex.location,
        },
        "tools": tools_by_group(),
        "vertex_ai": {
            "enabled": config.vertex.enabled,
            "active": config.backend == "vertex_ai",
            "project_id": config.vertex.project_id,
            "location": config.vertex.location,
            "setup": "Set GOOGLE_CLOUD_PROJECT and GOOGLE_APPLICATION_CREDENTIALS "
            "(service account) to run every tool through Vertex AI; set "
            "GOOGLE_GENAI_USE_VERTEXAI=true to prefer it over an API key",
        },
        "timeouts": {
            "http_timeout_sec": TIMEOUTS.http_timeout_sec,
            "video_http_timeout_sec": TIMEOUTS.video_http_timeout_sec,
            "retry_attempts": RETRY_ATTEMPTS,
            "video_retry_attempts": VIDEO_RETRY_ATTEMPTS,
            "tool_timeout_sec": TIMEOUTS.api_tool_timeout_sec,
            "video_tool_timeout_sec": TIMEOUTS.video_tool_timeout_sec,
        },
        "limits": {
            "max_concurrent_billed_calls": config.limits.max_concurrent_billed_calls,
            "max_billed_units_per_minute": config.limits.max_billed_units_per_minute,
            "unit": UNIT_DESCRIPTION,
        },
        "features": {
            "resolution_control": (
                "0.5K/1K/2K/4K/8K via image_size, plus custom WxH dimensions "
                "(512x512 to 2048x2048) on gemini-nano-banana-3"
            ),
            "multi_image": "1-4 variations via number_of_images",
            "output_formats": "png, jpeg, webp, and layered svg (generate_svg)",
            "person_generation": "Accepted for compatibility, not enforced "
            "by the Gemini API",
            "reference_images": "Up to 14 style/character refs",
            "prompt_optimization": "AI-enhanced prompts",
            "ocr": "Text extraction from images",
            "object_detection": "Bounding box detection",
            "background_removal": (
                "Native RGBA transparent PNG via gemini-nano-banana-3 "
                "(set transparent=false for flat white or JPEG)"
            ),
            "layered_svg": (
                "Editable layered SVG + composite PNG preview via generate_svg "
                "(gemini-nano-banana-3)"
            ),
            "layer_decomposition": (
                "Split scenes into 3-6 registered raster PNG layers via "
                "decompose_layers (gemini-nano-banana-3)"
            ),
            "object_segmentation": (
                "Extract 1-6 named subjects onto transparent RGBA PNGs via "
                "segment_objects (gemini-nano-banana-3)"
            ),
            "image_transforms": "Crop, resize, rotate, flip, "
            "blur, sharpen, grayscale, watermark",
            "image_comparison": "Multi-image analysis",
            "structured_decisions": (
                "Calibrated noul/choice/score QA via gemini-decision-1"
            ),
            "video_generation": (
                "3-15s video + stereo audio generation & editing via "
                "gemini-omni-1.2-flash"
            ),
            "cost_estimation": "Per-operation pricing",
            "prompt_templates": "Curated templates with " "model/ratio recommendations",
            "generation_history": "Every call of "
            + ", ".join(history_tools())
            + " is logged, success or failure (batch_generate per prompt), "
            "and returns a generation_id; browse with list_history, look up "
            "with get_generation_details. Kept in .pixelforge_history.json in "
            "the output directory until it is deleted",
            "batch_generation": "Parallel generation of up to 10 images",
        },
    }
    try:
        return ok(ServerInfoResult(**info))
    except ValidationError as e:
        logger.error(f"Server info does not match its schema: {e}", exc_info=True)
        return _fail(f"Error building server info: {e}")


def configure_logging(level: str) -> None:
    """Send log records to stderr at ``level``.

    Adds one stderr handler to the root logger unless it already has one, and
    keeps the HTTP client request logs off unless ``level`` is DEBUG.
    """
    root = logging.getLogger()
    logging.basicConfig(stream=sys.stderr, format=LOG_FORMAT)
    root.setLevel(level.upper())
    http_level = logging.NOTSET if root.level <= logging.DEBUG else logging.WARNING
    for name in HTTP_LOGGERS:
        logging.getLogger(name).setLevel(http_level)


def main() -> None:
    """Main entry point for the MCP server."""
    # Configure before loading the config, so a load failure is logged in the
    # usual format; the configured level is applied once the config is read.
    configure_logging("INFO")
    try:
        config = get_config()
        configure_logging(config.server.log_level)
        logger.info("Starting %s v%s", config.server.name, VERSION)
        logger.info("Output directory: %s", config.storage.output_dir)
        # The FastMCP banner is noise on stderr, and showing it also runs a
        # PyPI version check that contacts pypi.org and suggests
        # "pip install --upgrade fastmcp", which is wrong for pipx and uvx.
        mcp.run(show_banner=False)
    except Exception as e:
        logger.error(f"Server startup failed: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
