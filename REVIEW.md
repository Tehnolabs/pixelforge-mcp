# Code Review Guidelines (`pixelforge-mcp`)

This document defines repository-specific invariants and domain conventions for automated and human code reviews.

## 1. Architecture & Tool Contract

- **Three-layer tool flow:** Every MCP tool change must stay aligned across:
  1. `src/pixelforge_mcp/utils/validation.py` — Pydantic v2 input schemas, defaults, model registries, and field/model validators.
  2. `src/pixelforge_mcp/utils/api_client.py` — `ImagenAPIClient` async SDK calls, response parsing, and sanitized error handling.
  3. `src/pixelforge_mcp/server.py` — `@mcp.tool()` registration (with `icons=SERVER_ICONS`, one of the annotation presets `LOCAL_READ` / `REMOTE_READ` / `BILLED_WRITE` / `BILLED_OVERWRITE` / `LOCAL_OVERWRITE`, and `tags=tool_tags(...)`: `billed` for tools that call Google plus one group tag, both read from `TOOL_CATALOG` in `src/pixelforge_mcp/catalog.py`, where every new tool needs an entry), input validation, output path handling, history logging, and structured response formatting.
- **Top-level imports:** Keep imports at module top level rather than inside functions unless breaking a documented circular import.
- **Import-time side effects:** Importing `pixelforge_mcp.server` must not create output directories or mutate the filesystem before a tool or `get_config()` is invoked.
- **Tool failures:** Every failure path returns `_fail(...)` or `_invalid(e)` from `server.py` (a `ToolResult` with `is_error=True` and the `{"success": False, "message": ...}` payload); flag any plain `{"success": False}` dict return. Partial successes (`generate_image` `partial_failure`, `batch_generate` with at least one image) stay `isError=false`. Handlers keep the `-> Dict[str, Any] | ToolResult` annotation, register `output_schema=result_schema("<name>")`, and build every success with `ok(<Model>(...))` from `src/pixelforge_mcp/results.py`; flag a hand-written success dict, a `**data` spread into a result, a result key missing from the tool's model, or an output file dropped from a result without a warning or failure, and `FastMCP(..., mask_error_details=True)` must stay, so setup errors with a user-facing hint must be caught and returned with `_fail` rather than raised.
- **Progress and cancellation:** Long-running tools report progress only through `_progress`, `_ImageProgress.track` and `_heartbeat` in `server.py`; flag a `ctx: Context` parameter added to a handler, an un-awaited progress call, or a heartbeat task that is not cancelled in `finally`. Per-image progress counts failed images too, so it reaches the total. Never catch `BaseException` or `asyncio.CancelledError` around API calls: client cancellation must cancel every in-flight request.
- **Time limits:** Every billed tool registration passes `timeout=tool_timeout("<name>")` and no local tool sets one; flag a billed tool without it or a hard-coded number. Tool timeouts must stay derived from `src/pixelforge_mcp/timeouts.py` (attempts × per-attempt HTTP timeout + backoff + margin), so the SDK times out before FastMCP does. Requests to Google go through `_get_genai_client()` or, for Interactions (video), `_get_video_client()` with `VIDEO_RETRY_ATTEMPTS`; flag a new `genai.Client` built without `_http_options(...)`. Timeout messages must warn that the request may have been billed. `tool_timeout_sec` in `plugins/pixelforge/mcp/codex.json` and `timeout` (ms) in `mcp/claude.json` must exceed the largest tool timeout.
- **Event loop:** Tool bodies are async and run on the event loop. Flag Pillow encode or decode (`save`, `load`, transforms), base64 of file contents, whole-file reads or writes, and history writes that are not wrapped in `asyncio.to_thread` (or one of the `ImagenAPIClient` helpers that do it: `_image_parts`, `_image_content_blocks`, `_save_interaction_video`, and `_log_history` in `server.py`). Flag a second save that re-opens a file to add metadata, a PIL image passed in `contents` instead of a `types.Part` from `_load_image_part`, a MIME type taken from the file suffix, and an image or video output written without `write_atomically`.
- **Instruction budget:** `SERVER_INSTRUCTIONS` in `src/pixelforge_mcp/instructions.py` must stay under `4,096` characters.

## 2. Google GenAI SDK (`google-genai` v3.6+) & Endpoint Conventions

Verify model names and wire formats against `validation.py` and `api_client.py` before flagging unfamiliar identifiers:

- **Dual backend support:** Most tools run against both the Gemini Developer API (`GOOGLE_API_KEY` / `GEMINI_API_KEY` / `GOOGLE_GENERATIVE_AI_API_KEY`) and Vertex AI (`GOOGLE_CLOUD_PROJECT` + ADC). Verify backend-specific behavior when touching client initialization, auth precedence, or endpoint selection.
- **`v1` vs `v1beta` routing:** Stable `v1` is the default API version. `_beta_api_version()` selects `v1beta` only when preview features require it (`thinking_level`, `SearchTypes` image search grounding, `reference_video`, `decisions`, and `interactions`).
- **Decisions API (`gemini-decision-1`):**
  - Called via `client.aio.decisions.create` on `v1beta` (Gemini API only; Vertex AI must raise a clear configuration error).
  - Valid Google Decisions API question types are `"noul"` (calibrated yes/no belief in nouls), `"choice"`, and `"score"` (`DECISION_QUESTION_TYPES` in `validation.py`) — `"noul"` is intentional, not a typo for `"bool"`.
- **Interactions API (`gemini-omni-1.2-flash`):**
  - Video generation and editing use `client.aio.interactions.create` with `store=False` and `response_format={"type": "video", ...}`.
  - Do **not** pass `response_modalities=["VIDEO"]` on Interactions requests (deprecated and rejected with HTTP 400 by `/v1beta/interactions`).
  - `duration` in `VideoResponseFormat` is accepted for generation and `task="extend"`, and rejected by the API when `task="edit"`.
- **Multimodal analysis (`gemini-4-*` / `gemini-3.6-flash`):**
  - `_call_text_model()` intentionally omits a hardcoded `temperature` override so Gemini 4 thinking models retain their calibrated default sampling.
  - Image-only models (`IMAGE_MODELS`) must be rejected on text/analysis tools with a clear error message.

## 3. Security & Input Validation

- **Secret redaction:** Never log, print, return, or commit raw API keys, bearer tokens, or service-account JSON payloads. Exceptions surfaced from SDK/network calls must pass through sanitization helpers before reaching MCP clients.
- **Advertised schemas:** Tool parameters in `server.py` use the parameter types from `validation.py`, so every closed set carries an `enum` and every limit a `minimum`/`maximum` or `minItems`/`maxItems` built from the same constant the input model checks. Flag hard-coded enum lists or numbers in `server.py`, a `Literal` on a parameter whose validator normalises letter case, `Annotated[Optional[...], ...]` (puts the enum beside `anyOf` and makes `null` invalid), an enum on `model`, and any parameter without a description.
- **Filesystem safety:** Validate user-supplied input/output paths, image/video file extensions, byte size limits, dimensions, and aspect ratios in `validation.py` or `transforms.py` before reading large blobs or calling external APIs.
- **Server-configured file access:** Image and video inputs must go through `_validate_image_path` / `_validate_video_file_path` (symlink-resolved absolute path, `PIXELFORGE_ALLOWED_INPUT_DIRS` allowlist, `MAX_INPUT_IMAGE_BYTES` / `MAX_INPUT_VIDEO_BYTES`, Pillow-detected PNG/JPEG/WEBP content); flag a new file input that skips them or a validator that lets `FileNotFoundError`, `OSError` or `UnidentifiedImageError` escape instead of `ValueError`. Every tool with `output_filename` takes `overwrite: bool = False` and claims its path through `generate_output_path` / `generate_video_output_path` (which raise `OutputPathError` for a taken name) before any billed call or local image work; flag a write path that bypasses the claim or a claim placed after the API call. File access settings come only from server configuration (`PIXELFORGE_OUTPUT_DIR`, `PIXELFORGE_ALLOWED_INPUT_DIRS`, `PIXELFORGE_CONFIG`), never from tool arguments.
- **Startup:** `main()` must keep `mcp.run(show_banner=False)`. The FastMCP banner runs a PyPI update check at launch; the server contacts only Google, and only from tool calls. Nothing may be written to stdout outside the MCP protocol.
- **GitHub Actions workflows:** Never interpolate untrusted PR titles, descriptions, branch names, or comment bodies directly into `run:` shell scripts; pass untrusted values through `env:` variables or structured JSON (`jq`).

## 4. Plugin Bundle & Version Synchronization

- **Version lockstep:** Package and plugin versions must match across `pyproject.toml`, the `VERSION` constant in `src/pixelforge_mcp/config.py`, `.claude-plugin/marketplace.json`, and `plugins/pixelforge/.{claude,codex,cursor}-plugin/plugin.json` (managed via `python scripts/set_version.py X.Y.Z`). `VERSION` is the only version in the source: serverInfo, `get_server_info` and the startup log must read it, never a config value. Pure CI, workflow, test, or documentation PRs do not require a version bump.
- **Plugin layout:** `plugins/pixelforge/` serves Claude Code, Codex, and Cursor simultaneously via per-client manifests and `mcp/{claude,codex,cursor}.json`. Never add a shared root `plugin.json`, `.mcp.json`, or `mcp.json` inside `plugins/pixelforge/`.
- **Agent Skills (`plugins/pixelforge/skills/*/SKILL.md`):** Must stay `<= 200` lines, use only standard frontmatter keys (`name`, `description`, `license`, `compatibility`, `metadata`, `allowed-tools`), avoid `mcp__` prefixes in skill bodies, and reference only current model IDs.

## 5. What Automated CI Already Enforces (Avoid Duplicate Nitpicks)

CI runs `black --check src/ tests/`, `ruff check src/ tests/`, `mypy src/` (strict mode), `claude plugin validate`, `pytest tests/unit/` (including the in-memory `fastmcp.Client` protocol tests and a stdio smoke test of the real server in `tests/unit/test_protocol.py`), and live Vertex AI `pytest tests/integration/`. Focus review feedback on behavioral correctness, API wire contracts, security boundaries, edge cases, and missing tests rather than formatting or import-order style remarks.
