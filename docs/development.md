# Development guide

This guide holds the rules behind the server code. Read the section for the area you change. `AGENTS.md` has the commands and the short rules. Tests enforce most of what is written here.

## Add or change a tool

A tool change touches these files, in this order:

1. `src/pixelforge_mcp/utils/validation.py`: the input model and its constants.
2. `src/pixelforge_mcp/utils/api_client.py`: the method on `ImagenAPIClient`.
3. `src/pixelforge_mcp/server.py`: the `@mcp.tool()` handler.
4. `src/pixelforge_mcp/results.py`: the result model.
5. `src/pixelforge_mcp/catalog.py`: the `TOOL_CATALOG` entry.
6. `tests/unit/`: tests for the validation rules and the client behavior.

### Input model

- Add or update the Pydantic input model in `validation.py`, for example `AnalyzeImageInput`. It defines parameters, types, defaults and validation rules.
- Keep every allowed-value list and limit as a module constant.
- Add a parameter type for each constant in the "Tool parameter types" section at the end of the file.
- Use `one_of(LIST)` for closed sets.
- Use `model_examples(...)` for `model`.
- Use `limits(minimum=..., maximum=...)` or `limits(minItems=..., maxItems=...)` for bounds that the input model or handler already checks. The tool then keeps answering with its own `Invalid input` payload.
- Use a real `Field(ge=..., le=...)` only where no input model checks the value. The `list_history` page bounds are an example.

### Handler

- Add or update the `@mcp.tool()` handler in `server.py`. It wires validation, the API client and the response.
- Annotate parameters with the types from `validation.py`, such as `OutputFormatParam`, `ThinkingLevelParam` and `ImageCountParam`. The advertised `inputSchema` then carries the same enums and bounds as the input model.
- Use `one_of`, not `Literal`, where the validator normalises letter case.
- Keep `Optional[...]` outside `Annotated[...]`, so `null` stays valid.
- Never give `model` an enum.
- Describe every parameter. Write one `Args:` docstring entry per parameter, never `x, y:`. Or use `Field(description=...)`, which wins over the docstring.
- Pass `icons=TOOL_ICONS` in every registration. It is one 32x32 PNG data URI. The full PNG and SVG set, `SERVER_ICONS`, goes on `FastMCP(...)` only, because `tools/list` repeats every tool icon.
- Pass one annotation preset: `LOCAL_READ`, `REMOTE_READ`, `BILLED_WRITE`, `BILLED_OVERWRITE` or `LOCAL_OVERWRITE`.
- Pass `tags=tool_tags("<name>")`.

### Catalog

- Register the tool in `TOOL_CATALOG` in `src/pixelforge_mcp/catalog.py`.
- Set its group: `generation`, `video`, `analysis`, `utility` or `history`.
- Set `billed` when the tool calls Google.
- Set `writes_files` when it saves files. This enables resource links.
- Set `writes_history` for exactly the tools that have `writes_files`. Every call of such a tool is logged and returns a `generation_id`.
- The tags (`billed` plus the group) and the `get_server_info` tool listing come from this table. A test fails when a registered tool is missing from it.
- Add the tool to `EXPECTED_ANNOTATIONS` and `EXPECTED_GROUPS` in `tests/unit/test_protocol.py`. Add it to `BILLED_TOOLS` there when it is billed.

## Results are typed

- Result models live in `src/pixelforge_mcp/results.py`. This is the one departure from the three-file flow.
- Add or reuse a model. Fields beyond `success`, `message` and `warnings` are optional, so the failure payload conforms too.
- Map the tool in `RESULT_MODELS`.
- Register the tool with `output_schema=result_schema("<name>")`.
- Build every success with `ok(<Model>(...))`, never a hand-written dict. `ok` sends only the keys the handler set.
- Image tools go through `_image_payload` or `format_image_result`. They list saved files in `images[]` and report a missing file instead of dropping it.
- Video tools go through `_video_payload`.
- Model-generated lists use lenient item models (`extra="allow"`, declared fields typed `Any`). They pass through `_json_objects`.
- After an intended change to a result model, rewrite the fixture `tests/unit/fixtures/output_schemas.json`. Run `PIXELFORGE_UPDATE_SCHEMAS=1 pytest tests/unit/test_results.py`.
- Update `SKILL_FIELDS` in that test when a skill starts to read a new field.
- Removing a deprecated key needs a CHANGELOG note and the skill updates in the same release. The deprecated keys are `output_path`, the `transform_image` `size_bytes`, and the flattened `get_generation_details` keys.

## Failures are MCP error results

- Annotate handlers `-> Dict[str, Any] | ToolResult`.
- Return every failure through `_fail(message, **extra)`. For a pydantic `ValidationError`, use `_invalid(e)`. Never return a plain `{"success": False, ...}` dict.
- Both helpers set `isError: true`. Both keep the `{"success": false, "message": ...}` payload in structured content and the text block.
- `_invalid` writes `Invalid input: <field>: <reason>` without pydantic's documentation URL. It writes a list item as `<field>[<i>]`, for example `prompts[1]`.
- Wrong-type and missing arguments never reach the handler. FastMCP rejects them first with a plain-text error result and no payload.
- A partial success stays an ordinary result. Examples are `generate_image` with `partial_failure` and `batch_generate` with at least one image.
- The server runs with `mask_error_details=True`. An exception that escapes a handler reaches the client only as `Error calling tool '<name>'`. So catch setup errors, such as missing credentials, inside the handler. Return them with `_fail`, so their hint survives.
- In tests, a direct handler call gets a `ToolResult` back on failure. Protocol tests call `call_tool(..., raise_on_error=False)` and assert `is_error` and `structured_content`.

## File access and output paths

Input files:

- Input paths go through `_validate_image_path` or `_validate_video_file_path` in `validation.py`.
- These functions resolve symlinks and apply `storage.allowed_input_dirs`. Whenever that list is set, `storage.output_dir` is allowed too.
- They cap the size with `MAX_INPUT_IMAGE_BYTES` or `MAX_INPUT_VIDEO_BYTES`. A tool that never sends its image to Google passes `local_only=True` and gets `MAX_LOCAL_INPUT_IMAGE_BYTES`.
- They check image content with Pillow against `ALLOWED_IMAGE_FORMATS`.
- They return an absolute path. Every failure is a `ValueError`.
- Tests write real inputs with `write_image` from `tests/unit/images.py`, because an empty `.png` is refused.

Output files:

- A model with `output_filename` also has `overwrite: bool = False`. Its description is `OVERWRITE_DESCRIPTION`.
- The handler passes `overwrite=inputs.overwrite` to `generate_output_path` or `generate_video_output_path`. It does this before any billed call or image work.
- Both functions raise `OutputPathError`. The handler returns it with `_fail(str(e))`.
- A claim also reserves the path for the running call. A file that does not exist yet cannot tell two overlapping calls apart.
- The reservation lives in `_IN_FLIGHT_PATHS`. It is keyed by `_claim_key`, so case and Unicode form never tell two spellings of one file apart. `OutputClaimMiddleware` releases it when the call ends.
- A path that another call holds raises `OutputPathTakenError` (`<name> is being written by another call...`), whatever `overwrite` says.
- A generated name gets `_1`, `_2` and so on added to its stem until the whole set is free. This is `_claim_generated_paths`.
- Build every new output path through `_claim_paths`, `_claim_output_path` or `_claim_generated_paths`.
- A handler called directly, outside a tool call, only checks.
- For several outputs, claim every path before the `asyncio.gather`.

## Progress

- Handlers keep their signatures. They take no `ctx: Context` parameter.
- They report through the helpers in `server.py`. The helpers do nothing outside an MCP request, or when the client sent no `progressToken`. So direct handler calls in tests still work.
- Wrap each parallel generation in `_ImageProgress(total).track(...)`. It counts finished calls, whether they succeed or fail.
- For one long render, call `await _progress(0, 1, ...)` before it and `await _progress(1, 1, "Finished")` after it.
- Wrap one long pending request, such as a video, in `async with _heartbeat("..."):`. It sends the elapsed seconds every `PROGRESS_HEARTBEAT_SEC`. It is cancelled before the block exits.
- Await every progress call. Values then stay increasing, and none arrive after the result.
- Do not catch `BaseException` or `asyncio.CancelledError` around API calls. Client cancellation must reach the `asyncio.gather` children.

## Blocking work runs in worker threads

- FastMCP runs async tool bodies on the event loop. A handler or `ImagenAPIClient` method must not do blocking work there. That includes encoding or decoding images, base64 of a file, reading or writing a whole file, and writing history.
- Wrap that work in `asyncio.to_thread`.
- Save images with `await asyncio.to_thread(ImagenAPIClient._save_image, image, path, fmt, metadata)`. It does one encode, metadata included. Never re-open a saved file to add metadata.
- Load input images with `_load_image_part` or `_image_parts`. They return the original bytes as a `types.Part`, with the MIME type from the format Pillow detects, plus the size.
- Build Interactions blocks with `_image_content_blocks` and `asyncio.to_thread(_video_content_block, ...)`.
- Write returned videos with `_save_interaction_video`.
- Log history with `await _log_history(tool="<name>", ...)`. Only `batch_generate` calls it, once per prompt.
- Write image and video outputs through `write_atomically`: a temporary file in the same directory, then `os.replace`. A tool timeout cancels the awaiting coroutine but not the worker thread.
- `write_atomically` gives the file the mode a plain write would. That is the replaced file's mode, or else 0o666 less the umask. It uses a fixed-length temporary name, so long output names still fit.
- `Image.open` alone reads only the header and may stay on the loop.
- The google-genai SDK still base64-encodes request payloads on the loop while it builds the request. The server cannot change that.
- `GenerationHistory` holds a lock around every read and write.

## Multi-file saves leave no orphans

- `_save_multi_images_sync` decodes every image before it writes the first. It removes the files it wrote when a later write fails.
- A failed `decompose_layers` or `segment_objects` therefore leaves nothing on disk. The retry finds its names free.
- A new multi-file tool saves through this function.
- It first converts an image in a mode that PNG cannot hold, such as CMYK.

## Transparency is reported as found

- A tool that sends `background="transparent"` reports what the file holds. See `_background_found` and `_has_transparency`.
- `background` falls back to `opaque` with `OPAQUE_RESPONSE_WARNING` when the model returned no transparent pixel. It never reports the requested mode.
- `segment_objects` and `decompose_layers` name each opaque cutout or layer.

## History is logged by middleware

- `HistoryMiddleware` in `server.py` is the outermost `on_call_tool` middleware. It sees successes, `_fail` and `_invalid` results, billed-call refusals and tool timeouts alike.
- For every tool marked `writes_history` in `TOOL_CATALOG`, it logs one entry:
  - the call's non-null arguments as `params`;
  - the saved files from `images[].path` or `video_path`, or the `video_uri`;
  - the model from the result or the arguments;
  - `success` from the result, and its `message` plus any `errors` as `error`.
- It adds `generation_id` to structured content and to the JSON text block.
- Handlers do not log themselves. The exception is `batch_generate`. It logs one entry per prompt through `_log_history` and sets `generation_id` on each `BatchItem`. The middleware skips a batch result whose items carry IDs.
- A cancelled call raises through the middleware and is not logged.
- Any other exception that raises through it is logged with `success: false` and re-raised unchanged. Examples are an argument that FastMCP rejects before the handler runs, and a crash that `mask_error_details` hides. The client gets FastMCP's error and no `generation_id`.
- `_log_history` never raises. When the history cannot be reached, it logs a warning and the result goes out without an ID.
- `GenerationHistory` in `utils/history.py`:
  - saves through a temporary file, `fsync` and `os.replace`;
  - renames a file that is not a JSON list to `.pixelforge_history.json.corrupt-<UTC>`, and does the same for a list with non-object items while it keeps their objects;
  - refuses to save over a file it cannot read or rename;
  - re-reads the file when its mtime or size changed, and merges its own unsaved entries;
  - uses `uuid4().hex` IDs and UTC timestamps.
- `get_history()` follows `storage.output_dir`. `reset_history()` clears it.
- Entries stay in `<output_dir>/.pixelforge_history.json` until someone deletes the file.
- `BatchGenerateInput` validates a whole batch before any call.
- Tests get a per-test history from the autouse `_isolated_history` fixture in `tests/unit/conftest.py`.

## Billed tools are time-bounded

- Every registration of a tool marked `billed` in `TOOL_CATALOG` passes `timeout=tool_timeout("<name>")`. Local tools pass none.
- The values come from `src/pixelforge_mcp/timeouts.py`.
- The per-attempt HTTP timeout is `PIXELFORGE_HTTP_TIMEOUT_SEC` (default 90 s) or `PIXELFORGE_VIDEO_HTTP_TIMEOUT_SEC` (default 300 s). It is set on the google-genai client through `HttpOptions.timeout`, in milliseconds.
- The tool timeout is attempts × HTTP timeout + backoff + 60 s, rounded up to a minute. So in the usual case the SDK's timeout reaches `_classify_error` before FastMCP's fires.
- Image tools that can make long renders are listed in `LONG_IMAGE_TOOLS` in `server.py`. They get the larger of the standard and video tool timeouts. A tool that can send a 4K or 8K render, direct upsampling or another long call must be in the list.
- Every such call carries the long budget on its own request: `_nb3_http_options(long_timeout=True)`, with `beta=False` where it needs no beta field.
- It also passes `_render_attempts(...)` to `_classify_error`, so the message counts the attempts the render had.
- The HTTP timeout limits each connect, write and read wait. It does not limit the total time of an attempt. A slow upload or a trickling response can outlast it. FastMCP's tool timeout is the hard upper bound.
- Video requests use a separate client, `_get_video_client`, with `VIDEO_RETRY_ATTEMPTS = 2`. `interactions.create` has no per-call retry setting.
- `ToolTimeoutMiddleware` in `server.py` turns a FastMCP tool timeout into a `_fail` payload. `mask_error_details=True` would hide it otherwise. Both timeout messages say the request may have been billed.
- The plugin's host timeouts must exceed the largest tool timeout. They are `tool_timeout_sec` in `mcp/codex.json` and `timeout` (in milliseconds) in `mcp/claude.json`. `test_plugin_manifests.py` checks this.

## Billed tools are rate-limited

- `BilledCallGuard` in `server.py` is an `on_call_tool` middleware. Its state and unit weights live in `src/pixelforge_mcp/guard.py`.
- It applies to every tool marked `billed` in `TOOL_CATALOG`. `BILLED_TOOLS` is derived from the catalog, so the catalog entry covers a new billed tool. The guard never applies to local tools or to other requests such as `tools/list`.
- Two limits come from `config.limits`. Set them in the YAML `limits:` section, or with `PIXELFORGE_MAX_CONCURRENT_BILLED_CALLS` and `PIXELFORGE_MAX_BILLED_UNITS_PER_MINUTE`.
- A value of `0` turns a limit off. A non-integer or negative environment value is ignored with a warning.
- The guard reads both limits on every call, so a config reload applies at once.
- Units are charged at admission, in a sliding 60-second window:
  - `generate_image` counts `number_of_images`.
  - `batch_generate` counts its prompts.
  - `generate_video` counts `duration_seconds` (default 5).
  - `edit_video` counts `duration_seconds`, or a flat 10.
  - Every other billed tool counts 1.
- `billed_units` clamps malformed arguments instead of raising. The tool's own validation still rejects them.
- A tool whose units depend on a new argument needs a case in `billed_units`.
- The concurrency limit counts tool calls, not requests to Google. A call waits up to `SLOT_WAIT_SEC` (30 s) for a slot. It gets its units back when it never runs.
- A refusal is a `_fail` result with `retry_after_seconds`. The value is null when the call alone exceeds the budget. The key is declared on `ToolResultBase`, so every tool's outputSchema allows it. A refusal is never a raised error.
- Tests reset the shared limiter through an autouse fixture in `tests/unit/conftest.py`.

## Saved files can be linked

- `ResourceLinkMiddleware` in `server.py` is an `on_call_tool` middleware.
- When `PIXELFORGE_RESOURCE_LINKS` is on, it appends one `resource_link` block per saved file to a successful result of a tool marked `writes_files` in `TOOL_CATALOG`. It reads the flag on every call through `resource_links_enabled()` in `config.py`.
- It reads the paths from structured content: `images[].path`, the successful `results[].output_path`, and `video_path`. It skips files that are not on disk.
- It keeps the JSON text block first and structured content unchanged. Handlers and result models need no change.
- A new tool that saves files sets `writes_files=True` and lists its files under one of those keys.
- The server registers no resources, so the links help only hosts that open local files. Keep the flag off by default.

## The tool list is cacheable

- `FastMCP(...)` passes `cache_ttl=CACHE_TTL_SEC` (3600 seconds) and `cache_scope="private"`.
- On the 2026-07-28 protocol, `tools/list`, `server/discover` and the other cacheable results then carry `ttlMs: 3600000` (SEP-2549). Legacy connections get no hint.
- This relies on the tool list being fixed at import.
- A tool that is added, removed or hidden at runtime needs a `notifications/tools/list_changed` or a lower TTL.
- Resources added later need per-read hints: a `ResourceResult` with its own `ttl_ms`. The server-wide hint also covers `resources/read`.

## The API client is lazy and closed on shutdown

- `get_api_client()` builds the cached `ImagenAPIClient` on the first tool call that needs Google.
- `ImagenAPIClient` builds each `genai.Client` on first use, in `_get_genai_client` and `_get_video_client`.
- Never build either at import or in the lifespan. Startup and `get_server_info` then need no credentials.
- `FastMCP(..., lifespan=app_lifespan)` runs `reset_api_client()` on teardown. It calls `ImagenAPIClient.aclose()` and clears `_client`.
- `aclose()` calls both `client.aio.aclose()` and `client.close()` on every client created. It skips clients never built, and it is safe to call twice.
- FastMCP runs the teardown whenever its session count drops to zero. Sequential in-process sessions, such as `async with Client(mcp)` twice in a test, each get a fresh client.
- A new long-lived resource goes in the same lifespan.
- Tests that set `server._client` give it an `aclose = AsyncMock()`.

## Logging and startup

- `configure_logging` in `server.py` runs from `main()`, never at import.
- It sets one stderr handler with `LOG_FORMAT` at `server.log_level`. It sets the `httpx` and `httpx2` request loggers to WARNING unless the level is DEBUG.
- Log prompt text only at DEBUG, as in `logger.debug("...: %s", prompt[:50])`.
- INFO lines carry the tool, its settings (such as model and size) and input or output file paths. They never carry prompt text.
- Use %-style arguments in new log calls.
- Do not add `ctx.info`, `ctx.log` or `client_log_level`. MCP logging is deprecated in the 2026-07-28 specification.
- `TestLoggingSetup` and `TestPromptLogging` in `test_server.py` check these rules.
- `main()` calls `mcp.run(show_banner=False)`. The FastMCP banner would also run FastMCP's PyPI update check. That check contacts pypi.org and advises `pip install --upgrade fastmcp`.
- Keep the banner off in code, not through `FASTMCP_*` variables in the plugin launchers.
- Never write to stdout before the handshake. The stdio test in `test_protocol.py` checks this.

## Models and sizes

- Model IDs, sizes, prices and deprecation dates live in the constants of `validation.py`: `IMAGE_MODELS`, `ANALYSIS_MODELS`, `PANORAMIC_MODELS` and the `DEPRECATED_*_ALIASES` tables. `list_available_models` reports them. Do not copy them into docs.
- `gemini-nano-banana-3` is the default image model. `docs/adr/006-nano-banana-3.md` is the record.
- `generate_image` rejects a size that the chosen model cannot output, before any API call.
- `0.5K` is sent to the API as `512px`. `8K` and `custom_dimensions` work on `gemini-nano-banana-3` only.
- A model without panoramic support renders a standard shape for a panoramic ratio. It does not fail.
- `upscale_image` defaults to direct upsampling on `gemini-nano-banana-3`. It sends `task="UPSCALE"` with image output only and keeps the aspect ratio exactly.
- A direct tier is a scale factor with an area cap, not a target edge. `DIRECT_UPSCALE_TIERS` holds them: `2K` doubles the size, and `4K` and `8K` quadruple it.
- `_direct_upscale_target` picks the tier whose result is nearest to `upscale_factor`. It never picks `1K`. It allows `8K` only for an input of at least 2K.
- Earlier models re-render the image generatively, up to 4K. `gemini-3.1-flash-lite-image` is rejected.
- `advanced_edit` takes `mask_mode="hard"` (a binary PNG mask) on `gemini-nano-banana-3`. It takes `mask_mode="soft"` (semantic guidance) on any model.
- Analysis tools and `optimize_prompt` accept a `model` override and a `thinking_level`. The levels each model accepts are in `validation.py`.
- `evaluate_image` uses `gemini-decision-1`. Endpoints such as Decisions, Interactions and the Nano Banana 3 beta fields need `v1beta` on the Gemini API. `_beta_api_version` returns it, and returns `None` on Vertex AI.

## Tests

- Unit tests need no credentials.
- Never call a billed tool from the protocol or stdio tests.
- pytest turns `FastMCPDeprecationWarning` into an error (`filterwarnings` in `pyproject.toml`).
- CI runs the unit tests with `FASTMCP_MCP_CAMELCASE_COMPAT=false`. Use the snake_case protocol fields: `input_schema`, `is_error` and `structured_content`.

What each test file covers:

- `test_validation.py`: input validation rules.
- `test_api_client.py`: API client behavior with a mocked google-genai SDK, including `aclose()`.
- `test_config.py` and `test_config_env.py`: configuration loading.
- `test_server.py`: handler tests, helpers such as `format_image_result`, `generate_output_path`, `estimate_cost` and `main()`, and the logging rules.
- `test_results.py`: typed results.
  - Every tool lists its result model as `outputSchema`, compared with `fixtures/output_schemas.json`.
  - A success of every tool and a failure of every billed tool run through `fastmcp.Client` and `jsonschema`.
  - It also checks missing output files and every field the skills read (`SKILL_FIELDS`).
  - History through the protocol: each file-writing tool logs its success and its failure, and returns a `generation_id` that `get_generation_details` resolves. An argument that FastMCP rejects is logged without an ID. Invalid input and billed-call refusals are logged. Partial `generate_image` failures record their errors.
- `test_history.py`: the history store.
  - Atomic saves and corrupt files renamed with their bytes intact.
  - Unreadable files never saved over.
  - IDs, timestamps and paging bounds.
  - Two instances that share a directory.
- `test_protocol.py`: protocol checks through `fastmcp.Client` in both `auto` (2026-07-28) and `legacy` (2025-11-25) modes.
  - Version negotiation, serverInfo, and the cache hint on 2026-07-28 only.
  - Server icons and the one 32x32 PNG per tool.
  - A `tools/list` size budget of 200 KB.
  - Annotations, tags, and the advertised enums, bounds, `model` examples and descriptions against the `validation.py` lists.
  - `isError` results, progress notifications, cancellation of in-flight batch calls, and tool timeouts.
  - Optional `resource_link` blocks and the lifespan.
  - Billed-call limits: both protocol eras, every billed tool refused, and no local tool.
  - A stdio smoke test starts `python -m pixelforge_mcp.server` with no credentials in a temporary directory, lists the tools and calls `estimate_cost`. It fails on any non-JSON line on stdout, a server process left running, or a file written outside its log.
- `test_transforms.py`: image transform operations.
- `test_offload.py`: blocking work off the event loop. It checks one encode per saved image, with PNG text or JPEG and WEBP EXIF metadata and JPEG quality 95. It also checks input parts, video decode, atomic video writes and concurrent history writes.
- `test_timeouts.py`: the retry backoff budget, derived tool timeouts and the timeout environment variables.
- `test_guard.py`: unit weights, the sliding window and its `retry_after_seconds`, refunds and concurrency slots.
- `test_server_json.py`: the MCP Registry entry.
  - The README `mcp-name` marker equals the `server.json` name.
  - Versions equal the package version.
  - It also checks the PyPI package fields, schema length limits, HTTPS icons that exist in the repository, and the environment variables the server reads.
- `test_dependencies.py`: dependency floors in `pyproject.toml` match `ci/constraints-min.txt` and the installed libraries.
- `test_plugin_manifests.py`: the plugin bundle, its manifests and the host timeouts.
- `test_set_version.py`: `scripts/set_version.py` and version drift.
- `test_instructions.py`: the server instructions stay short and agree with the validation tables.
- `test_review_workflow.py`: the review workflows and `REVIEW.md`.
- `test_templates.py`: the template library.

## Dependencies

- Declare every package the code imports directly. `mcp` is listed for `mcp.types`, even though `fastmcp` also installs it.
- Runtime floors live in `pyproject.toml` and are pinned in `ci/constraints-min.txt`. The `lower-bounds` CI job installs them on Python 3.11.
- When you raise a floor, update both files.

## Versions

- The version is recorded in the package metadata, the `VERSION` constant in `src/pixelforge_mcp/config.py`, the plugin manifests and `server.json`.
- `VERSION` is the only copy in the source. serverInfo, `get_server_info` and the startup log read it. A `server.version` key in a config file is ignored with a warning.
- Set the version everywhere with `python scripts/set_version.py X.Y.Z`.
- The script touches these files:
  - `pyproject.toml`
  - `src/pixelforge_mcp/config.py` (`VERSION`)
  - `plugins/pixelforge/.claude-plugin/plugin.json`
  - `plugins/pixelforge/.codex-plugin/plugin.json`
  - `plugins/pixelforge/.cursor-plugin/plugin.json`
  - `.claude-plugin/marketplace.json`
  - `server.json` (`version` and `packages[0].version`)
- `test_set_version.py`, `test_plugin_manifests.py` and `test_server_json.py` fail when any copy drifts.
- Ask the user before you bump the version. After the bump, add a CHANGELOG entry under the new version.

## Releases

- Releases are manual, from the command line.
- Make sure you are on `main` with the version already bumped. Then run `gh release create vX.Y.Z --generate-notes`. This triggers the PyPI upload. The flag generates notes from the merged PRs since the last release.
- The `python-publish.yml` workflow uploads to PyPI when a GitHub Release is created.
- It authenticates through Trusted Publishing (OIDC, GitHub environment `pypi`). No PyPI token is stored in the repository secrets. Every upload carries provenance attestations.
- `gh workflow run python-publish.yml` re-runs the upload for the current version. Files already on PyPI are skipped.
- Do not use automated release workflows with `GITHUB_TOKEN`. GitHub blocks workflow-created events from triggering other workflows, so the PyPI publish step would never fire.

After the PyPI upload, the `mcp-registry` job lists the release in the official [MCP Registry](https://registry.modelcontextprotocol.io) as `io.github.Tehnolabs/pixelforge-mcp`:

- It downloads `mcp-publisher` at the pinned `MCP_PUBLISHER_VERSION` and verifies its Sigstore bundle with cosign.
- It logs in with GitHub OIDC. The namespace is `io.github.Tehnolabs/*`, and publishing needs the org Owner role.
- It publishes `server.json`. It retries for about two and a half minutes while the new version appears in the PyPI JSON API.
- The registry accepts the package only when the PyPI description of that exact version contains the `<!-- mcp-name: io.github.Tehnolabs/pixelforge-mcp -->` line from `README.md`. Keep the marker and the `server.json` `name` identical, capital `T` included.
- The job fails when the release tag differs from the `server.json` version.
- A version that the registry already lists is skipped, so a `workflow_dispatch` re-run succeeds.
- A failed registry job does not undo the PyPI upload. Fix the cause and re-run the workflow.
- The CI `registry` job runs `mcp-publisher validate` on every pull request. Bump `MCP_PUBLISHER_VERSION` in both workflows together.

## Plugin bundle

- `plugins/pixelforge/` is one plugin that Claude Code, Codex and Cursor read.
- Shared files are `skills/<name>/SKILL.md`. They follow the Agent Skills standard:
  - Frontmatter has `name`, `description` and optional `allowed-tools` only.
  - `name` equals the directory name.
  - A skill stays under 200 lines. Long tables go in `references/`.
- Each client has its own files:
  - Claude Code: `.claude-plugin/plugin.json` and `mcp/claude.json`. Credentials and the `PIXELFORGE_OUTPUT_DIR` and `PIXELFORGE_ALLOWED_INPUT_DIRS` settings go through `userConfig` and `${user_config.*}`.
  - Codex: `.codex-plugin/plugin.json` and `mcp/codex.json`. The same variables go through the `env_vars` passthrough list.
  - Cursor: `.cursor-plugin/plugin.json` and `mcp/cursor.json`. The same variables go through plugin `variables` and `${VAR}`.
- Never add a root `plugin.json`, `.mcp.json` or `mcp.json` to the plugin directory. Codex and Cursor would read them with different semantics.
- Marketplace files live at the repository root: `.claude-plugin/marketplace.json`, `.agents/plugins/marketplace.json` and `.cursor-plugin/marketplace.json`.
- The server starts as `uvx pixelforge-mcp@latest`.
- Routing rules shared with every client, plugin or not, live in `src/pixelforge_mcp/instructions.py`. They stay under 4,096 characters, and tests check this.
- Before you open a PR, run `claude plugin validate --strict ./plugins/pixelforge && claude plugin validate .` and `pytest tests/unit/test_plugin_manifests.py -q`.
- The design record is `docs/adr/004-agent-plugins-and-skills.md`.
