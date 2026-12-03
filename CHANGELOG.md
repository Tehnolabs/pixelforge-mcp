# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.12.0] - 2026-12-03

### Added

- Every tool advertises a typed `outputSchema` built from its pydantic result model (`src/pixelforge_mcp/results.py`), with nested models inlined, and every success returns structured content that matches it; validating clients such as the Python MCP SDK check each result against the schema. Image tools share one result model (`images[]` with `path`, `size_bytes` and `mime_type`), video tools another, and each analysis, utility and history tool has its own. Lists that come from model-generated JSON (OCR `blocks`, `detections`, decision `answers`) declare the fields the skills read and allow any other key
- Additive result keys: `message` on every success (analysis, utility and history tools had none); `images[]` on `transform_image`, `upscale_image` and `advanced_edit`; `success` and `message` on `get_server_info`; `estimates[]` on a single-model `estimate_cost`; the history entry under `entry` on `get_generation_details`
- All 22 tools declare MCP tool annotations from five shared presets. Local reads (`estimate_cost`, `list_templates`, `apply_template`, `list_history`, `get_generation_details`, `list_available_models`, `get_server_info`) are read-only and closed-world; remote reads (`analyze_image`, `extract_text`, `detect_objects`, `compare_images`, `evaluate_image`, `optimize_prompt`) are read-only and open-world; `batch_generate` is a non-destructive open-world write; `generate_image`, `edit_image`, `remove_background`, `upscale_image`, `advanced_edit`, `generate_video` and `edit_video` are destructive open-world writes, and `transform_image` a destructive local write, because `output_filename` can replace an existing file. Hosts can skip confirmation for read-only tools and run them in parallel. Tool parameters and results are unchanged
- Tools carry FastMCP tags in `_meta.fastmcp.tags`: `billed` on every tool that calls Google, plus one group tag (`generation`, `video`, `analysis`, `utility` or `history`), so an embedding server can hide billed tools with `mcp.disable(tags={"billed"})`
- Long-running tools send MCP progress notifications when the client passes a `progressToken`: `batch_generate` and multi-image `generate_image` report one step per finished image (failed ones included) out of the total; single-image `generate_image`, `edit_image`, `remove_background`, `upscale_image` and `advanced_edit` report a start and an end step; `generate_video` and `edit_video` send elapsed seconds every 10 seconds while the request is pending. Nothing is sent without a `progressToken`, no notification follows the result, and tool results are unchanged. Protocol tests cover the notifications and guard that a client timeout cancels every in-flight `batch_generate` request, logs nothing to history for the unfinished images, and keeps history for images that finished before it
- Every tool's `inputSchema` advertises its allowed values and limits, built from the lists and constants in `validation.py`. Closed sets carry an `enum` (aspect ratios, `output_format`, `image_size`, `quality`, `person_generation`, `thinking_level`, `grounding`, `safety_setting`, transform `operation`, `direction` and `position`, `upscale_factor`, `edit_mode`, `style`, cost `operation`, and the video `aspect_ratio`, `resolution` and `task`); numbers, lists and the `evaluate_image` questions map carry `minimum`/`maximum`, `minItems`/`maxItems` or `minProperties`/`maxProperties`. `model` stays a free-form string with the known IDs under `examples`. Optional parameters still accept `null`, and the letter-case variants the tools normalised before (`"PNG"`, `"1k"`, `"X2"`) still work. Every parameter has a description, including `transform_image` `x`, `y`, `width` and `height`. Tool output is unchanged
- Server-configured file access. `PIXELFORGE_OUTPUT_DIR` sets the output directory and `PIXELFORGE_CONFIG` the YAML config path (default `config/config.yaml`). `PIXELFORGE_ALLOWED_INPUT_DIRS` (`os.pathsep`-separated, or `storage.allowed_input_dirs` in YAML) is an optional allowlist for every input image and video, off by default; when it is set the output directory stays readable, so a result can be edited or analyzed in the next call; paths are resolved with symlinks followed, so a link pointing outside the list is refused. Empty values and unexpanded `${...}` placeholders are ignored. The plugin passes `PIXELFORGE_OUTPUT_DIR` and `PIXELFORGE_ALLOWED_INPUT_DIRS` through in Claude Code (`userConfig` "Output directory" and "Allowed input folders"), Codex (`env_vars`) and Cursor (`variables`). `get_server_info` also reports `storage.allowed_input_dirs`
- Time limits on every tool that calls Google. Each request has a per-attempt HTTP timeout, 90 seconds by default (`PIXELFORGE_HTTP_TIMEOUT_SEC`) and 300 seconds for video (`PIXELFORGE_VIDEO_HTTP_TIMEOUT_SEC`), applied to `generate_content`, Decisions and Interactions calls; before, only video requests had one. The HTTP timeout limits each connect, write and read wait rather than the whole attempt. The 14 billed tools carry a FastMCP tool timeout derived from it, set above the usual worst case of the retry sequence and enforced as a hard upper bound: 600 seconds by default, 720 seconds for `generate_video` and `edit_video`. Local tools have none. A timed-out call returns an error result that says it timed out and that the request may still have been billed; before, a timeout produced an empty or generic message. `get_server_info` reports the limits under `timeouts`. See [Time limits](docs/configuration.md#time-limits)
- The plugin raises the host tool timeouts above the server's: `tool_timeout_sec: 960` in the Codex config (Codex defaults to 300 seconds, about one video attempt) and `timeout: 960000` (milliseconds) in the Claude Code config
- `overwrite` parameter (default `false`) on the 8 tools that take `output_filename`: `generate_image`, `edit_image`, `remove_background`, `transform_image`, `upscale_image`, `advanced_edit`, `generate_video` and `edit_video`

- Billed-call limits, as the MCP specification asks of servers. The 14 tools that call Google pass through an `on_call_tool` guard with two limits: at most `PIXELFORGE_MAX_CONCURRENT_BILLED_CALLS` (default 4) billed calls run at once, a call waiting up to 30 seconds for a slot; and at most `PIXELFORGE_MAX_BILLED_UNITS_PER_MINUTE` (default 60) billed units are admitted in any 60 seconds. A unit is one image (`generate_image` counts `number_of_images`, `batch_generate` its prompts), one analysis, evaluation or prompt call, or one second of video (`generate_video` `duration_seconds`; `edit_video` `duration_seconds`, or 10 when not given). Units are charged at admission, so a call that later fails still counts. A refused call makes no request to Google and returns an error result (`isError: true`) with `{"success": false, "message": ..., "retry_after_seconds": n}` (`retry_after_seconds` is null when the call alone exceeds the budget, and every tool's outputSchema declares the key); local tools and `tools/list` are never limited. `0` turns a limit off; YAML takes `limits.max_concurrent_billed_calls` and `limits.max_billed_units_per_minute`; `get_server_info` reports them under `limits`; the Codex plugin forwards both variables. See [Billed-call limits](docs/configuration.md#billed-call-limits)
- Official MCP Registry listing as `io.github.Tehnolabs/pixelforge-mcp`. `server.json` (schema `2025-12-11`) describes the PyPI package (`uvx`, stdio, credential and file-access environment variables), and `README.md` carries the `<!-- mcp-name: io.github.Tehnolabs/pixelforge-mcp -->` marker the registry checks in the PyPI description. A new `mcp-registry` job in `python-publish.yml` publishes after the PyPI upload with a pinned, cosign-verified `mcp-publisher` (v1.8.1) and GitHub OIDC, retries while PyPI catches up, fails when the release tag differs from the `server.json` version, and skips a version the registry already lists, so a `workflow_dispatch` re-run succeeds. A new CI `registry` job runs `mcp-publisher validate` on every pull request. The first listing is the next approved release, the first whose README carries the marker
- `tools/list` and `server/discover` carry an SEP-2549 cache hint on the 2026-07-28 protocol: `ttlMs` 3600000 and `cacheScope` `private` (`FastMCP(..., cache_ttl=3600, cache_scope="private")`). The tool list and instructions never change while the server runs, so a client that turns on response caching may reuse them for up to an hour instead of treating them as stale at once. The empty `prompts/list` and `resources/list` results get the same hint. Connections on 2025-11-25 are unchanged. See [Response caching](docs/configuration.md#response-caching)
- Optional `resource_link` content blocks for saved files. With `PIXELFORGE_RESOURCE_LINKS=1` (off by default), `generate_image`, `edit_image`, `remove_background`, `transform_image`, `upscale_image`, `advanced_edit`, `batch_generate`, `generate_video` and `edit_video` add one `resource_link` per saved image or video (absolute `file://` URI, file name, MIME type, size in bytes) after the unchanged JSON text block. structuredContent and every advertised outputSchema stay the same with the flag on or off; failed calls, tools that save no files and videos stored only at a `gs://` URI get no links. The server lists no MCP resources, so the links help only hosts that open local files themselves; check your host before turning the flag on. See [Resource links](docs/configuration.md#resource-links)
- `scripts/set_version.py` also sets `server.json` `version` and `packages[0].version`; JSON key paths accept list indexes
- `generation_id` on every result of the nine tools that write files (`generate_image`, `edit_image`, `remove_background`, `transform_image`, `upscale_image`, `advanced_edit`, `batch_generate`, `generate_video`, `edit_video`), on success and on failure, in structured content and the JSON text block; pass it to `get_generation_details` instead of browsing `list_history`. `batch_generate` puts one on each `results[]` item and a top-level one only when it stopped before any prompt ran. Arguments FastMCP rejects before the tool runs, and crashes masked as `Error calling tool '<name>'`, are logged but return no ID. The three result models declare the field, so their outputSchemas gain it. IDs are now full 32-character uuid4 hex strings (8 characters before); older entries keep their short IDs. See [Generation history](docs/configuration.md#generation-history)

### Changed

- Docs are client-neutral: setup sections are alphabetical, Codex has its own setup steps, and general text no longer assumes one client. Prose no longer carries tool, template or test counts or release versions. Listings and the PyPI description now cover images and video
- Logging is configured when the server starts instead of when `pixelforge_mcp.server` is imported: `main()` adds one stderr handler at `server.log_level`, so code that imports or embeds the server no longer gets a root handler and an INFO level it did not ask for. `generate_image`, `generate_video` and `optimize_prompt` log their prompt only at DEBUG; INFO lines name the tool and its model and size settings. Unless the level is DEBUG, the `httpx` and `httpx2` loggers are held at WARNING, so the request URL of every Google call (which on Vertex AI names the project and location) no longer reaches stderr. `server.log_level` is now accepted in any letter case. The server still sends no MCP log notifications, which the 2026-07-28 specification deprecates. See [Logging](docs/configuration.md#optional-yaml-configuration-file)
- Tools carry one 32x32 PNG icon (`TOOL_ICONS`, about 2 KB as a `data:` URI) instead of the full server icon set. The two PNGs and the SVG (about 27 KB) were repeated on all 22 tools and made up 589 KB of a 675 KB `tools/list` response, which clients fetch on every session; the response is now about 132 KB. `serverInfo.icons` is unchanged (PNG 64x64, PNG 128x128, SVG), and the SVG stays on the server only. Protocol tests in both eras decode each PNG data URI and check it against its declared `sizes`, and keep `tools/list` under a 200 KB budget
- **Behavior change:** `generate_video` and `edit_video` try a request at most twice instead of five times. Each video attempt can run for minutes and may be billed, so a stuck video call could run for about 25 minutes before giving up. With two attempts the video tool timeout defaults to 12 minutes
- `config/config.example.yaml` no longer lists the unused `server.timeout` key
- **Deprecated, kept for one minor release:** `output_path` on `transform_image`, `upscale_image` and `advanced_edit` (read `images[0].path`, which every image tool returns), the top-level `size_bytes` of `transform_image` (read `images[0].size_bytes`), and the history keys `get_generation_details` copies to the top level (read `entry`). `get_generation_details` no longer lets the entry's own `success` replace the tool's: the top-level `success` is always the tool's, and the entry's is under `entry.success`. The pixelforge-characters skill now reads `images[0].path` from every image tool
- **Behavior change:** an output file the API client reported as saved but that is missing on disk is no longer dropped from the result silently. `edit_image`, `remove_background`, `transform_image`, `upscale_image`, `advanced_edit`, `generate_video` and `edit_video` return an error result `Output file missing after a successful call: <path>` and write no history entry (a video that also went to `video_uri` keeps a warning instead and is logged without the missing path); `generate_image` counts the image as failed (`errors`, and `partial_failure` when others were saved) and logs only the saved files; a `batch_generate` item fails with that message and is not logged to history
- Results keep the keys each tool sent before, including the ones it sent as `null` (such as `list_templates` `filter` or `get_server_info` `backend.project_id`); new optional keys are left out when they have no value. `batch_generate` items now always carry both `output_path` and `error`. `extract_text` and `detect_objects` turn a bare string in the model's JSON list into `{"text": ...}` or `{"label": ...}`, and `detect_objects` `count` is the number of detections returned
- **Behavior change:** an `output_filename` that already exists in the output directory is no longer silently replaced. The call fails with `<name> already exists in <dir>. Pass overwrite=true to replace it, or choose another output_filename.` before any request to Google (and, for `transform_image`, before any image work); pass `overwrite=true` to replace the file. `generate_image` with several images checks every numbered name first, so one taken name fails the whole call with no API request. A symlink inside the output directory that points elsewhere is refused even with `overwrite=true`
- **Behavior change:** input images are checked by content, not only by extension: the file must be a PNG, JPEG or WEBP image (Pillow header check; a GIF, an empty file or text renamed `.png` is refused; a camera JPEG that Pillow reports as MPO is accepted) of at most 70 MB, which admits the server's own 4K PNG output. Local videos (`video_path`, `reference_video`) must be at most 70 MB: they are sent base64-encoded, which adds a third, and Gemini caps a request at 100 MB. `evaluate_image`, `generate_video` and `edit_video`, which send their files inline, also refuse inputs whose combined encoded size exceeds 100 MB, before any billed call. Missing files, symlink loops and unreadable images are reported as `Invalid input` errors
- The output directory is always an absolute path: a relative `storage.output_dir` or `PIXELFORGE_OUTPUT_DIR` is resolved once at startup, so `get_server_info` reports the same absolute `storage.output_directory` whatever the working directory later is. The default directory is still created on first write, not at startup. Local video paths are now returned absolute too, so `source_video`, `video_path` and history entries no longer carry relative paths
- Stricter input checks that come with the advertised schemas. These values used to be accepted and are now rejected: `list_history` `limit` outside 1-100 or a negative `offset` (they were passed straight into a slice); a `transform_image` watermark `position` outside `top-left`, `top-right`, `bottom-left`, `bottom-right` and `center` (it fell back to bottom-right), an `opacity` outside 0-1 (documented but never enforced), a negative `radius` or `factor`, and a `flip` `direction` other than `horizontal` or `vertical` (now matched in any letter case; other operations still ignore `direction`); and a `generate_image` `safety_setting` other than `preset:strict`, `preset:relaxed` or `preset:none` (an unknown value silently sent no safety settings); and a `batch_generate` `aspect_ratio` or `output_format` outside its list (both reached the API before). Out-of-range `list_history` page values are rejected by the MCP framework before the tool runs, as a plain-text error result. Every other advertised limit is checked by the tool itself, so a value it already rejected keeps the same `Invalid input` message and payload
- Tool failures are MCP error results: every failure path in all 22 tools returns `isError: true`, with the unchanged `{"success": false, "message": ...}` payload in both structured content and the text block (extra fields such as `errors`, `results` and `available_templates` are kept). Partial successes stay ordinary results: `generate_image` with `partial_failure`, and `batch_generate` when at least one image succeeds. A `batch_generate` run where every image fails is now an error result whose message includes the first error
- Tool input validation failures read `Invalid input: <field>: <reason>`, without pydantic's documentation URL or its `Value error, ` prefix. Wrong-type and missing arguments are still rejected by the MCP framework before the tool runs, as plain-text error results without the payload
- `list_history`, `get_generation_details`, `batch_generate` and `get_server_info` now catch their own errors, so missing credentials and unreadable history or config files come back as error results with their message. The server runs with `mask_error_details=True`: an exception that still escapes a tool reaches the client as `Error calling tool '<name>'`, with details only in the stderr log
- `batch_generate` validates its whole input with `BatchGenerateInput`, the `generate_image` rules, before the API client is created: blank or over-2000-character prompts (the message names `prompts[<i>]`), unknown aspect ratios, formats and quality presets, and `quality` together with `model` are rejected as `Invalid input` error results. Prompts are stripped, and `quality` still works in any letter case. Callers that passed `quality` and `model` together get an error instead of `quality` silently winning. Valid batches return the same response
- Each image `batch_generate` saves is logged to history under `batch_generate`, so `list_history` and `get_generation_details` show it
- `Invalid input` messages name a list item by position, as in `prompts[1]`
- Tools no longer advertise the generic `{"type": "object", "additionalProperties": true}` output schema, which carried no field information

- Startup no longer prints the FastMCP banner or runs FastMCP's update check: `main()` calls `mcp.run(show_banner=False)`, so a launch makes no request to pypi.org and no longer suggests `pip install --upgrade fastmcp`. The `Starting pixelforge-mcp v<version>` log line on stderr stays
- The version is set once, as `VERSION` in `src/pixelforge_mcp/config.py`. serverInfo, `get_server_info` and the startup log all report it. A `server.version` key in a config file is ignored with a warning, `Config.save` no longer writes it, and `config/config.example.yaml` and `docs/configuration.md` no longer carry a version line. `scripts/set_version.py` rewrites the constant
- Declare `mcp>=2.3.0,<3.0.0` as a direct dependency (`icons.py` imports `mcp.types`) and raise the pydantic floor to `pydantic>=2.12.5,<3.0.0`, the minimum that fastmcp 4.2.6, mcp 2.3.0 and google-genai 3.6.1 require
- pytest turns `FastMCPDeprecationWarning` into an error, and the CI unit test jobs run with `FASTMCP_MCP_CAMELCASE_COMPAT=false`
- New `lower-bounds` CI job installs the declared minimum versions from `ci/constraints-min.txt` on Python 3.11 and runs the unit tests
- Protocol tests in `tests/unit/test_protocol.py` go through `fastmcp.Client` on both protocol eras (2026-07-28 and legacy 2025-11-25): negotiated version, serverInfo name and version, all 22 tools with object input schemas, and `isError` for wrong-type and missing arguments. A stdio smoke test starts the real server with no credentials, lists the tools and calls `estimate_cost`, and fails on stray stdout output, a leftover server process, or files written to its working directory. Both run in the existing CI unit test step
- Blocking work no longer runs on the server's event loop. Image encoding and decoding, `transform_image` operations, whole-file reads and base64 encoding of input images and videos, decoding and writing returned videos, and history reads and writes run in worker threads, so other calls, progress notifications and cancellation keep working while a tool saves a 4K image or encodes a video, and parallel generations (`batch_generate`, multi-image `generate_image`) overlap their save work. The google-genai SDK still base64-encodes the request payload on the event loop while it builds each request, which the server cannot move. `GenerationHistory` serialises concurrent writers with a lock. A protocol test holds two `generate_image` saves in worker threads at the same time and checks that `list_templates` answers meanwhile
- Input images reach Google as their original bytes with the MIME type of the format Pillow detects, instead of a PNG re-encode of every input; `evaluate_image`, `generate_video` and `edit_video` also take the MIME type from the detected format rather than the file suffix, so a JPEG named `.png` is sent as `image/jpeg`. Requests with JPEG inputs get smaller
- Saved images and videos are written to a temporary file in the output directory and renamed into place, so a call that fails, is cancelled or times out mid-write never leaves a partial file under the output name. Saved files keep the permissions a plain write gives them (the replaced file's mode, otherwise the umask default), and the temporary name has a fixed length, so a long `output_filename` still saves

### Fixed

- The google-genai clients and their HTTP connection pools are closed when the server shuts down. A FastMCP lifespan closes the cached API client on teardown (async and sync clients, for both the image and the video client; nothing happens when no tool created one) and clears it, so a later session in the same process builds a new client instead of reusing a closed one. The client is still created on the first tool call that needs it, so startup and `get_server_info` need no credentials
- `generate_image` encodes each saved image once, with its metadata, instead of saving it and then re-opening and re-saving it to add metadata. The second save dropped JPEG output from quality 95 to the libjpeg default; JPEG files now keep quality 95 (and are larger). PNG keeps its `pixelforge:*` text chunks and JPEG/WEBP their EXIF ImageDescription (prompt) and Software (model) tags. Saving a palette or other non-RGB image as JPEG converts it to RGB instead of failing
- Tool descriptions, parameter text and instructions match what the tools do. `remove_background` no longer promises transparency anywhere: its description says the subject ends up on flat white with no alpha channel, `output_format` says every output is opaque, and the fixed prompt asks only for "the main subject, unchanged, on a plain pure-white background" (it used to ask for "transparent or pure white", which could produce a painted checkerboard). `estimate_cost` describes all five operations (`generate`, `edit`, `analyze`, `evaluate`, `video`) and says `number_of_images` counts images, calls or clips, with video priced per default 5 s 720p clip. The instructions call `list_available_models` "current" rather than "live", since it returns a fixed table, and their docstring and ADR-004 say they arrive in the `server/discover` result (2026-07-28) or the `initialize` result (earlier revisions)
- `get_server_info` lists `batch_generate` under `generation` instead of `history`, puts `generate_video` and `edit_video` under `video`, and describes what the history logs instead of an "append-only log of all operations". The listing and every tool's tags come from one table, `TOOL_CATALOG` in `src/pixelforge_mcp/catalog.py` (group, billed, writes history); tests fail when a registered tool is missing from it, when its history flag differs from its file flag, or when `get_server_info` lists a tool twice
- The generation history is reliable and complete. Saves go through a temporary file, `fsync` and a rename, so a crash mid-write no longer leaves a truncated `.pixelforge_history.json`; a file that is not a JSON list is renamed to `.pixelforge_history.json.corrupt-<UTC time>` and kept instead of being silently replaced, and a list with items that are not objects is renamed the same way and its entries are kept, and a file that cannot be read for another reason (or a corrupt file that cannot be renamed) is never saved over: new entries stay in memory until it can be read again. Every call of the nine tools that write files is logged, failures included (`success: false` with the `error`: failed API calls, missing output files, invalid input, taken output names, billed-call refusals, tool timeouts); before, only successes were logged and `upscale_image`, `advanced_edit` and `batch_generate` were never logged at all (`batch_generate` logs one entry per prompt). Entries record the call's non-null arguments and, for a video stored only in Cloud Storage, its `video_uri`. Timestamps are UTC with a `+00:00` offset (they were naive local time). The file is re-read when it changes and each save merges it with the server's own new entries, so servers sharing an output directory no longer overwrite each other's history wholesale; the history follows a change of `storage.output_dir`. `get_server_info`, the README and the `get_generation_details` description state what is logged and that entries stay until the file is deleted

## [0.11.1] - 2026-11-29

### Fixed

- Remove deprecated `response_modalities=["VIDEO"]` from `generate_video` and `edit_video` Interactions API requests so `response_format={"type": "video", ...}` executes cleanly against live `gemini-omni-1.2-flash` endpoints
- Validate in `EditVideoInput` that `duration_seconds` is only passed when `task="extend"` (matching Google's Interactions API constraint for `edit` and `upscale` tasks)
- Set `version` on the `FastMCP` server instance so MCP `initialize` `serverInfo.version` reports the package release version rather than FastMCP's library version
- Skip live `integration` quota runs on Draft pull requests in `.github/workflows/ci.yml` and add live integration coverage for `gemini-4-neon`, `gemini-decision-1`, and `gemini-omni-1.2-flash`

## [0.11.0] - 2026-11-29

### Added

- `generate_video` and `edit_video` tools powered by `gemini-omni-1.2-flash` over the stateless Interactions API (`client.aio.interactions.create(..., store=False)`), supporting 3-15s MP4 + native stereo audio generation at `360p`/`720p`/`1080p`/`4K`, `16:9` and `9:16` aspect ratios, `first_frame_image` / `last_frame_image` interpolation, up to 6 `reference_images`, video editing, 3-10s clip extension up to 30s, upscaling, and optional Vertex AI `gcs_uri` delivery
- Explicit migration errors for retired Veo (`veo-3.1-*`, `veo-3.0-*`, `veo-2.0-*`) and `gemini-omni-flash-preview` model IDs, plus warning-backed alias mapping for `gemini-omni-1.1-flash`
- `operation="video"` support in `estimate_cost`, `video_models` metadata in `list_available_models`, and architecture decision record `docs/adr/005-gemini-4-omni-and-decisions.md`

## [0.10.0] - 2026-11-29

### Added

- `evaluate_image` tool powered by `gemini-decision-1` (`client.aio.decisions.create` on Gemini Developer API `v1beta`), evaluating 1-100 batched `noul` (yes/no), `choice` (A/B/N), and `score` (ordered rubric) questions across 1-10 shared images with calibrated `confidence` and `probabilities` ($0.10 / 1M input tokens, zero output tokens)
- Clear Vertex AI guard on `evaluate_image` directing Vertex-only callers to `analyze_image` / `compare_images` with `model="gemini-4-hydrogen"` until Vertex AI serves `gemini-decision-1`
- `operation="evaluate"` support in `estimate_cost` and `decision_models` metadata in `list_available_models`

## [0.9.1] - 2026-11-29

### Added

- Native `thinking_level` (`minimal`, `medium`, `high`, mutually exclusive with `thinking_budget`) on `generate_image`, `edit_image`, and `advanced_edit` for `gemini-nano-banana-2.1` and `gemini-3.1-flash-image`
- Search grounding (`grounding="web"` and `grounding="web_and_image"` via `types.SearchTypes`) on `generate_image` and `edit_image`, returning extracted `grounding_sources` citations
- Video-to-image reference support (`reference_video` accepting a local `.mp4`/`.mov`/`.webm` file or YouTube `https://` URL) on `generate_image` and `edit_image`
- Lifecycle metadata updates: `gemini-3.1-flash-image` marked deprecated (`replacement="gemini-nano-banana-2.1"`, retaining `0.5K` support), `shutdown_date="2027-03-15"` added to `gemini-2.5-flash-image`, and `gemini-2.5-flash-image-preview` + `gemini-2.0-flash-preview-image-generation` added to `RETIRED_MODELS`

## [0.9.0] - 2026-11-29

### Added

- Gemini 4 multimodal analysis and prompt optimization support across `analyze_image`, `extract_text`, `detect_objects`, `compare_images`, `optimize_prompt`, `estimate_cost`, and `list_available_models`: `gemini-4-hydrogen`, `gemini-4-neon`, `gemini-4-argon`, `gemini-4-carbon`, and `gemini-3.6-flash` (keeping `gemini-3.5-flash-lite` as the low-cost default)
- `thinking_level` parameter (`minimal`, `low`, `medium`, `high`, `xhigh`) on all analysis tools and `optimize_prompt`, validated against each model's supported thinking levels (`types.ThinkingConfig(thinking_level=...)`)
- Pre-API input validation rejecting image-only model IDs on analysis tools, plus automatic warning-backed alias mapping for deprecated Gemini 2.5/3/3.5/3.7 text model IDs (`gemini-3.1-pro-preview`, `gemini-3.7-flash`, `gemini-3.5-flash`, `gemini-3-flash-preview`, `gemini-2.5-pro`, `gemini-2.5-flash`, `gemini-2.5-flash-lite`)

## [0.8.2] - 2026-11-29

### Added

- PixelForge pixel-anvil and rising pixel sparks brand icon across the MCP server, all MCP tools, and the Claude Code, Codex, and Cursor plugin bundles
- MCP SEP-973 `icons` (`image/png` at `64x64` and `128x128` plus `image/svg+xml` as offline-safe `data:` URIs) and `website_url` on `FastMCP` and every `@mcp.tool()` registration
- `icon`, `documentationUrl`, and `supportUrl` directory metadata in `plugins/pixelforge/.claude-plugin/plugin.json`

## [0.8.1] - 2026-11-29

### Changed

- Minimum Python version raised from 3.10 (EOL) to 3.11 (`requires-python = ">=3.11"`, CI matrix `3.11`, `3.12`, `3.14`)
- Runtime dependency ranges updated: `google-genai>=3.6.1,<4.0.0`, `fastmcp>=4.2.6,<5.0.0`, `certifi>=2026.11.20`, `pillow>=12.0.0,<14.0.0`, `pydantic>=2.11.0,<3.0.0`, `pyyaml>=6.0.2,<7.0.0`
- Development toolchain floors updated: `pytest>=8.4.0,<10.0.0`, `pytest-asyncio>=1.0.0,<2.0.0`, `mypy>=2.0.0,<3.0.0`, `ruff>=0.15.0`, `black>=26.1.0`, `types-PyYAML>=6.0.12.20250915`
- GitHub Actions workflows updated to `actions/checkout@v7`, `actions/setup-python@v7`, `actions/setup-node@v7`, `actions/upload-artifact@v7`, `actions/download-artifact@v8`, and `actions/github-script@v9`
- `_call_text_model` no longer sends a hardcoded `temperature=0.7` parameter, avoiding deprecation warnings on Gemini 3.5+/3.8/4 text models
- `scripts/set_version.py` also keeps the example YAML snippet in `docs/configuration.md` synchronized
- Releases are uploaded to PyPI through Trusted Publishing (OIDC) instead of an API token, so every release carries PEP 740 provenance attestations ([#29](https://github.com/Tehnolabs/pixelforge-mcp/issues/29))
- `pyproject.toml` declares the license as a PEP 639 expression (`license = "AGPL-3.0-or-later"`, `license-files = ["LICENSE"]`), which clears the setuptools deprecation warnings printed on every build

## [0.8.0] - 2026-11-04

### Added

- Plugin bundle under `plugins/pixelforge` for Claude Code, Codex and Cursor: one shared `skills/` folder (Agent Skills standard) with seven skills (`pixelforge-setup`, `pixelforge-generate`, `pixelforge-edit`, `pixelforge-analyze`, `pixelforge-web-assets`, `pixelforge-diagrams`, `pixelforge-characters`), a manifest and MCP file per client, and marketplace files at the repository root (`claude plugin install pixelforge --marketplace Tehnolabs/pixelforge-mcp`, `codex plugin add pixelforge@pixelforge`, Cursor "From GitHub Repository")
- The plugin launches the server with `uvx pixelforge-mcp@latest`, so plugin users run the current release without a pinned version
- MCP server `instructions` (tool routing, size and ratio rules, cost and credential hints) sent to every client at session start
- `scripts/set_version.py` updates the version in the package, the config default, the example config and the plugin manifests together; unit tests fail when they drift
- CI job that validates the plugin with `claude plugin validate --strict` and Cursor's published schemas, and checks that plugin files never reach the PyPI sdist
- ADR-004 documenting the plugin layout and the per-client credential mechanisms

### Changed

- Empty or unexpanded environment placeholders (for example `${user_config.google_api_key}` from a plugin host) are treated as unset, so they no longer masquerade as an API key or a credentials path

## [0.7.0] - 2026-10-29

### Added

- Vertex AI backend for every tool: set `GOOGLE_CLOUD_PROJECT` with Application Default Credentials (`GOOGLE_APPLICATION_CREDENTIALS` for a service account); `GOOGLE_GENAI_USE_VERTEXAI=true` (or `GOOGLE_GENAI_USE_ENTERPRISE=true`) prefers it over an API key
- `model` override on `upscale_image` and `advanced_edit`
- Retry with exponential backoff on 408/429/5xx responses
- `backend` block in `get_server_info`
- ADR-003 documenting the Vertex AI backend and generative upscale
- Service account setup guide (gcloud steps and per-client configuration) in the README, `docs/configuration.md` and AGENTS.md

### Changed

- `upscale_image` and `advanced_edit` re-render with a Gemini image model (`gemini-nano-banana-2.1` by default) instead of the retired Imagen models; responses carry `model`, `method`, `image_size`, and `warnings`
- `upscale_image` outputs the smallest of 1K/2K/4K that covers the source times the factor, capped at 4K; `gemini-3.1-flash-lite-image` (1K only) is rejected
- `advanced_edit` passes an optional mask to the model as guidance; the edited region is not pixel-exact
- Vertex AI default location is `global`; `GOOGLE_CLOUD_LOCATION` overrides it
- `0.5K` is sent to the API as `512px`
- `generate_image` rejects image sizes the chosen model cannot output, including through quality presets (`quality="fast"` with 2K or 4K)
- `upscale_image` and `advanced_edit` use the nearest aspect ratio the model supports; models without panoramic output get a standard ratio and a warning
- API errors keep Google's text: 429 and 403 responses name the quota or permission problem, and a Vertex AI 404 at `global` points at the model ID rather than the location
- The Gemini API client is created with `vertexai=False`, so the SDK's `GOOGLE_GENAI_USE_VERTEXAI` / `GOOGLE_GENAI_USE_ENTERPRISE` switches cannot reroute an API key
- CI actions updated to v7; the integration job masks the project number and runs pytest with `--show-capture=no`
- The `vertex` extra is empty; no extra packages are needed for Vertex AI

### Fixed

- `upscale_image` and `advanced_edit` returned 404 because the Imagen models they relied on were retired by Google
- `TypeError` when a response has no parts, for example after an image safety stop; the error now names the finish reason
- Undecodable image bytes in a response are reported as such instead of surfacing a PIL error
- Vertex AI "Publisher model ... was not found" errors (either casing) now suggest `GOOGLE_CLOUD_LOCATION=global` for regional locations
- `/gemini-review` finished without posting a review: the workflow now passes the PR number, repository and context to the Gemini CLI with workflow expressions and uploads the CLI output as an artifact

## [0.6.0] - 2026-10-28

### Added

- Stable Gemini image models: `gemini-nano-banana-2.1` (new default), `gemini-3.1-flash-lite-image`, `gemini-3.1-flash-image`, `gemini-3-pro-image`
- `0.5K` image size (`gemini-3.1-flash-image` only)
- `model` override on `analyze_image`, `extract_text`, `detect_objects`, `compare_images`, and `optimize_prompt`
- Per-size pricing and a separate `analysis_models` list in `list_available_models`
- CI workflow running ruff, black, mypy, and pytest on Python 3.10, 3.12, and 3.14
- ADR-002 documenting the model migration

### Changed

- Quality presets: `fast` uses `gemini-3.1-flash-lite-image`, `balanced` uses `gemini-nano-banana-2.1` at 1K, `quality` uses `gemini-3-pro-image` at 2K
- Analysis tools default to `gemini-3.5-flash-lite`; `gemini-2.5-flash` is no longer available to new Gemini API users
- Retired preview IDs `gemini-3-pro-image-preview` and `gemini-3.1-flash-image-preview` are aliased to their stable replacements with a response warning
- `estimate_cost` without a model lists only models that price the requested operation
- `person_generation` is accepted but documented as not enforced by the Gemini API
- Dependency ranges: `google-genai>=1.62.0,<3.0.0`, `fastmcp>=3.1.0,<5.0.0`, new `certifi>=2026.10.19` floor (eMudhra/emSign CA incident)
- Tool count corrected to 19 in the documentation

### Removed

- Imagen 4 models (`imagen-4.0-generate-001`, `imagen-4.0-fast-generate-001`, `imagen-4.0-ultra-generate-001`), shut down by Google on 2026-08-17. Requests now return an error naming the replacement

### Fixed

- `advanced_edit` failed with a `ValidationError` whenever a mask was supplied, and sent empty reference images
- `upscale_image` sent an empty image to Vertex AI
- All 53 `mypy --strict` errors

## [0.5.4] - 2026-03-30

### Fixed

- Pyright type errors in Pydantic config models — `Field(default=...)` keyword form and lambda-wrapped `default_factory`

## [0.5.3] - 2026-03-30

### Changed

- `person_generation` on Gemini models is now warn-only: the chosen model is always preserved and the response carries a warning suggesting Imagen for strict API-level enforcement (reverts the auto-routing added in 0.5.1)

## [0.5.2] - 2026-03-30

### Fixed

- Convert `google-genai` `Image` objects to Pillow before saving in the Imagen code paths

## [0.5.1] - 2026-03-30

### Fixed

- `person_generation="block"` now maps to the correct SDK enum member `DONT_ALLOW`
- `person_generation` is no longer passed to Gemini `ImageConfig`, which raised `ValueError`

## [0.5.0] - 2026-03-22

### Added

- `transform_image` tool — crop, resize, rotate, flip, blur, sharpen, grayscale, watermark
- Prompt template library with `list_templates` and `apply_template` tools (24 templates)
- Optional Vertex AI tools: `upscale_image` (x2/x4) and `advanced_edit` (inpainting, outpainting, background swap, style transfer)
- Generation history with `list_history` and `get_generation_details` tools
- `batch_generate` tool — up to 10 prompts in parallel
- Quality presets (`fast`, `balanced`, `quality`) for `generate_image`
- Thinking mode (`thinking_budget`) and Google Search grounding on analysis tools
- Imagen 4 models: `imagen-4.0-generate-001`, `imagen-4.0-fast-generate-001`, `imagen-4.0-ultra-generate-001`
- EXIF metadata embedding (prompt, model, aspect ratio) in generated images
- Optional `model` override on all analysis methods in the API client

### Changed

- Migrated `edit`, `analyze`, and `remove_background` from `gemini-imagen` to the `google-genai` SDK; `gemini-imagen` dependency removed
- Upgraded to FastMCP 3.x
- Multi-image generation runs in parallel via `asyncio.gather`
- Server identifier renamed from `gemini-imagen-mcp` to `pixelforge-mcp`

### Fixed

- Path traversal in `edit_image` and `remove_background` output filenames
- Multi-image generation reported only the last result; per-image success is now tracked
- Thread-unsafe model mutation in `edit()`
- Safety blocks and rate-limit, permission, and invalid-argument errors are reported with specific messages
- API keys are never written to saved config files

## [0.3.0] - 2026-03-21

### Added

- `image_size` (1K/2K/4K), `number_of_images` (1-4), `output_format` (png/jpeg/webp), `person_generation`, and `reference_images` parameters for `generate_image`
- `model` and `output_format` parameters for `edit_image`
- New tools: `optimize_prompt`, `extract_text`, `detect_objects`, `remove_background`, `compare_images`, `estimate_cost`

### Fixed

- Safety settings are converted from preset strings to SDK objects
- RGBA-to-JPEG conversion composites onto a white background

## [0.2.0] - 2026-02-28

### Added

- New model `gemini-3.1-flash-image-preview` (Nano Banana 2) — Pro-level quality at Flash speed
- 4 panoramic aspect ratios: `1:4`, `4:1`, `1:8`, `8:1`
- Per-model temperature metadata in `list_available_models()` for AI client discoverability

### Changed

- Temperature range expanded from 0.0-1.0 to 0.0-2.0 to match API capabilities

## [0.1.5] - 2026-02-09

### Added

- Custom `prompt` parameter for `analyze_image` tool — directs analysis to focus on specific aspects (OCR, accessibility, colors, etc.)
- 8 new unit tests for prompt validation and custom prompt handling

## [0.1.4] - 2026-02-08

### Fixed

- Hero image broken on PyPI — use absolute GitHub URL instead of relative path

## [0.1.3] - 2026-02-08

### Added

- Hero image for README (AI-generated pixel forge anvil)
- Whitelisted docs/assets/ in .gitignore for repo images

## [0.1.2] - 2026-02-08

### Added

- MCP install instructions for Cursor, VS Code, Windsurf, and Kiro
- Updated troubleshooting sections with config paths for all 6 supported clients

## [0.1.1] - 2026-02-08

### Changed

- Rewrote README.md with PyPI installation, tool documentation, and badges
- Rewrote CLAUDE.md as a concise AI agent integration guide
- Rewrote docs/configuration.md with PyPI-first install and 3 configuration methods
- Added CONTRIBUTING.md with development setup, coding standards, and PR process
- Added CHANGELOG.md following Keep a Changelog format
- Fixed version references from 1.0.0 to 0.1.0

## [0.1.0] - 2026-02-08

### Added

- Image generation from text prompts via `generate_image` tool
- Image editing with text prompts via `edit_image` tool
- AI-powered image analysis via `analyze_image` tool
- Model listing with capabilities and selection guidance via `list_available_models` tool
- Server configuration and status via `get_server_info` tool
- Per-request model switching between gemini-2.5-flash-image and gemini-3-pro-image-preview
- 10 aspect ratio options (1:1, 16:9, 9:16, 2:3, 3:2, 3:4, 4:3, 4:5, 5:4, 21:9)
- Temperature control for creativity adjustment (0.0-2.0)
- Pydantic-based configuration with YAML file support
- Environment variable support (GOOGLE_API_KEY, GOOGLE_GENERATIVE_AI_API_KEY, GEMINI_API_KEY)
- 72 unit tests with full coverage
- PyPI package distribution via pipx

[Unreleased]: https://github.com/Tehnolabs/pixelforge-mcp/compare/v0.12.0...HEAD
[0.12.0]: https://github.com/Tehnolabs/pixelforge-mcp/compare/v0.11.1...v0.12.0
[0.11.1]: https://github.com/Tehnolabs/pixelforge-mcp/compare/v0.11.0...v0.11.1
[0.11.0]: https://github.com/Tehnolabs/pixelforge-mcp/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/Tehnolabs/pixelforge-mcp/compare/v0.9.1...v0.10.0
[0.9.1]: https://github.com/Tehnolabs/pixelforge-mcp/compare/v0.9.0...v0.9.1
[0.9.0]: https://github.com/Tehnolabs/pixelforge-mcp/compare/v0.8.2...v0.9.0
[0.8.2]: https://github.com/tehnolabs/pixelforge-mcp/compare/v0.8.1...v0.8.2
[0.8.1]: https://github.com/tehnolabs/pixelforge-mcp/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/tehnolabs/pixelforge-mcp/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/tehnolabs/pixelforge-mcp/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/tehnolabs/pixelforge-mcp/compare/v0.5.4...v0.6.0
[0.5.4]: https://github.com/tehnolabs/pixelforge-mcp/compare/v0.5.3...v0.5.4
[0.5.3]: https://github.com/tehnolabs/pixelforge-mcp/compare/v0.5.2...v0.5.3
[0.5.2]: https://github.com/tehnolabs/pixelforge-mcp/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/tehnolabs/pixelforge-mcp/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/tehnolabs/pixelforge-mcp/compare/v0.3.0...v0.5.0
[0.3.0]: https://github.com/tehnolabs/pixelforge-mcp/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/tehnolabs/pixelforge-mcp/compare/v0.1.5...v0.2.0
[0.1.5]: https://github.com/tehnolabs/pixelforge-mcp/compare/v0.1.4...v0.1.5
[0.1.4]: https://github.com/tehnolabs/pixelforge-mcp/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/tehnolabs/pixelforge-mcp/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/tehnolabs/pixelforge-mcp/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/tehnolabs/pixelforge-mcp/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/tehnolabs/pixelforge-mcp/releases/tag/v0.1.0
