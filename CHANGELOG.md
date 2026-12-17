# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.13.2] - 2026-12-17

This release fixes six bugs. `upscale_image` picks the right tier, and results report real transparency. A failed multi-file save leaves no files behind. `transform_image` opens 8K renders. The 2027 price change for two analysis models takes effect by date. The tool timeout wording is correct. The README is shorter, and a new development guide holds the rules for changing server code.

### Fixed

- Pick the `upscale_image` tier from the factor on `gemini-nano-banana-3`. A direct tier is a scale factor with an area cap, not a target edge (`2K` doubles, `4K` and `8K` quadruple, up to about 4.2, 16.8 and 67.1 megapixels), so `x2` on a 1344x756 image used to land in the `4K` tier and come back four times larger. The tool now takes the tier whose result is nearest the factor, never sends `1K`, and the cap warning gives real megapixel numbers.
- Report the transparency a file really has. `generate_image`, `edit_image`, `remove_background` and `upscale_image` no longer say `background: "transparent"` when the model returned an image without a transparent pixel: the result reports `opaque` with a warning (the call was billed). `generate_image` names the other files of a multi-image call that came back opaque, and `segment_objects` and `decompose_layers` name each opaque cutout or foreground layer.
- Leave no orphan files when a `decompose_layers` or `segment_objects` response has a bad image. Every image is decoded before the first file is written, so one truncated layer fails the call with `Image N of M from the model could not be decoded` and nothing on disk; a later write that fails removes the files the call already wrote, so the retry no longer hits "already exists". A layer in a mode PNG cannot hold (CMYK) is saved as RGB.
- Let `transform_image` open images up to 300 MB, so it can shrink an 8K render that the 70 MB limit on tools that send the image to Google refuses. Those tools now say so: `shrink it with transform_image first`.
- Switch the `gemini-3.6-flash` and `gemini-3.8-flash` prices on 2027-01-01. `estimate_cost` and the per-token rates in `list_available_models` double on that date (UTC) without a release; before it they keep $0.75/$3.75 and say when the rates rise.
- Correct the tool-timeout wording: the long image tools stop after 720 seconds, not 600, in the README and in the `get_server_info` field descriptions.

### Changed

- Shorten the README to a landing page. Errors and metadata details moved to `docs/configuration.md`.
- Slim `AGENTS.md` to commands, a project map and boundaries. The full rules for changing server code are in the new `docs/development.md`.

## [0.13.1] - 2026-12-17

This release fixes slow image renders that ran out of retries, an 8K upscale that failed on small sources, an SVG lost to an unreadable preview, a configured default model that validation ignored, and overlapping calls that wrote one output file.

### Fixed

- Run hard binary mask pixel checks (`validate_hard_mask_pair`) and multi-layer extra-path checks off the event loop in worker threads, wrapping `OSError` / decompression errors as `ValueError`.
- Keep `upscale_image` progress notifications strictly increasing instead of mixing `(0, 1)`/`(1, 1)` steps with elapsed-second heartbeats.
- Update `REVIEW.md` with Nano Banana 3 invariants.
- Give `edit_image` 4K/8K renders a tool timeout that covers their retries, and keep long image tools above the standard budget when `PIXELFORGE_HTTP_TIMEOUT_SEC` is raised.
- Save the `generate_svg` preview as a real PNG when the model returns another format.
- Cap `upscale_image` at 4K, with the usual warning, when the source is too small for 8K, instead of failing the call with "Direct 8K upsampling requires at least a 2K input" for an explicit `x4` on a 1920x1080 image.
- Give 4K generative `upscale_image` and soft-mask `advanced_edit` renders the 300 s x 2 budget, and add `advanced_edit` to the long image tools, so a slow render no longer runs 5 billed attempts at 90 s each. Error messages now count the attempts the render had.
- Keep the billed SVG when the `generate_svg` preview cannot be decoded: the call succeeds with a warning instead of failing. It fails only when neither an SVG nor a readable preview came back. A preview in a mode PNG cannot hold (a CMYK JPEG, say) is now saved as RGB instead of failing.
- Check `generate_image`, `edit_image` and `remove_background` against the configured `imagen.default_model` when the call names no model, so a config pinned to an older model rejects 8K, `custom_dimensions` and transparency up front instead of failing at Google. The example config and `docs/configuration.md` now show `gemini-nano-banana-3`.
- Stop overlapping calls from writing one output file: a path another running call holds is refused before any request to Google (`<name> is being written by another call...`), with or without `overwrite`, and a generated name that another call holds gets `_1`, `_2`, ... added.

## [0.13.0] - 2026-12-13

This release adds Gemini Nano Banana 3 as the default image model, unlocking native transparent PNGs, 8K and custom dimensions, direct upsampling, hard masks, layered SVGs, and multi-layer cutouts.

### Added

- `gemini-nano-banana-3` as the default image model and `quality="balanced"` preset (same 1K–4K rates as `gemini-nano-banana-2.1`, plus `8K` at $0.3402).
- Native transparent PNGs (`background="auto"|"opaque"|"transparent"`) on `generate_image`, `edit_image`, and `upscale_image` (`gemini-nano-banana-3`; incompatible with JPEG).
- `image_size="8K"` and exact `custom_dimensions` (such as `"1200x630"`, from `512x512` to `2048x2048`) on `generate_image`.
- `generate_svg` tool for editable layered SVGs with live text and layers plus a composite PNG preview, from a prompt or an existing image, with `.svg` history and `resource_link` support.
- `decompose_layers` tool to split an image into 3–6 aligned PNG layers (inpainted background plus transparent foregrounds) in one call.
- `segment_objects` tool to extract 1–6 named subjects onto transparent PNGs, with optional visual markup for crowded scenes.
- Native direct upsampling up to `8K` on `upscale_image` (`target_size` and `background` options; keeps the original aspect ratio and composition without a text prompt; `8K` requires at least a `2K` source).
- Hard binary PNG mask editing (`mask_mode="hard"`) on `advanced_edit`, preserving unmasked pixels up to 2K.
- Architecture decision record `docs/adr/006-nano-banana-3.md`.

### Changed

- **`remove_background` now returns a transparent PNG by default** on `gemini-nano-banana-3`. Pass `transparent=false` for a flat white background or JPEG output.
- Minimum `google-genai` version raised to `>=3.9.0,<4.0.0`.
- `gemini-4-argon` is deprecated and now routes to `gemini-4-carbon` with a warning; `list_available_models` notes the January 1, 2027 rate increase on `gemini-3.6-flash` and `gemini-3.8-flash`.
- Updated retired/deprecated image model replacements to `gemini-nano-banana-3`, along with server instructions and bundled skills.

### Fixed

- Omit `temperature` on `gemini-nano-banana-3`, which rejects sampling parameters with HTTP 400 (use `thinking_level` instead).
- Skip interim thought images and SVG parts when extracting raster outputs so thought frames never overwrite final images and SVGs are never passed to Pillow.

## [0.12.0] - 2026-12-03

This release brings PixelForge up to date with the 2026-07-28 MCP spec and makes it safer to leave running inside an agent loop.

### Added

- Failed tool calls come back as errors (`isError: true`). The `{"success": false, "message": ...}` payload is unchanged.
- Tool annotations tell clients which tools only read, which call Google, and which can replace a file. Hosts can then skip confirmation prompts for read-only tools. Tools that call Google are also tagged `billed`.
- Every parameter's allowed values, limits and description are listed in the tool's input schema, so agents guess less.
- Typed output schemas: each tool describes the shape of its result, and every successful result matches it.
- Progress notifications for long renders, batches and videos, sent when the client asks for them.
- Time limits on every call to Google. When a call times out, the error says the request may still have been billed. Change the limits with `PIXELFORGE_HTTP_TIMEOUT_SEC` and `PIXELFORGE_VIDEO_HTTP_TIMEOUT_SEC`.
- A spending guard on paid calls. By default, at most 4 run at once and 60 billed units are allowed per minute. Change these with `PIXELFORGE_MAX_CONCURRENT_BILLED_CALLS` and `PIXELFORGE_MAX_BILLED_UNITS_PER_MINUTE`; `0` turns a limit off.
- File access settings. `PIXELFORGE_OUTPUT_DIR` sets where files are saved, `PIXELFORGE_CONFIG` points at the config file, and `PIXELFORGE_ALLOWED_INPUT_DIRS` limits which folders inputs can come from.
- An `overwrite` parameter on every tool that takes `output_filename`.
- A `generation_id` on every result from a tool that saves files. Pass it to `get_generation_details`.
- Optional `resource_link` blocks for saved files. Turn them on with `PIXELFORGE_RESOURCE_LINKS=1`.
- A cache hint on the tool list, so clients may reuse it for up to an hour.
- A listing in the official MCP Registry as `io.github.Tehnolabs/pixelforge-mcp`.

### Changed

- **An existing file is no longer overwritten.** Pass `overwrite=true` to replace it. The check runs before anything is billed.
- **Inputs are checked by content.** Images must really be PNG, JPEG or WEBP, and images and videos are capped at 70 MB.
- **Video requests retry at most twice instead of five times.** A stuck video call now gives up after about 12 minutes instead of about 25.
- **A missing output file is reported as an error.** Before, it was silently left out of the result.
- Image encoding, transforms, file reads and history writes run in worker threads, so other calls keep responding.
- Each tool has a single small icon, which shrinks the tool list from about 675 KB to about 132 KB.
- Logging starts only when the server runs. Prompts are logged only at DEBUG level.
- The docs no longer assume one particular client, and they now cover video alongside images.
- Deprecated, and to be removed in the next minor release: `output_path` on `transform_image`, `upscale_image` and `advanced_edit` (use `images[0].path`), and the top-level history keys on `get_generation_details` (use `entry`).

### Fixed

- History writes are atomic. A corrupt history file is kept aside instead of replaced. Failed calls are logged, as are `upscale_image`, `advanced_edit` and `batch_generate`, which were never logged before.
- JPEG output keeps quality 95. Adding metadata used to save the image a second time at lower quality.
- `remove_background` no longer promises transparency. It returns the subject on a plain white background.
- `estimate_cost`, `get_server_info` and the server instructions describe the tools accurately.
- The Google client is closed cleanly when the server shuts down.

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

[Unreleased]: https://github.com/Tehnolabs/pixelforge-mcp/compare/v0.13.2...HEAD
[0.13.2]: https://github.com/Tehnolabs/pixelforge-mcp/compare/v0.13.1...v0.13.2
[0.13.1]: https://github.com/Tehnolabs/pixelforge-mcp/compare/v0.13.0...v0.13.1
[0.13.0]: https://github.com/Tehnolabs/pixelforge-mcp/compare/v0.12.0...v0.13.0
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
