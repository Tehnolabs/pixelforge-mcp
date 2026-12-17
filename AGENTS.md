# PixelForge MCP - Development Guide

MCP server for AI-powered image and video generation, editing, analysis, and transformation using Google's Gemini models. It works with any MCP client.

## Prerequisites

- Python 3.11+
- Google API key ([Get one here](https://aistudio.google.com/apikey)) or a Google Cloud project with Vertex AI
- pipx ([Installation guide](https://pipx.pypa.io/stable/installation/))

## Install

```bash
pipx install pixelforge-mcp
```

## Configure

PixelForge is a stdio MCP server, so any MCP client can run it with the `pixelforge-mcp` command. The examples below use a Gemini API key. To use a Google Cloud service account instead, replace `GOOGLE_API_KEY` with `GOOGLE_CLOUD_PROJECT` and `GOOGLE_APPLICATION_CREDENTIALS` as shown in [Service account instead of an API key](#service-account-instead-of-an-api-key).

### Claude Code

```bash
claude mcp add pixelforge --scope user \
  -e GOOGLE_API_KEY="your-api-key-here" \
  -- pixelforge-mcp
```

### Claude Desktop

Edit `~/Library/Application Support/Claude/claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "pixelforge": {
      "command": "pixelforge-mcp",
      "env": { "GOOGLE_API_KEY": "your-api-key-here" }
    }
  }
}
```

Quit and restart Claude Desktop for changes to take effect.

### Codex

```bash
codex mcp add pixelforge --env GOOGLE_API_KEY="your-api-key-here" -- pixelforge-mcp
```

### Cursor

Add to `.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "pixelforge": {
      "command": "pixelforge-mcp",
      "env": { "GOOGLE_API_KEY": "your-api-key-here" }
    }
  }
}
```

### Kiro

```bash
kiro-cli mcp add --name pixelforge --scope global --command pixelforge-mcp --env "GOOGLE_API_KEY=your-api-key-here"
```

### VS Code

```bash
code --add-mcp '{"name":"pixelforge","command":"pixelforge-mcp","env":{"GOOGLE_API_KEY":"your-api-key-here"}}'
```

### Windsurf

Add to `~/.codeium/windsurf/mcp_config.json`:

```json
{
  "mcpServers": {
    "pixelforge": {
      "command": "pixelforge-mcp",
      "env": { "GOOGLE_API_KEY": "your-api-key-here" }
    }
  }
}
```

## Authentication

### API key

Any of these environment variables will work:

| Variable | Notes |
|----------|-------|
| `GOOGLE_API_KEY` | Standard |
| `GOOGLE_GENERATIVE_AI_API_KEY` | Alternative |
| `GEMINI_API_KEY` | Alternative |

### Vertex AI backend

Every tool can run through Vertex AI instead of an API key. Credentials come from Application Default Credentials; no extra packages are needed (`pixelforge-mcp[vertex]` is kept for compatibility and installs nothing).

| Variable | Notes |
|----------|-------|
| `GOOGLE_CLOUD_PROJECT` | Project ID. Setting it enables the Vertex AI backend |
| `GOOGLE_APPLICATION_CREDENTIALS` | Service account key file. Not needed with another ADC source |
| `GOOGLE_CLOUD_LOCATION` | Default `global`. The current Gemini image and text models are served from the global endpoint |
| `GOOGLE_GENAI_USE_VERTEXAI` | `true` to prefer Vertex AI when an API key is also set (`GOOGLE_GENAI_USE_ENTERPRISE` is accepted as well) |

Selection: an API key selects the Gemini API; `GOOGLE_CLOUD_PROJECT` with no key selects Vertex AI; with both, the key wins unless `GOOGLE_GENAI_USE_VERTEXAI=true`. `get_server_info` reports the active backend under `backend.name`.

### Service account instead of an API key

One-time setup with the gcloud CLI, using your own project ID:

```bash
PROJECT_ID="YOUR_PROJECT_ID"
SA="pixelforge-sa@${PROJECT_ID}.iam.gserviceaccount.com"

# 1. Enable Vertex AI in the project
gcloud services enable aiplatform.googleapis.com --project="$PROJECT_ID"

# 2. Create the service account and grant it the Vertex AI User role
gcloud iam service-accounts create pixelforge-sa --project="$PROJECT_ID"
gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:$SA" --role="roles/aiplatform.user"

# 3. Create a key file outside any repository
mkdir -p ~/.config/pixelforge
gcloud iam service-accounts keys create ~/.config/pixelforge/service-account.json \
  --iam-account="$SA"
```

Then configure the client with `GOOGLE_CLOUD_PROJECT` and `GOOGLE_APPLICATION_CREDENTIALS` in place of `GOOGLE_API_KEY`. Claude Code:

```bash
claude mcp add pixelforge --scope user \
  -e GOOGLE_CLOUD_PROJECT="YOUR_PROJECT_ID" \
  -e GOOGLE_APPLICATION_CREDENTIALS="$HOME/.config/pixelforge/service-account.json" \
  -- pixelforge-mcp
```

Codex:

```bash
codex mcp add pixelforge \
  --env GOOGLE_CLOUD_PROJECT="YOUR_PROJECT_ID" \
  --env GOOGLE_APPLICATION_CREDENTIALS="$HOME/.config/pixelforge/service-account.json" \
  -- pixelforge-mcp
```

JSON-configured clients take the same two keys in `env`. Verify with `get_server_info` (`backend.name` is `vertex_ai`). An API key variable set anywhere in the environment takes precedence: unset it or set `GOOGLE_GENAI_USE_VERTEXAI=true`. Keep the key file out of version control. Commands for every client: [docs/configuration.md](docs/configuration.md#use-a-service-account-instead-of-an-api-key).

## File access

| Variable | Notes |
|----------|-------|
| `PIXELFORGE_OUTPUT_DIR` | Output directory. Default `generated_images` under the working directory, resolved to an absolute path at startup |
| `PIXELFORGE_ALLOWED_INPUT_DIRS` | Optional allowlist for input images and videos (`os.pathsep`-separated). The output directory is always readable. Off by default |
| `PIXELFORGE_CONFIG` | YAML config path. Default `config/config.yaml` |
| `PIXELFORGE_RESOURCE_LINKS` | `1` adds a `resource_link` (`file://` URI, name, MIME type, size) per saved image or video after the JSON text block. structuredContent and outputSchema do not change. Off by default |

An `output_filename` that already exists fails before any API call unless the call passes `overwrite=true`. Input images must be PNG, JPEG or WEBP by content (a camera JPEG that Pillow reports as MPO counts as JPEG) and at most 70 MB (`transform_image`, which never sends its input to Google, takes up to 300 MB so it can shrink an 8K render); videos at most 70 MB, which base64-encodes to about 93 MB inside Google's 100 MB request limit. `evaluate_image`, `generate_video` and `edit_video` send their files inline and also refuse a combined encoded size over 100 MB. The plugin passes the first two variables through in every host. Details: [docs/configuration.md](docs/configuration.md#file-access).

## Billed-call limits

| Variable | Notes |
|----------|-------|
| `PIXELFORGE_MAX_CONCURRENT_BILLED_CALLS` | Billed tool calls that run at once (default 4; a call waits up to 30 s for a slot). `0` turns the limit off |
| `PIXELFORGE_MAX_BILLED_UNITS_PER_MINUTE` | Billed units per 60 seconds (default 60): one image, one analysis/evaluation/prompt call, or one second of video. `0` turns the limit off |

Billed tools pass through both limits; local tools never do. A refused call makes no request to Google and returns `isError: true` with `{"success": false, "message": ..., "retry_after_seconds": n}`. YAML: `limits.max_concurrent_billed_calls`, `limits.max_billed_units_per_minute`. `get_server_info` reports them under `limits`. Details: [docs/configuration.md](docs/configuration.md#billed-call-limits).

## Available Tools

### Generation
| Tool | Description |
|------|-------------|
| `generate_image` | Generate images from text (model choice, quality presets, native RGBA transparency, 8K & custom WxH dimensions, parallel multi-image, thinking mode) |
| `edit_image` | Modify existing images with text prompts (supports alpha-preserving RGBA edits on Nano Banana 3) |
| `remove_background` | Remove image background (native RGBA transparency by default via `gemini-nano-banana-3`; `transparent=false` for flat white / JPEG) |
| `transform_image` | Crop, resize, rotate, flip, blur, sharpen, grayscale, watermark |
| `batch_generate` | Generate up to 10 images in parallel (validated by `BatchGenerateInput` before any call; each prompt logged to history with its own `generation_id`) |
| `upscale_image` | Direct upsampling to 2K/4K/8K on `gemini-nano-banana-3`, or generative re-render up to 4K on earlier models |
| `advanced_edit` | Inpainting, outpainting, background swap, style transfer, product shots (`mask_mode="hard"` binary PNG masks on Nano Banana 3, or `"soft"` semantic guidance) |
| `generate_svg` | Generate editable layered SVGs (T2SVG or I2SVG) + composite PNG preview via `gemini-nano-banana-3` |
| `decompose_layers` | Split an image into 3-6 registered full-canvas PNG layers (inpainted background + transparent RGBA foregrounds) via `gemini-nano-banana-3` |
| `segment_objects` | Extract 1-6 named objects onto transparent RGBA PNGs (optional visual markup image) via `gemini-nano-banana-3` |
| `generate_video` | Generate 3-15s MP4 video + stereo audio via `gemini-omni-1.2-flash` |
| `edit_video` | Edit, extend (3-10s up to 30s), or upscale video clips via `gemini-omni-1.2-flash` |

### Analysis
| Tool | Description |
|------|-------------|
| `analyze_image` | AI-powered image descriptions (with optional grounding and `model` override) |
| `extract_text` | OCR — extract text with confidence levels |
| `detect_objects` | Detect objects with bounding boxes |
| `compare_images` | Compare 2-10 images |
| `evaluate_image` | Calibrated `noul` / `choice` / `score` visual QA via `gemini-decision-1` (Gemini API `v1beta`) |

Analysis tools and `optimize_prompt` accept a `model` override and optional `thinking_level` (default `gemini-3.5-flash-lite`; or `gemini-4-hydrogen`, `gemini-4-neon`, `gemini-4-carbon`, `gemini-3.8-flash`, `gemini-3.6-flash`; `gemini-4-argon` is deprecated and aliases to `gemini-4-carbon`).

### Utility
| Tool | Description |
|------|-------------|
| `optimize_prompt` | Enhance prompts for better generation (selectable styles) |
| `estimate_cost` | Calculate costs per model for generate, edit, analyze, evaluate or video (video per default 5 s 720p clip) |
| `list_templates` | Browse curated prompt templates |
| `apply_template` | Fill template with subject for ready-to-use prompt |
| `list_available_models` | Model capabilities and selection guidance |
| `get_server_info` | Server configuration and status |

### History
| Tool | Description |
|------|-------------|
| `list_history` | Browse generation history, newest first (`limit` 1-100, `offset` 0+, `tool_filter`) |
| `get_generation_details` | Get one history entry by the `generation_id` a tool returned (unknown ID: error result) |

Every call of a tool that writes files is logged, success or failure, and returns `generation_id` (`batch_generate`: one per `results[]` item). Arguments FastMCP rejects before the tool runs and masked crashes are logged but return no ID. Entries stay in `<output_dir>/.pixelforge_history.json` until the file is deleted.

## Model Selection

### Image Models
- **Default (flagship):** `gemini-nano-banana-3` — 1K/2K/4K/8K + custom WxH (`512x512`–`2048x2048`), native RGBA alpha transparency, layer decomposition, object segmentation, direct upsampling (`2K`/`4K`/`8K`), hard binary PNG mask editing, layered SVGs, `web` + `web_and_image` grounding, `thinking_level` (`minimal`/`medium`/`high`), panoramic ratios, up to 14 image refs + `reference_video`, $0.0336/img at 1K, $0.3402 at 8K (see `docs/adr/006-nano-banana-3.md`)
- **Previous flagship:** `gemini-nano-banana-2.1` — 1K/2K/4K, `web` + `web_and_image` grounding, `thinking_level` (`minimal`/`medium`/`high`), panoramic ratios, up to 14 image references + `reference_video`, $0.0336/img at 1K
- **Fastest/cheapest:** `gemini-3.1-flash-lite-image` — 1K only, no panoramic, no grounding, supports `reference_video`, $0.0336/img
- **Max text fidelity:** `gemini-3-pro-image` — best text rendering, complex multi-turn edits, `web` grounding, $0.134/img at 1K/2K
- **Deprecated (0.5K tier):** `gemini-3.1-flash-image` — deprecated 2026-10-06 (replace with `gemini-nano-banana-3`), still active for `0.5K` ($0.045/img)
- **Deprecated:** `gemini-2.5-flash-image` — shutdown `2027-03-15`, use `gemini-3.1-flash-lite-image`

Panoramic ratios (1:4, 4:1, 1:8, 8:1) require `gemini-nano-banana-3`, `gemini-nano-banana-2.1`, or `gemini-3.1-flash-image`. `0.5K` is `gemini-3.1-flash-image` only and is sent to the API as `512px`; `8K` and `custom_dimensions` are `gemini-nano-banana-3` only; `gemini-3.1-flash-lite-image` is 1K only. `generate_image` rejects a size the chosen model cannot output.

`upscale_image` defaults to `gemini-nano-banana-3` with native direct upsampling (`task="UPSCALE"`, `2K`/`4K`/`8K`, image-only, exact aspect ratio preservation; `8K` requires >=2K input). A direct tier is a scale factor with an area cap, not a target edge (`DIRECT_UPSCALE_TIERS`: `2K` doubles up to ~4.2 MP, `4K` and `8K` quadruple up to ~16.8 and ~67.1 MP), so `_direct_upscale_target` picks the tier whose result is nearest `upscale_factor` and never `1K`. Earlier models (`gemini-nano-banana-2.1`, `gemini-3.1-flash-image`, `gemini-3-pro-image`) fall back to generative re-rendering capped at 4K; `gemini-3.1-flash-lite-image` is rejected. `advanced_edit` supports `mask_mode="hard"` binary PNG masks on `gemini-nano-banana-3` or `mask_mode="soft"` semantic guidance.

### Analysis Models
- **Default:** `gemini-3.5-flash-lite` — $0.30 in / $2.50 out per 1M tokens
- **Balanced 3.6:** `gemini-3.6-flash` — $0.75/$3.75 per 1M tokens through 2026-12-31 ($1.50/$7.50 starting 2027-01-01)
- **Strong 3.8 OCR/detection:** `gemini-3.8-flash` — $0.75/$3.75 per 1M tokens through 2026-12-31 ($1.50/$7.50 starting 2027-01-01)
- **Gemini 4 daily driver:** `gemini-4-hydrogen` — `thinking_level` up to `xhigh`, $1.50 in / $7.50 out per 1M tokens
- **Gemini 4 OCR & diagrams:** `gemini-4-neon` — `thinking_level` up to `xhigh`, $3.00 in / $15.00 out per 1M tokens
- **Gemini 4 strongest reasoning:** `gemini-4-carbon` — `low`/`medium`/`high`, $4.00 in / $20.00 out per 1M tokens (`gemini-4-argon` deprecated 2026-12-01, auto-routes to `gemini-4-carbon` 2026-12-15)

### Quality Presets
Use `quality="fast"` (`gemini-3.1-flash-lite-image`), `"balanced"` (`gemini-nano-banana-3`, 1K), or `"quality"` (`gemini-3-pro-image`, 2K) instead of choosing a model manually.

Call `list_available_models()` for detailed guidance.

## Updating

```bash
pipx upgrade pixelforge-mcp
```

## Troubleshooting

**"Command not found: pixelforge-mcp"** — Ensure pipx bin directory is in PATH:
```bash
export PATH="$HOME/.local/bin:$PATH"
```

**"Invalid API key"** — Verify your key at [Google AI Studio](https://aistudio.google.com/apikey) and ensure Gemini API access is enabled. If you meant to use a service account, an API key variable set anywhere in the environment takes precedence: unset it or set `GOOGLE_GENAI_USE_VERTEXAI=true`.

**"Publisher model ... was not found" (Vertex AI)** — With a regional location in the message, set `GOOGLE_CLOUD_LOCATION=global` (the default); the current Gemini image and text models are served from the global endpoint. With `locations/global` in the message, the model ID is unknown or retired on Vertex AI (`list_available_models` lists current IDs), or the project cannot access it yet.

**"Rate limit exceeded" or "Permission denied"** — The message carries Google's own text. A quota `limit: 0` or "has not been used in project ... or it is disabled" is a project setup limit: enable the Vertex AI API (or the Generative Language API for an API key), grant `roles/aiplatform.user`, or request a quota increase.

**"timed out"** — A request to Google or the tool ran past its time limit; the request may still have been billed, so check the output directory before retrying. Per-attempt limits: `PIXELFORGE_HTTP_TIMEOUT_SEC` (default 90) and `PIXELFORGE_VIDEO_HTTP_TIMEOUT_SEC` (default 300); tool timeouts (600 s; video and long image renders 720 s) follow them. See [docs/configuration.md](docs/configuration.md#time-limits).

**"Billed-unit limit reached" / "Concurrent billed-call limit reached"** — The server's own limit on billed tools refused the call before any request to Google. Wait `retry_after_seconds`, or raise `PIXELFORGE_MAX_BILLED_UNITS_PER_MINUTE` / `PIXELFORGE_MAX_CONCURRENT_BILLED_CALLS` (`0` turns a limit off). See [docs/configuration.md](docs/configuration.md#billed-call-limits).

**"No credentials found"** — Set an API key, or `GOOGLE_CLOUD_PROJECT` with Application Default Credentials.

**"already exists in ... Pass overwrite=true"** — The `output_filename` is taken in the output directory. Pass `overwrite=true` or choose another name.

**"outside PIXELFORGE_ALLOWED_INPUT_DIRS"** — The input allowlist is set; move the file into an allowed folder or the output directory, or extend the list.

**MCP server not starting** — Check your client configuration:
- Claude Code: `~/.claude.json`
- Claude Desktop: `~/Library/Application Support/Claude/claude_desktop_config.json`
- Codex: `~/.codex/config.toml`
- Cursor: `.cursor/mcp.json`
- VS Code: User MCP settings
- Windsurf: `~/.codeium/windsurf/mcp_config.json`

## Resources

- [PyPI](https://pypi.org/project/pixelforge-mcp/)
- [Repository](https://github.com/tehnolabs/pixelforge-mcp)
- [Google AI Studio](https://aistudio.google.com/apikey)
- [MCP Protocol](https://modelcontextprotocol.io)

---

## Architecture

```
src/pixelforge_mcp/
├── __init__.py          # Package init
├── catalog.py           # TOOL_CATALOG — each tool's group, billing, history and file flags
├── config.py            # Pydantic config, YAML loading, VERSION, VertexConfig, LimitsConfig
├── guard.py             # Billed-call limits: unit weights, concurrency slots, per-minute budget
├── results.py           # Pydantic result models: each tool's outputSchema and payload
├── server.py            # FastMCP server — async tool definitions + helpers
├── timeouts.py          # Retry policy, per-attempt HTTP timeouts, derived tool timeouts
├── templates/
│   ├── __init__.py      # Templates package
│   └── prompts.yaml     # curated prompt templates
└── utils/
    ├── api_client.py    # ImagenAPIClient — google-genai SDK (Gemini API or Vertex AI)
    ├── history.py       # GenerationHistory — JSON history file: atomic saves, corrupt file kept aside, re-read and merged when it changes
    ├── templates.py     # TemplateLibrary — load, list, apply templates
    ├── transforms.py    # Image transforms — crop, resize, rotate, etc.
    └── validation.py    # Pydantic input models with validation rules
```

**Request flow:** MCP client → `server.py` (tool handler) → `validation.py` (validates input) → `api_client.py` (calls the Gemini API or Vertex AI) → response back to client.

**Key files for most changes:**
- `validation.py` — input models and constraints (Pydantic)
- `api_client.py` — API interaction logic
- `server.py` — tool registration and response formatting
- `config.py` — server configuration and the `VERSION` constant

## Development Workflow

### Branch naming

- `feat/` — new features (e.g., `feat/custom-analysis-prompts`)
- `fix/` — bug fixes (e.g., `fix/pypi-hero-image`)
- `docs/` — documentation only (e.g., `docs/update-readme`)
- `chore/` — maintenance (e.g., `chore/update-hero-image`)

### Commit conventions

Commit subjects and PR titles use `type(scope): action`, for example `fix(server): report the package version in serverInfo`. The action is imperative and lower case, with no trailing period. The scope names the area changed (`server`, `api-client`, `validation`, `history`, `plugin`, `registry`, `deps`, `ci`); leave it out only when a change spans several areas (`docs: ...`). Keep the subject to about 50 characters (70 at most), then a blank line and two or three plain sentences on what changed and why.

Types:

- `feat` — new feature
- `fix` — bug fix
- `chore` — maintenance, version bumps
- `docs` — documentation changes
- `test` — adding or updating tests
- `refactor` — code restructuring without behavior change
- `ci` — workflows and CI configuration
- `perf` — performance improvement

### PR process

1. Branch from `main`
2. Make changes, add tests
3. Run all checks (see Code Style and Testing below)
4. Open PR against `main` with a clear description

## Adding or Modifying a Tool

Every tool change touches 3 files in order:

1. **`validation.py`** — Add or update the Pydantic input model (e.g., `AnalyzeImageInput`). This defines parameters, types, defaults, and validation rules. Keep every allowed-value list and limit as a module constant, and add a parameter type for it in the "Tool parameter types" section at the end of the file (`one_of(LIST)` for closed sets, `model_examples(...)` for `model`, and `limits(minimum=..., maximum=...)` or `limits(minItems=..., maxItems=...)` for bounds the input model or handler already checks, so the tool keeps answering with its own `Invalid input` payload; a real `Field(ge=..., le=...)` only where no input model checks the value, as for the `list_history` page bounds).
2. **`api_client.py`** — Add or update the corresponding method on `ImagenAPIClient` (e.g., `analyze_image()`). This handles the actual API call.
3. **`server.py`** — Add or update the `@mcp.tool()` handler. This wires validation → API client → response formatting. Annotate parameters with the types from `validation.py` (`OutputFormatParam`, `ThinkingLevelParam`, `ImageCountParam` and so on) so the advertised `inputSchema` carries the same enums and bounds as the input model. Use `one_of`, not `Literal`, where the validator normalises letter case, and keep `Optional[...]` outside `Annotated[...]` so `null` stays valid. Never give `model` an enum. Every parameter needs a description: one `Args:` docstring entry per parameter (never `x, y:`), or `Field(description=...)`, which wins over the docstring. Every registration passes `icons=TOOL_ICONS` (one 32x32 PNG data URI; the full PNG and SVG set, `SERVER_ICONS`, goes on `FastMCP(...)` only, because tools/list repeats every tool icon), one annotation preset (`LOCAL_READ`, `REMOTE_READ`, `BILLED_WRITE`, `BILLED_OVERWRITE` or `LOCAL_OVERWRITE`) and `tags=tool_tags("<name>")`. Register the tool in `TOOL_CATALOG` (`src/pixelforge_mcp/catalog.py`) with its group (`generation`, `video`, `analysis`, `utility` or `history`), whether it is billed (calls Google), whether it writes history (`writes_history`: every call is logged and returns `generation_id`; true exactly for the tools with `writes_files`) and whether it saves files (`writes_files`, which enables resource links); the tags (`billed` plus the group) and the `get_server_info` tool listing come from that table, and a test fails when a registered tool is missing from it. Add the tool to `EXPECTED_ANNOTATIONS`, `EXPECTED_GROUPS` and, when billed, `BILLED_TOOLS` in `tests/unit/test_protocol.py`.

Then add tests in `tests/unit/` covering the new validation rules and API client behavior.

**Results are typed.** Result models live in `src/pixelforge_mcp/results.py`, a fourth file next to the three above; this is the one departure from the three-file flow. Add or reuse a model (fields beyond `success`, `message` and `warnings` are optional, so the failure payload conforms too), map the tool in `RESULT_MODELS`, register the tool with `output_schema=result_schema("<name>")`, and build every success with `ok(<Model>(...))`, never a hand-written dict. `ok` sends only the keys the handler set. Image tools go through `_image_payload` (or `format_image_result`), which lists saved files in `images[]` and reports a reported-but-missing file instead of dropping it; video tools go through `_video_payload`. Model-generated lists use lenient item models (`extra="allow"`, declared fields typed `Any`) and pass through `_json_objects`. After an intended result model change, rewrite `tests/unit/fixtures/output_schemas.json` with `PIXELFORGE_UPDATE_SCHEMAS=1 pytest tests/unit/test_results.py`, and update `SKILL_FIELDS` there when a skill starts reading a new field. Removing a deprecated key (`output_path`, `transform_image` `size_bytes`, the flattened `get_generation_details` keys) needs a CHANGELOG note and the skill updates in the same release.

**Failures are MCP error results.** Annotate handlers `-> Dict[str, Any] | ToolResult` and return every failure through `_fail(message, **extra)` (or `_invalid(e)` for a pydantic `ValidationError`), never as a plain `{"success": False, ...}` dict. Both set `isError: true` and keep the `{"success": false, "message": ...}` payload in structured content and the text block. `_invalid` writes `Invalid input: <field>: <reason>` without pydantic's documentation URL, and a list item as `<field>[<i>]` (for example `prompts[1]`). Wrong-type and missing arguments never reach the handler: FastMCP rejects them first with a plain-text error result and no payload. Partial successes (`generate_image` with `partial_failure`, `batch_generate` with at least one image) stay ordinary results. The server runs with `mask_error_details=True`, so an exception that escapes a handler reaches the client only as `Error calling tool '<name>'`: catch setup errors such as missing credentials inside the handler and return them with `_fail` so their hint survives. Direct handler calls in tests get a `ToolResult` back on failure; protocol tests call `call_tool(..., raise_on_error=False)` and assert `is_error` and `structured_content`.

**File access is server-configured.** Input paths go through `_validate_image_path` or `_validate_video_file_path` in `validation.py`, which resolve symlinks, apply `storage.allowed_input_dirs` (plus `storage.output_dir` whenever the list is set), cap the size (`MAX_INPUT_IMAGE_BYTES`, `MAX_INPUT_VIDEO_BYTES`; a tool that never sends its image to Google passes `local_only=True` for `MAX_LOCAL_INPUT_IMAGE_BYTES`), check image content with Pillow (`ALLOWED_IMAGE_FORMATS`), and return an absolute path; every failure is a `ValueError`. A model with `output_filename` also has `overwrite: bool = False` (description `OVERWRITE_DESCRIPTION`), and the handler passes `overwrite=inputs.overwrite` to `generate_output_path` or `generate_video_output_path` before any billed call or image work; both raise `OutputPathError`, which the handler returns with `_fail(str(e))`. A claim also reserves the path for the running call (`_IN_FLIGHT_PATHS`, keyed by `_claim_key` so case and Unicode form never tell two spellings of one file apart, released by `OutputClaimMiddleware` when the call ends), because a file that does not exist yet cannot tell two overlapping calls apart: a path another call holds raises `OutputPathTakenError` (`<name> is being written by another call...`) whatever `overwrite` says, and a generated name gets `_1`, `_2`, ... added to its stem until the whole set is free (`_claim_generated_paths`). Build every new output path through `_claim_paths`, `_claim_output_path` or `_claim_generated_paths`; a handler called directly, outside a tool call, only checks. For several outputs, claim every path before the `asyncio.gather`. Tests write real inputs with `tests/unit/images.py` (`write_image`), since an empty `.png` is refused.

**Long-running calls report progress.** Handlers keep their signatures (no `ctx: Context` parameter); they report through the helpers in `server.py`, which do nothing outside an MCP request or when the client sent no `progressToken`, so direct handler calls in tests still work. Wrap each parallel generation in `_ImageProgress(total).track(...)`, which counts finished calls whether they succeed or fail; call `await _progress(0, 1, ...)` before and `await _progress(1, 1, "Finished")` after a single long render; wrap one long pending request (video) in `async with _heartbeat("..."):`, which sends elapsed seconds every `PROGRESS_HEARTBEAT_SEC` and is cancelled before the block exits. Await every progress call so values stay increasing and none arrive after the result. Do not catch `BaseException` or `asyncio.CancelledError` around API calls: client cancellation must reach the `asyncio.gather` children.

**Blocking work runs in worker threads.** FastMCP runs async tool bodies on the event loop, so a handler or `ImagenAPIClient` method must not encode or decode images, base64 a file, read or write a whole file, or write history there. Wrap that work in `asyncio.to_thread`: save images with `await asyncio.to_thread(ImagenAPIClient._save_image, image, path, fmt, metadata)` (one encode, metadata included; never re-open a saved file to add metadata), load input images with `_load_image_part` or `_image_parts` (original bytes as a `types.Part`, MIME type from the format Pillow detects, plus the size), build Interactions blocks with `_image_content_blocks` and `asyncio.to_thread(_video_content_block, ...)`, write returned videos with `_save_interaction_video`, and log history with `await _log_history(tool="<name>", ...)` (only `batch_generate` calls it, per prompt; see below). Image and video outputs go through `write_atomically` (a temporary file in the same directory, then `os.replace`), because a tool timeout cancels the awaiting coroutine but not the worker thread. `write_atomically` gives the file the mode a plain write would (the replaced file's mode, otherwise 0o666 less the umask) and uses a fixed-length temporary name, so long output names still fit. `Image.open` alone reads only the header and may stay on the loop. The google-genai SDK still base64-encodes request payloads on the loop while it builds the request; that step is outside the server's control. `GenerationHistory` holds a lock around every read and write.

**Multi-file saves leave no orphans.** `_save_multi_images_sync` decodes every image before it writes the first and removes the files it wrote when a later write fails, so a failed `decompose_layers` or `segment_objects` leaves nothing on disk and the retry finds its names free; a new multi-file tool saves through it. An image in a mode PNG cannot hold (CMYK) is converted first.

**Transparency is reported as found.** A tool that sends `background="transparent"` reports what the file holds (`_background_found`, `_has_transparency`): `background` falls back to `opaque` with `OPAQUE_RESPONSE_WARNING` when the model returned no transparent pixel, never the requested mode, and `segment_objects` and `decompose_layers` name each opaque cutout or layer.

**History is logged by middleware.** `HistoryMiddleware` in `server.py` is the outermost `on_call_tool` middleware, so it sees successes, `_fail` and `_invalid` results, billed-call refusals and tool timeouts alike. For every tool marked `writes_history` in `TOOL_CATALOG` it logs one entry (the call's non-null arguments as `params`, the saved files from `images[].path` or `video_path`, or `video_uri`, the model from the result or arguments, `success` from the result and its `message` plus any `errors` as `error`) and adds `generation_id` to structured content and the JSON text block. Handlers do not log themselves; the exception is `batch_generate`, which logs one entry per prompt through `_log_history` and sets `generation_id` on each `BatchItem`, so the middleware skips a batch result whose items carry IDs. A cancelled call raises through the middleware and is not logged. Any other exception that raises through it (an argument FastMCP rejects before the handler runs, or a crash `mask_error_details` hides) is logged with `success: false` and re-raised unchanged, so the client gets FastMCP's error and no `generation_id`. `_log_history` never raises: a history that cannot be reached only logs a warning and the result goes out without an ID. `GenerationHistory` (`utils/history.py`) saves through a temporary file, `fsync` and `os.replace`, renames a file that is not a JSON list (or a list with non-object items, keeping its objects) to `.pixelforge_history.json.corrupt-<UTC>`, refuses to save over a file it cannot read or rename, re-reads the file when its mtime or size changed and merges its own unsaved entries, uses `uuid4().hex` IDs and UTC timestamps, and `get_history()` follows `storage.output_dir` (`reset_history()` clears it). Tests get a per-test history from the autouse `_isolated_history` fixture in `tests/unit/conftest.py`.

**Billed tools are time-bounded.** Every registration of a tool marked `billed` in `TOOL_CATALOG` passes `timeout=tool_timeout("<name>")`; local tools pass none. The values come from `src/pixelforge_mcp/timeouts.py`: the per-attempt HTTP timeout (`PIXELFORGE_HTTP_TIMEOUT_SEC`, default 90 s; `PIXELFORGE_VIDEO_HTTP_TIMEOUT_SEC`, default 300 s) is set on the google-genai client through `HttpOptions.timeout` (milliseconds), and the tool timeout is derived as attempts × HTTP timeout + backoff + 60 s, rounded up to a minute, so in the usual case the SDK's timeout reaches `_classify_error` before FastMCP's fires. Image tools that can make long renders are listed in `LONG_IMAGE_TOOLS` (`server.py`) and get the larger of the standard and video tool timeouts; a tool that can send a 4K/8K render, direct upsampling or another long call must be in it. Every such call carries the long budget on its own request (`_nb3_http_options(long_timeout=True)`, with `beta=False` where it needs no beta field) and passes `_render_attempts(...)` to `_classify_error`, so the message counts the attempts the render had. The HTTP timeout limits each connect, write and read wait, not the total time of an attempt, so a slow upload or a response that trickles in can outlast it; FastMCP's tool timeout is the hard upper bound. Video requests use a separate client (`_get_video_client`) with `VIDEO_RETRY_ATTEMPTS = 2`, because `interactions.create` has no per-call retry setting. `ToolTimeoutMiddleware` in `server.py` turns a FastMCP tool timeout, which `mask_error_details=True` would hide, into a `_fail` payload; both timeout messages say the request may have been billed. The plugin's host timeouts (`tool_timeout_sec` in `mcp/codex.json`, `timeout` in milliseconds in `mcp/claude.json`) must exceed the largest tool timeout; `test_plugin_manifests.py` checks this.

**Billed tools are rate-limited.** `BilledCallGuard` in `server.py` is an `on_call_tool` middleware; the state and the unit weights live in `src/pixelforge_mcp/guard.py`. It applies to every tool marked `billed` in `TOOL_CATALOG` (`BILLED_TOOLS` is derived from it, so a new billed tool is covered by its catalogue entry) and never to local tools or other requests such as `tools/list`. Two limits come from `config.limits` (YAML `limits:`, or `PIXELFORGE_MAX_CONCURRENT_BILLED_CALLS` and `PIXELFORGE_MAX_BILLED_UNITS_PER_MINUTE`; `0` turns a limit off; a non-integer or negative environment value is ignored with a warning) and are read on every call, so a config reload applies at once. Units are charged at admission in a sliding 60-second window: `generate_image` counts `number_of_images`, `batch_generate` its prompts, `generate_video` `duration_seconds` (default 5), `edit_video` `duration_seconds` or a flat 10, every other billed tool 1; `billed_units` clamps malformed arguments instead of raising, and the tool's own validation still rejects them. The concurrency limit counts tool calls, not requests to Google; a call waits up to `SLOT_WAIT_SEC` (30 s) for a slot and gets its units back when it never runs. A refusal is a `_fail` result with `retry_after_seconds` (null when the call alone exceeds the budget; the key is declared on `ToolResultBase`, so every tool's outputSchema allows it), never a raised error. A tool whose units depend on a new argument needs a case in `billed_units`. Tests reset the shared limiter through an autouse fixture in `tests/unit/conftest.py`.

**Saved files can be linked.** `ResourceLinkMiddleware` in `server.py` is an `on_call_tool` middleware that, when `PIXELFORGE_RESOURCE_LINKS` is on (read per call through `resource_links_enabled()` in `config.py`), appends one `resource_link` block per saved file to a successful result of a tool marked `writes_files` in `TOOL_CATALOG`. It reads the paths from structured content (`images[].path`, the successful `results[].output_path`, `video_path`), skips files that are not on disk, and keeps the JSON text block first and structured content unchanged, so handlers and result models need no change. A new tool that saves files sets `writes_files=True` and lists its files under one of those keys. The server registers no resources, so the links are for hosts that open local files; keep the flag off by default.

**The tool list is cacheable.** `FastMCP(...)` passes `cache_ttl=CACHE_TTL_SEC` (3600 seconds) and `cache_scope="private"`, so on the 2026-07-28 protocol `tools/list`, `server/discover` and the other cacheable results carry `ttlMs: 3600000` (SEP-2549); legacy connections get no hint. This relies on the tool list being fixed at import. A tool added, removed or hidden at runtime needs a `notifications/tools/list_changed` or a lower TTL, and resources added later need per-read hints (a `ResourceResult` with its own `ttl_ms`), because the server-wide hint also covers `resources/read`.

**The API client is lazy and closed on shutdown.** `get_api_client()` builds the cached `ImagenAPIClient` on the first tool call that needs Google, and `ImagenAPIClient` builds each `genai.Client` (`_get_genai_client`, `_get_video_client`) on first use; never build either at import or in the lifespan, so startup and `get_server_info` need no credentials. `FastMCP(..., lifespan=app_lifespan)` runs `reset_api_client()` on teardown, which calls `ImagenAPIClient.aclose()` (both `client.aio.aclose()` and `client.close()` on every client created, skipping ones never built, safe to call twice) and clears `_client`. FastMCP runs the teardown whenever its session count drops to zero, so sequential in-process sessions (`async with Client(mcp)` twice in a test) each get a fresh client. A new long-lived resource goes in the same lifespan. Tests that set `server._client` give it an `aclose = AsyncMock()`.

## Version Bumping

The version is recorded in the package metadata, the `VERSION` constant in `src/pixelforge_mcp/config.py`, the plugin manifests and `server.json` (the MCP Registry entry). `VERSION` is the only copy in the source: serverInfo, `get_server_info` and the startup log read it, and a `server.version` key in a config file is ignored with a warning. Set it everywhere with one command; `tests/unit/test_set_version.py`, `tests/unit/test_plugin_manifests.py` and `tests/unit/test_server_json.py` fail when any copy drifts:

```bash
python scripts/set_version.py X.Y.Z
```

Locations it touches: `pyproject.toml`, `src/pixelforge_mcp/config.py` (`VERSION`), `plugins/pixelforge/.claude-plugin/plugin.json`, `plugins/pixelforge/.codex-plugin/plugin.json`, `plugins/pixelforge/.cursor-plugin/plugin.json`, `.claude-plugin/marketplace.json`, `server.json` (`version` and `packages[0].version`).

**When to bump:** Ask the user before bumping. After bumping, add a CHANGELOG entry under the new version.

## Plugin Bundle (Claude Code, Codex, Cursor)

`plugins/pixelforge/` is one plugin read by Claude Code, Codex and Cursor. Shared: `skills/<name>/SKILL.md` (Agent Skills standard: frontmatter `name`, `description`, optional `allowed-tools` only; `name` equals the directory; under 200 lines; long tables in `references/`). Per client: `.claude-plugin/plugin.json` + `mcp/claude.json` (credentials and the `PIXELFORGE_OUTPUT_DIR` / `PIXELFORGE_ALLOWED_INPUT_DIRS` settings through `userConfig` and `${user_config.*}`), `.codex-plugin/plugin.json` + `mcp/codex.json` (the same variables through the `env_vars` passthrough list), `.cursor-plugin/plugin.json` + `mcp/cursor.json` (the same variables through plugin `variables` and `${VAR}`). Never add a root `plugin.json`, `.mcp.json` or `mcp.json` to the plugin directory: Codex and Cursor would read them with different semantics. Marketplace files live at the repository root: `.claude-plugin/marketplace.json`, `.agents/plugins/marketplace.json`, `.cursor-plugin/marketplace.json`.

The server is launched as `uvx pixelforge-mcp@latest`. Routing rules shared with every client, plugin or not, live in `src/pixelforge_mcp/instructions.py` (under 4,096 characters, checked by tests).

Validate before opening a PR:

```bash
claude plugin validate --strict ./plugins/pixelforge && claude plugin validate .
pytest tests/unit/test_plugin_manifests.py -q
```

Design record: `docs/adr/004-agent-plugins-and-skills.md`.

## Releasing

Releases are done manually from the command line. The `python-publish.yml` workflow handles PyPI upload automatically when a GitHub Release is created. It authenticates with PyPI through Trusted Publishing (OIDC, GitHub environment `pypi`), so no PyPI token is stored in the repository secrets, and every upload carries provenance attestations. `gh workflow run python-publish.yml` re-runs the upload for the current version; files already on PyPI are skipped.

After the PyPI upload, the `mcp-registry` job lists the release in the official [MCP Registry](https://registry.modelcontextprotocol.io) as `io.github.Tehnolabs/pixelforge-mcp`. It downloads `mcp-publisher` at the pinned `MCP_PUBLISHER_VERSION`, verifies its Sigstore bundle with cosign, logs in with GitHub OIDC (the `io.github.Tehnolabs/*` namespace; publishing needs the org Owner role) and publishes `server.json`, retrying for up to about two and a half minutes while the new version appears in the PyPI JSON API. The registry accepts the package only when the PyPI description of that exact version contains the `<!-- mcp-name: io.github.Tehnolabs/pixelforge-mcp -->` line from `README.md`, so keep the marker and the `server.json` `name` identical, capital `T` included. The job fails when the release tag differs from the `server.json` version. A version the registry already lists is skipped, so a `workflow_dispatch` re-run succeeds. A failed registry job does not undo the PyPI upload; fix the cause and re-run the workflow. The CI `registry` job runs `mcp-publisher validate` on every pull request; bump `MCP_PUBLISHER_VERSION` in both workflows together.

```bash
# 1. Make sure you're on main with the version already bumped
git checkout main && git pull

# 2. Create a GitHub Release (this triggers PyPI publish)
gh release create v0.X.Y --generate-notes
```

That's it. The `--generate-notes` flag auto-generates a changelog from merged PRs since the last release.

**Do not** use automated release workflows with `GITHUB_TOKEN` — GitHub blocks workflow-created events from triggering other workflows, so the PyPI publish step would never fire.

## Code Style

Configured in `pyproject.toml`:

| Tool | Purpose | Command |
|------|---------|---------|
| [Black](https://black.readthedocs.io/) | Formatting (line-length 88) | `black src/ tests/` |
| [Ruff](https://docs.astral.sh/ruff/) | Linting (E/F/I/N/W rules) | `ruff check src/ tests/` |
| [MyPy](https://mypy.readthedocs.io/) | Type checking (strict mode) | `mypy src/` |

Run all three before opening a PR.

## Testing

```bash
# Unit tests (no API key needed)
pytest tests/unit/ -v

# Specific test file
pytest tests/unit/test_validation.py -v

# Integration tests (requires GOOGLE_API_KEY, or GOOGLE_CLOUD_PROJECT with ADC)
pytest tests/integration/ -v
```

Test files mirror source structure:
- `test_validation.py` — input validation rules
- `test_api_client.py` — API client behavior with mocked google-genai SDK, including `aclose()`
- `test_config.py` — configuration loading
- `test_server.py` — server handler tests (format_image_result, generate_output_path, estimate_cost, `main()`)
- `test_results.py` — typed results: every tool lists its result model as `outputSchema` (compared with `fixtures/output_schemas.json`), a success of every tool and a failure of every billed tool through `fastmcp.Client` plus `jsonschema`, missing output files, every field the skills read (`SKILL_FIELDS`) present in the schema, and history through the protocol: each file-writing tool logs its success and its failure (failed result and raised error) and returns a `generation_id` that `get_generation_details` resolves, an argument FastMCP rejects is logged without an ID, invalid input and billed-call refusals are logged, partial `generate_image` failures record their errors
- `test_history.py` — the history store: atomic saves (a crash mid-write leaves the file intact and no temporary file), corrupt files renamed with their bytes intact (non-object items too), unreadable or unmovable files never saved over, full uuid4 IDs and UTC timestamps, paging bounds, two instances sharing a directory keeping both sets, `get_history()` following the output directory
- `test_protocol.py` — protocol checks through `fastmcp.Client` in both `auto` (2026-07-28) and `legacy` (2025-11-25) modes: the negotiated version, serverInfo, the `tools/list` and `server/discover` cache hint (`ttl_ms` 3600000, `private`) on 2026-07-28 and none on 2025-11-25, the server icons (PNG 64x64 and 128x128 decoded to their declared sizes, then SVG) and the one 32x32 PNG per tool, a tools/list size budget (200 KB), every tool with an object input schema, each tool's annotation hints and tags against a fixed table, the advertised enums, bounds, `model` examples and parameter descriptions against the `validation.py` lists, argument validation and `isError` results for failures, progress notifications (per-image steps, start and end steps, the video heartbeat, nothing without a `progressToken`), cancellation of in-flight batch calls on a client timeout, a tool timeout on every billed tool above its retry budget and none on local tools, and the readable error result when a tool runs past its timeout, and the optional `resource_link` blocks (off by default; with `PIXELFORGE_RESOURCE_LINKS` on, one link per saved file on every file tool, none on failures, structured content and outputSchema unchanged), and the lifespan (teardown closes and clears the cached API client, creates none when no tool built one, sequential sessions never reuse a closed client, `get_server_info` works with no credentials). A stdio smoke test starts `python -m pixelforge_mcp.server` with no credentials in a temporary directory, lists the tools and calls `estimate_cost`; it fails on any non-JSON line on stdout, a server process left running, or a file written outside its log. Never call a billed tool from these tests
- `test_transforms.py` — image transform operations
- `test_offload.py` — blocking work off the event loop: one encode per saved image with PNG text or JPEG/WEBP EXIF metadata and JPEG quality 95, input parts with the detected MIME type, video decode and atomic write in a worker thread, concurrent history writes (the protocol test that two `generate_image` calls save at the same time while `list_templates` answers is in `test_protocol.py`)
- `test_timeouts.py` — retry backoff budget, derived tool timeouts and the timeout environment variables
- `test_guard.py` — billed-call limits: unit weights (malformed arguments included), the sliding unit window and its `retry_after_seconds`, refunds and concurrency slots; the protocol tests for the guard (both eras, every billed tool refused and no local tool, calls serialised at one slot) are in `test_protocol.py`
- `test_server_json.py` — the MCP Registry entry: README `mcp-name` marker equal to the `server.json` name in the `io.github.Tehnolabs/` namespace, versions equal to the package version, PyPI package fields, schema length limits, HTTPS icons that exist in the repository, and environment variables the server reads
- `test_dependencies.py` — dependency floors in `pyproject.toml` match `ci/constraints-min.txt` and the installed libraries

pytest turns `FastMCPDeprecationWarning` into an error (`filterwarnings` in `pyproject.toml`), and CI runs the unit tests with `FASTMCP_MCP_CAMELCASE_COMPAT=false`. Use the snake_case protocol fields (`input_schema`, `is_error`, `structured_content`).

`main()` calls `mcp.run(show_banner=False)`. The FastMCP banner would also run FastMCP's PyPI update check, which contacts pypi.org and advises `pip install --upgrade fastmcp`. Keep the banner off in code, not through `FASTMCP_*` variables in the plugin launchers, and never write to stdout before the handshake. The stdio test in `test_protocol.py` checks this.

Logging is configured in `main()` (`configure_logging` in `server.py`: one stderr handler with `LOG_FORMAT` at `server.log_level`, and the `httpx`/`httpx2` request loggers at WARNING unless the level is DEBUG), never at import. Log prompt text only at DEBUG (`logger.debug("...: %s", prompt[:50])`); INFO lines carry the tool, its settings (such as model and size) and input or output file paths, never prompt text. Use %-style arguments in new log calls, and do not add `ctx.info`/`ctx.log` or `client_log_level`: MCP logging is deprecated in the 2026-07-28 specification. `TestLoggingSetup` and `TestPromptLogging` in `test_server.py` check this.

### Dependencies

Declare every package the code imports directly; `mcp` is listed for `mcp.types` even though `fastmcp` also installs it. Runtime floors live in `pyproject.toml` and are pinned in `ci/constraints-min.txt`, which the `lower-bounds` CI job installs on Python 3.11. When raising a floor, update both files.
