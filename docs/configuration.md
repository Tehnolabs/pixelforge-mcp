# Configuration Guide

## Installation

```bash
pipx install pixelforge-mcp
```

Verify the installation:

```bash
which pixelforge-mcp
# Expected: ~/.local/bin/pixelforge-mcp
```

## Plugin Install (Claude Code, Codex, Cursor)

The plugin bundles the server and workflow skills and starts the server with `uvx pixelforge-mcp@latest`, so it needs [uv](https://docs.astral.sh/uv/getting-started/installation/) rather than pipx.

| Client | Install | Credentials |
|--------|---------|-------------|
| Claude Code | `/plugin install pixelforge --marketplace Tehnolabs/pixelforge-mcp` | Prompted in `/plugin` (stored in the credential store) |
| Codex | `codex plugin marketplace add Tehnolabs/pixelforge-mcp` then `codex plugin add pixelforge@pixelforge` | Exported in the shell that launches Codex |
| Cursor | Customize → From GitHub Repository → `https://github.com/Tehnolabs/pixelforge-mcp` | The plugin's configuration form |

Details, including how to migrate from a `claude mcp add` setup, are in [plugins/pixelforge/README.md](../plugins/pixelforge/README.md). The sections below cover the manual, server-only setup.

## Client Configuration

PixelForge is a stdio MCP server, so any MCP client can run it with the `pixelforge-mcp` command. The examples below use a Gemini API key. To use a Google Cloud service account instead, replace `GOOGLE_API_KEY` with `GOOGLE_CLOUD_PROJECT` and `GOOGLE_APPLICATION_CREDENTIALS` as shown in [Use a service account instead of an API key](#use-a-service-account-instead-of-an-api-key).

### Claude Code

```bash
claude mcp add pixelforge --scope user \
  -e GOOGLE_API_KEY="your-api-key-here" \
  -- pixelforge-mcp
```

This adds PixelForge to `~/.claude.json`, making it available in all your projects.

### Claude Desktop

Edit `~/Library/Application Support/Claude/claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "pixelforge": {
      "command": "pixelforge-mcp",
      "env": {
        "GOOGLE_API_KEY": "your-api-key-here"
      }
    }
  }
}
```

Quit and restart Claude Desktop for changes to take effect.

### Codex

```bash
codex mcp add pixelforge --env GOOGLE_API_KEY="your-api-key-here" -- pixelforge-mcp
```

This adds PixelForge to `~/.codex/config.toml`.

### Cursor

Add to `.cursor/mcp.json` in your project root (or global config):

```json
{
  "mcpServers": {
    "pixelforge": {
      "command": "pixelforge-mcp",
      "env": {
        "GOOGLE_API_KEY": "your-api-key-here"
      }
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

This adds PixelForge to your VS Code MCP configuration.

### Windsurf

Add to `~/.codeium/windsurf/mcp_config.json`:

```json
{
  "mcpServers": {
    "pixelforge": {
      "command": "pixelforge-mcp",
      "env": {
        "GOOGLE_API_KEY": "your-api-key-here"
      }
    }
  }
}
```

### Other MCP Clients

For other MCP-compatible clients, use this JSON structure:

```json
{
  "type": "stdio",
  "command": "pixelforge-mcp",
  "env": {
    "GOOGLE_API_KEY": "your-api-key-here"
  }
}
```

## Environment Variables

PixelForge checks these variables for your Google API key (in order):

| Variable | Notes |
|----------|-------|
| `GOOGLE_API_KEY` | Standard, recommended |
| `GOOGLE_GENERATIVE_AI_API_KEY` | Alternative |
| `GEMINI_API_KEY` | Alternative |

Get a key at [Google AI Studio](https://aistudio.google.com/apikey). Ensure the key has Gemini API access enabled.

Billed-call limits: `PIXELFORGE_MAX_CONCURRENT_BILLED_CALLS` (default 4) and `PIXELFORGE_MAX_BILLED_UNITS_PER_MINUTE` (default 60); `0` turns a limit off. See [Billed-call limits](#billed-call-limits).

### Vertex AI backend

Every tool can also run through Vertex AI. Use a Google Cloud project with the Vertex AI API enabled and provide [Application Default Credentials](https://cloud.google.com/docs/authentication/application-default-credentials): a service account key file, `gcloud auth application-default login`, or the attached identity when running on Google Cloud. The identity needs the Vertex AI User role (`roles/aiplatform.user`). No extra packages are required.

| Variable | Default | Notes |
|----------|---------|-------|
| `GOOGLE_CLOUD_PROJECT` | — | Project ID. Setting it enables the Vertex AI backend |
| `GOOGLE_APPLICATION_CREDENTIALS` | — | Path to a service account key file. Not needed with another ADC source |
| `GOOGLE_CLOUD_LOCATION` | `global` | Vertex AI location. The current Gemini image and text models are served from the global endpoint |
| `GOOGLE_GENAI_USE_VERTEXAI` | `false` | `true` to use Vertex AI even when an API key is also set (`GOOGLE_GENAI_USE_ENTERPRISE` is accepted as well) |

### Use a service account instead of an API key

A service account runs every tool through Vertex AI, with no Gemini API key. One-time setup with the [gcloud CLI](https://cloud.google.com/sdk/docs/install), using your own project ID:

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

Then replace the `GOOGLE_API_KEY` entry in your client configuration with `GOOGLE_CLOUD_PROJECT` and `GOOGLE_APPLICATION_CREDENTIALS`.

**Claude Code**

```bash
claude mcp add pixelforge --scope user \
  -e GOOGLE_CLOUD_PROJECT="YOUR_PROJECT_ID" \
  -e GOOGLE_APPLICATION_CREDENTIALS="$HOME/.config/pixelforge/service-account.json" \
  -- pixelforge-mcp
```

**Codex**

```bash
codex mcp add pixelforge \
  --env GOOGLE_CLOUD_PROJECT="YOUR_PROJECT_ID" \
  --env GOOGLE_APPLICATION_CREDENTIALS="$HOME/.config/pixelforge/service-account.json" \
  -- pixelforge-mcp
```

**Claude Desktop, Cursor, Windsurf and other JSON clients**

```json
{
  "mcpServers": {
    "pixelforge": {
      "command": "pixelforge-mcp",
      "env": {
        "GOOGLE_CLOUD_PROJECT": "YOUR_PROJECT_ID",
        "GOOGLE_APPLICATION_CREDENTIALS": "/absolute/path/to/service-account.json"
      }
    }
  }
}
```

**VS Code**

```bash
code --add-mcp '{"name":"pixelforge","command":"pixelforge-mcp","env":{"GOOGLE_CLOUD_PROJECT":"YOUR_PROJECT_ID","GOOGLE_APPLICATION_CREDENTIALS":"/absolute/path/to/service-account.json"}}'
```

**Kiro**

```bash
kiro-cli mcp add --name pixelforge --scope global --command pixelforge-mcp \
  --env "GOOGLE_CLOUD_PROJECT=YOUR_PROJECT_ID,GOOGLE_APPLICATION_CREDENTIALS=/absolute/path/to/service-account.json"
```

**Verify**

Ask the client for `get_server_info`. `backend.name` is `vertex_ai` and `vertex_ai.location` is `global`. A `GOOGLE_CLOUD_LOCATION` entry is only needed for a non-default location.

- An API key variable set anywhere in the environment (a shell profile, for example) takes precedence, and the service account is ignored. Unset it, or add `"GOOGLE_GENAI_USE_VERTEXAI": "true"` to the same `env` block.
- The key file grants access to your project. Keep it out of version control, give the service account only `roles/aiplatform.user`, and delete keys you no longer use (`gcloud iam service-accounts keys list --iam-account="$SA"`).
- No key file is needed when credentials come from `gcloud auth application-default login` (optionally with `--impersonate-service-account="$SA"`) or from the attached identity on Google Cloud. Set only `GOOGLE_CLOUD_PROJECT` in that case.

### Backend selection

- An API key selects the Gemini API.
- `GOOGLE_CLOUD_PROJECT` with no API key selects Vertex AI.
- Both set: the API key wins unless `GOOGLE_GENAI_USE_VERTEXAI=true`.

`get_server_info` reports the active backend under `backend.name` (`gemini_api` or `vertex_ai`). The `pixelforge-mcp[vertex]` extra is kept for compatibility and installs nothing.

The google-genai client is created on the first tool call that needs it, so startup and `get_server_info` need no credentials, and it is closed when the session ends; the next session in the same process creates a new one. The server closes both of its HTTP clients (async and sync) on shutdown, Ctrl-C included.

## File access

PixelForge reads and writes local files only where the server configuration allows. The client cannot change these settings; PixelForge does not use MCP Roots.

| Variable | Default | Effect |
|----------|---------|--------|
| `PIXELFORGE_OUTPUT_DIR` | `generated_images` under the server's working directory | Folder every tool writes to. A relative value is resolved once, at startup, so `get_server_info` always reports an absolute `storage.output_directory`. Overrides `storage.output_dir` in YAML. |
| `PIXELFORGE_ALLOWED_INPUT_DIRS` | Empty (off) | Folders that input images and videos must be inside, separated by `:` (`;` on Windows). The output directory is always readable when the list is set, so a result can be fed into the next call. Paths are resolved with symlinks followed, so a link that points outside the list is refused. Overrides `storage.allowed_input_dirs` in YAML. |
| `PIXELFORGE_CONFIG` | `config/config.yaml` under the working directory | Path of the YAML configuration file. |
| `PIXELFORGE_RESOURCE_LINKS` | Off | `1`, `true`, `yes` or `on` adds a `resource_link` block for each saved file to tool results. See [Resource links](#resource-links). |

The plugin passes `PIXELFORGE_OUTPUT_DIR` and `PIXELFORGE_ALLOWED_INPUT_DIRS` through in every host: Claude Code asks for them in the plugin settings ("Output directory", "Allowed input folders"), Cursor in its configuration form, and Codex forwards them from the shell that launches it. `PIXELFORGE_CONFIG` is for standalone installs. Empty values and unexpanded placeholders are ignored.

**Output files.** `output_filename` is a bare name inside the output directory. If a file of that name already exists, the call fails before any request to Google (and, for `transform_image`, before any image work) with `<name> already exists in <dir>. Pass overwrite=true to replace it, or choose another output_filename.` Pass `overwrite=true` to replace it. `generate_image` with `number_of_images` above 1 checks every numbered name (`<stem>_1.png`, `<stem>_2.png`, ...) first, so one taken name fails the whole call. A name that another running call is writing is refused the same way, with or without `overwrite` (`<name> is being written by another call. Choose another output_filename.`; names are compared without regard to case), so two overlapping calls never write one file; a generated name that another call holds gets `_1`, `_2`, ... added. This applies to `generate_image`, `edit_image`, `remove_background`, `transform_image`, `upscale_image`, `advanced_edit`, `generate_video` and `edit_video`; `batch_generate` writes timestamped names only.

**Image metadata.** Each saved image carries its generation settings. A PNG stores the prompt, model, aspect ratio, temperature and timestamp as text chunks. A JPEG or WEBP stores the prompt and model as EXIF data. JPEG files are saved at quality 95.

**Input files.** Every input path is resolved to an absolute path and must be a regular file. Images (`.png`, `.jpg`, `.jpeg`, `.webp`) are checked by content as well as name: the file must be a PNG, JPEG or WEBP image (a GIF or text file renamed `.png` is refused; a camera JPEG with a multi-picture segment, which Pillow reports as MPO, is accepted) and at most 70 MB, enough for the server's own 4K PNG output but not an 8K one (about 100 MB): shrink an 8K render with `transform_image` first, which never sends its input to Google and so accepts images up to 300 MB. Videos (`.mp4`, `.mov`, `.webm`) must be at most 70 MB: they are read whole and sent base64-encoded with the request, which adds a third, and Gemini caps a request at 100 MB. `evaluate_image`, `generate_video` and `edit_video` send their image and video files the same way and refuse inputs whose combined encoded size exceeds 100 MB. Failures come back as `Invalid input: <field>: <reason>`.

Input images are sent as their original bytes, with the MIME type of the format Pillow detects rather than the file name (a JPEG named `.png` is sent as `image/jpeg`, an MPO camera JPEG as `image/jpeg`). Reading and encoding inputs, decoding and encoding images, `transform_image` operations, decoding returned videos and writing history all run in worker threads, so a large file or a 4K encode does not hold up other calls, progress notifications or cancellation. One step stays on the event loop and is outside the server's control: the google-genai SDK base64-encodes the request payload while it builds the request. Saved images and videos are written to a temporary file in the output directory and renamed into place when complete, so an interrupted or timed-out call never leaves a partial file under the output name. The saved file gets the permissions a plain write would give it: those of the file it replaces, otherwise the usual defaults under the umask.

## Optional: YAML Configuration File

For advanced settings, create `config/config.yaml` (or point `PIXELFORGE_CONFIG` at another file):

```yaml
imagen:
  default_model: "gemini-nano-banana-3"
  default_aspect_ratio: "1:1"
  default_temperature: 0.7
  safety_setting: "preset:strict"

storage:
  output_dir: "./generated_images"   # or PIXELFORGE_OUTPUT_DIR; made absolute at load
  allowed_input_dirs: []             # or PIXELFORGE_ALLOWED_INPUT_DIRS; empty = any path

server:
  name: "pixelforge-mcp"
  log_level: "INFO"

vertex:
  project_id: null      # or GOOGLE_CLOUD_PROJECT
  enabled: false        # true to use project_id above (set automatically by GOOGLE_CLOUD_PROJECT)
  location: "global"    # or GOOGLE_CLOUD_LOCATION
  prefer: false         # true to use Vertex AI even when an API key is set
```

In YAML, `project_id` selects Vertex AI only together with `enabled: true`; the `GOOGLE_CLOUD_PROJECT` variable sets both. Environment variables always override YAML values.

The server version is not configurable. It comes from the installed package, and serverInfo, `get_server_info` and the startup log all report it. A `server.version` key left in an older `config.yaml` is ignored, and the server logs a warning at startup.

At startup the server logs `Starting pixelforge-mcp v<version>` and the output directory to stderr. It does not print the FastMCP banner and does not check PyPI for FastMCP updates, so a launch contacts no host until a tool calls Google. Update PixelForge itself with `pipx upgrade pixelforge-mcp`; the `uvx pixelforge-mcp@latest` plugin launcher picks up new releases on its own.

**Logging.** The server writes its log to stderr only; on the stdio transport stdout carries JSON-RPC. `server.log_level` (`DEBUG`, `INFO`, `WARNING` or `ERROR`, default `INFO`) sets the level. At `INFO` each tool logs what it is doing with its settings (such as model and size) and the input and output file paths it works on, never prompt text; prompts appear only at `DEBUG`, cut to 50 characters. The request lines the HTTP client writes for every Google call (on Vertex AI the URL names the project and location) are hidden unless the level is `DEBUG`. API keys travel in a request header and are never logged. Logging is set up when the server starts, not when `pixelforge_mcp.server` is imported, so code that embeds the server keeps its own logging configuration. The server sends no MCP log notifications (`notifications/message`), which the 2026-07-28 specification deprecates in favour of stderr.

## Tool annotations

Every tool publishes MCP annotations (`readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint`) and FastMCP tags under `_meta.fastmcp.tags`. Hosts read the hints to decide when to ask before a call and which calls may run in parallel. The hints are advisory: the MCP specification tells clients to treat them as untrusted.

- **Local reads** (`estimate_cost`, `list_templates`, `apply_template`, `list_history`, `get_generation_details`, `list_available_models`, `get_server_info`) are read-only and closed-world: they read config, templates, history and price tables on this machine.
- **Remote reads** (`analyze_image`, `extract_text`, `detect_objects`, `compare_images`, `evaluate_image`, `optimize_prompt`) are read-only and open-world.
- **Generation** tools are not read-only and are open-world. `batch_generate` always writes new timestamped files, so it is not destructive. `generate_image`, `edit_image`, `remove_background`, `upscale_image`, `advanced_edit`, `generate_video` and `edit_video` are marked destructive, because a caller-supplied `output_filename` with `overwrite=true` replaces an existing file of that name (without `overwrite=true` a taken name fails; see [File access](#file-access)). `transform_image` is marked destructive for the same reason, and closed-world because it runs locally.

**Consent trade-off for remote reads.** The analysis tools, `evaluate_image` and `optimize_prompt` do not change anything on your machine, so they are marked read-only. A host that skips confirmation for read-only tools (for example an approval mode that only asks before writes) will run them without a prompt. Each such call still uploads the image or text to Google and is billed. `openWorldHint: true` marks that data leaves the machine. To require a prompt for these tools, configure per-tool approval in your client.

**Tags.** Every tool that calls Google carries the `billed` tag, and each tool has one group tag: `generation`, `video`, `analysis`, `utility` or `history`. Code that embeds the server can hide all billed tools with `mcp.disable(tags={"billed"})`.

## Progress notifications

Long-running tools report progress through MCP `notifications/progress`, but only when the client sends a `progressToken` with the call. Clients that show progress display it; clients whose request timeout resets on progress keep waiting instead of giving up on a call that is still working.

| Tool | Progress |
|------|----------|
| `batch_generate`, `generate_image` with `number_of_images` > 1 | One step per finished image, failed ones included, with the image count as the total. The message reads `<done>/<total> images generated` |
| `generate_image` with one image, `edit_image`, `remove_background`, `upscale_image`, `advanced_edit` | A start step (`0` of `1`) before the request and an end step (`1` of `1`, `1/1 images generated` for `generate_image` and `Finished` for the others) when it returns. The start step reads `Rendering with <model>`, naming the model that runs even when the call omits `model`; for `remove_background` it reads `Removing background` |
| `generate_video`, `edit_video` | Elapsed seconds every 10 seconds while the request is pending, with no total (`Rendering video (20s)`). The value always increases and stops before the result is sent |

Progress is best effort: a notification that cannot be sent is logged at debug level and never fails the tool. Tool results are the same with or without progress.

Cancellation: when the client cancels a call, or gives up on it after its own timeout and sends `notifications/cancelled`, the server cancels the tool and every request to Google it has in flight. A cancelled `batch_generate` writes no history entries for images that had not finished; images that finished before the cancellation stay in history. Requests that Google already received may still be billed. A file write already running in a worker thread when the call is cancelled or times out finishes in the background; the file appears under its output name only once it is complete.

Hosts differ in how progress interacts with their own timeouts. Some reset an idle window on each notification but keep a wall-clock timeout per server (Claude Code does this on stdio), so a very long video render can still hit that limit. The plugin sets that timeout above the server's own limits; see [Time limits](#time-limits).

## Time limits

Every tool that calls Google has two limits, so a stalled request cannot hang a call:

- **Per-attempt HTTP timeout.** Each wait within a request to Google (connecting, sending the request body, and each read of the response) gives up after this many seconds. It is not a limit on the total time of an attempt: a large upload or a response that arrives slowly in chunks can keep one attempt running longer. google-genai retries a timed-out attempt like a rate limit or a 5xx error, with exponential backoff (2, 4, 8, 16 seconds plus up to 1 second of jitter each, capped at 60 seconds).
- **Tool timeout.** FastMCP stops the whole tool after this many seconds. It is derived from the HTTP timeout: attempts × HTTP timeout + the backoff between attempts + 60 seconds for local work, rounded up to a whole minute. This covers the usual worst case, so a stalled request normally ends with the SDK's timeout message; the tool timeout is the hard upper bound and fires first when an attempt runs past the HTTP timeout while data is still moving.

| Tools | HTTP timeout per attempt | Attempts | Usual worst case of the retries | Tool timeout |
|-------|--------------------------|----------|---------------------------|--------------|
| `remove_background`, `batch_generate`, `analyze_image`, `extract_text`, `detect_objects`, `compare_images`, `evaluate_image`, `optimize_prompt` | 90 s (`PIXELFORGE_HTTP_TIMEOUT_SEC`) | 5 | 484 s | 600 s |
| `generate_image`, `edit_image`, `advanced_edit`, `upscale_image`, `generate_svg`, `decompose_layers`, `segment_objects` | 90 s; 300 s for long renders (4K/8K, direct upsampling, SVG, layers, multiple cutouts) | 5; 2 for long renders | 603 s | 720 s, or the 600 s row's limit when that is larger |
| `generate_video`, `edit_video` | 300 s (`PIXELFORGE_VIDEO_HTTP_TIMEOUT_SEC`) | 2 | 603 s | 720 s |
| Local tools (`transform_image`, templates, history, `estimate_cost`, `list_available_models`, `get_server_info`) | none | none | none | none |

Video requests are tried at most twice, because each attempt can run for minutes and may be billed. `batch_generate` runs its images in parallel, so one tool timeout covers the whole batch.

| Variable | Default | Range | Effect |
|----------|---------|-------|--------|
| `PIXELFORGE_HTTP_TIMEOUT_SEC` | `90` | 10-1800 | Per-attempt timeout for image, analysis, decision and prompt requests |
| `PIXELFORGE_VIDEO_HTTP_TIMEOUT_SEC` | `300` | 10-1800 | Per-attempt timeout for video requests |

Both are read once at startup and the tool timeouts follow them. A value that is not a number, or outside the range, is ignored with a warning in the server log. Raise them when large renders (4K, `gemini-3-pro-image`, `thinking_level="xhigh"`, long or 4K videos) time out; `get_server_info` reports the values in effect under `timeouts`.

A timed-out call returns an error result. When every attempt timed out, the message reads `Request to Google timed out: every attempt reached the per-attempt limit ...`; when the tool limit fires first, it reads `<tool> timed out after <n> s, the server's limit for this tool.` Both say that the request may still have been processed and billed: check the output directory before retrying. A file can still appear in the output directory after a tool timeout, because local work already running in a thread finishes on its own.

**Host timeouts.** A client's own tool timeout must be longer than the server's, or the client gives up first and cancels the call. The plugin sets 960 seconds, above the largest default tool timeout (720 s): `tool_timeout_sec: 960` for Codex (whose default is 300 seconds, shorter than one video attempt) and `timeout: 960000` (milliseconds) for Claude Code. The timeout variables are not passed through the plugin, so plugin installs use the defaults. In a manual configuration that raises the timeouts, raise the client's tool timeout to match, for example `tool_timeout_sec` in `~/.codex/config.toml` or `MCP_TOOL_TIMEOUT` (milliseconds) for Claude Code.

## Billed-call limits

The MCP specification asks servers to rate-limit tool invocations. PixelForge puts two limits on the tools that call Google and are billed (`generate_image`, `edit_image`, `remove_background`, `upscale_image`, `advanced_edit`, `batch_generate`, `generate_video`, `edit_video`, `analyze_image`, `extract_text`, `detect_objects`, `compare_images`, `evaluate_image`, `optimize_prompt`). Local tools and requests such as `tools/list` are never limited.

| Setting | Variable | Default | Effect |
|---------|----------|---------|--------|
| `limits.max_concurrent_billed_calls` | `PIXELFORGE_MAX_CONCURRENT_BILLED_CALLS` | `4` | Billed tool calls that run at once. A call that finds every slot taken waits up to 30 seconds for one, then fails |
| `limits.max_billed_units_per_minute` | `PIXELFORGE_MAX_BILLED_UNITS_PER_MINUTE` | `60` | Billed units admitted in any 60-second window |

`0` turns a limit off. Codex plugin installs forward both variables from the launching shell (`env_vars`); Claude Code and Cursor plugin installs use the defaults. The environment variables override the YAML file; a value that is not a whole number, or is negative, is ignored with a warning in the server log. The limits are read on every call. `get_server_info` reports them under `limits`.

A billed unit is one image, one analysis, evaluation or prompt call, or one second of video:

| Tool | Units per call |
|------|----------------|
| `generate_image` | `number_of_images` (1-4) |
| `batch_generate` | Number of prompts (1-10) |
| `generate_video` | `duration_seconds` (default 5) |
| `edit_video` | `duration_seconds` for `task="extend"`; 10 when not given (`edit` and `upscale` bill on the source clip, whose length is not known up front) |
| Every other billed tool | 1 |

Units are charged when a call is admitted, so a call that later fails validation or at Google still counts; a call that never runs because no slot came free gets its units back. The concurrency limit counts tool calls, not requests to Google: one `batch_generate` holds one slot while its images render in parallel, and its prompt count is what the unit budget sees. A long video render holds its slot for minutes, so several concurrent videos make other billed calls wait.

A refused call makes no request to Google and returns an error result (`isError: true`) with the usual payload plus a hint:

```json
{"success": false, "message": "Billed-unit limit reached: 58 of 60 units used in the last minute and generate_image needs 4. Retry in 23 s, or raise PIXELFORGE_MAX_BILLED_UNITS_PER_MINUTE.", "retry_after_seconds": 23}
```

The concurrency refusal reads `Concurrent billed-call limit reached: ...` with `retry_after_seconds: 30`. A single call that needs more units than the whole per-minute budget is refused with `retry_after_seconds: null`, since waiting cannot help; the key is present on every refusal. FastMCP's built-in rate-limiting middleware is not used: it fails every request type, `tools/list` included, with a JSON-RPC error rather than a tool result.

## Response caching

Clients on the 2026-07-28 protocol can cache list results (SEP-2549). The tool list and the server instructions are fixed for the life of the process, so PixelForge marks `tools/list` and `server/discover` results with `ttlMs: 3600000` and `cacheScope: "private"`: a client that turns on response caching may reuse them for up to an hour. The empty `prompts/list` and `resources/list` results carry the same hint. Clients on 2025-11-25 see no change, since the hint is not part of that protocol, and a restarted server (a new version, for example) is fetched again on the new connection. Which hosts honour the hint is up to each host.

## Parameter schemas

The `inputSchema` of every tool is built from the lists and limits in `src/pixelforge_mcp/utils/validation.py`, so the advertised values and the runtime checks cannot drift apart.

- **Closed sets** advertise an `enum` on the string (on the string branch of `anyOf` for optional parameters, so `null` stays valid). The tools keep accepting the letter-case variants their validators normalise, such as `"PNG"`, `"1k"`, `"BALANCED"` or `"X2"`; an unknown value is rejected with `Invalid input: <field>: <reason>`.
- **Numeric, list and object limits** advertise `minimum`/`maximum`, `minItems`/`maxItems` or `minProperties`/`maxProperties`. The tool's own checks enforce them, so a value outside a limit gets the usual `Invalid input` error result with the `{"success": false, "message": ...}` payload. The exception is `list_history` `limit` and `offset`, which have no input model: the MCP framework rejects them before the tool runs, as a plain-text error result.
- **`model`** is a free-form string on every tool, with the known IDs under `examples`. Deprecated aliases and retired IDs still reach the tool, which answers with the replacement model.
- `list_templates.category` and `list_history.tool_filter` are free-form strings.

Values rejected since the schemas were added: a `list_history` `limit` outside 1-100 or a negative `offset`; a `transform_image` watermark `position` outside the five anchors (it used to fall back to bottom-right), an `opacity` outside 0-1, a negative `radius` or `factor`, or a flip `direction` other than `horizontal` or `vertical` (other operations ignore `direction`); and a `generate_image` `safety_setting` other than `preset:strict`, `preset:relaxed` or `preset:none` (an unknown value used to send no safety settings at all); and a `batch_generate` `aspect_ratio` or `output_format` outside its list. `batch_generate` also checks every prompt with the `generate_image` rules (blank or over 2000 characters is rejected, and the message names `prompts[<i>]`) and rejects `quality` together with `model`, before any call to Google.

## Result schemas

Each tool registers `output_schema=result_schema("<tool>")`, built from its pydantic result model in `src/pixelforge_mcp/results.py` with every reference inlined, so `tools/list` advertises a specific `outputSchema` and validating clients (the Python MCP SDK, and so the FastMCP client) check each success against it. Handlers build the payload with `ok(<Model>(...))`; only the keys the handler sets are sent, so optional fields are absent rather than `null`.

| Result model | Tools | Main fields |
|--------------|-------|-------------|
| `ImageToolResult` | `generate_image`, `edit_image`, `remove_background`, `transform_image`, `upscale_image`, `advanced_edit` | `images[]` (`path`, `size_bytes`, `mime_type`), `details`, `grounding_sources`, `partial_failure`, `errors`, `model`, `image_size`, `method`, `operation`, `upscale_factor`, `source_size`, `output_size`, `edit_mode`, `mask_used` |
| `BatchResult` | `batch_generate` | `results[]` (`index`, `prompt`, `success`, `output_path`, `error`, `generation_id`), `total`, `succeeded`, `failed` |
| `VideoToolResult` | `generate_video`, `edit_video` | `video_path`, `video_uri`, `size_bytes`, `model`, `task`, `aspect_ratio`, `resolution`, `duration_seconds`, `source_video` |
| one model per tool | analysis, utility and history tools | `analysis`; `text`, `blocks[]`; `detections[]`, `count`; `comparison`; `answers{}`; `enhanced_prompt`; `templates[]`; `rendered_prompt`; `estimates[]`; `models[]`; `entries[]`; `entry`; `server`, `storage`, `backend` |

The image, batch and video models above also carry `generation_id`, the ID of the call's history entry, on successes and failures alike (see [Generation history](#generation-history)).

Every result has `success`, `message` and optional `warnings`; every other field is optional, so the `{"success": false, "message": ...}` failure payload also conforms, although failures are `isError` results that clients do not validate.

Deprecated for one minor release, kept until then: `output_path` on `transform_image`, `upscale_image` and `advanced_edit` (read `images[0].path`), the top-level `size_bytes` of `transform_image` (read `images[0].size_bytes`), and the flattened history keys of `get_generation_details` (read `entry`). The entry's own `success` is only under `entry`; the top-level `success` is the tool's.

A file the API client reported as written but that is missing on disk is reported, never dropped: single-output image and video tools fail with `Output file missing after a successful call: <path>`, a multi-image `generate_image` counts the image as failed (`errors`, `partial_failure`), and a `batch_generate` item fails with that message.

Lists parsed from model-generated JSON (OCR `blocks`, `detections`, decision `answers`) and lists read from local files (history entries, templates, the model catalogue) keep lenient item schemas: the fields the skills read are declared and any other key is allowed. A bare string where an object was expected becomes `{"text": ...}` (OCR) or `{"label": ...}` (detections).

### Resource links

With `PIXELFORGE_RESOURCE_LINKS=1` (also `true`, `yes` or `on`; off by default), the tools that save files add one `resource_link` content block per saved file after the JSON text block: `generate_image`, `edit_image`, `remove_background`, `transform_image`, `upscale_image`, `advanced_edit`, `batch_generate` (one per image that was saved), `generate_video` and `edit_video`. Each link carries the file's absolute `file://` URI, its file name as `name`, its `mimeType` (`image/png`, `image/jpeg`, `image/webp`, `video/mp4`) and its `size` in bytes. `structuredContent` and the advertised `outputSchema` are the same with the flag on or off, so the saved paths stay in `images[].path`, `results[].output_path` and `video_path`.

Failed and refused calls, tools that save no files, and a video that went only to a `gs://` `video_uri` get no links. The server lists no MCP resources, so a host that tries to fetch a link with `resources/read` gets "Resource not found"; the links help only hosts that open local files themselves. That is why the flag is off by default: check how your host handles `file://` links before turning it on. The flag is read on every call.

## Errors

A tool that fails returns an MCP error result with `isError: true`. The payload is `{"success": false, "message": "..."}`. Some tools add fields, such as `errors` on `generate_image`, `results` on `batch_generate` and `available_templates` on `apply_template`.

Arguments that fail a tool's own rules read `Invalid input: <field>: <reason>`. A list item names its position, as in `Invalid input: prompts[1]: Prompt cannot be empty`.

The MCP framework checks argument types before a tool runs. A wrong type or a missing required argument comes back as plain text with `isError: true`. That result has no structured content and no `success` field.

A partial success is not an error. A `generate_image` call with `partial_failure` returns `isError: false` and `success: true`. So does a `batch_generate` run that saved at least one image.

An unexpected server bug reaches the client as `Error calling tool '<name>'`. The details stay in the server log. The log goes to stderr at `server.log_level`. The default is `INFO`. Prompt text appears in it only at `DEBUG`. See [Optional: YAML Configuration File](#optional-yaml-configuration-file).

## Generation history

Every call of a tool that writes files (`generate_image`, `edit_image`, `remove_background`, `transform_image`, `upscale_image`, `advanced_edit`, `batch_generate`, `generate_video`, `edit_video`) is logged to `.pixelforge_history.json` in the output directory, and the result carries the entry's `generation_id`:

- **What is logged.** Successes and failures alike: a failed API call, a missing output file, invalid input, a taken `output_filename`, a billed-call refusal and a tool timeout each give an entry with `success: false` and the `error`. A multi-image `generate_image` with some failed images is a success whose `error` lists them. `batch_generate` logs one entry per prompt and puts its ID on each `results[]` item; it returns a top-level `generation_id` only when it stopped before any prompt ran. A cancelled call returns no result and is not logged, except the `batch_generate` prompts that finished before the cancellation. An argument FastMCP rejects before the tool runs (wrong type, missing or unknown) and an unexpected crash, which reaches the client only as `Error calling tool '<name>'`, are logged with `success: false` and the error too, but the client gets no `generation_id` for them; find them with `list_history`.
- **Entry fields.** `id` (32 hex characters), `timestamp` (ISO 8601 in UTC, `+00:00`), `tool`, `params` (the call's non-null arguments, prompt included), `success`, `output_paths` (saved files, or the `gs://` `video_uri` of a video stored only there), `model` and `error`.
- **Lookup.** `get_generation_details(generation_id)` returns the entry; an unknown ID is an error result. `list_history` pages newest first: `limit` 1-100 (default 20), `offset` 0 or more, optional `tool_filter`.
- **Retention.** Entries are kept until you delete the file; nothing expires. Analysis and utility tools are not logged.
- **Reliability.** Each save writes a temporary file in the output directory, flushes it to disk and renames it over the history file, so a crash never leaves a truncated file. A file that is not a JSON list is renamed to `.pixelforge_history.json.corrupt-<UTC time>` and kept, and a new history starts; a list with items that are not objects is renamed the same way and its entries are carried over. A file that cannot be read for another reason (such as permissions), or a corrupt file that cannot be renamed, is left in place and never saved over: the server logs a warning, keeps new entries in memory and writes them once the file can be read again. A failed save only logs a warning: the entry stays readable in the running server and is written with the next save.
- **Several servers.** The file is re-read when it changes, and each save merges it with the server's own new entries, so servers that share one output directory keep each other's entries. Two saves that land at the same instant can still drop one entry; give each server its own `PIXELFORGE_OUTPUT_DIR` when that matters.

## Troubleshooting

**"Command not found: pixelforge-mcp"**

Ensure the pipx bin directory is in your PATH:

```bash
export PATH="$HOME/.local/bin:$PATH"

# Add to shell profile for persistence
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.zshrc
```

**"Invalid API key" or "Authentication failed"**

- Verify your key at [Google AI Studio](https://aistudio.google.com/apikey)
- Ensure Gemini API access is enabled on the key
- Check the environment variable is set: `echo $GOOGLE_API_KEY`
- Using a service account? An API key variable set anywhere in the environment takes precedence. Unset it or set `GOOGLE_GENAI_USE_VERTEXAI=true`

**"Publisher model ... was not found" (Vertex AI)**

- With a regional location in the message, the request went to a regional Vertex AI endpoint. The current Gemini image and text models are served from the global endpoint: set `GOOGLE_CLOUD_LOCATION=global` (the default) or remove a regional override
- With `locations/global` in the message, the model ID is unknown or retired on Vertex AI (`list_available_models` lists current IDs), or the project cannot access it yet
- The same 404 is returned for retired Imagen model IDs, which PixelForge no longer calls

**"Rate limit exceeded" or "Permission denied"**

- The message carries Google's own text. A quota `limit: 0` or "has not been used in project ... or it is disabled" is a project setup limit, not a model problem
- Enable the Vertex AI API (or the Generative Language API for an API key), grant `roles/aiplatform.user`, or request a quota increase

**"No credentials found"**

- Set an API key, or `GOOGLE_CLOUD_PROJECT` with Application Default Credentials (see [Vertex AI backend](#vertex-ai-backend))

**MCP server not connecting**

- Claude Code: Check `~/.claude.json` for correct configuration
- Claude Desktop: Check `~/Library/Application Support/Claude/claude_desktop_config.json`
- Codex: Check `~/.codex/config.toml` for correct configuration
- Cursor: Check `.cursor/mcp.json` for correct configuration
- VS Code: Verify MCP settings via `code --list-mcp`
- Windsurf: Check `~/.codeium/windsurf/mcp_config.json` for correct configuration
- Verify installation: `pipx list | grep pixelforge`

**Updating to a new version**

```bash
pipx upgrade pixelforge-mcp
```
