[![PyPI version](https://img.shields.io/pypi/v/pixelforge-mcp)](https://pypi.org/project/pixelforge-mcp/)
[![Python versions](https://img.shields.io/pypi/pyversions/pixelforge-mcp)](https://pypi.org/project/pixelforge-mcp/)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)

# PixelForge MCP

<!-- mcp-name: io.github.Tehnolabs/pixelforge-mcp -->

<p align="center">
  <img src="https://raw.githubusercontent.com/Tehnolabs/pixelforge-mcp/main/docs/assets/hero.png" alt="PixelForge MCP" width="600">
</p>

PixelForge MCP lets an AI agent create, edit, analyze and transform images and video. It uses Google's Gemini models and works with any MCP client.

## Features

- Generate images from text, with quality presets and transparent backgrounds.
- Edit images with prompts, masks, inpainting, outpainting and style transfer.
- Remove backgrounds, upscale, and split an image into layers or cutouts.
- Create editable, layered SVG files.
- Generate and edit short videos with audio.
- Describe images, read their text, detect objects, compare them and score them.
- Transform images on your machine. Crop, resize, rotate, blur or watermark them with no API call.
- Estimate cost before you generate, and browse a library of prompt templates.
- Keep a history of every generation.
- Save the prompt and model inside each image file as metadata.
- Run on a Gemini API key or on Vertex AI.

## Quick Start

You need Python 3.11 or newer. You also need a [Google API key](https://aistudio.google.com/apikey) or a Google Cloud project with Vertex AI. See [Authentication](#authentication).

### Install

In Claude Code, Codex or Cursor, install the plugin. It starts the server for you and adds workflow skills. It needs [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
# Claude Code
/plugin install pixelforge --marketplace Tehnolabs/pixelforge-mcp

# Codex
codex plugin marketplace add Tehnolabs/pixelforge-mcp && codex plugin add pixelforge@pixelforge

# Cursor: Customize -> From GitHub Repository -> https://github.com/Tehnolabs/pixelforge-mcp
```

The [plugin README](plugins/pixelforge/README.md) lists the credentials each client needs and the skills it adds.

For any other client, install the server with pipx:

```bash
pipx install pixelforge-mcp
```

### Configure

PixelForge is a stdio server. Any MCP client can run the `pixelforge-mcp` command. These examples use a Gemini API key.

Claude Code:

```bash
claude mcp add pixelforge --scope user -e GOOGLE_API_KEY="your-key" -- pixelforge-mcp
```

Codex:

```bash
codex mcp add pixelforge --env GOOGLE_API_KEY="your-key" -- pixelforge-mcp
```

Claude Desktop, Cursor and Windsurf read the same JSON. Add it to the file for your client:

- Claude Desktop: `~/Library/Application Support/Claude/claude_desktop_config.json`
- Cursor: `.cursor/mcp.json`
- Windsurf: `~/.codeium/windsurf/mcp_config.json`

```json
{
  "mcpServers": {
    "pixelforge": {
      "command": "pixelforge-mcp",
      "env": {
        "GOOGLE_API_KEY": "your-key"
      }
    }
  }
}
```

Restart Claude Desktop after you save its file. The [configuration guide](docs/configuration.md#client-configuration) also covers Kiro, VS Code and other clients.

### Use

Ask your agent to generate, edit or analyze an image. The tools appear when the server connects.

## Authentication

PixelForge talks to Google through one of two backends. Every tool works on both.

**Gemini API key.** Set `GOOGLE_API_KEY`. The server also reads `GOOGLE_GENERATIVE_AI_API_KEY` and `GEMINI_API_KEY`. You can create a key in [Google AI Studio](https://aistudio.google.com/apikey).

**Vertex AI.** Set `GOOGLE_CLOUD_PROJECT` and give the server [Application Default Credentials](https://cloud.google.com/docs/authentication/application-default-credentials). The usual choice is a service account key file. Point `GOOGLE_APPLICATION_CREDENTIALS` at it. The account needs the Vertex AI User role. The [configuration guide](docs/configuration.md#use-a-service-account-instead-of-an-api-key) walks through the setup. Keep the key file out of version control.

If you set both an API key and a project, the key wins. Set `GOOGLE_GENAI_USE_VERTEXAI=true` to use Vertex AI anyway. Call `get_server_info` to see which backend is active.

## File access

Every tool writes to one output directory. The default is `generated_images` in the server's working directory. Set `PIXELFORGE_OUTPUT_DIR` to change it.

To limit where input files can come from, set `PIXELFORGE_ALLOWED_INPUT_DIRS`.

A call fails if `output_filename` already exists. Pass `overwrite=true` to replace the file.

Input images must be PNG, JPEG or WEBP files. The [configuration guide](docs/configuration.md#file-access) lists the size limits and the other file settings.

## Tools

Each tool lists its parameters and limits in its MCP `inputSchema`. Tools that call Google are billed. PixelForge limits how many billed calls run at once and how many it accepts per minute. See [Billed-call limits](docs/configuration.md#billed-call-limits).

### Generation and editing

| Tool | What it does |
|------|--------------|
| `generate_image` | Create images from text |
| `batch_generate` | Create several images in parallel |
| `edit_image` | Change an image with a text prompt |
| `advanced_edit` | Inpaint, outpaint, swap a background, transfer a style or make a product shot |
| `remove_background` | Cut out the subject on a transparent background |
| `upscale_image` | Increase the resolution of an image |
| `generate_svg` | Create a layered, editable SVG |
| `decompose_layers` | Split an image into layers |
| `segment_objects` | Extract named objects as transparent cutouts |
| `transform_image` | Crop, resize, rotate, flip, blur, sharpen, grayscale or watermark an image. Runs locally. |

### Video

| Tool | What it does |
|------|--------------|
| `generate_video` | Create a video with audio from text or images |
| `edit_video` | Edit, extend or upscale a video |

### Analysis

| Tool | What it does |
|------|--------------|
| `analyze_image` | Describe an image |
| `extract_text` | Read the text in an image |
| `detect_objects` | Find objects and their bounding boxes |
| `compare_images` | Compare several images |
| `evaluate_image` | Answer a yes or no question, pick a choice or give a score |

### Utility and history

| Tool | What it does |
|------|--------------|
| `optimize_prompt` | Improve a prompt before you generate |
| `estimate_cost` | Estimate what a call will cost |
| `list_templates` | Browse the prompt templates |
| `apply_template` | Fill a template with your subject |
| `list_available_models` | Show the available models, their sizes and their prices |
| `get_server_info` | Show the server settings and the active backend |
| `list_history` | Browse past generations, newest first |
| `get_generation_details` | Look up one generation by its ID |

Every tool that writes files logs the call and returns a `generation_id`. See [Generation history](docs/configuration.md#generation-history).

## Models

Every tool has a default model. Pass `model` to use another one. Call `list_available_models` for the available models, the sizes each one supports and their prices.

For images, you can skip the model and pick a quality preset instead:

```
generate_image(prompt="...", quality="fast")
generate_image(prompt="...", quality="balanced")
generate_image(prompt="...", quality="quality")
```

Every image model makes common ratios such as `1:1`, `16:9`, `9:16`, `4:3` and `3:2`. Some models also make panoramic ratios such as `4:1`. Other models render a standard shape instead. A tool rejects an image size that its model cannot make.

## Troubleshooting

**"Invalid API key"**: Check the key in [Google AI Studio](https://aistudio.google.com/apikey). If you meant to use a service account, an API key anywhere in the environment takes precedence. Unset it, or set `GOOGLE_GENAI_USE_VERTEXAI=true`.

**"No credentials found"**: Set an API key. Or set `GOOGLE_CLOUD_PROJECT` and provide Application Default Credentials.

**"Command not found: pixelforge-mcp"**: Add the pipx bin directory to your `PATH`:

```bash
export PATH="$HOME/.local/bin:$PATH"
```

**"timed out"**: The request may still have been billed. Check the output directory before you retry. For large renders or long videos, raise `PIXELFORGE_HTTP_TIMEOUT_SEC` or `PIXELFORGE_VIDEO_HTTP_TIMEOUT_SEC`. Raise your client's tool timeout as well.

**"Rate limit exceeded" or "Permission denied"**: The message carries Google's own text. These errors usually come from the project setup. Enable the Vertex AI API. With an API key, enable the Generative Language API instead. Grant the `roles/aiplatform.user` role. Or ask Google for more quota.

The [configuration guide](docs/configuration.md#troubleshooting) covers more errors, including the Vertex AI "Publisher model not found" error and the billed-call limits.

## Documentation

- [Configuration guide](docs/configuration.md): setup, settings and reference
- [Plugin for Claude Code, Codex and Cursor](plugins/pixelforge/README.md)
- [Plugin design record](docs/adr/004-agent-plugins-and-skills.md)
- [`server.json`](server.json): the entry in the official [MCP Registry](https://registry.modelcontextprotocol.io)
- [Changelog](CHANGELOG.md)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development setup, code standards and pull request rules.

## License

[AGPL-3.0](LICENSE)

## Acknowledgments

Built with [FastMCP](https://github.com/jlowin/fastmcp), [Pydantic](https://docs.pydantic.dev/) and [google-genai](https://github.com/googleapis/python-genai).

## Author

Ahmed Al-Eryani @ Tehnolabs

---

**PixelForge MCP** - Forging pixels with AI
