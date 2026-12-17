# ADR-006: Gemini Nano Banana 3, Native Alpha/Layers/SVG/Masks, and Argon Deprecation

**Date:** 2026-12-13
**Status:** Accepted
**Deciders:** Project maintainers

## Context

On December 8, 2026, Google released **Gemini Nano Banana 3** (`gemini-nano-banana-3`) to General Availability on both the Gemini Developer API and Vertex AI (`locations/global`), accompanied by `google-genai >= 3.8.0` (and `3.9.0` on December 9). Key model and lifecycle changes since ADR-005:

1. **Flagship image capabilities at unchanged 1K–4K pricing.** `gemini-nano-banana-3` matches `gemini-nano-banana-2.1` pricing at 1K ($0.0336), 2K ($0.0504), and 4K ($0.113) while adding:
   - **Native RGBA alpha transparency** (`ImageConfig.background = AUTO | OPAQUE | TRANSPARENT`), producing true 4-channel RGBA PNGs and preserving alpha across edits (`image/jpeg` returns HTTP 400 with `TRANSPARENT`).
   - **8K output (~67 MP, $0.3402)** and **custom `WIDTHxHEIGHT` pixel dimensions** (~`512x512` to ~`2048x2048`, 0.26–4.2 MP, `1:8` to `8:1`, mutually exclusive with `aspect_ratio`).
   - **Direct upsampling** (`ImageConfig.task = UPSCALE`, targets `2K`/`4K`/`8K`, image-only input, exact aspect-ratio preservation, zero thinking tokens billed; `8K` requires a >=2K input).
   - **Hard binary PNG mask editing** (`Part.image_metadata.reference_type = BASE_IMAGE | MASK`, lossless binary PNG mask matching EXIF-oriented dimensions of an opaque base image up to 2K).
   - **Editable layered SVG generation** (`ImageConfig.task = SVG_LAYERING`, T2SVG and I2SVG returning `[image/svg+xml, image/png]` with live `<text>`, `<g>` groups, embedded raster plates capped at 2K, and a free composite PNG preview).
   - **Raster layer decomposition** (3–6 full-canvas registered PNG layers in one request: Layer 0 opaque inpainted background + Layers 1..N transparent RGBA foregrounds) and **object segmentation** (1–6 RGBA cutouts with optional visual markup).
2. **Breaking API differences on Nano Banana 3.**
   - `temperature`, `topP`, `topK`, `seed`, and `logprobs` return HTTP 400 `INVALID_ARGUMENT` on `generateContent`; `thinking_level` (`minimal`, `medium`, `high`) replaces them.
   - Core 1K–4K works on default `v1`, while all new NB3 fields (`background`, `task`, `8K`, custom `WIDTHxHEIGHT`, `Part.image_metadata`) require `v1beta` on the Gemini Developer API (Vertex AI serves them on `v1` at `locations/global`).
   - `ImageConfig.image_output_options` is Vertex-only in `google-genai` (`_ImageConfig_to_mldev` rejects it).
   - Heavy tasks (4K/8K, direct upsampling, layered SVG, multi-layer decomposition) can take several minutes and require >=300 s HTTP timeouts.
   - Interim thought parts (`part.thought == True`) must be filtered out when extracting output images, and `image/svg+xml` parts must never be decoded with Pillow.
   - As of December 12, 2026, Interactions API `task="upscale"` skips non-standard aspect-ratio restoration whereas `generateContent` `task="UPSCALE"` restores it accurately.
3. **Model deprecations.** `gemini-4-argon` was deprecated on December 1, 2026 and auto-routes to `gemini-4-carbon` effective December 15, 2026. `gemini-3.6-flash` and `gemini-3.8-flash` standard token rates double on January 1, 2027 to match `gemini-4-hydrogen`. `gemini-decision-1` remains Gemini Developer API `v1beta` only.

## Decision

### 1. Promote `gemini-nano-banana-3` to the default image model and raise `google-genai` floor to `>=3.9.0,<4.0.0`

`DEFAULT_MODEL`, `ImagenConfig.default_model`, and `QUALITY_PRESETS["balanced"]` switch from `gemini-nano-banana-2.1` to `gemini-nano-banana-3` (same $0.0336 1K price; `gemini-nano-banana-2.1` remains active and selectable). `google-genai` is raised to `>=3.9.0,<4.0.0` in `pyproject.toml` and `ci/constraints-min.txt`.

### 2. Per-call `GenerateContentConfig.http_options` instead of a third SDK client

Rather than adding a third cached `genai.Client`, `ImagenAPIClient._nb3_http_options(long_timeout=...)` attaches per-call `HttpOptions` onto `GenerateContentConfig`, setting `api_version="v1beta"` on the Gemini Developer API (`None` on Vertex AI) and `timeout=300s` / `attempts=2` for heavy tasks (`4K`/`8K`, direct upsampling, SVG layering, layer decomposition, multi-object segmentation). `LONG_IMAGE_TOOLS` (`generate_image`, `edit_image`, `advanced_edit`, `upscale_image`, `generate_svg`, `decompose_layers`, `segment_objects`) receive `video_tool_timeout_sec` (720 s, safely inside the 960 s plugin host timeout).

### 3. Omit `temperature` on NB3 and filter `part.thought` strictly

`_generate_via_sdk` and `edit` omit `temperature` for `NO_TEMPERATURE_MODELS` (`{"gemini-nano-banana-3"}`) and emit a non-fatal warning only when a caller explicitly passed a non-default temperature. `_extract_images` and `_extract_svg_and_preview` skip parts with `getattr(part, "thought", None) is True` (using identity comparison so `unittest.mock.Mock` objects stay safe).

### 4. Upgrade existing tools in place where semantics align

- `generate_image` and `edit_image` gain `background` (`auto`/`opaque`/`transparent`, NB3-only; rejects `transparent` + `jpeg`); `generate_image` also gains `8K` and `custom_dimensions` (kept separate from `image_size` so `image_size` retains its strict JSON Schema enum).
- `remove_background` switches to true RGBA alpha transparency by default on `gemini-nano-banana-3` (`transparent=True`), with `transparent=False` preserving the legacy flat-white path for JPEG output or earlier models.
- `upscale_image` uses `generateContent` direct upsampling (`task="UPSCALE"`, `2K`/`4K`/`8K`, image-only, no `aspect_ratio`) on `gemini-nano-banana-3` (avoiding the Interactions API aspect-ratio bug), failing fast with actionable guidance when `8K` is requested on a sub-2K input instead of silently double-billing. Earlier models keep the generative fallback.
- `advanced_edit` adds `mask_mode` (`"soft"` default for backward compatibility and edits >2K; `"hard"` for NB3 `Part.image_metadata` binary PNG masks with pre-API Pillow validation of PNG format, EXIF-oriented dimensions, base opacity, resolution bounds, and non-empty white pixels).

### 5. Add three dedicated NB3 tools for distinct output shapes and billing

- `generate_svg` (`SvgToolResult` with `svg_path`, `preview_image`, `svg_fallback_only`): writes `image/svg+xml` bytes directly without Pillow and supports both T2SVG and I2SVG. `HistoryMiddleware` and `ResourceLinkMiddleware` recognize `svg_path` with MIME type `image/svg+xml`.
- `decompose_layers` (`ImageToolResult` with `images[]`, `layer_count`): requests 2–5 named foreground elements (3–6 layers total including Layer 0 opaque background), leaves `background` unset (`AUTO`), and charges `len(layers) + 1` units in `guard.py`.
- `segment_objects` (`ImageToolResult` with `images[]`, `object_count`): isolates 1–6 named subjects onto transparent RGBA PNGs (`background="TRANSPARENT"`), with `placement` (`canvas_aligned` / `centered`) and optional `markup_image_path`, charging `len(objects)` units in `guard.py`.

### 6. Deprecate `gemini-4-argon` and keep out-of-scope modalities excluded

`gemini-4-argon` moves out of active `ANALYSIS_MODELS` into `DEPRECATED_ANALYSIS_ALIASES["gemini-4-argon"] = "gemini-4-carbon"` so existing callers keep working with a warning. Real-time audio/world models released in late 2026 (`gemini-4-live`, `gemini-4-live-translate`, `gemini-transcribe-1`, `genie-4`) remain out of scope per ADR-005.
