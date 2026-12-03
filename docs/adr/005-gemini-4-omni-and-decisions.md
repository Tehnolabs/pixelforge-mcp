# ADR-005: Gemini 4 Multimodal Analysis, Decision 1 Visual QA, and Omni 1.2 Flash Video

**Date:** 2026-11-29
**Status:** Accepted
**Deciders:** Project maintainers

## Context

Between October and November 2026, Google shipped these major changes across the Gemini API, Vertex AI (`global`), and the `google-genai` Python SDK:

1. **SDK API-version split.** A new major release of `google-genai` switched the Gemini Developer API default from `v1beta` to `v1` and replaced its HTTP transport with `httpx2`. While `models.generateContent` (including `ImageConfig`, `ThinkingConfig`, and `SearchTypes` Web + Image Search grounding) is served on `v1`, newer surfaces — `decisions.create` (`models:evaluateDecisions`) and `interactions.create` — are served on `v1beta` on the Gemini Developer API and `v1beta1` (`locations/global`) on Vertex AI.
2. **Gemini 4 multimodal text/vision family.** `gemini-4-hydrogen`, `gemini-4-neon`, `gemini-4-argon`, and `gemini-4-carbon` (plus `gemini-3.6-flash`) reached General Availability on both backends. On Gemini 3.5+, 3.8, and 4 text models, sampling parameters (`temperature`, `top_p`, `top_k`) are deprecated, `thinking_budget` returns HTTP 400 on Gemini 4, and `thinking_level="minimal"` returns HTTP 400 on Gemini 3.8 Flash and all Gemini 4 models (`hydrogen` and `neon` add `thinking_level="xhigh"`).
3. **Structured visual decisions (`gemini-decision-1`).** Released GA on November 11, 2026 on the Gemini Developer API (`v1beta`), `gemini-decision-1` evaluates 1–100 batched `noul` (boolean), `choice` (categorical), and `score` (ordered rubric) questions over shared image/text context in a single pass with calibrated `confidence` and `probabilities` at $0.10 per 1M input tokens and zero output-token billing. It is not yet served on Vertex AI.
4. **Unified video + audio (`gemini-omni-1.2-flash`).** Released GA on November 5, 2026 across both the Gemini Developer API and Vertex AI (`global`) via `client.aio.interactions.create`, `gemini-omni-1.2-flash` replaces the shut-down Veo (`veo-2.0-*`, `veo-3.0-*`, `veo-3.1-*`) `models.generate_videos` long-running operation endpoints with stateless single-call MP4 + stereo audio generation and editing.

## Decision

### 1. Per-surface API version routing in `ImagenAPIClient`

`ImagenAPIClient` keeps the SDK's default `v1` endpoint for `models.generate_content` calls on the Gemini Developer API, and routes `client.aio.decisions.create` and `client.aio.interactions.create` through `_beta_api_version()`:

- `BACKEND_GEMINI_API` passes `api_version="v1beta"`.
- `BACKEND_VERTEX_AI` passes `api_version=None`, preserving the SDK's Vertex `v1beta1/projects/{project}/locations/{location}` URL prefix.

### 2. Tiered analysis lineup with pre-API `thinking_level` validation

`gemini-3.5-flash-lite` remains the default analysis and prompt-optimization model so existing callers see no surprise cost increase. Callers can escalate per request to `gemini-3.6-flash`, `gemini-3.8-flash`, `gemini-4-hydrogen`, `gemini-4-neon`, `gemini-4-argon`, or `gemini-4-carbon`, and pass `thinking_level` (`minimal`, `low`, `medium`, `high`, `xhigh`). `MODEL_THINKING_LEVELS` in `validation.py` rejects unsupported `(model, thinking_level)` pairs (such as `minimal` on Gemini 4 or `xhigh` on Carbon/Argon) before any API call is made, and `_call_text_model` omits `temperature`.

### 3. `evaluate_image` with explicit Vertex AI guard

`evaluate_image` exposes `gemini-decision-1` (`noul`, `choice`, `score`) as a dedicated read-only QA tool rather than overloading `analyze_image`, because its input schema (`questions` map with typed `criteria`) and output schema (calibrated probability distributions rather than prose) are structurally distinct. When `ImagenAPIClient.backend == "vertex_ai"`, `evaluate_image` fails fast without an HTTP round-trip and directs the caller to `analyze_image` or `compare_images` with `model="gemini-4-hydrogen"` until Google enables `gemini-decision-1` on Vertex AI.

### 4. Stateless `generate_video` and `edit_video` via Interactions API

`generate_video` (`text_to_video`, `image_to_video`, two-frame interpolation, and `reference_to_video` with up to 6 reference images) and `edit_video` (`edit`, `extend`, `upscale`) call `client.aio.interactions.create` with `store=False` so no server-side interaction state is retained on Google's servers. Inline MP4 bytes are written directly into PixelForge's configured output directory and logged to `GenerationHistory`, matching the file-path contract of `generate_image`; Vertex AI callers may optionally pass `gcs_uri` (`delivery="uri"`). Retired `veo-*` model IDs return an explicit migration error naming `gemini-omni-1.2-flash`.

### 5. Explicit modality boundaries

Interactive WebRTC world streaming (`genie-4`) and standalone speech/music models (`lyria-3.5`, `gemini-3.8-flash-tts`, `gemini-3.5-transcribe`, `gemini-3.8-live`) remain out of scope for PixelForge, keeping the server focused on file-based visual media generation, editing, and inspection.
