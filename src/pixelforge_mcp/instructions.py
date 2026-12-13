"""Server instructions returned in the server/discover result (2026-07-28)
or the initialize result (earlier revisions).

Hosts load this text at session start, before any tool description, so it
carries the routing rules that keep an agent from wasting calls. Keep it
under 4,096 characters: some hosts truncate longer instructions. Model IDs
and enum values here are checked against ``validation`` by the unit tests.
"""

SERVER_INSTRUCTIONS = """\
PixelForge generates, edits, analyzes and transforms images and video with \
Google Gemini models. Tools write files to the output directory and return \
their paths; work with the saved paths rather than inline image data.

Tool selection:
- New image from text: generate_image. quality="fast" for drafts \
(gemini-3.1-flash-lite-image, 1K only), "balanced" for most work \
(gemini-nano-banana-3, the default), "quality" for brand assets \
(gemini-3-pro-image at 2K). Set model only when no preset fits; quality and \
model are mutually exclusive. gemini-nano-banana-3 supports background \
("auto", "opaque", "transparent" RGBA PNG), 8K, custom_dimensions (WxH \
512x512-2048x2048), thinking_level ("minimal", "medium", "high"), grounding \
("web" or "web_and_image"), and reference_video (local video or YouTube URL); \
gemini-nano-banana-2.1 stays active for 1K-4K; gemini-3.1-flash-image is \
deprecated (kept for 0.5K).
- Layered SVG, layers and cutouts (gemini-nano-banana-3): generate_svg for \
editable layered SVGs (T2SVG or I2SVG + PNG preview); decompose_layers to \
split a scene into 3-6 registered PNG layers (Layer 0 inpainted background + \
transparent foregrounds); segment_objects to extract 1-6 named subjects onto \
transparent RGBA PNGs (with optional markup_image_path for crowded scenes).
- Change an existing image: transform_image for exact geometry (crop, resize, \
rotate, flip, blur, sharpen, grayscale, watermark); edit_image for prompt \
edits (supports background="transparent" on NB3); advanced_edit for \
inpaint_removal, inpaint_insertion, outpaint, background_swap, style_transfer \
and product_image (mask_mode="hard" on NB3 for binary PNG masks preserving \
unmasked pixels up to 2K, or "soft" default); remove_background returns true \
RGBA transparency on NB3 (transparent=false for flat white or JPEG); \
upscale_image uses native direct upsampling up to 8K on NB3 (8K needs >=2K \
input; older models re-render up to 4K).
- Video + stereo audio: generate_video (3-15s MP4 at 360p/720p/1080p/4K, \
16:9 or 9:16, text/frame interpolation/up to 6 reference_images) and \
edit_video (task="edit", "extend" 3-10s up to 30s, or "upscale") via \
gemini-omni-1.2-flash (replaces retired Veo models).
- Understand an image: analyze_image (custom prompt, optional grounding), \
extract_text (OCR), detect_objects (bounding boxes), compare_images (2-10 \
images), evaluate_image (calibrated noul/choice/score QA via \
gemini-decision-1, Gemini API v1beta only; on Vertex AI use \
gemini-4-hydrogen). Analysis defaults to gemini-3.5-flash-lite; use \
gemini-3.6-flash or gemini-4-hydrogen for daily work, gemini-4-neon or \
gemini-3.8-flash for dense OCR/diagrams, gemini-4-carbon for deepest \
reasoning, and thinking_level (minimal, low, medium, high, xhigh per model).
- Plan: optimize_prompt, list_templates, apply_template, estimate_cost, \
list_available_models for current capabilities and prices, get_server_info.

Rules that avoid wasted calls:
- Ratios & sizes: 1:1, 3:2, 2:3, 3:4, 4:3, 4:5, 5:4, 9:16, 16:9, 21:9; \
panoramic 1:4, 4:1, 1:8, 8:1 need NB3, NB2.1 or 3.1-flash-image. image_size: \
1K (default), 2K, 4K, 8K (NB3 only); 0.5K only on gemini-3.1-flash-image; \
gemini-3.1-flash-lite-image is 1K only. For exact web sizes (1200x630), use \
custom_dimensions on NB3 or generate nearest ratio + transform_image.
- Transparency: never write "checkerboard", "white background", or "solid \
background" when background="transparent"; JPEG is rejected with transparency.
- Text in images: quote exact copy first; prefer NB3/2K or gemini-3-pro-image \
(or generate_svg for live text); verify with extract_text.
- Cost: every call is billed. Check estimate_cost or list_available_models \
before large batches, multi-layer splits, or 8K renders.

Credentials: API key (GOOGLE_API_KEY, GOOGLE_GENERATIVE_AI_API_KEY or \
GEMINI_API_KEY) selects Gemini API; GOOGLE_CLOUD_PROJECT + ADC selects Vertex \
AI (key wins unless GOOGLE_GENAI_USE_VERTEXAI=true). On auth/quota/404 errors \
call get_server_info instead of retrying.
"""

MAX_INSTRUCTIONS_CHARS = 4096
