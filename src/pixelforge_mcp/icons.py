"""Brand icon definitions for the PixelForge MCP server and tools.

The server advertises the full set (two PNGs and an SVG). Tools carry one
32x32 PNG only, because ``tools/list`` repeats every tool icon on each
session and the server icons alone serialize to about 27 KB.
"""

import base64
from pathlib import Path
from typing import List

from mcp.types import Icon

WEBSITE_URL = "https://github.com/Tehnolabs/pixelforge-mcp"

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"


def _data_uri(filename: str, mime_type: str) -> str:
    raw = (_ASSETS_DIR / filename).read_bytes()
    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _png_icon(filename: str, size: int) -> Icon:
    return Icon(
        src=_data_uri(filename, "image/png"),
        mime_type="image/png",
        sizes=[f"{size}x{size}"],
    )


def _build_server_icons() -> List[Icon]:
    # PNGs first: clients that render icons must support PNG, SVG is optional.
    return [
        _png_icon("icon-64.png", 64),
        _png_icon("icon-128.png", 128),
        Icon(
            src=_data_uri("icon.svg", "image/svg+xml"),
            mime_type="image/svg+xml",
            sizes=["any"],
        ),
    ]


SERVER_ICONS: List[Icon] = _build_server_icons()

# One small PNG per tool. The SVG stays on the server only: consumers are told
# to take precautions with SVG, which can carry script.
TOOL_ICONS: List[Icon] = [_png_icon("icon-32.png", 32)]
