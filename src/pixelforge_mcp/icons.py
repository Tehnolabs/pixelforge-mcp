"""Brand icon definitions for the PixelForge MCP server and tools."""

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


def _build_icons() -> List[Icon]:
    return [
        Icon(
            src=_data_uri("icon-64.png", "image/png"),
            mime_type="image/png",
            sizes=["64x64"],
        ),
        Icon(
            src=_data_uri("icon-128.png", "image/png"),
            mime_type="image/png",
            sizes=["128x128"],
        ),
        Icon(
            src=_data_uri("icon.svg", "image/svg+xml"),
            mime_type="image/svg+xml",
            sizes=["any"],
        ),
    ]


SERVER_ICONS: List[Icon] = _build_icons()
