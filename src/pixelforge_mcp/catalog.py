"""One table of every registered tool: its group, billing and history.

``get_server_info`` builds its tool listing from this table, and each tool's
FastMCP tags come from it, so the advertised catalogue cannot drift from the
registered tools. A unit test fails when a tool is registered without an
entry here, or an entry names no registered tool.
"""

from typing import Dict, List, NamedTuple


class ToolInfo(NamedTuple):
    """Catalogue facts about one tool."""

    group: str
    """One of TOOL_GROUPS; also the tool's group tag."""
    billed: bool
    """True when the tool calls Google and is billed per call."""
    writes_history: bool
    """True when every call, success or failure, is logged to the history
    and returns a generation_id (see HistoryMiddleware in server.py)."""
    writes_files: bool = False
    """True when a successful run saves image or video files."""


TOOL_GROUPS = ("generation", "video", "analysis", "utility", "history")

TOOL_CATALOG: Dict[str, ToolInfo] = {
    "generate_image": ToolInfo(
        "generation", billed=True, writes_history=True, writes_files=True
    ),
    "edit_image": ToolInfo(
        "generation", billed=True, writes_history=True, writes_files=True
    ),
    "remove_background": ToolInfo(
        "generation", billed=True, writes_history=True, writes_files=True
    ),
    "transform_image": ToolInfo(
        "generation", billed=False, writes_history=True, writes_files=True
    ),
    "upscale_image": ToolInfo(
        "generation", billed=True, writes_history=True, writes_files=True
    ),
    "advanced_edit": ToolInfo(
        "generation", billed=True, writes_history=True, writes_files=True
    ),
    "generate_svg": ToolInfo(
        "generation", billed=True, writes_history=True, writes_files=True
    ),
    "decompose_layers": ToolInfo(
        "generation", billed=True, writes_history=True, writes_files=True
    ),
    "segment_objects": ToolInfo(
        "generation", billed=True, writes_history=True, writes_files=True
    ),
    "batch_generate": ToolInfo(
        "generation", billed=True, writes_history=True, writes_files=True
    ),
    "generate_video": ToolInfo(
        "video", billed=True, writes_history=True, writes_files=True
    ),
    "edit_video": ToolInfo(
        "video", billed=True, writes_history=True, writes_files=True
    ),
    "analyze_image": ToolInfo("analysis", billed=True, writes_history=False),
    "extract_text": ToolInfo("analysis", billed=True, writes_history=False),
    "detect_objects": ToolInfo("analysis", billed=True, writes_history=False),
    "compare_images": ToolInfo("analysis", billed=True, writes_history=False),
    "evaluate_image": ToolInfo("analysis", billed=True, writes_history=False),
    "optimize_prompt": ToolInfo("utility", billed=True, writes_history=False),
    "list_templates": ToolInfo("utility", billed=False, writes_history=False),
    "apply_template": ToolInfo("utility", billed=False, writes_history=False),
    "estimate_cost": ToolInfo("utility", billed=False, writes_history=False),
    "list_available_models": ToolInfo("utility", billed=False, writes_history=False),
    "get_server_info": ToolInfo("utility", billed=False, writes_history=False),
    "list_history": ToolInfo("history", billed=False, writes_history=False),
    "get_generation_details": ToolInfo("history", billed=False, writes_history=False),
}


def tool_tags(name: str) -> set[str]:
    """FastMCP tags for a tool: its group, plus "billed" when it calls Google."""
    info = TOOL_CATALOG[name]
    return {info.group, "billed"} if info.billed else {info.group}


def tools_by_group() -> Dict[str, List[str]]:
    """Tool names per group, in catalogue order."""
    return {
        group: [name for name, info in TOOL_CATALOG.items() if info.group == group]
        for group in TOOL_GROUPS
    }


def file_tools() -> List[str]:
    """Tools whose successful runs save image or video files."""
    return [name for name, info in TOOL_CATALOG.items() if info.writes_files]


def history_tools() -> List[str]:
    """Tools whose calls are logged to the generation history."""
    return [name for name, info in TOOL_CATALOG.items() if info.writes_history]
