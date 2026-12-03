"""Validation tests for the Gemini PR review workflows and root REVIEW.md."""

import json
import re
from pathlib import Path
from typing import Any, Dict

import yaml

from pixelforge_mcp.utils.validation import (
    ANALYSIS_MODELS,
    DECISION_MODELS,
    IMAGE_MODELS,
    VIDEO_MODELS,
)

ROOT = Path(__file__).resolve().parents[2]
REVIEW_WORKFLOW = ROOT / ".github" / "workflows" / "gemini-review.yml"
DISPATCH_WORKFLOW = ROOT / ".github" / "workflows" / "gemini-dispatch.yml"
REVIEW_MD = ROOT / "REVIEW.md"

ALLOWED_READ_ONLY_CORE_TOOLS = {
    "read_file",
    "glob",
    "grep_search",
    "list_directory",
}
ALLOWED_GITHUB_MCP_TOOLS = {
    "add_comment_to_pending_review",
    "pull_request_read",
    "pull_request_review_write",
}


def _load_yaml(path: Path) -> Dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_gemini_review_workflow_uses_modern_model_and_read_only_tools() -> None:
    workflow = _load_yaml(REVIEW_WORKFLOW)
    steps = workflow["jobs"]["review"]["steps"]

    checkout_step = next(
        s for s in steps if s.get("uses", "").startswith("actions/checkout@")
    )
    assert "refs/pull/" in checkout_step["with"]["ref"]
    assert checkout_step["with"]["persist-credentials"] is False

    prepare_step = next(s for s in steps if s.get("id") == "prepare_context")
    assert "REVIEW.md" in prepare_step["run"]
    assert "IS_FORK" in prepare_step["run"]

    gemini_step = next(
        s
        for s in steps
        if s.get("uses", "").startswith("google-github-actions/run-gemini-cli@")
    )
    with_cfg = gemini_step["with"]
    assert "gemini-4-hydrogen" in with_cfg["gemini_model"]
    assert "gemini-3.1-pro-preview" not in with_cfg["gemini_model"]

    settings = json.loads(with_cfg["settings"])
    core_tools = set(settings["tools"]["core"])
    # Gemini CLI turns a non-empty tools.core into an allowlist policy: every
    # tool not listed, MCP tools included, is denied. The GitHub MCP tools
    # must therefore appear under their fully qualified mcp_<server>_<tool>
    # names, or the reviewer cannot read the PR or post its review.
    github_mcp_core = {f"mcp_github_{name}" for name in ALLOWED_GITHUB_MCP_TOOLS}
    assert core_tools == ALLOWED_READ_ONLY_CORE_TOOLS | github_mcp_core
    assert "run_shell_command" not in core_tools
    assert "write_file" not in core_tools

    gh_mcp = settings["mcpServers"]["github"]
    assert set(gh_mcp["includeTools"]) == ALLOWED_GITHUB_MCP_TOOLS
    assert any("github-mcp-server:v2." in arg for arg in gh_mcp["args"])

    # A large PR needs many tool turns; 40 ended a 60-file review before
    # it posted anything (FatalTurnLimitedError).
    assert settings["model"]["maxSessionTurns"] >= 100
    assert workflow["jobs"]["review"]["timeout-minutes"] >= 30

    prompt = with_cfg["prompt"]
    assert "<review_guidelines>" in prompt
    assert "<pr_context>" in prompt
    assert "COMMENT" in prompt


def test_gemini_dispatch_workflow_guards_prs_and_both_comment_types() -> None:
    workflow = _load_yaml(DISPATCH_WORKFLOW)
    dispatch_job = workflow["jobs"]["dispatch"]
    condition = dispatch_job["if"]
    assert "github.event.issue.pull_request != null" in condition
    assert "/gemini-review" in condition
    assert '["OWNER", "MEMBER", "COLLABORATOR"]' in condition

    raw = DISPATCH_WORKFLOW.read_text(encoding="utf-8")
    assert "createForPullRequestReviewComment" in raw
    assert "createForIssueComment" in raw


def test_root_review_md_exists_and_references_only_valid_models() -> None:
    assert REVIEW_MD.is_file()
    text = REVIEW_MD.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert 30 <= len(lines) <= 200

    known_models = (
        set(IMAGE_MODELS)
        | set(ANALYSIS_MODELS)
        | set(DECISION_MODELS)
        | set(VIDEO_MODELS)
    )
    found = re.findall(r"gemini-(?:\d|nano|decision|omni)[a-z0-9.\-]*", text)
    mentioned = {m.rstrip(".,;:)*") for m in found if not m.endswith("-")}
    unknown = mentioned - known_models
    assert not unknown, f"REVIEW.md references unknown model IDs: {unknown}"
