"""Declared dependency floors match the installed libraries and CI pins."""

import re
import tomllib
from importlib.metadata import version
from pathlib import Path

import fastmcp
import pydantic
import pytest
from packaging.requirements import Requirement
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[2]
PYPROJECT = ROOT / "pyproject.toml"
CONSTRAINTS = ROOT / "ci" / "constraints-min.txt"
CI_WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"


def _runtime_requirements() -> dict[str, Requirement]:
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    reqs = (Requirement(line) for line in data["project"]["dependencies"])
    return {req.name.lower(): req for req in reqs}


def _lower_bound(req: Requirement) -> Version:
    floors = [Version(s.version) for s in req.specifier if s.operator == ">="]
    assert len(floors) == 1, f"{req} needs exactly one >= floor"
    return floors[0]


def _constraint_pins() -> dict[str, Version]:
    pins: dict[str, Version] = {}
    for raw in CONSTRAINTS.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        name, _, pinned = line.partition("==")
        assert pinned, f"constraint {line!r} must be an exact == pin"
        pins[name.strip().lower()] = Version(pinned.strip())
    return pins


def test_protocol_types_import_from_declared_mcp_package() -> None:
    import mcp.types

    from pixelforge_mcp.icons import Icon

    assert Icon is mcp.types.Icon
    assert "mcp" in _runtime_requirements()


@pytest.mark.parametrize(
    ("name", "minimum"),
    [
        ("fastmcp", "4.2.6"),
        ("mcp", "2.3.0"),
        ("pydantic", "2.12.5"),
        ("google-genai", "3.6.1"),
    ],
)
def test_declared_floor(name: str, minimum: str) -> None:
    req = _runtime_requirements()[name]
    assert _lower_bound(req) == Version(minimum)
    assert Version(version(name)) in req.specifier


def test_installed_versions_meet_floors() -> None:
    assert Version(fastmcp.__version__) >= Version("4.2.6")
    assert Version(pydantic.VERSION) >= Version("2.12.5")
    assert Version(version("mcp")) >= Version("2.3.0")


def test_min_constraints_pin_every_runtime_floor() -> None:
    reqs = _runtime_requirements()
    pins = _constraint_pins()
    assert set(pins) == set(reqs)
    for name, req in reqs.items():
        assert pins[name] == _lower_bound(req), name


def test_pytest_escalates_fastmcp_deprecation_warnings() -> None:
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    filters = data["tool"]["pytest"]["ini_options"]["filterwarnings"]
    assert "error::fastmcp.exceptions.FastMCPDeprecationWarning" in filters


def test_fastmcp_deprecation_warning_is_an_error_in_tests() -> None:
    import warnings

    from fastmcp.exceptions import FastMCPDeprecationWarning

    with pytest.raises(FastMCPDeprecationWarning):
        warnings.warn("drift", FastMCPDeprecationWarning, stacklevel=1)


def test_ci_disables_camelcase_compat_and_runs_lower_bounds() -> None:
    text = CI_WORKFLOW.read_text(encoding="utf-8")
    assert re.search(r'FASTMCP_MCP_CAMELCASE_COMPAT:\s*"false"', text)
    assert "lower-bounds:" in text
    assert "-c ci/constraints-min.txt" in text
