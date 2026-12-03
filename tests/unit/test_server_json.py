"""server.json, the MCP Registry entry, stays consistent with the package.

The registry accepts a PyPI package only when the description of that exact
PyPI version contains ``mcp-name: <server.json name>``; the README is the
package description, so the marker lives there. The GitHub OIDC login grants
the ``io.github.<repository owner>/*`` namespace and compares it
case-sensitively, so the owner must be spelled ``Tehnolabs``.
CI runs ``mcp-publisher validate`` against the published schema; these tests
cover what the schema cannot see.
"""

import json
import re
import tomllib
from pathlib import Path
from typing import Any, Dict
from urllib.parse import urlparse

import pytest

ROOT = Path(__file__).resolve().parents[2]
SERVER_JSON = ROOT / "server.json"
SCHEMA_URL = (
    "https://static.modelcontextprotocol.io/schemas/2025-12-11/server.schema.json"
)
NAMESPACE = "io.github.Tehnolabs/"
REPOSITORY = "https://github.com/Tehnolabs/pixelforge-mcp"
ENV_FORMATS = {"string", "number", "boolean", "filepath"}


@pytest.fixture(scope="module")
def server() -> Dict[str, Any]:
    data: Dict[str, Any] = json.loads(SERVER_JSON.read_text(encoding="utf-8"))
    return data


@pytest.fixture(scope="module")
def project() -> Dict[str, Any]:
    with (ROOT / "pyproject.toml").open("rb") as handle:
        data: Dict[str, Any] = tomllib.load(handle)["project"]
    return data


def test_schema_is_the_current_registry_schema(server: Dict[str, Any]) -> None:
    assert server["$schema"] == SCHEMA_URL


def test_name_is_in_the_oidc_namespace(server: Dict[str, Any]) -> None:
    name = server["name"]
    assert name.startswith(NAMESPACE)
    assert re.fullmatch(r"[a-zA-Z0-9.-]+/[a-zA-Z0-9._-]+", name)
    assert name == f"{NAMESPACE}pixelforge-mcp"


def test_readme_carries_the_mcp_name_marker(server: Dict[str, Any]) -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"<!-- mcp-name: {server['name']} -->" in readme
    # Exactly one marker, so a rename cannot leave a stale name behind.
    assert readme.count("mcp-name:") == 1


def test_readme_is_the_package_description(project: Dict[str, Any]) -> None:
    assert project["readme"] == "README.md"


def test_versions_track_the_package(
    server: Dict[str, Any], project: Dict[str, Any]
) -> None:
    assert server["version"] == project["version"]
    (package,) = server["packages"]
    assert package["version"] == project["version"]


def test_package_points_at_pypi(
    server: Dict[str, Any], project: Dict[str, Any]
) -> None:
    (package,) = server["packages"]
    assert package["registryType"] == "pypi"
    assert package["registryBaseUrl"] == "https://pypi.org"
    assert package["identifier"] == project["name"]
    assert package["transport"] == {"type": "stdio"}
    assert package["runtimeHint"] == "uvx"


def test_repository_and_website(server: Dict[str, Any]) -> None:
    assert server["repository"] == {"url": REPOSITORY, "source": "github"}
    assert server["websiteUrl"] == REPOSITORY


def test_text_fields_fit_the_schema_limits(server: Dict[str, Any]) -> None:
    assert 0 < len(server["title"]) <= 100
    assert 0 < len(server["description"]) <= 100


def test_icons_are_https_and_exist_in_the_repository(
    server: Dict[str, Any],
) -> None:
    prefix = "https://raw.githubusercontent.com/Tehnolabs/pixelforge-mcp/main/"
    assert server["icons"]
    for icon in server["icons"]:
        src = icon["src"]
        assert urlparse(src).scheme == "https"
        assert len(src) <= 255
        assert src.startswith(prefix)
        assert (ROOT / src[len(prefix) :]).is_file(), src


def test_environment_variables_are_read_by_the_server(
    server: Dict[str, Any],
) -> None:
    (package,) = server["packages"]
    source = "\n".join(
        path.read_text(encoding="utf-8")
        for path in (ROOT / "src" / "pixelforge_mcp").rglob("*.py")
    )
    names = [var["name"] for var in package["environmentVariables"]]
    assert len(names) == len(set(names))
    for var in package["environmentVariables"]:
        assert var["name"] in source, var["name"]
        assert var["format"] in ENV_FORMATS, var["name"]
        assert var["isRequired"] is False, var["name"]
        assert var["description"], var["name"]
    # Only the API key is a secret; no value is ever stored in server.json.
    secrets = [
        var["name"] for var in package["environmentVariables"] if var.get("isSecret")
    ]
    assert secrets == ["GOOGLE_API_KEY"]
    assert all("value" not in var for var in package["environmentVariables"])
