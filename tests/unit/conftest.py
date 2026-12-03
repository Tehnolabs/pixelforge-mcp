"""Shared fixtures for the unit tests."""

import pytest

from pixelforge_mcp.config import (
    ALLOWED_INPUT_DIRS_ENV,
    CONFIG_PATH_ENV,
    OUTPUT_DIR_ENV,
)


@pytest.fixture(autouse=True)
def _no_file_access_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the developer's own file access settings out of every test."""
    for name in (CONFIG_PATH_ENV, OUTPUT_DIR_ENV, ALLOWED_INPUT_DIRS_ENV):
        monkeypatch.delenv(name, raising=False)
