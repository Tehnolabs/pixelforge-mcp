"""Shared fixtures for the unit tests."""

from collections.abc import Iterator

import pytest

from pixelforge_mcp import server as server_module
from pixelforge_mcp.config import (
    ALLOWED_INPUT_DIRS_ENV,
    CONFIG_PATH_ENV,
    MAX_BILLED_UNITS_PER_MINUTE_ENV,
    MAX_CONCURRENT_BILLED_CALLS_ENV,
    OUTPUT_DIR_ENV,
    RESOURCE_LINKS_ENV,
)


@pytest.fixture(autouse=True)
def _no_file_access_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the developer's own server settings out of every test."""
    for name in (
        CONFIG_PATH_ENV,
        OUTPUT_DIR_ENV,
        ALLOWED_INPUT_DIRS_ENV,
        MAX_CONCURRENT_BILLED_CALLS_ENV,
        MAX_BILLED_UNITS_PER_MINUTE_ENV,
        RESOURCE_LINKS_ENV,
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _fresh_billed_call_budget() -> Iterator[None]:
    """Start every test with an empty billed-unit window and no busy slots."""
    server_module.BILLED_CALL_GUARD.limiter.reset()
    yield
    server_module.BILLED_CALL_GUARD.limiter.reset()
