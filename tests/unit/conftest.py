"""Shared fixtures for the unit tests."""

from collections.abc import Iterator
from datetime import date
from pathlib import Path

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
from pixelforge_mcp.utils import history as history_module
from pixelforge_mcp.utils import validation as validation_module
from pixelforge_mcp.utils.history import GenerationHistory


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


@pytest.fixture(autouse=True)
def _isolated_history(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> GenerationHistory:
    """Log every tool call of a test to its own history file, never to the
    working directory. Tests that need another history patch get_history
    again."""
    history_module.reset_history()
    history = GenerationHistory(Path(tmp_path_factory.mktemp("history")))
    monkeypatch.setattr(history_module, "get_history", lambda: history)
    return history


@pytest.fixture(autouse=True)
def _pinned_price_date(monkeypatch: pytest.MonkeyPatch) -> None:
    """Price every test as of 2026-12-17, so a list rate that changes on a
    later date never makes a test depend on the day it runs. Tests that need
    another day patch utc_today again."""
    monkeypatch.setattr(validation_module, "utc_today", lambda: date(2026, 12, 17))
