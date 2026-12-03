"""Tests for the HTTP and tool timeouts in pixelforge_mcp.timeouts."""

import pytest

from pixelforge_mcp.timeouts import (
    DEFAULT_HTTP_TIMEOUT_SEC,
    DEFAULT_VIDEO_HTTP_TIMEOUT_SEC,
    HTTP_TIMEOUT_ENV,
    MAX_HTTP_TIMEOUT_SEC,
    RETRY_ATTEMPTS,
    TOOL_TIMEOUT_MARGIN_SEC,
    VIDEO_HTTP_TIMEOUT_ENV,
    VIDEO_RETRY_ATTEMPTS,
    TimeoutSettings,
    retry_backoff_budget,
    tool_timeout_for,
    worst_case_seconds,
)


@pytest.fixture(autouse=True)
def _clear_timeout_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(HTTP_TIMEOUT_ENV, raising=False)
    monkeypatch.delenv(VIDEO_HTTP_TIMEOUT_ENV, raising=False)


def test_backoff_budget_matches_the_sdk_schedule() -> None:
    # Waits of 2, 4, 8 and 16 s, each with up to 1 s of jitter.
    assert retry_backoff_budget(5) == 34.0
    assert retry_backoff_budget(2) == 3.0
    assert retry_backoff_budget(1) == 0.0


def test_backoff_budget_caps_each_wait() -> None:
    # The sixth wait would be 64 s + jitter; the SDK caps it at 60 s.
    assert retry_backoff_budget(7) == 3 + 5 + 9 + 17 + 33 + 60


def test_worst_case_counts_every_attempt() -> None:
    assert worst_case_seconds(90, RETRY_ATTEMPTS) == 5 * 90 + 34
    assert worst_case_seconds(300, VIDEO_RETRY_ATTEMPTS) == 2 * 300 + 3


def test_defaults() -> None:
    settings = TimeoutSettings.from_env()

    assert settings.http_timeout_sec == DEFAULT_HTTP_TIMEOUT_SEC == 90
    assert settings.video_http_timeout_sec == DEFAULT_VIDEO_HTTP_TIMEOUT_SEC == 300
    assert settings.api_tool_timeout_sec == 600
    assert settings.video_tool_timeout_sec == 720


@pytest.mark.parametrize("http", [10.0, 45.0, 90.0, 400.0, MAX_HTTP_TIMEOUT_SEC])
@pytest.mark.parametrize("attempts", [1, VIDEO_RETRY_ATTEMPTS, RETRY_ATTEMPTS])
def test_tool_timeout_always_exceeds_the_retry_budget(
    http: float, attempts: int
) -> None:
    timeout = tool_timeout_for(http, attempts)

    assert timeout >= worst_case_seconds(http, attempts) + TOOL_TIMEOUT_MARGIN_SEC
    assert timeout % 60 == 0


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(HTTP_TIMEOUT_ENV, "120")
    monkeypatch.setenv(VIDEO_HTTP_TIMEOUT_ENV, " 600 ")

    settings = TimeoutSettings.from_env()

    assert settings.http_timeout_sec == 120
    assert settings.video_http_timeout_sec == 600
    assert settings.api_tool_timeout_sec == tool_timeout_for(120, RETRY_ATTEMPTS)
    assert settings.video_tool_timeout_sec == 1320


@pytest.mark.parametrize(
    "raw", ["abc", "0", "-5", "5", "nan", "inf", "99999", "", "${user_config.x}"]
)
def test_bad_env_values_fall_back_to_the_default(
    raw: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(HTTP_TIMEOUT_ENV, raw)

    assert TimeoutSettings.from_env().http_timeout_sec == DEFAULT_HTTP_TIMEOUT_SEC
