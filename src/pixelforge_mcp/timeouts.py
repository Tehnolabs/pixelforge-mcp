"""Time limits for requests to Google and for the tools that make them.

Two limits apply to every billed tool:

- A per-attempt HTTP timeout on each request to Google. The transport
  applies it to each connect, write and read wait (a read wait restarts with
  every chunk received), not to the total time of an attempt. google-genai
  retries a timed-out attempt like any other transient failure, so a stalled
  call usually takes ``attempts * http_timeout`` plus the backoff between
  attempts.
- A tool timeout that FastMCP enforces around the whole handler. It is
  derived from the HTTP timeout and the retry policy, so it exceeds that
  usual worst case and the SDK's own timeout message normally reaches the
  client first. A slow upload or a response that trickles in can keep one
  attempt running longer; the tool timeout is then the hard upper bound.

The HTTP timeouts are read from the environment when the server module is
imported; the tool timeouts are fixed at tool registration. Nothing here
touches the filesystem.
"""

import logging
import math
import os
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Retry policy for transient API errors (rate limits, 5xx, timeouts).
# google-genai only retries when retry options are set; image models on a
# fresh project return 429 on short bursts.
RETRY_ATTEMPTS = 5
RETRY_INITIAL_DELAY = 2.0
RETRY_MAX_DELAY = 60.0
RETRY_EXP_BASE = 2.0
RETRY_JITTER = 1.0
RETRY_STATUS_CODES = [408, 429, 500, 502, 503, 504]

# Every video attempt may be billed, and one attempt can run for minutes,
# so video requests are tried at most twice.
VIDEO_RETRY_ATTEMPTS = 2

HTTP_TIMEOUT_ENV = "PIXELFORGE_HTTP_TIMEOUT_SEC"
VIDEO_HTTP_TIMEOUT_ENV = "PIXELFORGE_VIDEO_HTTP_TIMEOUT_SEC"

# Per-attempt limits, in seconds.
DEFAULT_HTTP_TIMEOUT_SEC = 90.0
DEFAULT_VIDEO_HTTP_TIMEOUT_SEC = 300.0
MIN_HTTP_TIMEOUT_SEC = 10.0
MAX_HTTP_TIMEOUT_SEC = 1800.0

# Headroom on top of the retry sequence for local work: reading and encoding
# inputs, decoding the response and saving files.
TOOL_TIMEOUT_MARGIN_SEC = 60.0


def retry_backoff_budget(attempts: int) -> float:
    """Longest total sleep between ``attempts`` tries, in seconds.

    Mirrors google-genai's exponential backoff with additive jitter: the
    n-th wait is at most ``initial * base**n + jitter``, capped at the
    maximum delay. A server-sent Retry-After header can ask for longer;
    the tool timeout still bounds the whole call.
    """
    return sum(
        min(
            RETRY_INITIAL_DELAY * RETRY_EXP_BASE**n + RETRY_JITTER,
            RETRY_MAX_DELAY,
        )
        for n in range(max(attempts - 1, 0))
    )


def worst_case_seconds(http_timeout_sec: float, attempts: int) -> float:
    """Usual longest time of a call when every attempt times out while stalled.

    The HTTP timeout bounds each connect, write and read wait rather than a
    whole attempt, so an attempt that keeps receiving data can run longer.
    """
    return attempts * http_timeout_sec + retry_backoff_budget(attempts)


def tool_timeout_for(http_timeout_sec: float, attempts: int) -> float:
    """Tool timeout for one call: the worst case plus margin, in whole minutes."""
    needed = worst_case_seconds(http_timeout_sec, attempts) + TOOL_TIMEOUT_MARGIN_SEC
    return float(math.ceil(needed / 60.0) * 60)


def _seconds_from_env(name: str, default: float) -> float:
    """Read a timeout in seconds; fall back to the default on a bad value."""
    raw = os.getenv(name, "").strip()
    if not raw or raw.startswith("${"):
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning("Ignoring %s=%r: not a number of seconds", name, raw)
        return default
    if not math.isfinite(value) or not (
        MIN_HTTP_TIMEOUT_SEC <= value <= MAX_HTTP_TIMEOUT_SEC
    ):
        logger.warning(
            "Ignoring %s=%r: must be between %g and %g seconds",
            name,
            raw,
            MIN_HTTP_TIMEOUT_SEC,
            MAX_HTTP_TIMEOUT_SEC,
        )
        return default
    return value


@dataclass(frozen=True)
class TimeoutSettings:
    """Per-attempt HTTP timeouts and the tool timeouts derived from them."""

    http_timeout_sec: float = DEFAULT_HTTP_TIMEOUT_SEC
    """Per attempt, for image, analysis, decision and prompt requests."""
    video_http_timeout_sec: float = DEFAULT_VIDEO_HTTP_TIMEOUT_SEC
    """Per attempt, for video (Interactions) requests."""

    @classmethod
    def from_env(cls) -> "TimeoutSettings":
        """Read PIXELFORGE_HTTP_TIMEOUT_SEC and PIXELFORGE_VIDEO_HTTP_TIMEOUT_SEC."""
        return cls(
            http_timeout_sec=_seconds_from_env(
                HTTP_TIMEOUT_ENV, DEFAULT_HTTP_TIMEOUT_SEC
            ),
            video_http_timeout_sec=_seconds_from_env(
                VIDEO_HTTP_TIMEOUT_ENV, DEFAULT_VIDEO_HTTP_TIMEOUT_SEC
            ),
        )

    @property
    def api_tool_timeout_sec(self) -> float:
        """Tool timeout for the tools that stay on the standard request budget."""
        return tool_timeout_for(self.http_timeout_sec, RETRY_ATTEMPTS)

    @property
    def video_tool_timeout_sec(self) -> float:
        """Tool timeout for the video tools, and the floor for long image renders."""
        return tool_timeout_for(self.video_http_timeout_sec, VIDEO_RETRY_ATTEMPTS)
