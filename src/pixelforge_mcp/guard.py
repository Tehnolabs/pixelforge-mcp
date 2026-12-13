"""Limits on billed tool calls: how many run at once, and units per minute.

A runaway agent loop could otherwise make an unbounded number of billed
requests to Google. Two limits apply to every tool marked ``billed`` in
``TOOL_CATALOG``; local tools never pass through them:

- A concurrency limit on billed tool calls. A call that finds every slot
  taken waits up to ``SLOT_WAIT_SEC`` for one, then fails.
- A sliding 60-second budget of billed units. A unit is one image, one
  analysis, evaluation or prompt call, or one second of video. Units are
  charged when a call is admitted, so a call that later fails validation
  or at Google still counts.

The concurrency limit counts tool calls, not requests to Google: a
``batch_generate`` call holds one slot while its images render in
parallel, and is weighted by its prompt count in the unit budget instead.

``server.py`` registers the middleware that applies these limits and turns
a refusal into the usual ``{"success": false, "message": ...}`` error
result plus ``retry_after_seconds`` (null when waiting cannot help).
Limits are read from the configuration on every call, so a config reload
applies at once. Nothing here touches the filesystem.
"""

import asyncio
import math
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Deque, Optional

from .catalog import TOOL_CATALOG
from .utils.validation import (
    MAX_BATCH_PROMPTS,
    MAX_DECOMPOSE_LAYERS,
    MAX_IMAGES_PER_CALL,
    MAX_SEGMENT_OBJECTS,
    MAX_VIDEO_EXTEND_SECONDS,
    MAX_VIDEO_SECONDS,
    MIN_DECOMPOSE_LAYERS,
    MIN_VIDEO_SECONDS,
)

WINDOW_SEC = 60.0
"""Length of the sliding window for the unit budget."""

SLOT_WAIT_SEC = 30.0
"""How long a billed call waits for a free slot before it fails."""

DEFAULT_VIDEO_SECONDS = 5
"""generate_video's default clip length."""

EDIT_VIDEO_FLAT_SECONDS = 10
"""Units charged for edit_video without duration_seconds (edit, upscale).

Those tasks bill on the source clip, whose length is not known up front.
"""

UNIT_DESCRIPTION = (
    "one image, one analysis/evaluation/prompt call, or one second of video"
)

BILLED_TOOLS = frozenset(name for name, info in TOOL_CATALOG.items() if info.billed)
"""Tools that pass through the limits; derived from TOOL_CATALOG."""

LOCAL_TOOLS = frozenset(TOOL_CATALOG) - BILLED_TOOLS
"""Tools that never pass through the limits."""


def _clamped_int(
    args: Mapping[str, Any], key: str, default: int, low: int, high: int
) -> int:
    """An integer argument clamped to [low, high]; the default when unusable.

    Never raises: malformed values are left for the tool's own validation.
    """
    value = args.get(key)
    if value is None or isinstance(value, bool):
        return default
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return max(low, min(high, number))


def billed_units(name: str, args: Optional[Mapping[str, Any]]) -> int:
    """Billed units a call to ``name`` with ``args`` is charged."""
    args = args or {}
    if name == "generate_image":
        return _clamped_int(args, "number_of_images", 1, 1, MAX_IMAGES_PER_CALL)
    if name == "batch_generate":
        prompts = args.get("prompts")
        if isinstance(prompts, list):
            return max(1, min(MAX_BATCH_PROMPTS, len(prompts)))
        return 1
    if name == "generate_video":
        return _clamped_int(
            args,
            "duration_seconds",
            DEFAULT_VIDEO_SECONDS,
            MIN_VIDEO_SECONDS,
            MAX_VIDEO_SECONDS,
        )
    if name == "edit_video":
        return _clamped_int(
            args,
            "duration_seconds",
            EDIT_VIDEO_FLAT_SECONDS,
            MIN_VIDEO_SECONDS,
            MAX_VIDEO_EXTEND_SECONDS,
        )
    if name == "decompose_layers":
        layers = args.get("layers")
        if isinstance(layers, list):
            fg = max(MIN_DECOMPOSE_LAYERS, min(MAX_DECOMPOSE_LAYERS, len(layers)))
            return fg + 1  # foreground layers plus the inpainted background plate
        return MIN_DECOMPOSE_LAYERS + 1
    if name == "segment_objects":
        objects = args.get("objects")
        if isinstance(objects, list):
            return max(1, min(MAX_SEGMENT_OBJECTS, len(objects)))
        return 1
    return 1


@dataclass
class _Charge:
    """Units charged at one moment; refunded by setting units to 0."""

    at: float
    units: int


@dataclass(frozen=True)
class Refusal:
    """Why a call was not admitted, and when a retry can succeed."""

    message: str
    retry_after_seconds: Optional[int]
    """None when waiting cannot help (the call alone exceeds the budget)."""


class BilledCallLimiter:
    """The state behind both limits, shared by every billed call.

    The server runs on one event loop, so the checks and updates between
    awaits need no lock.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._charges: Deque[_Charge] = deque()
        self._active = 0
        self._released = asyncio.Event()

    @property
    def active_calls(self) -> int:
        """Billed calls running now."""
        return self._active

    def units_in_window(self) -> int:
        """Units charged in the last WINDOW_SEC seconds."""
        self._expire(self._clock())
        return sum(c.units for c in self._charges)

    def reset(self) -> None:
        """Forget every charge and slot. Only for tests, between calls."""
        self._charges.clear()
        self._active = 0
        self._released = asyncio.Event()

    def _expire(self, now: float) -> None:
        while self._charges and self._charges[0].at <= now - WINDOW_SEC:
            self._charges.popleft()

    def charge(self, name: str, units: int, limit: int) -> "_Charge | Refusal":
        """Charge ``units`` against the budget, or explain the refusal."""
        now = self._clock()
        charge = _Charge(now, units)
        if limit <= 0:
            return charge
        if units > limit:
            return Refusal(
                f"Billed-unit limit reached: {name} needs {units} billed "
                f"units, more than the limit of {limit} per minute allows. "
                "Raise PIXELFORGE_MAX_BILLED_UNITS_PER_MINUTE or request "
                "fewer images or seconds.",
                None,
            )
        self._expire(now)
        used = sum(c.units for c in self._charges)
        if used + units > limit:
            excess = used + units - limit
            freed = 0
            retry_after = math.ceil(WINDOW_SEC)
            for past in self._charges:
                freed += past.units
                if freed >= excess:
                    retry_after = math.ceil(past.at + WINDOW_SEC - now)
                    break
            retry_after = max(1, retry_after)
            return Refusal(
                f"Billed-unit limit reached: {used} of {limit} units used in "
                f"the last minute and {name} needs {units}. Retry in "
                f"{retry_after} s, or raise "
                "PIXELFORGE_MAX_BILLED_UNITS_PER_MINUTE.",
                retry_after,
            )
        self._charges.append(charge)
        return charge

    @staticmethod
    def refund(charge: _Charge) -> None:
        """Give back the units of a call that never ran."""
        charge.units = 0

    async def acquire_slot(self, limit: int, wait_sec: float) -> bool:
        """Take a concurrency slot, waiting up to ``wait_sec``; False on timeout."""
        if limit > 0 and self._active >= limit:
            try:
                async with asyncio.timeout(wait_sec):
                    while self._active >= limit:
                        await self._released.wait()
            except TimeoutError:
                return False
        self._active += 1
        return True

    def release_slot(self) -> None:
        """Free a slot and wake the calls waiting for one."""
        self._active -= 1
        released, self._released = self._released, asyncio.Event()
        released.set()

    @staticmethod
    def slot_refusal(name: str, limit: int, wait_sec: float) -> Refusal:
        """The refusal for a call that found no free slot in time."""
        retry_after = max(1, math.ceil(wait_sec))
        return Refusal(
            f"Concurrent billed-call limit reached: {limit} billed calls were "
            f"still running after {name} waited {wait_sec:g} s for a slot. "
            f"Retry in about {retry_after} s, or raise "
            "PIXELFORGE_MAX_CONCURRENT_BILLED_CALLS.",
            retry_after,
        )
