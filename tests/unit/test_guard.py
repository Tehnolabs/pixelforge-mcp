"""Billed-call limits: unit weights and the limiter state."""

import asyncio
from typing import Any

import pytest

from pixelforge_mcp.catalog import TOOL_CATALOG
from pixelforge_mcp.guard import (
    BILLED_TOOLS,
    EDIT_VIDEO_FLAT_SECONDS,
    LOCAL_TOOLS,
    WINDOW_SEC,
    BilledCallLimiter,
    Refusal,
    billed_units,
)


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_tool_sets_cover_the_catalog_without_overlap() -> None:
    assert BILLED_TOOLS | LOCAL_TOOLS == set(TOOL_CATALOG)
    assert not BILLED_TOOLS & LOCAL_TOOLS
    assert len(BILLED_TOOLS) == 17
    assert len(LOCAL_TOOLS) == 8


@pytest.mark.parametrize(
    ("name", "args", "units"),
    [
        ("generate_image", {}, 1),
        ("generate_image", {"number_of_images": 4}, 4),
        ("generate_image", {"number_of_images": 99}, 4),
        ("generate_image", {"number_of_images": 0}, 1),
        ("batch_generate", {"prompts": ["p"] * 10}, 10),
        ("batch_generate", {"prompts": ["p"] * 25}, 10),
        ("batch_generate", {"prompts": []}, 1),
        ("batch_generate", {"prompts": "one prompt"}, 1),
        ("batch_generate", {}, 1),
        ("generate_video", {}, 5),
        ("generate_video", {"duration_seconds": 15}, 15),
        ("generate_video", {"duration_seconds": None}, 5),
        ("edit_video", {}, EDIT_VIDEO_FLAT_SECONDS),
        ("edit_video", {"task": "extend", "duration_seconds": 4}, 4),
        ("generate_svg", {"prompt": "poster"}, 1),
        ("decompose_layers", {"layers": ["cat", "title"]}, 3),
        ("decompose_layers", {"layers": ["a", "b", "c", "d", "e"]}, 6),
        ("decompose_layers", {"layers": ["a"] * 20}, 6),
        ("decompose_layers", {}, 3),
        ("segment_objects", {"objects": ["mug"]}, 1),
        ("segment_objects", {"objects": ["a", "b", "c"]}, 3),
        ("segment_objects", {"objects": ["a"] * 20}, 6),
        ("segment_objects", {}, 1),
        ("analyze_image", {"image_path": "x.png"}, 1),
        ("evaluate_image", {}, 1),
        ("optimize_prompt", {"prompt": "cat"}, 1),
    ],
)
def test_billed_units(name: str, args: dict[str, Any], units: int) -> None:
    assert billed_units(name, args) == units


@pytest.mark.parametrize("bad", ["abc", [1], {"a": 1}, 3.5e400, True, object()])
def test_malformed_weights_fall_back_without_raising(bad: Any) -> None:
    assert billed_units("generate_image", {"number_of_images": bad}) in (1, 4)
    assert billed_units("generate_video", {"duration_seconds": bad}) in (3, 5, 15)
    assert billed_units("edit_video", {"duration_seconds": bad}) in (3, 10)


def test_malformed_strings_use_the_default() -> None:
    assert billed_units("generate_image", {"number_of_images": "abc"}) == 1
    assert billed_units("generate_video", {"duration_seconds": "abc"}) == 5
    assert billed_units("edit_video", {"duration_seconds": "abc"}) == 10
    assert billed_units("generate_image", None) == 1


def test_units_are_charged_in_a_sliding_window() -> None:
    clock = FakeClock()
    limiter = BilledCallLimiter(clock)
    assert not isinstance(limiter.charge("generate_image", 4, 10), Refusal)
    clock.now += 20
    assert not isinstance(limiter.charge("generate_image", 4, 10), Refusal)
    refusal = limiter.charge("generate_image", 4, 10)
    assert isinstance(refusal, Refusal)
    # The first charge frees enough room 40 s from now.
    assert refusal.retry_after_seconds == 40
    assert "8 of 10 units" in refusal.message
    assert "PIXELFORGE_MAX_BILLED_UNITS_PER_MINUTE" in refusal.message
    clock.now += 40
    assert not isinstance(limiter.charge("generate_image", 4, 10), Refusal)
    assert limiter.units_in_window() == 8


def test_retry_after_waits_for_enough_charges_to_expire() -> None:
    clock = FakeClock()
    limiter = BilledCallLimiter(clock)
    for _ in range(3):
        assert not isinstance(limiter.charge("analyze_image", 1, 3), Refusal)
        clock.now += 10
    refusal = limiter.charge("generate_image", 2, 3)
    assert isinstance(refusal, Refusal)
    # Two of the three charges must expire: the second one at 10 + 60 s.
    assert refusal.retry_after_seconds == int(10 + WINDOW_SEC - 30)


def test_call_larger_than_the_budget_gets_no_retry_hint() -> None:
    limiter = BilledCallLimiter(FakeClock())
    refusal = limiter.charge("generate_video", 15, 10)
    assert isinstance(refusal, Refusal)
    assert refusal.retry_after_seconds is None
    assert "needs 15 billed units" in refusal.message


def test_zero_disables_the_unit_limit() -> None:
    limiter = BilledCallLimiter(FakeClock())
    for _ in range(100):
        assert not isinstance(limiter.charge("generate_video", 15, 0), Refusal)


def test_refund_returns_the_units() -> None:
    limiter = BilledCallLimiter(FakeClock())
    charge = limiter.charge("generate_image", 4, 4)
    assert not isinstance(charge, Refusal)
    assert isinstance(limiter.charge("generate_image", 1, 4), Refusal)
    limiter.refund(charge)
    assert not isinstance(limiter.charge("generate_image", 1, 4), Refusal)


@pytest.mark.asyncio
async def test_slot_waits_for_a_release() -> None:
    limiter = BilledCallLimiter()
    assert await limiter.acquire_slot(1, 1.0)
    waiter = asyncio.create_task(limiter.acquire_slot(1, 5.0))
    await asyncio.sleep(0.05)
    assert not waiter.done()
    limiter.release_slot()
    assert await waiter is True
    assert limiter.active_calls == 1
    limiter.release_slot()
    assert limiter.active_calls == 0


@pytest.mark.asyncio
async def test_slot_wait_times_out() -> None:
    limiter = BilledCallLimiter()
    assert await limiter.acquire_slot(1, 1.0)
    assert await limiter.acquire_slot(1, 0.05) is False
    assert limiter.active_calls == 1
    refusal = limiter.slot_refusal("generate_image", 1, 0.05)
    assert refusal.retry_after_seconds == 1
    assert "PIXELFORGE_MAX_CONCURRENT_BILLED_CALLS" in refusal.message


@pytest.mark.asyncio
async def test_zero_disables_the_concurrency_limit() -> None:
    limiter = BilledCallLimiter()
    for _ in range(20):
        assert await limiter.acquire_slot(0, 0.01)
    assert limiter.active_calls == 20
