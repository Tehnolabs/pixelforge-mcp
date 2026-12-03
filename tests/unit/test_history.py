"""GenerationHistory: atomic saves, corrupt files kept aside, paging, merging."""

import json
import os
import re
import stat
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from pixelforge_mcp import config as config_module
from pixelforge_mcp.config import Config
from pixelforge_mcp.utils import history as history_module
from pixelforge_mcp.utils.history import HISTORY_FILENAME, GenerationHistory

# The real lookup; the autouse fixture in conftest.py replaces it per test.
REAL_GET_HISTORY = history_module.get_history


def _log(history: GenerationHistory, **overrides: Any) -> str:
    fields: dict[str, Any] = {
        "tool": "generate_image",
        "params": {"prompt": "a"},
        "success": True,
    }
    fields.update(overrides)
    return history.log(**fields)


def _on_disk(directory: Path) -> list[dict[str, Any]]:
    data: list[dict[str, Any]] = json.loads(
        (directory / HISTORY_FILENAME).read_text(encoding="utf-8")
    )
    return data


def test_entry_has_a_full_uuid_and_a_utc_timestamp(tmp_path: Path) -> None:
    history = GenerationHistory(tmp_path)
    entry_id = _log(history, error=None, model="m", output_paths=["/x.png"])
    assert re.fullmatch(r"[0-9a-f]{32}", entry_id)
    entry = history.get_entry(entry_id)
    assert entry is not None
    stamp = datetime.fromisoformat(entry["timestamp"])
    assert stamp.utcoffset() == timedelta(0)
    assert entry["timestamp"].endswith("+00:00")
    assert _on_disk(tmp_path) == [entry]


def test_failure_is_kept_with_its_error(tmp_path: Path) -> None:
    history = GenerationHistory(tmp_path)
    entry_id = _log(history, success=False, error="quota")
    entry = history.get_entry(entry_id)
    assert entry is not None
    assert entry["success"] is False
    assert entry["error"] == "quota"
    assert entry["output_paths"] == []


def test_a_crash_during_a_save_leaves_the_file_intact(tmp_path: Path) -> None:
    history = GenerationHistory(tmp_path)
    first = _log(history)
    before = (tmp_path / HISTORY_FILENAME).read_bytes()

    def crash(*args: Any, **kwargs: Any) -> None:
        args[1].write("[{")  # a partial write, then the crash
        raise OSError("disk full")

    with patch.object(history_module.json, "dump", side_effect=crash):
        second = _log(history)
    assert (tmp_path / HISTORY_FILENAME).read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == [HISTORY_FILENAME]
    # The unsaved entry stays readable and is written with the next save.
    assert history.get_entry(second) is not None
    third = _log(history)
    assert [e["id"] for e in _on_disk(tmp_path)] == [first, second, third]


def test_an_interrupted_save_removes_its_temporary_file(tmp_path: Path) -> None:
    history = GenerationHistory(tmp_path)
    _log(history)
    with patch.object(history_module.os, "replace", side_effect=KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            _log(history)
    assert sorted(p.name for p in tmp_path.iterdir()) == [HISTORY_FILENAME]
    assert len(_on_disk(tmp_path)) == 1


@pytest.mark.parametrize("content", [b"{not json", b'{"a": 1}', b"\xff\xfe\x00"])
def test_a_corrupt_file_is_renamed_not_overwritten(
    tmp_path: Path, content: bytes
) -> None:
    path = tmp_path / HISTORY_FILENAME
    path.write_bytes(content)
    history = GenerationHistory(tmp_path)
    assert history.count() == 0
    (kept,) = tmp_path.glob(f"{HISTORY_FILENAME}.corrupt-*")
    assert kept.read_bytes() == content
    assert not path.exists()
    entry_id = _log(history)
    assert [e["id"] for e in _on_disk(tmp_path)] == [entry_id]
    assert kept.read_bytes() == content


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="needs POSIX permissions and a non-root user",
)
def test_an_unreadable_file_is_left_alone(tmp_path: Path) -> None:
    path = tmp_path / HISTORY_FILENAME
    original = b'[{"id": "old1"}, {"id": "old2"}]'
    path.write_bytes(original)
    path.chmod(0)
    try:
        history = GenerationHistory(tmp_path)
        assert history.count() == 0
        # A save would only need write access to the directory: it is refused.
        new_id = _log(history)
        assert history.get_entry(new_id) is not None
        assert not list(tmp_path.glob("*.corrupt-*"))
    finally:
        path.chmod(stat.S_IRUSR | stat.S_IWUSR)
    assert path.read_bytes() == original
    assert sorted(p.name for p in tmp_path.iterdir()) == [HISTORY_FILENAME]
    # Once the file is readable again, the kept entry is merged into it.
    newest = _log(history)
    assert [e["id"] for e in _on_disk(tmp_path)] == ["old1", "old2", new_id, newest]


def test_a_corrupt_file_that_cannot_be_moved_is_not_overwritten(
    tmp_path: Path,
) -> None:
    path = tmp_path / HISTORY_FILENAME
    path.write_bytes(b"{not json")
    real_replace = os.replace

    def no_quarantine(src: Any, dst: Any) -> None:
        if ".corrupt-" in str(dst):
            raise OSError("read-only")
        real_replace(src, dst)

    with patch.object(history_module.os, "replace", side_effect=no_quarantine):
        history = GenerationHistory(tmp_path)
        entry_id = _log(history)
    assert path.read_bytes() == b"{not json"
    assert history.get_entry(entry_id) is not None


def test_items_that_are_not_entries_are_kept_aside(tmp_path: Path) -> None:
    path = tmp_path / HISTORY_FILENAME
    content = b'[{"id": "a"}, 3, "x", {"id": "b"}]'
    path.write_bytes(content)
    history = GenerationHistory(tmp_path)
    assert history.count() == 2
    (kept,) = tmp_path.glob(f"{HISTORY_FILENAME}.corrupt-*")
    assert kept.read_bytes() == content
    entry_id = _log(history)
    assert [e["id"] for e in _on_disk(tmp_path)] == ["a", "b", entry_id]
    assert kept.read_bytes() == content


def test_list_entries_is_newest_first_and_bounded(tmp_path: Path) -> None:
    history = GenerationHistory(tmp_path)
    ids = [_log(history, params={"i": i}) for i in range(5)]
    _log(history, tool="edit_image")
    page = history.list_entries(limit=2, offset=1, tool_filter="generate_image")
    assert [e["id"] for e in page] == [ids[3], ids[2]]
    assert history.count(tool_filter="generate_image") == 5
    assert history.count() == 6
    for limit, offset in ((0, 0), (1, -1)):
        with pytest.raises(ValueError):
            history.list_entries(limit=limit, offset=offset)


def test_two_processes_sharing_a_directory_keep_both_sets(tmp_path: Path) -> None:
    one = GenerationHistory(tmp_path)
    two = GenerationHistory(tmp_path)
    logged = []
    for i in range(3):
        logged.append(_log(one, params={"from": "one", "i": i}))
        logged.append(_log(two, params={"from": "two", "i": i}))
    assert [e["id"] for e in _on_disk(tmp_path)] == logged
    assert one.count() == two.count() == 6
    assert one.get_entry(logged[-1]) is not None


def test_a_deleted_file_starts_a_new_history(tmp_path: Path) -> None:
    history = GenerationHistory(tmp_path)
    _log(history)
    (tmp_path / HISTORY_FILENAME).unlink()
    assert history.count() == 0
    entry_id = _log(history)
    assert [e["id"] for e in _on_disk(tmp_path)] == [entry_id]


def test_get_history_follows_the_output_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    history_module.reset_history()
    config = Config.load(tmp_path / "config.yaml")
    config.storage.output_dir = tmp_path / "a"
    monkeypatch.setattr(config_module, "_config", config)
    first = REAL_GET_HISTORY()
    assert REAL_GET_HISTORY() is first
    assert first.path == tmp_path / "a" / HISTORY_FILENAME
    # Nothing is created until an entry is logged.
    assert not (tmp_path / "a").exists()
    config.storage.output_dir = tmp_path / "b"
    second = REAL_GET_HISTORY()
    assert second is not first
    assert second.path == tmp_path / "b" / HISTORY_FILENAME
    history_module.reset_history()
