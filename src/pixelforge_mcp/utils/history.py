"""Generation history: one JSON file of tool runs in the output directory.

Every call of a tool that writes files is logged, success or failure, and
the tool returns the entry's ``generation_id``. Entries stay in
``<output_dir>/.pixelforge_history.json`` until that file is deleted.
"""

import contextlib
import json
import logging
import os
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

HISTORY_FILENAME = ".pixelforge_history.json"
"""Name of the history file inside the output directory."""


class GenerationHistory:
    """JSON history of the tools that write files.

    Saves are atomic: the list is written to a temporary file in the same
    directory, flushed to disk and renamed over the history file, so a crash
    never leaves a truncated file. A file that is not a JSON list is renamed
    to ``.pixelforge_history.json.corrupt-<UTC time>`` and kept, and the
    history starts empty; a list holding items that are not objects is
    renamed the same way and its objects are kept. A file that cannot be
    read for another reason (such as permissions), or a bad file that cannot
    be renamed, is never replaced: saves are refused, new entries stay in
    this process, and the file is tried again on the next read.

    The file is re-read whenever it changed on disk, and each save merges
    the entries on disk with this process's new ones, so two servers that
    share one output directory keep each other's entries (a save that lands
    between another process's read and rename can still lose that one
    entry). The server calls these methods from worker threads, so every
    read and write holds one re-entrant lock.
    """

    def __init__(self, output_dir: Path):
        self._log_path = Path(output_dir) / HISTORY_FILENAME
        self._entries: Optional[List[Dict[str, Any]]] = None
        # Entries logged here that the file does not hold yet (a failed save).
        self._unsaved: List[Dict[str, Any]] = []
        # (mtime_ns, size) of the file when it was last read or written.
        self._seen: Optional[Tuple[int, int]] = None
        # The file exists but could not be read or moved aside: never save
        # over it.
        self._blocked = False
        self._lock = threading.RLock()

    @property
    def path(self) -> Path:
        """The history file."""
        return self._log_path

    def _ensure_loaded(self) -> List[Dict[str, Any]]:
        """A snapshot of the entries, re-read from disk when the file changed."""
        with self._lock:
            return list(self._load_locked())

    def _stat(self) -> Optional[Tuple[int, int]]:
        try:
            st = self._log_path.stat()
        except OSError:
            return None
        return (st.st_mtime_ns, st.st_size)

    def _load_locked(self) -> List[Dict[str, Any]]:
        stamp = self._stat()
        if self._entries is not None and stamp == self._seen and not self._blocked:
            return self._entries
        on_disk = self._read_file()
        known = {e.get("id") for e in on_disk}
        self._unsaved = [e for e in self._unsaved if e.get("id") not in known]
        self._entries = on_disk + self._unsaved
        self._seen = self._stat()
        return self._entries

    def _read_file(self) -> List[Dict[str, Any]]:
        """The entries in the file; a corrupt file is kept aside."""
        self._blocked = False
        try:
            with open(self._log_path, encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError:
            return []
        except (json.JSONDecodeError, UnicodeDecodeError):
            return self._quarantine([])
        except OSError as e:
            # For example a permission error: leave the file alone and refuse
            # to save over it until a later read succeeds.
            logger.warning("Could not read the history file: %s", e)
            self._blocked = True
            return []
        if not isinstance(data, list):
            return self._quarantine([])
        entries = [e for e in data if isinstance(e, dict)]
        if len(entries) != len(data):
            logger.warning(
                "History file held %d item(s) that are not entries",
                len(data) - len(entries),
            )
            return self._quarantine(entries)
        return entries

    def _quarantine(self, kept: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Rename a corrupt history file and go on with ``kept``.

        When the rename fails, saves are refused so the file is never
        overwritten.
        """
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        corrupt = self._log_path.with_name(f"{self._log_path.name}.corrupt-{stamp}")
        try:
            os.replace(self._log_path, corrupt)
            logger.warning("History file was corrupt; kept as %s", corrupt.name)
        except OSError as e:
            logger.warning("History file was corrupt and could not be moved: %s", e)
            self._blocked = True
        return kept

    def _save(self) -> None:
        """Write the entries atomically: temporary file, fsync, rename."""
        with self._lock:
            entries = self._load_locked()
            if self._blocked:
                raise OSError(
                    f"{self._log_path} could not be read or moved aside; "
                    "not overwriting it"
                )
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(
                dir=self._log_path.parent,
                prefix=f"{HISTORY_FILENAME}.",
                suffix=".tmp",
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(entries, f, indent=2, default=str)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, self._log_path)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(tmp)
                raise
            self._unsaved = []
            self._seen = self._stat()

    def log(
        self,
        tool: str,
        params: Dict[str, Any],
        success: bool,
        output_paths: Optional[List[str]] = None,
        model: Optional[str] = None,
        error: Optional[str] = None,
    ) -> str:
        """Log one tool run and return its ID (32 hex characters).

        A failed save only logs a warning: the entry stays readable in this
        process and is written with the next successful save.
        """
        entry_id = uuid.uuid4().hex
        entry = {
            "id": entry_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "tool": tool,
            "params": params,
            "success": success,
            "output_paths": output_paths or [],
            "model": model,
            "error": error,
        }
        with self._lock:
            self._load_locked().append(entry)
            self._unsaved.append(entry)
            try:
                self._save()
            except (OSError, TypeError, ValueError) as e:
                logger.warning("Failed to save history: %s", e)
        return entry_id

    def list_entries(
        self,
        limit: int = 20,
        offset: int = 0,
        tool_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Entries newest first, ``limit`` (1 or more) after ``offset`` (0 or more)."""
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if offset < 0:
            raise ValueError("offset must be 0 or more")
        entries = self._ensure_loaded()
        if tool_filter:
            entries = [e for e in entries if e.get("tool") == tool_filter]
        entries.reverse()
        return entries[offset : offset + limit]

    def get_entry(self, entry_id: str) -> Optional[Dict[str, Any]]:
        """Get a specific history entry by ID."""
        for entry in self._ensure_loaded():
            if entry.get("id") == entry_id:
                return entry
        return None

    def count(self, tool_filter: Optional[str] = None) -> int:
        """Count total history entries."""
        entries = self._ensure_loaded()
        if tool_filter:
            return sum(1 for e in entries if e.get("tool") == tool_filter)
        return len(entries)


# One history per output directory, so a config reload that moves the output
# directory also moves the history.
_history: Optional[GenerationHistory] = None
_history_lock = threading.Lock()


def get_history() -> GenerationHistory:
    """The history of the configured output directory."""
    global _history
    from pixelforge_mcp.config import get_config

    path = Path(get_config().storage.output_dir) / HISTORY_FILENAME
    with _history_lock:
        if _history is None or _history.path != path:
            _history = GenerationHistory(path.parent)
        return _history


def reset_history() -> None:
    """Forget the cached history (tests, or after the output directory moved)."""
    global _history
    with _history_lock:
        _history = None
