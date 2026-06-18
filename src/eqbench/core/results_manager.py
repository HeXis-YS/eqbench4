"""Thread-safe results management with atomic writes and resume support."""

from __future__ import annotations

import json
import logging
import os
import threading
from copy import deepcopy
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class ResultsManager:
    """
    Manages loading and saving evaluation results to a JSON file
    in a thread-safe and atomic manner.

    Supports:
        - Resuming incomplete runs
        - Thread-safe concurrent writes
        - Atomic file updates (write to temp, then rename)
        - Per-conversation and per-scenario tracking
    """

    def __init__(self, filepath: str | Path):
        self.filepath = Path(filepath)
        self.lock = threading.Lock()
        self.data = self._load()

    def is_completed(
        self,
        run_id: str,
        scenario_id: str,
        convo_index: int,
    ) -> bool:
        """
        Check if a conversation is complete.

        A conversation is complete if it exists and has completed=True.
        """
        with self.lock:
            try:
                convo = self.data[run_id][scenario_id][convo_index]
                return convo is not None and convo.get("completed") is True
            except (KeyError, IndexError, TypeError):
                return False

    def get_conversation(
        self,
        run_id: str,
        scenario_id: str,
        convo_index: int,
    ) -> dict[str, Any] | None:
        """
        Get a conversation record if it exists.

        Returns None if not found.
        """
        with self.lock:
            try:
                return self.data[run_id][scenario_id][convo_index]
            except (KeyError, IndexError, TypeError):
                return None

    def save_result(
        self,
        run_id: str,
        scenario_id: str,
        convo_index: int,
        conversation_data: dict[str, Any],
    ) -> None:
        """
        Save or update a conversation result.

        This method is thread-safe and performs atomic writes.
        Can be called multiple times during a conversation to save progress.
        """
        with self.lock:
            # Ensure nested structure exists
            run_results = self.data.setdefault(run_id, {})
            scenario_results = run_results.setdefault(scenario_id, [])

            # Extend list if needed
            while len(scenario_results) <= convo_index:
                scenario_results.append(None)

            scenario_results[convo_index] = conversation_data
            self._atomic_write()

        status = "completed" if conversation_data.get("completed") else "in_progress"
        logger.debug(f"Saved {status} result for {scenario_id} [convo {convo_index}]")

    def save_run_meta(self, run_id: str, meta: dict[str, Any]) -> None:
        """Save metadata for a run (model info, timestamps, etc.)."""
        with self.lock:
            run_results = self.data.setdefault(run_id, {})
            run_results["__meta__"] = meta
            self._atomic_write()

    def get_run_meta(self, run_id: str) -> dict[str, Any] | None:
        """Get metadata for a run."""
        with self.lock:
            return self.data.get(run_id, {}).get("__meta__")

    def get_incomplete_conversations(
        self, run_id: str
    ) -> list[tuple[str, int, dict[str, Any]]]:
        """
        Get all incomplete conversations for a run.

        Returns list of (scenario_id, convo_index, conversation_data) tuples.
        """
        incomplete = []
        with self.lock:
            run_data = self.data.get(run_id, {})
            for scenario_id, scenario_results in run_data.items():
                if scenario_id == "__meta__":
                    continue
                if not isinstance(scenario_results, list):
                    continue
                for idx, convo in enumerate(scenario_results):
                    if convo and not convo.get("completed"):
                        incomplete.append((scenario_id, idx, convo))
        return incomplete

    def count_completed(self, run_id: str) -> int:
        """Count completed conversations in a run."""
        count = 0
        with self.lock:
            run_data = self.data.get(run_id, {})
            for scenario_id, scenario_results in run_data.items():
                if scenario_id == "__meta__":
                    continue
                if not isinstance(scenario_results, list):
                    continue
                for convo in scenario_results:
                    if convo and convo.get("completed"):
                        count += 1
        return count

    def get_all_completed(self, run_id: str) -> list[dict[str, Any]]:
        """
        Get all completed conversations for a run.

        Returns list of conversation data dicts.
        """
        completed = []
        with self.lock:
            run_data = self.data.get(run_id, {})
            for scenario_id, scenario_results in run_data.items():
                if scenario_id == "__meta__":
                    continue
                if not isinstance(scenario_results, list):
                    continue
                for convo in scenario_results:
                    if convo and convo.get("completed"):
                        completed.append(deepcopy(convo))
        return completed

    def _load(self) -> dict[str, Any]:
        """Load data from file, or return empty dict if not exists."""
        if self.filepath.exists():
            try:
                with open(self.filepath, "r", encoding="utf-8") as f:
                    return json.load(f)
            except json.JSONDecodeError:
                logger.warning(
                    f"Could not decode JSON from {self.filepath}. Starting fresh."
                )
                return {}
        return {}

    def _atomic_write(self) -> None:
        """Write data atomically using temp file + rename."""
        # Ensure parent directory exists
        self.filepath.parent.mkdir(parents=True, exist_ok=True)

        tmp = self.filepath.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, self.filepath)
