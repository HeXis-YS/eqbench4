"""Directory-based results management for ELO ranking."""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from eqbench.ranking.matchup_selection import create_matchup_signature

logger = logging.getLogger(__name__)


class EloResultsManager:
    """
    Manages pairwise matchups across a directory of per-model result files.

    Each model's results.json contains:
    - Run data (conversations, scores)
    - __pairwise__ section with matchups generated during that model's ELO run

    ELO computation aggregates __pairwise__ sections from all files in directory.
    """

    def __init__(self, results_dir: Path):
        """
        Initialize the results manager.

        Args:
            results_dir: Directory containing per-model result files
        """
        self.results_dir = Path(results_dir)
        self.lock = threading.Lock()

    def get_all_result_files(self) -> List[Path]:
        """
        Return all .json files in results_dir (excluding elo_results.json).

        Returns:
            List of Path objects for result files
        """
        if not self.results_dir.exists():
            return []

        return [
            f
            for f in self.results_dir.glob("*.json")
            if f.name != "elo_results.json"
        ]

    def _load_json(self, path: Path) -> Dict[str, Any]:
        """Load JSON file with error handling."""
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, FileNotFoundError) as e:
            logger.warning(f"Could not load {path}: {e}")
            return {}

    def _get_signature(self, comp: Dict[str, Any]) -> Tuple:
        """Get matchup signature from a comparison dict."""
        pair = comp.get("pair", {})
        return create_matchup_signature(
            pair.get("model_a", ""),
            pair.get("model_b", ""),
            comp.get("scenario_id", ""),
            comp.get("iteration_index", 0),
        )

    def load_all_pairwise_comparisons(self) -> List[Dict[str, Any]]:
        """
        Scan all result files and aggregate __pairwise__ sections.

        Looks for __pairwise__ inside each run_id in the file structure:
        {run_id: {__meta__: {...}, __pairwise__: [...], scenario_id: [...], ...}}

        Deduplicates by matchup signature.

        Returns:
            List of all unique comparison dicts
        """
        all_comparisons: List[Dict[str, Any]] = []
        seen_signatures: Set[Tuple] = set()
        files_with_pairwise = 0

        for result_file in self.get_all_result_files():
            data = self._load_json(result_file)
            file_pairwise_count = 0

            # Look inside each run_id for __pairwise__
            for run_id, run_data in data.items():
                if run_id.startswith("__"):
                    continue
                if not isinstance(run_data, dict):
                    continue

                pairwise = run_data.get("__pairwise__", [])
                file_pairwise_count += len(pairwise)

                for comp in pairwise:
                    if "error" in comp:
                        continue

                    sig = self._get_signature(comp)
                    if sig not in seen_signatures:
                        all_comparisons.append(comp)
                        seen_signatures.add(sig)

            if file_pairwise_count > 0:
                files_with_pairwise += 1
                logger.debug(f"Found {file_pairwise_count} pairwise entries in {result_file.name}")

        logger.info(
            f"Loaded {len(all_comparisons)} unique pairwise comparisons "
            f"from {len(self.get_all_result_files())} files ({files_with_pairwise} with __pairwise__) "
            f"[dir: {self.results_dir.resolve()}]"
        )
        return all_comparisons

    def get_existing_matchups(self) -> Set[Tuple]:
        """
        Return set of existing matchup signatures across all files.

        Looks inside each run_id for __pairwise__ sections.

        Returns:
            Set of (model_a, model_b, scenario_id, iter_idx) tuples
        """
        existing: Set[Tuple] = set()

        for result_file in self.get_all_result_files():
            data = self._load_json(result_file)

            # Look inside each run_id for __pairwise__
            for run_id, run_data in data.items():
                if run_id.startswith("__"):
                    continue
                if not isinstance(run_data, dict):
                    continue

                pairwise = run_data.get("__pairwise__", [])

                for comp in pairwise:
                    if "error" in comp:
                        continue
                    sig = self._get_signature(comp)
                    existing.add(sig)

        return existing

    def add_comparisons_to_run(
        self,
        output_file: Path,
        run_id: str,
        comparisons: List[Dict[str, Any]],
    ) -> int:
        """
        Add new comparisons to the __pairwise__ section of a specific run.

        Saves to output_file under run_id's __pairwise__ key.
        Structure: {run_id: {..., __pairwise__: [...]}}

        Args:
            output_file: Path to the results file
            run_id: Run identifier within the file
            comparisons: List of comparison dicts to add

        Returns:
            Number of new comparisons added (duplicates are skipped)
        """
        with self.lock:
            # Load existing data
            if output_file.exists():
                data = self._load_json(output_file)
            else:
                data = {}

            # Ensure run_id exists
            if run_id not in data:
                data[run_id] = {}

            run_data = data[run_id]

            # Get or create __pairwise__ section within the run
            pairwise = run_data.setdefault("__pairwise__", [])

            # Build set of existing signatures
            existing_sigs = {self._get_signature(c) for c in pairwise if "error" not in c}

            # Add new comparisons, skipping duplicates
            new_count = 0
            for comp in comparisons:
                sig = self._get_signature(comp)
                if sig not in existing_sigs:
                    pairwise.append(comp)
                    existing_sigs.add(sig)
                    new_count += 1

            # Save atomically
            self._atomic_write(data, output_file)

            logger.info(
                f"Added {new_count} new comparisons to {output_file.name}[{run_id}] "
                f"(total: {len(pairwise)}) [path: {output_file.resolve()}]"
            )
            return new_count

    def get_comparisons_for_solver(
        self,
        elo_snapshot: Optional[Dict[str, float]] = None,
        rank_window: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Get comparisons filtered for rating solves.

        If rank_window is provided and elo_snapshot contains ratings,
        only comparisons between models within ±rank_window positions are included.

        Args:
            elo_snapshot: Dict mapping model names to ELO ratings
            rank_window: Maximum rank distance to include (None = no filtering)

        Returns:
            Filtered list of comparison dicts
        """
        all_comparisons = self.load_all_pairwise_comparisons()

        if rank_window is None or elo_snapshot is None:
            return all_comparisons

        # Build ladder from snapshot
        ladder = sorted(elo_snapshot.keys(), key=lambda m: elo_snapshot.get(m, 1200.0))
        pos = {m: i for i, m in enumerate(ladder)}

        # Filter by rank window
        filtered = []
        for comp in all_comparisons:
            pair = comp.get("pair", {})
            model_a = pair.get("model_a")
            model_b = pair.get("model_b")

            if model_a not in pos or model_b not in pos:
                # Include comparisons with unknown models
                filtered.append(comp)
                continue

            if abs(pos[model_a] - pos[model_b]) <= rank_window:
                filtered.append(comp)

        logger.info(
            f"Filtered to {len(filtered)} comparisons within ±{rank_window} ranks "
            f"(from {len(all_comparisons)} total)"
        )
        return filtered

    def load_elo_results(self) -> Dict[str, Any]:
        """
        Load existing ELO ratings if present.

        Returns:
            Dict with 'model_ratings' and '__meta__' keys, or empty dict
        """
        elo_path = self.results_dir / "elo_results.json"
        if elo_path.exists():
            return self._load_json(elo_path)
        return {}

    def save_elo_results(self, model_ratings: Dict[str, Dict[str, float]]) -> None:
        """
        Save computed ratings to results_dir/elo_results.json.

        Args:
            model_ratings: Dict mapping model names to rating dicts
        """
        with self.lock:
            elo_path = self.results_dir / "elo_results.json"

            # Count comparisons
            total_comparisons = len(self.load_all_pairwise_comparisons())

            data = {
                "model_ratings": model_ratings,
                "__meta__": {
                    "last_computed": datetime.now(timezone.utc).isoformat(),
                    "total_comparisons": total_comparisons,
                    "models_ranked": len(model_ratings),
                    "rating_solver": "soft-bradley-terry",
                },
            }

            self._atomic_write(data, elo_path)
            logger.info(f"Saved ELO results for {len(model_ratings)} models to {elo_path}")

    def remove_model(
        self,
        model_name: str,
        archive_dir: Optional[Path] = None,
    ) -> None:
        """
        Remove a model from the leaderboard.

        1. Find all matchups involving model_name across all files
        2. Move those matchups to model_name's file
        3. Move that file to archive_dir (or delete if None)

        Args:
            model_name: Name of the model to remove
            archive_dir: Directory to move the model's file to (None = delete)
        """
        with self.lock:
            model_file = self._get_model_file_path(model_name)
            model_matchups: List[Dict[str, Any]] = []

            # Collect matchups from all files and remove from source files
            for result_file in self.get_all_result_files():
                if result_file == model_file:
                    continue

                data = self._load_json(result_file)
                pairwise = data.get("__pairwise__", [])

                # Separate matchups involving model_name
                keep = []
                remove = []
                for comp in pairwise:
                    pair = comp.get("pair", {})
                    if model_name in (pair.get("model_a"), pair.get("model_b")):
                        remove.append(comp)
                    else:
                        keep.append(comp)

                if remove:
                    model_matchups.extend(remove)
                    data["__pairwise__"] = keep
                    self._atomic_write(data, result_file)
                    logger.info(
                        f"Removed {len(remove)} matchups involving {model_name} "
                        f"from {result_file.name}"
                    )

            # Add collected matchups to model's file
            if model_matchups and model_file.exists():
                data = self._load_json(model_file)
                pairwise = data.setdefault("__pairwise__", [])
                pairwise.extend(model_matchups)
                self._atomic_write(data, model_file)

            # Move or delete model's file
            if model_file.exists():
                if archive_dir:
                    archive_dir = Path(archive_dir)
                    archive_dir.mkdir(parents=True, exist_ok=True)
                    dest = archive_dir / model_file.name
                    model_file.rename(dest)
                    logger.info(f"Archived {model_file.name} to {dest}")
                else:
                    model_file.unlink()
                    logger.info(f"Deleted {model_file.name}")

    def collect_scenario_results(self) -> Dict[str, Dict[str, Dict[int, Dict[str, Any]]]]:
        """
        Collect all completed conversation results from result files.

        Returns:
            {model_name: {scenario_id: {iter_idx: convo_data}}}
        """
        all_results: Dict[str, Dict[str, Dict[int, Dict[str, Any]]]] = {}

        for result_file in self.get_all_result_files():
            data = self._load_json(result_file)

            for run_id, run_data in data.items():
                if run_id.startswith("__"):
                    continue

                if not isinstance(run_data, dict):
                    continue

                # Get model name from run metadata
                meta = run_data.get("__meta__", {})
                model_name = meta.get("evaluated_model")

                if not model_name:
                    continue

                model_results = all_results.setdefault(model_name, {})

                for scenario_id, convos in run_data.items():
                    if scenario_id == "__meta__":
                        continue

                    if not isinstance(convos, list):
                        continue

                    scenario_results = model_results.setdefault(scenario_id, {})

                    for idx, convo in enumerate(convos):
                        if convo and convo.get("completed"):
                            scenario_results[idx] = convo

        return all_results

    def _atomic_write(self, data: Dict[str, Any], path: Path) -> None:
        """Write data atomically using temp file + rename."""
        # Ensure parent directory exists
        path.parent.mkdir(parents=True, exist_ok=True)

        tmp = path.with_suffix(".json.tmp")
        logger.debug(f"[_atomic_write] Writing to tmp: {tmp}")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.debug(f"[_atomic_write] Replacing {path} with {tmp}")
        os.replace(tmp, path)
        logger.info(f"[_atomic_write] Successfully wrote {path} (size: {path.stat().st_size} bytes)")

    def delete_comparisons_for_model(self, model_name: str) -> int:
        """
        Delete all pairwise comparisons involving a specific model from all result files.

        This removes comparisons from the __pairwise__ sections of all runs in all files
        where the model appears as either model_a or model_b.

        Args:
            model_name: Name of the model whose comparisons should be deleted

        Returns:
            Total number of comparisons deleted
        """
        total_deleted = 0

        with self.lock:
            for result_file in self.get_all_result_files():
                data = self._load_json(result_file)
                file_modified = False
                file_deleted = 0

                # Look inside each run_id for __pairwise__
                for run_id, run_data in data.items():
                    if run_id.startswith("__"):
                        continue
                    if not isinstance(run_data, dict):
                        continue

                    pairwise = run_data.get("__pairwise__", [])
                    if not pairwise:
                        continue

                    # Filter out comparisons involving the model
                    original_count = len(pairwise)
                    filtered = [
                        comp for comp in pairwise
                        if model_name not in (
                            comp.get("pair", {}).get("model_a"),
                            comp.get("pair", {}).get("model_b"),
                        )
                    ]

                    removed = original_count - len(filtered)
                    if removed > 0:
                        run_data["__pairwise__"] = filtered
                        file_modified = True
                        file_deleted += removed

                if file_modified:
                    self._atomic_write(data, result_file)
                    logger.info(
                        f"Deleted {file_deleted} comparisons involving {model_name} "
                        f"from {result_file.name}"
                    )
                    total_deleted += file_deleted

        logger.info(f"Total deleted: {total_deleted} comparisons involving {model_name}")
        return total_deleted
