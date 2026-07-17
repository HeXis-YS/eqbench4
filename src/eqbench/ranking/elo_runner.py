"""Main ELO orchestration for EQBench4 using TrueSkill-based pairwise comparisons."""

from __future__ import annotations

import logging
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from eqbench.core.config import JudgeConfig
from eqbench.ranking.config import (
    DEFAULT_ELO,
    LOCAL_DELTA_CI_RADIUS,
    MAX_STAGE_LOOPS,
    SAMPLING_SCHEDULE,
    TRUESKILL_BOOTSTRAP_JOBS,
    TRUESKILL_BOOTSTRAP_RESAMPLES,
    TRUESKILL_BOOTSTRAP_SOLVER_TRIALS,
    TRUESKILL_EXPANSION_MODE,
    TRUESKILL_NUM_TRIALS_FINAL,
    TRUESKILL_SIGMA,
    WIN_MARGIN_BIN_SIZE,
)
from eqbench.ranking.matchup_selection import (
    _pick_matchups,
    create_matchup_signature,
    nested_evenly_spaced,
    update_existing_matchups_from_comparisons,
)
from eqbench.ranking.pairwise_judging import run_pairwise_comparisons_parallel
from eqbench.ranking.results_manager import EloResultsManager
from eqbench.ranking.trueskill_solver import (
    compute_local_delta_percentile_bootstrap_ratings,
    normalize_elo_scores,
    solve_with_trueskill,
)

logger = logging.getLogger(__name__)


def _models_in_comparisons(comparisons: List[Dict[str, Any]]) -> Set[str]:
    """Extract set of all model names from comparison list."""
    models: Set[str] = set()
    for comp in comparisons:
        if "error" in comp:
            continue
        pair = comp.get("pair", {})
        model_a = pair.get("model_a")
        model_b = pair.get("model_b")
        if model_a:
            models.add(model_a)
        if model_b:
            models.add(model_b)
    return models


def _find_common_scenarios(
    results_a: Dict[str, Dict[int, Dict[str, Any]]],
    results_b: Dict[str, Dict[int, Dict[str, Any]]],
) -> List[Tuple[str, int]]:
    """
    Find scenarios/iterations that both models have completed.

    Returns list of (scenario_id, iter_idx) tuples, sorted for determinism.
    """
    common = []
    # Sort scenario IDs for deterministic iteration order
    common_scenario_ids = sorted(set(results_a.keys()) & set(results_b.keys()))
    for scenario_id in common_scenario_ids:
        iters_a = results_a[scenario_id]
        iters_b = results_b[scenario_id]
        # Sort iteration indices for deterministic order
        common_iters = sorted(set(iters_a.keys()) & set(iters_b.keys()))
        for iter_idx in common_iters:
            common.append((scenario_id, iter_idx))
    return common


def _build_comparison_tasks(
    test_model: str,
    opponent: str,
    test_results: Dict[str, Dict[int, Dict[str, Any]]],
    opponent_results: Dict[str, Dict[int, Dict[str, Any]]],
    cap: int,
    existing_matchups: Set[Tuple],
) -> List[Dict[str, Any]]:
    """
    Build list of comparison tasks for test_model vs opponent.

    Uses nested_evenly_spaced selection to ensure that smaller caps produce
    subsets of larger caps, providing consistent scenario coverage across
    different sampling depths.

    Args:
        test_model: Model being evaluated
        opponent: Opponent model
        test_results: {scenario_id: {iter_idx: convo_data}} for test model
        opponent_results: Same for opponent
        cap: Maximum number of comparisons to generate
        existing_matchups: Set of matchup signatures to skip

    Returns:
        List of task dicts ready for pairwise judging
    """
    # Sort models alphabetically for consistent ordering
    model_a, model_b = sorted([test_model, opponent])

    # Get sorted common scenarios (already sorted by _find_common_scenarios)
    common = _find_common_scenarios(test_results, opponent_results)

    # Filter out scenarios that already have matchups
    available = []
    for scenario_id, iter_idx in common:
        sig = create_matchup_signature(model_a, model_b, scenario_id, iter_idx)
        if sig not in existing_matchups:
            available.append((scenario_id, iter_idx))

    if not available:
        return []

    # Use nested_evenly_spaced to select scenarios deterministically
    # This ensures smaller caps are subsets of larger caps
    selected = nested_evenly_spaced(available, cap)

    # Build task list from selected scenarios
    tasks = []
    for scenario_id, iter_idx in selected:
        # Get conversation data for each model
        if model_a == test_model:
            data_a = test_results[scenario_id][iter_idx]
            data_b = opponent_results[scenario_id][iter_idx]
        else:
            data_a = opponent_results[scenario_id][iter_idx]
            data_b = test_results[scenario_id][iter_idx]

        tasks.append({
            "model_a": model_a,
            "model_b": model_b,
            "scenario_id": scenario_id,
            "iter_idx": iter_idx,
            "data_a": data_a,
            "data_b": data_b,
        })

    return tasks


def run_elo_analysis(
    results_dir: Path,
    test_model: str,
    judges: List[JudgeConfig],
    judge_ensemble_mode: str = "split",
    parallelism: int = 4,
    output_file: Optional[Path] = None,
    run_id: Optional[str] = None,
    elo_judge_timeout: int = 180,
) -> Tuple[Dict[str, Dict[str, float]], Optional[str]]:
    """
    Run full 4-stage ELO analysis for a test model.

    This function:
    1. Loads existing pairwise comparisons from all result files in results_dir
    2. Runs 4-stage sampling to generate new pairwise comparisons
    3. Saves new comparisons to the output file under run_id's __pairwise__ key
    4. Computes and saves final ELO ratings

    Args:
        results_dir: Directory containing per-model result files
        test_model: Model to evaluate
        judges: List of judge configurations
        judge_ensemble_mode: "split" (round-robin) or "stack" (all judges)
        parallelism: Number of parallel workers for judging
        output_file: Path to save pairwise comparisons (required)
        run_id: Run identifier for saving comparisons (required)

    Returns:
        Tuple of (ratings dict, error message or None)
        ratings dict: {model_name: {elo, elo_norm, sigma, ci_low, ci_high, ...}}
    """
    logger.info(f"[ELO] Starting analysis for '{test_model}'")
    logger.info(f"[ELO] Results directory: {results_dir}")

    error_message: Optional[str] = None
    manager = EloResultsManager(results_dir)

    # Load existing comparisons and matchup signatures
    existing_matchups = manager.get_existing_matchups()
    all_comparisons = manager.load_all_pairwise_comparisons()

    logger.info(f"[ELO] Loaded {len(existing_matchups)} existing matchup signatures")

    # Collect scenario results from all result files
    all_results = manager.collect_scenario_results()
    models_found = set(all_results.keys())

    if test_model not in models_found:
        logger.warning(f"[ELO] No finished tasks found for '{test_model}'")
        models_found.add(test_model)

    # Build initial ELO snapshot from existing ratings
    elo_data = manager.load_elo_results()
    existing_ratings = elo_data.get("model_ratings", {})

    elo_snapshot: Dict[str, float] = {}
    for model in models_found:
        if model in existing_ratings:
            elo_snapshot[model] = existing_ratings[model].get("elo", DEFAULT_ELO)
        else:
            elo_snapshot[model] = DEFAULT_ELO

    # Add models from comparisons that might not have result files
    for model in _models_in_comparisons(all_comparisons):
        if model not in elo_snapshot:
            elo_snapshot[model] = DEFAULT_ELO
            models_found.add(model)

    # Track new comparisons generated this run
    new_comparisons: List[Dict[str, Any]] = []
    current_matchups = existing_matchups.copy()

    # 4-stage sampling loop
    for stage_idx, (
        neighbour_distances,
        matchup_rates_by_distance,
    ) in enumerate(SAMPLING_SCHEDULE, start=1):
        loops = 0
        stable = False

        while (
            (stage_idx == 1 and loops == 0)  # Stage 1: exactly one iteration
            or (stage_idx != 1 and not stable and loops < MAX_STAGE_LOOPS)
        ):
            loops += 1

            # Ensure test_model is in snapshot
            if test_model not in elo_snapshot:
                elo_snapshot[test_model] = DEFAULT_ELO

            # Build ladder sorted by current ELO
            ladder = sorted(elo_snapshot.keys(), key=lambda m: elo_snapshot.get(m, DEFAULT_ELO))

            try:
                rank_old = ladder.index(test_model)
            except ValueError:
                error_message = f"Test model '{test_model}' not found in ELO ladder"
                logger.error(f"[ELO] {error_message}")
                break

            # Select opponents using matchup selection
            opp_indices = _pick_matchups(
                rank_old,
                len(ladder),
                neighbour_distances,
                matchup_rates_by_distance,
            )

            if not opp_indices:
                logger.debug(
                    f"[ELO Stage {stage_idx}] No opponents picked for rank {rank_old}"
                )
                break

            # Build tasks for all opponents, then dispatch in one batch
            # so judge round-robin is global across all matchups
            all_tasks: List[Dict[str, Any]] = []
            for opp_idx in opp_indices:
                opponent = ladder[opp_idx]
                depth = abs(opp_idx - rank_old)

                # Stage 1 samples sparse whole-ladder anchors, one scenario per
                # selected opponent. Later stages cap by exact neighbour depth.
                if neighbour_distances == (None,):
                    cap = 1
                else:
                    try:
                        cap = matchup_rates_by_distance[depth - 1]
                    except IndexError:
                        cap = 0

                if cap <= 0:
                    continue

                tasks = _build_comparison_tasks(
                    test_model,
                    opponent,
                    all_results.get(test_model, {}),
                    all_results.get(opponent, {}),
                    cap,
                    current_matchups,
                )
                all_tasks.extend(tasks)

            # Run all matchups in parallel with global judge round-robin
            round_comparisons = run_pairwise_comparisons_parallel(
                all_tasks,
                judges,
                judge_ensemble_mode,
                max_workers=parallelism,
                existing_matchups=current_matchups,
                timeout=elo_judge_timeout,
            ) if all_tasks else []

            # Log matchup summary
            if round_comparisons:
                per_opponent: Dict[str, List[str]] = defaultdict(list)
                for comp in round_comparisons:
                    if "error" in comp:
                        continue
                    pair = comp.get("pair", {})
                    opp = pair.get("model_b") if pair.get("model_a") == test_model else pair.get("model_a")
                    per_opponent[opp].append(comp.get("scenario_id", ""))

                if per_opponent:
                    block = [
                        "",
                        "=" * 60,
                        f"  Stage-{stage_idx} • Loop {loops}",
                        f"  Test model: {test_model}",
                        f"  New comparisons: {len(round_comparisons)}",
                        "-" * 60,
                    ]
                    for opp, scenarios in sorted(per_opponent.items()):
                        block.append(f"  {opp} → {len(set(scenarios))} scenarios")
                    block.append("=" * 60)
                    logger.info("\n".join(block))

            # Update matchup tracking
            update_existing_matchups_from_comparisons(round_comparisons, current_matchups)
            new_comparisons.extend(round_comparisons)
            all_comparisons.extend(round_comparisons)

            # Log details of round comparisons
            error_count = sum(1 for c in round_comparisons if "error" in c)
            if error_count > 0:
                logger.warning(f"[ELO] {error_count} of {len(round_comparisons)} comparisons had errors")

            # Re-solve ratings (always use full comparison set — shuffle
            # averaging in the solver handles ordering bias)
            comps_for_solver = manager.get_comparisons_for_solver(None, None)
            # Add new comparisons that haven't been saved yet
            new_valid = [c for c in new_comparisons if "error" not in c]
            comps_for_solver.extend(new_valid)

            logger.info(
                f"[ELO] Solver input: {len(comps_for_solver)} total comparisons "
                f"({len(new_valid)} new this run, {len(new_comparisons)} in new_comparisons list)"
            )

            if not comps_for_solver:
                logger.warning("[ELO] No comparisons to solve - skipping TrueSkill update")

            if comps_for_solver:
                models_in_solve = _models_in_comparisons(comps_for_solver)
                new_ratings = solve_with_trueskill(
                    all_models=list(models_in_solve),
                    comparisons=comps_for_solver,
                    bin_size=WIN_MARGIN_BIN_SIZE,
                    use_fixed_initial_ratings=True,
                    expansion_mode=TRUESKILL_EXPANSION_MODE,
                )
                elo_snapshot.update(new_ratings)

            # Check stability
            if test_model not in elo_snapshot:
                elo_snapshot[test_model] = DEFAULT_ELO

            ladder_new = sorted(
                elo_snapshot.keys(),
                key=lambda m: elo_snapshot.get(m, DEFAULT_ELO)
            )

            try:
                rank_new = ladder_new.index(test_model)
            except ValueError:
                rank_new = -1
                error_message = f"Test model '{test_model}' lost during ELO update"
                logger.error(f"[ELO] {error_message}")

            stable = (rank_new == rank_old) and (rank_new != -1)

        # End of stage
        logger.info("-" * 50)
        logger.info(
            f"[ELO] Stage-{stage_idx} finished "
            f"(elo={elo_snapshot.get(test_model, 'N/A'):.1f}, "
            f"reason={'stable rank' if stable else 'max loops reached'})"
        )
        logger.info("-" * 50)

        if error_message:
            break

    # Save new comparisons to the output file under run_id
    if new_comparisons and output_file and run_id:
        logger.info(f"[ELO] Saving {len(new_comparisons)} comparisons to {output_file} (run_id={run_id})")
        count = manager.add_comparisons_to_run(output_file, run_id, new_comparisons)
        logger.info(f"[ELO] Added {count} new comparisons to {output_file.name}[{run_id}]")
    elif new_comparisons:
        logger.warning(f"[ELO] No output_file/run_id provided, comparisons not saved (output_file={output_file}, run_id={run_id})")

    # Final solve with all comparisons
    logger.info("[ELO] Performing final rating calculation")

    final_ratings: Dict[str, Dict[str, float]] = {}

    try:
        # Get all comparisons for final solve
        final_comparisons = manager.load_all_pairwise_comparisons()
        final_comparisons.extend(c for c in new_comparisons if "error" not in c)

        if final_comparisons:
            all_models = list(_models_in_comparisons(final_comparisons).union(models_found))

            bootstrap_ratings = compute_local_delta_percentile_bootstrap_ratings(
                all_models=all_models,
                comparisons=final_comparisons,
                bin_size=WIN_MARGIN_BIN_SIZE,
                base_num_trials=TRUESKILL_NUM_TRIALS_FINAL,
                bootstrap_num_trials=TRUESKILL_BOOTSTRAP_SOLVER_TRIALS,
                n_bootstrap=TRUESKILL_BOOTSTRAP_RESAMPLES,
                bootstrap_jobs=TRUESKILL_BOOTSTRAP_JOBS,
                expansion_mode=TRUESKILL_EXPANSION_MODE,
            )

            mu_map = {model: data["elo"] for model, data in bootstrap_ratings.items()}

            # Normalize scores
            normalized = normalize_elo_scores(mu_map)

            # Build final ratings structure
            for model in all_models:
                data = bootstrap_ratings.get(model, {})
                mu = data.get("elo", DEFAULT_ELO)
                sigma = data.get("sigma", TRUESKILL_SIGMA)
                mu_norm = normalized.get(model, DEFAULT_ELO)
                ci_low = data.get("ci_low", mu)
                ci_high = data.get("ci_high", mu)

                final_ratings[model] = {
                    "elo": round(mu, 2),
                    "elo_norm": round(mu_norm, 2),
                    "sigma": round(sigma, 2),
                    "ci_low": round(ci_low, 2),
                    "ci_high": round(ci_high, 2),
                    "bootstrap_mean": round(data.get("bootstrap_mean", mu), 2),
                    "bootstrap_sd": round(data.get("bootstrap_sd", sigma), 2),
                    "bootstrap_center_offset": round(
                        data.get("bootstrap_center_offset", 0.0),
                        2,
                    ),
                    "base_elo": round(data.get("base_elo", mu), 2),
                    "n_bootstrap": int(data.get("n_bootstrap", 0)),
                    "ci_method": f"local-average-delta percentile r{LOCAL_DELTA_CI_RADIUS}",
                    "local_delta_radius": int(data.get("local_delta_radius", 0)),
                    "local_delta_neighbors": int(data.get("local_delta_neighbors", 0)),
                }

            # Normalize CI bounds
            raw_with_bounds: Dict[str, float] = {}
            for model, data in final_ratings.items():
                raw_with_bounds[model] = data["elo"]
                raw_with_bounds[f"{model}__low"] = data["ci_low"]
                raw_with_bounds[f"{model}__high"] = data["ci_high"]

            norm_with_bounds = normalize_elo_scores(raw_with_bounds)

            for model in final_ratings:
                final_ratings[model]["ci_low_norm"] = round(
                    norm_with_bounds.get(f"{model}__low", final_ratings[model]["elo_norm"]),
                    2
                )
                final_ratings[model]["ci_high_norm"] = round(
                    norm_with_bounds.get(f"{model}__high", final_ratings[model]["elo_norm"]),
                    2
                )

            logger.info("[ELO] Final rating calculation complete")

        else:
            logger.warning("[ELO] No valid comparisons for final solve")
            if not error_message:
                error_message = "No valid comparisons for final solve"

    except Exception as e:
        logger.error(f"[ELO] Final solve failed: {e}", exc_info=True)
        if not error_message:
            error_message = f"Final solve failed: {e}"

    # Save ELO results
    if final_ratings:
        manager.save_elo_results(final_ratings)

    return final_ratings, error_message


def compute_elo_only(
    results_dir: Path,
) -> Dict[str, Dict[str, float]]:
    """
    Compute ELO ratings from existing pairwise comparisons only.

    Does not run any new pairwise judging, just loads existing comparisons
    and solves for ratings.

    Args:
        results_dir: Directory containing per-model result files

    Returns:
        Dict mapping model names to rating dicts
    """
    logger.info(f"[ELO] Computing ratings from existing comparisons in {results_dir}")

    manager = EloResultsManager(results_dir)
    comparisons = manager.load_all_pairwise_comparisons()

    if not comparisons:
        logger.warning("[ELO] No pairwise comparisons found")
        return {}

    all_models = list(_models_in_comparisons(comparisons))
    logger.info(f"[ELO] Found {len(comparisons)} comparisons across {len(all_models)} models")

    bootstrap_ratings = compute_local_delta_percentile_bootstrap_ratings(
        all_models=all_models,
        comparisons=comparisons,
        bin_size=WIN_MARGIN_BIN_SIZE,
        base_num_trials=TRUESKILL_NUM_TRIALS_FINAL,
        bootstrap_num_trials=TRUESKILL_BOOTSTRAP_SOLVER_TRIALS,
        n_bootstrap=TRUESKILL_BOOTSTRAP_RESAMPLES,
        bootstrap_jobs=TRUESKILL_BOOTSTRAP_JOBS,
        expansion_mode=TRUESKILL_EXPANSION_MODE,
    )
    mu_map = {model: data["elo"] for model, data in bootstrap_ratings.items()}

    # Normalize scores
    normalized = normalize_elo_scores(mu_map)

    # Build ratings structure
    ratings: Dict[str, Dict[str, float]] = {}
    for model in all_models:
        data = bootstrap_ratings.get(model, {})
        mu = data.get("elo", DEFAULT_ELO)
        sigma = data.get("sigma", TRUESKILL_SIGMA)
        mu_norm = normalized.get(model, DEFAULT_ELO)
        ci_low = data.get("ci_low", mu)
        ci_high = data.get("ci_high", mu)

        ratings[model] = {
            "elo": round(mu, 2),
            "elo_norm": round(mu_norm, 2),
            "sigma": round(sigma, 2),
            "ci_low": round(ci_low, 2),
            "ci_high": round(ci_high, 2),
            "bootstrap_mean": round(data.get("bootstrap_mean", mu), 2),
            "bootstrap_sd": round(data.get("bootstrap_sd", sigma), 2),
            "bootstrap_center_offset": round(
                data.get("bootstrap_center_offset", 0.0),
                2,
            ),
            "base_elo": round(data.get("base_elo", mu), 2),
            "n_bootstrap": int(data.get("n_bootstrap", 0)),
            "ci_method": f"local-average-delta percentile r{LOCAL_DELTA_CI_RADIUS}",
            "local_delta_radius": int(data.get("local_delta_radius", 0)),
            "local_delta_neighbors": int(data.get("local_delta_neighbors", 0)),
        }

    # Normalize CI bounds
    raw_with_bounds: Dict[str, float] = {}
    for model, data in ratings.items():
        raw_with_bounds[model] = data["elo"]
        raw_with_bounds[f"{model}__low"] = data["ci_low"]
        raw_with_bounds[f"{model}__high"] = data["ci_high"]

    norm_with_bounds = normalize_elo_scores(raw_with_bounds)

    for model in ratings:
        ratings[model]["ci_low_norm"] = round(
            norm_with_bounds.get(f"{model}__low", ratings[model]["elo_norm"]),
            2
        )
        ratings[model]["ci_high_norm"] = round(
            norm_with_bounds.get(f"{model}__high", ratings[model]["elo_norm"]),
            2
        )

    # Save results
    manager.save_elo_results(ratings)

    logger.info(f"[ELO] Computed ratings for {len(ratings)} models")
    return ratings


def print_elo_summary(ratings: Dict[str, Dict[str, float]]) -> None:
    """Print formatted ELO ratings summary."""
    if not ratings:
        print("\nNo ratings to display.")
        return

    print("\n" + "=" * 70)
    print("                         ELO RATINGS")
    print("=" * 70)
    print(f"{'Rank':<6}{'Model':<45}{'ELO':<8}{'CI'}")
    print("-" * 70)

    sorted_models = sorted(
        ratings.items(),
        key=lambda x: x[1].get("elo_norm", x[1].get("elo", 0)),
        reverse=True,
    )

    for rank, (model, data) in enumerate(sorted_models, 1):
        elo = data.get("elo_norm", data.get("elo", 0))
        ci_low = data.get("ci_low_norm", data.get("ci_low", 0))
        ci_high = data.get("ci_high_norm", data.get("ci_high", 0))

        # Truncate model name if too long
        model_display = model[:42] + "..." if len(model) > 45 else model

        print(f"{rank:<6}{model_display:<45}{elo:>7.1f} ({ci_low:.0f}-{ci_high:.0f})")

    print("=" * 70)
