"""TrueSkill-based rating solver for ELO ranking."""

from __future__ import annotations

import logging
import math
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Set, Tuple

import trueskill

from eqbench.ranking.config import (
    DEFAULT_ANCHOR_MODELS,
    DEFAULT_ELO,
    LOCAL_DELTA_CI_RADIUS,
    TRUESKILL_BOOTSTRAP_JOBS,
    TRUESKILL_BOOTSTRAP_RESAMPLES,
    TRUESKILL_BOOTSTRAP_SOLVER_TRIALS,
    TRUESKILL_BETA,
    TRUESKILL_NUM_TRIALS,
    TRUESKILL_SIGMA,
    TRUESKILL_SOLVER_JOBS,
    TRUESKILL_TAU,
    WIN_MARGIN_BIN_SIZE,
)

logger = logging.getLogger(__name__)


SolverEvent = Tuple[int, int, int, int]
_BOOTSTRAP_WORKER_CONTEXT: Dict[str, Any] = {}


def _percentile(sorted_values: List[float], p: float) -> float:
    if not sorted_values:
        return DEFAULT_ELO
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * p
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def _model_pair_key(comp: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    pair = comp.get("pair", {})
    model_a = pair.get("model_a") or pair.get("test_model")
    model_b = pair.get("model_b") or pair.get("neighbor_model")
    if not model_a or not model_b:
        return None
    return tuple(sorted((model_a, model_b)))


def _group_comparisons_by_pair(
    comparisons: List[Dict[str, Any]],
) -> Dict[Tuple[str, str], List[Dict[str, Any]]]:
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for comp in comparisons:
        if "error" in comp:
            continue
        key = _model_pair_key(comp)
        if key is not None:
            grouped[key].append(comp)
    return dict(grouped)


def _make_pair_stratified_bootstrap_sample(
    comparisons_by_pair: Dict[Tuple[str, str], List[Dict[str, Any]]],
    rng: random.Random,
) -> List[Dict[str, Any]]:
    sampled: List[Dict[str, Any]] = []
    draw_idx = 0
    for pair_key in sorted(comparisons_by_pair):
        stratum = comparisons_by_pair[pair_key]
        for stratum_draw_idx in range(len(stratum)):
            comp = rng.choice(stratum)
            boot_comp = dict(comp)
            original_scenario_id = comp.get("scenario_id", "missing_scenario")
            boot_comp["original_scenario_id"] = original_scenario_id
            boot_comp["scenario_id"] = (
                f"{original_scenario_id}__pair_bootstrap_"
                f"{pair_key[0]}_vs_{pair_key[1]}_{stratum_draw_idx}_{draw_idx}"
            )
            sampled.append(boot_comp)
            draw_idx += 1
    return sampled


def _center_to_baseline(
    ratings: Dict[str, float],
    baseline: Dict[str, float],
) -> Dict[str, float]:
    common = sorted(set(ratings) & set(baseline))
    if not common:
        return dict(ratings)
    sample_mean = sum(ratings[model] for model in common) / len(common)
    base_mean = sum(baseline[model] for model in common) / len(common)
    shift = base_mean - sample_mean
    return {model: rating + shift for model, rating in ratings.items()}


def _nonlocal_bootstrap_once(
    payload: Tuple[Any, ...],
) -> Tuple[int, Dict[str, float]]:
    if len(payload) == 2:
        sample_idx, seed = payload
        all_models = _BOOTSTRAP_WORKER_CONTEXT["all_models"]
        comparisons_by_pair = _BOOTSTRAP_WORKER_CONTEXT["comparisons_by_pair"]
        baseline = _BOOTSTRAP_WORKER_CONTEXT["baseline"]
        bin_size = _BOOTSTRAP_WORKER_CONTEXT["bin_size"]
        solver_trials = _BOOTSTRAP_WORKER_CONTEXT["solver_trials"]
        expansion_mode = _BOOTSTRAP_WORKER_CONTEXT["expansion_mode"]
    else:
        (
            sample_idx,
            seed,
            all_models,
            comparisons_by_pair,
            baseline,
            bin_size,
            solver_trials,
            expansion_mode,
        ) = payload
    rng = random.Random(seed)
    sampled = _make_pair_stratified_bootstrap_sample(comparisons_by_pair, rng)
    ratings = solve_with_trueskill(
        all_models=all_models,
        comparisons=sampled,
        bin_size=bin_size,
        use_fixed_initial_ratings=True,
        return_sigma=False,
        num_trials=solver_trials,
        n_jobs=1,
        expansion_mode=expansion_mode,
    )
    return sample_idx, _center_to_baseline(dict(ratings), baseline)


def _pair_stratified_bootstrap_once(
    payload: Tuple[Any, ...],
) -> Tuple[int, Dict[str, float]]:
    if len(payload) == 2:
        sample_idx, seed = payload
        all_models = _BOOTSTRAP_WORKER_CONTEXT["all_models"]
        comparisons_by_pair = _BOOTSTRAP_WORKER_CONTEXT["comparisons_by_pair"]
        bin_size = _BOOTSTRAP_WORKER_CONTEXT["bin_size"]
        solver_trials = _BOOTSTRAP_WORKER_CONTEXT["solver_trials"]
        expansion_mode = _BOOTSTRAP_WORKER_CONTEXT["expansion_mode"]
    else:
        (
            sample_idx,
            seed,
            all_models,
            comparisons_by_pair,
            bin_size,
            solver_trials,
            expansion_mode,
        ) = payload
    rng = random.Random(seed)
    sampled = _make_pair_stratified_bootstrap_sample(comparisons_by_pair, rng)
    ratings = solve_with_trueskill(
        all_models=all_models,
        comparisons=sampled,
        bin_size=bin_size,
        use_fixed_initial_ratings=True,
        return_sigma=False,
        num_trials=solver_trials,
        n_jobs=1,
        expansion_mode=expansion_mode,
    )
    return sample_idx, dict(ratings)


def _init_nonlocal_bootstrap_worker(
    all_models: List[str],
    comparisons_by_pair: Dict[Tuple[str, str], List[Dict[str, Any]]],
    baseline: Dict[str, float],
    bin_size: int,
    solver_trials: int,
    expansion_mode: str,
) -> None:
    _BOOTSTRAP_WORKER_CONTEXT.clear()
    _BOOTSTRAP_WORKER_CONTEXT.update({
        "all_models": all_models,
        "comparisons_by_pair": comparisons_by_pair,
        "baseline": baseline,
        "bin_size": bin_size,
        "solver_trials": solver_trials,
        "expansion_mode": expansion_mode,
    })


def normalize_elo_scores(
    raw_scores: Dict[str, float],
    anchor_models: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """
    Normalize ELO scores using anchor models.

    Uses linear interpolation between two anchor points to map raw TrueSkill
    mu values to a normalized ELO scale.

    Args:
        raw_scores: Dict mapping model names to raw TrueSkill mu values
        anchor_models: Dict mapping model names to target normalized scores.
                      Must have at least 2 models present in raw_scores.

    Returns:
        Dict mapping model names to normalized ELO scores
    """
    if anchor_models is None:
        anchor_models = DEFAULT_ANCHOR_MODELS
        logger.info(f"Using default anchor models for ELO normalization: {anchor_models}")

    # Find valid anchors (present in raw_scores with numeric values)
    valid_anchors = {
        k: v
        for k, v in anchor_models.items()
        if k in raw_scores and isinstance(raw_scores.get(k), (int, float))
    }

    if len(valid_anchors) < 2:
        logger.warning(
            f"Not enough valid anchor models found in scores ({len(valid_anchors)} found). "
            f"Required 2 from {list(anchor_models.keys())}. Returning raw scores."
        )
        return dict(raw_scores)

    anchor_items = list(valid_anchors.items())
    model_a, target_a = anchor_items[0]
    model_b, target_b = anchor_items[1]

    raw_a = raw_scores[model_a]
    raw_b = raw_scores[model_b]

    if abs(raw_a - raw_b) < 1e-6:
        logger.warning(
            "Anchor models have nearly identical raw scores. "
            "Normalization might be unstable. Using scale=1.0."
        )
        scale = 1.0
    else:
        scale = (target_a - target_b) / (raw_a - raw_b)

    shift = target_a - (scale * raw_a)

    normalized_scores = {}
    for model, score in raw_scores.items():
        if isinstance(score, (int, float)):
            normalized_scores[model] = score * scale + shift
        else:
            normalized_scores[model] = score

    logger.info(
        f"ELO normalization applied using anchors {model_a} ({raw_a:.2f}->{target_a}) "
        f"and {model_b} ({raw_b:.2f}->{target_b}). Scale={scale:.4f}, Shift={shift:.2f}"
    )
    return normalized_scores


def bin_fraction(frac: float, bin_size: int = WIN_MARGIN_BIN_SIZE) -> Tuple[int, int]:
    """
    Convert fraction_for_model into asymmetric pseudo-match counts.

    Maps the win fraction (0.0 to 1.0) into a number of pseudo-wins for
    each side, based on how far the fraction deviates from 0.5.

    Args:
        frac: Win fraction for model A (0.0 = A lost, 0.5 = draw, 1.0 = A won)
        bin_size: Maximum number of pseudo-wins per side

    Returns:
        Tuple (wins_for_a, wins_for_b)
    """
    # Clamp input
    frac = max(0.0, min(1.0, frac))
    eps = 1e-9
    step = 0.5 / bin_size  # Width of each chunk

    # Exact draw
    if abs(frac - 0.5) < eps:
        return 1, 1

    # Model A wins
    if frac > 0.5:
        margin = frac - 0.5
        wins_a = max(1, min(bin_size, math.ceil(margin / step)))
        wins_b = 0
        return wins_a, wins_b

    # Model A loses
    margin = 0.5 - frac
    wins_b = max(1, min(bin_size, math.ceil(margin / step)))
    wins_a = 0
    return wins_a, wins_b


def base3_margin6_fraction(frac: float) -> Tuple[int, int]:
    """
    Experimental bootstrap expansion mode: 3 base wins plus 1-6 margin wins.
    """
    frac = max(0.0, min(1.0, frac))
    if abs(frac - 0.5) < 1e-9:
        return 1, 1

    margin_strength = abs(frac - 0.5) * 2.0
    additional = max(1, min(6, math.ceil(margin_strength * 6)))
    wins = 3 + additional
    if frac > 0.5:
        return wins, 0
    return 0, wins


def _get_fraction_for_pair(
    comparisons: List[Dict[str, Any]],
    model_a: str,
    model_b: str,
) -> Optional[float]:
    """
    Get pre-computed fraction for model_a from a group of comparisons.

    Uses the fraction_for_model_a value computed during pairwise judging,
    which properly handles weighted dimensions and judge averaging.

    Args:
        comparisons: List of comparison dicts for this matchup
        model_a: First model name (alphabetically first)
        model_b: Second model name

    Returns:
        Fraction for model_a (0.0 to 1.0), or None if not available
    """
    fracs = []

    for comp in comparisons:
        aggregated = comp.get("aggregated", {})
        pair = comp.get("pair", {})

        # EQBench4 format with pre-computed fraction
        if "fraction_for_model_a" in aggregated:
            comp_model_a = pair.get("model_a", "")
            if comp_model_a == model_a:
                fracs.append(aggregated["fraction_for_model_a"])
            else:
                # Flip fraction if models are reversed
                fracs.append(1.0 - aggregated["fraction_for_model_a"])

        # Legacy EQBench3 format
        elif "fraction_for_test" in comp:
            test_model = pair.get("test_model", "")
            if test_model == model_a:
                fracs.append(comp["fraction_for_test"])
            else:
                fracs.append(1.0 - comp["fraction_for_test"])

    if fracs:
        return sum(fracs) / len(fracs)
    return None


def _normal_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _normal_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _rate_1vs1_direct(
    winner_mu: float,
    winner_sigma: float,
    loser_mu: float,
    loser_sigma: float,
) -> Tuple[float, float, float, float]:
    """
    Direct decisive 1v1 TrueSkill update.

    This matches the TrueSkill factor graph for the common 1v1, non-draw case
    used by the EQBench pseudo-match expansion, without rebuilding a factor
    graph for every pseudo-match.
    """
    winner_variance = winner_sigma * winner_sigma + TRUESKILL_TAU * TRUESKILL_TAU
    loser_variance = loser_sigma * loser_sigma + TRUESKILL_TAU * TRUESKILL_TAU
    c = math.sqrt(2.0 * TRUESKILL_BETA * TRUESKILL_BETA + winner_variance + loser_variance)
    t = (winner_mu - loser_mu) / c

    denom = _normal_cdf(t)
    v = (_normal_pdf(t) / denom) if denom else -t
    w = v * (v + t)
    if not (0.0 < w < 1.0):
        raise FloatingPointError("direct TrueSkill update produced invalid variance factor")

    winner_mean_delta = (winner_variance / c) * v
    loser_mean_delta = (loser_variance / c) * v
    winner_sigma_new = math.sqrt(winner_variance * (1.0 - (winner_variance / (c * c)) * w))
    loser_sigma_new = math.sqrt(loser_variance * (1.0 - (loser_variance / (c * c)) * w))

    return (
        winner_mu + winner_mean_delta,
        winner_sigma_new,
        loser_mu - loser_mean_delta,
        loser_sigma_new,
    )


def _rate_1vs1_draw_with_library(
    model_a_mu: float,
    model_a_sigma: float,
    model_b_mu: float,
    model_b_sigma: float,
    ts_env: trueskill.TrueSkill,
) -> Tuple[float, float, float, float]:
    """
    Preserve exact current behavior for rare exact-draw pseudo-matches.

    With draw_probability=0, direct draw equations are a degenerate corner.
    Draws are rare in the current data, so falling back keeps parity while the
    decisive updates get the speed benefit.
    """
    r_a = ts_env.Rating(mu=model_a_mu, sigma=model_a_sigma)
    r_b = ts_env.Rating(mu=model_b_mu, sigma=model_b_sigma)
    r_a, r_b = trueskill.rate_1vs1(r_a, r_b, drawn=True, env=ts_env)
    return r_a.mu, r_a.sigma, r_b.mu, r_b.sigma


def _prepare_solver_events(
    all_models: List[str],
    comparisons: List[Dict[str, Any]],
    bin_size: int,
    expansion_mode: str = "default",
) -> Tuple[List[SolverEvent], Set[int], Dict[str, int]]:
    grouped: Dict[Tuple, List[Dict[str, Any]]] = defaultdict(list)
    skipped_reasons: Dict[str, int] = defaultdict(int)
    model_to_idx = {model: idx for idx, model in enumerate(all_models)}

    for comp in comparisons:
        if "error" in comp:
            skipped_reasons["has_error"] += 1
            continue
        if "pair" not in comp:
            skipped_reasons["missing_pair"] += 1
            continue
        if "scenario_id" not in comp:
            skipped_reasons["missing_scenario_id"] += 1
            continue

        pair = comp.get("pair", {})
        model_a = pair.get("model_a") or pair.get("test_model")
        model_b = pair.get("model_b") or pair.get("neighbor_model")
        scenario_id = comp.get("scenario_id")
        iter_idx = comp.get("iteration_index")
        if iter_idx is None:
            iter_idx = pair.get("iteration_index")

        if not model_a:
            skipped_reasons["missing_model_a"] += 1
            continue
        if not model_b:
            skipped_reasons["missing_model_b"] += 1
            continue
        if iter_idx is None:
            skipped_reasons["missing_iter_idx"] += 1
            continue

        m1, m2 = sorted([model_a, model_b])
        grouped[(m1, m2, scenario_id, str(iter_idx))].append(comp)

    events: List[SolverEvent] = []
    active_model_indices: Set[int] = set()
    for group_key, group in grouped.items():
        model_a, model_b, _, _ = group_key
        if model_a not in model_to_idx or model_b not in model_to_idx:
            skipped_reasons["model_not_in_all_models"] += 1
            continue

        frac = _get_fraction_for_pair(group, model_a, model_b)
        frac = 0.5 if frac is None else frac
        if expansion_mode == "default":
            wins_a, wins_b = bin_fraction(frac, bin_size=bin_size)
        elif expansion_mode == "base3-margin6":
            wins_a, wins_b = base3_margin6_fraction(frac)
        else:
            raise ValueError(f"Unknown TrueSkill expansion mode: {expansion_mode}")
        idx_a = model_to_idx[model_a]
        idx_b = model_to_idx[model_b]
        events.append((idx_a, idx_b, wins_a, wins_b))
        active_model_indices.add(idx_a)
        active_model_indices.add(idx_b)

    return events, active_model_indices, dict(skipped_reasons)


def _run_single_direct_trial_worker(
    args: Tuple[
        int,
        List[SolverEvent],
        int,
        Set[int],
        List[float],
    ],
) -> Tuple[int, List[float], List[float]]:
    trial_idx, events, model_count, active_model_indices, initial_mu = args
    trial_events = list(events)
    rng = random.Random(trial_idx * 7 + 42)
    rng.shuffle(trial_events)

    mu = list(initial_mu)
    sigma = [TRUESKILL_SIGMA] * model_count
    ts_env: Optional[trueskill.TrueSkill] = None

    for idx_a, idx_b, wins_a, wins_b in trial_events:
        if idx_a not in active_model_indices or idx_b not in active_model_indices:
            continue
        if idx_a == idx_b:
            continue

        try:
            if wins_a == 1 and wins_b == 1:
                if ts_env is None:
                    ts_env = trueskill.TrueSkill(
                        mu=DEFAULT_ELO,
                        sigma=TRUESKILL_SIGMA,
                        beta=TRUESKILL_BETA,
                        tau=TRUESKILL_TAU,
                        draw_probability=0.0,
                    )
                mu_a, sigma_a, mu_b, sigma_b = _rate_1vs1_draw_with_library(
                    mu[idx_a],
                    sigma[idx_a],
                    mu[idx_b],
                    sigma[idx_b],
                    ts_env,
                )
                mu[idx_a], sigma[idx_a] = mu_a, sigma_a
                mu[idx_b], sigma[idx_b] = mu_b, sigma_b
                continue

            for _ in range(wins_a):
                mu_a, sigma_a, mu_b, sigma_b = _rate_1vs1_direct(
                    mu[idx_a],
                    sigma[idx_a],
                    mu[idx_b],
                    sigma[idx_b],
                )
                mu[idx_a], sigma[idx_a] = mu_a, sigma_a
                mu[idx_b], sigma[idx_b] = mu_b, sigma_b

            for _ in range(wins_b):
                mu_b, sigma_b, mu_a, sigma_a = _rate_1vs1_direct(
                    mu[idx_b],
                    sigma[idx_b],
                    mu[idx_a],
                    sigma[idx_a],
                )
                mu[idx_a], sigma[idx_a] = mu_a, sigma_a
                mu[idx_b], sigma[idx_b] = mu_b, sigma_b
        except Exception:
            continue

    return trial_idx, mu, sigma


def _run_single_trueskill_trial(
    paired_comparisons: List[Dict[str, Any]],
    all_models: List[str],
    active_models: Set[str],
    initial_ratings: Dict[str, float],
    bin_size: int,
    use_fixed_initial_ratings: bool,
    ts_env: trueskill.TrueSkill,
    debug: bool = False,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Run a single TrueSkill update pass over the given (pre-shuffled) comparisons.

    Returns:
        (mu_map, sigma_map) for all models.
    """
    # Initialize fresh ratings for this trial
    ratings: Dict[str, trueskill.Rating] = {}
    for model in all_models:
        if model in active_models and use_fixed_initial_ratings:
            start_mu = DEFAULT_ELO
        elif model in initial_ratings:
            start_mu = initial_ratings[model]
        else:
            start_mu = DEFAULT_ELO
        ratings[model] = ts_env.Rating(mu=start_mu, sigma=TRUESKILL_SIGMA)

    for comp in paired_comparisons:
        frac = comp["fraction_for_a"]
        pair = comp["pair"]
        model_a = pair["model_a"]
        model_b = pair["model_b"]

        if model_a not in ratings or model_b not in ratings:
            continue
        if model_a == model_b:
            continue

        wins_a, wins_b = bin_fraction(frac, bin_size=bin_size)

        try:
            if wins_a == 1 and wins_b == 1:
                r_a, r_b = ts_env.rate_1vs1(ratings[model_a], ratings[model_b], drawn=True)
                ratings[model_a], ratings[model_b] = r_a, r_b
            else:
                for _ in range(wins_a):
                    r_a, r_b = ts_env.rate_1vs1(ratings[model_a], ratings[model_b])
                    ratings[model_a], ratings[model_b] = r_a, r_b
                for _ in range(wins_b):
                    r_b, r_a = ts_env.rate_1vs1(ratings[model_b], ratings[model_a])
                    ratings[model_a], ratings[model_b] = r_a, r_b
        except ValueError as e:
            logger.warning(
                f"[TrueSkill] Update failed between {model_a} and {model_b}: {e}. "
                "Skipping update."
            )
        except Exception as e:
            logger.warning(
                f"[TrueSkill] Unexpected error during update "
                f"({model_a} vs {model_b}): {e}. Skipping update."
            )

    mu_map = {model: ratings[model].mu for model in all_models}
    sigma_map = {model: ratings[model].sigma for model in all_models}

    if debug:
        for model in all_models:
            logger.debug(
                f"[TrueSkill] {model}: {mu_map[model]:.2f} "
                f"(sigma={sigma_map[model]:.2f})"
            )

    return mu_map, sigma_map


def solve_with_trueskill_library(
    all_models: List[str],
    comparisons: List[Dict[str, Any]],
    initial_ratings: Optional[Dict[str, float]] = None,
    bin_size: int = WIN_MARGIN_BIN_SIZE,
    use_fixed_initial_ratings: bool = True,
    return_sigma: bool = False,
    num_trials: int = TRUESKILL_NUM_TRIALS,
    debug: bool = False,
) -> Dict[str, float] | Tuple[Dict[str, float], Dict[str, float]]:
    """
    Calculate ratings using TrueSkill algorithm with multi-trial shuffle averaging.

    TrueSkill updates ratings sequentially, so processing order affects results.
    To eliminate this bias, comparisons are shuffled and solved multiple times
    with deterministic seeds, then mu/sigma are averaged across trials.

    Pre-processes comparisons to pair forward/reverse evaluations, then
    uses bin_fraction to expand win margins into pseudo-matches for
    TrueSkill updates.

    Args:
        all_models: List of all model names to rate
        comparisons: List of comparison dicts with pair info and plus counts
        initial_ratings: Optional dict of initial mu values per model
        bin_size: Maximum pseudo-wins per matchup (default 20)
        use_fixed_initial_ratings: If True, active models start at DEFAULT_ELO
        return_sigma: If True, also return sigma values
        num_trials: Number of shuffle trials to average over (default 3)
        debug: If True, enable verbose logging

    Returns:
        Dict mapping model names to final TrueSkill mu values.
        If return_sigma=True, returns (mu_dict, sigma_dict) tuple.
    """
    if initial_ratings is None:
        initial_ratings = {}

    logger.info(f"[TrueSkill] solve_with_trueskill called with {len(comparisons)} comparisons")

    # Group comparisons by matchup signature
    grouped: Dict[Tuple, List[Dict[str, Any]]] = defaultdict(list)
    skipped_reasons: Dict[str, int] = defaultdict(int)

    for comp in comparisons:
        if "error" in comp:
            skipped_reasons["has_error"] += 1
            continue
        if "pair" not in comp:
            skipped_reasons["missing_pair"] += 1
            continue
        if "scenario_id" not in comp:
            skipped_reasons["missing_scenario_id"] += 1
            continue

        pair = comp.get("pair", {})
        # Handle both EQBench4 format (model_a/model_b) and EQBench3 format
        model_a = pair.get("model_a") or pair.get("test_model")
        model_b = pair.get("model_b") or pair.get("neighbor_model")
        scenario_id = comp.get("scenario_id")
        # Check iteration_index - be careful with 0 being falsy!
        iter_idx = comp.get("iteration_index")
        if iter_idx is None:
            iter_idx = pair.get("iteration_index")

        if not model_a:
            skipped_reasons["missing_model_a"] += 1
            continue
        if not model_b:
            skipped_reasons["missing_model_b"] += 1
            continue
        if iter_idx is None:
            skipped_reasons["missing_iter_idx"] += 1
            logger.debug(f"[TrueSkill] Comparison missing iter_idx: pair={pair}, scenario={scenario_id}")
            continue

        # Sort models for consistent grouping
        m1, m2 = sorted([model_a, model_b])
        group_key = (m1, m2, scenario_id, str(iter_idx))
        grouped[group_key].append(comp)

    if skipped_reasons:
        logger.info(f"[TrueSkill] Skipped comparisons: {dict(skipped_reasons)}")

    if debug:
        group_sizes = [len(g) for g in grouped.values()]
        size_counts: Dict[int, int] = {}
        for size in group_sizes:
            size_counts[size] = size_counts.get(size, 0) + 1
        logger.debug(f"[TrueSkill] Group size distribution: {size_counts}")

    # Process each group into paired comparisons
    paired_comparisons: List[Dict[str, Any]] = []

    for group_key, group in grouped.items():
        model_a, model_b, scenario_id, iter_idx = group_key

        # Get pre-computed fraction from pairwise judging
        frac = _get_fraction_for_pair(group, model_a, model_b)

        if frac is None:
            frac = 0.5  # Default to draw if no data

        paired_comparisons.append(
            {
                "scenario_id": scenario_id,
                "pair": {"model_a": model_a, "model_b": model_b},
                "fraction_for_a": frac,
            }
        )

    # Find active models
    active_models: Set[str] = set()
    for comp in paired_comparisons:
        pair = comp["pair"]
        active_models.add(pair["model_a"])
        active_models.add(pair["model_b"])

    logger.info(
        f"[TrueSkill] Solver got {len(paired_comparisons)} paired comparisons; "
        f"active models = {len(active_models)}; num_trials = {num_trials}"
    )

    # Setup TrueSkill environment
    ts_env = trueskill.TrueSkill(
        mu=DEFAULT_ELO,
        sigma=TRUESKILL_SIGMA,
        beta=TRUESKILL_BETA,
        tau=TRUESKILL_TAU,
        draw_probability=0.0,
    )

    # Multi-trial shuffle averaging
    logger.info(f"[TrueSkill] Applying updates with bin_size = {bin_size}, num_trials = {num_trials}")

    all_mu: Dict[str, List[float]] = defaultdict(list)
    all_sigma: Dict[str, List[float]] = defaultdict(list)

    for trial_idx in range(num_trials):
        # Deterministic shuffle for this trial
        trial_comps = list(paired_comparisons)
        rng = random.Random(trial_idx * 7 + 42)
        rng.shuffle(trial_comps)

        mu_map, sigma_map = _run_single_trueskill_trial(
            paired_comparisons=trial_comps,
            all_models=all_models,
            active_models=active_models,
            initial_ratings=initial_ratings,
            bin_size=bin_size,
            use_fixed_initial_ratings=use_fixed_initial_ratings,
            ts_env=ts_env,
            debug=debug and trial_idx == 0,
        )

        for model in all_models:
            all_mu[model].append(mu_map[model])
            all_sigma[model].append(sigma_map[model])

    # Average across trials
    final_map = {model: sum(all_mu[model]) / num_trials for model in all_models}
    sigma_map_avg = {model: sum(all_sigma[model]) / num_trials for model in all_models}

    if debug:
        for model in all_models:
            mu_vals = all_mu[model]
            spread = max(mu_vals) - min(mu_vals)
            logger.debug(
                f"[TrueSkill] {model}: mean={final_map[model]:.2f} "
                f"(spread={spread:.2f}, sigma={sigma_map_avg[model]:.2f})"
            )

    if return_sigma:
        return final_map, sigma_map_avg
    return final_map


def solve_with_trueskill_direct(
    all_models: List[str],
    comparisons: List[Dict[str, Any]],
    initial_ratings: Optional[Dict[str, float]] = None,
    bin_size: int = WIN_MARGIN_BIN_SIZE,
    use_fixed_initial_ratings: bool = True,
    return_sigma: bool = False,
    num_trials: int = TRUESKILL_NUM_TRIALS,
    n_jobs: int = TRUESKILL_SOLVER_JOBS,
    expansion_mode: str = "default",
) -> Dict[str, float] | Tuple[Dict[str, float], Dict[str, float]]:
    """
    Prototype fast TrueSkill solver for EQBench's 1v1-only workload.

    This keeps the public shape of solve_with_trueskill but replaces decisive
    1v1 pseudo-match updates with direct equations and can run independent
    shuffle trials in separate processes. Exact draws fall back to the library
    update to preserve current behavior.
    """
    if initial_ratings is None:
        initial_ratings = {}

    events, active_model_indices, skipped_reasons = _prepare_solver_events(
        all_models=all_models,
        comparisons=comparisons,
        bin_size=bin_size,
        expansion_mode=expansion_mode,
    )
    if skipped_reasons:
        logger.info(f"[TrueSkill direct] Skipped comparisons: {skipped_reasons}")

    initial_mu: List[float] = []
    for idx, model in enumerate(all_models):
        if idx in active_model_indices and use_fixed_initial_ratings:
            initial_mu.append(DEFAULT_ELO)
        else:
            initial_mu.append(initial_ratings.get(model, DEFAULT_ELO))

    worker_args = [
        (trial_idx, events, len(all_models), active_model_indices, initial_mu)
        for trial_idx in range(num_trials)
    ]

    if n_jobs and n_jobs > 1 and num_trials > 1:
        with ProcessPoolExecutor(max_workers=min(n_jobs, num_trials)) as executor:
            trial_results = list(executor.map(_run_single_direct_trial_worker, worker_args))
    else:
        trial_results = [_run_single_direct_trial_worker(args) for args in worker_args]

    trial_results.sort(key=lambda result: result[0])

    final_mu: Dict[str, float] = {}
    final_sigma: Dict[str, float] = {}
    for model_idx, model in enumerate(all_models):
        final_mu[model] = sum(mu[model_idx] for _, mu, _ in trial_results) / num_trials
        final_sigma[model] = (
            sum(sigma[model_idx] for _, _, sigma in trial_results) / num_trials
        )

    if return_sigma:
        return final_mu, final_sigma
    return final_mu


def solve_with_trueskill(
    all_models: List[str],
    comparisons: List[Dict[str, Any]],
    initial_ratings: Optional[Dict[str, float]] = None,
    bin_size: int = WIN_MARGIN_BIN_SIZE,
    use_fixed_initial_ratings: bool = True,
    return_sigma: bool = False,
    num_trials: int = TRUESKILL_NUM_TRIALS,
    debug: bool = False,
    n_jobs: int = TRUESKILL_SOLVER_JOBS,
    expansion_mode: str = "default",
) -> Dict[str, float] | Tuple[Dict[str, float], Dict[str, float]]:
    """
    Production TrueSkill solver.

    Uses the direct 1v1 implementation with process-parallel shuffle trials by
    default. The previous pure-library factor-graph implementation remains
    available as solve_with_trueskill_library for parity/debug checks.
    """
    if debug:
        logger.info("[TrueSkill] debug requested; using direct solver without extra debug logs")
    return solve_with_trueskill_direct(
        all_models=all_models,
        comparisons=comparisons,
        initial_ratings=initial_ratings,
        bin_size=bin_size,
        use_fixed_initial_ratings=use_fixed_initial_ratings,
        return_sigma=return_sigma,
        num_trials=num_trials,
        n_jobs=n_jobs,
        expansion_mode=expansion_mode,
    )


def compute_nonlocal_percentile_bootstrap_ratings(
    all_models: List[str],
    comparisons: List[Dict[str, Any]],
    bin_size: int = WIN_MARGIN_BIN_SIZE,
    base_num_trials: int = TRUESKILL_NUM_TRIALS,
    bootstrap_num_trials: int = TRUESKILL_BOOTSTRAP_SOLVER_TRIALS,
    n_bootstrap: int = TRUESKILL_BOOTSTRAP_RESAMPLES,
    bootstrap_jobs: int = TRUESKILL_BOOTSTRAP_JOBS,
    seed: int = 12345,
    expansion_mode: str = "default",
) -> Dict[str, Dict[str, float]]:
    """
    Final rating method based on non-local centered bootstrap percentiles.

    Matches the CI exploration notebook's "non-local percentile" method:
    pair-stratified bootstrap samples are solved, each bootstrap solve is
    centered to the full-data baseline solve, and each model's final Elo is
    the bootstrap mean. CI bounds are the 2.5/97.5 percentiles of that
    centered bootstrap distribution.
    """
    baseline = solve_with_trueskill(
        all_models=all_models,
        comparisons=comparisons,
        bin_size=bin_size,
        use_fixed_initial_ratings=True,
        return_sigma=False,
        num_trials=base_num_trials,
        expansion_mode=expansion_mode,
    )
    baseline = dict(baseline)
    comparisons_by_pair = _group_comparisons_by_pair(comparisons)

    sample_jobs = [
        (sample_idx, seed + sample_idx * 1009)
        for sample_idx in range(n_bootstrap)
    ]

    bootstrap_values: Dict[str, List[float]] = {model: [] for model in all_models}
    if bootstrap_jobs and bootstrap_jobs > 1 and n_bootstrap > 1:
        with ProcessPoolExecutor(
            max_workers=min(bootstrap_jobs, n_bootstrap),
            initializer=_init_nonlocal_bootstrap_worker,
            initargs=(
                all_models,
                comparisons_by_pair,
                baseline,
                bin_size,
                bootstrap_num_trials,
                expansion_mode,
            ),
        ) as pool:
            futures = [pool.submit(_nonlocal_bootstrap_once, sample_job) for sample_job in sample_jobs]
            for future in as_completed(futures):
                _, ratings = future.result()
                for model in all_models:
                    bootstrap_values[model].append(ratings.get(model, baseline.get(model, DEFAULT_ELO)))
    else:
        _init_nonlocal_bootstrap_worker(
            all_models,
            comparisons_by_pair,
            baseline,
            bin_size,
            bootstrap_num_trials,
            expansion_mode,
        )
        for sample_job in sample_jobs:
            _, ratings = _nonlocal_bootstrap_once(sample_job)
            for model in all_models:
                bootstrap_values[model].append(ratings.get(model, baseline.get(model, DEFAULT_ELO)))

    final: Dict[str, Dict[str, float]] = {}
    for model in all_models:
        values = bootstrap_values.get(model, [])
        if not values:
            center = baseline.get(model, DEFAULT_ELO)
            low = center
            high = center
            sd = 0.0
        else:
            center = sum(values) / len(values)
            sorted_values = sorted(values)
            low = _percentile(sorted_values, 0.025)
            high = _percentile(sorted_values, 0.975)
            if len(values) > 1:
                sd = math.sqrt(sum((value - center) ** 2 for value in values) / (len(values) - 1))
            else:
                sd = 0.0

        final[model] = {
            "elo": center,
            "ci_low": low,
            "ci_high": high,
            "sigma": sd,
            "bootstrap_mean": center,
            "bootstrap_sd": sd,
            "bootstrap_center_offset": center - baseline.get(model, DEFAULT_ELO),
            "base_elo": baseline.get(model, DEFAULT_ELO),
            "n_bootstrap": float(len(values)),
        }

    return final


def compute_local_delta_percentile_bootstrap_ratings(
    all_models: List[str],
    comparisons: List[Dict[str, Any]],
    bin_size: int = WIN_MARGIN_BIN_SIZE,
    base_num_trials: int = TRUESKILL_NUM_TRIALS,
    bootstrap_num_trials: int = TRUESKILL_BOOTSTRAP_SOLVER_TRIALS,
    n_bootstrap: int = TRUESKILL_BOOTSTRAP_RESAMPLES,
    bootstrap_jobs: int = TRUESKILL_BOOTSTRAP_JOBS,
    seed: int = 12345,
    expansion_mode: str = "default",
    neighbor_radius: int = LOCAL_DELTA_CI_RADIUS,
) -> Dict[str, Dict[str, float]]:
    """
    Final rating method with local-neighbour delta percentile CIs.

    The point Elo is the full-data baseline solve. Bootstrap samples estimate
    uncertainty in each model's relative position against a fixed window of
    nearby baseline-rank neighbours:

        error_b = mean(model_b - neighbours_b) - mean(model_base - neighbours_base)

    CI bounds are baseline Elo plus the 2.5/97.5 percentiles of those errors.
    This removes broad absolute solve drift and targets local rank uncertainty.
    """
    baseline = solve_with_trueskill(
        all_models=all_models,
        comparisons=comparisons,
        bin_size=bin_size,
        use_fixed_initial_ratings=True,
        return_sigma=False,
        num_trials=base_num_trials,
        expansion_mode=expansion_mode,
    )
    baseline = dict(baseline)
    ordered = sorted(all_models, key=lambda model: baseline.get(model, DEFAULT_ELO), reverse=True)
    comparisons_by_pair = _group_comparisons_by_pair(comparisons)

    sample_jobs = [
        (sample_idx, seed + sample_idx * 1009)
        for sample_idx in range(n_bootstrap)
    ]

    samples: List[Tuple[int, Dict[str, float]]] = []
    if bootstrap_jobs and bootstrap_jobs > 1 and n_bootstrap > 1:
        with ProcessPoolExecutor(
            max_workers=min(bootstrap_jobs, n_bootstrap),
            initializer=_init_nonlocal_bootstrap_worker,
            initargs=(
                all_models,
                comparisons_by_pair,
                baseline,
                bin_size,
                bootstrap_num_trials,
                expansion_mode,
            ),
        ) as pool:
            futures = [pool.submit(_pair_stratified_bootstrap_once, sample_job) for sample_job in sample_jobs]
            for future in as_completed(futures):
                samples.append(future.result())
    else:
        _init_nonlocal_bootstrap_worker(
            all_models,
            comparisons_by_pair,
            baseline,
            bin_size,
            bootstrap_num_trials,
            expansion_mode,
        )
        for sample_job in sample_jobs:
            samples.append(_pair_stratified_bootstrap_once(sample_job))

    sample_ratings = [ratings for _, ratings in sorted(samples, key=lambda item: item[0])]

    final: Dict[str, Dict[str, float]] = {}
    for rank_idx, model in enumerate(ordered):
        neighbours = [
            ordered[neighbour_idx]
            for neighbour_idx in range(rank_idx - neighbor_radius, rank_idx + neighbor_radius + 1)
            if neighbour_idx != rank_idx and 0 <= neighbour_idx < len(ordered)
        ]
        base = baseline.get(model, DEFAULT_ELO)

        if not neighbours or not sample_ratings:
            errors = [0.0]
        else:
            base_avg_delta = sum(
                base - baseline.get(neighbour, DEFAULT_ELO)
                for neighbour in neighbours
            ) / len(neighbours)
            errors = []
            for sample in sample_ratings:
                sample_model = sample.get(model, base)
                boot_avg_delta = sum(
                    sample_model - sample.get(neighbour, baseline.get(neighbour, DEFAULT_ELO))
                    for neighbour in neighbours
                ) / len(neighbours)
                errors.append(boot_avg_delta - base_avg_delta)

        sorted_errors = sorted(errors)
        low = base + _percentile(sorted_errors, 0.025)
        high = base + _percentile(sorted_errors, 0.975)
        mean_error = sum(errors) / len(errors)
        sd = (
            math.sqrt(sum((error - mean_error) ** 2 for error in errors) / (len(errors) - 1))
            if len(errors) > 1
            else 0.0
        )

        final[model] = {
            "elo": base,
            "ci_low": low,
            "ci_high": high,
            "sigma": sd,
            "bootstrap_mean": base + mean_error,
            "bootstrap_sd": sd,
            "bootstrap_center_offset": mean_error,
            "base_elo": base,
            "n_bootstrap": float(len(errors)),
            "local_delta_radius": float(neighbor_radius),
            "local_delta_neighbors": float(len(neighbours)),
        }

    return final


def compute_confidence_intervals(
    all_models: List[str],
    comparisons: List[Dict[str, Any]],
    bin_size: int = 3,
    n_bootstrap: int = 100,
) -> Dict[str, Tuple[float, float]]:
    """
    Compute confidence intervals for model ratings via bootstrap.

    Args:
        all_models: List of all model names
        comparisons: List of comparison dicts
        bin_size: Bin size for CI computation (typically smaller than main solve)
        n_bootstrap: Number of bootstrap iterations

    Returns:
        Dict mapping model names to (ci_low, ci_high) tuples
    """
    import random

    bootstrap_ratings: Dict[str, List[float]] = defaultdict(list)

    for _ in range(n_bootstrap):
        # Sample with replacement
        sample = random.choices(comparisons, k=len(comparisons))

        # Solve with sampled comparisons
        ratings = solve_with_trueskill(
            all_models=all_models,
            comparisons=sample,
            bin_size=bin_size,
            use_fixed_initial_ratings=True,
        )

        for model, rating in ratings.items():
            bootstrap_ratings[model].append(rating)

    # Compute percentiles
    intervals: Dict[str, Tuple[float, float]] = {}
    for model in all_models:
        if model in bootstrap_ratings and bootstrap_ratings[model]:
            sorted_ratings = sorted(bootstrap_ratings[model])
            n = len(sorted_ratings)
            ci_low = sorted_ratings[int(n * 0.025)]
            ci_high = sorted_ratings[int(n * 0.975)]
            intervals[model] = (ci_low, ci_high)
        else:
            intervals[model] = (DEFAULT_ELO, DEFAULT_ELO)

    return intervals
