"""Bradley--Terry ratings fitted directly to fractional comparison outcomes.

The solver consumes the comparison fraction without turning it into pseudo
wins. A result of 0.62 contributes ``0.62 * log(p) + 0.38 *
log(1-p)`` to the likelihood, where ``p`` is the fitted probability that model
A beats model B.

The implementation intentionally uses only the standard library.  EQBench
rating graphs are small (currently a few dozen models), so a dense Newton solve
is both fast and easier to deploy than adding a numerical-computing dependency.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from eqbench.ranking.config import (
    DEFAULT_ANCHOR_MODELS,
    DEFAULT_ELO,
    LOCAL_DELTA_CI_RADIUS,
    RATING_BOOTSTRAP_JOBS,
    RATING_BOOTSTRAP_RESAMPLES,
    SOFT_BT_L2,
)


BT_ELO_SCALE = 400.0 / math.log(10.0)
_BOOTSTRAP_MODELS: List[str] = []
_BOOTSTRAP_OUTCOMES_BY_PAIR: Dict[Tuple[str, str], List["SoftOutcome"]] = {}
_BOOTSTRAP_L2 = SOFT_BT_L2


@dataclass(frozen=True)
class SoftOutcome:
    """One fractional outcome, expressed in a canonical model orientation."""

    model_a: str
    model_b: str
    fraction_a: float
    scenario_id: str = ""


@dataclass
class SoftBTFit:
    """A fitted soft Bradley--Terry model."""

    ratings: Dict[str, float]
    strengths: Dict[str, float]
    converged: bool
    iterations: int
    log_likelihood: float
    covariance: Optional[Dict[str, Dict[str, float]]] = None


def _comparison_fraction(comp: Dict[str, Any], canonical_a: str) -> Optional[float]:
    pair = comp.get("pair", {})
    original_a = pair.get("model_a") or pair.get("test_model")
    aggregated = comp.get("aggregated", {})
    if "fraction_for_model_a" in aggregated:
        fraction = aggregated["fraction_for_model_a"]
    elif "fraction_for_test" in comp:
        fraction = comp["fraction_for_test"]
    else:
        return None
    try:
        fraction = float(fraction)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fraction):
        return None
    fraction = max(0.0, min(1.0, fraction))
    return fraction if original_a == canonical_a else 1.0 - fraction


def outcomes_from_comparisons(comparisons: Iterable[Dict[str, Any]]) -> List[SoftOutcome]:
    """Extract usable item-level fractional outcomes from EQBench comparisons."""
    outcomes: List[SoftOutcome] = []
    for comp in comparisons:
        if "error" in comp:
            continue
        pair = comp.get("pair", {})
        model_a = pair.get("model_a") or pair.get("test_model")
        model_b = pair.get("model_b") or pair.get("neighbor_model")
        if not model_a or not model_b or model_a == model_b:
            continue
        canonical_a, canonical_b = sorted((model_a, model_b))
        fraction = _comparison_fraction(comp, canonical_a)
        if fraction is None:
            continue
        outcomes.append(
            SoftOutcome(
                model_a=canonical_a,
                model_b=canonical_b,
                fraction_a=fraction,
                scenario_id=str(comp.get("original_scenario_id", comp.get("scenario_id", ""))),
            )
        )
    return outcomes


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def _solve_linear(matrix: Sequence[Sequence[float]], rhs: Sequence[float]) -> List[float]:
    """Solve a small dense linear system with partial-pivot elimination."""
    n = len(rhs)
    augmented = [list(matrix[row]) + [float(rhs[row])] for row in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(augmented[row][col]))
        if abs(augmented[pivot][col]) < 1e-14:
            raise ValueError("singular Bradley-Terry Hessian")
        if pivot != col:
            augmented[col], augmented[pivot] = augmented[pivot], augmented[col]
        pivot_value = augmented[col][col]
        for row in range(col + 1, n):
            factor = augmented[row][col] / pivot_value
            if factor == 0.0:
                continue
            augmented[row][col] = 0.0
            for k in range(col + 1, n + 1):
                augmented[row][k] -= factor * augmented[col][k]

    result = [0.0] * n
    for row in range(n - 1, -1, -1):
        residual = augmented[row][n] - sum(
            augmented[row][col] * result[col] for col in range(row + 1, n)
        )
        result[row] = residual / augmented[row][row]
    return result


def _inverse(matrix: Sequence[Sequence[float]]) -> List[List[float]]:
    n = len(matrix)
    columns = [
        _solve_linear(matrix, [1.0 if row == col else 0.0 for row in range(n)])
        for col in range(n)
    ]
    return [[columns[col][row] for col in range(n)] for row in range(n)]


def _matmul(left: Sequence[Sequence[float]], right: Sequence[Sequence[float]]) -> List[List[float]]:
    rows = len(left)
    inner = len(right)
    cols = len(right[0]) if right else 0
    return [
        [sum(left[i][k] * right[k][j] for k in range(inner)) for j in range(cols)]
        for i in range(rows)
    ]


def fit_soft_bt(
    all_models: Sequence[str],
    comparisons: Optional[Iterable[Dict[str, Any]]] = None,
    *,
    outcomes: Optional[Sequence[SoftOutcome]] = None,
    l2: float = SOFT_BT_L2,
    max_iterations: int = 100,
    tolerance: float = 1e-10,
    robust_covariance: bool = False,
) -> SoftBTFit:
    """Fit fractional Bradley--Terry strengths and return canonical Elo ratings.

    ``l2`` is a weak zero-centred Gaussian prior.  It fixes the otherwise free
    global offset and keeps unanimously separated or disconnected graphs
    finite.  At the default strength its effect on connected EQBench data is
    negligible.

    When ``robust_covariance`` is true, ``covariance`` is the item-level
    sandwich covariance in squared Elo units.  This matches an item bootstrap's
    variance assumption without pretending fractional outcomes are Bernoulli.
    """
    models = list(dict.fromkeys(all_models))
    if not models:
        return SoftBTFit({}, {}, True, 0, 0.0, {} if robust_covariance else None)
    if l2 <= 0.0:
        raise ValueError("l2 must be positive")
    if (comparisons is None) == (outcomes is None):
        raise ValueError("provide exactly one of comparisons or outcomes")
    item_outcomes = list(outcomes if outcomes is not None else outcomes_from_comparisons(comparisons or []))
    index = {model: idx for idx, model in enumerate(models)}
    items = [
        (index[item.model_a], index[item.model_b], item.fraction_a)
        for item in item_outcomes
        if item.model_a in index and item.model_b in index
    ]
    if not items:
        ratings = {model: DEFAULT_ELO for model in models}
        covariance = (
            {model: {other: 0.0 for other in models} for model in models}
            if robust_covariance
            else None
        )
        return SoftBTFit(ratings, {model: 0.0 for model in models}, True, 0, 0.0, covariance)

    # Pair aggregation is sufficient for the MLE and makes each Newton step
    # independent of the number of judged prompt-items.
    aggregates: Dict[Tuple[int, int], List[float]] = {}
    for idx_a, idx_b, fraction in items:
        stats = aggregates.setdefault((idx_a, idx_b), [0.0, 0.0])
        stats[0] += fraction
        stats[1] += 1.0

    n_models = len(models)
    theta = [0.0] * n_models
    converged = False
    hessian: List[List[float]] = []
    iteration = 0
    for iteration in range(1, max_iterations + 1):
        gradient = [2.0 * l2 * value for value in theta]
        hessian = [[0.0] * n_models for _ in range(n_models)]
        for idx in range(n_models):
            hessian[idx][idx] = 2.0 * l2
        for (idx_a, idx_b), (sum_fraction, count) in aggregates.items():
            probability = _sigmoid(theta[idx_a] - theta[idx_b])
            residual = count * probability - sum_fraction
            gradient[idx_a] += residual
            gradient[idx_b] -= residual
            weight = count * probability * (1.0 - probability)
            hessian[idx_a][idx_a] += weight
            hessian[idx_b][idx_b] += weight
            hessian[idx_a][idx_b] -= weight
            hessian[idx_b][idx_a] -= weight
        step = _solve_linear(hessian, gradient)
        theta = [value - delta for value, delta in zip(theta, step)]
        # Recentring is mathematically neutral apart from microscopic ridge
        # effects and avoids accumulating floating-point translation drift.
        mean_theta = sum(theta) / n_models
        theta = [value - mean_theta for value in theta]
        if max(abs(delta) for delta in step) < tolerance:
            converged = True
            break

    log_likelihood = 0.0
    for idx_a, idx_b, fraction in items:
        probability = min(max(_sigmoid(theta[idx_a] - theta[idx_b]), 1e-15), 1.0 - 1e-15)
        log_likelihood += fraction * math.log(probability)
        log_likelihood += (1.0 - fraction) * math.log(1.0 - probability)
    log_likelihood -= l2 * sum(value * value for value in theta)

    strengths = {model: theta[index[model]] for model in models}
    ratings = {model: DEFAULT_ELO + BT_ELO_SCALE * strengths[model] for model in models}
    covariance = None
    if robust_covariance:
        bread = _inverse(hessian)
        meat = [[0.0] * n_models for _ in range(n_models)]
        for idx_a, idx_b, fraction in items:
            probability = _sigmoid(theta[idx_a] - theta[idx_b])
            residual = fraction - probability
            squared = residual * residual
            meat[idx_a][idx_a] += squared
            meat[idx_b][idx_b] += squared
            meat[idx_a][idx_b] -= squared
            meat[idx_b][idx_a] -= squared
        raw_covariance = _matmul(_matmul(bread, meat), bread)
        scale_squared = BT_ELO_SCALE * BT_ELO_SCALE
        covariance = {
            model: {
                other: raw_covariance[index[model]][index[other]] * scale_squared
                for other in models
            }
            for model in models
        }

    return SoftBTFit(
        ratings=ratings,
        strengths=strengths,
        converged=converged,
        iterations=iteration,
        log_likelihood=log_likelihood,
        covariance=covariance,
    )


def gap_standard_error(fit: SoftBTFit, model_a: str, model_b: str) -> float:
    """Return the robust standard error of a fitted rating gap."""
    if fit.covariance is None:
        raise ValueError("fit was created without robust_covariance=True")
    variance = (
        fit.covariance[model_a][model_a]
        + fit.covariance[model_b][model_b]
        - 2.0 * fit.covariance[model_a][model_b]
    )
    return math.sqrt(max(0.0, variance))


def solve_with_soft_bt(
    all_models: Sequence[str],
    comparisons: Iterable[Dict[str, Any]],
    *,
    l2: float = SOFT_BT_L2,
) -> Dict[str, float]:
    """Return deterministic soft Bradley--Terry Elo ratings."""
    return fit_soft_bt(all_models, comparisons=comparisons, l2=l2).ratings


def normalize_elo_scores(
    raw_scores: Dict[str, float],
    anchor_models: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Map raw ratings to fixed anchor-model target scores.

    With 2+ valid anchors, applies linear scaling + shift. With 1 valid anchor,
    preserves the Soft-BT Elo logistic scale (scale = 1.0) and translates all
    scores so the anchor lands at its target rating. With 0 valid anchors,
    returns raw scores unchanged.
    """
    anchors = DEFAULT_ANCHOR_MODELS if anchor_models is None else anchor_models
    valid = {
        model: target
        for model, target in anchors.items()
        if model in raw_scores and isinstance(raw_scores.get(model), (int, float))
    }
    if not valid:
        return dict(raw_scores)
    if len(valid) == 1:
        (model_a, target_a), = valid.items()
        shift = target_a - raw_scores[model_a]
        return {
            model: score + shift if isinstance(score, (int, float)) else score
            for model, score in raw_scores.items()
        }
    (model_a, target_a), (model_b, target_b) = list(valid.items())[:2]
    raw_a, raw_b = raw_scores[model_a], raw_scores[model_b]
    scale = 1.0 if abs(raw_a - raw_b) < 1e-6 else (target_a - target_b) / (raw_a - raw_b)
    shift = target_a - scale * raw_a
    return {
        model: score * scale + shift if isinstance(score, (int, float)) else score
        for model, score in raw_scores.items()
    }


def _percentile(values: Sequence[float], probability: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _group_outcomes_by_pair(
    outcomes: Sequence[SoftOutcome],
) -> Dict[Tuple[str, str], List[SoftOutcome]]:
    grouped: Dict[Tuple[str, str], List[SoftOutcome]] = defaultdict(list)
    for outcome in outcomes:
        grouped[(outcome.model_a, outcome.model_b)].append(outcome)
    return dict(grouped)


def _init_bootstrap_worker(
    models: List[str],
    outcomes_by_pair: Dict[Tuple[str, str], List[SoftOutcome]],
    l2: float,
) -> None:
    global _BOOTSTRAP_MODELS, _BOOTSTRAP_OUTCOMES_BY_PAIR, _BOOTSTRAP_L2
    _BOOTSTRAP_MODELS = models
    _BOOTSTRAP_OUTCOMES_BY_PAIR = outcomes_by_pair
    _BOOTSTRAP_L2 = l2


def _bootstrap_once(payload: Tuple[int, int]) -> Tuple[int, Dict[str, float]]:
    sample_idx, seed = payload
    rng = random.Random(seed)
    sampled: List[SoftOutcome] = []
    for pair in sorted(_BOOTSTRAP_OUTCOMES_BY_PAIR):
        stratum = _BOOTSTRAP_OUTCOMES_BY_PAIR[pair]
        sampled.extend(rng.choice(stratum) for _ in range(len(stratum)))
    fit = fit_soft_bt(_BOOTSTRAP_MODELS, outcomes=sampled, l2=_BOOTSTRAP_L2)
    return sample_idx, fit.ratings


def compute_local_delta_percentile_bootstrap_ratings(
    all_models: Sequence[str],
    comparisons: Iterable[Dict[str, Any]],
    *,
    n_bootstrap: int = RATING_BOOTSTRAP_RESAMPLES,
    bootstrap_jobs: int = RATING_BOOTSTRAP_JOBS,
    seed: int = 12345,
    neighbor_radius: int = LOCAL_DELTA_CI_RADIUS,
    l2: float = SOFT_BT_L2,
) -> Dict[str, Dict[str, float]]:
    """Fit softBT and estimate local-neighbour uncertainty by item bootstrap.

    Resampling remains stratified by model pair, preserving the established CI
    interpretation. Each model's interval describes perturbation of its mean
    rating gap to a fixed window of nearby baseline-ranked models.
    """
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be positive")
    if bootstrap_jobs <= 0:
        raise ValueError("bootstrap_jobs must be positive")
    if neighbor_radius < 0:
        raise ValueError("neighbor_radius must be non-negative")
    models = list(dict.fromkeys(all_models))
    outcomes = outcomes_from_comparisons(comparisons)
    baseline = fit_soft_bt(models, outcomes=outcomes, l2=l2).ratings
    ordered = sorted(models, key=lambda model: baseline.get(model, DEFAULT_ELO), reverse=True)
    outcomes_by_pair = _group_outcomes_by_pair(outcomes)
    jobs = [(sample_idx, seed + sample_idx * 1009) for sample_idx in range(n_bootstrap)]

    samples: List[Tuple[int, Dict[str, float]]] = []
    if bootstrap_jobs > 1 and n_bootstrap > 1:
        with ProcessPoolExecutor(
            max_workers=min(bootstrap_jobs, n_bootstrap),
            initializer=_init_bootstrap_worker,
            initargs=(models, outcomes_by_pair, l2),
        ) as pool:
            futures = [pool.submit(_bootstrap_once, job) for job in jobs]
            for future in as_completed(futures):
                samples.append(future.result())
    else:
        _init_bootstrap_worker(models, outcomes_by_pair, l2)
        samples = [_bootstrap_once(job) for job in jobs]
    sample_ratings = [ratings for _, ratings in sorted(samples, key=lambda item: item[0])]

    final: Dict[str, Dict[str, float]] = {}
    for rank_idx, model in enumerate(ordered):
        neighbours = [
            ordered[idx]
            for idx in range(rank_idx - neighbor_radius, rank_idx + neighbor_radius + 1)
            if idx != rank_idx and 0 <= idx < len(ordered)
        ]
        base = baseline.get(model, DEFAULT_ELO)
        if not neighbours or not sample_ratings:
            errors = [0.0]
        else:
            base_delta = sum(base - baseline[neighbour] for neighbour in neighbours) / len(neighbours)
            errors = [
                sum(sample[model] - sample[neighbour] for neighbour in neighbours) / len(neighbours)
                - base_delta
                for sample in sample_ratings
            ]
        mean_error = sum(errors) / len(errors)
        sd = (
            math.sqrt(sum((error - mean_error) ** 2 for error in errors) / (len(errors) - 1))
            if len(errors) > 1
            else 0.0
        )
        final[model] = {
            "elo": base,
            "ci_low": base + _percentile(errors, 0.025),
            "ci_high": base + _percentile(errors, 0.975),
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
