"""Bradley--Terry ratings fitted directly to fractional comparison outcomes.

Unlike the TrueSkill path, this solver does not turn a comparison fraction into
pseudo wins.  A result of 0.62 contributes ``0.62 * log(p) + 0.38 *
log(1-p)`` to the likelihood, where ``p`` is the fitted probability that model
A beats model B.

The implementation intentionally uses only the standard library.  EQBench
rating graphs are small (currently a few dozen models), so a dense Newton solve
is both fast and easier to deploy than adding a numerical-computing dependency.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from eqbench.ranking.config import DEFAULT_ELO


BT_ELO_SCALE = 400.0 / math.log(10.0)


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
    l2: float = 1e-6,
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
