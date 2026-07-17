#!/usr/bin/env python3
"""Paired A/B comparison of production TrueSkill and fractional softBT.

The point solves use every usable comparison in ``results/``.  Stability is
measured with pair-stratified bootstrap resamples: every observed model pair
keeps its sample count, and the exact same resampled comparisons are passed to
both solvers.

The default bootstrap TrueSkill trial count is intentionally lower than the
production point solve so this is a practical diagnostic.  Increase
``--trueskill-bootstrap-trials`` to 500 for a publication-grade rerun.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from eqbench.ranking.config import TRUESKILL_EXPANSION_MODE, WIN_MARGIN_BIN_SIZE
from eqbench.ranking.results_manager import EloResultsManager
from eqbench.ranking.soft_bt_solver import fit_soft_bt, gap_standard_error, outcomes_from_comparisons
from eqbench.ranking.trueskill_solver import solve_with_trueskill


Pair = Tuple[str, str]
_WORKER_GROUPS: Dict[Pair, List[Dict[str, Any]]] = {}
_WORKER_MODELS: List[str] = []
_WORKER_TS_TRIALS = 30


def _pair(comp: Dict[str, Any]) -> Pair:
    pair = comp.get("pair", {})
    model_a = pair.get("model_a") or pair.get("test_model")
    model_b = pair.get("model_b") or pair.get("neighbor_model")
    return tuple(sorted((model_a, model_b)))  # type: ignore[return-value]


def _has_fraction(comp: Dict[str, Any]) -> bool:
    return (
        "fraction_for_model_a" in comp.get("aggregated", {})
        or "fraction_for_test" in comp
    )


def _percentile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _ranks(ratings: Dict[str, float], models: Sequence[str]) -> Dict[str, int]:
    ordered = sorted(models, key=lambda model: (-ratings[model], model))
    return {model: rank for rank, model in enumerate(ordered, start=1)}


def _spearman(ratings_a: Dict[str, float], ratings_b: Dict[str, float], models: Sequence[str]) -> float:
    ranks_a = _ranks(ratings_a, models)
    ranks_b = _ranks(ratings_b, models)
    n = len(models)
    if n < 2:
        return 1.0
    squared = sum((ranks_a[model] - ranks_b[model]) ** 2 for model in models)
    return 1.0 - 6.0 * squared / (n * (n * n - 1))


def _init_worker(
    groups: Dict[Pair, List[Dict[str, Any]]],
    models: List[str],
    trueskill_trials: int,
) -> None:
    global _WORKER_GROUPS, _WORKER_MODELS, _WORKER_TS_TRIALS
    _WORKER_GROUPS = groups
    _WORKER_MODELS = models
    _WORKER_TS_TRIALS = trueskill_trials


def _bootstrap_once(payload: Tuple[int, int]) -> Tuple[int, Dict[str, float], Dict[str, float]]:
    sample_idx, seed = payload
    rng = random.Random(seed)
    sampled: List[Dict[str, Any]] = []
    draw_idx = 0
    for pair in sorted(_WORKER_GROUPS):
        stratum = _WORKER_GROUPS[pair]
        for stratum_idx in range(len(stratum)):
            original = rng.choice(stratum)
            comparison = dict(original)
            scenario_id = original.get("scenario_id", "missing")
            comparison["original_scenario_id"] = scenario_id
            comparison["scenario_id"] = f"{scenario_id}__ab_boot_{sample_idx}_{stratum_idx}_{draw_idx}"
            comparison["iteration_index"] = draw_idx
            sampled.append(comparison)
            draw_idx += 1

    trueskill_ratings = solve_with_trueskill(
        all_models=_WORKER_MODELS,
        comparisons=sampled,
        bin_size=WIN_MARGIN_BIN_SIZE,
        num_trials=_WORKER_TS_TRIALS,
        n_jobs=1,
        expansion_mode=TRUESKILL_EXPANSION_MODE,
    )
    soft_fit = fit_soft_bt(_WORKER_MODELS, comparisons=sampled)
    return sample_idx, dict(trueskill_ratings), soft_fit.ratings


def _gap_summary(
    pairs: Iterable[Pair],
    baseline: Dict[str, float],
    samples: Sequence[Dict[str, float]],
) -> Dict[str, Any]:
    rows = []
    for model_a, model_b in pairs:
        gaps = [sample[model_a] - sample[model_b] for sample in samples]
        sd = statistics.stdev(gaps) if len(gaps) > 1 else 0.0
        base_gap = baseline[model_a] - baseline[model_b]
        z = abs(base_gap) / sd if sd else float("inf")
        low = _percentile(gaps, 0.025)
        high = _percentile(gaps, 0.975)
        rows.append({
            "model_a": model_a,
            "model_b": model_b,
            "gap": base_gap,
            "bootstrap_sd": sd,
            "abs_z": z,
            "ci_low": low,
            "ci_high": high,
            "resolved": low > 0.0 or high < 0.0,
        })
    finite_z = [row["abs_z"] for row in rows if math.isfinite(row["abs_z"])]
    return {
        "n_pairs": len(rows),
        "mean_abs_z": statistics.mean(finite_z) if finite_z else float("nan"),
        "median_abs_z": statistics.median(finite_z) if finite_z else float("nan"),
        "resolved": sum(row["resolved"] for row in rows),
        "pairs": rows,
    }


def _markdown(report: Dict[str, Any]) -> str:
    point = report["point_solve"]
    lines = [
        "# TrueSkill vs softBT A/B",
        "",
        f"Data: {report['data']['comparisons']} usable item comparisons, "
        f"{report['data']['models']} models, {report['data']['pairs']} observed model pairs.",
        "",
        "## Summary",
        "",
        "| metric | TrueSkill | softBT |",
        "|---|---:|---:|",
        f"| point solve wall time | {point['trueskill_seconds']:.3f}s | {point['softbt_seconds']:.4f}s |",
        f"| bootstrap rank stability (mean Spearman) | {report['stability']['trueskill_mean_spearman']:.4f} | {report['stability']['softbt_mean_spearman']:.4f} |",
        f"| overlapping-CI pairs: mean |gap z| | {report['close_pairs']['trueskill']['mean_abs_z']:.3f} | {report['close_pairs']['softbt']['mean_abs_z']:.3f} |",
        f"| overlapping-CI pairs resolved at 95% | {report['close_pairs']['trueskill']['resolved']}/{report['close_pairs']['trueskill']['n_pairs']} | {report['close_pairs']['softbt']['resolved']}/{report['close_pairs']['softbt']['n_pairs']} |",
        f"| adjacent pairs: mean |gap z| | {report['adjacent_pairs']['trueskill']['mean_abs_z']:.3f} | {report['adjacent_pairs']['softbt']['mean_abs_z']:.3f} |",
        f"| adjacent pairs resolved at 95% | {report['adjacent_pairs']['trueskill']['resolved']}/{report['adjacent_pairs']['trueskill']['n_pairs']} | {report['adjacent_pairs']['softbt']['resolved']}/{report['adjacent_pairs']['softbt']['n_pairs']} |",
        "",
        f"Point-ranking Spearman: **{point['ranking_spearman']:.4f}**. "
        f"Bootstrap used {report['bootstrap']['resamples']} paired resamples and "
        f"{report['bootstrap']['trueskill_trials']} TrueSkill shuffle trials per resample.",
        "",
        "## Point rankings",
        "",
        "| TS rank | model | TrueSkill | softBT | softBT rank | rank shift |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for row in report["rankings"]:
        lines.append(
            f"| {row['trueskill_rank']} | {row['model']} | {row['trueskill']:.2f} | "
            f"{row['softbt']:.2f} | {row['softbt_rank']} | {row['rank_shift']:+d} |"
        )
    lines.extend([
        "",
        "## Native robust uncertainty check",
        "",
        "For observed pair gaps, softBT's item-sandwich SE is compared with the paired "
        "item bootstrap SE.",
        "",
        f"- Mean analytic/bootstrap SE ratio: {report['softbt_sandwich_check']['mean_se_ratio']:.3f}",
        f"- Pearson correlation: {report['softbt_sandwich_check']['se_correlation']:.3f}",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("experiments/soft_bt_ab.json"))
    parser.add_argument("--resamples", type=int, default=100)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--trueskill-point-trials", type=int, default=500)
    parser.add_argument("--trueskill-bootstrap-trials", type=int, default=30)
    parser.add_argument("--seed", type=int, default=314159)
    args = parser.parse_args()

    manager = EloResultsManager(args.results_dir)
    all_comparisons = manager.load_all_pairwise_comparisons()
    comparisons = [comparison for comparison in all_comparisons if _has_fraction(comparison)]
    groups: Dict[Pair, List[Dict[str, Any]]] = defaultdict(list)
    for comparison in comparisons:
        groups[_pair(comparison)].append(comparison)
    models = sorted({model for pair in groups for model in pair})

    started = time.perf_counter()
    trueskill_ratings = dict(solve_with_trueskill(
        all_models=models,
        comparisons=comparisons,
        bin_size=WIN_MARGIN_BIN_SIZE,
        num_trials=args.trueskill_point_trials,
        expansion_mode=TRUESKILL_EXPANSION_MODE,
    ))
    trueskill_seconds = time.perf_counter() - started

    # Median over repeated fits avoids reporting timer granularity as performance.
    soft_times = []
    soft_fit = None
    for _ in range(21):
        started = time.perf_counter()
        soft_fit = fit_soft_bt(models, comparisons=comparisons, robust_covariance=True)
        soft_times.append(time.perf_counter() - started)
    assert soft_fit is not None
    softbt_seconds = statistics.median(soft_times)

    jobs = [(sample_idx, args.seed + sample_idx * 1009) for sample_idx in range(args.resamples)]
    samples = []
    with ProcessPoolExecutor(
        max_workers=min(args.jobs, args.resamples),
        initializer=_init_worker,
        initargs=(dict(groups), models, args.trueskill_bootstrap_trials),
    ) as pool:
        futures = [pool.submit(_bootstrap_once, job) for job in jobs]
        for completed, future in enumerate(as_completed(futures), start=1):
            samples.append(future.result())
            if completed % 10 == 0 or completed == args.resamples:
                print(f"bootstrap {completed}/{args.resamples}", flush=True)
    samples.sort(key=lambda item: item[0])
    ts_samples = [item[1] for item in samples]
    soft_samples = [item[2] for item in samples]

    current = json.loads((args.results_dir / "elo_results.json").read_text())["model_ratings"]
    current_models = [model for model in models if model in current]
    current_order = sorted(current_models, key=lambda model: -current[model]["elo"])
    adjacent = [tuple(sorted((current_order[idx], current_order[idx + 1]))) for idx in range(len(current_order) - 1)]
    adjacent = [pair for pair in adjacent if pair in groups]
    close = []
    for pair in groups:
        model_a, model_b = pair
        if model_a not in current or model_b not in current:
            continue
        overlap = max(current[model_a]["ci_low"], current[model_b]["ci_low"]) <= min(
            current[model_a]["ci_high"], current[model_b]["ci_high"]
        )
        if overlap:
            close.append(pair)

    ts_ranks = _ranks(trueskill_ratings, models)
    soft_ranks = _ranks(soft_fit.ratings, models)
    rankings = [
        {
            "model": model,
            "trueskill": trueskill_ratings[model],
            "softbt": soft_fit.ratings[model],
            "trueskill_rank": ts_ranks[model],
            "softbt_rank": soft_ranks[model],
            "rank_shift": ts_ranks[model] - soft_ranks[model],
        }
        for model in sorted(models, key=lambda model: ts_ranks[model])
    ]

    analytic_se = []
    bootstrap_se = []
    assert soft_fit.covariance is not None
    for model_a, model_b in groups:
        gaps = [sample[model_a] - sample[model_b] for sample in soft_samples]
        analytic_se.append(gap_standard_error(soft_fit, model_a, model_b))
        bootstrap_se.append(statistics.stdev(gaps))
    mean_a = statistics.mean(analytic_se)
    mean_b = statistics.mean(bootstrap_se)
    covariance = sum((a - mean_a) * (b - mean_b) for a, b in zip(analytic_se, bootstrap_se))
    denom = math.sqrt(
        sum((a - mean_a) ** 2 for a in analytic_se)
        * sum((b - mean_b) ** 2 for b in bootstrap_se)
    )

    report = {
        "data": {
            "comparisons": len(comparisons),
            "dropped_without_fraction": len(all_comparisons) - len(comparisons),
            "models": len(models),
            "pairs": len(groups),
        },
        "bootstrap": {
            "resamples": args.resamples,
            "seed": args.seed,
            "pair_stratified": True,
            "trueskill_trials": args.trueskill_bootstrap_trials,
        },
        "point_solve": {
            "trueskill_seconds": trueskill_seconds,
            "softbt_seconds": softbt_seconds,
            "softbt_converged": soft_fit.converged,
            "softbt_iterations": soft_fit.iterations,
            "ranking_spearman": _spearman(trueskill_ratings, soft_fit.ratings, models),
        },
        "stability": {
            "trueskill_mean_spearman": statistics.mean(
                _spearman(trueskill_ratings, sample, models) for sample in ts_samples
            ),
            "softbt_mean_spearman": statistics.mean(
                _spearman(soft_fit.ratings, sample, models) for sample in soft_samples
            ),
        },
        "close_definition": "observed pairs whose current published model CIs overlap",
        "close_pairs": {
            "trueskill": _gap_summary(close, trueskill_ratings, ts_samples),
            "softbt": _gap_summary(close, soft_fit.ratings, soft_samples),
        },
        "adjacent_definition": "adjacent in current published point ranking and directly observed",
        "adjacent_pairs": {
            "trueskill": _gap_summary(adjacent, trueskill_ratings, ts_samples),
            "softbt": _gap_summary(adjacent, soft_fit.ratings, soft_samples),
        },
        "softbt_sandwich_check": {
            "mean_se_ratio": statistics.mean(a / b for a, b in zip(analytic_se, bootstrap_se) if b),
            "se_correlation": covariance / denom if denom else float("nan"),
            "pairs": len(analytic_se),
        },
        "rankings": rankings,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    markdown_path = args.out.with_suffix(".md")
    markdown_path.write_text(_markdown(report))
    print(_markdown(report))
    print(f"\nWrote {args.out} and {markdown_path}")


if __name__ == "__main__":
    main()
