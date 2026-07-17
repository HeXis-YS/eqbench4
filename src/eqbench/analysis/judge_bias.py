"""Judge robustness / bias analysis for EQ-Bench 4."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from eqbench.ranking.config import (
    TRUESKILL_EXPANSION_MODE,
    TRUESKILL_NUM_TRIALS_FINAL,
    WIN_MARGIN_BIN_SIZE,
)
from eqbench.ranking.pairwise_judging import compute_fraction_for_model
from eqbench.ranking.trueskill_solver import solve_with_trueskill


def _run_block(data: dict[str, Any]) -> dict[str, Any] | None:
    rk = next((k for k in data if not k.startswith("__")), None)
    run = data.get(rk) if rk else None
    return run if isinstance(run, dict) else None


def _strip(model: str) -> str:
    return model.split("/", 1)[1] if model and "/" in model else (model or "")


def load_pairwise(results_dir: Path):
    """Yield (scenario_id, model_a, model_b, judge_entry) across all result files."""
    for path in sorted(results_dir.glob("r*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        run = _run_block(data)
        if not run:
            continue
        for comp in run.get("__pairwise__", []) or []:
            pair = comp.get("pair") or {}
            ma, mb = pair.get("model_a"), pair.get("model_b")
            if not ma or not mb:
                continue
            sid = comp.get("scenario_id")
            for judge in comp.get("judges", []) or []:
                if "error" in judge:
                    continue
                yield sid, ma, mb, judge


def load_pairwise_comparisons(results_dir: Path):
    """Yield raw pairwise comparison records across all result files."""
    for path in sorted(results_dir.glob("r*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        run = _run_block(data)
        if not run:
            continue
        for comp in run.get("__pairwise__", []) or []:
            if "error" in comp:
                continue
            yield comp


def signed_margin_for_a(judge_entry: dict[str, Any]) -> float | None:
    """Weighted margin in model_a's favour for one judge verdict."""
    pa = judge_entry.get("plus_for_a")
    pb = judge_entry.get("plus_for_b")
    if isinstance(pa, (int, float)) and isinstance(pb, (int, float)):
        return float(pa) - float(pb)
    return None


def spearman(rank_a: dict[str, int], rank_b: dict[str, int]) -> float | None:
    """Spearman rank correlation over the models common to both rankings."""
    common = sorted(set(rank_a) & set(rank_b))
    n = len(common)
    if n < 3:
        return None
    d2 = sum((rank_a[m] - rank_b[m]) ** 2 for m in common)
    return round(1 - (6 * d2) / (n * (n * n - 1)), 4)


def rank_map(scores: dict[str, float]) -> dict[str, int]:
    """model -> 1-based rank (highest score = rank 1)."""
    ordered = sorted(scores, key=lambda m: scores[m], reverse=True)
    return {m: i + 1 for i, m in enumerate(ordered)}


def _judge_fraction_for_model_a(judge_entry: dict[str, Any]) -> float | None:
    pa = judge_entry.get("plus_for_a")
    pb = judge_entry.get("plus_for_b")
    if not isinstance(pa, (int, float)) or not isinstance(pb, (int, float)):
        return None
    if pa > pb:
        outcome = 1.0
    elif pb > pa:
        outcome = 0.0
    else:
        outcome = 0.5
    fraction, _diff, _diff_norm = compute_fraction_for_model(outcome, float(pa), float(pb))
    return fraction


def _comparison_for_single_judge(comp: dict[str, Any], judge_entry: dict[str, Any]) -> dict[str, Any] | None:
    pair = comp.get("pair") or {}
    ma, mb = pair.get("model_a"), pair.get("model_b")
    if not ma or not mb:
        return None
    fraction = _judge_fraction_for_model_a(judge_entry)
    if fraction is None:
        return None
    iter_idx = comp.get("iteration_index")
    if iter_idx is None:
        iter_idx = pair.get("iteration_index")
    return {
        "scenario_id": comp.get("scenario_id"),
        "iteration_index": iter_idx,
        "pair": {"model_a": ma, "model_b": mb},
        "aggregated": {"fraction_for_model_a": fraction},
    }


def _solve_ratings(comparisons: list[dict[str, Any]]) -> dict[str, float]:
    models = sorted({
        model
        for comp in comparisons
        for model in (
            (comp.get("pair") or {}).get("model_a"),
            (comp.get("pair") or {}).get("model_b"),
        )
        if model
    })
    if not models or not comparisons:
        return {}
    ratings = solve_with_trueskill(
        all_models=models,
        comparisons=comparisons,
        bin_size=WIN_MARGIN_BIN_SIZE,
        use_fixed_initial_ratings=True,
        return_sigma=False,
        num_trials=TRUESKILL_NUM_TRIALS_FINAL,
        expansion_mode=TRUESKILL_EXPANSION_MODE,
    )
    return {model: round(float(score), 4) for model, score in dict(ratings).items()}


def build_judge_bias_report(results_dir: Path) -> dict[str, Any]:
    """Build the site-facing judge robustness report from pairwise verdicts."""
    judge_model_margins: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    judge_solver_comps: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pooled_solver_comps: list[dict[str, Any]] = []

    judges_seen: set[str] = set()
    n_entries = 0

    for comp in load_pairwise_comparisons(results_dir):
        pair = comp.get("pair") or {}
        ma, mb = pair.get("model_a"), pair.get("model_b")
        if not ma or not mb:
            continue
        for judge in comp.get("judges", []) or []:
            if "error" in judge:
                continue
            jm = judge.get("judge_model")
            if not jm:
                continue
            margin_a = signed_margin_for_a(judge)
            solver_comp = _comparison_for_single_judge(comp, judge)
            if margin_a is None or solver_comp is None:
                continue
            judges_seen.add(jm)
            n_entries += 1
            judge_model_margins[jm][ma].append(margin_a)
            judge_model_margins[jm][mb].append(-margin_a)
            judge_solver_comps[jm].append(solver_comp)
            pooled_solver_comps.append(solver_comp)

    judges = sorted(judges_seen)

    per_judge_scores = {jm: _solve_ratings(judge_solver_comps[jm]) for jm in judges}
    pooled_scores = _solve_ratings(pooled_solver_comps)
    pooled_rank = rank_map(pooled_scores)

    spearman_vs_pooled = {}
    per_judge_rank = {}
    for jm in judges:
        rank = rank_map(per_judge_scores[jm])
        per_judge_rank[jm] = rank
        spearman_vs_pooled[_strip(jm)] = spearman(rank, pooled_rank)

    rank_sets = {"pooled": pooled_rank}
    rank_sets.update({_strip(jm): per_judge_rank[jm] for jm in judges})
    rank_agreement_order = list(rank_sets)
    rank_agreement_matrix = {
        row: {
            col: (1.0 if row == col else spearman(rank_sets[row], rank_sets[col]))
            for col in rank_agreement_order
        }
        for row in rank_agreement_order
    }

    model_rank_spread = []
    for model in sorted(pooled_scores):
        ranks = {jm: per_judge_rank[jm][model] for jm in judges if model in per_judge_rank[jm]}
        if len(ranks) < 2:
            continue
        spread = max(ranks.values()) - min(ranks.values())
        model_rank_spread.append({
            "model": _strip(model),
            "pooled_rank": pooled_rank.get(model),
            "rank_by_judge": {_strip(jm): ranks[jm] for jm in ranks},
            "rank_spread": spread,
        })
    model_rank_spread.sort(key=lambda x: x["rank_spread"], reverse=True)

    self_bias = []
    for jm in judges:
        if jm not in judge_model_margins[jm]:
            continue
        self_margins = judge_model_margins[jm][jm]
        other_margins = []
        for other in judges:
            if other != jm:
                other_margins.extend(judge_model_margins[other].get(jm, []))
        if not self_margins or not other_margins:
            continue
        self_mean = sum(self_margins) / len(self_margins)
        other_mean = sum(other_margins) / len(other_margins)
        self_bias.append({
            "judge": _strip(jm),
            "self_score": round(self_mean, 4),
            "others_score_for_it": round(other_mean, 4),
            "self_minus_others": round(self_mean - other_mean, 4),
            "n_self": len(self_margins),
            "n_others": len(other_margins),
        })
    self_bias.sort(key=lambda x: x["self_minus_others"], reverse=True)

    return {
        "metric": "For each judge, we rerun the TrueSkill/ELO solver using only that "
                  "judge's pairwise verdicts. We also run the same solver on all judge "
                  "verdicts pooled together, then compare each judge-only ranking to "
                  "the pooled ranking.",
        "judges": [_strip(j) for j in judges],
        "n_judge_verdicts": n_entries,
        "n_models_ranked": len(pooled_scores),
        "ranking_method": "Per-judge TrueSkill/ELO solve over that judge's pairwise verdicts.",
        "elo_solver_trials": TRUESKILL_NUM_TRIALS_FINAL,
        "pooled_elo": {_strip(model): score for model, score in pooled_scores.items()},
        "elo_by_judge": {
            _strip(jm): {_strip(model): score for model, score in per_judge_scores[jm].items()}
            for jm in judges
        },
        "spearman_vs_pooled": spearman_vs_pooled,
        "rank_agreement_order": rank_agreement_order,
        "rank_agreement_matrix": rank_agreement_matrix,
        "self_bias_note": (
            "This compares how a judge scores its own model with how the other judges score "
            "that same model. A positive gap means the judge rated itself more favourably "
            "than the other judges did."
        ),
        "self_bias": self_bias,
        "largest_rank_disagreements": model_rank_spread[:8],
    }


def write_judge_bias_report(
    results_dir: Path,
    out_path: Path | None = None,
    *,
    print_summary: bool = True,
) -> dict[str, Any]:
    """Write ``judge_bias_report.json`` and return the report dict."""
    report = build_judge_bias_report(results_dir)
    out_path = out_path or (results_dir / "judge_bias_report.json")
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if print_summary:
        print_judge_bias_summary(report, out_path)
    return report


def print_judge_bias_summary(report: dict[str, Any], out_path: Path | None = None) -> None:
    print(f"Judges: {report['judges']}")
    print(f"Verdicts: {report['n_judge_verdicts']} | models ranked: {report['n_models_ranked']}")
    print("Spearman vs pooled ranking:")
    for judge, score in report["spearman_vs_pooled"].items():
        print(f"  {judge}: {score}")
    print("Self-bias (self - others):")
    for row in report["self_bias"]:
        print(
            f"  {row['judge']}: self={row['self_score']} "
            f"others={row['others_score_for_it']} delta={row['self_minus_others']}"
        )
    if out_path:
        print(f"Wrote {out_path}")
