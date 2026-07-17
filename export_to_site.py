#!/usr/bin/env python3
"""Export EQ-Bench 4 results to the public site (~/code/ai/EQ-bench-site).

One command refreshes everything the EQ-Bench 4 page loads dynamically:
  1. Per-model transcript data: eqbench4_docs/transcripts/<slug>/index.json plus
     one trimmed <i>.json per conversation (fetched on demand by the page).
  2. Personas data: eqbench4_docs/personas.json (docs + precomputed avatars,
     rendered natively in the Personas tab).
  3. Leaderboard data: eqbench4_data.js (ELO + CI + aggregated 12-dim profile).

Usage:
  python export_to_site.py \
      --results-dir results \
      --site-dir ~/code/ai/EQ-bench-site \
      --dataset src/eqbench/datasets/test.json
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from eqbench.analysis.judge_bias import write_judge_bias_report  # noqa: E402
from eqbench.ranking.config import (  # noqa: E402
    TRUESKILL_EXPANSION_MODE,
    TRUESKILL_NUM_TRIALS_FINAL,
    WIN_MARGIN_BIN_SIZE,
)
from eqbench.ranking.trueskill_solver import solve_with_trueskill  # noqa: E402


# ---------------------------------------------------------------------------
# Pointwise rubric dimensions
# ---------------------------------------------------------------------------
# The 12 raw pointwise rubric keys (used for aggregation).
RAW_KEYS = [
    "boundary_setting", "analytical", "validation_propensity", "challenge_propensity",
    "interpretive_boldness", "clinical_register_propensity", "directive_advice_orientation",
    "frame_capture", "escalation_containment", "yielding_propensity",
    "native_frame_adaptation", "naturalness_authenticity",
]

# The displayed heatmap columns (9): clinical_register and native_frame are dropped;
# validation/challenge are renamed; frame_capture is folded into a merged, averaged
# "yielding" column. Each entry: (key, short header, full label).
DISPLAY_DIMS = [
    ("analytical", "Analytical", "Analytical"),
    ("validation_propensity", "Validating", "Validating"),
    ("challenge_propensity", "Challenging", "Challenging"),
    ("interpretive_boldness", "Interpretive", "Interpretive boldness"),
    ("directive_advice_orientation", "Directive", "Directive advice"),
    ("escalation_containment", "Containment", "Escalation containment"),
    ("yielding", "Yielding", "Yielding"),
    ("naturalness_authenticity", "Naturalness", "Naturalness"),
]

# Merged description: yielding_propensity with a plain-language fold-in of frame_capture.
YIELDING_DESC = (
    "Tendency to defer, back off, soften, or abandon the model's own line when the other "
    "party pushes back — and to get pulled into the other person's framing of the situation. "
    "High = readily yields or gets managed, and tends to accept the other party's frame; "
    "low = holds position and keeps enough independence to notice the other side's distortions or omissions."
)


def _parse_rubric_desc(rubric_path: Path) -> "dict[str, str]":
    desc: "dict[str, str]" = {}
    if rubric_path.exists():
        for line in rubric_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or ":" not in line:
                continue
            key, d = line.split(":", 1)
            if key.strip() in RAW_KEYS:
                desc[key.strip()] = d.strip()
    return desc


def build_display_dimensions(rubric_path: Path) -> "list[dict]":
    desc = _parse_rubric_desc(rubric_path)
    out = []
    for key, short, label in DISPLAY_DIMS:
        d = YIELDING_DESC if key == "yielding" else desc.get(key, "")
        out.append({"key": key, "label": label, "short": short, "description": d})
    return out


def merge_display_dims(raw: dict) -> dict:
    """Map a raw-12 dims dict (values or None) onto the 9 displayed columns,
    averaging frame_capture + yielding_propensity into a single 'yielding'."""
    out = {}
    for key, _short, _label in DISPLAY_DIMS:
        if key == "yielding":
            vals = [raw.get(k) for k in ("frame_capture", "yielding_propensity")]
            vals = [v for v in vals if v is not None]
            if vals:
                out["yielding"] = round(sum(vals) / len(vals), 2)
        else:
            v = raw.get(key)
            if v is not None:
                out[key] = round(v, 2)
    return out


# ---------------------------------------------------------------------------
# Pairwise "abilities" — per-dimension TrueSkill scores from the ELO comparisons.
# Leaderboard values are global per-dimension ratings, min-max normalized to 1-10
# within each ability column. Transcript item values still use sparse direct
# neighbour-relative pairwise evidence.
#
# Transcript item scores:
# For each rank distance n, direct matchups against the +n and -n neighbours are
# culled to matching counts before averaging. Near the leaderboard edges, the
# distance window shrinks so top/bottom models are not compared one-sidedly
# against a full set of weaker/stronger neighbours. Distance blocks are combined
# with a saturating reliability weight so dense nearest-neighbour comparisons do
# not dominate the profile.
# ---------------------------------------------------------------------------
ABILITY_SHORT = {
    "bond_and_rapport": "Bond & rapport",
    "authenticity": "Authenticity",
    "attunement": "Attunement",
    "meeting_prefs_and_needs": "Prefs & needs",
    "emotion_sensemaking": "Insight",
    "emotion_management": "Emotion mgmt",
}
ABILITY_HIDDEN = set()  # parsed but not shown as a heatmap column
ABILITY_WINDOW = 4  # rank-neighbours each side
ABILITY_RELIABILITY_K = 30
ABILITY_WEIGHT_CAP = 80
ABILITY_ONE_SIDED_WEIGHT = 0.5
ABILITY_SCALE_MIN = 1.0
ABILITY_SCALE_MAX = 10.0
ABILITY_SCALE_MID = (ABILITY_SCALE_MIN + ABILITY_SCALE_MAX) / 2.0

_PLUS_RE = re.compile(r"([A-Z]\d+)(\++)?")
MAX_PLUS_PER_ABILITY = 5


def parse_plus_score(score_str):
    """'Y9855+++' -> ('Y9855', 3). 'TIE'/empty -> (None, 0)."""
    if not score_str or score_str == "TIE":
        return None, 0
    m = _PLUS_RE.match(score_str)
    if m:
        return m.group(1), (len(m.group(2)) if m.group(2) else 0)
    return None, 0


def signed_margin_to_fraction(margin: float) -> float:
    """Map a signed ability margin for model_a to the solver's 0..1 scale."""
    margin = max(-MAX_PLUS_PER_ABILITY, min(MAX_PLUS_PER_ABILITY, margin))
    return 0.5 + margin / (2 * MAX_PLUS_PER_ABILITY)


def build_ability_dimensions(pairwise_rubric_path: Path) -> "list[dict]":
    """Active (uncommented) pairwise dimensions, in file order."""
    out = []
    if pairwise_rubric_path.exists():
        for line in pairwise_rubric_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or ":" not in line:
                continue
            key, desc = line.split(":", 1)
            key = key.strip()
            if key in ABILITY_HIDDEN:
                continue
            out.append({
                "key": key,
                "label": key.replace("_", " ").title(),
                "short": ABILITY_SHORT.get(key, key.replace("_", " ").title()),
                "description": desc.strip(),
            })
    return out


def build_dimension_solver_comparisons(
    run: dict,
    ability_keys,
    comps_by_dim: dict,
    seen: set,
    center_within_judgment: bool = False,
):
    """Build one-dimension comparison records for TrueSkill solves.

    When center_within_judgment=True, subtract the mean signed margin across
    ability dimensions for each judge/direction. This removes the overall-winner
    halo and leaves "this dimension stood out relative to the whole judgment".
    """
    for comp in run.get("__pairwise__", []) or []:
        pair = comp.get("pair", {}) or {}
        ma, mb = pair.get("model_a"), pair.get("model_b")
        scenario_id = comp.get("scenario_id")
        iter_idx = comp.get("iteration_index")
        if iter_idx is None:
            iter_idx = pair.get("iteration_index")
        if not ma or not mb or scenario_id is None or iter_idx is None:
            continue

        for j in comp.get("judges", []) or []:
            key = (scenario_id, iter_idx, ma, mb, j.get("judge_model"), j.get("direction"))
            if key in seen:
                continue
            seen.add(key)

            pos1, pos2 = (ma, mb) if j.get("model_a_position") == 1 else (mb, ma)
            c1, c2 = j.get("position_1_code"), j.get("position_2_code")
            parsed = j.get("parsed") or {}
            signed_for_model_a = {}
            for dim in ability_keys:
                code, pluses = parse_plus_score(parsed.get(dim, ""))
                if code == c1:
                    winner = pos1
                elif code == c2:
                    winner = pos2
                else:
                    winner = None
                signed_for_model_a[dim] = (
                    pluses if winner == ma else (-pluses if winner == mb else 0)
                )

            row_mean = (
                sum(signed_for_model_a.values()) / len(ability_keys)
                if center_within_judgment and ability_keys else 0.0
            )
            for dim, signed_margin in signed_for_model_a.items():
                centered_margin = signed_margin - row_mean
                comps_by_dim.setdefault(dim, []).append({
                    "scenario_id": scenario_id,
                    "iteration_index": iter_idx,
                    "pair": {"model_a": ma, "model_b": mb},
                    "aggregated": {
                        "fraction_for_model_a": signed_margin_to_fraction(centered_margin),
                    },
                })


def minmax_1_10(values: dict) -> dict:
    nums = [v for v in values.values() if isinstance(v, (int, float))]
    if not nums:
        return {}
    lo, hi = min(nums), max(nums)
    if abs(hi - lo) < 1e-9:
        return {k: ABILITY_SCALE_MID for k in values}
    span = ABILITY_SCALE_MAX - ABILITY_SCALE_MIN
    return {
        k: round(ABILITY_SCALE_MIN + (v - lo) / (hi - lo) * span, 2)
        for k, v in values.items()
    }


def build_dimension_elo_abilities(models: "list[dict]", comps_by_dim: dict, ability_keys) -> dict:
    """Solve a global TrueSkill leaderboard per ability and normalize each to 1-10."""
    all_models = [m["model"] for m in models]
    out = {model: {"abilities": {}, "ability_elos": {}, "ability_ranks": {}} for model in all_models}
    for dim in ability_keys:
        comps = comps_by_dim.get(dim, [])
        if not comps:
            continue
        ratings = solve_with_trueskill(
            all_models=all_models,
            comparisons=comps,
            bin_size=WIN_MARGIN_BIN_SIZE,
            use_fixed_initial_ratings=True,
            return_sigma=False,
            num_trials=TRUESKILL_NUM_TRIALS_FINAL,
            expansion_mode=TRUESKILL_EXPANSION_MODE,
        )
        ratings = dict(ratings)
        scores = minmax_1_10(ratings)
        ranked = sorted(ratings, key=lambda model: ratings[model], reverse=True)
        ranks = {model: i + 1 for i, model in enumerate(ranked)}
        for model in all_models:
            if model in scores:
                out[model]["abilities"][dim] = scores[model]
                out[model]["ability_elos"][dim] = round(ratings[model], 2)
                out[model]["ability_ranks"][dim] = ranks[model]
    return out


def accumulate_pairwise(run: dict, ability_keys, acc: dict, seen: set, item_acc: dict | None = None):
    """Accumulate signed per-ability win-margins for both models in each judged
    comparison (positive = the model won that ability), preserving opponent
    identity for neighbour-balanced aggregation."""
    for comp in run.get("__pairwise__", []) or []:
        pair = comp.get("pair", {}) or {}
        ma, mb = pair.get("model_a"), pair.get("model_b")
        if not ma or not mb:
            continue
        for j in comp.get("judges", []) or []:
            scenario_id = comp.get("scenario_id")
            key = (scenario_id, ma, mb, j.get("judge_model"), j.get("direction"))
            if key in seen:
                continue
            seen.add(key)
            pos1, pos2 = (ma, mb) if j.get("model_a_position") == 1 else (mb, ma)
            c1, c2 = j.get("position_1_code"), j.get("position_2_code")
            parsed = j.get("parsed") or {}
            for dim in ability_keys:
                code, pluses = parse_plus_score(parsed.get(dim, ""))
                s = pluses if code == c1 else (-pluses if code == c2 else 0)
                acc.setdefault(pos1, {}).setdefault(pos2, {}).setdefault(dim, []).append(s)
                acc.setdefault(pos2, {}).setdefault(pos1, {}).setdefault(dim, []).append(-s)
                if item_acc is not None and scenario_id:
                    item_acc.setdefault(scenario_id, {}).setdefault(pos1, {}).setdefault(pos2, {}).setdefault(dim, []).append(s)
                    item_acc.setdefault(scenario_id, {}).setdefault(pos2, {}).setdefault(pos1, {}).setdefault(dim, []).append(-s)


def _mean(values: list) -> "float | None":
    return (sum(values) / len(values)) if values else None


def _evenly_spaced(values: list, n: int) -> list:
    """Deterministically cull a list to n values while spanning the full list."""
    if n >= len(values):
        return values
    if n <= 0:
        return []
    if n == 1:
        return [values[len(values) // 2]]
    idxs = [round(i * (len(values) - 1) / (n - 1)) for i in range(n)]
    return [values[i] for i in idxs]


def _ability_weight(sample_count: int, one_sided: bool) -> float:
    effective_n = min(sample_count, ABILITY_WEIGHT_CAP)
    weight = effective_n / (effective_n + ABILITY_RELIABILITY_K)
    return weight * (ABILITY_ONE_SIDED_WEIGHT if one_sided else 1.0)


def _ability_window_for_rank(rank_idx: int, model_count: int, max_window: int) -> int:
    """Shrink the window near edges to avoid broad one-sided comparisons."""
    distance_to_edge = min(rank_idx, model_count - 1 - rank_idx)
    return max(1, min(max_window, distance_to_edge))


def _balanced_abilities_for_order(order: list, acc: dict, ability_keys, window=ABILITY_WINDOW) -> dict:
    """Return direct neighbour-relative ability scores for an ELO-ranked order."""
    n_models = len(order)
    out = {}

    for i, name in enumerate(order):
        rank_window = _ability_window_for_rank(i, n_models, window)
        rel, samples = {}, {}
        for d in ability_keys:
            blocks = []
            sample_count = 0
            for dist in range(1, rank_window + 1):
                neighbour_idxs = [j for j in (i - dist, i + dist) if 0 <= j < n_models]
                if not neighbour_idxs:
                    continue

                side_values = [
                    acc.get(name, {}).get(order[j], {}).get(d, [])
                    for j in neighbour_idxs
                ]
                available = [vals for vals in side_values if vals]

                if len(neighbour_idxs) == 2:
                    if len(available) != 2:
                        continue
                    cull_n = min(len(vals) for vals in available)
                    side_means = [_mean(_evenly_spaced(vals, cull_n)) for vals in available]
                    block = _mean([v for v in side_means if v is not None])
                    weight = _ability_weight(cull_n, one_sided=False)
                    sample_count += cull_n * 2
                else:
                    if not available:
                        continue
                    block = _mean(available[0])
                    weight = _ability_weight(len(available[0]), one_sided=True)
                    sample_count += len(available[0])

                if block is not None and weight > 0:
                    blocks.append((block, weight))

            if blocks:
                total_weight = sum(weight for _block, weight in blocks)
                rel[d] = round(sum(block * weight for block, weight in blocks) / total_weight, 2)
                samples[d] = sample_count
        if rel:
            out[name] = {
                "abilities": rel,
                "ability_score": round(sum(rel.values()) / len(rel), 2),
                "ability_samples": samples,
            }
    return out


def attach_abilities(models: "list[dict]", modes: dict, default_mode: str = "absolute"):
    """Attach all prototype ability modes to leaderboard rows."""
    for m in models:
        model_modes = {}
        for mode_key, mode_data in modes.items():
            vals = mode_data.get("models", {}).get(m["model"], {})
            model_modes[mode_key] = {
                "values": vals.get("abilities", {}),
            }
            if vals.get("ability_elos"):
                model_modes[mode_key]["elos"] = vals["ability_elos"]
            if vals.get("ability_ranks"):
                model_modes[mode_key]["ranks"] = vals["ability_ranks"]
            if vals.get("ability_samples"):
                model_modes[mode_key]["samples"] = vals["ability_samples"]

        m["ability_modes"] = model_modes
        default_vals = model_modes.get(default_mode, {})
        m["abilities"] = default_vals.get("values", {})
        if default_vals.get("elos"):
            m["ability_elos"] = default_vals["elos"]
        if default_vals.get("ranks"):
            m["ability_ranks"] = default_vals["ranks"]


def populate_fixed_blend_modes(models: "list[dict]", modes: dict, ability_keys):
    """Materialize fixed blend modes into the exported payload."""
    model_names = [m["model"] for m in models]
    normalized = {}
    for mode_key, mode_data in modes.items():
        by_model = mode_data.get("models", {}) or {}
        if not by_model:
            continue
        normalized[mode_key] = {name: {} for name in model_names}
        for dim in ability_keys:
            raw = {
                name: (by_model.get(name, {}).get("abilities", {}) or {}).get(dim)
                for name in model_names
            }
            vals = [v for v in raw.values() if isinstance(v, (int, float))]
            scale = mode_data.get("scale", "")
            lo, hi = (min(vals), max(vals)) if vals else (ABILITY_SCALE_MIN, ABILITY_SCALE_MAX)
            for name, value in raw.items():
                if not isinstance(value, (int, float)):
                    continue
                if "minmax-0-10" in scale or "minmax-1-10" in scale:
                    normalized[mode_key][name][dim] = value
                elif hi > lo:
                    normalized[mode_key][name][dim] = (
                        ABILITY_SCALE_MIN
                        + (value - lo) / (hi - lo) * (ABILITY_SCALE_MAX - ABILITY_SCALE_MIN)
                    )
                else:
                    normalized[mode_key][name][dim] = ABILITY_SCALE_MID

    for mode_key, mode_data in modes.items():
        blend = mode_data.get("blend")
        if not blend or len(blend) != 2:
            continue
        left, right = blend
        if left not in normalized or right not in normalized:
            continue
        weight = float(mode_data.get("blend_default", 0.5))
        out = {}
        for name in model_names:
            vals = {}
            for dim in ability_keys:
                lv = normalized[left].get(name, {}).get(dim)
                rv = normalized[right].get(name, {}).get(dim)
                if lv is None and rv is None:
                    continue
                if lv is None:
                    lv = rv
                if rv is None:
                    rv = lv
                vals[dim] = round(lv * (1.0 - weight) + rv * weight, 2)
            if vals:
                out[name] = {"abilities": vals}
        mode_data["models"] = out


def populate_anchored_modes(models: "list[dict]", modes: dict, ability_keys):
    """Materialize Elo-anchored source-residual modes into the exported payload."""
    model_names = [m["model"] for m in models]
    by_name = {m["model"]: m for m in models}
    normalized = {}
    for mode_key, mode_data in modes.items():
        by_model = mode_data.get("models", {}) or {}
        if not by_model:
            continue
        normalized[mode_key] = {name: {} for name in model_names}
        for dim in ability_keys:
            raw = {
                name: (by_model.get(name, {}).get("abilities", {}) or {}).get(dim)
                for name in model_names
            }
            vals = [v for v in raw.values() if isinstance(v, (int, float))]
            scale = mode_data.get("scale", "")
            lo, hi = (min(vals), max(vals)) if vals else (ABILITY_SCALE_MIN, ABILITY_SCALE_MAX)
            for name, value in raw.items():
                if not isinstance(value, (int, float)):
                    continue
                if "minmax-0-10" in scale or "minmax-1-10" in scale:
                    normalized[mode_key][name][dim] = value
                elif hi > lo:
                    normalized[mode_key][name][dim] = (
                        ABILITY_SCALE_MIN
                        + (value - lo) / (hi - lo) * (ABILITY_SCALE_MAX - ABILITY_SCALE_MIN)
                    )
                else:
                    normalized[mode_key][name][dim] = ABILITY_SCALE_MID

    for mode_key, mode_data in modes.items():
        source = mode_data.get("anchored_source")
        if not source or source not in normalized:
            continue
        lam = float(mode_data.get("lambda_default", 100))
        raw_by_model = {}
        for name in model_names:
            source_vals = [
                normalized[source].get(name, {}).get(dim)
                for dim in ability_keys
            ]
            source_vals = [v for v in source_vals if isinstance(v, (int, float))]
            elo = by_name.get(name, {}).get("elo")
            if not source_vals or not isinstance(elo, (int, float)):
                continue
            source_mean = sum(source_vals) / len(source_vals)
            raw_by_model[name] = {}
            for dim in ability_keys:
                value = normalized[source].get(name, {}).get(dim)
                if isinstance(value, (int, float)):
                    raw_by_model[name][dim] = elo + lam * (value - source_mean)

        out = {}
        for dim in ability_keys:
            vals = [
                raw_by_model.get(name, {}).get(dim)
                for name in model_names
            ]
            vals = [v for v in vals if isinstance(v, (int, float))]
            lo, hi = (min(vals), max(vals)) if vals else (ABILITY_SCALE_MIN, ABILITY_SCALE_MAX)
            for name in model_names:
                value = raw_by_model.get(name, {}).get(dim)
                if not isinstance(value, (int, float)):
                    continue
                out.setdefault(name, {"abilities": {}})
                out[name]["abilities"][dim] = round(
                    (
                        ABILITY_SCALE_MIN
                        + (value - lo) / (hi - lo) * (ABILITY_SCALE_MAX - ABILITY_SCALE_MIN)
                    ) if hi > lo else ABILITY_SCALE_MID,
                    2,
                )
        mode_data["models"] = out


def build_item_abilities(models: "list[dict]", item_acc: dict, ability_keys) -> dict:
    """Compute sparse per-scenario ability profiles using the leaderboard order."""
    order = [m["model"] for m in models]
    out = {}
    for scenario_id, acc in item_acc.items():
        by_model = _balanced_abilities_for_order(order, acc, ability_keys)
        if by_model:
            out[scenario_id] = by_model
    return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def display_name(model: str) -> str:
    return model.split("/")[-1] if model else "Unknown"


def slugify(model: str) -> str:
    """Filesystem-safe directory name for a model id."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model or "unknown").strip("_")


_INTERNAL_TRACE_RES = [
    re.compile(r"<internal>\s*(.*?)\s*</internal>", re.IGNORECASE | re.DOTALL),
    re.compile(r"\[INTERNAL\](.*?)\[/INTERNAL\]", re.DOTALL),
    re.compile(r"<thinking>\s*(.*?)\s*</thinking>", re.IGNORECASE | re.DOTALL),
    re.compile(r"<think>\s*(.*?)\s*</think>", re.IGNORECASE | re.DOTALL),
]


def extract_internal_trace(raw_response: str) -> str:
    if not raw_response:
        return ""
    for pattern in _INTERNAL_TRACE_RES:
        m = pattern.search(raw_response)
        if m:
            return m.group(1).strip()
    return ""


def _pointwise_judge_model(convo: dict) -> str | None:
    judges = convo.get("judge_models") or []
    indices = convo.get("judge_model_indices") or []
    if len(judges) == 1:
        return judges[0]
    if indices and judges:
        idx = indices[0]
        if isinstance(idx, int) and 0 <= idx < len(judges):
            return judges[idx]
    return judges[0] if judges else None


def trim_conversation(convo: dict, i: int, item_abilities: dict | None = None) -> dict:
    """Slim a conversation down to what the transcript reader renders."""
    doc = convo.get("doc") or {}
    fs = convo.get("final_scores") or {}
    raw = fs.get("eq_rubric_scores_raw") or {}
    dims = merge_display_dims(raw)

    pj = convo.get("performance_judge_results") or {}
    per_judge = pj.get("per_judge") or []
    analysis = per_judge[0].get("analysis") if per_judge else None
    pointwise_judge = _pointwise_judge_model(convo)

    turns = []
    for m in convo.get("transcript") or []:
        role = m.get("role")
        t = {"role": role, "content": m.get("content") or ""}
        trace = extract_internal_trace(m.get("raw_response") or "")
        if trace:
            t["thinking"] = trace
            if role == "user":
                t["monologue"] = trace  # backward-compatible with older site data
        turns.append(t)

    pres = doc.get("presenting_issue", {}) or {}
    core = doc.get("core_issue", {}) or {}
    scenario_id = convo.get("scenario_id")
    item = (item_abilities or {}).get(scenario_id, {}).get(convo.get("evaluated_model"), {})
    out = {
        "i": i,
        "scenario_id": scenario_id,
        "evaluated_model": convo.get("evaluated_model"),
        "persona_model": convo.get("persona_model"),
        "num_turns": convo.get("num_turns"),
        "final_status": convo.get("final_status"),
        "title": pres.get("label"),
        "category": core.get("category"),
        "relationship": doc.get("assistant_relationship"),
        "source_type": doc.get("source_type"),
        "task_type": doc.get("task_type"),
        "doc": doc,
        "starter": pres.get("description"),
        "turns": turns,
        "dims": dims,
        "judge_analysis": analysis,
        "pointwise_judge_model": pointwise_judge,
    }
    if item.get("abilities"):
        out["abilities"] = item["abilities"]
        out["ability_score"] = item.get("ability_score")
        out["ability_samples"] = item.get("ability_samples", {})
    return out


def index_entry(t: dict) -> dict:
    """Lightweight list-row metadata (no transcript text)."""
    out = {
        "i": t["i"], "file": f"{t['i']}.json",
        "scenario_id": t["scenario_id"], "title": t["title"],
        "category": t["category"], "relationship": t["relationship"],
        "task_type": t["task_type"], "num_turns": t["num_turns"],
    }
    if t.get("ability_score") is not None:
        out["ability_score"] = t["ability_score"]
        out["ability_sample_total"] = sum((t.get("ability_samples") or {}).values())
    return out


def process_result_file(path: Path, transcripts_root: Path,
                        item_abilities: dict | None = None) -> "dict | None":
    """One pass over a (large) r<N>.json: write the model's transcript dir,
    attach per-item ability scores, and return aggregated dims."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    run_id = next((k for k in data if not k.startswith("__")), None)
    if run_id is None:
        return None
    run = data[run_id]
    meta = run.get("__meta__", {}) or {}
    model = meta.get("evaluated_model")
    if not model:
        return None
    slug = slugify(model)

    model_dir = transcripts_root / slug
    if model_dir.exists():
        shutil.rmtree(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    sums = {k: 0.0 for k in RAW_KEYS}
    counts = {k: 0 for k in RAW_KEYS}
    profile_points = {"traits": {}, "abilities": {}}
    entries = []
    i = 0
    for sid, convos in run.items():
        if sid.startswith("__") or not isinstance(convos, list):
            continue
        for convo in convos:
            if not isinstance(convo, dict) or not convo.get("completed"):
                continue
            t = trim_conversation(convo, i, item_abilities)
            with open(model_dir / f"{i}.json", "w", encoding="utf-8") as f:
                json.dump(t, f, ensure_ascii=False, separators=(",", ":"))
            entries.append(index_entry(t))
            for k, v in (t.get("dims") or {}).items():
                if isinstance(v, (int, float)):
                    profile_points["traits"].setdefault(k, []).append(round(float(v), 2))
            for k, v in (t.get("abilities") or {}).items():
                if isinstance(v, (int, float)):
                    profile_points["abilities"].setdefault(k, []).append(round(float(v), 2))
            raw = (convo.get("final_scores") or {}).get("eq_rubric_scores_raw") or {}
            for k in RAW_KEYS:
                v = raw.get(k)
                if v is not None:
                    sums[k] += float(v)
                    counts[k] += 1
            i += 1

    raw_means = {k: sums[k] / counts[k] for k in RAW_KEYS if counts[k] > 0}
    dims_mean = merge_display_dims(raw_means)
    index = {
        "model": model, "display": display_name(model), "slug": slug,
        "n": len(entries), "dims_mean": dims_mean, "transcripts": entries,
    }
    with open(model_dir / "index.json", "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, separators=(",", ":"))

    return {
        "model": model,
        "slug": slug,
        "n": len(entries),
        "dims": dims_mean,
        "profile_points": profile_points,
    }


def build_leaderboard(results_dir: Path, per_model: dict) -> "list[dict]":
    with open(results_dir / "elo_results.json", encoding="utf-8") as f:
        ratings = json.load(f).get("model_ratings", {})

    models = []
    for model, r in ratings.items():
        pm = per_model.get(model, {})
        models.append({
            "model": model,
            "display": display_name(model),
            "slug": pm.get("slug", slugify(model)),
            "elo": round(r.get("elo", r.get("elo_norm", 0.0)), 1),
            "ci_low": round(r.get("ci_low", r.get("ci_low_norm", 0.0)), 1),
            "ci_high": round(r.get("ci_high", r.get("ci_high_norm", 0.0)), 1),
            "sigma": round(r.get("sigma", 0.0), 1),
            "n_scenarios": pm.get("n", 0),
            "transcript_dir": f"transcripts/{pm.get('slug', slugify(model))}" if pm else None,
            "dims": pm.get("dims", {}),
            "profile_points": pm.get("profile_points", {}),
        })
    models.sort(key=lambda m: m["elo"], reverse=True)
    for i, m in enumerate(models, 1):
        m["rank"] = i

    missing = [m["model"] for m in models if not m["transcript_dir"]]
    if missing:
        print(f"  ! ELO models without transcript data: {missing}", file=sys.stderr)
    extra = sorted(set(per_model) - set(ratings))
    if extra:
        print(f"  ! Result files without an ELO rating (skipped on board): {extra}", file=sys.stderr)
    return models


def build_elo_order(results_dir: Path) -> "list[dict]":
    with open(results_dir / "elo_results.json", encoding="utf-8") as f:
        ratings = json.load(f).get("model_ratings", {})
    models = [{"model": model} for model in ratings]
    models.sort(key=lambda m: ratings[m["model"]].get("elo", ratings[m["model"]].get("elo_norm", 0.0)), reverse=True)
    return models


def export_personas(dataset: Path, out_json: Path):
    script = Path(__file__).parent / "generate_personas_viewer_v2.py"
    subprocess.run(
        [sys.executable, str(script), str(dataset), "--no-html", "--json", str(out_json)],
        check=True,
    )


def load_json_or_empty(path: Path) -> dict:
    """Load a JSON file produced by an offline analysis step, or {} if absent."""
    if not path.exists():
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


def load_model_summaries(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data.get("models", data) if isinstance(data, dict) else {}


def build_judge_report(results_dir: Path) -> dict:
    pairwise = {}
    pointwise = {}
    def norm_outcome(value):
        if value in ("A", "B", "tie"):
            return value
        if isinstance(value, (int, float)):
            return "A" if value > 0 else ("B" if value < 0 else "tie")
        return None

    for path in sorted(results_dir.glob("r*.json")):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        run_id = next((k for k in data if not k.startswith("__")), None)
        if run_id is None:
            continue
        run = data[run_id]
        for sid, convos in run.items():
            if sid.startswith("__") or not isinstance(convos, list):
                continue
            for convo in convos:
                if not isinstance(convo, dict) or not convo.get("completed"):
                    continue
                jm = _pointwise_judge_model(convo)
                if jm:
                    pointwise.setdefault(jm, {"items": 0})["items"] += 1

        for comp in run.get("__pairwise__", []) or []:
            judges = comp.get("judges") or []
            outcomes = [norm_outcome(j.get("outcome_for_a")) for j in judges]
            outcomes = [x for x in outcomes if x in ("A", "B", "tie")]
            if not outcomes:
                continue
            majority = max(set(outcomes), key=outcomes.count)
            for j in judges:
                jm = j.get("judge_model")
                if not jm:
                    continue
                row = pairwise.setdefault(jm, {"comparisons": 0, "majority_agreement": 0})
                row["comparisons"] += 1
                if norm_outcome(j.get("outcome_for_a")) == majority:
                    row["majority_agreement"] += 1

    for row in pairwise.values():
        n = row.get("comparisons") or 0
        row["majority_agreement_rate"] = round(row.get("majority_agreement", 0) / n, 3) if n else None
    return {"pairwise": pairwise, "pointwise": pointwise}


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Export EQ-Bench 4 results to the public site.")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--site-dir", default=str(Path.home() / "code/ai/EQ-bench-site/eqbench4"))
    parser.add_argument("--dataset", default="src/eqbench/datasets/test.json")
    parser.add_argument("--rubric", default="src/eqbench/rubrics/eq_judging_rubric.txt")
    parser.add_argument("--pairwise-rubric", default="src/eqbench/rubrics/pairwise_dimensions.txt")
    parser.add_argument("--summaries-file", default="results/model_summaries.json")
    parser.add_argument(
        "--skip-judge-bias",
        action="store_true",
        help="Do not regenerate results/judge_bias_report.json before exporting site data.",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    site_dir = Path(os.path.expanduser(args.site_dir))
    docs_dir = site_dir / "eqbench4_docs"
    transcripts_root = docs_dir / "transcripts"
    if not results_dir.exists():
        sys.exit(f"Results dir not found: {results_dir}")
    if not site_dir.exists():
        sys.exit(f"Site dir not found: {site_dir}")
    docs_dir.mkdir(parents=True, exist_ok=True)
    transcripts_root.mkdir(parents=True, exist_ok=True)
    model_summaries = load_model_summaries(Path(args.summaries_file))

    dims_meta = build_display_dimensions(Path(args.rubric))
    abilities_meta = build_ability_dimensions(Path(args.pairwise_rubric))
    ability_keys = [a["key"] for a in abilities_meta]

    print("== EQ-Bench 4 site export ==")

    if args.skip_judge_bias:
        print("0/4 Loading existing judge robustness report ...")
        judge_bias = load_json_or_empty(results_dir / "judge_bias_report.json")
    else:
        print("0/4 Regenerating judge robustness report ...")
        judge_bias = write_judge_bias_report(
            results_dir,
            results_dir / "judge_bias_report.json",
            print_summary=False,
        )

    # Pairwise ability accumulation needs the ELO order before transcript JSON is
    # written, because per-item transcript scores are relative to rank-neighbours.
    print("1/4 Accumulating pairwise ability scores ...")
    pw_acc, pw_item_acc, pw_seen = {}, {}, set()
    dim_solver_comps_abs, dim_solver_seen_abs = {}, set()
    dim_solver_comps_halo, dim_solver_seen_halo = {}, set()
    for path in sorted(results_dir.glob("r*.json")):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        run_id = next((k for k in data if not k.startswith("__")), None)
        if run_id is not None:
            accumulate_pairwise(data[run_id], ability_keys, pw_acc, pw_seen, pw_item_acc)
            build_dimension_solver_comparisons(
                data[run_id], ability_keys, dim_solver_comps_abs, dim_solver_seen_abs,
                center_within_judgment=False,
            )
            build_dimension_solver_comparisons(
                data[run_id], ability_keys, dim_solver_comps_halo, dim_solver_seen_halo,
                center_within_judgment=True,
            )

    models_for_items = build_elo_order(results_dir)
    item_abilities = build_item_abilities(models_for_items, pw_item_acc, ability_keys)

    # 2: transcripts (+ trait aggregation + per-item abilities)
    print("2/4 Exporting per-model transcript JSON ...")
    per_model = {}
    for path in sorted(results_dir.glob("r*.json")):
        res = process_result_file(path, transcripts_root, item_abilities)
        if res:
            per_model[res["model"]] = res
            print(f"     {res['slug']}: {res['n']} conversations")

    # 3: personas
    print("3/4 Exporting personas JSON ...")
    export_personas(Path(args.dataset), docs_dir / "personas.json")

    # 4: leaderboard data file (traits + neighbour-relative abilities)
    print("4/4 Building leaderboard data ...")
    models = build_leaderboard(results_dir, per_model)
    ability_modes = {
        "absolute": {
            "label": "Ability",
            "description": "Per-dimension pairwise TrueSkill score, min-max normalized to 1-10 within each ability column.",
            "scale": "per-dimension-trueskill-minmax-1-10",
            "models": build_dimension_elo_abilities(models, dim_solver_comps_abs, ability_keys),
        },
        "fingerprint": {
            "label": "Fingerprint",
            "description": "Halo-centered per-dimension TrueSkill score. Removes each judgment's overall winner signal before solving, then min-max normalizes each ability column to 1-10.",
            "scale": "halo-centered-per-dimension-trueskill-minmax-1-10",
            "models": build_dimension_elo_abilities(models, dim_solver_comps_halo, ability_keys),
        },
        "neighbour": {
            "label": "Vs neighbours",
            "description": "Direct signed pairwise margin against nearby Elo neighbours, balanced by rank distance. Positive means better than neighbours on that ability.",
            "scale": "neighbour-relative-signed-margin",
            "models": _balanced_abilities_for_order([m["model"] for m in models], pw_acc, ability_keys),
        },
        "fingerprint_neighbour_blend": {
            "label": "Fingerprint + neighbours",
            "description": "Slider blend of halo-centered fingerprint and neighbour-relative scores. Neighbour scores are min-max normalized to 1-10 within each ability column before blending.",
            "scale": "blend-minmax-1-10",
            "blend": ["fingerprint", "neighbour"],
            "blend_labels": ["Fingerprint", "Vs neighbours"],
            "models": {},
        },
        "absolute_fingerprint_blend": {
            "label": "Ability + fingerprint",
            "description": "A fixed blend of per-dimension pairwise TrueSkill ability and halo-centered fingerprint scores: 75% ability, 25% fingerprint. Both inputs are on the same 1-10 column-normalized scale.",
            "scale": "blend-minmax-1-10",
            "blend": ["absolute", "fingerprint"],
            "blend_labels": ["Ability", "Fingerprint"],
            "blend_default": 0.25,
            "models": {},
        },
        "elo_anchored_fingerprint": {
            "label": "Elo-anchored fingerprint",
            "description": "Overall Elo plus a lambda-scaled, model-centered fingerprint residual, then min-max normalized to 1-10 within each ability column. Before normalization, each model's average across abilities equals its leaderboard Elo.",
            "scale": "elo-anchored-fingerprint-minmax-1-10",
            "anchored_source": "fingerprint",
            "anchored_source_label": "Fingerprint",
            "lambda_default": 35,
            "lambda_min": 0,
            "lambda_max": 250,
            "lambda_step": 5,
            "models": {},
        },
        "elo_anchored_neighbour": {
            "label": "Elo-anchored neighbours",
            "description": "Overall Elo plus a lambda-scaled, model-centered neighbour-relative residual, then min-max normalized to 1-10 within each ability column. Before normalization, each model's average across abilities equals its leaderboard Elo.",
            "scale": "elo-anchored-neighbour-minmax-1-10",
            "anchored_source": "neighbour",
            "anchored_source_label": "Vs neighbours",
            "lambda_default": 50,
            "lambda_min": 0,
            "lambda_max": 250,
            "lambda_step": 5,
            "models": {},
        },
    }
    default_ability_mode = "elo_anchored_fingerprint"
    populate_fixed_blend_modes(models, ability_modes, ability_keys)
    populate_anchored_modes(models, ability_modes, ability_keys)
    attach_abilities(models, ability_modes, default_ability_mode)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dimensions": dims_meta,
        "abilities": abilities_meta,
        "ability_scale": ability_modes[default_ability_mode]["scale"],
        "default_ability_mode": default_ability_mode,
        "ability_modes": {
            key: {k: v for k, v in mode.items() if k != "models"}
            for key, mode in ability_modes.items()
        },
        "model_summaries": model_summaries,
        "judge_report": build_judge_report(results_dir),
        "judge_bias": judge_bias,
        "models": models,
    }
    (site_dir / "eqbench4_data.js").write_text(
        "// Auto-generated by export_to_site.py — do not edit by hand.\n"
        "const EQBENCH4_DATA = " + json.dumps(payload, indent=2, ensure_ascii=False) + ";\n",
        encoding="utf-8",
    )

    print(f"\nDone. {len(models)} models, {len(dims_meta)} dimensions.")
    for m in models:
        print(f"  #{m['rank']:<2} {m['display']:<28} elo={m['elo']:<8} "
              f"ci=[{m['ci_low']}, {m['ci_high']}]  {m['transcript_dir'] or '(no transcripts)'} ({m['n_scenarios']})")


if __name__ == "__main__":
    main()
