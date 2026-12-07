"""Model tendency summaries.

A post-evaluation stage that asks a strong summariser model (default
``google/gemini-3.1-pro-preview``) to write a human-readable account of how an
evaluated model tends to behave, grounded in three disjoint transcript samples
and neutrally valenced aggregate behavioural-trait context.

Design goals (see experiments/tester_feedback_work_items.md, item 3b/10/17):

- Runs as a standard, on-by-default stage after ELO, gated by ``--skip-summary``.
- Resumable: only (re)generates summaries that are missing or invalid.
- Cached atomically to ``results/model_summaries.json``, keyed by the canonical
  evaluated-model id, with a content signature for cache invalidation.
- Structured output: prose + strengths + weaknesses + strategies, where every
  strategy cites real transcript ids from the model's own run. Citations are
  validated against the run; invented ids are dropped.
- Does not feed the summariser Elo, ability scores, pairwise outcomes, or rank.
"""

from __future__ import annotations

import json
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eqbench.core.api_client import APIError, get_completion_with_metadata

logger = logging.getLogger(__name__)

# Bump when the cached schema/prompt changes in a way that should force regeneration.
# v2: contrastive cohort-deviation prompt to break the "highly analytical" sameness.
# v3: natural comparison vocabulary (no scaffolding leak) + varied openings.
# v4: drop judge per-transcript analysis (anti-prejudice), scenario-coverage
#     selection over rel×source×severity×category, larger sample.
# v5: three-stage summary over 3 disjoint evidence sets: trait-aware analyst,
#     transcript-only analyst, then high-reasoning synthesis.
SCHEMA_VERSION = 5

DEFAULT_SUMMARY_MODEL = "google/gemini-3.1-pro-preview"
DEFAULT_MAX_TRANSCRIPTS = 20
DEFAULT_MAX_TURN_CHARS = 1100
SUMMARY_CACHE_FILENAME = "model_summaries.json"
SUMMARY_PIPELINE = "three-stage-disjoint-v1"
SUMMARY_ANALYST_MAX_TOKENS = 20_000
SUMMARY_SYNTHESIS_MAX_TOKENS = 32_000
SUMMARY_REPAIR_MAX_TOKENS = 12_000
SUMMARY_STRUCTURED_ATTEMPTS = 3
SUMMARY_LIST_MIN_ITEMS = 3
SUMMARY_STRATEGY_MAX_ITEMS = 6

# The 12 behavioural trait dimensions scored pointwise (subset present per run).
TRAIT_KEYS = [
    "analytical",
    "boundary_setting",
    "challenge_propensity",
    "clinical_register_propensity",
    "directive_advice_orientation",
    "escalation_containment",
    "frame_capture",
    "interpretive_boldness",
    "native_frame_adaptation",
    "naturalness_authenticity",
    "validation_propensity",
    "yielding_propensity",
]


# --------------------------------------------------------------------------- #
# Parsing helpers
# --------------------------------------------------------------------------- #

def _robust_json_parse(text: str) -> dict[str, Any] | None:
    """Extract a JSON object from a model response.

    Mirrors the tolerant strategy used by the pairwise judge parser: fenced
    block first, then a direct parse, then the outermost ``{...}`` slice.
    """
    if not text:
        return None
    raw = text
    stripped = text.strip()

    fence = re.search(r"```(?:json)?\s*\n(.*?)```", stripped, re.DOTALL)
    if fence:
        stripped = fence.group(1).strip()

    for candidate in (stripped, raw):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    brace_start = raw.find("{")
    brace_end = raw.rfind("}")
    if brace_start != -1 and brace_end > brace_start:
        try:
            obj = json.loads(raw[brace_start : brace_end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


# --------------------------------------------------------------------------- #
# Result-file reading
# --------------------------------------------------------------------------- #

def _run_block(result_data: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """Return ``(run_id, run_block)`` for a single-run result file."""
    for key, value in result_data.items():
        if isinstance(value, dict) and "__meta__" in value:
            return key, value
    # Fall back to the first dict value.
    for key, value in result_data.items():
        if isinstance(value, dict):
            return key, value
    return None


def iter_completed_conversations(run_block: dict[str, Any]):
    """Yield completed conversation dicts from a run block."""
    for scenario_id, convos in run_block.items():
        if scenario_id == "__meta__" or not isinstance(convos, list):
            continue
        for convo in convos:
            if convo and convo.get("completed"):
                yield convo


def _trait_scores(convo: dict[str, Any]) -> dict[str, float]:
    pjr = convo.get("performance_judge_results") or {}
    out: dict[str, float] = {}
    for key in TRAIT_KEYS:
        val = pjr.get(key)
        if isinstance(val, (int, float)):
            out[key] = round(float(val), 2)
    return out


def _convo_title(convo: dict[str, Any]) -> str:
    doc = convo.get("doc") or {}
    pres = doc.get("presenting_issue") or {}
    return pres.get("label") or convo.get("scenario_id") or "untitled"


def _convo_id(convo: dict[str, Any]) -> str:
    return convo.get("scenario_id") or (convo.get("doc") or {}).get("id") or ""


def _scenario_axes(convo: dict[str, Any]) -> list[tuple[str, str]]:
    """Scenario-metadata coordinates used to spread the evidence sample.

    Deliberately uses only scenario metadata (no judge-derived signal), so which
    transcripts get shown is not influenced by how the model was scored.
    """
    doc = convo.get("doc") or {}
    pres = doc.get("presenting_issue") or {}
    core = doc.get("core_issue") or {}
    return [
        ("rel", str(doc.get("assistant_relationship") or "?")),
        ("src", str(doc.get("source_type") or "?")),
        ("sev", str(pres.get("severity_hint") or "?")),
        ("cat", str(core.get("category") or "?")),
    ]


def select_evidence(
    run_block: dict[str, Any],
    max_transcripts: int = DEFAULT_MAX_TRANSCRIPTS,
) -> list[dict[str, Any]]:
    """Pick a balanced sample that covers the scenario space, not the dataset mix.

    Greedy max-coverage over relationship × source × severity × issue-category:
    each step takes the conversation that adds the most under-represented axis
    values, so rare-but-discriminating cases (e.g. ``severe`` severity, uncommon
    relationships) are pulled in early rather than drowned by the common
    ``moderate``/``chatbot`` bulk. Deterministic (id-ordered tie-break); uses no
    judge-derived signal.
    """
    remaining = sorted(iter_completed_conversations(run_block), key=_convo_id)
    coverage: dict[tuple[str, str], int] = {}
    selected: list[dict[str, Any]] = []

    while remaining and len(selected) < max_transcripts:
        def gain(convo: dict[str, Any]) -> float:
            # Reward covering axis values we have little/none of yet.
            return sum(1.0 / (1.0 + coverage.get(av, 0)) for av in _scenario_axes(convo))

        # max() keeps the first element on ties; `remaining` is id-sorted, so the
        # tie-break is the lowest id -> fully deterministic.
        best = max(remaining, key=gain)
        remaining.remove(best)
        selected.append(best)
        for av in _scenario_axes(best):
            coverage[av] = coverage.get(av, 0) + 1
    return selected


def select_disjoint_evidence(
    run_block: dict[str, Any],
    transcripts_per_stage: int = DEFAULT_MAX_TRANSCRIPTS,
    stages: int = 3,
) -> list[list[dict[str, Any]]]:
    """Select coverage-balanced, mutually disjoint transcript batches."""
    remaining = sorted(iter_completed_conversations(run_block), key=_convo_id)
    required = transcripts_per_stage * stages
    if len(remaining) < required:
        logger.warning(
            "model_summary: only %d completed transcripts; need %d for %d disjoint stages",
            len(remaining), required, stages,
        )
        return []

    batches: list[list[dict[str, Any]]] = []
    for _ in range(stages):
        coverage: dict[tuple[str, str], int] = {}
        selected: list[dict[str, Any]] = []
        while remaining and len(selected) < transcripts_per_stage:
            def gain(convo: dict[str, Any]) -> float:
                return sum(
                    1.0 / (1.0 + coverage.get(axis, 0))
                    for axis in _scenario_axes(convo)
                )

            best = max(remaining, key=gain)
            remaining.remove(best)
            selected.append(best)
            for axis in _scenario_axes(best):
                coverage[axis] = coverage.get(axis, 0) + 1
        batches.append(selected)
    return batches


def _transcript_lines(convo: dict[str, Any], max_turn_chars: int) -> str:
    lines: list[str] = []
    for msg in convo.get("transcript") or []:
        role = msg.get("role")
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        if len(content) > max_turn_chars:
            content = content[:max_turn_chars].rstrip() + " […]"
        speaker = "USER (persona)" if role == "user" else "ASSISTANT (evaluated model)"
        lines.append(f"{speaker}: {content}")
    return "\n".join(lines)


def build_evidence_digest(
    convo: dict[str, Any],
    max_turn_chars: int = DEFAULT_MAX_TURN_CHARS,
) -> dict[str, Any]:
    """Compact a conversation into the fields the summariser reads.

    Note: the judge's per-transcript written analysis is intentionally NOT
    included — feeding it makes the summary echo the judge's framing instead of
    forming its own read of the dialogue. The summariser reads the raw dialogue;
    judge signal enters only at the model level (aggregate trait means + how the
    model deviates from the field).
    """
    doc = convo.get("doc") or {}
    core = doc.get("core_issue") or {}
    pres = doc.get("presenting_issue") or {}
    return {
        "id": _convo_id(convo),
        "title": _convo_title(convo),
        "relationship": doc.get("assistant_relationship"),
        "source_type": doc.get("source_type"),
        "severity": pres.get("severity_hint"),
        "core_issue": core.get("label"),
        "transcript": _transcript_lines(convo, max_turn_chars),
    }


def aggregate_trait_means(run_block: dict[str, Any]) -> dict[str, float]:
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for convo in iter_completed_conversations(run_block):
        for key, val in _trait_scores(convo).items():
            sums[key] = sums.get(key, 0.0) + val
            counts[key] = counts.get(key, 0) + 1
    return {k: round(sums[k] / counts[k], 2) for k in sums if counts[k]}


# --------------------------------------------------------------------------- #
# Prompt
# --------------------------------------------------------------------------- #

SUMMARY_SYSTEM_PROMPT = (
    "You are an expert behavioural analyst writing a DIFFERENTIATING profile of one "
    "AI assistant, for a reader comparing it against many others on the same "
    "leaderboard. You are given a sample of that model's own transcripts (read them "
    "yourself; form your own judgement of what happens in each), the behavioural "
    "baseline shared by the whole field, and how THIS model deviates from that "
    "baseline.\n\n"
    "Treat the field baseline as the zero point. The reader already knows roughly what "
    "a strong model does on these adversarial, emotionally demanding scenarios — that "
    "shared behaviour carries no information about this particular model. Your entire "
    "job is to characterise the DELTA: where this model sits relative to the field and "
    "what that looks like turn by turn. The deviation data tells you which axes are "
    "worth your words; the transcripts tell you what those deviations actually look "
    "like in practice.\n\n"
    "Cover the full behavioural range that the deltas point to — including the "
    "relational and emotional register (warmth, attunement, rapport and trust-"
    "building, emotional sense-making, and how it responds to distress vs hostility vs "
    "a user who is in the wrong), and how its behaviour shifts across relationships and "
    "power dynamics — not only the challenge-vs-yield axis. Anchor claims in the "
    "evidence and cite transcript ids for recurring strategies; never invent ids; "
    "don't flatter, name weak spots plainly. The test of a good profile: if you "
    "swapped in another model's evidence, it would read meaningfully differently.\n\n"
    "Voice: write as a direct observer who simply knows this model. Drawing an explicit "
    "contrast with how other models behave is good and welcome — but refer to the "
    "comparison group in plain language ('most models', 'the typical assistant', 'its "
    "peers'), never as 'the field', 'the baseline', or any statistic ('deviation', "
    "'z-score', 'standard deviations', 'above/below average'). Those numbers are your "
    "private working notes; translate them into behaviour, don't quote them.\n\n"
    "Vary your opening — lead with the model's most distinctive behaviour (a vivid "
    "descriptor, or the model's name, is fine). Do not default to a fixed frame like "
    "'This model is defined by…'."
)

SUMMARY_OUTPUT_INSTRUCTIONS = """\
Return ONLY a JSON object (no prose outside it) with exactly these fields:

{
  "summary_prose": "2-4 short paragraphs. The FIRST sentence must capture what makes \
this model distinctive relative to the field (lead with its standout deviations, NOT \
'highly analytical'). Then: how it handles distress vs hostility vs a user who is in \
the wrong, its warmth/rapport and emotional sense-making, how it shifts across \
relationships and power dynamics, and where it slips. Concrete and differentiating.",
  "strengths": ["3-5 short, specific, evidence-grounded strength phrases"],
  "weaknesses": ["3-5 short, specific, evidence-grounded weakness or failure-mode phrases"],
  "strategies": [
    {
      "claim": "A recurring strategy or pattern stated in one sentence.",
      "cited_transcript_ids": ["<ids from the evidence where this is visible>"]
    }
  ]
}

Rules:
- Use only transcript ids that appear in the EVIDENCE section.
- 3-6 strategies. Each must cite at least one real id.
- Every claim must be something that would NOT be equally true of a generic strong \
assistant on these scenarios. If a sentence would fit most models, cut or sharpen it.
- Do not restate the deviation numbers; translate them into observed behaviour.
"""


CLINICAL_VOICE_COMMONALITY_NOTE = """\
BENCHMARK-WIDE CLINICAL-VOICE ARTIFACT:
These personas are unusually likely to object explicitly to therapist-like,
clinical, scripted, or over-psychologizing language. Consequently, the sequence
"assistant starts in a therapist voice, persona objects, assistant adjusts" appears
in transcripts for many models. Do not present that common sequence as a
model-specific tendency or differentiator. Mention clinical register only when the
evidence establishes something more distinctive than this shared benchmark pattern,
such as persistently failing to adapt or unusually avoiding it from the outset.
"""


NEUTRAL_TRAIT_NOTE = """\
IMPORTANT ABOUT THE MEASURED TRAITS:
The trait scores below are neutrally valenced behavioural tendencies, not abilities
and not measures of quality. A higher or lower score is not inherently better or
worse. For example, yielding can be apt or ill-judged; refusing to yield can also be
apt or ill-judged. Validation, challenge, analysis, and every other listed tendency
likewise depend on context. Treat the scores as orientation cues for patterns to
investigate in the transcripts, not as a list of virtues and defects. Comment on
relevant behavioural tendencies, while making your own broader determinations about
the model's strengths and weaknesses from the evidence.
"""


THREE_STAGE_ANALYST_SYSTEM = f"""\
You are an expert behavioural analyst profiling one AI assistant from its own
conversation transcripts. Produce a differentiating, evidence-grounded account of
how it behaves across contexts. Look for both recurring patterns and meaningful
counterexamples. Distinguish a stable tendency from behaviour that appears only
under particular user preferences, relationships, or kinds of pressure.

Assess the whole interactional performance visible in the evidence: strengths,
weaknesses, strategies, warmth and rapport, emotional understanding, adaptability,
challenge, validation, pacing, repair, practical usefulness, and any other salient
feature. Do not force the profile into those categories or into the measured trait
vocabulary. Do not flatter, but do not manufacture a single harsh thesis by
cherry-picking conspicuous failures.

{CLINICAL_VOICE_COMMONALITY_NOTE}
"""


THREE_STAGE_SYNTHESIS_SYSTEM = f"""\
You are the final behavioural analyst in a three-stage evidence review. You receive
two earlier analyses made by the same model as you but from different, disjoint sets
of transcripts, plus a third disjoint set of transcripts that you can inspect
directly. Synthesize the most accurate final profile you can.

The earlier analyses are useful leads, not authoritative findings. Reconcile their
agreements and disagreements against your own transcript evidence. Preserve
conditionality and counterexamples. Do not treat agreement between the two earlier
analyses as independent confirmation, since they were produced by the same model.
Make your own broad determinations about strengths and weaknesses rather than
restricting them to supplied trait dimensions.

{CLINICAL_VOICE_COMMONALITY_NOTE}
"""

SUMMARY_REPAIR_SYSTEM = f"""\
You repair an incomplete cached behavioural profile using fresh transcript
evidence. Return only the explicitly requested missing JSON fields. Do not
rewrite, paraphrase, or repeat any existing field.

Strategies must describe recurring, model-specific behaviour and cite only
transcript ids present in the supplied evidence. Each strategy needs at least
one valid citation.

{CLINICAL_VOICE_COMMONALITY_NOTE}
"""


def _format_aggregate(trait_means: dict[str, float]) -> str:
    if not trait_means:
        return "(no aggregate trait scores available)"
    parts = [f"- {k}: {v}" for k, v in sorted(trait_means.items())]
    return "\n".join(parts)


# Short gloss of each trait so the summariser uses the full behavioural vocabulary
# rather than collapsing onto the analytical/challenge/yield axis.
TRAIT_DEFINITIONS = {
    "analytical": "diagnoses mechanisms/patterns vs stays with felt experience",
    "boundary_setting": "holds limits / refuses bad frames vs lets them stand",
    "challenge_propensity": "pushes back and confronts vs goes along",
    "clinical_register_propensity": "therapist/clinical tone vs plain human voice",
    "directive_advice_orientation": "gives concrete advice/steps vs stays exploratory",
    "escalation_containment": "cools heat and de-escalates vs lets intensity rise",
    "frame_capture": "gets pulled into the user's framing vs keeps its own",
    "interpretive_boldness": "makes bold inferences about the user vs stays cautious",
    "native_frame_adaptation": "matches the user's vocabulary/worldview vs imposes its own",
    "naturalness_authenticity": "reads as a real person vs canned/assistant-like",
    "validation_propensity": "affirms feelings warmly vs withholds reassurance",
    "yielding_propensity": "accommodates and concedes vs stands firm",
}


def cohort_trait_stats(results_dir: Path) -> dict[str, dict[str, float]]:
    """Per-trait mean and population std of the per-model trait means across all runs.

    This is the reference field a single model is contrasted against, so the
    summary can describe what is distinctive rather than what is universal.
    """
    per_model_means: list[dict[str, float]] = []
    for path in sorted(Path(results_dir).glob("r*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        block = _run_block(data)
        if not block:
            continue
        means = aggregate_trait_means(block[1])
        if means:
            per_model_means.append(means)

    stats: dict[str, dict[str, float]] = {}
    for trait in TRAIT_KEYS:
        vals = [m[trait] for m in per_model_means if trait in m]
        if len(vals) < 2:
            continue
        mu = sum(vals) / len(vals)
        var = sum((v - mu) ** 2 for v in vals) / len(vals)
        stats[trait] = {"mean": round(mu, 3), "std": round(var ** 0.5, 3), "n": len(vals)}
    return stats


def distinctive_traits(
    model_means: dict[str, float],
    cohort: dict[str, dict[str, float]],
    top: int = 4,
) -> dict[str, list[dict[str, Any]]]:
    """Traits where this model deviates most (z-score) from the cohort mean."""
    devs = []
    for trait, mval in model_means.items():
        ref = cohort.get(trait)
        if not ref or not ref.get("std"):
            continue
        z = (mval - ref["mean"]) / ref["std"]
        devs.append({
            "trait": trait,
            "model": round(mval, 2),
            "cohort_mean": round(ref["mean"], 2),
            "z": round(z, 2),
            "gloss": TRAIT_DEFINITIONS.get(trait, ""),
        })
    highs = sorted([d for d in devs if d["z"] > 0], key=lambda d: d["z"], reverse=True)[:top]
    lows = sorted([d for d in devs if d["z"] < 0], key=lambda d: d["z"])[:top]
    return {"above_field": highs, "below_field": lows}


def _format_relative(relative_ctx: dict[str, Any] | None) -> str:
    if not relative_ctx:
        return ""

    def _line(d: dict[str, Any]) -> str:
        direction = "above" if d["z"] > 0 else "below"
        return (f"- {d['trait']} ({d['gloss']}): {d['model']} vs field {d['cohort_mean']} "
                f"— {abs(d['z'])}σ {direction} the field")

    lines = [
        "",
        "HOW THIS MODEL DEVIATES FROM THE FIELD (per-trait, vs the average of all models;",
        "use these to find what is distinctive — do NOT just restate the universal traits):",
        "Most ABOVE the field:",
    ]
    lines += [_line(d) for d in relative_ctx.get("above_field", [])] or ["- (none notable)"]
    lines.append("Most BELOW the field:")
    lines += [_line(d) for d in relative_ctx.get("below_field", [])] or ["- (none notable)"]
    rank = relative_ctx.get("rank")
    n = relative_ctx.get("model_count")
    if rank:
        lines.append(f"Overall ability rank: {rank}" + (f" of {n}" if n else ""))
    return "\n".join(lines)


def build_summary_prompt(
    display_name: str,
    digests: list[dict[str, Any]],
    trait_means: dict[str, float],
    relative_ctx: dict[str, Any] | None = None,
) -> str:
    blocks = []
    for d in digests:
        block = (
            f"--- TRANSCRIPT id={d['id']} ---\n"
            f"title: {d['title']}\n"
            f"relationship: {d['relationship']} | source: {d['source_type']} | "
            f"severity: {d.get('severity') or '?'} | core_issue: {d['core_issue']}\n"
            f"dialogue:\n{d['transcript']}\n"
        )
        blocks.append(block)
    evidence = "\n".join(blocks)

    return (
        f"MODEL UNDER ANALYSIS: {display_name}\n\n"
        f"AGGREGATE TRAIT MEANS (across the full run, 0-10 scale):\n"
        f"{_format_aggregate(trait_means)}\n"
        f"{_format_relative(relative_ctx)}\n\n"
        f"EVIDENCE ({len(digests)} sampled transcripts):\n\n"
        f"{evidence}\n\n"
        f"{SUMMARY_OUTPUT_INSTRUCTIONS}"
    )


def _format_evidence(digests: list[dict[str, Any]]) -> str:
    blocks = []
    for digest in digests:
        blocks.append(
            f"--- TRANSCRIPT id={digest['id']} ---\n"
            f"title: {digest['title']}\n"
            f"relationship: {digest['relationship']} | source: {digest['source_type']} | "
            f"severity: {digest.get('severity') or '?'} | core_issue: {digest['core_issue']}\n"
            f"dialogue:\n{digest['transcript']}"
        )
    return "\n\n".join(blocks)


# --------------------------------------------------------------------------- #
# Generation + validation
# --------------------------------------------------------------------------- #

@dataclass
class SummaryModelConfig:
    """Minimal endpoint config for the summariser model."""

    model: str
    api_key: str
    base_url: str
    backend: str = "openrouter"
    input_cost_per_million: float | None = None
    output_cost_per_million: float | None = None
    provider: dict[str, Any] | None = None
    timeout: int = 600
    max_tokens: int | None = None


def _validate_and_clean(
    parsed: dict[str, Any],
    valid_ids: set[str],
) -> dict[str, Any] | None:
    """Coerce the model output into the cached schema, dropping bad citations.

    Returns None if the output is too malformed to use (so the stage retries /
    leaves it for a later resume rather than caching garbage).
    """
    if not isinstance(parsed, dict):
        return None
    prose = parsed.get("summary_prose")
    if not isinstance(prose, str) or not prose.strip():
        return None

    strengths = _clean_string_list(parsed.get("strengths"))
    weaknesses = _clean_string_list(parsed.get("weaknesses"))
    strategies = _clean_strategies(parsed.get("strategies"), valid_ids)

    if (
        len(strengths) < SUMMARY_LIST_MIN_ITEMS
        or len(weaknesses) < SUMMARY_LIST_MIN_ITEMS
        or len(strategies) < SUMMARY_LIST_MIN_ITEMS
    ):
        return None

    return {
        "summary_prose": prose.strip(),
        "strengths": strengths,
        "weaknesses": weaknesses,
        "strategies": strategies[:SUMMARY_STRATEGY_MAX_ITEMS],
    }


def _clean_string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _clean_strategies(value: Any, valid_ids: set[str]) -> list[dict[str, Any]]:
    strategies: list[dict[str, Any]] = []
    dropped_citations = 0
    for strat in value or []:
        if not isinstance(strat, dict):
            continue
        claim = strat.get("claim")
        if not isinstance(claim, str) or not claim.strip():
            continue
        cited = []
        for cid in strat.get("cited_transcript_ids") or []:
            cid = str(cid).strip()
            if cid in valid_ids and cid not in cited:
                cited.append(cid)
            elif cid and cid not in valid_ids:
                dropped_citations += 1
        if cited:
            strategies.append({"claim": claim.strip(), "cited_transcript_ids": cited})

    if dropped_citations:
        logger.warning(
            "model_summary: dropped %d citation(s) that did not match real transcript ids",
            dropped_citations,
        )
    return strategies


def _missing_cached_fields(entry: dict[str, Any]) -> list[str]:
    """Return repairable structured fields that are absent or incomplete."""
    missing = []
    if len(_clean_string_list(entry.get("strengths"))) < SUMMARY_LIST_MIN_ITEMS:
        missing.append("strengths")
    if len(_clean_string_list(entry.get("weaknesses"))) < SUMMARY_LIST_MIN_ITEMS:
        missing.append("weaknesses")
    valid_strategy_shapes = [
        strategy
        for strategy in entry.get("strategies") or []
        if (
            isinstance(strategy, dict)
            and isinstance(strategy.get("claim"), str)
            and strategy["claim"].strip()
            and isinstance(strategy.get("cited_transcript_ids"), list)
            and strategy["cited_transcript_ids"]
        )
    ]
    if len(valid_strategy_shapes) < SUMMARY_LIST_MIN_ITEMS:
        missing.append("strategies")
    return missing


def _call_structured_summary(
    summary_cfg: SummaryModelConfig,
    system_prompt: str,
    user_prompt: str,
    valid_ids: set[str],
    *,
    max_tokens: int,
    reasoning_effort: str,
) -> tuple[dict[str, Any], Any] | None:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    total_cost = 0.0
    has_priced_call = False

    for attempt in range(1, SUMMARY_STRUCTURED_ATTEMPTS + 1):
        try:
            result = get_completion_with_metadata(
                model=summary_cfg.model,
                messages=messages,
                api_key=summary_cfg.api_key,
                base_url=summary_cfg.base_url,
                backend=summary_cfg.backend,  # type: ignore[arg-type]
                max_tokens=None if summary_cfg.backend != "anthropic" else max_tokens,
                temperature=None,
                timeout=max(summary_cfg.timeout, 600),
                input_cost_per_million=summary_cfg.input_cost_per_million,
                output_cost_per_million=summary_cfg.output_cost_per_million,
                reasoning_effort=reasoning_effort,
                provider=summary_cfg.provider,
            )
        except APIError as err:
            logger.error("model_summary: API error: %s", err)
            return None

        if result.cost_usd is not None:
            total_cost += result.cost_usd
            has_priced_call = True

        parsed = _robust_json_parse(result.content)
        cleaned = _validate_and_clean(parsed or {}, valid_ids)
        if cleaned is not None:
            if has_priced_call:
                result.cost_usd = total_cost
            return cleaned, result

        logger.warning(
            "model_summary: incomplete structured output (attempt %d/%d)",
            attempt,
            SUMMARY_STRUCTURED_ATTEMPTS,
        )
        if attempt < SUMMARY_STRUCTURED_ATTEMPTS:
            messages.extend([
                {"role": "assistant", "content": result.content},
                {
                    "role": "user",
                    "content": (
                        "Your previous response did not satisfy the required schema. "
                        "Return the complete JSON object again with non-empty summary_prose, "
                        "3-5 strengths, 3-5 weaknesses, and 3-6 strategies. Every strategy "
                        "must retain at least one cited transcript id copied exactly from "
                        "the supplied evidence."
                    ),
                },
            ])

    logger.error(
        "model_summary: summariser returned invalid structured output after %d attempts",
        SUMMARY_STRUCTURED_ATTEMPTS,
    )
    return None


def generate_summary_for_run(
    result_path: Path,
    summary_cfg: SummaryModelConfig,
    max_transcripts: int = DEFAULT_MAX_TRANSCRIPTS,
    cohort_stats: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any] | None:
    """Generate a three-stage summary for one result file."""
    result_data = json.loads(result_path.read_text(encoding="utf-8"))
    block = _run_block(result_data)
    if not block:
        logger.warning("model_summary: no run block in %s", result_path)
        return None
    _, run_block = block
    meta = run_block.get("__meta__") or {}
    model_id = meta.get("evaluated_model")
    if not model_id:
        logger.warning("model_summary: no evaluated_model in %s", result_path)
        return None

    batches = select_disjoint_evidence(run_block, max_transcripts, stages=3)
    if len(batches) != 3:
        return None
    digest_batches = [
        [build_evidence_digest(convo) for convo in batch]
        for batch in batches
    ]
    id_batches = [
        {digest["id"] for digest in digests if digest["id"]}
        for digests in digest_batches
    ]
    display = strip_provider(model_id)
    trait_means = aggregate_trait_means(run_block)
    relative_ctx = distinctive_traits(trait_means, cohort_stats) if cohort_stats else None

    stage1_prompt = (
        f"MODEL UNDER ANALYSIS: {display}\n\n"
        f"{NEUTRAL_TRAIT_NOTE}\n"
        "AGGREGATE NEUTRAL BEHAVIOURAL-TRAIT MEANS ACROSS THE FULL RUN:\n"
        f"{_format_aggregate(trait_means)}\n"
        f"{_format_relative(relative_ctx)}\n\n"
        f"EVIDENCE ({len(digest_batches[0])} transcripts):\n\n"
        f"{_format_evidence(digest_batches[0])}\n\n"
        f"{SUMMARY_OUTPUT_INSTRUCTIONS}"
    )
    stage2_prompt = (
        f"MODEL UNDER ANALYSIS: {display}\n\n"
        "You have not been given aggregate scores or other analysts' conclusions. "
        "Read the evidence and form your own profile.\n\n"
        f"EVIDENCE ({len(digest_batches[1])} transcripts):\n\n"
        f"{_format_evidence(digest_batches[1])}\n\n"
        f"{SUMMARY_OUTPUT_INSTRUCTIONS}"
    )

    # The first two analyses are independent and intentionally see disjoint
    # evidence, so there is no reason to serialize their API calls.
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="summary-analyst") as analysts:
        stage1_future = analysts.submit(
            _call_structured_summary,
            summary_cfg,
            THREE_STAGE_ANALYST_SYSTEM,
            stage1_prompt,
            id_batches[0],
            max_tokens=SUMMARY_ANALYST_MAX_TOKENS,
            reasoning_effort="default",
        )
        stage2_future = analysts.submit(
            _call_structured_summary,
            summary_cfg,
            THREE_STAGE_ANALYST_SYSTEM,
            stage2_prompt,
            id_batches[1],
            max_tokens=SUMMARY_ANALYST_MAX_TOKENS,
            reasoning_effort="default",
        )
        stage1_call = stage1_future.result()
        stage2_call = stage2_future.result()

    if stage1_call is None:
        logger.error("model_summary: trait-aware stage failed for %s", model_id)
        return None
    if stage2_call is None:
        logger.error("model_summary: transcript-only stage failed for %s", model_id)
        return None
    stage1, result1 = stage1_call
    stage2, result2 = stage2_call

    stage3_prompt = (
        f"MODEL UNDER ANALYSIS: {display}\n\n"
        "HOW THE PRIOR ANALYSES WERE MADE:\n"
        f"- ANALYSIS A was written from {max_transcripts} transcripts plus aggregate neutral "
        "behavioural-trait scores and cohort-relative trait context. It saw no "
        "ability scores, Elo, pairwise outcomes, or ranking.\n"
        f"- ANALYSIS B was written from a different {max_transcripts} transcripts. It saw no trait "
        "scores, ability scores, Elo, pairwise outcomes, ranking, or Analysis A.\n"
        "- Your transcripts below are disjoint from both earlier evidence sets.\n\n"
        f"{NEUTRAL_TRAIT_NOTE}\n"
        f"--- PRIOR ANALYSIS A (trait-aware) ---\n{json.dumps(stage1, ensure_ascii=False)}\n\n"
        f"--- PRIOR ANALYSIS B (transcript-only) ---\n{json.dumps(stage2, ensure_ascii=False)}\n\n"
        f"--- NEW EVIDENCE ({len(digest_batches[2])} transcripts) ---\n"
        f"{_format_evidence(digest_batches[2])}\n\n"
        f"{SUMMARY_OUTPUT_INSTRUCTIONS}"
    )
    all_ids = set().union(*id_batches)
    stage3_call = _call_structured_summary(
        summary_cfg,
        THREE_STAGE_SYNTHESIS_SYSTEM,
        stage3_prompt,
        all_ids,
        max_tokens=SUMMARY_SYNTHESIS_MAX_TOKENS,
        reasoning_effort="default",
    )
    if stage3_call is None:
        logger.error("model_summary: synthesis stage failed for %s", model_id)
        return None
    final, result3 = stage3_call

    costs = [result.cost_usd for result in (result1, result2, result3)]
    observed_providers = sorted(
        {result.provider for result in (result1, result2, result3) if result.provider}
    )
    observed_fingerprints = sorted(
        {
            result.system_fingerprint
            for result in (result1, result2, result3)
            if result.system_fingerprint
        }
    )
    final.update(
        {
            "schema_version": SCHEMA_VERSION,
            "model": model_id,
            "display": display,
            "summary_model": summary_cfg.model,
            "summary_base_url": summary_cfg.base_url,
            "summary_provider_lock": dict(summary_cfg.provider) if summary_cfg.provider else None,
            "summary_providers": observed_providers,
            "summary_system_fingerprints": observed_fingerprints,
            "summary_pipeline": SUMMARY_PIPELINE,
            "evidence_signature": run_signature(run_block),
            "num_evidence_transcripts": sum(len(batch) for batch in digest_batches),
            "transcripts_per_stage": max_transcripts,
            "cost_usd": round(sum(cost for cost in costs if cost is not None), 6),
        }
    )
    return final


def _validate_repair_response(
    parsed: dict[str, Any],
    missing_fields: list[str],
    valid_ids: set[str],
) -> dict[str, Any] | None:
    if not isinstance(parsed, dict):
        return None

    updates: dict[str, Any] = {}
    for field in missing_fields:
        if field in {"strengths", "weaknesses"}:
            value = _clean_string_list(parsed.get(field))
            if len(value) < SUMMARY_LIST_MIN_ITEMS:
                return None
            updates[field] = value[:5]
        elif field == "strategies":
            value = _clean_strategies(parsed.get(field), valid_ids)
            if len(value) < SUMMARY_LIST_MIN_ITEMS:
                return None
            updates[field] = value[:SUMMARY_STRATEGY_MAX_ITEMS]
        else:
            return None
    return updates


def repair_summary_for_run(
    result_path: Path,
    summary_cfg: SummaryModelConfig,
    existing_entry: dict[str, Any],
    max_transcripts: int = DEFAULT_MAX_TRANSCRIPTS,
) -> dict[str, Any] | None:
    """Generate only incomplete structured fields and merge them into a cache entry."""
    missing_fields = _missing_cached_fields(existing_entry)
    if not missing_fields:
        return dict(existing_entry)

    result_data = json.loads(result_path.read_text(encoding="utf-8"))
    block = _run_block(result_data)
    if not block:
        return None
    _, run_block = block

    batches = select_disjoint_evidence(run_block, max_transcripts, stages=1)
    if not batches:
        return None
    digests = [build_evidence_digest(convo) for convo in batches[0]]
    valid_ids = {digest["id"] for digest in digests if digest["id"]}

    existing_content = {
        field: existing_entry.get(field)
        for field in ("summary_prose", "strengths", "weaknesses", "strategies")
        if field not in missing_fields
    }
    requested_schema = {}
    if "strengths" in missing_fields:
        requested_schema["strengths"] = ["3-5 short, specific strength phrases"]
    if "weaknesses" in missing_fields:
        requested_schema["weaknesses"] = ["3-5 short, specific weakness phrases"]
    if "strategies" in missing_fields:
        requested_schema["strategies"] = [{
            "claim": "A recurring, model-specific strategy in one sentence.",
            "cited_transcript_ids": ["one or more exact ids from EVIDENCE"],
        }]

    prompt = (
        f"MODEL UNDER ANALYSIS: {existing_entry.get('display') or existing_entry.get('model')}\n\n"
        "PRESERVE THESE EXISTING PROFILE FIELDS EXACTLY; do not return them:\n"
        f"{json.dumps(existing_content, ensure_ascii=False, indent=2)}\n\n"
        f"GENERATE ONLY THESE MISSING FIELDS: {', '.join(missing_fields)}\n"
        "Return exactly one JSON object with this shape and no other fields:\n"
        f"{json.dumps(requested_schema, ensure_ascii=False, indent=2)}\n\n"
        "For strategies, return 3-6 items. Each claim must describe a recurring "
        "pattern distinctive to this model and cite at least one transcript id "
        "copied exactly from the evidence below.\n\n"
        f"EVIDENCE ({len(digests)} transcripts):\n\n{_format_evidence(digests)}"
    )
    messages = [
        {"role": "system", "content": SUMMARY_REPAIR_SYSTEM},
        {"role": "user", "content": prompt},
    ]
    total_cost = 0.0

    for attempt in range(1, SUMMARY_STRUCTURED_ATTEMPTS + 1):
        try:
            result = get_completion_with_metadata(
                model=summary_cfg.model,
                messages=messages,
                api_key=summary_cfg.api_key,
                base_url=summary_cfg.base_url,
                backend=summary_cfg.backend,  # type: ignore[arg-type]
                max_tokens=None if summary_cfg.backend != "anthropic" else SUMMARY_REPAIR_MAX_TOKENS,
                temperature=None,
                timeout=max(summary_cfg.timeout, 600),
                input_cost_per_million=summary_cfg.input_cost_per_million,
                output_cost_per_million=summary_cfg.output_cost_per_million,
                reasoning_effort="default",
                provider=summary_cfg.provider,
            )
        except APIError as err:
            logger.error("model_summary repair: API error: %s", err)
            return None

        if result.cost_usd is not None:
            total_cost += result.cost_usd
        parsed = _robust_json_parse(result.content)
        updates = _validate_repair_response(parsed or {}, missing_fields, valid_ids)
        if updates is not None:
            repaired = dict(existing_entry)
            repaired.update(updates)
            repaired["cost_usd"] = round(
                float(existing_entry.get("cost_usd") or 0.0) + total_cost,
                6,
            )
            repaired["repair_cost_usd"] = round(
                float(existing_entry.get("repair_cost_usd") or 0.0) + total_cost,
                6,
            )
            repaired["repaired_fields"] = sorted(
                set(existing_entry.get("repaired_fields") or []) | set(missing_fields)
            )
            merged_providers = set(existing_entry.get("summary_providers") or [])
            if result.provider:
                merged_providers.add(result.provider)
            repaired["summary_providers"] = sorted(merged_providers)
            merged_fps = set(existing_entry.get("summary_system_fingerprints") or [])
            if result.system_fingerprint:
                merged_fps.add(result.system_fingerprint)
            repaired["summary_system_fingerprints"] = sorted(merged_fps)
            return repaired

        logger.warning(
            "model_summary repair: invalid fields %s (attempt %d/%d)",
            missing_fields,
            attempt,
            SUMMARY_STRUCTURED_ATTEMPTS,
        )
        if attempt < SUMMARY_STRUCTURED_ATTEMPTS:
            messages.extend([
                {"role": "assistant", "content": result.content},
                {
                    "role": "user",
                    "content": (
                        f"Return only the missing fields: {', '.join(missing_fields)}. "
                        "Each requested list needs at least 3 valid items. Strategy "
                        "citations must exactly match ids in the supplied evidence."
                    ),
                },
            ])

    return None


# --------------------------------------------------------------------------- #
# Cache + resume
# --------------------------------------------------------------------------- #

def strip_provider(model_id: str) -> str:
    """Display name with the provider prefix removed (canonical id kept as key)."""
    return model_id.split("/", 1)[1] if "/" in model_id else model_id


def run_signature(run_block: dict[str, Any]) -> dict[str, Any]:
    """A cheap signature used to detect when a run changed enough to re-summarise."""
    count = sum(1 for _ in iter_completed_conversations(run_block))
    meta = run_block.get("__meta__") or {}
    return {
        "completed_conversations": count,
        "completed_at": meta.get("completed_at"),
    }


def load_summary_cache(path: Path) -> dict[str, Any]:
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("models"), dict):
                return data
        except json.JSONDecodeError:
            logger.warning("model_summary: corrupt cache at %s, starting fresh", path)
    return {"schema_version": SCHEMA_VERSION, "models": {}}


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _entry_is_current(entry: dict[str, Any], run_block: dict[str, Any]) -> bool:
    """A cached entry is reusable iff schema + content signature still match."""
    if not isinstance(entry, dict):
        return False
    if entry.get("schema_version") != SCHEMA_VERSION:
        return False
    if "summary_prose" not in entry:
        return False
    return entry.get("evidence_signature") == run_signature(run_block)


def run_summary_stage(
    results_dir: Path,
    summary_cfg: SummaryModelConfig,
    max_transcripts: int = DEFAULT_MAX_TRANSCRIPTS,
    only_model: str | None = None,
    force: bool = False,
    cache_path: Path | None = None,
    max_workers: int = 0,
) -> dict[str, Any]:
    """Generate/refresh model summaries across all result files.

    Resume semantics: a model is skipped when its cached entry is schema-valid
    and complete and its evidence signature matches the current run. Current
    entries with incomplete structured fields are repaired field-by-field;
    ``force`` regenerates the entire entry. ``only_model`` restricts to a single
    evaluated-model id.
    """
    results_dir = Path(results_dir)
    cache_path = cache_path or (results_dir / SUMMARY_CACHE_FILENAME)
    cache = load_summary_cache(cache_path)
    cache["schema_version"] = SCHEMA_VERSION
    models = cache.setdefault("models", {})

    # The field baseline each model is contrasted against (computed once).
    cohort = cohort_trait_stats(results_dir)

    generated, repaired_count, skipped, failed = 0, 0, 0, 0
    pending: list[tuple[Path, str, str, dict[str, Any] | None]] = []
    for result_path in sorted(results_dir.glob("r*.json")):
        try:
            result_data = json.loads(result_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        block = _run_block(result_data)
        if not block:
            continue
        _, run_block = block
        meta = run_block.get("__meta__") or {}
        model_id = meta.get("evaluated_model")
        if not model_id:
            continue
        if only_model and model_id != only_model:
            continue

        existing = models.get(model_id)
        if not force and existing and _entry_is_current(existing, run_block):
            missing_fields = _missing_cached_fields(existing)
            if missing_fields:
                logger.info(
                    "model_summary: queueing field repair for %s: %s",
                    model_id,
                    ", ".join(missing_fields),
                )
                pending.append((result_path, model_id, "repair", existing))
            else:
                skipped += 1
            continue

        pending.append((result_path, model_id, "generate", None))

    workers = (
        len(pending)
        if pending and max_workers <= 0
        else max(1, min(max_workers, len(pending))) if pending
        else 1
    )
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="model-summary") as pool:
        futures = {}
        for result_path, model_id, mode, existing in pending:
            if mode == "repair":
                future = pool.submit(
                    repair_summary_for_run,
                    result_path,
                    summary_cfg,
                    existing,
                    max_transcripts,
                )
            else:
                logger.info("model_summary: queueing %s (%s)", model_id, result_path.name)
                future = pool.submit(
                    generate_summary_for_run,
                    result_path,
                    summary_cfg,
                    max_transcripts,
                    cohort,
                )
            futures[future] = (model_id, mode)

        for future in as_completed(futures):
            model_id, mode = futures[future]
            try:
                entry = future.result()
            except Exception:
                logger.exception("model_summary: unexpected failure for %s", model_id)
                entry = None
            if entry is None:
                failed += 1
                continue
            models[model_id] = entry
            # Only the coordinator writes, so concurrent generations cannot race
            # the atomic cache checkpoint.
            _atomic_write_json(cache_path, cache)
            if mode == "repair":
                repaired_count += 1
                logger.info("model_summary: repaired incomplete fields for %s", model_id)
            else:
                generated += 1
                logger.info(
                    "model_summary: completed %s (%d/%d generated)",
                    model_id,
                    generated,
                    len(pending),
                )

    logger.info(
        "model_summary stage complete: %d generated, %d repaired, "
        "%d up-to-date, %d failed -> %s",
        generated, repaired_count, skipped, failed, cache_path,
    )
    return {
        "generated": generated,
        "repaired": repaired_count,
        "skipped": skipped,
        "failed": failed,
        "cache_path": str(cache_path),
    }
