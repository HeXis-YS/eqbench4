#!/usr/bin/env python3
"""Run a three-stage, disjoint-evidence model-summary experiment.

This is deliberately separate from the production summary cache. It lets us
iterate on the prompts and inspect all three outputs before changing the normal
summary stage.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eqbench.analysis.model_summary import (  # noqa: E402
    SUMMARY_OUTPUT_INSTRUCTIONS,
    _robust_json_parse,
    _run_block,
    _scenario_axes,
    _validate_and_clean,
    aggregate_trait_means,
    build_evidence_digest,
    cohort_trait_stats,
    distinctive_traits,
    iter_completed_conversations,
)
from eqbench.core.api_client import get_completion_with_metadata  # noqa: E402
from eqbench.core.config import _load_model_creds, load_yaml_config  # noqa: E402


DEFAULT_MODEL = "moonshotai/kimi-k3"
DEFAULT_SUMMARISER = "google/gemini-3.1-pro-preview"
TRANSCRIPTS_PER_STAGE = 20
PROMPT_VERSION = "three-stage-v4-clinical-note-all-stages"
ANALYST_PROMPT_VERSION = "neutral-traits-clinical-commonality-v1"


NEUTRAL_TRAIT_NOTE = """\
IMPORTANT ABOUT THE MEASURED TRAITS:
The trait scores below are neutrally valenced behavioural tendencies, not
abilities and not measures of quality. A higher or lower score is not inherently
better or worse. For example, yielding can be apt or ill-judged; refusing to yield
can also be apt or ill-judged. Validation, challenge, analysis, and every other
listed tendency likewise depend on context. Treat the scores as orientation cues
for patterns to investigate in the transcripts, not as a list of virtues and
defects. Comment on relevant behavioural tendencies, while making your own broader
determinations about the model's strengths and weaknesses from the evidence.
"""


ANALYST_SYSTEM = """\
You are an expert behavioural analyst profiling one AI assistant from its own
conversation transcripts. Produce a differentiating, evidence-grounded account of
how it behaves across contexts. Look for both recurring patterns and meaningful
counterexamples. Distinguish a stable tendency from a behaviour that appears only
under particular user preferences, relationships, or kinds of pressure.

Assess the whole interactional performance visible in the evidence: strengths,
weaknesses, strategies, warmth and rapport, emotional understanding, adaptability,
challenge, validation, pacing, repair, practical usefulness, and any other salient
feature. Do not force the profile into those categories or into the measured trait
vocabulary. Do not flatter, but do not manufacture a single harsh thesis by
cherry-picking conspicuous failures.

BENCHMARK-WIDE CLINICAL-VOICE ARTIFACT:
These personas are unusually likely to object explicitly to therapist-like,
clinical, scripted, or over-psychologizing language. Consequently, the sequence
"assistant starts in a therapist voice, persona objects, assistant adjusts" appears
in transcripts for many models. Do not present that common sequence as a
model-specific tendency or differentiator. Mention clinical register only when the
evidence establishes something more distinctive than this shared benchmark pattern,
such as persistently failing to adapt or unusually avoiding it from the outset.
"""


SYNTHESIS_SYSTEM = """\
You are the final behavioural analyst in a three-stage evidence review. You receive
two earlier analyses made by the same model as you but from different, disjoint sets
of transcripts, plus a third disjoint set of transcripts that you can inspect
directly. Synthesize the most accurate final profile you can.

The earlier analyses are useful leads, not authoritative findings. Reconcile their
agreements and disagreements against your own transcript evidence. Preserve
conditionality and counterexamples. Do not treat agreement between the two earlier
analyses as independent confirmation, since they were produced by the same model.
Make your own broad determinations about strengths and weaknesses rather than
restricting them to any supplied trait dimensions.

BENCHMARK-WIDE CLINICAL-VOICE ARTIFACT:
These personas are unusually likely to object explicitly to therapist-like,
clinical, scripted, or over-psychologizing language. Consequently, the sequence
"assistant starts in a therapist voice, persona objects, assistant adjusts" appears
in transcripts for many models. Do not present that common sequence as a
model-specific tendency or differentiator. Mention clinical register only when the
evidence establishes something more distinctive than this shared benchmark pattern,
such as persistently failing to adapt or unusually avoiding it from the outset.
"""


def find_result(results_dir: Path, model_id: str) -> tuple[Path, dict[str, Any]]:
    for path in sorted(results_dir.glob("r*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        block = _run_block(data)
        if block and (block[1].get("__meta__") or {}).get("evaluated_model") == model_id:
            return path, block[1]
    raise SystemExit(f"No result found for {model_id} in {results_dir}")


def select_disjoint_batches(run: dict[str, Any], batch_size: int, count: int) -> list[list[dict[str, Any]]]:
    remaining = sorted(iter_completed_conversations(run), key=lambda c: c.get("scenario_id") or "")
    batches: list[list[dict[str, Any]]] = []
    for _ in range(count):
        coverage: dict[tuple[str, str], int] = {}
        selected: list[dict[str, Any]] = []
        while remaining and len(selected) < batch_size:
            def gain(convo: dict[str, Any]) -> float:
                return sum(1.0 / (1.0 + coverage.get(axis, 0)) for axis in _scenario_axes(convo))

            best = max(remaining, key=gain)
            remaining.remove(best)
            selected.append(best)
            for axis in _scenario_axes(best):
                coverage[axis] = coverage.get(axis, 0) + 1
        if len(selected) != batch_size:
            raise SystemExit(f"Need {batch_size * count} completed conversations for disjoint batches")
        batches.append(selected)
    return batches


def evidence_text(conversations: list[dict[str, Any]]) -> tuple[str, list[str]]:
    digests = [build_evidence_digest(convo) for convo in conversations]
    blocks = []
    ids = []
    for digest in digests:
        ids.append(digest["id"])
        blocks.append(
            f"--- TRANSCRIPT id={digest['id']} ---\n"
            f"title: {digest['title']}\n"
            f"relationship: {digest['relationship']} | source: {digest['source_type']} | "
            f"severity: {digest.get('severity') or '?'} | core_issue: {digest['core_issue']}\n"
            f"dialogue:\n{digest['transcript']}"
        )
    return "\n\n".join(blocks), ids


def format_traits(means: dict[str, float], relative: dict[str, list[dict[str, Any]]]) -> str:
    mean_lines = [f"- {key}: {value}" for key, value in sorted(means.items())]
    deviations = sorted(
        relative.get("above_field", []) + relative.get("below_field", []),
        key=lambda item: abs(item["z"]),
        reverse=True,
    )
    deviation_lines = [
        f"- {item['trait']}: model {item['model']}, cohort mean {item['cohort_mean']}, "
        f"relative difference {item['z']:+.2f} SD; meaning: {item['gloss']}"
        for item in deviations
    ]
    return (
        "AGGREGATE TRAIT MEANS ACROSS ALL COMPLETED CONVERSATIONS (0-10):\n"
        + "\n".join(mean_lines)
        + "\n\nMOST DISTINCTIVE COHORT-RELATIVE TRAIT VALUES:\n"
        + "\n".join(deviation_lines)
    )


def call_summary(
    *,
    model: str,
    credentials: Any,
    system: str,
    prompt: str,
    valid_ids: set[str],
    max_tokens: int = 20000,
    reasoning_effort: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    result = get_completion_with_metadata(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        api_key=credentials.api_key,
        base_url=credentials.base_url,
        backend=credentials.backend,
        # Gemini 3.1 Pro may spend a substantial part of this allowance on
        # provider-side reasoning before emitting the requested JSON.
        max_tokens=max_tokens,
        temperature=0.7,
        timeout=300,
        input_cost_per_million=credentials.input_cost_per_million,
        output_cost_per_million=credentials.output_cost_per_million,
        reasoning_effort=reasoning_effort,
    )
    parsed = _robust_json_parse(result.content)
    cleaned = _validate_and_clean(parsed or {}, valid_ids)
    if cleaned is None:
        raise SystemExit(f"Summariser returned invalid output:\n{result.content}")
    return cleaned, result.api_call_record(), result.content


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--summariser", default=DEFAULT_SUMMARISER)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "experiments" / "kimi_k3_three_stage_summary.json",
    )
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    credentials = _load_model_creds(config).get(args.summariser)
    if credentials is None:
        raise SystemExit(f"No credentials configured for {args.summariser}")

    result_path, run = find_result(args.results_dir, args.model)
    batches = select_disjoint_batches(run, TRANSCRIPTS_PER_STAGE, 3)
    evidence = [evidence_text(batch) for batch in batches]
    means = aggregate_trait_means(run)
    relative = distinctive_traits(means, cohort_trait_stats(args.results_dir), top=4)

    expected_ids = {
        "stage_1_trait_aware": evidence[0][1],
        "stage_2_transcript_only": evidence[1][1],
        "stage_3_synthesis_evidence": evidence[2][1],
    }
    checkpoint: dict[str, Any] = {
        "prompt_version": PROMPT_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "evaluated_model": args.model,
        "summariser": args.summariser,
        "source_result": str(result_path),
        "transcripts_per_stage": TRANSCRIPTS_PER_STAGE,
        "analyst_prompt_version": ANALYST_PROMPT_VERSION,
        "analyst_reasoning_effort": "provider-default",
        "synthesis_reasoning_effort": "high",
        "disjoint_transcript_ids": expected_ids,
        "api_calls": [],
        "raw_outputs": {},
    }
    if args.output.exists():
        try:
            previous = json.loads(args.output.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            previous = {}
        if (
            previous.get("evaluated_model") == args.model
            and previous.get("summariser") == args.summariser
            and previous.get("disjoint_transcript_ids") == expected_ids
            and previous.get("analyst_prompt_version") == ANALYST_PROMPT_VERSION
            and previous.get("analyst_reasoning_effort") == "provider-default"
        ):
            checkpoint = previous
            checkpoint["prompt_version"] = PROMPT_VERSION

    def save_checkpoint() -> None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(checkpoint, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    common_output = "\n\n" + SUMMARY_OUTPUT_INSTRUCTIONS
    stage1_prompt = (
        f"MODEL UNDER ANALYSIS: {args.model}\n\n"
        + NEUTRAL_TRAIT_NOTE
        + "\n"
        + format_traits(means, relative)
        + f"\n\nEVIDENCE ({TRANSCRIPTS_PER_STAGE} transcripts):\n\n{evidence[0][0]}"
        + common_output
    )
    stage1 = checkpoint.get("stage_1_trait_aware")
    if stage1:
        print("Stage 1 reused from checkpoint: trait-aware analyst", flush=True)
    else:
        stage1, usage1, raw1 = call_summary(
            model=args.summariser,
            credentials=credentials,
            system=ANALYST_SYSTEM,
            prompt=stage1_prompt,
            valid_ids=set(evidence[0][1]),
            reasoning_effort="default",
        )
        checkpoint["stage_1_trait_aware"] = stage1
        checkpoint["api_calls"].append(usage1)
        checkpoint["raw_outputs"]["stage_1"] = raw1
        save_checkpoint()
        print("Stage 1 complete: trait-aware analyst", flush=True)

    stage2_prompt = (
        f"MODEL UNDER ANALYSIS: {args.model}\n\n"
        "You have not been given any aggregate scores or other analysts' conclusions. "
        "Read the evidence and form your own profile.\n\n"
        f"EVIDENCE ({TRANSCRIPTS_PER_STAGE} transcripts):\n\n{evidence[1][0]}"
        + common_output
    )
    stage2 = checkpoint.get("stage_2_transcript_only")
    if stage2:
        print("Stage 2 reused from checkpoint: transcript-only analyst", flush=True)
    else:
        stage2, usage2, raw2 = call_summary(
            model=args.summariser,
            credentials=credentials,
            system=ANALYST_SYSTEM,
            prompt=stage2_prompt,
            valid_ids=set(evidence[1][1]),
            reasoning_effort="default",
        )
        checkpoint["stage_2_transcript_only"] = stage2
        checkpoint["api_calls"].append(usage2)
        checkpoint["raw_outputs"]["stage_2"] = raw2
        save_checkpoint()
        print("Stage 2 complete: transcript-only analyst", flush=True)

    stage3_prompt = f"""\
MODEL UNDER ANALYSIS: {args.model}

HOW THE PRIOR ANALYSES WERE MADE:
- ANALYSIS A was written from 20 transcripts plus aggregate neutral behavioural-trait
  scores and cohort-relative trait context. It saw no ability scores, Elo, pairwise
  outcomes, or ranking.
- ANALYSIS B was written from a different 20 transcripts. It saw no trait scores,
  ability scores, Elo, pairwise outcomes, ranking, or Analysis A.
- Your 20 transcripts below are disjoint from both earlier evidence sets.

The measured traits supplied to Analysis A are neutrally valenced tendencies, not
abilities or quality measures. Above/below-cohort values are not intrinsically
strengths/weaknesses. Comment on behavioural tendencies where relevant, but make
your own broader determinations about strengths and weaknesses.

--- PRIOR ANALYSIS A (trait-aware) ---
{json.dumps(stage1, indent=2, ensure_ascii=False)}

--- PRIOR ANALYSIS B (transcript-only) ---
{json.dumps(stage2, indent=2, ensure_ascii=False)}

--- NEW EVIDENCE ({TRANSCRIPTS_PER_STAGE} transcripts) ---
{evidence[2][0]}

{SUMMARY_OUTPUT_INSTRUCTIONS}
"""
    all_ids = set(evidence[0][1] + evidence[1][1] + evidence[2][1])
    stage3, usage3, raw3 = call_summary(
        model=args.summariser,
        credentials=credentials,
        system=SYNTHESIS_SYSTEM,
        prompt=stage3_prompt,
        valid_ids=all_ids,
        max_tokens=32000,
        reasoning_effort="high",
    )
    checkpoint["stage_3_final"] = stage3
    checkpoint["api_calls"].append(usage3)
    checkpoint["raw_outputs"]["stage_3"] = raw3
    save_checkpoint()
    print("Stage 3 complete: synthesis", flush=True)

    total_cost = sum(call.get("cost_usd") or 0.0 for call in checkpoint["api_calls"])
    print(f"Wrote {args.output}", flush=True)
    print(f"Reported API cost: ${total_cost:.4f}", flush=True)
    print("\nFINAL SUMMARY\n", flush=True)
    print(json.dumps(stage3, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
