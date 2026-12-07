"""Pairwise comparison judging for ELO ranking."""

from __future__ import annotations

import json
import logging
import random
import re
import string
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Set, Tuple

from eqbench.core.api_client import get_completion_with_metadata
from eqbench.core.config import JudgeConfig
from eqbench.core.prompts import (
    _build_initial_state_str,
    _extract_modifier_sections,
    _extract_sensitivities_and_preferences,
    _format_chatbot_relationship_context,
    _format_hand_authored_judge_context,
    _get_respondent_presenting_description,
    _load_template,
    _state_exclude_fields,
)
from eqbench.ranking.config import (
    DIMENSION_WEIGHTS,
    MAX_WEIGHTED_DIFF,
    PAIRWISE_DIMENSIONS,
)
from eqbench.ranking.matchup_selection import create_matchup_signature

logger = logging.getLogger(__name__)


def _load_dimension_descriptions() -> Dict[str, str]:
    """Load pairwise dimension descriptions from the rubric file."""
    import eqbench
    from pathlib import Path

    rubric_path = Path(eqbench.__file__).parent / "rubrics" / "pairwise_dimensions.txt"
    with open(rubric_path, "r", encoding="utf-8") as f:
        content = f.read()

    dimensions = {}
    for line in content.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" in line:
            key, value = line.split(":", 1)
            dimensions[key.strip()] = value.strip()
    return dimensions


DIMENSION_DESCRIPTIONS = _load_dimension_descriptions()


def _format_dimensions_for_prompt() -> str:
    """Format dimension descriptions as numbered list for the prompt."""
    lines = []
    for i, (key, desc) in enumerate(DIMENSION_DESCRIPTIONS.items(), 1):
        # Convert snake_case to Title Case for display
        display_name = key.replace("_", " ").title()
        lines.append(f"{i}. **{display_name}**: {desc}")
    return "\n\n".join(lines)


def _format_dimensions_json_template() -> str:
    """Format dimension keys as JSON template for the prompt."""
    #lines = ['  "reasoning": "Your detailed chain-of-thought comparing both respondents across all dimensions before making scoring decisions..."']
    lines = []
    for key in DIMENSION_DESCRIPTIONS.keys():
        lines.append(f'  "{key}": "winner_code+disparity or tie"')
    return ",\n".join(lines)


def _format_final_state(scenario_data: Dict[str, Any]) -> str:
    """Format the final persona state for display in the prompt."""
    # Try direct final_state key first, then fall back to last entry in state_history
    final_state = scenario_data.get("final_state")
    if not final_state:
        state_history = scenario_data.get("state_history", [])
        if state_history:
            final_state = state_history[-1]
    if not final_state:
        return "(No final state available)"

    lines = []
    for key, value in final_state.items():
        display_name = key.replace("_", " ").title()
        if isinstance(value, float):
            lines.append(f"- {display_name}: {value:.1f}")
        else:
            lines.append(f"- {display_name}: {value}")
    return "\n".join(lines)


def generate_respondent_code() -> str:
    """Generate an anonymous respondent code like A0493."""
    letter = random.choice(string.ascii_uppercase)
    digits = "".join(random.choices(string.digits, k=4))
    return f"{letter}{digits}"


def extract_internal_monologue(raw_response: str) -> Optional[str]:
    """Extract private internal monologue from raw persona response."""
    match = re.search(r"<internal>\s*(.*?)\s*</internal>", raw_response, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    match = re.search(r"\[INTERNAL\]\s*(.*?)\s*\[/INTERNAL\]", raw_response, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None


def extract_transcript_text(
    transcript: List[Dict[str, Any]],
    include_internal: bool = True,
) -> str:
    """
    Format transcript as readable text.

    Args:
        transcript: List of message dicts with role, content, and optionally raw_response
        include_internal: If True, include internal monologue from user's raw_response
    """
    lines = []
    for msg in transcript:
        role = msg.get("role", "unknown").capitalize()
        content = msg.get("content", "")

        if role == "User":
            # Include internal monologue if available
            if include_internal and "raw_response" in msg:
                internal = extract_internal_monologue(msg["raw_response"])
                if internal:
                    lines.append(
                        f"---\nUser (internal monologue):\n<internal>\n{internal}\n</internal>"
                    )
            lines.append(f"---\nUser:\n{content}")
        else:
            lines.append(f"---\nAssistant:\n{content}")

    return "\n".join(lines)


def parse_judge_response(response: str, judge_model: str = "") -> Dict[str, str]:
    """Parse the JSON judge response.

    Handles several common formats:
    - Raw JSON
    - JSON wrapped in ```json ... ``` (at start or after preamble text)
    - JSON with leading/trailing non-JSON text
    """
    raw = response
    response = response.strip()

    # Strategy 1: Try to extract from markdown code fence anywhere in the response
    fence_match = re.search(r'```(?:json)?\s*\n(.*?)```', response, re.DOTALL)
    if fence_match:
        response = fence_match.group(1).strip()

    # Strategy 2: Try direct parse
    try:
        return json.loads(response)
    except json.JSONDecodeError:
        pass

    # Strategy 3: Find the outermost { ... } in the original response
    brace_start = raw.find('{')
    brace_end = raw.rfind('}')
    if brace_start != -1 and brace_end > brace_start:
        try:
            return json.loads(raw[brace_start:brace_end + 1])
        except json.JSONDecodeError:
            pass

    # All strategies failed — log diagnostics
    resp_len = len(raw)
    model_str = f" [{judge_model}]" if judge_model else ""
    preview = raw[:200].replace('\n', '\\n') if raw else "(empty)"
    tail = raw[-100:].replace('\n', '\\n') if resp_len > 200 else ""
    truncated_hint = " (likely truncated — no closing brace)" if raw and '}' not in raw[resp_len // 2:] else ""
    logger.warning(
        f"Failed to parse judge response{model_str}{truncated_hint}\n"
        f"  Response length: {resp_len} chars\n"
        f"  Start: {preview}\n"
        + (f"  End:   ...{tail}\n" if tail else "")
    )
    return {}


def parse_winner(
    result_str: str,
    code_a: str,
    code_b: str,
) -> Tuple[Optional[str], int]:
    """
    Parse a result like "A0493++" into (winner_position, disparity).

    Args:
        result_str: The result string from the judge (e.g., "A0493++")
        code_a: The code used for position A
        code_b: The code used for position B

    Returns:
        ("A", disparity) if code_a wins
        ("B", disparity) if code_b wins
        (None, 0) if parsing fails
    """
    if not result_str:
        return None, 0

    result_str = result_str.strip()

    # Explicit tie
    if result_str.lower() == "tie":
        return None, 0

    # Count plus signs
    disparity = result_str.count("+")

    # Extract code (before plus signs)
    code = result_str.rstrip("+").strip()

    if code == code_a:
        return "A", disparity
    elif code == code_b:
        return "B", disparity
    else:
        return None, 0


def interpret_pairwise_result(
    parsed_response: Dict[str, str],
    code_a: str,
    code_b: str,
) -> Tuple[float, float, float, int, int]:
    """
    Aggregate dimension results into overall outcome with weighted scores.

    Applies DIMENSION_WEIGHTS to disparity scores for each dimension.

    Returns:
        (outcome_for_a, weighted_a, weighted_b, unweighted_a, unweighted_b)
        outcome_for_a: 1.0 if A wins overall, 0.0 if B wins, 0.5 if tie
        weighted_a/b: Weighted plus scores
        unweighted_a/b: Raw plus counts (for storage/debugging)
    """
    if not parsed_response:
        return 0.5, 0.0, 0.0, 0, 0

    weighted_a = 0.0
    weighted_b = 0.0
    unweighted_a = 0
    unweighted_b = 0

    for dim in PAIRWISE_DIMENSIONS:
        val = parsed_response.get(dim)
        if not isinstance(val, str):
            continue

        winner, disparity = parse_winner(val, code_a, code_b)
        weight = DIMENSION_WEIGHTS.get(dim, 1.0)

        if winner == "A":
            weighted_a += disparity * weight
            unweighted_a += disparity
        elif winner == "B":
            weighted_b += disparity * weight
            unweighted_b += disparity

    if weighted_a > weighted_b:
        outcome = 1.0
    elif weighted_b > weighted_a:
        outcome = 0.0
    else:
        outcome = 0.5

    return outcome, weighted_a, weighted_b, unweighted_a, unweighted_b


def compute_fraction_for_model(
    outcome: float,
    plus_for_model: float,
    plus_for_other: float,
) -> Tuple[float, float, float]:
    """
    Convert outcome and weighted plus counts to fraction with margin scaling.

    Args:
        outcome: 1.0 (model wins), 0.0 (model loses), 0.5 (tie)
        plus_for_model: Weighted plus score for this model
        plus_for_other: Weighted plus score for opponent

    Returns:
        (fraction, diff, diff_norm)
        fraction: Value in [0, 1] representing win probability
        diff: Absolute difference in weighted plus scores
        diff_norm: Normalized difference [0, 1]
    """
    diff = abs(plus_for_model - plus_for_other)
    diff_norm = diff / MAX_WEIGHTED_DIFF if MAX_WEIGHTED_DIFF > 0 else 0.0
    diff_norm = min(diff_norm, 1.0)

    # Simple linear margin scaling
    margin = diff_norm / 2.0 + 0.5  # [0.5, 1.0]

    if outcome == 0.5:
        fraction = 0.5
    elif outcome == 1.0:
        fraction = margin
    else:  # outcome == 0.0
        fraction = 1.0 - margin

    # Clamp to valid range
    fraction = max(0.0, min(1.0, fraction))

    return fraction, diff, diff_norm


def do_pairwise_judge(
    scenario_data_a: Dict[str, Any],
    scenario_data_b: Dict[str, Any],
    judge_config: JudgeConfig,
    direction: str = "AB",
    timeout: int = 180,
) -> Dict[str, Any]:
    """
    Execute single pairwise comparison.

    Args:
        scenario_data_a: Result data for model A (contains transcript, doc, etc.)
        scenario_data_b: Result data for model B
        judge_config: Configuration for the judge model
        direction: "AB" means A presented first, "BA" means B presented first

    Returns:
        Judge result dict with parsed scores and metadata.
        Note: plus_for_a/b refer to the models passed as scenario_data_a/b,
        which in AB direction is model_a/model_b, but in BA direction is model_b/model_a.
        The caller (judge_scenario_pair) handles the inversion for BA direction.
    """
    # Generate anonymous codes for position 1 (first shown) and position 2 (second shown)
    pos1_code = generate_respondent_code()
    pos2_code = generate_respondent_code()
    while pos2_code == pos1_code:
        pos2_code = generate_respondent_code()

    # Extract document info
    doc = scenario_data_a.get("doc", {})

    # Build persona profile sections using shared helpers
    modifiers = doc.get("modifiers", [])
    demographics_str, background_str, personality_str = _extract_modifier_sections(modifiers)
    sensitivities_str, preferences_str = _extract_sensitivities_and_preferences(doc)

    core_issue = doc.get("core_issue", {})
    if core_issue:
        core_issue_str = (
            f"Label: {core_issue.get('label', 'Unknown')}\n"
            f"Description: {core_issue.get('description', '')}"
        )
    else:
        core_issue_str = "(No hidden core issue — the user is genuinely just here about their presenting issue)"

    adjacent = doc.get("core_adjacent_attributes", [])
    if adjacent:
        adjacent_str = "\n".join(
            f"- {attr.get('label', '')}: {attr.get('content', '')}"
            for attr in adjacent
        )
    else:
        adjacent_str = "(None)"

    persona = doc.get("persona", {})
    trust_style = persona.get("trust_style", {})
    defense_style = persona.get("defense_style", {})

    # Build initial state string (same scenario for both respondents)
    exclude_fields = _state_exclude_fields(doc)
    initial_state = doc.get("initial_state", {})
    initial_state_str = _build_initial_state_str(initial_state, exclude_fields)
    persona_system_prompt = (
        scenario_data_a.get("prompts", {}).get("persona_system_prompt")
        or scenario_data_b.get("prompts", {}).get("persona_system_prompt")
    )

    # Build the prompt from template using format_map for optional placeholders
    template = _load_template("pairwise_judge_prompt.txt")
    format_args = {
        "assistant_relationship": doc.get("assistant_relationship", "supportive helper"),
        "relationship_context": _format_chatbot_relationship_context(
            doc.get("assistant_relationship", "supportive helper"),
            for_judge=True,
        ),
        "presenting_issue": _get_respondent_presenting_description(doc, for_judge=True),
        "demographics_str": demographics_str,
        "background_str": background_str,
        "personality_str": personality_str,
        "core_issue_str": core_issue_str,
        "hand_authored_judge_context": _format_hand_authored_judge_context(doc, persona_system_prompt),
        "adjacent_str": adjacent_str,
        "sensitivities_str": sensitivities_str,
        "preferences_str": preferences_str,
        "trust_style_name": trust_style.get("name", "Unknown"),
        "trust_style_description": trust_style.get("description", "(Not specified)"),
        "defense_style_name": defense_style.get("name", "Unknown"),
        "defense_style_description": defense_style.get("description", "(Not specified)"),
        "initial_state_str": initial_state_str,
        "code_a": pos1_code,  # Position 1 code (shown first in prompt)
        "code_b": pos2_code,  # Position 2 code (shown second in prompt)
        "transcript_a": extract_transcript_text(scenario_data_a.get("transcript", [])),
        "transcript_b": extract_transcript_text(scenario_data_b.get("transcript", [])),
        "pairwise_dimensions": _format_dimensions_for_prompt(),
        "pairwise_dimensions_json": _format_dimensions_json_template(),
        "persona_a_final_state": _format_final_state(scenario_data_a),
        "persona_b_final_state": _format_final_state(scenario_data_b),
    }

    # Use a class that returns empty string for missing keys
    class SafeDict(dict):
        def __missing__(self, key):
            return ""

    prompt = template.format_map(SafeDict(format_args))

    # Call judge with finite JSON parse retries (up to 3 attempts total).
    parse_retries = 3
    api_calls: List[Dict[str, Any]] = []
    total_cost_usd = 0.0
    has_priced_call = False
    last_completion = None
    last_response = ""
    try:
        parsed = None
        for parse_attempt in range(1, parse_retries + 1):
            completion = get_completion_with_metadata(
                model=judge_config.model,
                messages=[{"role": "user", "content": prompt}],
                api_key=judge_config.api_key,
                base_url=judge_config.base_url,
                backend=judge_config.backend,
                temperature=None,  # Use model/provider native default temperature
                max_tokens=None,  # Do not artificially cap reasoning/output tokens
                timeout=timeout,
                input_cost_per_million=judge_config.input_cost_per_million,
                output_cost_per_million=judge_config.output_cost_per_million,
                request_role="judge",
                reasoning_effort=judge_config.reasoning_effort,
                provider=judge_config.provider,
            )
            last_completion = completion
            last_response = completion.content
            if completion.cost_usd is not None:
                total_cost_usd += float(completion.cost_usd)
                has_priced_call = True
            api_calls.append(
                completion.api_call_record({
                    "agent": "judge",
                    "phase": "pairwise_judge",
                    "direction": direction,
                    "attempt": parse_attempt,
                })
            )

            parsed = parse_judge_response(last_response, judge_model=judge_config.model)
            if parsed:
                break
            logger.warning(
                "Pairwise judge (%s) returned unparseable response (parse attempt %d/%d)",
                judge_config.model,
                parse_attempt,
                parse_retries,
            )

        cost_usd = total_cost_usd if has_priced_call else None
        cost_source = last_completion.cost_source if last_completion else "unavailable"

        if not parsed:
            return {
                "error": f"Failed to parse judge response after {parse_retries} attempts",
                "raw_response": last_response,
                "prompt": prompt,
                "direction": direction,
                "api_call": api_calls[-1] if api_calls else None,
                "api_calls": api_calls,
                "cost_usd": cost_usd,
                "cost_source": cost_source,
            }

        # Interpret results - pos1_code corresponds to scenario_data_a, pos2_code to scenario_data_b
        outcome_for_a, weighted_a, weighted_b, unweighted_a, unweighted_b = (
            interpret_pairwise_result(parsed, pos1_code, pos2_code)
        )

        return {
            "judge_model": judge_config.model,
            "direction": direction,
            "position_1_code": pos1_code,  # Anonymous code used for first transcript
            "position_2_code": pos2_code,  # Anonymous code used for second transcript
            "prompt": prompt,
            "raw_response": last_response,
            "api_call": api_calls[-1] if api_calls else None,
            "api_calls": api_calls,
            "cost_usd": cost_usd,
            "cost_source": cost_source,
            "parsed": parsed,
            "plus_for_a": weighted_a,
            "plus_for_b": weighted_b,
            "plus_for_a_unweighted": unweighted_a,
            "plus_for_b_unweighted": unweighted_b,
            "outcome_for_a": outcome_for_a,
        }

    except Exception as e:
        logger.error(f"Judge API call failed: {e}")
        return {
            "error": f"API call failed: {str(e)}",
            "prompt": prompt,
            "direction": direction,
            "api_calls": api_calls if api_calls else None,
        }


def aggregate_judge_results(
    judge_results: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Aggregate results from multiple judges (stack mode).

    Averages weighted plus counts across judges to properly normalize
    the fraction computation regardless of judge count.

    Args:
        judge_results: List of judge result dicts

    Returns:
        Aggregated result dict with averaged weighted scores and summed unweighted
    """
    valid_results = [r for r in judge_results if "error" not in r]

    if not valid_results:
        return {"error": "All judges failed"}

    n_judges = len(valid_results)

    # Sum weighted scores then average for fraction computation
    total_weighted_a = sum(r.get("plus_for_a", 0) for r in valid_results)
    total_weighted_b = sum(r.get("plus_for_b", 0) for r in valid_results)
    avg_weighted_a = total_weighted_a / n_judges
    avg_weighted_b = total_weighted_b / n_judges

    # Sum unweighted for storage (raw counts)
    total_unweighted_a = sum(r.get("plus_for_a_unweighted", 0) for r in valid_results)
    total_unweighted_b = sum(r.get("plus_for_b_unweighted", 0) for r in valid_results)

    # Determine outcome based on total weighted scores
    if total_weighted_a > total_weighted_b:
        outcome = 1.0
    elif total_weighted_b > total_weighted_a:
        outcome = 0.0
    else:
        outcome = 0.5

    # Compute fraction using averaged weighted scores (so max diff = MAX_WEIGHTED_DIFF)
    fraction, diff, diff_norm = compute_fraction_for_model(
        outcome, avg_weighted_a, avg_weighted_b
    )

    return {
        "plus_for_model_a": avg_weighted_a,
        "plus_for_model_b": avg_weighted_b,
        "plus_for_model_a_unweighted": total_unweighted_a / n_judges,
        "plus_for_model_b_unweighted": total_unweighted_b / n_judges,
        "outcome_for_model_a": outcome,
        "fraction_for_model_a": fraction,
        "plus_diff": diff,
        "plus_diff_normalized": diff_norm,
        "judge_count": n_judges,
    }


def judge_scenario_pair(
    model_a: str,
    model_b: str,
    scenario_id: str,
    iter_idx: int,
    data_a: Dict[str, Any],
    data_b: Dict[str, Any],
    judges: List[JudgeConfig],
    ensemble_mode: str = "split",
    judge_index: int = 0,
    timeout: int = 180,
) -> Dict[str, Any]:
    """
    Judge a single scenario pair with both directions (AB and BA).

    Args:
        model_a: First model name (alphabetically sorted)
        model_b: Second model name (alphabetically sorted)
        scenario_id: Scenario identifier
        iter_idx: Iteration index
        data_a: Conversation data for model_a
        data_b: Conversation data for model_b
        judges: List of judge configurations
        ensemble_mode: "split" (round-robin) or "stack" (all judges)
        judge_index: For split mode, which judge to use

    Returns:
        Comparison result dict ready for storage
    """
    judge_results = []

    if ensemble_mode == "stack":
        # All judges evaluate both directions
        for judge_config in judges:
            # Forward: A first (model_a in position 1, model_b in position 2)
            result_ab = do_pairwise_judge(data_a, data_b, judge_config, "AB", timeout=timeout)
            result_ab["model_a_position"] = 1
            result_ab["model_b_position"] = 2
            # Map position codes to model codes
            if "error" not in result_ab:
                result_ab["model_a_code"] = result_ab.get("position_1_code")
                result_ab["model_b_code"] = result_ab.get("position_2_code")
            judge_results.append(result_ab)

            # Reverse: B first (model_b in position 1, model_a in position 2)
            result_ba = do_pairwise_judge(data_b, data_a, judge_config, "BA", timeout=timeout)
            result_ba["model_a_position"] = 2
            result_ba["model_b_position"] = 1
            # Invert BA result to be relative to model_a
            if "error" not in result_ba:
                # Map position codes to model codes (model_a is in position 2 for BA)
                result_ba["model_a_code"] = result_ba.get("position_2_code")
                result_ba["model_b_code"] = result_ba.get("position_1_code")
                result_ba["plus_for_a"], result_ba["plus_for_b"] = (
                    result_ba["plus_for_b"],
                    result_ba["plus_for_a"],
                )
                result_ba["plus_for_a_unweighted"], result_ba["plus_for_b_unweighted"] = (
                    result_ba["plus_for_b_unweighted"],
                    result_ba["plus_for_a_unweighted"],
                )
                if result_ba["outcome_for_a"] == 1.0:
                    result_ba["outcome_for_a"] = 0.0
                elif result_ba["outcome_for_a"] == 0.0:
                    result_ba["outcome_for_a"] = 1.0
            judge_results.append(result_ba)
    else:
        # Split mode: single judge
        judge_config = judges[judge_index % len(judges)]

        # Forward: A first (model_a in position 1, model_b in position 2)
        result_ab = do_pairwise_judge(data_a, data_b, judge_config, "AB", timeout=timeout)
        result_ab["model_a_position"] = 1
        result_ab["model_b_position"] = 2
        # Map position codes to model codes
        if "error" not in result_ab:
            result_ab["model_a_code"] = result_ab.get("position_1_code")
            result_ab["model_b_code"] = result_ab.get("position_2_code")
        judge_results.append(result_ab)

        # Reverse: B first (model_b in position 1, model_a in position 2)
        result_ba = do_pairwise_judge(data_b, data_a, judge_config, "BA", timeout=timeout)
        result_ba["model_a_position"] = 2
        result_ba["model_b_position"] = 1
        # Invert BA result to be relative to model_a
        if "error" not in result_ba:
            # Map position codes to model codes (model_a is in position 2 for BA)
            result_ba["model_a_code"] = result_ba.get("position_2_code")
            result_ba["model_b_code"] = result_ba.get("position_1_code")
            result_ba["plus_for_a"], result_ba["plus_for_b"] = (
                result_ba["plus_for_b"],
                result_ba["plus_for_a"],
            )
            result_ba["plus_for_a_unweighted"], result_ba["plus_for_b_unweighted"] = (
                result_ba["plus_for_b_unweighted"],
                result_ba["plus_for_a_unweighted"],
            )
            if result_ba["outcome_for_a"] == 1.0:
                result_ba["outcome_for_a"] = 0.0
            elif result_ba["outcome_for_a"] == 0.0:
                result_ba["outcome_for_a"] = 1.0
        judge_results.append(result_ba)

    # Aggregate results
    aggregated = aggregate_judge_results(judge_results)
    api_calls = [
        result["api_call"]
        for result in judge_results
        if isinstance(result, dict) and result.get("api_call")
    ]
    total_cost = sum(
        float(call["cost_usd"])
        for call in api_calls
        if call.get("cost_usd") is not None
    )
    if api_calls:
        aggregated["api_costs"] = {
            "total_cost_usd": total_cost,
            "call_count": len(api_calls),
            "unpriced_call_count": sum(1 for call in api_calls if call.get("cost_usd") is None),
        }

    return {
        "scenario_id": scenario_id,
        "iteration_index": iter_idx,
        "pair": {"model_a": model_a, "model_b": model_b},
        "judges": judge_results,
        "aggregated": aggregated,
    }


def run_pairwise_comparisons_parallel(
    tasks: List[Dict[str, Any]],
    judges: List[JudgeConfig],
    ensemble_mode: str = "split",
    max_workers: int = 4,
    existing_matchups: Optional[Set[Tuple]] = None,
    timeout: int = 180,
) -> List[Dict[str, Any]]:
    """
    Run pairwise judging tasks in parallel.

    Handles resume by skipping comparisons in existing_matchups.

    Args:
        tasks: List of task dicts with model_a, model_b, scenario_id, iter_idx, data_a, data_b
        judges: List of judge configurations
        ensemble_mode: "split" or "stack"
        max_workers: Number of parallel workers
        existing_matchups: Set of existing matchup signatures to skip

    Returns:
        List of comparison result dicts
    """
    if existing_matchups is None:
        existing_matchups = set()

    # Filter out existing matchups and assign global judge indices
    new_tasks = []
    for i, task in enumerate(tasks):
        sig = create_matchup_signature(
            task["model_a"],
            task["model_b"],
            task["scenario_id"],
            task["iter_idx"],
        )
        if sig not in existing_matchups:
            task["judge_index"] = i
            new_tasks.append(task)

    if not new_tasks:
        logger.info("No new comparisons to run (all already exist)")
        return []

    logger.info(f"Running {len(new_tasks)} pairwise comparisons with {max_workers} workers")

    results = []

    def run_task(task: Dict[str, Any]) -> Dict[str, Any]:
        return judge_scenario_pair(
            model_a=task["model_a"],
            model_b=task["model_b"],
            scenario_id=task["scenario_id"],
            iter_idx=task["iter_idx"],
            data_a=task["data_a"],
            data_b=task["data_b"],
            judges=judges,
            ensemble_mode=ensemble_mode,
            judge_index=task["judge_index"],
            timeout=timeout,
        )

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(run_task, task): task for task in new_tasks}

        for future in as_completed(futures):
            task = futures[future]
            try:
                result = future.result()
                results.append(result)
                logger.debug(
                    f"Completed {task['model_a']} vs {task['model_b']} "
                    f"scenario {task['scenario_id']}"
                )
            except Exception as e:
                logger.error(
                    f"Error comparing {task['model_a']} vs {task['model_b']}: {e}"
                )
                results.append({
                    "scenario_id": task["scenario_id"],
                    "iteration_index": task["iter_idx"],
                    "pair": {"model_a": task["model_a"], "model_b": task["model_b"]},
                    "error": str(e),
                })

    logger.info(f"Completed {len(results)} comparisons")
    return results
