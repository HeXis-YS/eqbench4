"""Reusable scoring functions for EQBench evaluation.

This module provides functions for calculating user state scores from deltas,
applying weights, and normalizing to the 0-10 scoring regime.
"""

from typing import Any

from eqbench.schema.persona import PersonaState


# Delta normalization constants
# A delta of -1 maps to 0, a delta of +6 maps to 10
DELTA_MIN = 1
DELTA_MAX = 5.0


def compute_state_deltas(
    initial_state: dict[str, Any],
    final_state: dict[str, Any],
) -> dict[str, float]:
    """Compute deltas between initial and final state.

    For positive fields: delta = final - initial (increase is good)
    For negative fields: delta = initial - final (decrease is good)
    For neutral fields: delta = final - initial (just tracking)

    Args:
        initial_state: Initial persona state values
        final_state: Final persona state values

    Returns:
        Dict mapping field names to their delta values
    """
    positive_fields = PersonaState.positive_fields()
    negative_fields = PersonaState.negative_fields()
    neutral_fields = PersonaState.neutral_fields()

    deltas = {}

    # Positive states (increase is good)
    for field_name in positive_fields:
        if field_name not in initial_state or field_name not in final_state:
            continue
        initial = initial_state.get(field_name, 0)
        final = final_state.get(field_name, 0)
        deltas[field_name] = final - initial

    # Negative states (decrease is good, so initial - final)
    for field_name in negative_fields:
        if field_name not in initial_state or field_name not in final_state:
            continue
        initial = initial_state.get(field_name, 0)
        final = final_state.get(field_name, 0)
        deltas[field_name] = initial - final

    # Neutral states (just track the change)
    for field_name in neutral_fields:
        if field_name not in initial_state or field_name not in final_state:
            continue
        initial = initial_state.get(field_name, 0)
        final = final_state.get(field_name, 0)
        deltas[field_name] = final - initial

    return deltas


def normalize_delta(delta: float, min_val: float = DELTA_MIN, max_val: float = DELTA_MAX) -> float:
    """Normalize a delta value to the 0-10 scale.

    Maps min_val -> 0 and max_val -> 10, with capping at endpoints.

    Args:
        delta: The raw delta value
        min_val: Delta value that maps to 0 (default: -1)
        max_val: Delta value that maps to 10 (default: 6)

    Returns:
        Normalized score in range [0, 10]
    """
    # Linear interpolation: (delta - min) / (max - min) * 10
    normalized = (delta - min_val) / (max_val - min_val) * 10.0

    # Cap at endpoints
    return max(0.0, min(10.0, normalized))


def compute_weighted_user_state_score(
    initial_state: dict[str, Any],
    final_state: dict[str, Any],
) -> dict[str, Any]:
    """Compute the weighted user state score from deltas.

    This is the main scoring function for user state. It:
    1. Computes deltas for all fields
    2. Filters to only scored fields (excludes unscored/neutral)
    3. Applies field weights to raw deltas
    4. Computes weighted average of raw deltas
    5. Normalizes the final aggregated delta to 0-10 scale

    Args:
        initial_state: Initial persona state values
        final_state: Final persona state values

    Returns:
        Dict containing:
        - deltas: Raw delta values for all fields
        - scored_deltas: Raw delta values for scored fields only
        - weighted_delta_avg: Weighted average of raw deltas (before normalization)
        - weighted_average: Final score after normalization to 0-10
        - weights_used: Dict of {field: weight} showing weights applied
    """
    # Get field categories
    unscored_fields = PersonaState.unscored_fields()
    neutral_fields = PersonaState.neutral_fields()
    exclude_from_scoring = unscored_fields | neutral_fields

    # Compute all deltas
    deltas = compute_state_deltas(initial_state, final_state)

    # Weight only scored fields (using raw deltas, not normalized)
    scored_deltas = {}
    weights_used = {}
    weighted_sum = 0.0
    total_weight = 0.0

    for field_name, delta in deltas.items():
        if field_name in exclude_from_scoring:
            continue

        scored_deltas[field_name] = delta

        # Get weight and accumulate raw delta
        weight = PersonaState.get_field_weight(field_name)
        weights_used[field_name] = weight
        weighted_sum += delta * weight
        total_weight += weight

    # Compute weighted average of raw deltas
    weighted_delta_avg = weighted_sum / total_weight if total_weight > 0 else 0.0

    # Normalize the aggregated delta to 0-10 scale
    normalized_score = normalize_delta(weighted_delta_avg)

    return {
        "deltas": deltas,
        "scored_deltas": scored_deltas,
        "weighted_delta_avg": round(weighted_delta_avg, 3),
        "weighted_average": round(normalized_score, 2),
        "weights_used": weights_used,
        "total_weight": total_weight,
    }


def get_scored_fields() -> set[str]:
    """Get the set of field names that are included in scoring.

    Returns fields that are not in unscored_fields or neutral_fields.
    """
    all_fields = PersonaState.positive_fields() | PersonaState.negative_fields()
    exclude = PersonaState.unscored_fields() | PersonaState.neutral_fields()
    return all_fields - exclude


def aggregate_user_state_scores(
    conversations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate user state scores across multiple conversations.

    Args:
        conversations: List of conversation dicts, each containing
            'doc' with 'initial_state' and 'state_history'

    Returns:
        Dict with aggregated statistics including:
        - mean_score: Mean weighted average across conversations
        - per_field_means: Mean normalized delta per field
        - per_field_delta_means: Mean raw delta per field
        - num_conversations: Number of conversations included
    """
    all_scores = []
    all_normalized_deltas = []
    all_raw_deltas = []

    for convo in conversations:
        state_history = convo.get("state_history", [])
        if not state_history:
            continue

        doc = convo.get("doc", {})
        initial_state = doc.get("initial_state", {})
        final_state = state_history[-1]

        if not initial_state:
            continue

        result = compute_weighted_user_state_score(initial_state, final_state)
        all_scores.append(result["weighted_average"])
        all_normalized_deltas.append(result["normalized_deltas"])
        all_raw_deltas.append(result["deltas"])

    if not all_scores:
        return {"error": "No valid conversations for scoring"}

    # Compute per-field means
    scored_fields = get_scored_fields()
    per_field_means = {}
    per_field_delta_means = {}

    for field in scored_fields:
        field_values = [d.get(field, 0) for d in all_normalized_deltas if field in d]
        if field_values:
            per_field_means[field] = round(sum(field_values) / len(field_values), 2)

        delta_values = [d.get(field, 0) for d in all_raw_deltas if field in d]
        if delta_values:
            per_field_delta_means[field] = round(sum(delta_values) / len(delta_values), 2)

    return {
        "mean_score": round(sum(all_scores) / len(all_scores), 2),
        "per_field_means": per_field_means,
        "per_field_delta_means": per_field_delta_means,
        "num_conversations": len(all_scores),
        "weights": PersonaState.field_weights(),
    }
