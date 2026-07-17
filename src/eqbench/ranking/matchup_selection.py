"""Matchup signature creation and opponent selection for ELO ranking."""

from __future__ import annotations

import logging
from typing import Any, List, Optional, Set, Tuple, Union

from eqbench.ranking.config import rng

logger = logging.getLogger(__name__)


def create_matchup_signature(
    model_a: str,
    model_b: str,
    scenario_id: str,
    iter_idx: int | str,
) -> Tuple[str, str, str, str]:
    """
    Create a consistent signature for a model A + model B + scenario + iteration matchup.

    The signature is order-independent: (A, B) and (B, A) produce the same signature.
    Models are sorted alphabetically for consistency.

    Args:
        model_a: First model name
        model_b: Second model name
        scenario_id: Scenario identifier
        iter_idx: Iteration index (conversation index within scenario)

    Returns:
        Tuple (model1, model2, scenario_id, iter_idx) where model1, model2 are sorted
    """
    model1, model2 = sorted([model_a, model_b])
    return (model1, model2, str(scenario_id), str(iter_idx))


def build_existing_matchup_set(comparisons: List[dict[str, Any]]) -> Set[Tuple]:
    """
    Build a set of signatures for matchups that already exist in comparisons.

    Args:
        comparisons: List of comparison result dictionaries

    Returns:
        Set of matchup signatures (tuples)
    """
    existing_matchups: Set[Tuple] = set()

    for comp in comparisons:
        if "error" in comp or "pair" not in comp or "scenario_id" not in comp:
            continue

        pair = comp.get("pair", {})
        model_a = pair.get("model_a")
        model_b = pair.get("model_b")
        scenario_id = comp.get("scenario_id")
        iter_idx = comp.get("iteration_index")

        if all([model_a, model_b, scenario_id, iter_idx is not None]):
            sig = create_matchup_signature(model_a, model_b, scenario_id, iter_idx)
            existing_matchups.add(sig)

    return existing_matchups


def update_existing_matchups_from_comparisons(
    comparisons: List[dict[str, Any]],
    existing_set: Set[Tuple],
) -> int:
    """
    Extract unique matchup signatures from newly generated comparisons
    and add them to the existing_matchups set.

    Args:
        comparisons: List of new comparison results
        existing_set: Set to update with new signatures

    Returns:
        Count of newly added signatures
    """
    new_count = 0

    for comp in comparisons:
        if "error" in comp or "pair" not in comp or "scenario_id" not in comp:
            continue

        pair = comp.get("pair", {})
        model_a = pair.get("model_a")
        model_b = pair.get("model_b")
        scenario_id = comp.get("scenario_id")
        iter_idx = comp.get("iteration_index")

        if all([model_a, model_b, scenario_id, iter_idx is not None]):
            sig = create_matchup_signature(model_a, model_b, scenario_id, iter_idx)
            if sig not in existing_set:
                existing_set.add(sig)
                new_count += 1

    return new_count


def _evenly_spaced(pool: List[int], k: int) -> List[int]:
    """
    Deterministically choose k indices from pool so they are as evenly spread as possible.

    If k >= len(pool), the whole pool is returned.

    Example:
        pool = [4, 5, 8, 10, 11, 12], k = 3  ->  [4, 10, 12]

    Args:
        pool: List of indices to choose from
        k: Number of indices to select

    Returns:
        List of selected indices (sorted, deduplicated)
    """
    if k <= 0 or not pool:
        return []

    # k == 1 would make (k-1) == 0 => ZeroDivisionError
    # In that case we deterministically pick the first item
    if k == 1:
        return [pool[0]]

    if k >= len(pool):
        return list(pool)

    step = (len(pool) - 1) / (k - 1)  # float step
    out = [pool[0]]
    for i in range(1, k - 1):
        out.append(pool[int(round(i * step))])
    out.append(pool[-1])

    return sorted(set(out))  # safety: drop dups


def nested_evenly_spaced(pool: List[Any], k: int) -> List[Any]:
    """
    Select k items from pool with nested subset property.

    Selecting fewer items always produces a subset of selecting more items.
    Uses binary subdivision: endpoints first, then midpoints recursively.

    This ensures that when comparing models at different depths (e.g., 16/8/4
    scenarios for near/medium/far neighbors), the smaller selections are
    subsets of the larger ones, providing consistent coverage.

    Example with pool of 50 items:
        k=4:  [0, 12, 24, 49]
        k=8:  [0, 6, 12, 18, 24, 30, 36, 49]  (includes all of k=4)
        k=16: [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 49]

    Args:
        pool: List of items to choose from (must be sorted for determinism)
        k: Number of items to select

    Returns:
        List of selected items in original pool order
    """
    if k <= 0 or not pool:
        return []
    if k >= len(pool):
        return list(pool)

    n = len(pool)

    # Build priority order using binary subdivision
    # Priority 0: endpoints (indices 0, n-1)
    # Priority 1: midpoint
    # Priority 2: midpoints of halves
    # etc.
    priority_order: List[Tuple[int, int]] = []

    def add_range(lo: int, hi: int, depth: int) -> None:
        if lo > hi:
            return
        mid = (lo + hi) // 2
        priority_order.append((depth, mid))
        if lo < mid:
            add_range(lo, mid - 1, depth + 1)
        if mid < hi:
            add_range(mid + 1, hi, depth + 1)

    # Endpoints get priority 0
    priority_order.append((0, 0))
    if n > 1:
        priority_order.append((0, n - 1))

    # Fill in the rest with recursive midpoints
    if n > 2:
        add_range(1, n - 2, 1)

    # Sort by priority (lower first), then by index for stability
    priority_order.sort(key=lambda x: (x[0], x[1]))

    # Take first k indices, then sort to preserve pool order
    selected_indices = sorted([idx for _, idx in priority_order[:k]])
    return [pool[i] for i in selected_indices]


def _pick_matchups(
    rank: int,
    ladder_len: int,
    neighbour_distances: Tuple[Optional[int], ...],
    matchup_rates_by_distance: Union[int, Tuple[int, ...]],
) -> List[int]:
    """
    Opponent selection for ELO ranking stages.

    Stage 1 uses ``neighbour_distances == (None,)`` to sample sparse anchors
    across the whole ladder, matching the creative-writing traversal. Later
    stages pick all ladder positions at exact neighbour distances whose
    configured matchup rate is positive.

    Args:
        rank: Current rank position of the test model in the ladder
        ladder_len: Total number of models in the ladder
        neighbour_distances: Exact rank distances to consider, or (None,) for
            sparse whole-ladder Stage 1 anchors
        matchup_rates_by_distance: Per-opponent comparison cap for each
            distance, or Stage 1 whole-ladder opponent count

    Returns:
        List of opponent indices (sorted)
    """
    if ladder_len <= 1:
        return []

    if neighbour_distances == (None,):
        samples_per_tier = int(matchup_rates_by_distance)
        possible_opp_indices = [i for i in range(ladder_len) if i != rank]
        if len(possible_opp_indices) <= samples_per_tier:
            return possible_opp_indices
        return sorted(rng.sample(possible_opp_indices, samples_per_tier))

    if not isinstance(matchup_rates_by_distance, tuple):
        raise TypeError("neighbour sampling stages require tuple matchup rates")

    picks: Set[int] = set()

    for distance in neighbour_distances:
        if distance is None or distance <= 0:
            continue

        try:
            matchup_rate = matchup_rates_by_distance[distance - 1]
        except IndexError:
            matchup_rate = 0

        if matchup_rate <= 0:
            continue

        lower = rank - distance
        upper = rank + distance
        if lower >= 0:
            picks.add(lower)
        if upper < ladder_len:
            picks.add(upper)

    return sorted(picks)
