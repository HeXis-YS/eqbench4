"""Configuration constants for ELO/TrueSkill ranking system."""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple, Union

# TrueSkill parameters (matching creative-writing bench scale)
DEFAULT_ELO: float = 1200.0
TRUESKILL_SIGMA: float = DEFAULT_ELO / 3  # 400.0
TRUESKILL_BETA: float = TRUESKILL_SIGMA / 2  # 200.0
TRUESKILL_TAU: float = TRUESKILL_SIGMA / 100  # 4.0

# Win margin binning
WIN_MARGIN_BIN_SIZE: int = 20
WIN_MARGIN_BIN_SIZE_FOR_CI: int = 3
TRUESKILL_EXPANSION_MODE: str = "base3-margin6"

# Multi-trial shuffle averaging for TrueSkill's sequential updates.
TRUESKILL_NUM_TRIALS: int = 500       # Default for interim/ladder-traversal solves
TRUESKILL_NUM_TRIALS_FINAL: int = 500  # Baseline solve for final bootstrap centering
TRUESKILL_SOLVER_JOBS: int = 16       # Parallel shuffle-trial workers
TRUESKILL_BOOTSTRAP_RESAMPLES: int = 200
TRUESKILL_BOOTSTRAP_SOLVER_TRIALS: int = 500
TRUESKILL_BOOTSTRAP_JOBS: int = 16
LOCAL_DELTA_CI_RADIUS: int = 3

def _load_pairwise_dimensions() -> List[str]:
    """Load pairwise dimension names from the rubric file."""
    import eqbench
    from pathlib import Path

    rubric_path = Path(eqbench.__file__).parent / "rubrics" / "pairwise_dimensions.txt"
    with open(rubric_path, "r", encoding="utf-8") as f:
        content = f.read()

    dimensions = []
    for line in content.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" in line:
            key, _ = line.split(":", 1)
            dimensions.append(key.strip())
    return dimensions


# EQBench4 pairwise dimensions (loaded from rubrics/pairwise_dimensions.txt)
PAIRWISE_DIMENSIONS: List[str] = _load_pairwise_dimensions()

# Maximum plus-count per dimension (for disparity scoring)
MAX_PLUS_PER_DIMENSION: int = 5


def _load_dimension_weights() -> Dict[str, float]:
    """Load dimension weights from the rubric weights file."""
    import eqbench
    from pathlib import Path

    weights_path = Path(eqbench.__file__).parent / "rubrics" / "pairwise_dimensions_weights.txt"
    weights = {}

    if weights_path.exists():
        with open(weights_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if ":" in line:
                    key, value = line.split(":", 1)
                    try:
                        weights[key.strip()] = float(value.strip())
                    except ValueError:
                        weights[key.strip()] = 1.0
    else:
        # Default all weights to 1.0 if file doesn't exist
        for dim in PAIRWISE_DIMENSIONS:
            weights[dim] = 1.0

    return weights


# Dimension weights for pairwise scoring (loaded from rubrics/pairwise_dimensions_weights.txt)
# Weights are applied to disparity scores before aggregation
DIMENSION_WEIGHTS: Dict[str, float] = _load_dimension_weights()

# Maximum possible weighted difference per judge (sum of weight * max_plus for each dimension)
MAX_WEIGHTED_DIFF: float = sum(
    DIMENSION_WEIGHTS.get(dim, 1.0) * MAX_PLUS_PER_DIMENSION
    for dim in PAIRWISE_DIMENSIONS
)

# Legacy: unweighted max possible difference
MAX_POSSIBLE_DIFF: int = MAX_PLUS_PER_DIMENSION * len(PAIRWISE_DIMENSIONS)

SamplingRates = Union[int, Tuple[int, ...]]
SamplingScheduleEntry = Tuple[Tuple[Optional[int], ...], SamplingRates]

# 4-stage sampling schedule.
# Stage 1 uses (None,) to sample sparse anchors across the whole ladder, one
# comparison per selected opponent. Later stages sample exact rank neighbours;
# tuple rates are per-opponent comparison caps by rank distance:
#   index 0 => ±1 neighbours, index 1 => ±2 neighbours, index 2 => ±3 neighbours.
SAMPLING_SCHEDULE: List[SamplingScheduleEntry] = [
    # Stage 1: sparse anchors across the whole ladder
    ((None,), 10),
    # Stage 2
    ((1, 2, 3), (4, 2, 1)),
    # Stage 3
    ((1, 2, 3), (16, 8, 4)),
    # Stage 4: comprehensive
    ((1, 2, 3), (150, 25, 10)),
]

# Maximum loops per stage (safety guard)
MAX_STAGE_LOOPS: int = 4

# Rank window for filtering comparisons in final solve
# Only include comparisons between models within ±RANK_WINDOW positions
RANK_WINDOW: int = 16

# Seeded RNG for deterministic matchup selection
rng = random.Random(42)

# Default anchor models for ELO normalization
# These should be models with stable, known performance levels
DEFAULT_ANCHOR_MODELS: dict[str, float] = {
    "o3": 1500,
    "meta-llama/llama-3.2-1b-instruct": 200,
}
