"""ELO ranking system for EQBench4 using TrueSkill-based pairwise comparisons."""

from eqbench.ranking.config import (
    DEFAULT_ELO,
    PAIRWISE_DIMENSIONS,
    SAMPLING_SCHEDULE,
)
from eqbench.ranking.elo_runner import (
    compute_elo_only,
    print_elo_summary,
    run_elo_analysis,
)
from eqbench.ranking.matchup_selection import (
    build_existing_matchup_set,
    create_matchup_signature,
)
from eqbench.ranking.results_manager import EloResultsManager
from eqbench.ranking.trueskill_solver import (
    compute_local_delta_percentile_bootstrap_ratings,
    compute_nonlocal_percentile_bootstrap_ratings,
    normalize_elo_scores,
    solve_with_trueskill,
    solve_with_trueskill_direct,
    solve_with_trueskill_library,
)

__all__ = [
    # Config
    "DEFAULT_ELO",
    "PAIRWISE_DIMENSIONS",
    "SAMPLING_SCHEDULE",
    # Matchup selection
    "create_matchup_signature",
    "build_existing_matchup_set",
    # Results management
    "EloResultsManager",
    # TrueSkill solver
    "compute_local_delta_percentile_bootstrap_ratings",
    "compute_nonlocal_percentile_bootstrap_ratings",
    "solve_with_trueskill",
    "solve_with_trueskill_direct",
    "solve_with_trueskill_library",
    "normalize_elo_scores",
    # ELO runner
    "run_elo_analysis",
    "compute_elo_only",
    "print_elo_summary",
]
