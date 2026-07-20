import math

from eqbench.ranking.soft_bt_solver import (
    BT_ELO_SCALE,
    SoftOutcome,
    compute_local_delta_percentile_bootstrap_ratings,
    fit_soft_bt,
    gap_standard_error,
    normalize_elo_scores,
    outcomes_from_comparisons,
    solve_with_soft_bt,
)


def test_extracts_and_orients_fractional_outcomes():
    comparisons = [
        {
            "pair": {"model_a": "z", "model_b": "a"},
            "scenario_id": "s1",
            "aggregated": {"fraction_for_model_a": 0.8},
        }
    ]
    outcomes = outcomes_from_comparisons(comparisons)
    assert len(outcomes) == 1
    assert outcomes[0].model_a == "a"
    assert outcomes[0].model_b == "z"
    assert math.isclose(outcomes[0].fraction_a, 0.2)
    assert outcomes[0].scenario_id == "s1"


def test_two_model_fit_matches_logit_of_mean_fraction():
    outcomes = [
        SoftOutcome("a", "b", 0.6),
        SoftOutcome("a", "b", 0.8),
    ] * 100
    fit = fit_soft_bt(["a", "b"], outcomes=outcomes, l2=1e-9)
    expected_gap = BT_ELO_SCALE * math.log(0.7 / 0.3)
    assert fit.converged
    assert abs((fit.ratings["a"] - fit.ratings["b"]) - expected_gap) < 1e-4


def test_neutral_outcomes_produce_equal_ratings_and_finite_covariance():
    outcomes = [SoftOutcome("a", "b", 0.5) for _ in range(20)]
    fit = fit_soft_bt(["a", "b"], outcomes=outcomes, robust_covariance=True)
    assert fit.ratings["a"] == fit.ratings["b"]
    assert math.isfinite(gap_standard_error(fit, "a", "b"))


def test_transitive_three_model_order():
    outcomes = (
        [SoftOutcome("a", "b", 0.7)] * 20
        + [SoftOutcome("b", "c", 0.65)] * 20
        + [SoftOutcome("a", "c", 0.8)] * 20
    )
    fit = fit_soft_bt(["a", "b", "c"], outcomes=outcomes)
    assert fit.ratings["a"] > fit.ratings["b"] > fit.ratings["c"]


def _comparison(model_a, model_b, fraction, scenario):
    return {
        "pair": {"model_a": model_a, "model_b": model_b},
        "scenario_id": scenario,
        "iteration_index": 0,
        "aggregated": {"fraction_for_model_a": fraction},
    }


def test_production_solve_and_local_bootstrap_are_deterministic():
    comparisons = [
        _comparison("a", "b", 0.7, f"ab-{idx}") for idx in range(8)
    ] + [
        _comparison("b", "c", 0.65, f"bc-{idx}") for idx in range(8)
    ]
    point = solve_with_soft_bt(["a", "b", "c"], comparisons)
    assert point["a"] > point["b"] > point["c"]

    first = compute_local_delta_percentile_bootstrap_ratings(
        ["a", "b", "c"], comparisons, n_bootstrap=20, bootstrap_jobs=1, seed=7
    )
    second = compute_local_delta_percentile_bootstrap_ratings(
        ["a", "b", "c"], comparisons, n_bootstrap=20, bootstrap_jobs=1, seed=7
    )
    assert first == second
    assert first["a"]["n_bootstrap"] == 20
    assert first["a"]["ci_low"] <= first["a"]["ci_high"]


def test_anchor_normalization_maps_two_known_points():
    normalized = normalize_elo_scores(
        {"high": 1300.0, "low": 1100.0, "middle": 1200.0},
        {"high": 1500.0, "low": 500.0},
    )
    assert normalized == {"high": 1500.0, "low": 500.0, "middle": 1000.0}
