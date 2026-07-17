import math

from eqbench.ranking.soft_bt_solver import (
    BT_ELO_SCALE,
    SoftOutcome,
    fit_soft_bt,
    gap_standard_error,
    outcomes_from_comparisons,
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
