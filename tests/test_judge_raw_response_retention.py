from eqbench.core.prompts import (
    PerformanceJudgeResult,
    aggregate_performance_judge_results,
)


def test_performance_judge_aggregation_keeps_raw_response():
    result = aggregate_performance_judge_results(
        [
            PerformanceJudgeResult(
                scores={"attunement": 5.0},
                analysis="specific rationale",
                raw_response="[ANALYSIS]specific rationale[/ANALYSIS]\n[SCORES]{}[/SCORES]",
            )
        ]
    )

    assert result["per_judge"][0]["analysis"] == "specific rationale"
    assert result["per_judge"][0]["raw_response"].startswith("[ANALYSIS]")
