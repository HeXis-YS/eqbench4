import json
from types import SimpleNamespace

from eqbench.analysis import model_summary


def _conversation(index: int) -> dict:
    return {
        "scenario_id": f"scenario-{index:03d}",
        "completed": True,
        "doc": {
            "assistant_relationship": f"relationship-{index % 5}",
            "source_type": f"source-{index % 3}",
            "presenting_issue": {"label": f"Issue {index}", "severity_hint": f"s{index % 4}"},
            "core_issue": {"label": f"Core {index}", "category": f"c{index % 6}"},
        },
        "transcript": [
            {"role": "user", "content": f"User message {index}"},
            {"role": "assistant", "content": f"Assistant message {index}"},
        ],
        "performance_judge_results": {"analytical": float(index % 10)},
    }


def _run() -> dict:
    run = {
        "__meta__": {
            "evaluated_model": "provider/test-model",
            "completed_at": "2026-01-01T00:00:00+00:00",
        }
    }
    for index in range(60):
        run[f"scenario-{index:03d}"] = [_conversation(index)]
    return run


def test_select_disjoint_evidence_returns_three_unique_batches():
    batches = model_summary.select_disjoint_evidence(_run(), transcripts_per_stage=20, stages=3)

    assert [len(batch) for batch in batches] == [20, 20, 20]
    ids = [convo["scenario_id"] for batch in batches for convo in batch]
    assert len(set(ids)) == 60


def test_generate_summary_uses_three_stage_reasoning_and_neutral_prompts(tmp_path, monkeypatch):
    result_path = tmp_path / "r1.json"
    result_path.write_text(json.dumps({"r1": _run()}), encoding="utf-8")
    calls = []

    def fake_call(config, system, prompt, valid_ids, *, max_tokens, reasoning_effort):
        calls.append({
            "system": system,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "reasoning_effort": reasoning_effort,
        })
        cited = sorted(valid_ids)[0]
        return ({
            "summary_prose": f"Summary stage {len(calls)}",
            "strengths": ["A strength"],
            "weaknesses": ["A weakness"],
            "strategies": [{"claim": "A strategy", "cited_transcript_ids": [cited]}],
        }, SimpleNamespace(cost_usd=0.1))

    monkeypatch.setattr(model_summary, "_call_structured_summary", fake_call)
    config = model_summary.SummaryModelConfig(
        model="google/gemini-3.1-pro-preview",
        api_key="unused",
        base_url="https://example.invalid",
    )

    entry = model_summary.generate_summary_for_run(
        result_path,
        config,
        max_transcripts=20,
        cohort_stats={"analytical": {"mean": 5.0, "std": 1.0, "n": 2}},
    )

    assert entry is not None
    assert entry["summary_prose"] == "Summary stage 3"
    assert entry["schema_version"] == 5
    assert entry["summary_pipeline"] == "three-stage-disjoint-v1"
    assert entry["num_evidence_transcripts"] == 60
    assert entry["cost_usd"] == 0.3
    assert [call["reasoning_effort"] for call in calls] == ["default", "default", "high"]
    assert [call["max_tokens"] for call in calls] == [20_000, 20_000, 32_000]
    assert all("BENCHMARK-WIDE CLINICAL-VOICE ARTIFACT" in call["system"] for call in calls)
    assert "neutrally valenced behavioural tendencies" in calls[0]["prompt"]
    assert "neutrally valenced behavioural tendencies" in calls[2]["prompt"]
    assert "AGGREGATE NEUTRAL BEHAVIOURAL-TRAIT MEANS" not in calls[1]["prompt"]
