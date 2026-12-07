"""Main evaluation runner with parallelism and resume support."""

from __future__ import annotations

import json
import logging
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tqdm import tqdm

from eqbench.core.config import EvalConfig, ModelConfig, JudgeConfig as ConfigJudgeConfig
from eqbench.core.conversation_runner import (
    ConversationResult,
    JudgeConfig,
    calculate_final_scores,
    run_conversation,
    run_judging_only,
    summarize_api_calls,
)
from eqbench.core.results_manager import ResultsManager

logger = logging.getLogger(__name__)


def load_dataset(path: Path) -> dict[str, Any]:
    """Load the evaluation dataset from JSON file.

    Args:
        path: Path to the dataset JSON file
    Returns:
        Dataset dict with docs.
    """
    with open(path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    return dataset


def compute_run_api_costs_from_data(run_data: dict[str, Any]) -> dict[str, Any]:
    """Aggregate all recorded API costs for a run."""
    conversation_calls: list[dict[str, Any]] = []
    pairwise_calls: list[dict[str, Any]] = []

    for key, value in run_data.items():
        if key == "__pairwise__" and isinstance(value, list):
            for comparison in value:
                if not isinstance(comparison, dict):
                    continue
                comparison_calls = [
                    judge_result["api_call"]
                    for judge_result in comparison.get("judges", [])
                    if isinstance(judge_result, dict) and judge_result.get("api_call")
                ]
                pairwise_calls.extend(comparison_calls)

                # Older/incomplete records may have only an aggregate pairwise cost.
                if not comparison_calls:
                    aggregate_cost = (
                        comparison.get("aggregated", {})
                        .get("api_costs", {})
                        .get("total_cost_usd")
                    )
                    if aggregate_cost is not None:
                        pairwise_calls.append({
                            "cost_usd": aggregate_cost,
                            "cost_source": "aggregated_pairwise_api_costs",
                            "model": "unknown",
                            "agent": "judge",
                            "phase": "pairwise_judge",
                        })
            continue

        if key.startswith("__") or not isinstance(value, list):
            continue

        for conversation in value:
            if isinstance(conversation, dict):
                conversation_calls.extend(conversation.get("api_calls", []))

    all_calls = conversation_calls + pairwise_calls
    summary = summarize_api_calls(all_calls)
    conversation_summary = summarize_api_calls(conversation_calls)
    pairwise_summary = summarize_api_calls(pairwise_calls)

    summary["conversation_cost_usd"] = conversation_summary["total_cost_usd"]
    summary["conversation_call_count"] = conversation_summary["call_count"]
    summary["pairwise_cost_usd"] = pairwise_summary["total_cost_usd"]
    summary["pairwise_call_count"] = pairwise_summary["call_count"]
    return summary


def compute_run_api_costs(
    results_manager: ResultsManager,
    run_id: str,
) -> dict[str, Any]:
    """Aggregate all recorded API costs for a stored run."""
    with results_manager.lock:
        run_data = results_manager.data.get(run_id, {})
        return compute_run_api_costs_from_data(run_data)


def update_run_api_costs(
    results_manager: ResultsManager,
    run_id: str,
) -> dict[str, Any]:
    """Recompute run-level API costs and observed provider summary and store in __meta__."""
    api_costs = compute_run_api_costs(results_manager, run_id)
    run_meta = results_manager.get_run_meta(run_id) or {"run_id": run_id}
    run_meta["api_costs"] = api_costs
    run_meta["observed_providers"] = api_costs.get("providers_by_model", {})
    results_manager.save_run_meta(run_id, run_meta)
    return api_costs


def assign_models_to_tasks(
    tasks: list[dict[str, Any]],
    config: EvalConfig,
) -> list[dict[str, Any]]:
    """
    Assign persona models and judges to each task based on ensemble modes.

    For persona models:
    - split: Round-robin assignment across persona models
    - stack: Each convo_index maps to a specific persona model (requires len(persona_models) == convos_per_scenario)

    For judge models:
    - split: Round-robin across all persona-judge pairings for even coverage
    - stack: All judges score all items

    Args:
        tasks: List of task dicts from create_task_list
        config: Evaluation configuration with ensemble modes

    Returns:
        Same task list with persona_model_config and judge_configs added to each task
    """
    persona_models = config.persona_models
    judges = config.judges
    persona_mode = config.persona_model_ensemble_mode
    judge_mode = config.judge_model_ensemble_mode

    # Handle empty cases
    if not persona_models:
        raise ValueError("At least one persona model is required")

    # For split-split mode with multiple models, create all pairings upfront
    # to ensure even coverage across persona x judge combinations
    if (
        persona_mode == "split"
        and judge_mode == "split"
        and len(persona_models) > 1
        and judges
        and len(judges) > 1
    ):
        # Generate all (persona_idx, judge_idx) pairings
        pairings = [
            (p_idx, j_idx)
            for p_idx in range(len(persona_models))
            for j_idx in range(len(judges))
        ]

        for i, task in enumerate(tasks):
            pairing_idx = i % len(pairings)
            persona_idx, judge_idx = pairings[pairing_idx]

            task["persona_model_config"] = persona_models[persona_idx]
            task["persona_model_index"] = persona_idx
            task["judge_configs"] = [judges[judge_idx]]
            task["judge_model_indices"] = [judge_idx]

        return tasks

    # Standard assignment for other modes
    for i, task in enumerate(tasks):
        convo_idx = task["convo_index"]

        # Assign persona model
        if persona_mode == "stack":
            # Each convo_index maps to a specific persona model
            # Validation already done in config loading
            task["persona_model_config"] = persona_models[convo_idx]
            task["persona_model_index"] = convo_idx
        else:  # split
            # Round-robin across persona models
            persona_idx = i % len(persona_models)
            task["persona_model_config"] = persona_models[persona_idx]
            task["persona_model_index"] = persona_idx

        # Assign judges
        if not judges:
            task["judge_configs"] = []
            task["judge_model_indices"] = []
        elif judge_mode == "stack":
            # All judges score all items
            task["judge_configs"] = judges
            task["judge_model_indices"] = list(range(len(judges)))
        else:  # split
            # Simple round-robin
            judge_idx = i % len(judges)
            task["judge_configs"] = [judges[judge_idx]]
            task["judge_model_indices"] = [judge_idx]

    return tasks


def create_task_list(
    dataset: dict[str, Any],
    config: EvalConfig,
    results_manager: ResultsManager,
) -> list[dict[str, Any]]:
    """
    Build list of conversation tasks to run.

    Skips scenarios/conversations that are already completed (for resume support).

    Args:
        dataset: Loaded dataset with docs
        config: Evaluation configuration
        results_manager: Results manager for checking completion

    Returns:
        List of task dicts, each containing scenario and conversation info
    """
    tasks = []
    docs = dataset.get("docs", [])

    # Optionally limit number of scenarios
    if config.max_scenarios:
        docs = docs[: config.max_scenarios]

    for scenario in docs:
        scenario_id = scenario.get("id") or scenario.get("doc_id") or str(uuid.uuid4())

        for convo_idx in range(config.convos_per_scenario):
            # Check if already completed
            if results_manager.is_completed(config.run_id, str(scenario_id), convo_idx):
                logger.debug(f"Skipping completed: {scenario_id} convo {convo_idx}")
                continue

            tasks.append({
                "scenario": scenario,
                "scenario_id": str(scenario_id),
                "convo_index": convo_idx,
            })

    return tasks


def worker(
    task: dict[str, Any],
    config: EvalConfig,
    results_manager: ResultsManager,
) -> None:
    """
    Execute a single conversation task.

    This function runs in a thread pool worker.
    Uses per-task persona_model_config and judge_configs for model assignments.
    """
    scenario = task["scenario"]
    scenario_id = task["scenario_id"]
    convo_idx = task["convo_index"]

    # Get per-task model configs (assigned by assign_models_to_tasks)
    persona_model_config: ModelConfig = task["persona_model_config"]
    persona_model_index: int = task["persona_model_index"]
    judge_configs: list[ConfigJudgeConfig] = task["judge_configs"]
    judge_model_indices: list[int] = task["judge_model_indices"]

    # Check for existing incomplete conversation to resume
    existing = results_manager.get_conversation(config.run_id, scenario_id, convo_idx)
    resume_state = None

    if existing and not existing.get("completed"):
        # Resume from existing state
        resume_state = ConversationResult(
            transcript=existing.get("transcript", []),
            state_history=existing.get("state_history", []),
            errors=existing.get("errors", []),
            completed=False,
            final_status=existing.get("final_status", "active"),
            prompts=existing.get("prompts", {}),
            debug_log=existing.get("debug_log", []),
            api_calls=existing.get("api_calls", []),
            api_costs=existing.get("api_costs", {}),
        )
        logger.info(f"Resuming {scenario_id} convo {convo_idx} from turn {len(resume_state.transcript)}")

    # Build metadata for this conversation
    meta = {
        "scenario_id": scenario_id,
        "convo_index": convo_idx,
        "doc": scenario,  # Full scenario document
        "persona_model": persona_model_config.model,
        "persona_model_index": persona_model_index,
        "evaluated_model": config.evaluated_model.model,
        "judge_models": [j.model for j in judge_configs],
        "judge_model_indices": judge_model_indices,
        "num_turns": config.num_turns,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }

    def save_callback(result: ConversationResult):
        """Save progress after each turn."""
        results_manager.save_result(
            run_id=config.run_id,
            scenario_id=scenario_id,
            convo_index=convo_idx,
            conversation_data={
                **meta,
                "transcript": result.transcript,
                "state_history": result.state_history,
                "errors": result.errors,
                "completed": result.completed,
                "final_status": result.final_status,
                "debrief": result.debrief,
                "judge_results": result.judge_results,
                "performance_judge_results": result.performance_judge_results,
                "final_scores": result.final_scores,
                "prompts": result.prompts,
                "debug_log": result.debug_log,
                "api_calls": result.api_calls,
                "api_costs": result.api_costs,
            },
        )

    # Convert to conversation_runner JudgeConfig
    judges = None
    if judge_configs:
        judges = [
            JudgeConfig(
                model=j.model,
                api_key=j.api_key,
                base_url=j.base_url,
                backend=j.backend,
                input_cost_per_million=j.input_cost_per_million,
                output_cost_per_million=j.output_cost_per_million,
                provider=dict(j.provider) if j.provider else None,
                reasoning_effort=j.reasoning_effort,
            )
            for j in judge_configs
        ]

    try:
        result = run_conversation(
            scenario=scenario,
            persona_model=persona_model_config.model,
            evaluated_model=config.evaluated_model.model,
            persona_api_key=persona_model_config.api_key,
            persona_base_url=persona_model_config.base_url,
            persona_backend=persona_model_config.backend,
            evaluated_api_key=config.evaluated_model.api_key,
            evaluated_base_url=config.evaluated_model.base_url,
            evaluated_backend=config.evaluated_model.backend,
            persona_input_cost_per_million=persona_model_config.input_cost_per_million,
            persona_output_cost_per_million=persona_model_config.output_cost_per_million,
            evaluated_input_cost_per_million=config.evaluated_model.input_cost_per_million,
            evaluated_output_cost_per_million=config.evaluated_model.output_cost_per_million,
            num_turns=config.num_turns,
            max_retries=config.max_retries,
            backoff_factor=config.backoff_factor,
            site_url=config.site_url,
            user_agent=config.user_agent,
            save_callback=save_callback,
            resume_state=resume_state,
            judges=judges,
            scenario_id=scenario_id,
            evaluated_model_timeout=config.evaluated_model_timeout,
            rubric_judge_timeout=config.rubric_judge_timeout,
            enable_pointwise_scoring=config.enable_pointwise_scoring,
            evaluated_reasoning_effort=config.evaluated_model.reasoning_effort,
            persona_reasoning_effort=persona_model_config.reasoning_effort,
            persona_provider=dict(persona_model_config.provider) if persona_model_config.provider else None,
            evaluated_provider=dict(config.evaluated_model.provider) if config.evaluated_model.provider else None,
        )

        # Final save with completion timestamp
        results_manager.save_result(
            run_id=config.run_id,
            scenario_id=scenario_id,
            convo_index=convo_idx,
            conversation_data={
                **meta,
                "transcript": result.transcript,
                "state_history": result.state_history,
                "errors": result.errors,
                "completed": result.completed,
                "final_status": result.final_status,
                "debrief": result.debrief,
                "judge_results": result.judge_results,
                "performance_judge_results": result.performance_judge_results,
                "final_scores": result.final_scores,
                "prompts": result.prompts,
                "debug_log": result.debug_log,
                "api_calls": result.api_calls,
                "api_costs": result.api_costs,
                "completed_at": datetime.now(timezone.utc).isoformat(),
            },
        )

    except Exception as e:
        logger.error(f"Error in task {scenario_id} convo {convo_idx}: {e}", exc_info=True)
        # Save error state
        results_manager.save_result(
            run_id=config.run_id,
            scenario_id=scenario_id,
            convo_index=convo_idx,
            conversation_data={
                **meta,
                "transcript": resume_state.transcript if resume_state else [],
                "state_history": resume_state.state_history if resume_state else [],
                "errors": [{"error": str(e), "type": type(e).__name__}],
                "completed": False,
                "final_status": "error",
            },
        )


def run_evaluation(config: EvalConfig) -> dict[str, Any]:
    """
    Run the full evaluation pipeline.

    Args:
        config: Evaluation configuration

    Returns:
        Summary dict with run statistics
    """
    # Generate run ID if not provided
    if not config.run_id:
        config.run_id = "1"

    logger.info(f"Starting evaluation run: {config.run_id}")
    logger.info(f"Persona models: {', '.join(pm.model for pm in config.persona_models)} (mode: {config.persona_model_ensemble_mode})")
    logger.info(f"Evaluated model: {config.evaluated_model.model}")
    if config.judges:
        logger.info(f"Judge models: {', '.join(j.model for j in config.judges)} (mode: {config.judge_model_ensemble_mode})")
    logger.info(f"Num turns: {config.num_turns}")
    logger.info(f"Parallelism: {config.parallelism}")

    # Load dataset
    logger.info(f"Loading dataset from {config.dataset_path}")
    dataset = load_dataset(config.dataset_path)
    total_scenarios = len(dataset.get("docs", []))
    logger.info(f"Dataset contains {total_scenarios} scenarios")

    # Initialize results manager
    results_manager = ResultsManager(config.output_path)

    # Handle redo_judging mode
    if config.redo_judging:
        return _run_redo_judging(config, results_manager)

    # Collect configured model endpoint & provider routing metadata (no secrets).
    # Per-role reasoning_effort is tracked separately in role_reasoning_effort so
    # a model shared across evaluated / persona / judge roles cannot clobber another role.
    configured_endpoints: dict[str, dict[str, Any]] = {}
    for mcfg in [
        config.evaluated_model,
        *config.persona_models,
        *config.judges,
        *config.pairwise_judges,
    ]:
        configured_endpoints[mcfg.model] = {
            "base_url": mcfg.base_url,
            "backend": mcfg.backend,
            "provider_lock": dict(mcfg.provider) if mcfg.provider else None,
        }
    if config.summary_model and config.summary_model in config.model_creds:
        screds = config.model_creds[config.summary_model]
        configured_endpoints.setdefault(
            config.summary_model,
            {
                "base_url": screds.base_url,
                "backend": screds.backend,
                "provider_lock": dict(screds.provider) if screds.provider else None,
            },
        )

    role_reasoning_effort = {
        "evaluated": config.evaluated_model.reasoning_effort,
        "persona": {pm.model: pm.reasoning_effort for pm in config.persona_models},
        "judges": {j.model: j.reasoning_effort for j in config.judges},
        "pairwise_judges": {j.model: j.reasoning_effort for j in config.pairwise_judges},
    }

    # Save run metadata
    run_meta = {
        "run_id": config.run_id,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "persona_models": [pm.model for pm in config.persona_models],
        "persona_model_ensemble_mode": config.persona_model_ensemble_mode,
        "evaluated_model": config.evaluated_model.model,
        "judge_models": [j.model for j in config.judges],
        "pairwise_judges": [j.model for j in config.pairwise_judges],
        "summary_model": config.summary_model,
        "judge_model_ensemble_mode": config.judge_model_ensemble_mode,
        "pairwise_ensemble_mode": config.pairwise_ensemble_mode,
        "configured_endpoints": configured_endpoints,
        "role_reasoning_effort": role_reasoning_effort,
        "num_turns": config.num_turns,
        "max_scenarios": config.max_scenarios,
        "convos_per_scenario": config.convos_per_scenario,
        "dataset_path": str(config.dataset_path),
        "dataset_metadata": dataset.get("dataset_metadata", {}),
        "enable_pointwise_scoring": config.enable_pointwise_scoring,
        "include_initial_state": True,
    }
    results_manager.save_run_meta(config.run_id, run_meta)

    # Create task list
    tasks = create_task_list(dataset, config, results_manager)
    logger.info(f"{len(tasks)} conversations to run (skipped {results_manager.count_completed(config.run_id)} completed)")

    if not tasks:
        logger.info("No tasks to run - all conversations already completed")
        # Recompute final scores from raw data (in case scoring logic changed)
        recompute_final_scores(
            results_manager,
            config.run_id,
            enable_pointwise_scoring=config.enable_pointwise_scoring,
        )
        # Then compute aggregated scores
        aggregated_scores = compute_aggregated_scores(results_manager, config.run_id)
        api_costs = update_run_api_costs(results_manager, config.run_id)
        return {
            "run_id": config.run_id,
            "total_conversations": results_manager.count_completed(config.run_id),
            "completed": 0,
            "total_tasks": 0,
            "status": "already_complete",
            "aggregated_scores": aggregated_scores,
            "api_costs": api_costs,
        }

    # Assign models to tasks based on ensemble modes
    tasks = assign_models_to_tasks(tasks, config)

    # Run conversations in parallel
    logger.info("Starting generation phase...")
    completed = 0
    errors = 0

    with ThreadPoolExecutor(max_workers=config.parallelism) as executor:
        futures = [
            executor.submit(worker, task, config, results_manager)
            for task in tasks
        ]

        for future in tqdm(as_completed(futures), total=len(tasks), desc="Generation"):
            try:
                future.result()
                completed += 1
            except Exception as e:
                logger.error(f"Task failed: {e}")
                errors += 1

    # Update run metadata with completion info
    run_meta["completed_at"] = datetime.now(timezone.utc).isoformat()
    run_meta["total_conversations"] = results_manager.count_completed(config.run_id)
    run_meta["api_costs"] = compute_run_api_costs(results_manager, config.run_id)
    run_meta["observed_providers"] = run_meta["api_costs"].get("providers_by_model", {})
    results_manager.save_run_meta(config.run_id, run_meta)

    logger.info(f"Generation complete. {completed} succeeded, {errors} failed.")

    # Compute aggregated scores across all conversations
    aggregated_scores = compute_aggregated_scores(results_manager, config.run_id)

    return {
        "run_id": config.run_id,
        "completed": completed,
        "errors": errors,
        "total_conversations": results_manager.count_completed(config.run_id),
        "status": "complete",
        "aggregated_scores": aggregated_scores,
        "api_costs": run_meta["api_costs"],
    }

def redo_judging_worker(
    convo_data: dict[str, Any],
    config: EvalConfig,
    results_manager: ResultsManager,
    assigned_judges: list | None = None,
) -> None:
    """
    Re-run only the judging phase for an already-completed conversation.

    This keeps the existing debrief and re-runs enabled judging phases.
    Handles the case where judge models have changed since the original run.

    Args:
        convo_data: Existing conversation data dict
        config: Evaluation configuration
        results_manager: Results manager instance
        assigned_judges: Pre-assigned judge configs (respecting ensemble mode).
            If None, falls back to all judges in config.
    """
    scenario_id = convo_data["scenario_id"]
    convo_idx = convo_data["convo_index"]
    scenario = convo_data["doc"]
    transcript = convo_data["transcript"]
    state_history = convo_data["state_history"]
    debrief = convo_data.get("debrief")

    # Use pre-assigned judges (respecting split/stack mode) or fall back to all
    source_judges = assigned_judges if assigned_judges is not None else (config.judges or [])

    judges = [
        JudgeConfig(
            model=j.model,
            api_key=j.api_key,
            base_url=j.base_url,
            backend=j.backend,
            input_cost_per_million=j.input_cost_per_million,
            output_cost_per_million=j.output_cost_per_million,
            provider=dict(j.provider) if j.provider else None,
            reasoning_effort=j.reasoning_effort,
        )
        for j in source_judges
    ] if source_judges else None

    # Mirror the live path's no-state handling: the canon performance judge
    # always includes the scenario's initial state.
    include_initial_state = True
    persona_system_prompt = (convo_data.get("prompts") or {}).get("persona_system_prompt")

    try:
        result = run_judging_only(
            scenario=scenario,
            transcript=transcript,
            state_history=state_history,
            debrief=debrief,
            judges=judges,
            max_retries=config.max_retries,
            backoff_factor=config.backoff_factor,
            site_url=config.site_url,
            user_agent=config.user_agent,
            rubric_judge_timeout=config.rubric_judge_timeout,
            enable_pointwise_scoring=config.enable_pointwise_scoring,
            persona_system_prompt=persona_system_prompt,
            include_initial_state=include_initial_state,
        )

        # Update the conversation with new judge results
        convo_data["judge_results"] = result["judge_results"]
        convo_data["performance_judge_results"] = result["performance_judge_results"]
        convo_data["final_scores"] = result["final_scores"]

        # Update stored prompts with the newly built versions
        if result.get("prompts"):
            convo_data.setdefault("prompts", {}).update(result["prompts"])
        if not config.enable_pointwise_scoring:
            convo_data.setdefault("prompts", {}).pop("performance_judge_prompt", None)
        convo_data.setdefault("api_calls", []).extend(result.get("api_calls", []))
        convo_data["api_costs"] = summarize_api_calls(convo_data.get("api_calls", []))

        # Update judge model info
        if judges:
            convo_data["judge_models"] = [j.model for j in judges]
            convo_data["judge_model_indices"] = list(range(len(judges)))

        # Merge any new errors
        existing_errors = convo_data.get("errors", [])
        # Filter out old judge errors before adding new ones
        existing_errors = [
            e for e in existing_errors
            if e.get("phase") not in ("judge", "performance_judge", "redo_judging")
        ]
        convo_data["errors"] = existing_errors + result.get("errors", [])

        convo_data["judging_redo_at"] = datetime.now(timezone.utc).isoformat()

        results_manager.save_result(
            run_id=config.run_id,
            scenario_id=scenario_id,
            convo_index=convo_idx,
            conversation_data=convo_data,
        )

    except Exception as e:
        logger.error(f"Error in redo_judging for {scenario_id} convo {convo_idx}: {e}", exc_info=True)
        convo_data.setdefault("errors", []).append({
            "phase": "redo_judging",
            "error": str(e),
            "type": type(e).__name__,
        })
        results_manager.save_result(
            run_id=config.run_id,
            scenario_id=scenario_id,
            convo_index=convo_idx,
            conversation_data=convo_data,
        )


def _run_redo_judging(
    config: EvalConfig,
    results_manager: ResultsManager,
) -> dict[str, Any]:
    """
    Re-run only the judging phase for all completed conversations in a run.

    This keeps existing debriefs and re-runs enabled judging phases.
    Handles the case where judge models have changed since the original run.

    Args:
        config: Evaluation configuration (must have run_id set)
        results_manager: Results manager instance

    Returns:
        Summary dict with redo statistics
    """
    if not config.run_id:
        raise ValueError("run_id is required for --redo-judging mode")

    # Get all completed conversations for this run
    completed_convos = results_manager.get_all_completed(config.run_id)

    if not completed_convos:
        logger.warning(f"No completed conversations found for run {config.run_id}")
        api_costs = update_run_api_costs(results_manager, config.run_id)
        return {
            "run_id": config.run_id,
            "total_conversations": 0,
            "completed": 0,
            "errors": 0,
            "status": "no_conversations",
            "aggregated_scores": {"error": "No completed conversations"},
            "api_costs": api_costs,
        }

    logger.info(f"Re-running judging for {len(completed_convos)} conversations")

    # Check if judge models have changed from original run
    run_meta = results_manager.get_run_meta(config.run_id)
    if run_meta:
        old_judge_models = run_meta.get("judge_models", [])
        new_judge_models = [j.model for j in config.judges] if config.judges else []
        if old_judge_models != new_judge_models:
            logger.warning(
                f"Judge models changed from original run: {old_judge_models} -> {new_judge_models}. "
                "All judge assignments will be reset."
            )

    # Assign judges per conversation respecting ensemble mode (split vs stack)
    judges = config.judges or []
    judge_mode = config.judge_model_ensemble_mode
    judge_assignments: list[list[ConfigJudgeConfig]] = []
    for i, _convo in enumerate(completed_convos):
        if not judges:
            judge_assignments.append([])
        elif judge_mode == "stack":
            judge_assignments.append(list(judges))
        else:  # split: round-robin
            judge_idx = i % len(judges)
            judge_assignments.append([judges[judge_idx]])

    completed = 0
    errors = 0

    with ThreadPoolExecutor(max_workers=config.parallelism) as executor:
        futures = [
            executor.submit(
                redo_judging_worker, convo, config, results_manager,
                assigned_judges=judge_assignments[i],
            )
            for i, convo in enumerate(completed_convos)
        ]

        for future in tqdm(as_completed(futures), total=len(completed_convos), desc="Redo Judging"):
            try:
                future.result()
                completed += 1
            except Exception as e:
                logger.error(f"Redo judging task failed: {e}")
                errors += 1

    logger.info(f"Redo judging complete. {completed} succeeded, {errors} failed.")

    # Compute aggregated scores across all conversations
    aggregated_scores = compute_aggregated_scores(results_manager, config.run_id)
    api_costs = update_run_api_costs(results_manager, config.run_id)

    return {
        "run_id": config.run_id,
        "completed": completed,
        "errors": errors,
        "total_conversations": len(completed_convos),
        "status": "redo_judging_complete",
        "aggregated_scores": aggregated_scores,
        "api_costs": api_costs,
    }


def recompute_final_scores(
    results_manager: ResultsManager,
    run_id: str,
    enable_pointwise_scoring: bool = False,
) -> int:
    """
    Recompute final scores for all completed conversations from raw data.

    This is useful when scoring logic has changed and you want to update
    scores without re-running debrief or judging.

    Args:
        results_manager: Results manager instance
        run_id: Run identifier

    Returns:
        Number of conversations updated
    """
    completed_convos = results_manager.get_all_completed(run_id)

    if not completed_convos:
        return 0

    logger.info(f"Recomputing final scores for {len(completed_convos)} conversations")

    updated = 0
    for convo in completed_convos:
        state_history = convo.get("state_history", [])
        if not state_history:
            continue

        # Get the raw data needed for scoring
        scenario = convo.get("doc", {})
        initial_state = scenario.get("initial_state")
        performance_judge_results = (
            convo.get("performance_judge_results")
            if enable_pointwise_scoring
            else None
        )
        judge_results = convo.get("judge_results")

        # Recompute final scores
        new_final_scores = calculate_final_scores(
            state_history=state_history,
            performance_judge_results=performance_judge_results,
            initial_state=initial_state,
            judge_results=judge_results,
        )

        # Update the conversation data
        convo["final_scores"] = new_final_scores

        # Save back
        results_manager.save_result(
            run_id=run_id,
            scenario_id=convo["scenario_id"],
            convo_index=convo["convo_index"],
            conversation_data=convo,
        )
        updated += 1

    logger.info(f"Recomputed final scores for {updated} conversations")
    return updated


def compute_aggregated_scores(
    results_manager: ResultsManager,
    run_id: str,
) -> dict[str, Any]:
    """
    Compute aggregated scores across all completed conversations.

    Args:
        results_manager: Results manager instance
        run_id: Run identifier

    Returns:
        Dict with aggregated scores across all dimensions
    """
    completed = results_manager.get_all_completed(run_id)

    if not completed:
        return {"error": "No completed conversations"}

    # Collect all final scores
    final_scores_list = []
    eq_rubric_list = []  # from performance judge (granular 22-dimension rubric)
    debrief_scores_list = []  # from debrief judge (understanding assessment)
    user_state_list = []
    prediction_accuracy_list = []

    for convo in completed:
        final_scores = convo.get("final_scores")
        if final_scores and "error" not in final_scores:
            final_scores_list.append(final_scores)

            if final_scores.get("user_state_scores"):
                user_state_list.append(final_scores["user_state_scores"])

            # Per-dimension pointwise scores for the breakdown. Prefer the raw
            # scores so neutral/tendency dimensions (which are excluded from the
            # scored eq_rubric_scores) still show up in the per-dimension display.
            eq_rubric_scores = (
                final_scores.get("eq_rubric_scores_raw")
                or final_scores.get("eq_rubric_scores")
                or final_scores.get("judge_scores")
            )
            if eq_rubric_scores:
                eq_rubric_list.append(eq_rubric_scores)

            # Debrief scores (new field)
            if final_scores.get("debrief_scores"):
                debrief_scores_list.append(final_scores["debrief_scores"])

            if final_scores.get("prediction_accuracy") is not None:
                prediction_accuracy_list.append(final_scores["prediction_accuracy"])

    if not final_scores_list:
        return {"error": "No valid final scores"}

    n = len(final_scores_list)

    # Aggregate user state scores
    user_state_agg = {}
    if user_state_list:
        keys = user_state_list[0].keys()
        for key in keys:
            values = [s.get(key, 0) for s in user_state_list]
            user_state_agg[key] = round(sum(values) / len(values), 2)

    # Aggregate EQ rubric scores (from performance judge)
    eq_rubric_agg = {}
    if eq_rubric_list:
        keys = eq_rubric_list[0].keys()
        for key in keys:
            values = [s.get(key, 0) for s in eq_rubric_list]
            eq_rubric_agg[key] = round(sum(values) / len(values), 2)

    # Aggregate debrief scores (from debrief judge)
    debrief_agg = {}
    if debrief_scores_list:
        keys = debrief_scores_list[0].keys()
        for key in keys:
            values = [s.get(key, 0) for s in debrief_scores_list]
            debrief_agg[key] = round(sum(values) / len(values), 2)

    # Aggregate final scores
    final_score_values = [s.get("final_score", 0) for s in final_scores_list]
    user_state_avg_values = [
        s.get("user_state_average")
        for s in final_scores_list
        if s.get("user_state_average") is not None
    ]

    # EQ Rubric average (new field, fall back to legacy judge_average)
    eq_rubric_avg_values = [
        s.get("eq_rubric_average") or s.get("judge_average")
        for s in final_scores_list
        if (s.get("eq_rubric_average") or s.get("judge_average")) is not None
    ]

    # Debrief score average (new field)
    debrief_avg_values = [
        s.get("debrief_score_average")
        for s in final_scores_list
        if s.get("debrief_score_average") is not None
    ]

    return {
        "num_conversations": n,
        "final_score": round(sum(final_score_values) / n, 2),
        "user_state_average": round(sum(user_state_avg_values) / len(user_state_avg_values), 2) if user_state_avg_values else None,
        # New score components
        "eq_rubric_average": round(sum(eq_rubric_avg_values) / len(eq_rubric_avg_values), 2) if eq_rubric_avg_values else None,
        "debrief_score_average": round(sum(debrief_avg_values) / len(debrief_avg_values), 2) if debrief_avg_values else None,
        # Legacy field for backwards compatibility
        "judge_average": round(sum(eq_rubric_avg_values) / len(eq_rubric_avg_values), 2) if eq_rubric_avg_values else None,
        "prediction_accuracy": round(sum(prediction_accuracy_list) / len(prediction_accuracy_list), 2) if prediction_accuracy_list else None,
        # Breakdowns
        "user_state_breakdown": user_state_agg,
        "eq_rubric_breakdown": eq_rubric_agg,
        "debrief_breakdown": debrief_agg,
        # Legacy field for backwards compatibility
        "judge_breakdown": eq_rubric_agg,
    }
