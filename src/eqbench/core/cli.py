"""Command-line interface for EQ-Bench evaluation."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from eqbench.core.config import load_config
from eqbench.core.results_manager import ResultsManager
from eqbench.core.runner import run_evaluation, update_run_api_costs
from eqbench.schema.persona import PersonaState


def setup_logging(verbose: bool = False) -> None:
    """Configure logging for the CLI."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def print_score_summary(result: dict, config) -> None:
    """Print a nice-looking score summary to the console."""
    scores = result.get("aggregated_scores", {})

    print("\n")
    print("=" * 70)
    print("                       EVALUATION COMPLETE")
    print("=" * 70)
    print(f"  Run ID:              {result['run_id']}")
    print(f"  Evaluated Model:     {config.evaluated_model.model}")
    print(f"  Persona Models:      {', '.join(pm.model for pm in config.persona_models)}")
    print(f"  Conversations:       {result.get('total_conversations', 0)}")
    if result.get('errors', 0) > 0:
        print(f"  Errors:              {result['errors']}")
    print("-" * 70)

    if "error" in scores:
        print(f"  Scores:              {scores['error']}")
    else:
        # Main score with visual bar
        final_score = scores.get("final_score", 0)
        bar = _score_bar(final_score, 10)
        print(f"\n  FINAL SCORE:         {final_score:.2f}/10  {bar}")
        print()

        # Component averages. The final scorer normalizes over available components.
        # The pointwise rubric is intentionally omitted here: its dimensions are
        # neutral behavioral tendencies, so an aggregate score is not meaningful.
        # The per-dimension breakdown is shown further below instead.
        user_avg = scores.get("user_state_average")
        debrief_avg = scores.get("debrief_score_average")

        print("  Score Components:")
        if user_avg is not None:
            bar = _score_bar(user_avg, 10)
            print(f"    User State Avg:          {user_avg:.2f}/10  {bar}")
        if debrief_avg is not None:
            bar = _score_bar(debrief_avg, 10)
            print(f"    Debrief Score:           {debrief_avg:.2f}/10  {bar}")

        # User state breakdown
        user_breakdown = scores.get("user_state_breakdown", {})
        if user_breakdown:
            print("\n  " + "-" * 40)
            print("  PERSONA STATE BREAKDOWN")
            print("  " + "-" * 40)
            # Build display order dynamically from PersonaState schema
            # Positive fields first (as-is), then negative fields (inverted)
            display_order = []
            for field_name in PersonaState.positive_fields():
                label = field_name.replace("_", " ").title()
                display_order.append((field_name, label))
            for field_name in PersonaState.negative_fields():
                key = f"{field_name}_inverted"
                label = f"{field_name.replace('_', ' ').title()} (inverted)"
                display_order.append((key, label))
            # Also add neutral fields if present
            for field_name in PersonaState.neutral_fields():
                label = field_name.replace("_", " ").title()
                display_order.append((field_name, label))

            for key, label in display_order:
                if key in user_breakdown:
                    val = user_breakdown[key]
                    bar = _score_bar(val, 10)
                    print(f"    {label:<26} {val:>5.2f}  {bar}")

        # Debrief breakdown (understanding assessment)
        debrief_breakdown = scores.get("debrief_breakdown", {})
        if debrief_breakdown:
            print("\n  " + "-" * 40)
            print("  DEBRIEF SCORE BREAKDOWN")
            print("  " + "-" * 40)
            debrief_order = [
                ("personality_insight", "Personality Insight"),
                ("core_issue_insight", "Core Issue Insight"),
                ("emotional_attunement", "Emotional Attunement"),
                ("overall_understanding", "Overall Understanding"),
            ]
            for key, label in debrief_order:
                if key in debrief_breakdown:
                    val = debrief_breakdown[key]
                    bar = _score_bar(val, 10)
                    print(f"    {label:<26} {val:>5.2f}  {bar}")

        # Pointwise rubric breakdown (from performance judge)
        eq_rubric_breakdown = scores.get("eq_rubric_breakdown", {}) or scores.get("judge_breakdown", {})
        if eq_rubric_breakdown:
            print("\n  " + "-" * 40)
            print("  POINTWISE RUBRIC BREAKDOWN")
            print("  " + "-" * 40)
            # Display all keys in the breakdown, sorted for consistency
            for key in sorted(eq_rubric_breakdown.keys()):
                val = eq_rubric_breakdown[key]
                if not isinstance(val, (int, float)):
                    continue
                # Convert snake_case to Title Case for display
                label = key.replace("_", " ").title()
                bar = _score_bar(val, 10)
                print(f"    {label:<30} {val:>5.2f}  {bar}")

    print("\n" + "-" * 70)
    print(f"  Results saved to: {config.output_path}")
    print("=" * 70)
    print()


def print_api_cost_summary(api_costs: dict | None) -> None:
    """Print a concise API cost summary."""
    if not api_costs:
        return

    total = api_costs.get("total_cost_usd", 0.0) or 0.0
    conversation = api_costs.get("conversation_cost_usd", 0.0) or 0.0
    pairwise = api_costs.get("pairwise_cost_usd", 0.0) or 0.0
    call_count = api_costs.get("call_count", 0) or 0
    unpriced = api_costs.get("unpriced_call_count", 0) or 0

    print("\n" + "=" * 70)
    print("                       API COST SUMMARY")
    print("=" * 70)
    print(f"  Total API Cost:      ${total:.6f}")
    print(f"  Conversation Cost:   ${conversation:.6f}")
    print(f"  Pairwise Cost:       ${pairwise:.6f}")
    print(f"  API Calls:           {call_count}")
    if unpriced:
        print(f"  Unpriced Calls:      {unpriced}")
    print("=" * 70)
    print()


def _score_bar(value: float, max_val: float, width: int = 20) -> str:
    """Generate a visual progress bar for a score."""
    if max_val <= 0:
        return ""
    ratio = min(max(value / max_val, 0), 1)
    filled = int(ratio * width)
    empty = width - filled

    # Color coding based on score
    if ratio >= 0.7:
        color_start, color_end = "\033[92m", "\033[0m"  # Green
    elif ratio >= 0.4:
        color_start, color_end = "\033[93m", "\033[0m"  # Yellow
    else:
        color_start, color_end = "\033[91m", "\033[0m"  # Red

    bar = f"{color_start}{'█' * filled}{'░' * empty}{color_end}"
    return f"[{bar}]"


def run_summary_only(args) -> int:
    """Standalone summary stage that doesn't need persona/evaluated model config.

    Reads ``model_creds`` and summary settings straight from config.yaml so the
    summariser can be (re)run over existing results without a full eval setup.
    """
    from eqbench.analysis.model_summary import SummaryModelConfig, run_summary_stage
    from eqbench.core.config import _find_config_file, _load_model_creds, load_yaml_config

    config_path = _find_config_file(Path(args.config) if args.config else None)
    if config_path is None:
        logging.error("No config.yaml found for --summary-only")
        return 1
    yaml_config = load_yaml_config(config_path)
    model_creds = _load_model_creds(yaml_config)

    summary_id = args.summary_model or yaml_config.get("summary_model", "google/gemini-3.1-pro-preview")
    if summary_id not in model_creds:
        logging.error(f"[Summary] No credentials for summary model '{summary_id}' in model_creds")
        return 1
    creds = model_creds[summary_id]
    summary_cfg = SummaryModelConfig(
        model=summary_id,
        api_key=creds.api_key,
        base_url=creds.base_url,
        backend=creds.backend,
        input_cost_per_million=creds.input_cost_per_million,
        output_cost_per_million=creds.output_cost_per_million,
        provider=creds.provider,
    )
    results_dir = args.results_dir or (args.output.parent if args.output else Path("results"))
    max_transcripts = yaml_config.get("summary_max_transcripts", 20)
    summary_parallelism = int(yaml_config.get("summary_parallelism", 0))
    logging.info(f"[Summary] Generating model tendency summaries with {summary_id}...")
    run_summary_stage(
        results_dir=results_dir,
        summary_cfg=summary_cfg,
        max_transcripts=max_transcripts,
        only_model=None,
        force=args.redo_summary,
        max_workers=summary_parallelism,
    )
    return 0


def run_model_summary_stage(config, results_dir: Path, force: bool = False,
                            only_current_model: bool = False) -> None:
    """Run the model tendency summary stage (resumable, gated by config).

    Builds the summariser endpoint from the configured ``summary_model`` id via
    the shared ``model_creds`` table, then summarises every result file that is
    missing a current summary. ``only_current_model`` restricts to the model
    just evaluated; ``force`` regenerates regardless of cache.
    """
    from eqbench.analysis.model_summary import SummaryModelConfig, run_summary_stage
    from eqbench.core.config import ModelConfig

    summary_id = config.summary_model
    try:
        endpoint = ModelConfig.from_model_id(summary_id, config.model_creds)
    except ValueError as e:
        logging.error(f"[Summary] Cannot run summary stage: {e}")
        return

    summary_cfg = SummaryModelConfig(
        model=endpoint.model,
        api_key=endpoint.api_key,
        base_url=endpoint.base_url,
        backend=endpoint.backend,
        input_cost_per_million=endpoint.input_cost_per_million,
        output_cost_per_million=endpoint.output_cost_per_million,
        provider=endpoint.provider,
    )

    only_model = config.evaluated_model.model if only_current_model else None
    logging.info(f"[Summary] Generating model tendency summaries with {summary_id}...")
    run_summary_stage(
        results_dir=results_dir,
        summary_cfg=summary_cfg,
        max_transcripts=config.summary_max_transcripts,
        only_model=only_model,
        force=force,
        max_workers=config.parallelism,
    )


def main() -> int:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="EQ-Bench: Dynamic User Model Evaluation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Model configuration
    parser.add_argument(
        "--persona-models",
        default=None,
        help="Comma-separated list of persona model IDs (overrides config.yaml)",
    )
    parser.add_argument(
        "--evaluated-model",
        default=None,
        help="Model ID for evaluated assistant (overrides config.yaml)",
    )
    parser.add_argument(
        "--pointwise-judges",
        dest="pointwise_judges",
        default=None,
        help="Comma-separated list of pointwise judge models (overrides config.yaml)",
    )

    # Ensemble modes
    parser.add_argument(
        "--persona-model-ensemble-mode",
        choices=["split", "stack"],
        default="split",
        help="Ensemble mode for persona models: 'split' distributes scenarios across models, "
             "'stack' requires one model per convo-per-scenario",
    )
    parser.add_argument(
        "--pointwise-judge-ensemble-mode",
        dest="judge_model_ensemble_mode",
        choices=["split", "stack"],
        default="split",
        help="Ensemble mode for pointwise judges: 'split' distributes scenarios across judges, "
             "'stack' has all judges score all items",
    )

    # Run parameters
    parser.add_argument(
        "--turns", "--num-turns", "-t",
        dest="num_turns",
        type=int,
        default=8,
        help="Maximum number of turns per conversation",
    )
    parser.add_argument(
        "--scenarios", "--max-scenarios", "-n",
        dest="max_scenarios",
        type=int,
        default=120,
        help="Maximum number of scenarios to evaluate",
    )
    parser.add_argument(
        "--convos-per-scenario",
        type=int,
        default=1,
        help="Number of conversations per scenario",
    )
    parser.add_argument(
        "--parallel", "--threads", "--parallelism", "-p",
        dest="parallelism",
        type=int,
        default=4,
        help="Number of parallel workers",
    )

    # Paths
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Path to dataset JSON file",
    )
    parser.add_argument(
        "--out", "--output", "-o",
        dest="output",
        type=Path,
        default=Path("results/r1.json"),
        help="Output file for results",
    )

    # Run identification
    parser.add_argument(
        "--run-id",
        default="1",
        help="Run identifier",
    )

    # Config file
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to config.yaml file (default: ./config.yaml or ~/.eqbench/config.yaml)",
    )

    # Logging
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )

    # Scoring control
    parser.add_argument(
        "--disable-pointwise-scoring",
        action="store_true",
        help="Skip pointwise performance-judge rubric scoring",
    )

    # Re-run modes
    parser.add_argument(
        "--redo-judging",
        action="store_true",
        help="Re-run the pointwise judging phase for completed conversations",
    )

    # ELO/Ranking flags
    parser.add_argument(
        "--skip-elo",
        action="store_true",
        help="Skip ELO ranking step (pairwise judging + rating computation)",
    )
    parser.add_argument(
        "--compute-elo-only",
        action="store_true",
        help="Compute ELO ratings from existing pairwise comparisons only (no evaluation, no judging)",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Directory containing per-model result files for ELO (defaults to parent of --out)",
    )
    parser.add_argument(
        "--pairwise-judges",
        type=str,
        default=None,
        help="Comma-separated judge models for pairwise comparison (defaults to --pointwise-judges)",
    )
    parser.add_argument(
        "--pairwise-ensemble-mode",
        choices=["split", "stack"],
        default=None,
        help="Ensemble mode for pairwise judges: 'split' distributes across judges, "
             "'stack' has all judges score all comparisons (defaults to config.yaml pairwise_ensemble_mode or 'split')",
    )
    parser.add_argument(
        "--redo-elo",
        action="store_true",
        help="Delete all pairwise comparisons involving the evaluated model from all result files, "
             "then run ELO analysis from scratch for that model",
    )

    # Model tendency summary flags
    parser.add_argument(
        "--skip-summary",
        action="store_true",
        help="Skip the model tendency summary stage (runs by default after ELO)",
    )
    parser.add_argument(
        "--redo-summary",
        action="store_true",
        help="Regenerate the model tendency summary even if a current one is cached",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Only (re)generate model tendency summaries from existing results; no eval/judging/ELO",
    )
    parser.add_argument(
        "--summary-model",
        type=str,
        default=None,
        help="Override the summariser model id (defaults to config.yaml summary_model)",
    )

    args = parser.parse_args()

    # Setup logging
    setup_logging(args.verbose)

    # Handle summary-only command (regenerate summaries from existing results)
    if args.summary_only:
        try:
            return run_summary_only(args)
        except KeyboardInterrupt:
            logging.info("Interrupted by user")
            return 130
        except Exception as e:
            logging.error(f"Error: {e}", exc_info=True)
            return 1

    # Handle compute-elo-only command (doesn't need full config)
    if args.compute_elo_only:
        try:
            from eqbench.ranking.elo_runner import compute_elo_only, print_elo_summary

            results_dir = args.results_dir or (args.output.parent if args.output else Path("."))
            ratings = compute_elo_only(results_dir)
            print_elo_summary(ratings)
            return 0
        except KeyboardInterrupt:
            logging.info("Interrupted by user")
            return 130
        except Exception as e:
            logging.error(f"Error: {e}", exc_info=True)
            return 1

    try:
        # Load configuration
        config = load_config(
            persona_models=args.persona_models,
            evaluated_model=args.evaluated_model,
            judge_models=args.pointwise_judges,
            persona_model_ensemble_mode=args.persona_model_ensemble_mode,
            judge_model_ensemble_mode=args.judge_model_ensemble_mode,
            pairwise_ensemble_mode=args.pairwise_ensemble_mode,
            num_turns=args.num_turns,
            max_scenarios=args.max_scenarios,
            convos_per_scenario=args.convos_per_scenario,
            parallelism=args.parallelism,
            dataset_path=args.dataset,
            output_path=args.output,
            run_id=args.run_id,
            config_file=args.config,
            enable_pointwise_scoring=not args.disable_pointwise_scoring,
            redo_judging=args.redo_judging,
            enable_model_summary=False if args.skip_summary else None,
            summary_model=args.summary_model,
        )

        # Run evaluation
        result = run_evaluation(config)

        # Print summary
        print_score_summary(result, config)

        # Run ELO analysis (unless skipped)
        if not args.skip_elo:
            from eqbench.ranking.elo_runner import print_elo_summary, run_elo_analysis
            from eqbench.ranking.results_manager import EloResultsManager
            from eqbench.core.config import JudgeConfig

            # Determine results directory
            results_dir = args.results_dir or config.output_path.parent

            # Handle --redo-elo: delete existing comparisons for this model
            if args.redo_elo:
                test_model = config.evaluated_model.model
                logging.info(f"[ELO] --redo-elo: Deleting all comparisons involving {test_model}...")
                manager = EloResultsManager(results_dir)
                deleted = manager.delete_comparisons_for_model(test_model)
                logging.info(f"[ELO] Deleted {deleted} comparisons, will regenerate from scratch")

            logging.info("[ELO] Starting pairwise ranking analysis...")

            # Get judge models for pairwise comparison:
            # CLI --pairwise-judges > YAML pairwise_judges > CLI --pointwise-judges > config.judges
            judge_configs = []
            if args.pairwise_judges:
                judge_model_ids = [m.strip() for m in args.pairwise_judges.split(",") if m.strip()]
                for model_id in judge_model_ids:
                    matching = next(
                        (j for j in config.pairwise_judges if j.model == model_id),
                        None,
                    ) or next((j for j in config.judges if j.model == model_id), None)
                    if matching:
                        judge_configs.append(matching)
                    else:
                        judge_configs.append(JudgeConfig.from_model_id(model_id, config.model_creds))
            elif config.pairwise_judges:
                judge_configs = list(config.pairwise_judges)
            elif args.pointwise_judges:
                judge_model_ids = [m.strip() for m in args.pointwise_judges.split(",") if m.strip()]
                for model_id in judge_model_ids:
                    matching = next((j for j in config.judges if j.model == model_id), None)
                    if matching:
                        judge_configs.append(matching)
                    else:
                        judge_configs.append(JudgeConfig.from_model_id(model_id, config.model_creds))
            else:
                judge_configs = list(config.judges)

            # Persist effective pairwise judges & endpoint locks into run __meta__
            if judge_configs:
                rm_for_meta = ResultsManager(config.output_path)
                run_meta = rm_for_meta.get_run_meta(config.run_id) or {"run_id": config.run_id}
                run_meta["pairwise_judges"] = [j.model for j in judge_configs]
                run_meta["pairwise_ensemble_mode"] = config.pairwise_ensemble_mode
                configured_eps = dict(run_meta.get("configured_endpoints") or {})
                for j in judge_configs:
                    configured_eps[j.model] = {
                        "base_url": j.base_url,
                        "backend": j.backend,
                        "provider_lock": dict(j.provider) if j.provider else None,
                    }
                run_meta["configured_endpoints"] = configured_eps
                role_efforts = dict(run_meta.get("role_reasoning_effort") or {})
                role_efforts["pairwise_judges"] = {
                    j.model: getattr(j, "reasoning_effort", None) for j in judge_configs
                }
                run_meta["role_reasoning_effort"] = role_efforts
                rm_for_meta.save_run_meta(config.run_id, run_meta)

            # Use evaluated model for ELO
            test_model = config.evaluated_model.model

            # Run ELO analysis
            ratings, error = run_elo_analysis(
                results_dir=results_dir,
                test_model=test_model,
                judges=judge_configs,
                judge_ensemble_mode=config.pairwise_ensemble_mode,
                parallelism=config.parallelism,
                output_file=config.output_path,
                run_id=config.run_id,
                elo_judge_timeout=config.elo_judge_timeout,
            )

            if error:
                logging.error(f"ELO analysis error: {error}")
            else:
                print_elo_summary(ratings)

        # Model tendency summary stage (on by default, gated by --skip-summary)
        if config.enable_model_summary and not args.skip_summary:
            results_dir = args.results_dir or config.output_path.parent
            try:
                run_model_summary_stage(
                    config, results_dir,
                    force=args.redo_summary,
                    only_current_model=True,
                )
            except Exception as e:
                logging.error(f"[Summary] Summary stage failed: {e}", exc_info=True)

        final_costs = update_run_api_costs(ResultsManager(config.output_path), config.run_id)
        print_api_cost_summary(final_costs)

        return 0

    except KeyboardInterrupt:
        logging.info("Interrupted by user")
        return 130
    except Exception as e:
        logging.error(f"Error: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
