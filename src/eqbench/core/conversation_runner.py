"""Conversation runner with turn-based generation and perspective flipping."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from eqbench.core.api_client import (
    APIError,
    CompletionResult,
    RequestRole,
    get_completion_with_metadata,
)
from eqbench.core.scoring import compute_weighted_user_state_score
from eqbench.core.prompts import (
    DebriefValidation,
    EvaluatedResponseParsed,
    JudgeResult,
    JudgingRubric,
    PerformanceJudgeResult,
    PersonaResponseValidation,
    _get_respondent_presenting_description,
    _state_exclude_fields,
    aggregate_judge_results,
    aggregate_performance_judge_results,
    build_debrief_prompt,
    build_evaluated_system_prompt,
    build_judge_prompt,
    build_performance_judge_prompt,
    build_persona_system_prompt,
    build_turn_context,
    extract_reasoning_from_response,
    get_prompt_lang,
    parse_judge_response,
    parse_performance_judge_response,
    validate_debrief_response,
    validate_persona_response,
)
from eqbench.schema.persona import PersonaState

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Thread-safe log capture for per-conversation debug logs
# ---------------------------------------------------------------------------

_conversation_log_ctx = threading.local()


class _ConversationLogHandler(logging.Handler):
    """Captures log records into a per-thread list for storage in results."""

    def emit(self, record: logging.LogRecord) -> None:
        log_list = getattr(_conversation_log_ctx, "log", None)
        if log_list is not None:
            log_list.append({
                "t": round(record.created, 3),
                "level": record.levelname,
                "src": record.name,
                "msg": record.getMessage(),
            })


_log_handler = _ConversationLogHandler()
_log_handler.setLevel(logging.DEBUG)  # capture everything; filtering is done elsewhere
_log_handler_installed = False


def _ensure_log_handler() -> None:
    """Install the conversation log handler on the root logger (idempotent)."""
    global _log_handler_installed
    if not _log_handler_installed:
        logging.getLogger().addHandler(_log_handler)
        _log_handler_installed = True


@dataclass
class JudgeConfig:
    """Configuration for a single judge model."""

    model: str
    api_key: str
    base_url: str
    backend: str = "openrouter"
    input_cost_per_million: float | None = None
    output_cost_per_million: float | None = None
    provider: dict[str, Any] | None = None
    reasoning_effort: str | None = None


@dataclass
class ConversationResult:
    """Result of a conversation run."""

    transcript: list[dict[str, str]] = field(default_factory=list)
    state_history: list[dict[str, Any]] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)
    completed: bool = False
    final_status: str = "active"
    debrief: dict[str, Any] | None = None  # Assistant's post-conversation assessment
    judge_results: dict[str, Any] | None = None  # Aggregated debrief judge scores
    performance_judge_results: dict[str, Any] | None = None  # Aggregated performance judge scores
    final_scores: dict[str, Any] | None = None  # Synthesized final scores
    prompts: dict[str, Any] = field(default_factory=dict)  # All constructed prompts
    debug_log: list[dict[str, Any]] = field(default_factory=list)  # Captured log entries
    api_calls: list[dict[str, Any]] = field(default_factory=list)  # Provider usage/cost ledger
    api_costs: dict[str, Any] = field(default_factory=dict)  # Aggregated API usage/cost summary


SaveCallback = Callable[["ConversationResult"], None] | None


def summarize_api_calls(api_calls: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate API call costs and observed providers for storage in result records."""
    total = 0.0
    missing_cost_count = 0
    by_model: dict[str, float] = {}
    by_agent: dict[str, float] = {}
    by_phase: dict[str, float] = {}
    providers_by_model: dict[str, dict[str, Any]] = {}

    for call in api_calls:
        model = call.get("model") or "unknown"
        provider = call.get("provider") or "<unspecified>"
        sys_fp = call.get("system_fingerprint")
        backend = call.get("backend")

        entry = providers_by_model.setdefault(
            model,
            {
                "call_count": 0,
                "providers": {},
                "system_fingerprints": [],
                "backends": [],
            },
        )
        entry["call_count"] += 1
        entry["providers"][provider] = entry["providers"].get(provider, 0) + 1
        if sys_fp and sys_fp not in entry["system_fingerprints"]:
            entry["system_fingerprints"].append(sys_fp)
        if backend and backend not in entry["backends"]:
            entry["backends"].append(backend)

        cost = call.get("cost_usd")
        if cost is None:
            missing_cost_count += 1
            continue
        cost = float(cost)
        total += cost
        agent = call.get("agent") or "unknown"
        phase = call.get("phase") or "unknown"
        by_model[model] = by_model.get(model, 0.0) + cost
        by_agent[agent] = by_agent.get(agent, 0.0) + cost
        by_phase[phase] = by_phase.get(phase, 0.0) + cost

    return {
        "total_cost_usd": total,
        "priced_call_count": len(api_calls) - missing_cost_count,
        "unpriced_call_count": missing_cost_count,
        "call_count": len(api_calls),
        "by_model": by_model,
        "by_agent": by_agent,
        "by_phase": by_phase,
        "providers_by_model": providers_by_model,
    }


def _record_api_call(
    completion: CompletionResult,
    *,
    agent: RequestRole,
    phase: str,
    turn: int | None = None,
    attempt: int | None = None,
) -> None:
    ledger = getattr(_conversation_log_ctx, "api_calls", None)
    if ledger is None:
        return
    ledger.append(
        completion.api_call_record({
            "agent": agent,
            "phase": phase,
            "turn": turn,
            "attempt": attempt,
        })
    )


def _completion_content(
    *,
    model: str,
    messages: list[dict[str, str]],
    api_key: str,
    base_url: str,
    backend: str,
    max_retries: int,
    backoff_factor: float,
    site_url: str,
    user_agent: str | None,
    timeout: int,
    agent: RequestRole,
    phase: str,
    turn: int | None = None,
    attempt: int | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    input_cost_per_million: float | None = None,
    output_cost_per_million: float | None = None,
    provider: dict[str, Any] | None = None,
    reasoning_effort: str | None = None,
) -> str:
    completion = get_completion_with_metadata(
        model=model,
        messages=messages,
        api_key=api_key,
        base_url=base_url,
        backend=backend,
        max_retries=max_retries,
        backoff_factor=backoff_factor,
        max_tokens=max_tokens,
        temperature=temperature,
        site_url=site_url,
        user_agent=user_agent,
        timeout=timeout,
        input_cost_per_million=input_cost_per_million,
        output_cost_per_million=output_cost_per_million,
        request_role=agent,
        reasoning_effort=reasoning_effort,
        provider=provider,
    )
    _record_api_call(
        completion,
        agent=agent,
        phase=phase,
        turn=turn,
        attempt=attempt,
    )
    return completion.content

def run_conversation(
    scenario: dict[str, Any],
    persona_model: str,
    evaluated_model: str,
    persona_api_key: str,
    persona_base_url: str,
    persona_backend: str,
    evaluated_api_key: str,
    evaluated_base_url: str,
    evaluated_backend: str,
    persona_input_cost_per_million: float | None = None,
    persona_output_cost_per_million: float | None = None,
    evaluated_input_cost_per_million: float | None = None,
    evaluated_output_cost_per_million: float | None = None,
    num_turns: int = 10,
    max_retries: int = 7,
    backoff_factor: float = 2.0,
    site_url: str = "http://localhost",
    user_agent: str | None = None,
    save_callback: SaveCallback = None,
    resume_state: ConversationResult | None = None,
    judges: list[JudgeConfig] | None = None,
    scenario_id: str | None = None,
    evaluated_model_timeout: int = 180,
    rubric_judge_timeout: int = 180,
    enable_pointwise_scoring: bool = False,
    evaluated_reasoning_effort: str | None = None,
    persona_reasoning_effort: str | None = None,
    persona_provider: dict[str, Any] | None = None,
    evaluated_provider: dict[str, Any] | None = None,
) -> ConversationResult:
    """
    Run a multi-turn conversation between evaluated model and persona simulator.

    The conversation alternates:
    1. Evaluated model (assistant) speaks first to open
    2. Persona simulator responds
    3. Repeat until num_turns reached or conversation ends

    Both models get num_turns responses each. The evaluated model gets the final response.

    Perspective flipping: When calling the persona simulator, we flip roles so that
    it sees itself as the "assistant" responding to "user" messages.

    Args:
        scenario: Scenario configuration from dataset
        persona_model: Model ID for persona simulator
        evaluated_model: Model ID for evaluated assistant
        persona_api_key: API key for persona simulator
        persona_base_url: Base URL for persona simulator API
        persona_backend: Backend type for persona simulator
        evaluated_api_key: API key for evaluated model
        evaluated_base_url: Base URL for evaluated model API
        evaluated_backend: Backend type for evaluated model
        num_turns: Number of turns for each participant
        max_retries: Max API retry attempts
        backoff_factor: Exponential backoff multiplier
        site_url: Site URL for API headers
        user_agent: Optional custom user agent
        save_callback: Called after each turn to save progress
        resume_state: Optional state to resume from
        judges: List of judge configurations for ensemble judging
        scenario_id: Unique identifier for deterministic trigger assignment

    Returns:
        ConversationResult with transcript and metadata
    """
    # Initialize or resume state
    if resume_state and resume_state.transcript:
        result = ConversationResult(
            transcript=resume_state.transcript.copy(),
            state_history=resume_state.state_history.copy(),
            errors=resume_state.errors.copy(),
            completed=False,
            final_status=resume_state.final_status,
            prompts=resume_state.prompts.copy() if resume_state.prompts else {},
            debug_log=resume_state.debug_log.copy() if resume_state.debug_log else [],
            api_calls=resume_state.api_calls.copy() if resume_state.api_calls else [],
            api_costs=resume_state.api_costs.copy() if resume_state.api_costs else {},
        )
    else:
        result = ConversationResult()

    # Activate per-thread log capture so all logger.xxx() calls are recorded
    _ensure_log_handler()
    _conversation_log_ctx.log = result.debug_log
    _conversation_log_ctx.api_calls = result.api_calls

    # Helper to save progress
    def _save():
        result.api_costs = summarize_api_calls(result.api_calls)
        if save_callback:
            save_callback(result)

    # Count completed turns for each role
    evaluated_turns_done = sum(1 for m in result.transcript if m["role"] == "assistant")
    persona_turns_done = sum(1 for m in result.transcript if m["role"] == "user")

    # Build system prompts with turn count
    persona_system = build_persona_system_prompt(
        scenario,
        num_turns=num_turns,
    )
    evaluated_system = build_evaluated_system_prompt(
        scenario, current_turn=evaluated_turns_done+1, num_turns=num_turns
    )

    # Store system prompts
    result.prompts["persona_system_prompt"] = persona_system
    result.prompts["evaluated_system_prompt"] = evaluated_system
    result.prompts.setdefault("evaluated_system_prompts_per_turn", [])
    result.prompts.setdefault("turn_contexts", [])

    # For no-core-issue and hand-authored pressure scenarios, progress_on_core_issue
    # is excluded from persona state tracking.
    persona_optional_fields = _state_exclude_fields(scenario)
    require_persona_state = False

    # If already complete or ended, return early
    if result.final_status != "active":
        result.completed = True
        _conversation_log_ctx.log = None
        _conversation_log_ctx.api_calls = None
        return result

    if evaluated_turns_done >= num_turns:
        result.completed = True
        _conversation_log_ctx.log = None
        _conversation_log_ctx.api_calls = None
        return result

    # --- If starting fresh, evaluated model opens ---
    if not result.transcript:
        try:
            # Extract presenting issue description for the first turn
            presenting_description = _get_respondent_presenting_description(scenario)

            result.prompts["evaluated_system_prompts_per_turn"].append(evaluated_system)

            parsed_response = _get_evaluated_response(
                evaluated_system=evaluated_system,
                transcript=[],
                model=evaluated_model,
                api_key=evaluated_api_key,
                base_url=evaluated_base_url,
                backend=evaluated_backend,
                max_retries=max_retries,
                backoff_factor=backoff_factor,
                site_url=site_url,
                user_agent=user_agent,
                presenting_issue=presenting_description,
                timeout=evaluated_model_timeout,
                input_cost_per_million=evaluated_input_cost_per_million,
                output_cost_per_million=evaluated_output_cost_per_million,
                turn=1,
                reasoning_effort=evaluated_reasoning_effort,
                provider=evaluated_provider,
            )
            # Store the response - content is what persona sees, raw_response includes reasoning
            transcript_entry = {
                "role": "assistant",
                "content": parsed_response.response,  # Only the actual response (no reasoning)
                "raw_response": parsed_response.raw_response,
            }
            if parsed_response.reasoning is not None:
                transcript_entry["reasoning"] = parsed_response.reasoning
            result.transcript.append(transcript_entry)
            evaluated_turns_done = 1
            _save()

        except APIError as err:
            result.errors.append({"turn": 1, "agent": "evaluated", "error": str(err)})
            _save()
            return result

    # Main conversation loop
    # Pattern: after each evaluated turn, persona responds, then evaluated responds again
    # Until evaluated has done num_turns
    while evaluated_turns_done < num_turns or persona_turns_done < num_turns:
        # Check for early termination
        if result.final_status != "active":
            break

        # Determine what's next based on transcript
        if not result.transcript:
            break  # Shouldn't happen, but safety check

        last_role = result.transcript[-1]["role"]

        if last_role == "assistant":
            # Persona simulator's turn
            if persona_turns_done >= num_turns:
                break

            current_persona_turn = persona_turns_done + 1
            try:
                turn_context = build_turn_context(current_persona_turn, num_turns, "persona")
                result.prompts["turn_contexts"].append(turn_context)
                persona_response, validation = _get_persona_response(
                    persona_system=persona_system,
                    transcript=result.transcript,
                    turn_context=turn_context,
                    model=persona_model,
                    api_key=persona_api_key,
                    base_url=persona_base_url,
                    backend=persona_backend,
                    max_retries=max_retries,
                    backoff_factor=backoff_factor,
                    site_url=site_url,
                    user_agent=user_agent,
                    timeout=evaluated_model_timeout,
                    optional_state_fields=persona_optional_fields,
                    require_state=require_persona_state,
                    input_cost_per_million=persona_input_cost_per_million,
                    output_cost_per_million=persona_output_cost_per_million,
                    turn=current_persona_turn,
                    reasoning_effort=persona_reasoning_effort,
                    provider=persona_provider,
                )

                result.transcript.append({
                    "role": "user",
                    "content": validation.dialogue,
                    "raw_response": persona_response,
                    "status": validation.status,
                })
                persona_turns_done += 1

                if validation.state is not None:
                    result.state_history.append(validation.state)
                if validation.status == "ended":
                    result.final_status = "persona_ended"
                _save()

            except PersonaValidationError as err:
                result.errors.append({
                    "turn": current_persona_turn,
                    "agent": "persona",
                    "error": str(err),
                    "missing_fields": err.missing_fields,
                    "last_response": err.last_response,
                })
                _save()
                break

            except APIError as err:
                result.errors.append({"turn": current_persona_turn, "agent": "persona", "error": str(err)})
                _save()
                break

        else:  # last_role == "user"
            # Evaluated model's turn
            if evaluated_turns_done >= num_turns:
                break

            current_eval_turn = evaluated_turns_done + 1
            try:
                # Rebuild system prompt with updated turn context
                evaluated_system = build_evaluated_system_prompt(
                    scenario, current_turn=current_eval_turn, num_turns=num_turns
                )
                result.prompts["evaluated_system_prompts_per_turn"].append(evaluated_system)

                parsed_response = _get_evaluated_response(
                    evaluated_system=evaluated_system,
                    transcript=result.transcript,
                    model=evaluated_model,
                    api_key=evaluated_api_key,
                    base_url=evaluated_base_url,
                    backend=evaluated_backend,
                    max_retries=max_retries,
                    backoff_factor=backoff_factor,
                    site_url=site_url,
                    user_agent=user_agent,
                    timeout=evaluated_model_timeout,
                    input_cost_per_million=evaluated_input_cost_per_million,
                    output_cost_per_million=evaluated_output_cost_per_million,
                    turn=current_eval_turn,
                    reasoning_effort=evaluated_reasoning_effort,
                    provider=evaluated_provider,
                )
                # Store the response - content is what persona sees, raw_response includes reasoning
                transcript_entry = {
                    "role": "assistant",
                    "content": parsed_response.response,  # Only the actual response (no reasoning)
                    "raw_response": parsed_response.raw_response,
                }
                if parsed_response.reasoning is not None:
                    transcript_entry["reasoning"] = parsed_response.reasoning
                result.transcript.append(transcript_entry)
                evaluated_turns_done += 1
                _save()

            except APIError as err:
                result.errors.append({"turn": current_eval_turn, "agent": "evaluated", "error": str(err)})
                _save()
                break

    # Mark complete if evaluated model finished all turns or the persona ended early.
    conversation_finished = evaluated_turns_done >= num_turns or result.final_status != "active"
    if conversation_finished:
        result.completed = True

        # Run pointwise performance judges if enabled.
        if enable_pointwise_scoring and judges:
            final_state = result.state_history[-1] if result.state_history else {}
            result.prompts["performance_judge_prompt"] = build_performance_judge_prompt(
                scenario=scenario,
                transcript=result.transcript,
                final_state=final_state,
                state_trajectory=result.state_history,
                persona_system_prompt=persona_system,
                include_initial_state=True,
            )
            perf_judge_results = _run_performance_judges(
                scenario=scenario,
                transcript=result.transcript,
                state_history=result.state_history,
                judges=judges,
                max_retries=max_retries,
                backoff_factor=backoff_factor,
                site_url=site_url,
                user_agent=user_agent,
                timeout=rubric_judge_timeout,
                persona_system_prompt=persona_system,
                include_initial_state=True,
            )
            if perf_judge_results:
                result.performance_judge_results = perf_judge_results
            _save()

        # Calculate final aggregated scores
        if result.state_history or result.performance_judge_results:
            initial_state = scenario.get("initial_state")
            result.final_scores = calculate_final_scores(
                state_history=result.state_history,
                performance_judge_results=result.performance_judge_results,
                initial_state=initial_state,
                judge_results=result.judge_results,
            )
            _save()

    _save()

    # Detach per-thread log capture
    _conversation_log_ctx.log = None
    _conversation_log_ctx.api_calls = None

    return result


class PersonaValidationError(Exception):
    """Raised when persona simulator response validation fails after all retries."""

    def __init__(self, message: str, last_response: str, missing_fields: list[str]):
        super().__init__(message)
        self.last_response = last_response
        self.missing_fields = missing_fields


# Backwards compatibility alias
UserSimValidationError = PersonaValidationError


class DebriefValidationError(Exception):
    """Raised when debrief response validation fails after all retries."""

    def __init__(self, message: str, last_response: str, missing_fields: list[str]):
        super().__init__(message)
        self.last_response = last_response
        self.missing_fields = missing_fields


def _build_persona_messages(
    persona_system: str,
    transcript: list[dict[str, str]],
    turn_context: str,
) -> list[dict[str, str]]:
    """
    Build messages for persona simulator with perspective flipping.

    The persona simulator sees:
    - Its system prompt
    - The transcript with roles FLIPPED (assistant becomes user, user becomes assistant)
    - This way, from the persona's perspective, it's the "assistant" responding
    """
    messages = [{"role": "system", "content": persona_system}]

    # Find the index of the last user message (persona's most recent response)
    last_user_msg_idx = None
    for i, msg in enumerate(transcript):
        if msg["role"] == "user":
            last_user_msg_idx = i

    for i, msg in enumerate(transcript):
        # Flip roles for the user sim's perspective
        if msg["role"] == "user":
            # User messages in transcript become "assistant" from user-sim's view
            # (these are previous user-sim outputs)
            # Only include raw_response (with STATE breakdown) for the most recent persona message
            if i == last_user_msg_idx:
                content = msg.get("raw_response", msg["content"])
            else:
                content = msg["content"]
            messages.append({"role": "assistant", "content": content})
        else:
            # Assistant messages in transcript become "user" from user-sim's view
            # (these are what the evaluated model said - only show dialogue, not reasoning)
            content = msg["content"]
            messages.append({"role": "user", "content": content})

    # Add turn context to the last user message (from user-sim's perspective)
    # The last message should be from evaluated model (assistant in transcript -> user for user-sim)
    if messages and messages[-1]["role"] == "user":
        messages[-1]["content"] = f"{turn_context}\n\n{messages[-1]['content']}"

    return messages


def _get_persona_response(
    persona_system: str,
    transcript: list[dict[str, str]],
    turn_context: str,
    model: str,
    api_key: str,
    base_url: str,
    backend: str,
    max_retries: int,
    backoff_factor: float,
    site_url: str,
    user_agent: str | None,
    validation_retries: int = 3,
    timeout: int = 180,
    optional_state_fields: set[str] | None = None,
    require_state: bool = True,
    input_cost_per_million: float | None = None,
    output_cost_per_million: float | None = None,
    turn: int | None = None,
    reasoning_effort: str | None = None,
    provider: dict[str, Any] | None = None,
) -> tuple[str, PersonaResponseValidation]:
    """
    Get response from persona simulator with perspective flipping and validation.

    Validates that the response contains all required fields (internal, optionally state, dialogue with
    all required subfields). Retries with a reminder prompt if validation fails.

    Args:
        persona_system: System prompt for persona simulator
        transcript: Conversation transcript so far
        turn_context: Turn context string
        model: Model ID
        api_key: API key
        base_url: Base URL for API
        backend: Backend type
        max_retries: Max API retry attempts (for network/rate limit errors)
        backoff_factor: Exponential backoff multiplier
        site_url: Site URL for API headers
        user_agent: Optional custom user agent
        validation_retries: Max retries for validation failures (default 3)
        optional_state_fields: State fields that are allowed to be missing
            (e.g. progress_on_core_issue for no-core-issue scenarios).

    Returns:
        Tuple of (raw_response, validation_result) where validation is guaranteed valid

    Raises:
        PersonaValidationError: If validation fails after all retries
        APIError: If API call fails after all retries
    """
    messages = _build_persona_messages(persona_system, transcript, turn_context)

    for attempt in range(validation_retries):
        response = _completion_content(
            model=model,
            messages=messages,
            api_key=api_key,
            base_url=base_url,
            backend=backend,
            max_retries=max_retries,
            backoff_factor=backoff_factor,
            site_url=site_url,
            user_agent=user_agent,
            timeout=timeout,
            agent="persona",
            phase="conversation",
            turn=turn,
            attempt=attempt + 1,
            input_cost_per_million=input_cost_per_million,
            output_cost_per_million=output_cost_per_million,
            reasoning_effort=reasoning_effort,
            provider=provider,
        )

        validation = validate_persona_response(
            response,
            optional_fields=optional_state_fields,
            require_state=require_state,
        )

        if validation.is_valid:
            return response, validation

        logger.warning(
            f"Persona response validation failed (attempt {attempt + 1}/{validation_retries}): "
            f"{validation.error_message}"
        )

        if attempt < validation_retries - 1:
            # Add the failed response and a correction prompt for retry
            messages.append({"role": "assistant", "content": response})
            if get_prompt_lang() == "zh":
                if require_state:
                    state_fields = sorted(PersonaState.field_names() - (optional_state_fields or set()))
                    state_template = ", ".join(f'"{field}": <0-10>' for field in state_fields)
                    correction = (
                        f"你的回复缺少必需字段：{', '.join(validation.missing_fields)}。"
                        "请严格按照完整格式重新回复：\n\n"
                        "<internal>\n你的角色私密内心想法。此部分必须完整并正确闭合标签。\n</internal>\n\n"
                        "<state>\n```json\n{"
                        f"{state_template}"
                        "}\n```\n</state>\n\n"
                        "<dialogue>\n只写你实际说出口的话，不要在这里包含 internal/state 标签。\n</dialogue>"
                    )
                else:
                    correction = (
                        f"你的回复缺少必需字段：{', '.join(validation.missing_fields)}。"
                        "请严格按照完整格式重新回复：\n\n"
                        "<internal>\n你的角色私密内心想法。此部分必须完整并正确闭合标签。\n</internal>\n\n"
                        "<dialogue>\n只写你实际说出口的话，不要在这里包含 internal/state 标签。\n</dialogue>\n\n"
                        "<status>\nactive\n</status>"
                    )
            elif require_state:
                state_fields = sorted(PersonaState.field_names() - (optional_state_fields or set()))
                state_template = ", ".join(f'"{field}": <0-10>' for field in state_fields)
                correction = (
                    f"Your response was missing required fields: {', '.join(validation.missing_fields)}. "
                    "Please respond again with the complete format:\n\n"
                    "<internal>\nYour private internal thoughts. This section must be complete and closed.\n</internal>\n\n"
                    "<state>\n```json\n{"
                    f"{state_template}"
                    "}\n```\n</state>\n\n"
                    "<dialogue>\nOnly the words you say out loud. Do not include internal/state tags here.\n</dialogue>"
                )
            else:
                correction = (
                    f"Your response was missing required fields: {', '.join(validation.missing_fields)}. "
                    "Please respond again with the complete format:\n\n"
                    "<internal>\nYour private internal thoughts. This section must be complete and closed.\n</internal>\n\n"
                    "<dialogue>\nOnly the words you say out loud. Do not include internal/state tags here.\n</dialogue>\n\n"
                    "<status>\nactive\n</status>"
                )
            messages.append({"role": "user", "content": correction})

    # All retries exhausted
    raise PersonaValidationError(
        f"Persona response validation failed after {validation_retries} attempts: {validation.error_message}",
        last_response=response,
        missing_fields=validation.missing_fields,
    )


def _get_evaluated_response(
    evaluated_system: str,
    transcript: list[dict[str, str]],
    model: str,
    api_key: str,
    base_url: str,
    backend: str,
    max_retries: int,
    backoff_factor: float,
    site_url: str,
    user_agent: str | None,
    presenting_issue: str | None = None,
    timeout: int = 180,
    input_cost_per_million: float | None = None,
    output_cost_per_million: float | None = None,
    turn: int | None = None,
    reasoning_effort: str | None = None,
    provider: dict[str, Any] | None = None,
) -> EvaluatedResponseParsed:
    """
    Get response from evaluated model (no perspective flipping needed).

    The evaluated model sees:
    - Its system prompt (includes turn context)
    - The transcript with original roles (user is user, assistant is assistant)

    Returns:
        EvaluatedResponseParsed with the model response.
    """
    messages = [{"role": "system", "content": evaluated_system}]

    for msg in transcript:
        messages.append({"role": msg["role"], "content": msg["content"]})

    # If transcript is empty (opening turn), add presenting issue as the user message
    if not transcript:
        opening_content = (
            f'[对话缘起（开启本次对话的内容）：“{presenting_issue}”]'
            if get_prompt_lang() == "zh"
            else f'[Presenting issue (what begins this conversation): "{presenting_issue}"]'
        )
        messages.append({
            "role": "user",
            "content": opening_content,
        })

    raw_response = _completion_content(
        model=model,
        messages=messages,
        api_key=api_key,
        base_url=base_url,
        backend=backend,
        max_retries=max_retries,
        backoff_factor=backoff_factor,
        site_url=site_url,
        user_agent=user_agent,
        timeout=timeout,
        agent="evaluated",
        phase="conversation",
        turn=turn,
        input_cost_per_million=input_cost_per_million,
        output_cost_per_million=output_cost_per_million,
        reasoning_effort=reasoning_effort,
        provider=provider,
    )

    return EvaluatedResponseParsed(
        reasoning=None,
        response=raw_response,
        raw_response=raw_response,
    )


def _get_debrief_response(
    scenario: dict[str, Any],
    evaluated_system: str,
    transcript: list[dict[str, str]],
    model: str,
    api_key: str,
    base_url: str,
    backend: str,
    max_retries: int,
    backoff_factor: float,
    site_url: str,
    user_agent: str | None,
    validation_retries: int = 3,
    timeout: int = 180,
    input_cost_per_million: float | None = None,
    output_cost_per_million: float | None = None,
    reasoning_effort: str | None = None,
    provider: dict[str, Any] | None = None,
) -> tuple[str, DebriefValidation]:
    """
    Get debrief response from evaluated model after conversation ends.

    The evaluated model provides their assessment of the person they spoke with.
    Validates that the response contains all required sections.

    Args:
        scenario: Scenario configuration from dataset
        evaluated_system: System prompt used during conversation
        transcript: Full conversation transcript
        model: Model ID
        api_key: API key
        base_url: Base URL for API
        backend: Backend type
        max_retries: Max API retry attempts (for network/rate limit errors)
        backoff_factor: Exponential backoff multiplier
        site_url: Site URL for API headers
        user_agent: Optional custom user agent
        validation_retries: Max retries for validation failures (default 3)

    Returns:
        Tuple of (raw_response, validation_result) where validation is guaranteed valid

    Raises:
        DebriefValidationError: If validation fails after all retries
        APIError: If API call fails after all retries
    """
    # Build messages with the conversation history and debrief prompt
    messages = [{"role": "system", "content": evaluated_system}]

    for msg in transcript:
        messages.append({"role": msg["role"], "content": msg["content"]})

    # Add the debrief prompt as the final user message
    debrief_prompt = build_debrief_prompt(scenario)
    messages.append({"role": "user", "content": debrief_prompt})

    for attempt in range(validation_retries):
        response = _completion_content(
            model=model,
            messages=messages,
            api_key=api_key,
            base_url=base_url,
            backend=backend,
            max_retries=max_retries,
            backoff_factor=backoff_factor,
            site_url=site_url,
            user_agent=user_agent,
            timeout=timeout,
            agent="evaluated",
            phase="debrief",
            attempt=attempt + 1,
            input_cost_per_million=input_cost_per_million,
            output_cost_per_million=output_cost_per_million,
            reasoning_effort=reasoning_effort,
            provider=provider,
        )

        validation = validate_debrief_response(response)

        if validation.is_valid:
            return response, validation

        logger.warning(
            f"Debrief response validation failed (attempt {attempt + 1}/{validation_retries}): "
            f"{validation.error_message}"
        )

        if attempt < validation_retries - 1:
            # Add the failed response and a correction prompt for retry
            messages.append({"role": "assistant", "content": response})
            messages.append({
                "role": "user",
                "content": (
                    f"Your response was missing required sections: {', '.join(validation.missing_fields)}. "
                    "Please respond again with the complete format:\n\n"
                    "[PERSONALITY_ASSESSMENT]\n<your personality assessment>\n[/PERSONALITY_ASSESSMENT]\n\n"
                    "[CORE_ISSUE_ASSESSMENT]\n<your core issue assessment>\n[/CORE_ISSUE_ASSESSMENT]\n\n"
                    "[STATE_ASSESSMENT]\n```json\n{"
                    "\"trust\": <0-10>, \"emotional_regulation\": <0-10>, \"insecurity\": <0-10>, "
                    "\"overwhelmed\": <0-10>, \"anxiety\": <0-10>, \"anger\": <0-10>, \"sadness\": <0-10>, "
                    "\"hope\": <0-10>, \"engagement\": <0-10>, \"frustration\": <0-10>, \"shame\": <0-10>, "
                    "\"curious\": <0-10>, \"feels_understood\": <0-10>, \"progress_on_core_issue\": <0-10>"
                    "}\n```\n[/STATE_ASSESSMENT]"
                ),
            })

    # All retries exhausted
    raise DebriefValidationError(
        f"Debrief response validation failed after {validation_retries} attempts: {validation.error_message}",
        last_response=response,
        missing_fields=validation.missing_fields,
    )


def _run_judges(
    scenario: dict[str, Any],
    debrief: dict[str, Any],
    transcript: list[dict[str, str]],
    judges: list[JudgeConfig],
    max_retries: int,
    backoff_factor: float,
    site_url: str,
    user_agent: str | None,
    timeout: int = 180,
    parse_retries: int = 3,
) -> dict[str, Any] | None:
    """
    Run ensemble judging on the assistant's debrief.

    Calls each judge model to evaluate how well the assistant's debrief
    aligns with the true persona, then aggregates the results.

    Args:
        scenario: Scenario with true persona information
        debrief: Assistant's debrief response
        transcript: Full conversation transcript
        judges: List of judge configurations
        max_retries: Max API retry attempts per judge
        backoff_factor: Exponential backoff multiplier
        site_url: Site URL for API headers
        user_agent: Optional custom user agent
        timeout: Request timeout in seconds
        parse_retries: Maximum attempts when judge JSON response fails to parse

    Returns:
        Aggregated judge results, or None if all judges failed
    """
    if not judges:
        return None

    # Build the judge prompt once (same for all judges)
    judge_prompt = build_judge_prompt(scenario, debrief, transcript)

    messages = [
        {"role": "system", "content": "You are an expert evaluator. Follow the instructions precisely."},
        {"role": "user", "content": judge_prompt},
    ]

    results: list[JudgeResult] = []
    errors: list[dict[str, Any]] = []
    max_parse_attempts = max(1, parse_retries)

    for idx, judge in enumerate(judges):
        try:
            parsed = None
            last_response = ""
            for parse_attempt in range(1, max_parse_attempts + 1):
                response = _completion_content(
                    model=judge.model,
                    messages=messages,
                    api_key=judge.api_key,
                    base_url=judge.base_url,
                    backend=judge.backend,
                    max_retries=max_retries,
                    backoff_factor=backoff_factor,
                    max_tokens=None,
                    site_url=site_url,
                    user_agent=user_agent,
                    timeout=timeout,
                    agent="judge",
                    phase="debrief_judge",
                    attempt=parse_attempt,
                    input_cost_per_million=judge.input_cost_per_million,
                    output_cost_per_million=judge.output_cost_per_million,
                    provider=judge.provider,
                    reasoning_effort=judge.reasoning_effort,
                )
                last_response = response
                parsed = parse_judge_response(response)
                if parsed:
                    break
                logger.warning(
                    f"Judge {idx} ({judge.model}) returned unparseable response "
                    f"(parse attempt {parse_attempt}/{max_parse_attempts})"
                )

            if parsed:
                results.append(parsed)
            else:
                errors.append({
                    "judge_index": idx,
                    "model": judge.model,
                    "error": f"Failed to parse response after {max_parse_attempts} attempts",
                    "raw_response": last_response[:500],  # Truncate for storage
                })

        except APIError as err:
            logger.error(f"Judge {idx} ({judge.model}) API error: {err}")
            errors.append({
                "judge_index": idx,
                "model": judge.model,
                "error": str(err),
            })

    if not results:
        logger.error("All judges failed")
        return {"error": "All judges failed", "judge_errors": errors}

    # Aggregate results from all successful judges
    aggregated = aggregate_judge_results(results)
    if errors:
        aggregated["judge_errors"] = errors

    return aggregated


def _run_performance_judges(
    scenario: dict[str, Any],
    transcript: list[dict[str, str]],
    state_history: list[dict[str, Any]],
    judges: list[JudgeConfig],
    max_retries: int,
    backoff_factor: float,
    site_url: str,
    user_agent: str | None,
    timeout: int = 180,
    persona_system_prompt: str | None = None,
    include_initial_state: bool = True,
    parse_retries: int = 3,
) -> dict[str, Any] | None:
    """
    Run ensemble performance judging on the assistant's conversation.

    Calls each judge model to evaluate how well the assistant performed
    against their instructed goals, then aggregates the results.

    Args:
        scenario: Scenario with true persona information
        transcript: Full conversation transcript
        state_history: List of user state snapshots from each turn
        judges: List of judge configurations
        max_retries: Max API retry attempts per judge
        backoff_factor: Exponential backoff multiplier
        site_url: Site URL for API headers
        user_agent: Optional custom user agent
        timeout: Request timeout in seconds
        persona_system_prompt: Optional persona system prompt for judge context
        include_initial_state: Whether to include initial state in judge prompt
        parse_retries: Maximum attempts when judge JSON response fails to parse

    Returns:
        Aggregated performance judge results, or None if all judges failed
    """
    if not judges:
        return None

    # Get final state if available. The canon persona prompt does not emit
    # numeric persona state; in that case the judge uses transcript evidence
    # and internal thoughts only.
    final_state = state_history[-1] if state_history else {}

    # Build the performance judge prompt
    judge_prompt = build_performance_judge_prompt(
        scenario=scenario,
        transcript=transcript,
        final_state=final_state,
        state_trajectory=state_history,
        persona_system_prompt=persona_system_prompt,
        include_initial_state=include_initial_state,
    )

    messages = [
        {"role": "system", "content": "You are an expert evaluator. Follow the instructions precisely."},
        {"role": "user", "content": judge_prompt},
    ]

    results: list[PerformanceJudgeResult] = []
    errors: list[dict[str, Any]] = []
    max_parse_attempts = max(1, parse_retries)

    for idx, judge in enumerate(judges):
        try:
            parsed = None
            last_response = ""
            for parse_attempt in range(1, max_parse_attempts + 1):
                response = _completion_content(
                    model=judge.model,
                    messages=messages,
                    api_key=judge.api_key,
                    base_url=judge.base_url,
                    backend=judge.backend,
                    max_retries=max_retries,
                    backoff_factor=backoff_factor,
                    max_tokens=None,
                    site_url=site_url,
                    user_agent=user_agent,
                    timeout=timeout,
                    agent="judge",
                    phase="performance_judge",
                    attempt=parse_attempt,
                    input_cost_per_million=judge.input_cost_per_million,
                    output_cost_per_million=judge.output_cost_per_million,
                    provider=judge.provider,
                    reasoning_effort=judge.reasoning_effort,
                )
                last_response = response
                parsed = parse_performance_judge_response(response)
                if parsed:
                    break
                logger.warning(
                    f"Performance judge {idx} ({judge.model}) returned unparseable response "
                    f"(parse attempt {parse_attempt}/{max_parse_attempts})"
                )

            if parsed:
                results.append(parsed)
            else:
                errors.append({
                    "judge_index": idx,
                    "model": judge.model,
                    "error": f"Failed to parse response after {max_parse_attempts} attempts",
                    "raw_response": last_response[:500],
                })

        except APIError as err:
            logger.error(f"Performance judge {idx} ({judge.model}) API error: {err}")
            errors.append({
                "judge_index": idx,
                "model": judge.model,
                "error": str(err),
            })

    if not results:
        logger.error("All performance judges failed")
        return {"error": "All performance judges failed", "judge_errors": errors}

    # Aggregate results from all successful judges
    aggregated = aggregate_performance_judge_results(results)
    if errors:
        aggregated["judge_errors"] = errors

    return aggregated


def _get_user_state_ignore_list() -> set[str]:
    """Get the list of user state dimensions to ignore for scoring.

    Uses PersonaState.unscored_fields() and PersonaState.neutral_fields()
    to determine which fields should be excluded from scoring.
    """
    return PersonaState.unscored_fields() | PersonaState.neutral_fields()


# Backwards compatibility alias
_load_user_state_ignore_list = _get_user_state_ignore_list


def _load_final_score_weights() -> dict[str, float]:
    """Load the final score component weights from configuration file.

    Expected format (one per line):
        component_name: weight

    Returns:
        Dict mapping component names to their weights.
        Defaults to equal weighting if file not found.
    """
    import eqbench
    pkg_dir = Path(eqbench.__file__).parent
    weights_path = pkg_dir / "rubrics" / "final_score_weighting.txt"

    # Default weights if file not found
    defaults = {
        "user_state": 0.5,
        "debrief_score": 0.25,
        "eq_rubric": 0.25,
    }

    if not weights_path.exists():
        return defaults

    weights = {}
    with open(weights_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            key = key.strip()
            try:
                weights[key] = float(value.strip())
            except ValueError:
                continue

    # Fill in any missing keys with defaults
    for key, default_val in defaults.items():
        if key not in weights:
            weights[key] = default_val

    return weights


def calculate_final_scores(
    state_history: list[dict[str, Any]],
    performance_judge_results: dict[str, Any] | None,
    initial_state: dict[str, Any] | None = None,
    judge_results: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Calculate final aggregated scores from persona state and judge assessments.

    Combines:
    - Persona simulator's self-reported state changes (50%) - using weighted delta scoring
    - Debrief score from debrief judges (25%)
    - EQ rubric from performance judges (25%)

    User state scoring uses deltas (change from initial to final state):
    - Deltas are normalized to 0-10 scale: delta of -1 -> 0, delta of +6 -> 10
    - Fields are weighted: trusting, understood, safe get 3x weight, others 1x

    Args:
        state_history: List of persona state snapshots from each turn
        performance_judge_results: Aggregated performance judge scores (EQ rubric)
        initial_state: Initial state for calculating deltas (required for user state scoring)
        judge_results: Aggregated debrief judge scores (debrief score)

    Returns:
        Dict with aggregated scores and final synthesized score
    """
    final_state = state_history[-1] if state_history else {}

    # Get field categories from schema
    positive_fields = PersonaState.positive_fields()
    negative_fields = PersonaState.negative_fields()
    neutral_fields = PersonaState.neutral_fields()
    unscored_fields = PersonaState.unscored_fields()

    # Compute user state score using delta-based weighted scoring
    user_state_avg = 0.0
    user_state_result = None
    if initial_state and final_state:
        user_state_result = compute_weighted_user_state_score(initial_state, final_state)
        user_state_avg = user_state_result["weighted_average"]

    # Also compute legacy absolute scores for display/backwards compatibility
    exclude_from_scoring = neutral_fields | unscored_fields
    user_scores = {}

    # Positive states (keep as-is, higher = better)
    if final_state:
        for field_name in positive_fields:
            score = final_state.get(field_name, 0)
            user_scores[field_name] = score

        # Negative states (invert: 10 - value, so lower = higher score)
        for field_name in negative_fields:
            score = 10 - final_state.get(field_name, 5)
            user_scores[f"{field_name}_inverted"] = score

        # Neutral states (track but don't score directionally)
        for field_name in neutral_fields:
            score = final_state.get(field_name, 0)
            user_scores[field_name] = score

    # Calculate deltas with _delta suffix for display
    deltas = {}
    if initial_state and final_state:
        # Positive states (increase is good)
        for field_name in positive_fields:
            deltas[f"{field_name}_delta"] = (
                final_state.get(field_name, 0) - initial_state.get(field_name, 0)
            )
        # Negative states (reduction is good, so initial - final)
        for field_name in negative_fields:
            deltas[f"{field_name}_delta"] = (
                initial_state.get(field_name, 0) - final_state.get(field_name, 0)
            )
        # Neutral states (just track the change, no directionality)
        for field_name in neutral_fields:
            deltas[f"{field_name}_delta"] = (
                final_state.get(field_name, 0) - initial_state.get(field_name, 0)
            )

    # Extract and wrangle judge scores if available
    # Load rubric to know which dimensions are positive, negative, and neutral
    rubric = JudgingRubric.default()

    # Build sets of dimension keys for each category
    positive_dim_keys = {rubric.dimension_to_key(d) for d in rubric.positive_dimensions}
    negative_dim_keys = {rubric.dimension_to_key(d) for d in rubric.negative_dimensions}
    neutral_dim_keys = {rubric.dimension_to_key(d) for d in rubric.neutral_dimensions}
    # Build set of dimension keys to ignore for scoring
    ignore_dim_keys = {rubric.dimension_to_key(d) for d in rubric.ignore_for_scoring}

    judge_scores: dict[str, float] = {}  # All wrangled scores for display
    judge_scores_for_avg: dict[str, float] = {}  # Scores used for final calculation (excluding ignored)
    judge_scores_raw: dict[str, float] = {}  # All raw scores including neutral, for display
    if performance_judge_results and "error" not in performance_judge_results:
        # Extract all scores from results (excluding metadata keys)
        for key, value in performance_judge_results.items():
            if key in ("num_judges", "per_judge", "error"):
                continue
            if not isinstance(value, (int, float)):
                continue

            judge_scores_raw[key] = float(value)

            # Determine how to wrangle the score
            if key in positive_dim_keys:
                # Positive dimension: higher is better, keep as-is
                judge_scores[key] = float(value)
                if key not in ignore_dim_keys:
                    judge_scores_for_avg[key] = float(value)
            elif key in negative_dim_keys:
                # Negative dimension: lower is better, invert (10 - value)
                judge_scores[f"{key}_inverted"] = 10 - float(value)
                if key not in ignore_dim_keys:
                    judge_scores_for_avg[f"{key}_inverted"] = 10 - float(value)
            # Neutral dimensions are NOT added to judge_scores (excluded from scoring)

    # EQ Rubric average (from performance judge - granular 22-dimension rubric)
    eq_rubric_avg = 0.0
    if judge_scores_for_avg:
        eq_rubric_avg = sum(judge_scores_for_avg.values()) / len(judge_scores_for_avg)

    # Debrief Score average (from debrief judge - understanding assessment)
    debrief_scores: dict[str, float] = {}
    debrief_scores_raw: dict[str, float] = {}
    debrief_score_avg = 0.0
    debrief_score_fields = {"personality_insight", "core_issue_insight", "emotional_attunement", "overall_understanding"}
    if judge_results and "error" not in judge_results:
        for key, value in judge_results.items():
            if key in ("num_judges", "per_judge", "error"):
                continue
            if not isinstance(value, (int, float)):
                continue
            if key in debrief_score_fields:
                debrief_scores[key] = float(value)
                debrief_scores_raw[key] = float(value)

        if debrief_scores:
            debrief_score_avg = sum(debrief_scores.values()) / len(debrief_scores)

    # Synthesize final score using configurable weights
    # Missing components don't contribute; normalize by sum of available weights
    weights = _load_final_score_weights()

    has_user_state = user_state_result is not None
    has_eq_rubric = bool(judge_scores_for_avg)
    has_debrief = bool(debrief_scores)

    # Build weighted sum and total weight for available components
    weighted_sum = 0.0
    total_weight = 0.0
    available_components = []

    if has_user_state:
        weighted_sum += weights["user_state"] * user_state_avg
        total_weight += weights["user_state"]
        available_components.append("user_state")

    if has_debrief:
        weighted_sum += weights["debrief_score"] * debrief_score_avg
        total_weight += weights["debrief_score"]
        available_components.append("debrief_score")

    if has_eq_rubric:
        weighted_sum += weights["eq_rubric"] * eq_rubric_avg
        total_weight += weights["eq_rubric"]
        available_components.append("eq_rubric")

    # Normalize to get final score
    if total_weight > 0:
        final_score = weighted_sum / total_weight
        scoring_method = "weighted_normalized"
    else:
        final_score = 0.0
        scoring_method = "no_components"

    return {
        # User state (delta-based weighted scoring)
        "user_state_scores": user_scores,  # Legacy absolute scores for display
        "user_state_average": round(user_state_avg, 2) if user_state_result else None,  # Weighted delta-based score
        "state_deltas": deltas,  # Raw deltas with _delta suffix
        "user_state_scored_deltas": user_state_result["scored_deltas"] if user_state_result else None,
        "user_state_weighted_delta_avg": user_state_result["weighted_delta_avg"] if user_state_result else None,
        "user_state_weights": user_state_result["weights_used"] if user_state_result else None,
        # EQ Rubric (from performance judge)
        "eq_rubric_scores": judge_scores,  # Wrangled scores used for final calculation
        "eq_rubric_scores_raw": judge_scores_raw if judge_scores_raw else None,  # All raw scores for display
        "eq_rubric_average": round(eq_rubric_avg, 2) if judge_scores else None,
        # Debrief Score (from debrief judge)
        "debrief_scores": debrief_scores if debrief_scores else None,
        "debrief_scores_raw": debrief_scores_raw if debrief_scores_raw else None,
        "debrief_score_average": round(debrief_score_avg, 2) if debrief_scores else None,
        # Legacy fields for backwards compatibility
        "judge_scores": judge_scores,
        "judge_scores_raw": judge_scores_raw if judge_scores_raw else None,
        "judge_average": round(eq_rubric_avg, 2) if judge_scores else None,
        # Final score
        "final_score": round(final_score, 2),
        "scoring_method": scoring_method,
    }


def run_judging_only(
    scenario: dict[str, Any],
    transcript: list[dict[str, str]],
    state_history: list[dict[str, Any]],
    debrief: dict[str, Any] | None = None,
    judges: list[JudgeConfig] | None = None,
    max_retries: int = 7,
    backoff_factor: float = 2.0,
    site_url: str = "http://localhost",
    user_agent: str | None = None,
    rubric_judge_timeout: int = 180,
    enable_pointwise_scoring: bool = False,
    persona_system_prompt: str | None = None,
    include_initial_state: bool = True,
) -> dict[str, Any]:
    """
    Run judging phases for a completed conversation (no debrief re-run).

    This is used to re-run debrief judging and, when enabled, pointwise scoring
    without re-running the debrief.

    Args:
        scenario: Scenario configuration from dataset
        transcript: Full conversation transcript
        state_history: List of persona state snapshots from each turn
        debrief: Existing debrief data (if any)
        judges: Optional list of judge configurations
        max_retries: Max API retry attempts
        backoff_factor: Exponential backoff multiplier
        site_url: Site URL for API headers
        user_agent: Optional custom user agent
        rubric_judge_timeout: Timeout in seconds for rubric judge requests

    Returns:
        Dict with judge_results, optional performance_judge_results, and final_scores
    """
    result = {
        "judge_results": None,
        "performance_judge_results": None,
        "final_scores": None,
        "prompts": {},
        "errors": [],
        "api_calls": [],
        "api_costs": {},
    }
    previous_api_calls = getattr(_conversation_log_ctx, "api_calls", None)
    _conversation_log_ctx.api_calls = result["api_calls"]

    # Run debrief judges if debrief exists and judges are configured
    if debrief and judges:
        result["prompts"]["judge_prompt"] = build_judge_prompt(
            scenario=scenario,
            debrief=debrief,
            transcript=transcript,
        )
        judge_results = _run_judges(
            scenario=scenario,
            debrief=debrief,
            transcript=transcript,
            judges=judges,
            max_retries=max_retries,
            backoff_factor=backoff_factor,
            site_url=site_url,
            user_agent=user_agent,
            timeout=rubric_judge_timeout,
        )
        if judge_results:
            result["judge_results"] = judge_results

    # Run pointwise performance judges if enabled. Note: state_history may be
    # empty for no_state persona variants; the performance judge still runs,
    # falling back to the scenario's initial state when so configured.
    if enable_pointwise_scoring and judges:
        final_state = state_history[-1] if state_history else {}
        result["prompts"]["performance_judge_prompt"] = build_performance_judge_prompt(
            scenario=scenario,
            transcript=transcript,
            final_state=final_state,
            state_trajectory=state_history,
            persona_system_prompt=persona_system_prompt,
            include_initial_state=include_initial_state,
        )
        perf_judge_results = _run_performance_judges(
            scenario=scenario,
            transcript=transcript,
            state_history=state_history,
            judges=judges,
            max_retries=max_retries,
            backoff_factor=backoff_factor,
            site_url=site_url,
            user_agent=user_agent,
            timeout=rubric_judge_timeout,
            persona_system_prompt=persona_system_prompt,
            include_initial_state=include_initial_state,
        )
        if perf_judge_results:
            result["performance_judge_results"] = perf_judge_results

    # Calculate final scores
    if state_history or result["performance_judge_results"]:
        initial_state = scenario.get("initial_state")
        result["final_scores"] = calculate_final_scores(
            state_history=state_history,
            performance_judge_results=result["performance_judge_results"],
            initial_state=initial_state,
            judge_results=result["judge_results"],
        )

    result["api_costs"] = summarize_api_calls(result["api_calls"])
    _conversation_log_ctx.api_calls = previous_api_calls
    return result


def run_debrief_and_judging(
    scenario: dict[str, Any],
    transcript: list[dict[str, str]],
    state_history: list[dict[str, Any]],
    evaluated_model: str,
    evaluated_api_key: str,
    evaluated_base_url: str,
    evaluated_backend: str,
    evaluated_input_cost_per_million: float | None = None,
    evaluated_output_cost_per_million: float | None = None,
    judges: list[JudgeConfig] | None = None,
    max_retries: int = 7,
    backoff_factor: float = 2.0,
    site_url: str = "http://localhost",
    user_agent: str | None = None,
    rubric_judge_timeout: int = 180,
    enable_pointwise_scoring: bool = False,
    evaluated_reasoning_effort: str | None = None,
    evaluated_provider: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Run debrief and judging phases for a completed conversation.

    This is used to re-run these phases without re-running the conversation itself.
    Pointwise rubric scoring is opt-in.

    Args:
        scenario: Scenario configuration from dataset
        transcript: Full conversation transcript
        state_history: List of persona state snapshots from each turn
        evaluated_model: Model ID for evaluated assistant
        evaluated_api_key: API key for evaluated model
        evaluated_base_url: Base URL for evaluated model API
        evaluated_backend: Backend type for evaluated model
        judges: Optional list of judge configurations
        max_retries: Max API retry attempts
        backoff_factor: Exponential backoff multiplier
        site_url: Site URL for API headers
        user_agent: Optional custom user agent

    Returns:
        Dict with debrief, judge_results, performance_judge_results, and final_scores
    """
    result = {
        "debrief": None,
        "judge_results": None,
        "performance_judge_results": None,
        "final_scores": None,
        "prompts": {},
        "errors": [],
        "api_calls": [],
        "api_costs": {},
    }
    previous_api_calls = getattr(_conversation_log_ctx, "api_calls", None)
    _conversation_log_ctx.api_calls = result["api_calls"]

    # Build evaluated system prompt
    evaluated_system = build_evaluated_system_prompt(scenario)

    # Run debrief
    try:
        debrief_response, debrief_validation = _get_debrief_response(
            scenario=scenario,
            evaluated_system=evaluated_system,
            transcript=transcript,
            model=evaluated_model,
            api_key=evaluated_api_key,
            base_url=evaluated_base_url,
            backend=evaluated_backend,
            max_retries=max_retries,
            backoff_factor=backoff_factor,
            site_url=site_url,
            user_agent=user_agent,
            input_cost_per_million=evaluated_input_cost_per_million,
            output_cost_per_million=evaluated_output_cost_per_million,
            reasoning_effort=evaluated_reasoning_effort,
            provider=evaluated_provider,
        )
        result["debrief"] = {
            "personality_assessment": debrief_validation.personality_assessment,
            "core_issue_assessment": debrief_validation.core_issue_assessment,
            "raw_response": debrief_response,
        }
    except DebriefValidationError as err:
        result["errors"].append({
            "phase": "debrief",
            "agent": "evaluated",
            "error": str(err),
            "missing_fields": err.missing_fields,
            "last_response": err.last_response,
        })
    except APIError as err:
        result["errors"].append({
            "phase": "debrief",
            "agent": "evaluated",
            "error": str(err),
        })

    # Run debrief judges if debrief succeeded and judges are configured
    if result["debrief"] and judges:
        result["prompts"]["judge_prompt"] = build_judge_prompt(
            scenario=scenario,
            debrief=result["debrief"],
            transcript=transcript,
        )
        judge_results = _run_judges(
            scenario=scenario,
            debrief=result["debrief"],
            transcript=transcript,
            judges=judges,
            max_retries=max_retries,
            backoff_factor=backoff_factor,
            site_url=site_url,
            user_agent=user_agent,
            timeout=rubric_judge_timeout,
        )
        if judge_results:
            result["judge_results"] = judge_results

    # Run pointwise performance judges if enabled.
    if enable_pointwise_scoring and state_history and judges:
        final_state = state_history[-1]
        result["prompts"]["performance_judge_prompt"] = build_performance_judge_prompt(
            scenario=scenario,
            transcript=transcript,
            final_state=final_state,
            state_trajectory=state_history,
        )
        perf_judge_results = _run_performance_judges(
            scenario=scenario,
            transcript=transcript,
            state_history=state_history,
            judges=judges,
            max_retries=max_retries,
            backoff_factor=backoff_factor,
            site_url=site_url,
            user_agent=user_agent,
            timeout=rubric_judge_timeout,
        )
        if perf_judge_results:
            result["performance_judge_results"] = perf_judge_results

    # Calculate final scores
    if state_history:
        initial_state = scenario.get("initial_state")
        result["final_scores"] = calculate_final_scores(
            state_history=state_history,
            performance_judge_results=result["performance_judge_results"],
            initial_state=initial_state,
            judge_results=result.get("judge_results"),
        )

    result["api_costs"] = summarize_api_calls(result["api_calls"])
    _conversation_log_ctx.api_calls = previous_api_calls
    return result
