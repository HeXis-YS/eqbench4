"""API client for LLM completions supporting multiple backends."""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from threading import BoundedSemaphore, Lock
from typing import Any, Literal

import requests

logger = logging.getLogger(__name__)

_OPENROUTER_REASONING_REQUIRED: set[str] = set()
_OPENROUTER_REASONING_REQUIRED_LOCK = Lock()
_OPENROUTER_PROVIDER_MAP: dict[str, dict[str, Any]] = {}
_OPENROUTER_PROVIDER_LOCK = Lock()
_MODEL_CONCURRENCY_SEMAPHORES: dict[str, BoundedSemaphore] = {}


def register_model_providers(providers: dict[str, dict[str, Any]]) -> None:
    """Register per-model OpenRouter provider routing locks (e.g. from config.yaml)."""
    with _OPENROUTER_PROVIDER_LOCK:
        for model_id, provider_cfg in providers.items():
            if provider_cfg:
                _OPENROUTER_PROVIDER_MAP[model_id] = dict(provider_cfg)


def register_model_concurrency_limits(limits: dict[str, int]) -> None:
    """Register per-model in-flight HTTP concurrency caps (queued via semaphore)."""
    with _OPENROUTER_PROVIDER_LOCK:
        for model_id, limit in limits.items():
            if isinstance(limit, int) and limit > 0:
                _MODEL_CONCURRENCY_SEMAPHORES[model_id] = BoundedSemaphore(limit)


def _resolve_openrouter_provider(
    model: str,
    provider: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Return explicit provider routing or fall back to registered model lock."""
    if provider is not None:
        return dict(provider)
    with _OPENROUTER_PROVIDER_LOCK:
        registered = _OPENROUTER_PROVIDER_MAP.get(model)
        return dict(registered) if registered is not None else None

# Pattern to match thinking tags: <think>, <thinking>, <reasoning> and their closing tags
THINKING_TAG_PATTERN = re.compile(
    r"<(think|thinking|reasoning)>.*?</\1>",
    re.DOTALL | re.IGNORECASE,
)


def _strip_thinking_tags(content: str) -> str:
    """Remove thinking tags and their contents from LLM response."""
    return THINKING_TAG_PATTERN.sub("", content).strip()


def _requires_adaptive_thinking(model: str) -> bool:
    """Whether an Anthropic model uses the newer adaptive-thinking API.

    These models reject the older ``thinking.type`` values ``disabled`` and
    ``enabled``; thinking is controlled via ``thinking.type=adaptive`` plus
    ``output_config.effort`` (low|medium|high|xhigh|max). Thinking cannot be
    fully disabled on these models -- ``low`` only minimises it.
    """
    return model == "claude-sonnet-5" or "fable" in model.lower()


def _reasoning_is_mandatory(response: requests.Response | None) -> bool:
    """Return whether OpenRouter rejected an explicit reasoning opt-out."""
    if response is None or response.status_code != 400:
        return False
    body = (response.text or "").lower()
    return "reasoning is mandatory" in body and "cannot be disabled" in body


def _remember_reasoning_required(model: str) -> None:
    with _OPENROUTER_REASONING_REQUIRED_LOCK:
        _OPENROUTER_REASONING_REQUIRED.add(model)


class APIError(Exception):
    """Custom exception for API-related errors."""

    pass


class TruncatedResponseError(APIError):
    """Raised when the model response was truncated by a token limit (finish_reason=length)."""

    pass


_RETRYABLE_4XX_STATUS_CODES = frozenset({408, 409, 429})


def _is_non_retryable_http_error(response: requests.Response | None) -> bool:
    """Return True for deterministic HTTP 4xx errors that should fail fast."""
    if response is None:
        return False
    status = getattr(response, "status_code", None)
    return isinstance(status, int) and 400 <= status < 500 and status not in _RETRYABLE_4XX_STATUS_CODES


BackendType = Literal["openrouter", "openai", "anthropic", "custom"]
RequestRole = Literal["evaluated", "persona", "judge"]


def _resolve_reasoning_effort(
    model: str,
    request_role: RequestRole | None,
    reasoning_effort: str | None,
) -> str | None:
    """Return caller-supplied reasoning effort without silent model-specific overrides."""
    _ = (model, request_role)
    return reasoning_effort


@dataclass
class CompletionResult:
    """LLM completion content plus provider usage/cost metadata."""

    content: str
    model: str
    backend: BackendType
    usage: dict[str, Any]
    cost_usd: float | None = None
    cost_source: str = "unavailable"
    response_id: str | None = None
    provider: str | None = None
    system_fingerprint: str | None = None
    raw_response: dict[str, Any] | None = None

    def api_call_record(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        """Return a compact JSON-serializable usage/cost ledger entry."""
        record: dict[str, Any] = {
            "model": self.model,
            "backend": self.backend,
            "provider": self.provider,
            "system_fingerprint": self.system_fingerprint,
            "response_id": self.response_id,
            "usage": self.usage,
            "cost_usd": self.cost_usd,
            "cost_source": self.cost_source,
        }
        if extra:
            record.update(extra)
        return record


def get_completion(
    model: str,
    messages: list[dict[str, str]],
    api_key: str,
    base_url: str,
    backend: BackendType = "openrouter",
    max_retries: int = 7,
    backoff_factor: float = 2.0,
    max_tokens: int | None = None,
    temperature: float | None = None,
    site_url: str = "http://localhost",
    user_agent: str | None = None,
    timeout: int = 180,
    input_cost_per_million: float | None = None,
    output_cost_per_million: float | None = None,
    anthropic_thinking: bool | dict[str, Any] = False,
    reasoning_effort: str | None = None,
    request_role: RequestRole | None = None,
    provider: dict[str, Any] | None = None,
) -> str:
    """
    Get a completion from an LLM API with automatic retries.

    Supports:
        - OpenRouter (default)
        - OpenAI-compatible APIs
        - Anthropic Claude API

    Args:
        model: Model identifier (e.g., "openai/gpt-4o", "claude-3-5-sonnet")
        messages: Conversation messages in OpenAI format
        api_key: API key for authentication
        base_url: Base URL for the API endpoint
        backend: API backend type
        max_retries: Maximum retry attempts
        backoff_factor: Exponential backoff multiplier
        max_tokens: Maximum tokens in response
        temperature: Sampling temperature
        site_url: Site URL for OpenRouter headers
        user_agent: Optional custom user agent
        timeout: Request timeout in seconds

    Returns:
        The assistant's response content as a string.

    Raises:
        APIError: If all retries fail or response is invalid.
    """
    result = get_completion_with_metadata(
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
        anthropic_thinking=anthropic_thinking,
        reasoning_effort=reasoning_effort,
        request_role=request_role,
        provider=provider,
    )
    return result.content


def get_completion_with_metadata(
    model: str,
    messages: list[dict[str, str]],
    api_key: str,
    base_url: str,
    backend: BackendType = "openrouter",
    max_retries: int = 7,
    backoff_factor: float = 2.0,
    max_tokens: int | None = None,
    temperature: float | None = None,
    site_url: str = "http://localhost",
    user_agent: str | None = None,
    timeout: int = 180,
    input_cost_per_million: float | None = None,
    output_cost_per_million: float | None = None,
    anthropic_thinking: bool | dict[str, Any] = False,
    reasoning_effort: str | None = None,
    request_role: RequestRole | None = None,
    provider: dict[str, Any] | None = None,
) -> CompletionResult:
    """Get a completion and return content with usage/cost metadata."""
    if not api_key:
        raise APIError(f"API key is missing for model {model}")

    reasoning_effort = _resolve_reasoning_effort(
        model=model,
        request_role=request_role,
        reasoning_effort=reasoning_effort,
    )

    # Build request based on backend type
    if backend == "anthropic":
        headers, payload, api_url = _build_anthropic_request(
            model, messages, api_key, base_url, max_tokens, thinking_enabled=anthropic_thinking
        )
    else:
        resolved_provider = (
            _resolve_openrouter_provider(model, provider)
            if "openrouter.ai" in base_url
            else None
        )
        headers, payload, api_url = _build_openai_request(
            model, messages, api_key, base_url, max_tokens, temperature, site_url, user_agent,
            reasoning_effort=reasoning_effort,
            provider=resolved_provider,
        )

    # Retry loop
    sem = _MODEL_CONCURRENCY_SEMAPHORES.get(model)
    for attempt in range(max_retries):
        try:
            if sem is not None:
                with sem:
                    resp = requests.post(
                        api_url, headers=headers, json=payload, timeout=timeout
                    )
            else:
                resp = requests.post(
                    api_url, headers=headers, json=payload, timeout=timeout
                )

            if resp.status_code >= 400:
                _log_error_response(resp, api_url, payload)

            resp.raise_for_status()
            data = resp.json()

            if "error" in data:
                raise APIError(f"API error: {data['error']}")

            # Parse response based on backend
            if backend == "anthropic":
                content = _parse_anthropic_response(data)
            else:
                content = _parse_openai_response(data, model)

            # Strip thinking tags from response
            content = _strip_thinking_tags(content)

            if content and content.strip():
                return _build_completion_result(
                    data=data,
                    content=content,
                    model=model,
                    backend=backend,
                    base_url=base_url,
                    input_cost_per_million=input_cost_per_million,
                    output_cost_per_million=output_cost_per_million,
                )

            raise APIError("Received empty content from API")

        except TruncatedResponseError:
            # Do not silently accept or blindly retry truncated responses.
            raise

        except requests.exceptions.RequestException as err:
            logger.warning(f"[{model}] attempt {attempt + 1}/{max_retries} failed: {err}")
            error_response = getattr(err, "response", None)
            if "openrouter.ai" in base_url and _reasoning_is_mandatory(error_response):
                _remember_reasoning_required(model)
                payload["reasoning"] = {"enabled": True}
                logger.warning(
                    "[%s] OpenRouter requires reasoning; enabling it for this retry and future calls",
                    model,
                )
                continue
            if _is_non_retryable_http_error(error_response):
                raise APIError(
                    f"Non-retryable HTTP {error_response.status_code} for {model}: {err}"
                ) from err
            if attempt + 1 == max_retries:
                raise APIError(f"Giving up after {max_retries} tries: {err}") from err
            time.sleep(backoff_factor**attempt)

        except APIError as err:
            logger.warning(f"[{model}] attempt {attempt + 1}/{max_retries} failed: {err}")
            if attempt + 1 == max_retries:
                raise APIError(f"Giving up after {max_retries} tries: {err}") from err
            time.sleep(backoff_factor**attempt)

        except Exception as err:
            logger.error(f"Unexpected error during API call for {model}: {err}", exc_info=True)
            if attempt + 1 == max_retries:
                raise APIError(f"Giving up after {max_retries} tries: {err}") from err
            time.sleep(backoff_factor**attempt)

    raise APIError("Unexpected fall-through in retry loop")


def _build_completion_result(
    data: dict[str, Any],
    content: str,
    model: str,
    backend: BackendType,
    input_cost_per_million: float | None,
    output_cost_per_million: float | None,
    base_url: str = "",
) -> CompletionResult:
    usage = data.get("usage") or {}
    cost_usd, cost_source = _extract_cost_usd(
        usage=usage,
        backend=backend,
        input_cost_per_million=input_cost_per_million,
        output_cost_per_million=output_cost_per_million,
    )
    inferred_provider = data.get("provider")
    if not inferred_provider:
        if backend == "anthropic":
            inferred_provider = "Anthropic"
        elif "featherless.ai" in base_url:
            inferred_provider = "Featherless"
    return CompletionResult(
        content=content,
        model=model,
        backend=backend,
        usage=usage,
        cost_usd=cost_usd,
        cost_source=cost_source,
        response_id=data.get("id"),
        provider=inferred_provider,
        system_fingerprint=data.get("system_fingerprint"),
        raw_response=data,
    )


def _extract_cost_usd(
    usage: dict[str, Any],
    backend: BackendType,
    input_cost_per_million: float | None,
    output_cost_per_million: float | None,
) -> tuple[float | None, str]:
    """Extract provider cost or estimate from configured per-million-token pricing."""
    provider_cost = usage.get("cost")
    if isinstance(provider_cost, (int, float)):
        return float(provider_cost), "provider_usage.cost"

    if input_cost_per_million is None or output_cost_per_million is None:
        return None, "unavailable"

    if backend == "anthropic":
        cost = _estimate_anthropic_cost(
            usage, input_cost_per_million, output_cost_per_million
        )
        return cost, "estimated_from_anthropic_usage"

    prompt_tokens = usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0
    completion_tokens = usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0
    cost = (
        (float(prompt_tokens) * input_cost_per_million)
        + (float(completion_tokens) * output_cost_per_million)
    ) / 1_000_000
    return cost, "estimated_from_token_usage"


def _estimate_anthropic_cost(
    usage: dict[str, Any],
    input_cost_per_million: float,
    output_cost_per_million: float,
) -> float:
    """Estimate Anthropic direct API cost from usage fields.

    Anthropic reports regular input, output, cache read, and cache creation
    tokens separately. Cache reads are 0.1x input price; ephemeral cache writes
    are 1.25x for 5m and 2x for 1h when the detailed fields are available.
    """
    input_tokens = float(usage.get("input_tokens") or 0)
    output_tokens = float(usage.get("output_tokens") or 0)
    cache_read_tokens = float(usage.get("cache_read_input_tokens") or 0)

    cache_creation = usage.get("cache_creation") or {}
    cache_5m_tokens = float(cache_creation.get("ephemeral_5m_input_tokens") or 0)
    cache_1h_tokens = float(cache_creation.get("ephemeral_1h_input_tokens") or 0)

    detailed_cache_tokens = cache_5m_tokens + cache_1h_tokens
    total_cache_creation_tokens = float(usage.get("cache_creation_input_tokens") or 0)
    fallback_cache_tokens = max(0.0, total_cache_creation_tokens - detailed_cache_tokens)

    input_cost = (
        input_tokens
        + cache_read_tokens * 0.1
        + cache_5m_tokens * 1.25
        + cache_1h_tokens * 2.0
        + fallback_cache_tokens * 1.25
    ) * input_cost_per_million
    output_cost = output_tokens * output_cost_per_million
    return (input_cost + output_cost) / 1_000_000


def _build_anthropic_request(
    model: str,
    messages: list[dict[str, str]],
    api_key: str,
    base_url: str,
    max_tokens: int | None,
    thinking_enabled: bool | dict[str, Any] = False,
) -> tuple[dict[str, str], dict[str, Any], str]:
    """Build request for Anthropic Claude API."""
    # Ensure URL ends with /messages
    api_url = base_url.rstrip("/")
    if not api_url.endswith("/messages"):
        api_url = f"{api_url}/v1/messages"

    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }

    # Convert messages: extract system message, convert rest
    anthropic_messages = []
    system_message = None

    for msg in messages:
        if msg["role"] == "system":
            system_message = msg["content"]
        else:
            anthropic_messages.append({"role": msg["role"], "content": msg["content"]})

    # Anthropic API requires max_tokens; fall back to 16384 when caller leaves it unrestricted.
    payload: dict[str, Any] = {
        "model": model,
        "messages": anthropic_messages,
        "max_tokens": max_tokens if max_tokens is not None else 16384,
    }

    if isinstance(thinking_enabled, dict):
        thinking_config = dict(thinking_enabled)
        output_config = thinking_config.pop("output_config", None)
        payload["thinking"] = thinking_config
        if output_config:
            payload["output_config"] = output_config
    elif _requires_adaptive_thinking(model):
        # Newer models (e.g. claude-fable-5) only support adaptive thinking;
        # type=disabled/enabled are rejected. Thinking can't be fully turned
        # off, so use the lowest effort to minimise it.
        payload["thinking"] = {"type": "adaptive"}
        payload["output_config"] = {"effort": "high" if thinking_enabled else "low"}
    elif thinking_enabled:
        payload["thinking"] = {"type": "enabled", "budget_tokens": 1024}
    else:
        payload["thinking"] = {"type": "disabled"}

    if system_message:
        payload["system"] = system_message

    return headers, payload, api_url


def _build_openai_request(
    model: str,
    messages: list[dict[str, str]],
    api_key: str,
    base_url: str,
    max_tokens: int | None,
    temperature: float | None,
    site_url: str,
    user_agent: str | None,
    reasoning_effort: str | None = None,
    provider: dict[str, Any] | None = None,
) -> tuple[dict[str, str], dict[str, Any], str]:
    """Build request for OpenAI-compatible API (including OpenRouter)."""
    # Ensure URL ends with /chat/completions
    api_url = base_url.rstrip("/")
    if not api_url.endswith("/chat/completions"):
        api_url = f"{api_url}/chat/completions"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    # OpenRouter-specific headers
    if "openrouter.ai" in base_url:
        headers["HTTP-Referer"] = site_url
        headers["X-Title"] = "EQ-Bench"
        if user_agent:
            headers["User-Agent"] = user_agent

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens

    if provider and "openrouter.ai" in base_url:
        payload["provider"] = dict(provider)

    # Omit reasoning controls by default so models use their native defaults
    # unless reasoning_effort is explicitly configured.
    reasoning_config: dict[str, Any] | None = None

    if reasoning_effort == "default":
        # Omit the field and let the provider/model choose its normal default.
        reasoning_config = None
    elif reasoning_effort is not None:
        if reasoning_effort not in {"none", "minimal", "low", "medium", "high", "xhigh", "max"}:
            raise ValueError(f"Unsupported reasoning effort: {reasoning_effort}")
        # If OpenRouter has already reported that this model cannot disable
        # reasoning, retain the low-reasoning intent without repeating a known
        # invalid opt-out.
        effective_effort = (
            "minimal"
            if reasoning_effort == "none" and model in _OPENROUTER_REASONING_REQUIRED
            else reasoning_effort
        )
        reasoning_config = {"effort": effective_effort}

    if reasoning_config is not None:
        if "openrouter.ai" in base_url:
            payload["reasoning"] = reasoning_config
        elif "effort" in reasoning_config:
            # The standard OpenAI-compatible field used by providers such as
            # Google's Gemini endpoint. OpenRouter instead uses the nested
            # ``reasoning`` object above.
            payload["reasoning_effort"] = reasoning_config["effort"]

    return headers, payload, api_url


def _parse_anthropic_response(data: dict[str, Any]) -> str:
    """Parse response from Anthropic API."""
    if data.get("stop_reason") == "max_tokens":
        raise TruncatedResponseError("Anthropic response truncated due to max_tokens limit (stop_reason=max_tokens)")

    content_blocks = data.get("content", [])
    if not content_blocks:
        raise APIError("No content in Anthropic API response")

    content = ""
    for block in content_blocks:
        if block.get("type") == "text":
            content += block.get("text", "")

    return content


def _parse_openai_response(data: dict[str, Any], model: str) -> str:
    """Parse response from OpenAI-compatible API."""
    choices = data.get("choices", [])
    if not choices:
        raise APIError("No choices in API response")

    first_choice = choices[0]
    message = first_choice.get("message", {})
    content = message.get("content") or ""

    finish_reason = first_choice.get("finish_reason")
    if finish_reason == "length":
        logger.error(f"Response truncated due to length limit (finish_reason=length) for {model}")
        raise TruncatedResponseError(
            f"Response truncated due to length limit (finish_reason=length) for {model}"
        )

    return content


def _log_error_response(resp: requests.Response, api_url: str, payload: dict[str, Any]) -> None:
    """Log detailed error information for failed requests."""
    try:
        resp_body = resp.json()
    except ValueError:
        resp_body = resp.text or "<empty body>"

    # Sanitize payload to hide API keys
    safe_payload = {k: v for k, v in payload.items() if "key" not in k.lower()}

    logger.error(
        "HTTP %s from %s\nRequest payload:\n%s\nResponse body:\n%s",
        resp.status_code,
        api_url,
        json.dumps(safe_payload, indent=2, ensure_ascii=False),
        json.dumps(resp_body, indent=2, ensure_ascii=False)
        if isinstance(resp_body, (dict, list))
        else resp_body,
    )
