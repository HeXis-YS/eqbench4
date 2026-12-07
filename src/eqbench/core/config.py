"""Configuration management for EQ-Bench evaluation runs."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml


BackendType = Literal["openrouter", "openai", "anthropic", "custom"]
EnsembleMode = Literal["split", "stack"]


def _interpolate_env_vars(value: str) -> str:
    """Replace ${ENV_VAR} patterns with environment variable values."""
    if not isinstance(value, str):
        return value

    pattern = r'\$\{([^}]+)\}'

    def replacer(match):
        env_var = match.group(1)
        env_value = os.getenv(env_var)
        if env_value is None:
            raise ValueError(f"Environment variable {env_var} is not set")
        return env_value

    return re.sub(pattern, replacer, value)


def _interpolate_dict(d: dict[str, Any]) -> dict[str, Any]:
    """Recursively interpolate environment variables in a dictionary."""
    result = {}
    for key, value in d.items():
        if isinstance(value, str):
            result[key] = _interpolate_env_vars(value)
        elif isinstance(value, dict):
            result[key] = _interpolate_dict(value)
        elif isinstance(value, list):
            result[key] = [
                _interpolate_dict(item) if isinstance(item, dict)
                else _interpolate_env_vars(item) if isinstance(item, str)
                else item
                for item in value
            ]
        else:
            result[key] = value
    return result


def _infer_backend(base_url: str) -> BackendType:
    """Infer the API backend type from the base URL."""
    if "anthropic.com" in base_url:
        return "anthropic"
    elif "api.openai.com" in base_url:
        return "openai"
    elif "openrouter.ai" in base_url:
        return "openrouter"
    else:
        return "custom"


def _extract_pricing(d: dict[str, Any]) -> tuple[float | None, float | None]:
    """Extract optional USD-per-million token pricing from model config."""
    pricing = d.get("pricing") or d.get("cost_per_million_tokens") or {}

    input_cost = (
        d.get("input_cost_per_million")
        or d.get("input_usd_per_million_tokens")
        or pricing.get("input")
    )
    output_cost = (
        d.get("output_cost_per_million")
        or d.get("output_usd_per_million_tokens")
        or pricing.get("output")
    )

    return (
        float(input_cost) if input_cost is not None else None,
        float(output_cost) if output_cost is not None else None,
    )


@dataclass
class ModelCredentials:
    """Credentials for accessing a model API."""

    api_key: str
    base_url: str
    backend: BackendType = "openrouter"
    input_cost_per_million: float | None = None
    output_cost_per_million: float | None = None
    provider: dict[str, Any] | None = None
    reasoning_effort: str | None = None
    max_concurrency: int | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ModelCredentials":
        """Create ModelCredentials from a dictionary."""
        api_key = d.get("api_key")
        base_url = d.get("base_url")

        if not api_key:
            raise ValueError("api_key is required in model credentials")
        if not base_url:
            raise ValueError("base_url is required in model credentials")

        backend = d.get("backend") or _infer_backend(base_url)
        input_cost, output_cost = _extract_pricing(d)
        provider = d.get("provider")
        reasoning_effort = d.get("reasoning_effort")
        max_concurrency = d.get("max_concurrency")
        return cls(
            api_key=api_key,
            base_url=base_url,
            backend=backend,
            input_cost_per_million=input_cost,
            output_cost_per_million=output_cost,
            provider=dict(provider) if isinstance(provider, dict) else None,
            reasoning_effort=str(reasoning_effort) if reasoning_effort is not None else None,
            max_concurrency=int(max_concurrency) if max_concurrency is not None else None,
        )


@dataclass
class ModelConfig:
    """Configuration for a single model endpoint."""

    model: str
    api_key: str
    base_url: str
    backend: BackendType = "openrouter"
    input_cost_per_million: float | None = None
    output_cost_per_million: float | None = None
    provider: dict[str, Any] | None = None
    reasoning_effort: str | None = None

    @classmethod
    def from_dict(
        cls,
        d: dict[str, Any],
        model_creds: dict[str, ModelCredentials] | None = None,
    ) -> "ModelConfig":
        """Create ModelConfig from a dictionary (e.g., from YAML).

        If ``model_creds`` contains credentials for ``model``, omitted fields
        (such as ``api_key``, ``base_url``, ``provider``) inherit from those
        credentials while explicit keys in ``d`` (such as role-specific
        ``reasoning_effort``) override them.
        """
        model = d.get("model")
        if not model:
            raise ValueError("model is required in model config")

        base_creds = model_creds.get(model) if model_creds else None
        api_key = d.get("api_key") or (base_creds.api_key if base_creds else None)
        base_url = d.get("base_url") or (base_creds.base_url if base_creds else None)

        if not api_key:
            raise ValueError(f"api_key is required for model '{model}'")
        if not base_url:
            raise ValueError(f"base_url is required for model '{model}'")

        backend = d.get("backend") or (base_creds.backend if base_creds else _infer_backend(base_url))
        input_cost, output_cost = _extract_pricing(d)
        if input_cost is None and base_creds is not None:
            input_cost = base_creds.input_cost_per_million
        if output_cost is None and base_creds is not None:
            output_cost = base_creds.output_cost_per_million

        if "provider" in d:
            provider = dict(d["provider"]) if isinstance(d["provider"], dict) else None
        elif base_creds and base_creds.provider:
            provider = dict(base_creds.provider)
        else:
            provider = None

        if "reasoning_effort" in d:
            raw_effort = d["reasoning_effort"]
            reasoning_effort = str(raw_effort) if raw_effort is not None else None
        elif base_creds is not None:
            reasoning_effort = base_creds.reasoning_effort
        else:
            reasoning_effort = None

        return cls(
            model=model,
            api_key=api_key,
            base_url=base_url,
            backend=backend,
            input_cost_per_million=input_cost,
            output_cost_per_million=output_cost,
            provider=provider,
            reasoning_effort=reasoning_effort,
        )

    @classmethod
    def from_model_id(
        cls,
        model_id: str,
        model_creds: dict[str, ModelCredentials],
    ) -> "ModelConfig":
        """Create ModelConfig by looking up credentials for a model ID.

        Args:
            model_id: The model identifier (e.g., "openai/gpt-4o")
            model_creds: Dict mapping model IDs to their credentials

        Raises:
            ValueError: If no credentials found for model_id
        """
        if model_id not in model_creds:
            raise ValueError(
                f"No credentials found for model '{model_id}'. "
                f"Add it to model_creds in config.yaml. Available models: {list(model_creds.keys())}"
            )

        creds = model_creds[model_id]
        return cls(
            model=model_id,
            api_key=creds.api_key,
            base_url=creds.base_url,
            backend=creds.backend,
            input_cost_per_million=creds.input_cost_per_million,
            output_cost_per_million=creds.output_cost_per_million,
            provider=dict(creds.provider) if creds.provider else None,
            reasoning_effort=creds.reasoning_effort,
        )


@dataclass
class JudgeConfig:
    """Configuration for a judge model."""

    model: str
    api_key: str
    base_url: str
    backend: BackendType = "openrouter"
    input_cost_per_million: float | None = None
    output_cost_per_million: float | None = None
    provider: dict[str, Any] | None = None
    reasoning_effort: str | None = None

    @classmethod
    def from_dict(
        cls,
        d: dict[str, Any],
        model_creds: dict[str, ModelCredentials] | None = None,
    ) -> "JudgeConfig":
        """Create JudgeConfig from a dictionary (e.g., from YAML).

        If ``model_creds`` contains credentials for ``model``, omitted fields
        inherit from those credentials while explicit keys in ``d`` (such as
        role-specific ``reasoning_effort``) override them.
        """
        model = d.get("model")
        if not model:
            raise ValueError("model is required in judge config")

        base_creds = model_creds.get(model) if model_creds else None
        api_key = d.get("api_key") or (base_creds.api_key if base_creds else None)
        base_url = d.get("base_url") or (base_creds.base_url if base_creds else None)

        if not api_key:
            raise ValueError(f"api_key is required for judge model '{model}'")
        if not base_url:
            raise ValueError(f"base_url is required for judge model '{model}'")

        backend = d.get("backend") or (base_creds.backend if base_creds else _infer_backend(base_url))
        input_cost, output_cost = _extract_pricing(d)
        if input_cost is None and base_creds is not None:
            input_cost = base_creds.input_cost_per_million
        if output_cost is None and base_creds is not None:
            output_cost = base_creds.output_cost_per_million

        if "provider" in d:
            provider = dict(d["provider"]) if isinstance(d["provider"], dict) else None
        elif base_creds and base_creds.provider:
            provider = dict(base_creds.provider)
        else:
            provider = None

        if "reasoning_effort" in d:
            raw_effort = d["reasoning_effort"]
            reasoning_effort = str(raw_effort) if raw_effort is not None else None
        elif base_creds is not None:
            reasoning_effort = base_creds.reasoning_effort
        else:
            reasoning_effort = None

        return cls(
            model=model,
            api_key=api_key,
            base_url=base_url,
            backend=backend,
            input_cost_per_million=input_cost,
            output_cost_per_million=output_cost,
            provider=provider,
            reasoning_effort=reasoning_effort,
        )

    @classmethod
    def from_model_id(
        cls,
        model_id: str,
        model_creds: dict[str, ModelCredentials],
    ) -> "JudgeConfig":
        """Create JudgeConfig by looking up credentials for a model ID.

        Args:
            model_id: The model identifier (e.g., "anthropic/claude-sonnet-4-20250514")
            model_creds: Dict mapping model IDs to their credentials

        Raises:
            ValueError: If no credentials found for model_id
        """
        if model_id not in model_creds:
            raise ValueError(
                f"No credentials found for judge model '{model_id}'. "
                f"Add it to model_creds in config.yaml. Available models: {list(model_creds.keys())}"
            )

        creds = model_creds[model_id]
        return cls(
            model=model_id,
            api_key=creds.api_key,
            base_url=creds.base_url,
            backend=creds.backend,
            input_cost_per_million=creds.input_cost_per_million,
            output_cost_per_million=creds.output_cost_per_million,
            provider=dict(creds.provider) if creds.provider else None,
            reasoning_effort=creds.reasoning_effort,
        )


@dataclass
class EvalConfig:
    """Complete configuration for an evaluation run."""

    # Models - now lists to support ensembles
    persona_models: list[ModelConfig]
    evaluated_model: ModelConfig
    judges: list[JudgeConfig] = field(default_factory=list)
    pairwise_judges: list[JudgeConfig] = field(default_factory=list)

    # Ensemble modes
    persona_model_ensemble_mode: EnsembleMode = "split"
    judge_model_ensemble_mode: EnsembleMode = "split"
    pairwise_ensemble_mode: EnsembleMode = "split"

    # Run parameters
    run_id: str = "1"
    num_turns: int = 8
    max_scenarios: int | None = 120
    convos_per_scenario: int = 1
    parallelism: int = 4

    # Paths
    dataset_path: Path = field(default_factory=lambda: Path("datasets/test.json"))
    output_path: Path = field(default_factory=lambda: Path("results/r1.json"))
    prompts_dir: Path = field(default_factory=lambda: Path("prompts"))

    # API settings
    max_retries: int = 7
    backoff_factor: float = 2.0
    site_url: str = "http://localhost"

    # Timeout settings (in seconds)
    evaluated_model_timeout: int = 180
    rubric_judge_timeout: int = 180
    elo_judge_timeout: int = 180

    # Optional custom user agent for HTTP headers
    user_agent: str | None = None

    # Scoring control
    enable_pointwise_scoring: bool = True  # Include pointwise performance-judge rubric scoring

    # Model tendency summary stage
    enable_model_summary: bool = True            # Run the summariser stage after ELO
    summary_model: str = "google/gemini-3.1-pro-preview"
    summary_max_transcripts: int = 20            # Transcripts per stage (three disjoint stages)

    # Re-run modes
    redo_judging: bool = False  # Re-run only judging for completed conversations

    # Model credentials (for building additional judge configs at runtime)
    model_creds: dict[str, "ModelCredentials"] = field(default_factory=dict)


def load_yaml_config(config_path: Path) -> dict[str, Any]:
    """Load and interpolate a YAML config file."""
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        raw_config = yaml.safe_load(f)

    if raw_config is None:
        return {}

    return _interpolate_dict(raw_config)


def _find_config_file(config_path: Path | None = None) -> Path | None:
    """Find the config file, checking multiple locations."""
    if config_path and config_path.exists():
        return config_path

    # Check common locations
    candidates = [
        Path("config.yaml"),
        Path("config.yml"),
        Path(".eqbench/config.yaml"),
        Path.home() / ".eqbench" / "config.yaml",
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    return None


def _load_model_creds(yaml_config: dict[str, Any]) -> dict[str, ModelCredentials]:
    """Load the model_creds mapping from config.

    Args:
        yaml_config: Parsed YAML config

    Returns:
        Dict mapping model IDs to their credentials
    """
    from eqbench.core.api_client import (
        register_model_concurrency_limits,
        register_model_providers,
    )

    model_creds: dict[str, ModelCredentials] = {}

    creds_config = yaml_config.get("model_creds", {})
    for model_id, creds_dict in creds_config.items():
        try:
            model_creds[model_id] = ModelCredentials.from_dict(creds_dict)
        except ValueError as e:
            raise ValueError(f"Invalid credentials for model '{model_id}': {e}") from e

    register_model_providers(
        {m: c.provider for m, c in model_creds.items() if c.provider}
    )
    register_model_concurrency_limits(
        {m: c.max_concurrency for m, c in model_creds.items() if c.max_concurrency}
    )
    return model_creds


def load_config(
    # CLI overrides for models (comma-separated strings)
    persona_models: str | None = None,
    evaluated_model: str | None = None,
    judge_models: str | None = None,
    # Ensemble modes
    persona_model_ensemble_mode: str | None = None,
    judge_model_ensemble_mode: str | None = None,
    pairwise_ensemble_mode: str | None = None,
    # Run parameters
    num_turns: int = 8,
    max_scenarios: int | None = 120,
    convos_per_scenario: int = 1,
    parallelism: int = 4,
    dataset_path: str | Path | None = None,
    output_path: str | Path = "results/r1.json",
    run_id: str = "1",
    config_file: str | Path | None = None,
    enable_pointwise_scoring: bool = True,
    redo_judging: bool = False,
    enable_model_summary: bool | None = None,
    summary_model: str | None = None,
) -> EvalConfig:
    """
    Load evaluation configuration from config.yaml and CLI arguments.

    Priority: CLI args > config.yaml

    Config file is searched in:
    1. Explicit path via config_file parameter
    2. ./config.yaml or ./config.yml
    3. ./.eqbench/config.yaml
    4. ~/.eqbench/config.yaml

    When models are specified via CLI (--persona-models, --evaluated-model, --pointwise-judges),
    their credentials are looked up in the model_creds section of config.yaml.
    """
    # Find and load config file
    config_path = _find_config_file(Path(config_file) if config_file else None)

    if config_path is None:
        raise FileNotFoundError(
            "No config.yaml found. Create one in the current directory or at ~/.eqbench/config.yaml. "
            "See config.yaml.example for the required format."
        )

    yaml_config = load_yaml_config(config_path)

    # Extract API settings from config
    api_config = yaml_config.get("api", {})
    max_retries = api_config.get("max_retries", 7)
    backoff_factor = api_config.get("backoff_factor", 2.0)
    site_url = api_config.get("site_url", "http://localhost")
    user_agent = api_config.get("user_agent")
    evaluated_model_timeout = api_config.get("evaluated_model_timeout", 180)
    rubric_judge_timeout = api_config.get("rubric_judge_timeout", 180)
    elo_judge_timeout = api_config.get("elo_judge_timeout", 180)

    # Load model credentials lookup table
    model_creds = _load_model_creds(yaml_config)

    # Build persona model configs
    persona_model_cfgs: list[ModelConfig] = []

    if persona_models:
        # CLI override: comma-separated model names, lookup credentials
        for model_name in persona_models.split(","):
            model_name = model_name.strip()
            if not model_name:
                continue
            persona_model_cfgs.append(ModelConfig.from_model_id(model_name, model_creds))
    else:
        # Load from config: supports model_creds ID strings or role override/inline dicts
        for pm_config in yaml_config.get("persona_models") or []:
            if isinstance(pm_config, str):
                persona_model_cfgs.append(ModelConfig.from_model_id(pm_config, model_creds))
            else:
                persona_model_cfgs.append(ModelConfig.from_dict(pm_config, model_creds=model_creds))

    if not persona_model_cfgs:
        raise ValueError("No persona models configured. Add persona_models to config.yaml or use --persona-models.")

    # Build evaluated model config
    if evaluated_model:
        # CLI override: lookup credentials
        evaluated_cfg = ModelConfig.from_model_id(evaluated_model, model_creds)
    else:
        eval_config = yaml_config.get("evaluated_model")
        if not eval_config:
            raise ValueError("No evaluated model configured. Add evaluated_model to config.yaml or use --evaluated-model.")
        if isinstance(eval_config, str):
            evaluated_cfg = ModelConfig.from_model_id(eval_config, model_creds)
        else:
            evaluated_cfg = ModelConfig.from_dict(eval_config, model_creds=model_creds)

    # Build judge model configs
    judge_cfgs: list[JudgeConfig] = []

    if judge_models:
        # CLI override: comma-separated model names, lookup credentials
        for model_name in judge_models.split(","):
            model_name = model_name.strip()
            if not model_name:
                continue
            judge_cfgs.append(JudgeConfig.from_model_id(model_name, model_creds))
    else:
        # Load from config: supports model_creds ID strings or role override/inline dicts
        for jm_config in yaml_config.get("judge_models") or []:
            if isinstance(jm_config, str):
                judge_cfgs.append(JudgeConfig.from_model_id(jm_config, model_creds))
            else:
                judge_cfgs.append(JudgeConfig.from_dict(jm_config, model_creds=model_creds))

    # Optional dedicated pairwise ELO judge configs from YAML
    pairwise_judge_cfgs: list[JudgeConfig] = []
    for pj_config in yaml_config.get("pairwise_judges") or []:
        if isinstance(pj_config, str):
            pairwise_judge_cfgs.append(JudgeConfig.from_model_id(pj_config, model_creds))
        else:
            pairwise_judge_cfgs.append(JudgeConfig.from_dict(pj_config, model_creds=model_creds))

    # Ensemble modes (CLI overrides config)
    persona_ensemble: EnsembleMode = persona_model_ensemble_mode or yaml_config.get("persona_model_ensemble_mode", "split")
    judge_ensemble: EnsembleMode = judge_model_ensemble_mode or yaml_config.get("judge_model_ensemble_mode", "split")
    pairwise_ensemble: EnsembleMode = pairwise_ensemble_mode or yaml_config.get("pairwise_ensemble_mode", "split")

    # Validate ensemble modes
    if persona_ensemble not in ("split", "stack"):
        raise ValueError(f"Invalid persona_model_ensemble_mode: {persona_ensemble}. Must be 'split' or 'stack'.")
    if judge_ensemble not in ("split", "stack"):
        raise ValueError(f"Invalid judge_model_ensemble_mode: {judge_ensemble}. Must be 'split' or 'stack'.")
    if pairwise_ensemble not in ("split", "stack"):
        raise ValueError(f"Invalid pairwise_ensemble_mode: {pairwise_ensemble}. Must be 'split' or 'stack'.")

    # Validate stack mode constraints
    if persona_ensemble == "stack" and len(persona_model_cfgs) != convos_per_scenario:
        raise ValueError(
            f"In 'stack' mode for persona models, the number of persona models ({len(persona_model_cfgs)}) "
            f"must equal convos_per_scenario ({convos_per_scenario})."
        )

    # Resolve paths (CLI overrides YAML dataset_path)
    effective_dataset = dataset_path or yaml_config.get("dataset_path")
    if effective_dataset:
        ds_path = Path(effective_dataset)
    else:
        # Try to find default dataset in package
        import eqbench
        pkg_dir = Path(eqbench.__file__).parent
        default_ds = pkg_dir / "datasets" / "test.json"
        if default_ds.exists():
            ds_path = default_ds
        else:
            # Fall back to relative path
            ds_path = Path("src/eqbench/datasets/test.json")

    from eqbench.core.prompts import set_prompt_lang

    configured_lang = yaml_config.get("prompt_lang")
    if configured_lang:
        set_prompt_lang(str(configured_lang))
    elif ds_path.name.endswith("_zh.json"):
        set_prompt_lang("zh")
    else:
        set_prompt_lang("en")
    out_path = Path(output_path)

    # Model tendency summary settings (CLI overrides config.yaml)
    if enable_model_summary is None:
        enable_model_summary = yaml_config.get("enable_model_summary", True)
    summary_model_id = summary_model or yaml_config.get("summary_model", "google/gemini-3.1-pro-preview")
    summary_max_transcripts = yaml_config.get("summary_max_transcripts", 20)

    return EvalConfig(
        persona_models=persona_model_cfgs,
        evaluated_model=evaluated_cfg,
        judges=judge_cfgs,
        pairwise_judges=pairwise_judge_cfgs,
        persona_model_ensemble_mode=persona_ensemble,
        judge_model_ensemble_mode=judge_ensemble,
        pairwise_ensemble_mode=pairwise_ensemble,
        run_id=run_id,
        num_turns=num_turns,
        max_scenarios=max_scenarios,
        convos_per_scenario=convos_per_scenario,
        parallelism=parallelism,
        dataset_path=ds_path,
        output_path=out_path,
        max_retries=max_retries,
        backoff_factor=backoff_factor,
        site_url=site_url,
        evaluated_model_timeout=evaluated_model_timeout,
        rubric_judge_timeout=rubric_judge_timeout,
        elo_judge_timeout=elo_judge_timeout,
        user_agent=user_agent,
        enable_pointwise_scoring=enable_pointwise_scoring,
        enable_model_summary=enable_model_summary,
        summary_model=summary_model_id,
        summary_max_transcripts=summary_max_transcripts,
        redo_judging=redo_judging,
        model_creds=model_creds,
    )
