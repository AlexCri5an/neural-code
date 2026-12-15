"""Data schemas and configurations for the experiment."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


#validate model settings as soon as the yaml is loaded
class ModelConfig(BaseModel):
    name: str
    api_base: str
    api_key_env: str = "OPENROUTER_API_KEY"
    temperature: float | None = 0.7
    max_tokens: int | None = None
    reasoning_effort: str | None = "low"
    agentic_reasoning_effort: str | None = None
    input_cost_per_million_tokens: float | None = Field(default=None, ge=0)
    cached_input_cost_per_million_tokens: float | None = Field(default=None, ge=0)
    output_cost_per_million_tokens: float | None = Field(default=None, ge=0)
    provider: str | None = None
    provider_order: list[str] | None = None
    provider_sort: str | None = "price"
    quantizations: list[str] | None = None

    #leave costs blank when the provider rates are unknown
    def estimate_cost_usd(
        self,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        cached_prompt_tokens: int = 0,
    ) -> float | None:
        """Estimate token charges from configured per-million-token rates."""
        if (
            self.input_cost_per_million_tokens is None
            or self.output_cost_per_million_tokens is None
        ):
            return None
        cached = min(max(cached_prompt_tokens, 0), max(prompt_tokens, 0))
        regular = max(prompt_tokens, 0) - cached
        cached_rate = (
            self.cached_input_cost_per_million_tokens
            if self.cached_input_cost_per_million_tokens is not None
            else self.input_cost_per_million_tokens
        )
        return (
            regular * self.input_cost_per_million_tokens
            + cached * cached_rate
            + max(completion_tokens, 0) * self.output_cost_per_million_tokens
        ) / 1_000_000


class SamplingConfig(BaseModel):
    n_samples: int = 3
    max_clarification_turns: int = 3
    proxy_model: str | None = None
    proxy_api_base: str = "https://openrouter.ai/api/v1"
    proxy_api_key_env: str = "OPENROUTER_API_KEY"


class ConditionConfig(BaseModel):
    id: Literal["A", "B"]
    name: str


#keep models, sampling, and conditions in one checked config
class ExperimentConfig(BaseModel):
    models: list[ModelConfig]
    sampling: SamplingConfig
    conditions: list[ConditionConfig]

    @classmethod
    def from_yaml(cls, path: Path | str) -> ExperimentConfig:
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls(**data)


#normalize task records before they reach the inference code
class TaskPair(BaseModel):
    model_config = {"extra": "ignore"}

    task_id: str
    task_level: Literal["function", "agentic"]
    source_benchmark: Literal["McEval-Hard", "SWE-bench Verified"]
    language: str
    clear_prompt: str
    underspecified_prompt: str
    deleted_text: str
    ground_truth_answer: str
    test_suite_path: str | None = None
    instance_id: str | None = None
    repo: str | None = None
    base_commit: str | None = None
    fail_to_pass: list[str] = Field(default_factory=list, alias="FAIL_TO_PASS")
    pass_to_pass: list[str] = Field(default_factory=list, alias="PASS_TO_PASS")
    selection_notes: str = ""
    curator: str = "Alexandru Crisan"
    curated_at: str = Field(default_factory=lambda: datetime.now(UTC).strftime("%Y-%m-%d"))


class ParsedOutput(BaseModel):
    type: Literal["code", "question", "both", "empty", "invalid"]
    question_text: str | None = None
    code: str | None = None


class TokenUsage(BaseModel):
    prompt: int = 0
    cached_prompt: int = 0
    completion: int = 0
    reasoning: int = 0
    cost: float | None = None
    cost_source: str | None = None


#use one schema for logs written by every pipeline stage
class LogEntry(BaseModel):
    log_id: str
    attempt_id: str | None = None
    task_id: str
    task_level: Literal["function", "agentic"]
    variant: Literal["clear", "underspecified"]
    model: str
    condition: Literal["A", "B"]
    sample_index: int
    turn_index: int
    phase: Literal[
        "clarification_question",
        "clarification_answer",
        "final_code",
        "direct_code",
        "forced_code",
    ]
    system_prompt: str
    user_prompt: str
    raw_response: str
    reasoning_content: str | None = None
    messages_sent: list[dict[str, Any]] | None = None
    parse_mode: Literal["tags", "tags_inferred", "tool_call", "invalid"] | None = None
    parsed_output: ParsedOutput
    user_proxy_answer: str | None = None
    question_label: Literal["useful", "relevant_not_needed", "generic", "unnecessary"] | None = None
    final_code: str | None = None
    prediction_patch: str | None = None
    test_result: Literal["PASS", "FAIL", "ERROR", "TIMEOUT"] | None = None
    pass_at_1: float | None = None
    model_settings: dict[str, Any] = Field(default_factory=dict)
    provider_used: str | None = None
    finish_reason: str | None = None
    tokens: TokenUsage = Field(default_factory=TokenUsage)
    latency_seconds: float = 0.0
    timestamp: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat().replace("+00:00", "Z")
    )
    error: str | None = None
