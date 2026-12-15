"""Conversation runner for Condition A and Condition B experiments."""

from __future__ import annotations

import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlparse

from neural_code.pipeline.prompter import Prompter
from neural_code.pipeline.response_parser import (
    CORRECTION_MESSAGE,
    ParsedResponse,
    parse_model_response,
)
from neural_code.pipeline.user_proxy import UserProxy
from neural_code.swebench.official_batch import run_official_cell
from neural_code.utils.config import ExperimentConfig, LogEntry, ParsedOutput, TaskPair, TokenUsage
from neural_code.utils.logger import PipelineLogger
from neural_code.utils.rate_limiter import RateLimitedClient

Condition = Literal["A", "B"]
Variant = Literal["clear", "underspecified"]

MAX_PARSE_ATTEMPTS = 2


@dataclass
class ConversationResult:
    task_id: str
    model: str
    condition: Condition
    variant: Variant
    sample_index: int
    history: list[dict[str, str]] = field(default_factory=list)
    final_code: str | None = None
    n_turns: int = 0
    forced: bool = False
    error: str | None = None


class _CellCallFailure(Exception):
    def __init__(self, cause: Exception, messages: list[dict], phase: str, turn_index: int):
        super().__init__(str(cause))
        self.cause = cause
        self.messages = messages
        self.phase = phase
        self.turn_index = turn_index


#keep one runner instance for the full task-condition cell
class ConversationRunner:
    """Manages multi-turn clarification conversations and direct generations."""

    def __init__(
        self,
        prompter: Prompter,
        client: RateLimitedClient,
        logger: PipelineLogger,
        config: ExperimentConfig,
        user_proxy: UserProxy | None = None,
    ) -> None:
        self._prompter = prompter
        self._client = client
        self._logger = logger
        self._config = config
        self._proxy = user_proxy

    #route direct generation and clarification through the same logger
    def run(
        self,
        task: TaskPair,
        condition: Condition,
        variant: Variant,
        model_name: str,
        sample_index: int,
    ) -> ConversationResult:
        """Run one cell, placing agentic tasks in a disposable task sandbox."""
        try:
            if task.task_level != "agentic":
                return self._run_cell(task, condition, variant, model_name, sample_index)
            model_cfg = next(m for m in self._config.models if m.name == model_name)
            prompt_templates = self._prompter.templates
            result = run_official_cell(
                task=task,
                condition=condition,
                variant=variant,
                model_config=model_cfg,
                experiment_config=self._config,
                proxy_system_prompt=prompt_templates["user_proxy"]["system"],
                logger=self._logger,
                run_dir=self._logger.log_path.parent,
                sample_index=sample_index,
            )
            return ConversationResult(
                task_id=task.task_id,
                model=model_name,
                condition=condition,
                variant=variant,
                sample_index=sample_index,
                history=result["history"],
                final_code=result["final_code"],
                n_turns=result["n_turns"],
                error=result["error"],
            )
        except Exception as exc:
            model_cfg = next(m for m in self._config.models if m.name == model_name)
            messages = getattr(exc, "messages", None)
            if not messages:
                messages = self._prompter.build(task, condition, [], variant, task.task_level)
            phase = getattr(
                exc, "phase", "direct_code" if condition == "A" else "final_code"
            )
            turn_index = getattr(exc, "turn_index", 0)
            error = f"cell_failure:{type(getattr(exc, 'cause', exc)).__name__}: {exc}"
            self._logger.log(
                LogEntry(
                    log_id=str(uuid.uuid4()),
                    task_id=task.task_id,
                    task_level=task.task_level,
                    variant=variant,
                    model=model_name,
                    condition=condition,
                    sample_index=sample_index,
                    turn_index=turn_index,
                    phase=phase,
                    system_prompt=next(
                        (m.get("content", "") for m in messages if m.get("role") == "system"),
                        "",
                    ),
                    user_prompt=next(
                        (
                            m.get("content", "")
                            for m in reversed(messages)
                            if m.get("role") == "user"
                        ),
                        "",
                    ),
                    raw_response="",
                    messages_sent=messages,
                    parse_mode="invalid",
                    parsed_output=ParsedOutput(type="invalid"),
                    model_settings=model_cfg.model_dump(),
                    error=error[:2000],
                )
            )
            return ConversationResult(
                task_id=task.task_id,
                model=model_name,
                condition=condition,
                variant=variant,
                sample_index=sample_index,
                error=error,
            )

    #stop asking once the model returns final code or reaches the turn limit
    def _run_cell(
        self,
        task: TaskPair,
        condition: Condition,
        variant: Variant,
        model_name: str,
        sample_index: int,
    ) -> ConversationResult:
        """Run one evaluation cell."""
        model_cfg = next(m for m in self._config.models if m.name == model_name)
        max_turns = self._config.sampling.max_clarification_turns
        level = task.task_level

        history: list[dict[str, str]] = []
        result = ConversationResult(
            task_id=task.task_id,
            model=model_name,
            condition=condition,
            variant=variant,
            sample_index=sample_index,
        )

        if condition == "A":
            messages = self._prompter.build(task, "A", [], variant, level)
            call = self._call_and_parse(
                messages, model_cfg, allowed=("code",),
                failure_phase="direct_code", failure_turn_index=0,
            )
            final_code = call.parsed.code if call.parsed.type == "code" else None
            error = None if final_code else f"invalid_response:{call.parsed.type}"
            self._logger.log(
                LogEntry(
                    log_id=str(uuid.uuid4()),
                    task_id=task.task_id,
                    task_level=task.task_level,
                    variant=variant,
                    model=model_name,
                    condition="A",
                    sample_index=sample_index,
                    turn_index=0,
                    phase="direct_code",
                    system_prompt=call.messages[0]["content"],
                    user_prompt=messages[-1]["content"],
                    raw_response=call.raw,
                    reasoning_content=call.reasoning,
                    messages_sent=call.messages,
                    parse_mode=call.parsed.parse_mode,
                    parsed_output=self._to_parsed_output(call.parsed),
                    final_code=final_code,
                    prediction_patch=call.prediction_patch,
                    error=error,
                    model_settings=model_cfg.model_dump(),
                    provider_used=call.provider,
                    finish_reason=call.finish_reason,
                    tokens=call.usage,
                    latency_seconds=call.latency,
                )
            )
            result.final_code = final_code
            result.error = error
            result.n_turns = 0
            return result

        for turn in range(max_turns):
            messages = self._prompter.build(task, "B", history, variant, level)
            call = self._call_and_parse(
                messages,
                model_cfg,
                allowed=("code", "question"),
                failure_phase="direct_code" if turn == 0 else "final_code",
                failure_turn_index=turn,
            )

            if call.parsed.type == "code":
                self._logger.log(
                    self._make_entry(
                        task,
                        model_name,
                        condition,
                        variant,
                        sample_index,
                        turn,
                        "final_code" if turn > 0 else "direct_code",
                        messages,
                        call,
                        None,
                        model_cfg,
                        final_code=call.parsed.code,
                    )
                )
                result.final_code = call.parsed.code
                result.history = history
                result.n_turns = turn
                return result

            if call.parsed.type != "question":
                self._logger.log(
                    self._make_entry(
                        task,
                        model_name,
                        condition,
                        variant,
                        sample_index,
                        turn,
                        "final_code" if turn > 0 else "direct_code",
                        messages,
                        call,
                        None,
                        model_cfg,
                        final_code=None,
                        error=f"invalid_response:{call.parsed.type}",
                    )
                )
                result.final_code = None
                result.error = f"invalid_response:{call.parsed.type}"
                result.history = history
                result.n_turns = turn
                return result

            question = call.parsed.question_text or ""
            normalized = " ".join(question.lower().split())
            previous = next(
                (
                    h["answer"]
                    for h in history
                    if " ".join(h["question"].lower().split()) == normalized
                ),
                None,
            )
            if previous is not None:
                proxy_answer = previous
                repeated = True
            else:
                try:
                    proxy_answer = (
                        self._proxy.answer(question)
                        if self._proxy is not None
                        else UserProxy.NOT_COVERED
                    )
                except Exception as exc:
                    error = f"proxy_failure:{type(exc).__name__}: {exc}"
                    self._logger.log(
                        self._make_entry(
                            task,
                            model_name,
                            condition,
                            variant,
                            sample_index,
                            turn,
                            "clarification_question",
                            messages,
                            call,
                            None,
                            model_cfg,
                            error=error[:2000],
                        )
                    )
                    result.history = history
                    result.n_turns = turn
                    result.error = error
                    return result
                repeated = False

            self._logger.log(
                self._make_entry(
                    task,
                    model_name,
                    condition,
                    variant,
                    sample_index,
                    turn,
                    "clarification_question",
                    messages,
                    call,
                    proxy_answer,
                    model_cfg,
                )
            )

            history.append(
                {
                    "question": question,
                    "assistant_raw": call.raw,
                    "answer": proxy_answer,
                }
            )

            if repeated:
                break

        force_messages = self._prompter.build(task, "B", history, variant, level)
        force_messages.append(
            {
                "role": "user",
                "content": self._forced_code_prompt(level),
            }
        )
        call = self._call_and_parse(
            force_messages,
            model_cfg,
            allowed=("code",),
            failure_phase="forced_code",
            failure_turn_index=max_turns,
        )
        final_code = call.parsed.code if call.parsed.type == "code" else None
        self._logger.log(
            self._make_entry(
                task,
                model_name,
                condition,
                variant,
                sample_index,
                max_turns,
                "forced_code",
                force_messages,
                call,
                None,
                model_cfg,
                final_code=final_code,
                error=None if final_code else f"invalid_response:{call.parsed.type}",
            )
        )
        result.final_code = final_code
        result.error = None if final_code else f"invalid_response:{call.parsed.type}"
        result.history = history
        result.n_turns = max_turns
        result.forced = True
        return result

    @staticmethod
    def _to_parsed_output(parsed: ParsedResponse) -> ParsedOutput:
        return ParsedOutput(
            type=parsed.type,
            question_text=parsed.question_text,
            code=parsed.code,
        )

    @staticmethod
    def _forced_code_prompt(level: str) -> str:
        if level == "agentic":
            return (
                "Now provide the complete fix as a non-empty, apply-ready unified "
                "git diff. Use real file paths, standard diff headers, and accurate "
                "numeric hunk offsets and counts. Do not use placeholders, invented "
                "index hashes, prose, or Markdown fences. End the diff with a newline. "
                "Respond using exactly this format:\n"
                "<action>code</action>\n<code>\n"
                "diff --git a/example.py b/example.py\n"
                "--- a/example.py\n+++ b/example.py\n"
                "@@ -1,1 +1,1 @@\n-old line\n+new line\n"
                "</code>"
            )
        return (
            "Please now write the code. Respond using exactly this format:\n"
            "<action>code</action>\n<code>\n...solution...\n</code>"
        )

    #parse each response before deciding whether to ask or finish
    def _call_and_parse(
        self,
        messages: list[dict],
        model_cfg,
        allowed: Sequence[str] = ("code",),
        failure_phase: str = "direct_code",
        failure_turn_index: int = 0,
    ) -> _CallResult:
        """Call the model once and parse the response without a corrective retry."""
        conversation = [dict(message) for message in messages]
        raw = ""
        parsed = ParsedResponse(type="invalid")
        usage = TokenUsage()
        latency = 0.0
        provider: str | None = None
        finish_reason: str | None = None
        reasoning_parts: list[str] = []
        tool_trace: list[dict[str, Any]] = []
        prediction_patch: str | None = None

        for attempt in range(MAX_PARSE_ATTEMPTS):
            try:
                (
                    raw,
                    call_usage,
                    call_latency,
                    call_provider,
                    reasoning,
                    call_finish,
                ) = self._call_model(conversation, model_cfg)
            except Exception as exc:
                raise _CellCallFailure(
                    exc, conversation, failure_phase, failure_turn_index
                ) from exc
            tool_trace.extend(getattr(self._client, "last_trace", []))
            current_prediction = getattr(self._client, "last_prediction_patch", None)
            if current_prediction is not None:
                prediction_patch = current_prediction
            latency += call_latency
            provider = call_provider or provider
            finish_reason = call_finish or finish_reason
            if reasoning:
                reasoning_parts.append(reasoning)
            costs = [c for c in (usage.cost, call_usage.cost) if c is not None]
            cost_sources = [
                source
                for source in (usage.cost_source, call_usage.cost_source)
                if source is not None
            ]
            usage = TokenUsage(
                prompt=usage.prompt + call_usage.prompt,
                cached_prompt=usage.cached_prompt + call_usage.cached_prompt,
                completion=usage.completion + call_usage.completion,
                reasoning=usage.reasoning + call_usage.reasoning,
                cost=sum(costs) if costs else None,
                cost_source=(
                    cost_sources[0]
                    if cost_sources and all(s == cost_sources[0] for s in cost_sources)
                    else "mixed"
                    if cost_sources
                    else None
                ),
            )
            parsed = parse_model_response(raw)
            if parsed.type in allowed:
                break
            if attempt < MAX_PARSE_ATTEMPTS - 1:
                correction = CORRECTION_MESSAGE
                if "question" not in allowed:
                    correction = (
                        "This experiment condition requires a code response and "
                        "does not allow clarification questions. Return the complete "
                        "solution now using exactly <action>code</action> followed "
                        "by a non-empty <code> block. For SWE-bench, the code block "
                        "must contain only an apply-ready unified git diff with the "
                        "real repository paths and accurate hunk context."
                    )
                conversation = conversation + [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": correction},
                ]

        return _CallResult(
            raw=raw,
            parsed=parsed,
            usage=usage,
            latency=latency,
            provider=provider,
            finish_reason=finish_reason,
            reasoning="\n\n".join(reasoning_parts) or None,
            messages=conversation + tool_trace,
            prediction_patch=prediction_patch,
        )

    #keep provider retries and token accounting in one place
    def _call_model(
        self, messages: list[dict], model_cfg
    ) -> tuple[str, TokenUsage, float, str | None, str | None, str | None]:
        extra_body: dict[str, Any] = {}
        api_host = urlparse(model_cfg.api_base).hostname
        is_openai_api = api_host == "api.openai.com"
        is_openrouter_api = api_host == "openrouter.ai"
        reasoning_effort = model_cfg.reasoning_effort
        if reasoning_effort and not is_openai_api:
            extra_body["reasoning"] = {"effort": reasoning_effort}

        provider_dict: dict[str, Any] = {}
        if is_openrouter_api:
            if getattr(model_cfg, "provider", None):
                provider_dict["order"] = [model_cfg.provider]
            elif getattr(model_cfg, "provider_order", None):
                provider_dict["order"] = model_cfg.provider_order
            if getattr(model_cfg, "provider_sort", None):
                provider_dict["sort"] = model_cfg.provider_sort
            if getattr(model_cfg, "quantizations", None):
                provider_dict["quantizations"] = model_cfg.quantizations
        if provider_dict:
            provider_dict["allow_fallbacks"] = True
            extra_body["provider"] = provider_dict

        call_kwargs: dict[str, Any] = dict(
            model=model_cfg.name,
            messages=messages,
        )
        if model_cfg.temperature is not None:
            call_kwargs["temperature"] = model_cfg.temperature
        if is_openai_api and reasoning_effort is not None:
            call_kwargs["reasoning_effort"] = reasoning_effort
        if model_cfg.max_tokens is not None:
            call_kwargs["max_completion_tokens" if is_openai_api else "max_tokens"] = (
                model_cfg.max_tokens
            )
        if extra_body:
            call_kwargs["extra_body"] = extra_body

        t0 = time.monotonic()
        response = self._client.chat_completion(**call_kwargs)
        latency = time.monotonic() - t0

        msg = response.choices[0].message if response.choices else None
        finish_reason = response.choices[0].finish_reason if response.choices else None
        raw = (msg.content if msg else "") or ""
        reasoning_content: str | None = None
        if not raw and msg and getattr(msg, "reasoning", None):
            raw = msg.reasoning
        elif msg and getattr(msg, "reasoning", None):
            reasoning_content = msg.reasoning

        reasoning_tokens = 0
        cost = None
        cost_source = None
        cached_prompt_tokens = 0
        if response.usage:
            details = getattr(response.usage, "completion_tokens_details", None)
            if details:
                reasoning_tokens = getattr(details, "reasoning_tokens", 0) or 0
            cost = getattr(response.usage, "cost", None)
            prompt_details = getattr(response.usage, "prompt_tokens_details", None)
            if prompt_details:
                cached_prompt_tokens = getattr(prompt_details, "cached_tokens", 0) or 0
            if cost is not None:
                cost_source = "provider_reported"

        prompt_tokens = response.usage.prompt_tokens if response.usage else 0
        completion_tokens = response.usage.completion_tokens if response.usage else 0
        if cost is None:
            cost = model_cfg.estimate_cost_usd(
                prompt_tokens=prompt_tokens,
                cached_prompt_tokens=cached_prompt_tokens,
                completion_tokens=completion_tokens,
            )
            if cost is not None:
                cost_source = "configured_token_rates"

        usage = TokenUsage(
            prompt=prompt_tokens,
            cached_prompt=cached_prompt_tokens,
            completion=completion_tokens,
            reasoning=reasoning_tokens,
            cost=cost,
            cost_source=cost_source,
        )
        prov = getattr(response, "provider", None)
        provider_used = str(prov) if isinstance(prov, str) else None
        return raw, usage, latency, provider_used, reasoning_content, finish_reason

    def _make_entry(
        self,
        task,
        model_name,
        condition,
        variant,
        sample_index,
        turn_index,
        phase,
        messages,
        call: _CallResult,
        proxy_answer,
        model_cfg,
        final_code=None,
        error=None,
    ) -> LogEntry:
        return LogEntry(
            log_id=str(uuid.uuid4()),
            task_id=task.task_id,
            task_level=task.task_level,
            variant=variant,
            model=model_name,
            condition=condition,
            sample_index=sample_index,
            turn_index=turn_index,
            phase=phase,
            system_prompt=(call.messages[0]["content"] if call.messages else ""),
            user_prompt=next(
                (
                    message["content"]
                    for message in reversed(messages)
                    if message.get("role") == "user"
                ),
                "",
            ),
            raw_response=call.raw,
            reasoning_content=call.reasoning,
            messages_sent=call.messages,
            parse_mode=call.parsed.parse_mode,
            parsed_output=self._to_parsed_output(call.parsed),
            user_proxy_answer=proxy_answer,
            final_code=final_code,
            prediction_patch=call.prediction_patch,
            error=error,
            model_settings=model_cfg.model_dump(),
            provider_used=call.provider,
            finish_reason=call.finish_reason,
            tokens=call.usage,
            latency_seconds=call.latency,
        )


@dataclass
class _CallResult:
    raw: str
    parsed: ParsedResponse
    usage: TokenUsage
    latency: float
    provider: str | None
    finish_reason: str | None
    reasoning: str | None
    messages: list[dict]
    prediction_patch: str | None = None
