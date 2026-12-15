"""Experiment model adapter loaded by mini-SWE-agent's official batch runner."""

from __future__ import annotations

import json
import os
from typing import Any

import litellm
import openai
from minisweagent.exceptions import FormatError
from minisweagent.models import GLOBAL_MODEL_STATS
from minisweagent.models.litellm_model import LitellmModel
from minisweagent.models.utils.actions_toolcall import BASH_TOOL

from neural_code.pipeline.response_parser import parse_model_response
from neural_code.pipeline.user_proxy import UserProxy
from neural_code.utils.rate_limiter import (
    RateLimitedClient,
    is_ollama_tool_parse_error,
    retry_ollama_tool_parse_error,
)

ASK_USER_TOOL = {
    "type": "function",
    "function": {
        "name": "ask_user",
        "description": (
            "Ask the user one targeted clarification question when the issue description "
            "or repository leaves a critical behavioral requirement missing or ambiguous "
            "(where different reasonable implementations would produce different test results)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "One concise, targeted clarification question.",
                }
            },
            "required": ["question"],
        },
    },
}


class NeuralCodeMiniModel(LitellmModel):
    """Use mini-SWE-agent's model protocol and mediate experiment clarifications."""

    #keep the tested model separate from the agent's proxy replies
    def __init__(
        self,
        *,
        api_base: str,
        api_key_env: str,
        condition: str,
        proxy_model: str = "",
        proxy_api_base: str = "",
        proxy_api_key_env: str = "",
        proxy_system_prompt: str = "",
        original_task: str = "",
        deleted_part: str = "",
        ground_truth_answer: str = "",
        max_clarification_turns: int = 3,
        provider_options: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise RuntimeError(f"Required model credential {api_key_env} is not set")
        model_kwargs = dict(kwargs.pop("model_kwargs", {}) or {})
        model_kwargs.update(api_base=api_base, api_key=api_key)
        model_kwargs["parallel_tool_calls"] = False
        model_kwargs.update(provider_options or {})
        super().__init__(model_kwargs=model_kwargs, **kwargs)
        self.condition = condition
        self.max_clarification_turns = max_clarification_turns
        self._question_count = 0
        self._proxy: UserProxy | None = None
        if condition == "B" and proxy_model:
            proxy_key = os.getenv(proxy_api_key_env)
            if not proxy_key:
                raise RuntimeError(f"Required proxy credential {proxy_api_key_env} is not set")
            headers = (
                {
                    "HTTP-Referer": "https://github.com/alexandru-crisan/neural-code",
                    "X-Title": "neural-code-mini-swe-agent-proxy",
                }
                if "openrouter.ai" in proxy_api_base
                else None
            )
            client = RateLimitedClient(
                openai.OpenAI(
                    api_key=proxy_key,
                    base_url=proxy_api_base,
                    timeout=60.0,
                    default_headers=headers,
                ),
                max_retries=2,
                base_delay=2.0,
            )
            self._proxy = UserProxy(
                original_task=original_task,
                deleted_part=deleted_part,
                client=client,
                model=proxy_model,
                proxy_system_template=proxy_system_prompt,
                ground_truth_answer=ground_truth_answer,
            )

    def _query(self, messages: list[dict[str, str]], **kwargs: Any) -> Any:
        tools = [BASH_TOOL]
        if (
            self.condition == "B"
            and self._proxy is not None
            and self._question_count < self.max_clarification_turns
        ):
            tools = [BASH_TOOL, ASK_USER_TOOL]
        try:
            return litellm.completion(
                model=self.config.model_name,
                messages=messages,
                tools=tools,
                **(self.config.model_kwargs | kwargs),
            )
        except litellm.exceptions.AuthenticationError as e:
            e.message += (
                " You can permanently set your API key with "
                "`mini-extra config set KEY VALUE`."
            )
            raise e

    @staticmethod
    #recognize only the explicit clarification tool call
    def _extract_ask_user_call(message: Any) -> tuple[str | None, str | None]:
        """Return (tool_call_id, question) if the response invokes ask_user."""
        for tc in getattr(message, "tool_calls", None) or []:
            fn = getattr(tc, "function", None)
            if getattr(fn, "name", None) != "ask_user":
                continue
            raw_args = getattr(fn, "arguments", "") or "{}"
            try:
                args = json.loads(raw_args)
            except Exception:
                args = {}
            question = str(args.get("question") or "").strip()
            if question:
                return getattr(tc, "id", None), question
        return None, None

    #answer clarification calls through the local user proxy
    def query(self, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        """Call the tested model; resolve tagged questions before returning to the agent."""
        total_cost = 0.0
        while True:
            prepared = self._prepare_messages_for_api(messages)
            try:
                response, _ = retry_ollama_tool_parse_error(
                    lambda: self._query(prepared, **kwargs),
                    label=str(getattr(self, "model_name", "mini-SWE-agent model")),
                )
            except Exception as exc:
                if not is_ollama_tool_parse_error(exc):
                    raise
                raise FormatError(
                    self.format_message(
                        role="user",
                        content=(
                            "Your previous tool call failed JSON parsing in the model server "
                            f"({exc}). Escape all backslashes inside JSON strings (for example "
                            "`\\\\` instead of `\\`) or simplify the command and try again."
                        ),
                        extra={"cost": total_cost, "ollama_parse_error": str(exc)},
                    )
                ) from exc
            cost_data = self._calculate_cost(response)
            call_cost = float(cost_data.get("cost", 0.0) or 0.0)
            total_cost += call_cost
            GLOBAL_MODEL_STATS.add(call_cost)
            choice = response.choices[0] if response.choices else None
            message = getattr(choice, "message", None)
            content = (getattr(message, "content", None) or "") if message else ""
            ask_tc_id, ask_tc_question = self._extract_ask_user_call(message)
            parsed = parse_model_response(content)
            is_question = bool(ask_tc_question) or parsed.type == "question"
            question_text = ask_tc_question or parsed.question_text or ""
            if is_question:
                if self.condition != "B":
                    raise FormatError(
                        self.format_message(
                            role="user",
                            content=(
                                "Clarification questions are not permitted in Condition A. "
                                "Inspect the repository and proceed using bash tool calls."
                            ),
                            extra={"cost": total_cost, "response": response.model_dump()},
                        )
                    )
                if self._question_count >= self.max_clarification_turns:
                    raise FormatError(
                        self.format_message(
                            role="user",
                            content=(
                                f"You have reached the maximum of {self.max_clarification_turns} "
                                "clarification questions. Do not ask further questions; "
                                "proceed with "
                                "your best-supported implementation using bash tool calls."
                            ),
                            extra={"cost": total_cost, "response": response.model_dump()},
                        )
                    )
                if self._proxy is not None:
                    self._question_count += 1
                    answer = self._proxy.answer(question_text)
                    if ask_tc_id is not None:
                        asst_msg = message.model_dump()
                        asst_msg["extra"] = {"response": response.model_dump(), **cost_data}
                        messages.extend(
                            [
                                asst_msg,
                                {
                                    "role": "tool",
                                    "tool_call_id": ask_tc_id,
                                    "content": (
                                        "Clarification answer from the user proxy: "
                                        f"{answer}"
                                    ),
                                },
                            ]
                        )
                    else:
                        messages.extend(
                            [
                                self.format_message(
                                    role="assistant",
                                    content=content,
                                    extra={"response": response.model_dump(), **cost_data},
                                ),
                                self.format_message(
                                    role="user",
                                    content=f"Clarification answer from the user proxy: {answer}",
                                ),
                            ]
                        )
                    continue

            try:
                actions = self._parse_actions(response)
            except FormatError as exc:
                exc.messages[0].setdefault("extra", {}).update(
                    {"cost": total_cost, "response": response.model_dump()}
                )
                raise
            result = message.model_dump()
            result["extra"] = {
                "actions": actions,
                "response": response.model_dump(),
                "cost": total_cost,
            }
            return result
