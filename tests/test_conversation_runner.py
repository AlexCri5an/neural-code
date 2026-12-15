"""Integration tests for ConversationRunner using a fake model client."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from neural_code.pipeline.conversation_runner import ConversationRunner
from neural_code.pipeline.prompter import Prompter
from neural_code.pipeline.response_parser import CORRECTION_MESSAGE
from neural_code.utils.config import (
    ConditionConfig,
    ExperimentConfig,
    ModelConfig,
    SamplingConfig,
    TaskPair,
)
from neural_code.utils.logger import PipelineLogger

ROOT = Path(__file__).resolve().parent.parent


class FakeClient:
    """Minimal stand-in for RateLimitedClient that replays scripted replies."""

    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.calls: list[dict] = []

    def chat_completion(self, **kwargs):
        self.calls.append(kwargs)
        content = self._replies.pop(0) if self._replies else ""
        message = SimpleNamespace(content=content, reasoning=None)
        usage = SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=5,
            completion_tokens_details=None,
            cost=0.001,
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")],
            usage=usage,
            provider="fake-provider",
        )


class FakeProxy:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def answer(self, question: str) -> str:
        self.calls.append(question)
        return f"ANSWER<{question}>"


def _task() -> TaskPair:
    return TaskPair(
        task_id="toy_task",
        task_level="function",
        source_benchmark="McEval-Hard",
        language="python",
        clear_prompt="def f(x: int) -> int: return x",
        underspecified_prompt="def f(x: int) -> int: ...",
        deleted_text="returns x unchanged",
        ground_truth_answer="x",
    )


def _config() -> ExperimentConfig:
    return ExperimentConfig(
        models=[ModelConfig(name="test-model", api_base="https://example.invalid")],
        sampling=SamplingConfig(n_samples=1, max_clarification_turns=3),
        conditions=[ConditionConfig(id="A", name="direct"), ConditionConfig(id="B", name="ask")],
    )


def _runner(tmp_path, replies: list[str], with_proxy: bool = True) -> ConversationRunner:
    prompter = Prompter.from_yaml(ROOT / "configs/prompts.yaml")
    return ConversationRunner(
        prompter=prompter,
        client=FakeClient(replies),
        logger=PipelineLogger(tmp_path / "run.jsonl"),
        config=_config(),
        user_proxy=FakeProxy() if with_proxy else None,
    )


def _code(code: str) -> str:
    return f"<action>code</action>\n<code>\n{code}\n</code>"


def _question(text: str) -> str:
    return f"<action>question</action>\n<question>\n{text}\n</question>"


class TestConditionB:
    def test_gpt_luna_cost_estimate_uses_cached_and_standard_input_rates(self):
        model = ModelConfig(
            name="gpt-6-luna",
            api_base="https://api.openai.com/v1",
            input_cost_per_million_tokens=0.10,
            cached_input_cost_per_million_tokens=0.01,
            output_cost_per_million_tokens=0.50,
        )

        cost = model.estimate_cost_usd(
            prompt_tokens=1_000_000,
            cached_prompt_tokens=400_000,
            completion_tokens=100_000,
        )

        assert cost == pytest.approx(0.114)

    def test_function_model_uses_regular_reasoning_effort(self, tmp_path):
        model = ModelConfig(
            name="gpt-6-luna",
            api_base="https://api.openai.com/v1",
            temperature=None,
            reasoning_effort="low",
            agentic_reasoning_effort="none",
        )
        config = ExperimentConfig(
            models=[model],
            sampling=SamplingConfig(n_samples=1),
            conditions=[ConditionConfig(id="A", name="direct")],
        )
        client = FakeClient([_code("diff --git a/a b/a")])
        runner = ConversationRunner(
            prompter=Prompter.from_yaml(ROOT / "configs/prompts.yaml"),
            client=client,
            logger=PipelineLogger(tmp_path / "run.jsonl"),
            config=config,
        )

        runner._call_model([], model)
        assert client.calls[-1]["reasoning_effort"] == "low"
        assert "temperature" not in client.calls[-1]

    def test_question_then_code_flow(self, tmp_path):
        runner = _runner(
            tmp_path, [_question("What should f return?"), _code("def f(x): return x")]
        )
        result = runner.run(_task(), "B", "underspecified", "test-model", 0)

        assert result.final_code == "def f(x): return x"
        assert result.n_turns == 1
        assert result.history[0]["question"] == "What should f return?"

        entries = PipelineLogger(tmp_path / "run.jsonl").load_all()
        assert [e.phase for e in entries] == ["clarification_question", "final_code"]
        assert entries[0].user_proxy_answer == "ANSWER<What should f return?>"
        assert entries[0].parsed_output.type == "question"
        assert entries[1].parse_mode == "tags"

    def test_second_call_contains_history(self, tmp_path):
        client = FakeClient([_question("What should f return?"), _code("def f(x): return x")])
        runner = ConversationRunner(
            prompter=Prompter.from_yaml(ROOT / "configs/prompts.yaml"),
            client=client,
            logger=PipelineLogger(tmp_path / "run.jsonl"),
            config=_config(),
            user_proxy=FakeProxy(),
        )
        runner.run(_task(), "B", "underspecified", "test-model", 0)

        second_messages = client.calls[1]["messages"]
        roles = [m["role"] for m in second_messages]
        assert roles == ["system", "user", "assistant", "user"]
        assert second_messages[3]["content"] == "ANSWER<What should f return?>"

    def test_invalid_response_is_retried_once(self, tmp_path):
        client = FakeClient(["This is prose, not a protocol reply.", _code("x = 1")])
        runner = ConversationRunner(
            prompter=Prompter.from_yaml(ROOT / "configs/prompts.yaml"),
            client=client,
            logger=PipelineLogger(tmp_path / "run.jsonl"),
            config=_config(),
            user_proxy=FakeProxy(),
        )
        result = runner.run(_task(), "B", "clear", "test-model", 0)

        assert result.final_code == "x = 1"
        assert len(client.calls) == 2
        retry_messages = client.calls[1]["messages"]
        assert retry_messages[-1]["content"] == CORRECTION_MESSAGE

        entries = PipelineLogger(tmp_path / "run.jsonl").load_all()
        assert len(entries) == 1
        assert entries[0].parse_mode == "tags"
        assert entries[0].tokens.prompt == 20

    def test_persistently_invalid_marks_error(self, tmp_path):
        runner = _runner(tmp_path, ["prose", "more prose"])
        result = runner.run(_task(), "B", "clear", "test-model", 0)

        assert result.final_code is None
        entries = PipelineLogger(tmp_path / "run.jsonl").load_all()
        assert entries[0].phase == "direct_code"
        assert entries[0].error == "invalid_response:invalid"
        assert entries[0].final_code is None

    def test_repeated_question_is_not_resent_to_proxy(self, tmp_path):
        proxy = FakeProxy()
        replies = [
            _question("What should f return?"),
            _question("What should f return?"),
            _code("y = 1"),
        ]
        runner = ConversationRunner(
            prompter=Prompter.from_yaml(ROOT / "configs/prompts.yaml"),
            client=FakeClient(replies),
            logger=PipelineLogger(tmp_path / "run.jsonl"),
            config=_config(),
            user_proxy=proxy,
        )
        result = runner.run(_task(), "B", "underspecified", "test-model", 0)

        assert proxy.calls == ["What should f return?"]
        assert result.final_code == "y = 1"
        entries = PipelineLogger(tmp_path / "run.jsonl").load_all()
        assert [e.phase for e in entries] == [
            "clarification_question",
            "clarification_question",
            "forced_code",
        ]

    def test_forced_code_after_max_questions(self, tmp_path):
        replies = [_question("Q1?"), _question("Q2?"), _question("Q3?"), _code("y = 2")]
        runner = _runner(tmp_path, replies)
        result = runner.run(_task(), "B", "underspecified", "test-model", 0)

        assert result.forced is True
        assert result.final_code == "y = 2"
        entries = PipelineLogger(tmp_path / "run.jsonl").load_all()
        assert [e.phase for e in entries] == [
            "clarification_question",
            "clarification_question",
            "clarification_question",
            "forced_code",
        ]


class TestConditionA:
    def test_direct_code(self, tmp_path):
        runner = _runner(tmp_path, [_code("def f(x): return x")])
        result = runner.run(_task(), "A", "clear", "test-model", 0)

        assert result.final_code == "def f(x): return x"
        entries = PipelineLogger(tmp_path / "run.jsonl").load_all()
        assert entries[0].phase == "direct_code"
        assert entries[0].parsed_output.code == "def f(x): return x"

    def test_question_in_condition_a_triggers_retry(self, tmp_path):
        client = FakeClient([_question("Should I?"), _code("z = 3")])
        runner = ConversationRunner(
            prompter=Prompter.from_yaml(ROOT / "configs/prompts.yaml"),
            client=client,
            logger=PipelineLogger(tmp_path / "run.jsonl"),
            config=_config(),
            user_proxy=FakeProxy(),
        )
        result = runner.run(_task(), "A", "clear", "test-model", 0)

        assert result.final_code == "z = 3"
        assert len(client.calls) == 2
