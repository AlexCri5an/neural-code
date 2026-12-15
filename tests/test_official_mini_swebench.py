from __future__ import annotations

from types import SimpleNamespace

from minisweagent.exceptions import FormatError

from neural_code.swebench import official_batch
from neural_code.swebench.official_batch import _check_docker_daemon, _provider_model_name
from neural_code.swebench.official_model import NeuralCodeMiniModel


class _Message:
    def __init__(self, content: str | None, tool_calls: list | None = None) -> None:
        self.content = content
        self.tool_calls = tool_calls or []

    def model_dump(self) -> dict:
        return {"role": "assistant", "content": self.content}


class _Response:
    def __init__(self, message: _Message) -> None:
        self.choices = [SimpleNamespace(message=message, finish_reason="tool_calls")]

    def model_dump(self) -> dict:
        return {"choices": [{"message": self.choices[0].message.model_dump()}]}


def test_provider_prefix_matches_api_base() -> None:
    assert _provider_model_name("qwen/qwen3.8-27b", "https://openrouter.ai/api/v1") == (
        "openrouter/qwen/qwen3.8-27b"
    )
    assert _provider_model_name("openai/gpt-4o-mini", "https://openrouter.ai/api/v1") == (
        "openrouter/gpt-4o-mini"
    )
    assert _provider_model_name("gpt-6-luna", "https://api.openai.com/v1") == ("openai/gpt-6-luna")


def test_docker_preflight_explains_unavailable_daemon(monkeypatch) -> None:
    monkeypatch.setattr(
        "neural_code.swebench.official_batch.shutil.which",
        lambda _: "/usr/bin/docker",
    )
    monkeypatch.setattr(
        "neural_code.swebench.official_batch.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="Cannot connect to Docker daemon",
        ),
    )
    try:
        _check_docker_daemon()
    except RuntimeError as exc:
        assert "open -a Docker" in str(exc)
        assert "Cannot connect to Docker daemon" in str(exc)
    else:
        raise AssertionError("Expected a clear Docker preflight error")


def test_missing_task_image_uses_official_namespaced_builder(monkeypatch) -> None:
    image = "swebench/sweb.eval.x86_64.example_1776_repo-1:latest"
    official_batch._BUILT_IMAGES.discard(image)
    monkeypatch.setattr(
        "neural_code.swebench.official_batch.shutil.which",
        lambda _: "/usr/bin/docker",
    )
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        if command[1:3] == ["image", "inspect"]:
            return SimpleNamespace(returncode=1 if len(commands) == 1 else 0)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("neural_code.swebench.official_batch.subprocess.run", fake_run)
    official_batch._ensure_official_task_image("example__repo-1", image)

    assert commands[1][1:3] == ["images", "build"]
    assert commands[1][-2:] == ["--namespace", "swebench"]
    assert image in official_batch._BUILT_IMAGES


def test_official_model_mediates_question_in_live_agent_history(monkeypatch) -> None:
    monkeypatch.setenv("TEST_MODEL_KEY", "test-model-key")
    monkeypatch.setenv("TEST_PROXY_KEY", "test-proxy-key")
    model = NeuralCodeMiniModel(
        model_name="openai/test-model",
        api_base="https://api.openai.com/v1",
        api_key_env="TEST_MODEL_KEY",
        condition="B",
        proxy_model="openai/test-proxy",
        proxy_api_base="https://api.openai.com/v1",
        proxy_api_key_env="TEST_PROXY_KEY",
        proxy_system_prompt="Original: {original_task}\nMissing: {deleted_part}",
        original_task="original issue",
        deleted_part="the edge case",
    )

    class _Proxy:
        @staticmethod
        def answer(question: str) -> str:
            assert question == "Should empty values be included?"
            return "Yes, include empty values."

    model._proxy = _Proxy()
    responses = iter(
        [
            _Response(
                _Message(
                    "<action>question</action><question>Should empty values be included?</question>"
                )
            ),
            _Response(_Message(None, tool_calls=[object()])),
        ]
    )
    model._query = lambda messages, **kwargs: next(responses)
    model._calculate_cost = lambda response: {"cost": 0.0}
    model._parse_actions = lambda response: [{"command": "pwd"}]
    history = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "task"},
    ]

    result = model.query(history)

    assert [message["role"] for message in history] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert history[-1]["content"].endswith("Yes, include empty values.")
    assert result["extra"]["actions"] == [{"command": "pwd"}]


def test_persistent_ollama_parse_error_converts_to_format_error(monkeypatch) -> None:
    monkeypatch.setenv("TEST_MODEL_KEY", "test-model-key")
    monkeypatch.setattr("neural_code.utils.rate_limiter.time.sleep", lambda _: None)
    model = NeuralCodeMiniModel(
        model_name="openai/test-model",
        api_base="http://localhost:11434/v1",
        api_key_env="TEST_MODEL_KEY",
        condition="A",
    )

    class _Parse500(Exception):
        status_code = 500

    def always_bad_json(messages, **kwargs):
        raise _Parse500("Error code: 500 - invalid escape sequence `\\(` in string")

    model._query = always_bad_json
    try:
        model.query([{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}])
    except FormatError as exc:
        assert len(exc.messages) == 1
        assert "Escape all backslashes" in exc.messages[0]["content"]
    else:
        raise AssertionError("Expected FormatError after exhausted Ollama parse retries")


def test_build_swebench_templates_removes_unconditional_tool_mandates_for_b() -> None:
    import yaml

    official_config_path, _ = official_batch._mini_paths()
    official_config = yaml.safe_load(official_config_path.read_text(encoding="utf-8"))
    sys_b, inst_b = official_batch._build_swebench_templates(
        official_config, condition="B", max_clarification_turns=3
    )
    assert "First decide whether the issue is fully specified." in sys_b
    assert "UNLESS you are asking a clarification question" in inst_b
    assert "Clarification option:" in inst_b
    assert (
        "AT LEAST ONE command, see the result, then think and issue your next "
        "command(s).</important>"
    ) not in inst_b
    assert "2. Provide one or more bash tool calls to execute\n" not in inst_b
    assert "2. At least one tool call with your command\n" not in inst_b

    sys_a, inst_a = official_batch._build_swebench_templates(
        official_config, condition="A", max_clarification_turns=3
    )
    assert "Do not ask the user questions." in sys_a
    assert "Clarification option:" not in inst_a


def test_official_model_rejects_question_over_limit_with_clear_message(monkeypatch) -> None:
    monkeypatch.setenv("TEST_MODEL_KEY", "test-model-key")
    monkeypatch.setenv("TEST_PROXY_KEY", "test-proxy-key")
    model = NeuralCodeMiniModel(
        model_name="openai/test-model",
        api_base="https://api.openai.com/v1",
        api_key_env="TEST_MODEL_KEY",
        condition="B",
        proxy_model="openai/test-proxy",
        proxy_api_base="https://api.openai.com/v1",
        proxy_api_key_env="TEST_PROXY_KEY",
        max_clarification_turns=1,
    )
    model._question_count = 1
    model._query = lambda messages, **kwargs: _Response(
        _Message("<action>question</action><question>Another question?</question>")
    )
    model._calculate_cost = lambda response: {"cost": 0.0}
    try:
        model.query([{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}])
    except FormatError as exc:
        assert "maximum of 1 clarification questions" in exc.messages[0]["content"]
    else:
        raise AssertionError("Expected FormatError when clarification limit is reached")


def test_official_model_mediates_ask_user_tool_call(monkeypatch) -> None:
    monkeypatch.setenv("TEST_MODEL_KEY", "test-model-key")
    monkeypatch.setenv("TEST_PROXY_KEY", "test-proxy-key")
    model = NeuralCodeMiniModel(
        model_name="openai/test-model",
        api_base="https://api.openai.com/v1",
        api_key_env="TEST_MODEL_KEY",
        condition="B",
        proxy_model="openai/test-proxy",
        proxy_api_base="https://api.openai.com/v1",
        proxy_api_key_env="TEST_PROXY_KEY",
    )

    class _Proxy:
        @staticmethod
        def answer(question: str) -> str:
            assert question == "Should tiny values format as zero?"
            return "Yes, return 0.00."

    model._proxy = _Proxy()
    ask_tc = SimpleNamespace(
        id="call_ask_1",
        function=SimpleNamespace(
            name="ask_user",
            arguments='{"question": "Should tiny values format as zero?"}',
        ),
    )
    responses = iter(
        [
            _Response(_Message(None, tool_calls=[ask_tc])),
            _Response(_Message(None, tool_calls=[object()])),
        ]
    )
    model._query = lambda messages, **kwargs: next(responses)
    model._calculate_cost = lambda response: {"cost": 0.0}
    model._parse_actions = lambda response: [{"command": "pwd"}]
    history = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "task"},
    ]

    result = model.query(history)

    assert [m["role"] for m in history] == ["system", "user", "assistant", "tool"]
    assert history[-1]["tool_call_id"] == "call_ask_1"
    assert history[-1]["content"].endswith("Yes, return 0.00.")
    assert result["extra"]["actions"] == [{"command": "pwd"}]
