"""Tests for Ollama tool-call parse error detection and retry behavior."""

import pytest

from neural_code.utils.rate_limiter import (
    is_ollama_tool_parse_error,
    retry_ollama_tool_parse_error,
)


class _FakeStatusError(Exception):
    def __init__(self, message: str, status_code: int | None = 500) -> None:
        super().__init__(message)
        self.status_code = status_code


@pytest.mark.parametrize(
    "message",
    [
        "Error code: 500 - error parsing tool call: unexpected EOF",
        "litellm.InternalServerError: OpenAIException - invalid escape sequence `\\S` in string",
        "Error code: 500 - invalid character 'a' looking for beginning of value",
        "Error code: 500 - unexpected end of JSON input",
        "Error code: 500 - json: cannot unmarshal string into Go struct field",
    ],
)
def test_detects_ollama_tool_parse_errors(message: str) -> None:
    assert is_ollama_tool_parse_error(_FakeStatusError(message, status_code=500))
    assert is_ollama_tool_parse_error(_FakeStatusError(message, status_code=None))


def test_ignores_non_500_or_unrelated_errors() -> None:
    assert not is_ollama_tool_parse_error(
        _FakeStatusError("invalid escape sequence `\\S` in string", status_code=400)
    )
    assert not is_ollama_tool_parse_error(
        _FakeStatusError("connection reset by peer", status_code=500)
    )


def test_retry_ollama_tool_parse_error_recovers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("neural_code.utils.rate_limiter.time.sleep", lambda _: None)
    attempts = {"count": 0}

    def flaky_call() -> str:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise _FakeStatusError("Error code: 500 - invalid escape sequence `\\S` in string")
        return "ok"

    result, retries = retry_ollama_tool_parse_error(flaky_call, label="ministral-3:8b")
    assert result == "ok"
    assert retries == 2


def test_retry_ollama_tool_parse_error_raises_after_max_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("neural_code.utils.rate_limiter.time.sleep", lambda _: None)

    def always_fail() -> str:
        raise _FakeStatusError("Error code: 500 - unexpected end of JSON input")

    with pytest.raises(_FakeStatusError):
        retry_ollama_tool_parse_error(always_fail, label="ministral-3:8b", max_retries=3)
