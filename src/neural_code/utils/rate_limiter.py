"""API client wrapper with configurable attempts and exponential backoff."""

from __future__ import annotations

import time
from typing import Any

try:
    import openai

    _OPENAI_AVAILABLE = True
except ImportError:
    _OPENAI_AVAILABLE = False


_OLLAMA_PARSE_ERROR_MARKERS = (
    "error parsing tool call",
    "failed to parse tool call",
    "invalid escape sequence",
    "invalid character",
    "unexpected end of json input",
    "cannot unmarshal",
    "unterminated string",
    "json parse error",
)


#only use the extra retry for this known Ollama failure
def is_ollama_tool_parse_error(exc: Exception) -> bool:
    """Return True when an exception looks like an Ollama 500 tool/JSON parse failure."""
    status = getattr(exc, "status_code", None)
    if status not in (None, 500):
        return False
    msg = str(exc).lower()
    return any(marker in msg for marker in _OLLAMA_PARSE_ERROR_MARKERS)


#retry short-lived local tool parsing errors with a small delay
def retry_ollama_tool_parse_error(
    call: Any,
    label: str = "model",
    max_retries: int = 3,
) -> tuple[Any, int]:
    """Retry transient Ollama tool-call / JSON parse 500 errors with exponential backoff."""
    retries = 0
    while True:
        try:
            return call(), retries
        except Exception as exc:
            if not is_ollama_tool_parse_error(exc) or retries >= max_retries:
                raise
            delay = float(2**retries)
            retries += 1
            print(
                f"[INFO] Ollama tool-call parse error for {label}; "
                f"retrying the identical request ({retries}/{max_retries}) in {delay:.0f}s."
            )
            time.sleep(delay)


class RateLimitedClient:
    """Wrap an OpenAI-compatible client with bounded attempts for temporary errors."""

    _RETRYABLE: tuple[type[Exception], ...] = ()

    def __init__(
        self,
        client: Any,
        max_retries: int = 5,
        base_delay: float = 1.0,
        max_delay: float = 60.0,
    ) -> None:
        self._client = client
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay

        if _OPENAI_AVAILABLE:
            self._RETRYABLE = (
                openai.RateLimitError,
                openai.APITimeoutError,
                openai.APIConnectionError,
            )

    def chat_completion(self, **kwargs: Any) -> Any:
        """Execute chat completion with automatic retries."""

        def call() -> Any:
            response, _ = retry_ollama_tool_parse_error(
                lambda: self._call_with_retry(
                    lambda: self._client.chat.completions.create(**kwargs)
                ),
                label=str(kwargs.get("model", "model")),
                max_retries=0,
            )
            return response

        return call()

    #stop after the configured attempts and let the caller handle the error
    def _call_with_retry(self, fn: Any) -> Any:
        delay = self.base_delay
        last_exc: Exception | None = None

        for attempt in range(self.max_retries):
            try:
                return fn()
            except self._RETRYABLE as exc:
                last_exc = exc
                if attempt + 1 >= self.max_retries:
                    break
                wait = min(delay * (2**attempt), self.max_delay)
                print(
                    f"[INFO] API retry {attempt + 1}/{self.max_retries}: {exc}. "
                    f"Waiting {wait:.1f}s..."
                )
                time.sleep(wait)
            except Exception:
                raise

        raise RuntimeError(f"All {self.max_retries} retry attempts failed.") from last_exc
