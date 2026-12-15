"""Unit tests for the UserProxy simulator."""

from unittest.mock import MagicMock

from neural_code.pipeline.user_proxy import UserProxy
from neural_code.utils.rate_limiter import RateLimitedClient


def _make_mock_client(reply: str) -> RateLimitedClient:
    """Return a RateLimitedClient whose chat_completion returns `reply`."""
    mock_response = MagicMock()
    mock_response.choices[0].message.content = reply

    inner = MagicMock()
    inner.chat.completions.create.return_value = mock_response

    client = RateLimitedClient(inner, max_retries=1)
    return client


SYSTEM_TEMPLATE = "Full task: {original_task}\nHidden constraint: {deleted_part}"


class TestUserProxy:
    def test_answer_on_relevant_question(self):
        client = _make_mock_client("The function should return -1.")
        proxy = UserProxy(
            original_task="Write a sum function.",
            deleted_part="Return -1 for empty input.",
            client=client,
            model="gpt-6-luna",
            proxy_system_template=SYSTEM_TEMPLATE,
        )
        answer = proxy.answer("What should happen for empty input?")
        assert "return -1" in answer.lower() or "-1" in answer

    def test_answer_not_covered_returns_not_covered(self):
        client = _make_mock_client(UserProxy.NOT_COVERED)
        proxy = UserProxy(
            original_task="Write a sum function.",
            deleted_part="Return -1 for empty input.",
            client=client,
            model="gpt-6-luna",
            proxy_system_template=SYSTEM_TEMPLATE,
        )
        answer = proxy.answer("What coding style do you prefer?")
        assert answer == UserProxy.NOT_COVERED

    def test_answer_ignores_hidden_reasoning(self):
        """Empty visible content must not fall back to hidden reasoning."""
        mock_response = MagicMock()
        mock_response.choices[0].message.content = ""
        mock_response.choices[0].message.reasoning = "PRIVATE CONTEXT: return -1"

        inner = MagicMock()
        inner.chat.completions.create.return_value = mock_response
        client = RateLimitedClient(inner, max_retries=1)

        proxy = UserProxy(
            original_task="Write a sum function.",
            deleted_part="Return -1 for empty input.",
            client=client,
            model="gpt-6-luna",
            proxy_system_template=SYSTEM_TEMPLATE,
        )
        assert proxy.answer("What should happen for empty input?") == UserProxy.NOT_COVERED

    def test_system_prompt_contains_deleted_part(self):
        client = _make_mock_client("ok")
        proxy = UserProxy(
            original_task="Some task.",
            deleted_part="raise ValueError if n < 0",
            client=client,
            model="gpt-6-luna",
            proxy_system_template=SYSTEM_TEMPLATE,
        )
        assert "raise ValueError if n < 0" in proxy._system_prompt

    def test_system_prompt_contains_ground_truth_answer(self):
        client = _make_mock_client("ok")
        tpl = (
            "Full: {original_task}\n"
            "Deleted: {deleted_part}\n"
            "GT: {ground_truth_answer}"
        )
        proxy = UserProxy(
            original_task="Some task.",
            deleted_part="deleted detail",
            client=client,
            model="granite4.2:3b",
            proxy_system_template=tpl,
            ground_truth_answer="Expose transform_max_iter=1000.",
        )
        assert "Expose transform_max_iter=1000." in proxy._system_prompt
