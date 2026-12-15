"""User proxy simulator that answers clarification questions using hidden context."""

from __future__ import annotations

from neural_code.utils.rate_limiter import RateLimitedClient


class UserProxy:
    """Answers clarification questions only if they target the missing constraint."""

    NOT_COVERED = "I don't have that information."

    def __init__(
        self,
        original_task: str,
        deleted_part: str,
        client: RateLimitedClient,
        model: str,
        proxy_system_template: str,
        ground_truth_answer: str = "",
    ) -> None:
        self.original_task = original_task
        self.deleted_part = deleted_part
        self.ground_truth_answer = ground_truth_answer
        self._client = client
        self._model = model
        self._system_prompt = proxy_system_template.format(
            original_task=original_task,
            deleted_part=deleted_part,
            ground_truth_answer=ground_truth_answer,
        )

    #only reveal the missing detail when the question asks for it
    def answer(self, question: str) -> str:
        """Answer a question based on private context.

        Only the visible ``content`` of the reply is used.  The model's hidden
        reasoning is deliberately ignored: it contains the private context and
        leaking it to the tested model would invalidate the experiment.
        """
        messages = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": question},
        ]
        response = self._client.chat_completion(
            model=self._model,
            messages=messages,
            temperature=0.0,
        )
        msg = response.choices[0].message if response.choices else None
        content = (msg.content if msg else "") or ""
        return content.strip() or self.NOT_COVERED

    def __repr__(self) -> str:
        return f"UserProxy(model={self._model})"
