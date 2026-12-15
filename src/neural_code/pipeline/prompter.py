"""Prompt builder for Condition A and Condition B experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml

from neural_code.utils.config import TaskPair

Level = Literal["function", "agentic"]
Condition = Literal["A", "B"]
HistoryEntry = dict[str, str]
Messages = list[dict[str, str]]


class Prompter:
    """Builds chat completion message lists from prompt templates."""

    def __init__(self, templates: dict, max_clarification_turns: int = 3) -> None:
        self._templates = templates
        self._max_clarification_turns = max_clarification_turns

    @property
    def templates(self) -> dict:
        """Expose templates to experiment adapters that build official agent configs."""
        return self._templates

    @classmethod
    def from_yaml(cls, path: Path | str, max_clarification_turns: int = 3) -> Prompter:
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls(data, max_clarification_turns)

    #agentic tasks use their own system template when one is available
    def _system_prompt(self, condition: Condition, level: Level = "function") -> str:
        cond_key = "condition_A" if condition == "A" else "condition_B"
        condition_templates = self._templates[cond_key]
        prompt_key = "system_agentic" if level == "agentic" else "system"
        return (
            condition_templates.get(prompt_key, condition_templates["system"])
            .replace("{max_clarification_turns}", str(self._max_clarification_turns))
            .strip()
        )

    #add the earlier question and proxy reply back into the conversation
    def build(
        self,
        task: TaskPair,
        condition: Condition,
        history: list[HistoryEntry],
        variant: Literal["clear", "underspecified"] = "clear",
        level: Level = "function",
    ) -> Messages:
        """Create message list for the target model."""
        cond_key = "condition_A" if condition == "A" else "condition_B"
        tpl = self._templates[cond_key]

        system_msg = self._system_prompt(condition, level)
        prompt_text = task.clear_prompt if variant == "clear" else task.underspecified_prompt

        if level == "function":
            user_content = tpl["user_function"].format(task_prompt=prompt_text).strip()
        else:
            user_content = tpl["user_agentic"].format(problem_statement=prompt_text).strip()

        messages: Messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_content},
        ]

        for turn in history:
            assistant_content = turn.get("assistant_raw") or turn["question"]
            messages.append({"role": "assistant", "content": assistant_content})
            messages.append({"role": "user", "content": turn["answer"]})

        return messages
