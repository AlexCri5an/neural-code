"""Deterministic parser for the tagged response protocol.

Every model call is instructed (via the system prompt) to answer in exactly
one of two forms:

    <action>code</action>
    <code>
    ... complete solution ...
    </code>

    <action>question</action>
    <question>
    ... one clarification question ...
    </question>

Parsing is purely structural: we look for the ``<action>`` tag and the
corresponding payload tag.  There are no content heuristics (no question-mark
counting, no keyword detection) and the payload never needs escaping, unlike
JSON, so arbitrary code and diffs survive verbatim.

If the reply cannot be interpreted structurally it is classified as
``invalid`` and the caller retries once with a corrective message.
"""

from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass
from typing import Literal

ParsedType = Literal["code", "question", "empty", "invalid"]
ParseMode = Literal["tags", "tags_inferred", "invalid"]

ACTION_RE = re.compile(r"<action>\s*([a-zA-Z0-9_+ -]+)\s*</action>", re.IGNORECASE)
CODE_RE = re.compile(r"<code>(.*?)</code>", re.IGNORECASE | re.DOTALL)
QUESTION_RE = re.compile(r"<question>(.*?)</question>", re.IGNORECASE | re.DOTALL)
FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]*)[ \t]*\n(.*?)```", re.DOTALL)

ACTION_CODE_ALIASES = {
    "code",
    "python",
    "py",
    "bash",
    "sh",
    "javascript",
    "js",
    "typescript",
    "ts",
    "java",
    "c",
    "cpp",
    "c++",
    "csharp",
    "c#",
    "rust",
    "go",
    "php",
    "ruby",
    "swift",
    "kotlin",
    "racket",
    "fortran",
    "julia",
    "lua",
    "perl",
    "scala",
    "dart",
    "haskell",
    "clojure",
    "elixir",
    "erlang",
    "tcl",
    "vb",
    "visual_basic",
}

CORRECTION_MESSAGE = (
    "Your previous reply did not follow the required format. Reply using exactly "
    "one of these two forms and nothing else:\n"
    "<action>code</action>\n<code>\n...solution code...\n</code>\n"
    "or\n"
    "<action>question</action>\n<question>\n...one question...\n</question>"
)


@dataclass(frozen=True)
class ParsedResponse:
    """Result of parsing one raw model reply."""

    type: ParsedType
    code: str | None = None
    question_text: str | None = None
    parse_mode: ParseMode = "invalid"


#remove wrapper whitespace but keep code indentation intact
def _clean_payload(payload: str) -> str:
    """Dedent and trim a tagged payload without altering relative indentation."""
    return textwrap.dedent(payload).strip("\n").rstrip()


#accept the tagged format and mark ambiguous replies as invalid
def parse_model_response(text: str) -> ParsedResponse:
    """Parse a raw model reply into a protocol object or an ``invalid`` marker."""
    if not text or not text.strip():
        return ParsedResponse(type="empty", parse_mode="invalid")

    action_match = ACTION_RE.search(text)
    action_raw = action_match.group(1).lower().strip() if action_match else None
    if action_raw:
        if action_raw in ACTION_CODE_ALIASES:
            action = "code"
        elif action_raw == "question":
            action = "question"
        else:
            action = action_raw
    else:
        action = None

    code_match = CODE_RE.search(text)
    question_match = QUESTION_RE.search(text)
    code = _clean_payload(code_match.group(1)) if code_match else None
    question = _clean_payload(question_match.group(1)) if question_match else None

    if action == "code":
        if code:
            return ParsedResponse(type="code", code=code, parse_mode="tags")
        if not code_match:
            c_open = re.search(r"<code>\s*(.*)", text, re.IGNORECASE | re.DOTALL)
            if c_open:
                c_text = _clean_payload(c_open.group(1))
                if c_text:
                    return ParsedResponse(type="code", code=c_text, parse_mode="tags")

            blocks = FENCE_RE.findall(text)
            if blocks:
                f_code = _clean_payload(blocks[-1])
                if f_code:
                    return ParsedResponse(type="code", code=f_code, parse_mode="tags_inferred")

    if action == "question":
        if question:
            return ParsedResponse(type="question", question_text=question, parse_mode="tags")
        if not question_match:
            q_open = re.search(r"<question>\s*(.*)", text, re.IGNORECASE | re.DOTALL)
            if q_open:
                q_text = _clean_payload(q_open.group(1))
                if q_text:
                    return ParsedResponse(type="question", question_text=q_text, parse_mode="tags")

    if action is None:
        if code and not question:
            return ParsedResponse(type="code", code=code, parse_mode="tags_inferred")
        if question and not code:
            return ParsedResponse(
                type="question", question_text=question, parse_mode="tags_inferred"
            )
        if not code_match and not question_match:
            q_open = re.search(r"<question>\s*(.*)", text, re.IGNORECASE | re.DOTALL)
            if q_open:
                q_text = _clean_payload(q_open.group(1))
                if q_text:
                    return ParsedResponse(
                        type="question", question_text=q_text, parse_mode="tags_inferred"
                    )
            c_open = re.search(r"<code>\s*(.*)", text, re.IGNORECASE | re.DOTALL)
            if c_open:
                c_text = _clean_payload(c_open.group(1))
                if c_text:
                    return ParsedResponse(type="code", code=c_text, parse_mode="tags_inferred")

    return ParsedResponse(type="invalid", parse_mode="invalid")
