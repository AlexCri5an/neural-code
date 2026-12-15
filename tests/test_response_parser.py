"""Unit tests for the tagged response protocol parser."""

from neural_code.pipeline.response_parser import parse_model_response


class TestParseModelResponse:
    def test_empty_string_is_empty(self):
        assert parse_model_response("").type == "empty"

    def test_whitespace_only_is_empty(self):
        assert parse_model_response("   \n  ").type == "empty"

    def test_code_block(self):
        text = "<action>code</action>\n<code>\ndef foo():\n    return 1\n</code>"
        parsed = parse_model_response(text)
        assert parsed.type == "code"
        assert parsed.code == "def foo():\n    return 1"
        assert parsed.parse_mode == "tags"

    def test_question_block(self):
        text = "<action>question</action>\n<question>\nWhat should the return type be?\n</question>"
        parsed = parse_model_response(text)
        assert parsed.type == "question"
        assert parsed.question_text == "What should the return type be?"
        assert parsed.code is None
        assert parsed.parse_mode == "tags"

    def test_code_with_prose_around_tags(self):
        text = "Sure, here you go.\n<action>code</action>\n<code>\nx = 1\n</code>\nHope it helps."
        parsed = parse_model_response(text)
        assert parsed.type == "code"
        assert parsed.code == "x = 1"

    def test_code_preserves_arbitrary_content(self):
        code = 'def f():\n    return {"a": 1, "b": "</code>"}'
        text = f"<action>code</action>\n<code>\n{code}\n</code>"
        parsed = parse_model_response(text)
        assert parsed.type == "code"
        assert '{"a": 1' in parsed.code

    def test_unindented_multiline_code(self):
        code = "def f(x):\n    if x:\n        return 1\n    return 0"
        parsed = parse_model_response(f"<action>code</action><code>{code}</code>")
        assert parsed.code == code

    def test_diff_payload(self):
        diff = "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-old\n+new"
        parsed = parse_model_response(f"<action>code</action>\n<code>\n{diff}\n</code>")
        assert parsed.type == "code"
        assert parsed.code == diff

    def test_inferred_code_without_action_tag(self):
        parsed = parse_model_response("<code>\nx = 1\n</code>")
        assert parsed.type == "code"
        assert parsed.code == "x = 1"
        assert parsed.parse_mode == "tags_inferred"

    def test_inferred_question_without_action_tag(self):
        parsed = parse_model_response("<question>Is n positive?</question>")
        assert parsed.type == "question"
        assert parsed.question_text == "Is n positive?"
        assert parsed.parse_mode == "tags_inferred"

    def test_prose_question_without_tags_is_invalid(self):
        text = "Let me ask one critical question: should the function return -1?"
        assert parse_model_response(text).type == "invalid"

    def test_prose_with_fenced_code_is_invalid(self):
        text = "```python\ndef foo():\n    return 1\n```"
        assert parse_model_response(text).type == "invalid"

    def test_empty_code_payload_is_invalid(self):
        assert parse_model_response("<action>code</action><code>   </code>").type == "invalid"

    def test_empty_question_payload_is_invalid(self):
        text = "<action>question</action><question></question>"
        assert parse_model_response(text).type == "invalid"

    def test_action_mismatched_payload_is_invalid(self):
        text = "<action>code</action><question>Is it?</question>"
        assert parse_model_response(text).type == "invalid"

    def test_both_payloads_without_action_is_invalid(self):
        text = "<code>x = 1</code><question>Is it?</question>"
        assert parse_model_response(text).type == "invalid"

    def test_action_code_with_fenced_fallback(self):
        text = "<action>code</action>\n```python\ndef foo():\n    return 42\n```"
        parsed = parse_model_response(text)
        assert parsed.type == "code"
        assert parsed.code == "def foo():\n    return 42"
        assert parsed.parse_mode == "tags_inferred"

    def test_action_language_alias_with_fenced_fallback(self):
        text = "<action>python</action>\n```python\ndef foo():\n    return 42\n```"
        parsed = parse_model_response(text)
        assert parsed.type == "code"
        assert parsed.code == "def foo():\n    return 42"
        assert parsed.parse_mode == "tags_inferred"
