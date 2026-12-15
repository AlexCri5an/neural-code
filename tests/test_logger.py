"""Unit tests for PipelineLogger."""

import json
import uuid

import pytest

from neural_code.utils.config import LogEntry, ParsedOutput, TokenUsage
from neural_code.utils.logger import PipelineLogger


def _make_entry(**overrides) -> LogEntry:
    defaults = dict(
        log_id=str(uuid.uuid4()),
        task_id="test_task_001",
        task_level="function",
        variant="clear",
        model="gpt-6-luna",
        condition="A",
        sample_index=0,
        turn_index=0,
        phase="direct_code",
        system_prompt="sys",
        user_prompt="user",
        raw_response="def foo(): pass",
        parsed_output=ParsedOutput(type="code", code="def foo(): pass"),
        tokens=TokenUsage(prompt=10, completion=5),
        latency_seconds=0.5,
    )
    defaults.update(overrides)
    return LogEntry(**defaults)


class TestPipelineLogger:
    def test_log_creates_file(self, tmp_path):
        log = tmp_path / "test.jsonl"
        logger = PipelineLogger(log)
        logger.log(_make_entry())
        assert log.exists()

    def test_log_appends_multiple_entries(self, tmp_path):
        log = tmp_path / "test.jsonl"
        logger = PipelineLogger(log)
        logger.log(_make_entry(task_id="t1"))
        logger.log(_make_entry(task_id="t2"))
        logger.log(_make_entry(task_id="t3"))
        lines = log.read_text().strip().splitlines()
        assert len(lines) == 3

    def test_load_all_returns_correct_entries(self, tmp_path):
        log = tmp_path / "test.jsonl"
        logger = PipelineLogger(log)
        for i in range(5):
            logger.log(_make_entry(task_id=f"task_{i}", sample_index=i))
        entries = logger.load_all()
        assert len(entries) == 5
        assert [e.sample_index for e in entries] == list(range(5))

    def test_load_all_on_empty_file_returns_empty_list(self, tmp_path):
        log = tmp_path / "test.jsonl"
        logger = PipelineLogger(log)
        assert logger.load_all() == []

    def test_load_all_on_missing_file_returns_empty_list(self, tmp_path):
        logger = PipelineLogger(tmp_path / "nonexistent.jsonl")
        assert logger.load_all() == []

    def test_each_line_is_valid_json(self, tmp_path):
        log = tmp_path / "test.jsonl"
        logger = PipelineLogger(log)
        logger.log(_make_entry())
        for line in log.read_text().strip().splitlines():
            parsed = json.loads(line)
            assert "task_id" in parsed

    def test_corrupt_line_raises_value_error(self, tmp_path):
        log = tmp_path / "test.jsonl"
        log.write_text('{"bad": "json"}\n')
        logger = PipelineLogger(log)
        with pytest.raises(ValueError, match="Corrupt log"):
            logger.load_all()

    def test_parent_dirs_created_automatically(self, tmp_path):
        log = tmp_path / "deep" / "nested" / "test.jsonl"
        logger = PipelineLogger(log)
        logger.log(_make_entry())
        assert log.exists()
