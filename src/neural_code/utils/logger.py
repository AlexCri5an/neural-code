"""JSONL logger for saving model interactions during experiments."""

from __future__ import annotations

import json
from pathlib import Path
from threading import Lock
from uuid import uuid4

from neural_code.utils.config import LogEntry


class PipelineLogger:
    """Append-only logger where each line is a LogEntry record."""

    def __init__(self, log_path: Path | str, attempt_id: str | None = None) -> None:
        self.log_path = Path(log_path)
        self.attempt_id = attempt_id or str(uuid4())
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = Lock()

    #append under a lock so parallel workers do not mix log lines
    def log(self, entry: LogEntry) -> None:
        """Append one log entry and flush to disk."""
        line = entry.model_copy(update={"attempt_id": self.attempt_id}).model_dump_json() + "\n"
        with self._write_lock:
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()

    #drop a broken partial line left by an interrupted write
    def load_all(self) -> list[LogEntry]:
        """Read all entries from the log file."""
        if not self.log_path.exists():
            return []
        raw = self.log_path.read_bytes()
        if raw and not raw.endswith(b"\n"):
            last_line_start = raw.rfind(b"\n") + 1
            try:
                json.loads(raw[last_line_start:])
            except (json.JSONDecodeError, UnicodeDecodeError):
                with open(self.log_path, "r+b") as fh:
                    fh.truncate(last_line_start)
            else:
                with open(self.log_path, "ab") as fh:
                    fh.write(b"\n")
        entries: list[LogEntry] = []
        with open(self.log_path, encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    entries.append(LogEntry.model_validate_json(line))
                except Exception as exc:
                    raise ValueError(
                        f"Corrupt log line at {self.log_path}:{lineno}: {exc}"
                    ) from exc
        return entries

    def __repr__(self) -> str:
        return f"PipelineLogger(path={self.log_path})"
