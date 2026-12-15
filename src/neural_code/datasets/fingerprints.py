"""Stable fingerprints for benchmark prompt inputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


#sort records first so row order does not change the hash
def mceval_prompt_fingerprint(records: list[dict[str, Any]]) -> str:
    """Hash the McEval task IDs and both prompt variants, independent of row order."""
    prompts = [
        {
            "task_id": str(record["task_id"]),
            "clear_prompt": record["clear_prompt"],
            "underspecified_prompt": record["underspecified_prompt"],
        }
        for record in records
        if record.get("source_benchmark") == "McEval-Hard"
    ]
    prompts.sort(key=lambda record: record["task_id"])
    if not prompts:
        raise ValueError("No McEval-Hard prompts were found for fingerprinting.")
    if len({record["task_id"] for record in prompts}) != len(prompts):
        raise ValueError("Duplicate McEval-Hard task IDs found while fingerprinting.")
    payload = json.dumps(prompts, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def mceval_prompt_fingerprint_from_file(path: Path) -> str:
    """Read a JSONL dataset and fingerprint its McEval prompt pairs."""
    records = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
    return mceval_prompt_fingerprint(records)


#recover the two prompt versions from the saved result cells
def mceval_prompt_records_from_cells(cells: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Reconstruct unique clear/underspecified prompts from extracted run cells."""
    prompts: dict[str, dict[str, str]] = {}
    for cell in cells:
        if cell.get("source_benchmark") != "McEval-Hard":
            continue
        task_id = str(cell["task_id"])
        variant = cell.get("variant")
        field = "clear_prompt" if variant == "clear" else "underspecified_prompt"
        if variant not in {"clear", "underspecified"}:
            raise ValueError(f"Unknown McEval prompt variant {variant!r} for {task_id}.")
        prompt = str(cell.get("prompt") or "")
        previous = prompts.setdefault(task_id, {}).setdefault(field, prompt)
        if previous != prompt:
            raise ValueError(f"Inconsistent {variant} prompts across cells for {task_id}.")

    records = []
    for task_id, pair in sorted(prompts.items()):
        if set(pair) != {"clear_prompt", "underspecified_prompt"}:
            raise ValueError(f"Missing a prompt variant in extracted cells for {task_id}.")
        records.append({"task_id": task_id, **pair})
    return records


def mceval_prompt_fingerprint_from_cells(cells: list[dict[str, Any]]) -> str:
    """Hash the actual prompt text recorded in an extracted McEval run."""
    records = [
        {"source_benchmark": "McEval-Hard", **record}
        for record in mceval_prompt_records_from_cells(cells)
    ]
    return mceval_prompt_fingerprint(records)
