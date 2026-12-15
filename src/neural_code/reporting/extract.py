"""Extract one analysis record per experiment cell from a run's raw JSONL."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import UTC, datetime

from neural_code.paths import ROOT
from neural_code.utils.config import LogEntry
from neural_code.utils.logger import PipelineLogger

CODE_PHASES = {"direct_code", "final_code", "forced_code"}
PHASE_PRIORITY = {"direct_code": 0, "final_code": 1, "forced_code": 2}


#join log entries that belong to the same task and sample
def extract_cells(entries: list[LogEntry], tasks: dict[str, dict]) -> list[dict]:
    """Normalize questions, answers, reasoning, and terminal code per cell."""
    groups: dict[tuple, list[LogEntry]] = defaultdict(list)
    for entry in entries:
        key = (
            entry.task_id,
            entry.model,
            entry.condition,
            entry.variant,
            entry.sample_index,
        )
        groups[key].append(entry)

    cells = []
    for key, all_records in sorted(groups.items(), key=lambda item: tuple(map(str, item[0]))):
        by_attempt: dict[str, list[LogEntry]] = defaultdict(list)
        for entry in all_records:
            by_attempt[entry.attempt_id or "legacy"].append(entry)
        records = max(
            by_attempt.values(),
            key=lambda attempt: max(entry.timestamp for entry in attempt),
        )
        task_id, model, condition, variant, sample_index = key
        records.sort(key=lambda entry: (entry.turn_index, entry.timestamp))
        terminal = [entry for entry in records if entry.phase in CODE_PHASES]
        final = max(
            terminal,
            key=lambda entry: (PHASE_PRIORITY[entry.phase], entry.turn_index),
            default=None,
        )
        task = tasks.get(task_id, {})
        questions = [
            {
                "turn": entry.turn_index,
                "text": entry.parsed_output.question_text,
                "answer": entry.user_proxy_answer,
            }
            for entry in records
            if entry.phase == "clarification_question" and entry.parsed_output.question_text
        ]
        reasoning = [
            {"turn": entry.turn_index, "phase": entry.phase, "text": entry.reasoning_content}
            for entry in records
            if entry.reasoning_content
        ]
        prompt = task.get("clear_prompt" if variant == "clear" else "underspecified_prompt", "")
        has_exact_prediction = bool(final and final.prediction_patch is not None)
        generated_output = (
            final.prediction_patch if has_exact_prediction else final.final_code if final else None
        )
        cells.append(
            {
                "task_id": task_id,
                "source_benchmark": task.get("source_benchmark"),
                "instance_id": task.get("instance_id"),
                "language": task.get("language"),
                "model": model,
                "condition": condition,
                "variant": variant,
                "sample_index": sample_index,
                "prompt": prompt,
                "questions": questions,
                "reasoning": reasoning,
                "generated_output": generated_output,
                "output_phase": final.phase if final else None,
                "output_error": final.error if final else "No terminal code response",
                "test_suite": task.get("tests")
                if task.get("source_benchmark") == "McEval-Hard"
                else None,
                "ground_truth_answer": task.get("ground_truth_answer"),
                "deleted_text": task.get("deleted_text"),
                "fail_to_pass": task.get("FAIL_TO_PASS"),
                "base_commit": task.get("base_commit"),
            }
        )
    return cells


#load task text once so each extracted cell can include its prompt
def _read_tasks() -> dict[str, dict]:
    dataset = ROOT / "data/combined_dataset.jsonl"
    with dataset.open(encoding="utf-8") as stream:
        return {
            record["task_id"]: record
            for line in stream
            if line.strip()
            for record in [json.loads(line)]
        }


#read the run log and save its compact cell records
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="Run directory name under runs/.")
    args = parser.parse_args()

    run_dir = ROOT / "runs" / args.run_id
    inference_path = run_dir / "inference.jsonl"
    if not inference_path.is_file():
        parser.error(f"No inference log found at {inference_path}")
    cells = extract_cells(PipelineLogger(inference_path).load_all(), _read_tasks())
    cells_path = run_dir / "cells.jsonl"
    with cells_path.open("w", encoding="utf-8") as stream:
        for cell in cells:
            stream.write(json.dumps(cell, ensure_ascii=False) + "\n")

    manifest_path = run_dir / "run.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["extraction"] = {
        "status": "completed",
        "cell_count": len(cells),
        "file": "cells.jsonl",
        "finished_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Extracted {len(cells)} cells: {cells_path}")


if __name__ == "__main__":
    main()
