"""Validate curated pairs and merge them into the combined dataset."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from rich.console import Console

from neural_code.paths import ROOT

console = Console()


#fail early if a curated file is missing or malformed
def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Required curated dataset not found: {path}")
    records = []
    with open(path, encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
    return records


#keep the benchmark order fixed in the combined files
def merge_combined() -> None:
    """Merge McEval-Hard and SWE-bench Verified into combined dataset files."""
    mceval_path = ROOT / "data/curated/mceval_pairs.jsonl"
    swebench_path = ROOT / "data/curated/swebench_pairs.jsonl"

    mceval = load_jsonl(mceval_path)
    swebench = load_jsonl(swebench_path)
    if not mceval or not swebench:
        raise ValueError(
            "Both curated datasets must contain tasks before creating the combined dataset."
        )

    console.print(f"[INFO] Loaded {len(mceval)} McEval-Hard task pairs.")
    console.print(f"[INFO] Loaded {len(swebench)} SWE-bench Verified task pairs.")

    combined = mceval + swebench

    out_jsonl = ROOT / "data/combined_dataset.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for rec in combined:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    console.print(f"[INFO] Saved combined dataset to {out_jsonl}")

    out_csv = ROOT / "data/combined_dataset.csv"

    preferred_keys = [
        "task_id",
        "instance_id",
        "task_level",
        "source_benchmark",
        "repo",
        "language",
        "clear_prompt",
        "underspecified_prompt",
        "deleted_text",
        "ground_truth_answer",
        "tests",
        "FAIL_TO_PASS",
        "PASS_TO_PASS",
        "base_commit",
        "test_suite_path",
        "selection_notes",
        "curator",
    ]
    common_keys = [key for key in preferred_keys if any(key in rec for rec in combined)]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=common_keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(combined)
    console.print(f"[INFO] Saved combined dataset to {out_csv}")


def main() -> None:
    merge_combined()


if __name__ == "__main__":
    main()
