"""Evaluate extracted McEval-Hard study cells in McEval's published Docker image."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console

from neural_code.evaluation.mceval_executor import (
    DEFAULT_IMAGE,
    DEFAULT_TIMEOUT_SECONDS,
    execute,
)
from neural_code.paths import ROOT

console = Console()
load_dotenv(ROOT / ".env")


#load saved cells without keeping the inference transcript in memory
def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


#run each test suite in the pinned McEval container
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="Run directory name under runs/.")
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument(
        "--workers", type=int, default=1, help="Maximum parallel Docker evaluations."
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    run_dir = ROOT / "runs" / args.run_id
    cells_path = run_dir / "cells.jsonl"
    results_path = run_dir / "results.jsonl"
    if not cells_path.is_file():
        parser.error(f"Extract run cells first: {cells_path} is missing")
    if results_path.exists():
        parser.error(
            f"Results already exist: {results_path}; create a new inference run to re-evaluate"
        )

    cells = [
        cell for cell in _read_jsonl(cells_path) if cell.get("source_benchmark") == "McEval-Hard"
    ]
    if not cells:
        parser.error("No McEval-Hard cells were found in this run")

    #turn missing code and test failures into explicit result rows
    def evaluate_cell(cell: dict) -> dict:
        code = cell.get("generated_output") or ""
        suite = cell.get("test_suite") or ""
        if not code:
            passed, error = False, cell.get("output_error") or "NoCodeExtracted"
        elif not suite:
            passed, error = False, "MissingTestSuite"
        else:
            passed, error = execute(code, suite, timeout_seconds=args.timeout)
        if passed:
            verdict = "PASS"
        elif error.startswith("AssertionError"):
            verdict = "FAIL"
        elif error.startswith("TimeoutError"):
            verdict = "TIMEOUT"
        else:
            verdict = "ERROR"
        return {
            "task_id": cell["task_id"],
            "model": cell["model"],
            "condition": cell["condition"],
            "variant": cell["variant"],
            "sample_index": cell["sample_index"],
            "test_result": verdict,
            "pass_at_1": 1.0 if passed else 0.0,
            "error": "" if passed else error,
            "evaluation_backend": "mceval-docker-image",
            "evaluation_image": os.getenv("MCEVAL_DOCKER_IMAGE", DEFAULT_IMAGE),
            "evaluation_platform": os.getenv("MCEVAL_DOCKER_PLATFORM", "linux/amd64"),
            "solution_sha256": hashlib.sha256(code.encode()).hexdigest() if code else "",
            "test_suite_sha256": hashlib.sha256(suite.encode()).hexdigest() if suite else "",
            "evaluated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        }

    results_by_index = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(evaluate_cell, cell): (index, cell) for index, cell in enumerate(cells)
        }
        for future in as_completed(futures):
            index, cell = futures[future]
            row = future.result()
            results_by_index[index] = row
            console.print(
                f"[{len(results_by_index)}/{len(cells)}] "
                f"{cell['task_id']} {cell['condition']}/{cell['variant']} "
                f"sample-{cell['sample_index']}: {row['test_result']}"
            )
    results = [results_by_index[index] for index in range(len(cells))]

    with results_path.open("w", encoding="utf-8") as stream:
        for row in results:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest_path = run_dir / "run.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["evaluation"] = {
        "status": "completed",
        "benchmark": "McEval-Hard paired study",
        "backend": "McEval published Docker runtime image",
        "workers": args.workers,
        "cells": len(results),
        "results_file": "results.jsonl",
        "finished_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    passed = sum(row["pass_at_1"] for row in results)
    console.print(f"Results: {int(passed)}/{len(results)} passed -> {results_path}")


if __name__ == "__main__":
    main()
