"""Export extracted cells and grade them with the official SWE-bench CLI."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import re
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from neural_code.evaluation.swebench_executor import export_predictions
from neural_code.paths import ROOT


#use the evaluator installed in the locked environment
def _find_cli() -> str | None:
    cli = shutil.which("swebench")
    if cli:
        return cli
    candidate = Path(sys.executable).with_name("swebench")
    return str(candidate) if candidate.is_file() else None


#keep the exact report paths in the manifest for later analysis
def _evaluation_record(
    *,
    run_dir: Path,
    cell_id: str,
    harness_run_id: str,
    prediction_path: Path,
    report_path: Path | None,
    report: dict,
    dataset_instances: int,
    return_code: int,
) -> dict:
    report_errors = int(report.get("error_instances", 0))
    submitted = int(report.get("submitted_instances", 0))
    if return_code:
        status = "failed"
    elif report_path is None:
        status = "missing_report"
    elif report_errors:
        status = "completed_with_errors"
    else:
        status = "completed"
    return {
        "cell": cell_id,
        "run_id": harness_run_id,
        "status": status,
        "prediction_file": str(prediction_path.relative_to(run_dir)),
        "official_report": str(report_path.relative_to(run_dir)) if report_path else None,
        "return_code": return_code,
        "dataset_instances": dataset_instances,
        "submitted_instances": submitted,
        "completed_instances": int(report.get("completed_instances", 0)),
        "resolved_instances": int(report.get("resolved_instances", 0)),
        "unresolved_instances": int(report.get("unresolved_instances", 0)),
        "error_instances": report_errors,
        "error_ids": report.get("error_ids", []),
    }


#export predictions, run the official evaluator, and save its reports
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="Run directory name under runs/.")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--task-repo",
        type=Path,
        default=None,
        help=(
            "Explicitly pass a task repo to make the official harness rebuild its images. "
            "Omit this to use the already-built local images."
        ),
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    swebench = _find_cli()
    if swebench is None:
        parser.error("Install the pinned official CLI with `make setup` (swebench==5.0.2)")

    run_dir = ROOT / "runs" / args.run_id
    cells_path = run_dir / "cells.jsonl"
    manifest_path = run_dir / "run.json"
    if not cells_path.is_file() or not manifest_path.is_file():
        parser.error("Run `make extract RUN_ID=<id>` before SWE-bench evaluation")

    swebench_dir = run_dir / "swebench"
    prediction_dir = swebench_dir / "predictions"
    evaluation_dir = swebench_dir / "evaluation"
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    predictions = export_predictions(cells_path, prediction_dir)
    if not predictions:
        parser.error("No SWE-bench predictions were extracted")

    version = importlib.metadata.version("swebench")
    evaluations = []
    for prediction_path in predictions:
        cell_id = prediction_path.parent.name
        with prediction_path.open(encoding="utf-8") as stream:
            instance_ids = [json.loads(line)["instance_id"] for line in stream if line.strip()]
        if not instance_ids:
            raise ValueError(f"Prediction file contains no instances: {prediction_path}")
        harness_run_id = re.sub(r"[^A-Za-z0-9_.-]+", "-", f"{args.run_id}-{cell_id}")
        report_candidates = [
            path
            for path in evaluation_dir.glob(f"*{harness_run_id}*.json")
            if path.name != "run.json"
        ]
        existing_report_path = report_candidates[0] if report_candidates else None
        existing_report = (
            json.loads(existing_report_path.read_text(encoding="utf-8"))
            if existing_report_path
            else {}
        )
        if (
            existing_report_path
            and int(existing_report.get("submitted_instances", 0)) >= len(instance_ids)
        ):
            evaluations.append(
                _evaluation_record(
                    run_dir=run_dir,
                    cell_id=cell_id,
                    harness_run_id=harness_run_id,
                    prediction_path=prediction_path,
                    report_path=existing_report_path,
                    report=existing_report,
                    dataset_instances=len(instance_ids),
                    return_code=0,
                )
            )
            print(f"Official SWE-bench cell already evaluated; keeping report: {cell_id}")
            continue

        command = [
            swebench,
            "eval",
            "verified",
            "--predictions",
            str(prediction_path.resolve()),
            "--run-id",
            harness_run_id,
            "--workers",
            str(args.workers),
            "--report-dir",
            str(evaluation_dir.resolve()),
        ]
        for instance_id in instance_ids:
            command.extend(("--instance", instance_id))
        if args.task_repo is not None:
            if not args.task_repo.is_dir():
                parser.error(f"SWE-bench task repo not found: {args.task_repo}")
            command.extend(("--task-repo", str(args.task_repo.resolve())))

        print(f"Official SWE-bench cell: {cell_id}")
        completed = subprocess.run(command, cwd=ROOT, check=False)
        report_candidates = [
            path
            for path in evaluation_dir.glob(f"*{harness_run_id}*.json")
            if path.name != "run.json"
        ]
        report_path = report_candidates[0] if report_candidates else None
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path else {}
        evaluations.append(
            _evaluation_record(
                run_dir=run_dir,
                cell_id=cell_id,
                harness_run_id=harness_run_id,
                prediction_path=prediction_path,
                report_path=report_path,
                report=report,
                dataset_instances=len(instance_ids),
                return_code=completed.returncode,
            )
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["evaluation"] = {
            "benchmark": "SWE-bench Verified",
            "harness": "official SWE-bench Docker harness",
            "harness_version": version,
            "status": "running",
            "cells": evaluations,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if completed.returncode:
            raise SystemExit(completed.returncode)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.setdefault(
        "evaluation",
        {
            "benchmark": "SWE-bench Verified",
            "harness": "official SWE-bench Docker harness",
            "harness_version": version,
            "cells": evaluations,
        },
    )
    manifest["evaluation"].update(
        {
            "status": (
                "completed_with_errors"
                if any(cell["status"] != "completed" for cell in evaluations)
                else "completed"
            ),
            "finished_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        }
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Official reports and prediction files: {swebench_dir}")
    for cell in evaluations:
        if cell["status"] != "completed":
            print(
                f"SWE-bench cell {cell['cell']}: {cell['status']} "
                f"(submitted={cell['submitted_instances']}, "
                f"resolved={cell['resolved_instances']}, errors={cell['error_instances']})"
            )


if __name__ == "__main__":
    main()
