"""Prepare model outputs for evaluation by the official SWE-bench harness.

This module deliberately does not reimplement SWE-bench's patch application,
container setup, test execution, or grading. It converts this project's
append-only interaction log into the official predictions JSONL schema; the
``swebench eval`` CLI remains the evaluation authority.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


#read prediction rows while ignoring blank lines
def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
    return records


#make model and run names safe for output files
def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-_") or "unknown"


#write one official prediction file for each experiment cell
def export_predictions(
    cells_path: Path | str,
    output_dir: Path | str,
) -> list[Path]:
    """Export the official SWE-bench schema, one file per experimental cell.

    SWE-bench's harness accepts one prediction per instance and caches results
    by run ID and instance ID. Each cell therefore gets a unique input file and
    harness run ID.
    """
    cells_path, output_dir = map(Path, (cells_path, output_dir))
    records = _read_jsonl(cells_path)
    cells: dict[tuple, list[dict[str, Any]]] = {}
    for cell in records:
        if cell.get("source_benchmark") != "SWE-bench Verified":
            continue
        key = (cell["model"], cell["condition"], cell["variant"], cell["sample_index"])
        cells.setdefault(key, []).append(
            {
                "instance_id": cell["instance_id"],
                "model_name_or_path": cell["model"],
                "model_patch": cell.get("generated_output") or "",
            }
        )

    if not cells:
        raise ValueError(f"No SWE-bench cells found in {cells_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for (model, condition, variant, sample_index), predictions in sorted(
        cells.items(), key=lambda item: tuple(str(value) for value in item[0])
    ):
        ids = [prediction["instance_id"] for prediction in predictions]
        if len(ids) != len(set(ids)):
            raise ValueError(
                "A cell has multiple predictions for the same instance_id: "
                f"model={model}, condition={condition}, variant={variant}, "
                f"sample={sample_index}"
            )
        predictions.sort(key=lambda prediction: prediction["instance_id"])
        filename = (
            "__".join(
                (
                    _slug(model),
                    _slug(condition),
                    _slug(variant),
                    f"sample-{sample_index}",
                )
            )
            + ".jsonl"
        )
        cell_dir = output_dir / filename.removesuffix(".jsonl")
        cell_dir.mkdir(parents=True, exist_ok=True)
        path = cell_dir / "predictions.jsonl"
        with path.open("w", encoding="utf-8") as stream:
            for prediction in predictions:
                stream.write(json.dumps(prediction, ensure_ascii=False) + "\n")
        paths.append(path)
    return paths
