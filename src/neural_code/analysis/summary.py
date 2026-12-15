"""Summarize extracted questions and benchmark evaluation results for one run."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from neural_code.paths import ROOT


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


#keep only the last logged attempt for each cell
def _latest_attempt_rows(inference: list[dict]) -> list[dict]:
    """Keep only the latest attempt per cell across the full run."""
    cells: dict[tuple, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in inference:
        key = (
            row.get("task_id"),
            row.get("model"),
            row.get("condition"),
            row.get("variant"),
            row.get("sample_index"),
        )
        attempt_id = str(row.get("attempt_id") or "legacy")
        cells[key][attempt_id].append(row)

    latest_rows: list[dict] = []
    for by_attempt in cells.values():
        latest_attempt = max(
            by_attempt.values(),
            key=lambda attempt: max(str(entry.get("timestamp") or "") for entry in attempt),
        )
        latest_rows.extend(latest_attempt)
    return latest_rows


#read condition, variant, and sample from the saved cell id
def _swebench_group(cell_id: str) -> tuple[str, str, int]:
    """Return condition, prompt variant, and sample index encoded in a cell ID."""
    parts = cell_id.split("__")
    if len(parts) < 4 or not parts[-1].startswith("sample-"):
        return cell_id, "unknown", 0
    try:
        sample_index = int(parts[-1].removeprefix("sample-"))
    except ValueError:
        sample_index = 0
    return parts[-3], parts[-2], sample_index


#combine the three sample scores into task-level results
def _aggregate_swebench_samples(sample_cells: list[dict]) -> list[dict]:
    """Combine per-sample SWE-bench scores into one row per condition/variant."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for cell in sample_cells:
        condition, variant, sample_index = _swebench_group(cell["cell"])
        cell["condition"] = condition
        cell["variant"] = variant
        cell["sample_index"] = sample_index
        groups[(condition, variant)].append(cell)

    count_fields = (
        "submitted_instances",
        "completed_instances",
        "reported_outcome_instances",
        "resolved_instances",
        "unresolved_instances",
        "infra_failure_instances",
        "ambiguous_failure_instances",
        "empty_patch_instances",
        "error_instances",
    )
    aggregated = []
    for (condition, variant), samples in sorted(groups.items()):
        samples.sort(key=lambda item: item["sample_index"])
        totals = {field: sum(item[field] for item in samples) for field in count_fields}
        submitted = totals["submitted_instances"]
        completed = totals["completed_instances"]
        aggregated.append(
            {
                "cell": f"{condition}/{variant}",
                "condition": condition,
                "variant": variant,
                "status": (
                    "completed"
                    if all(item["status"] == "completed" for item in samples)
                    else "completed_with_errors"
                ),
                **totals,
                "sample_indices": [item["sample_index"] for item in samples],
                "run_ids": [item["run_id"] for item in samples],
                "sample_results": samples,
                "evaluation_coverage": completed / submitted if submitted else None,
                "resolution_rate": (
                    totals["resolved_instances"] / submitted if submitted else None
                ),
            }
        )
    return aggregated


#summarize the run after keeping its latest attempts
def summarize(run_dir: Path) -> dict:
    manifest_path = run_dir / "run.json"
    cells = _read_jsonl(run_dir / "cells.jsonl")
    if not manifest_path.is_file() or not cells:
        raise ValueError(f"Run is not extracted or has no cells: {run_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    question_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"cells": 0, "asked": 0})
    for cell in cells:
        group = f"{cell['condition']}/{cell['variant']}"
        question_counts[group]["cells"] += 1
        question_counts[group]["asked"] += bool(cell["questions"])
    question_rates = {
        group: {
            **counts,
            "rate": counts["asked"] / counts["cells"] if counts["cells"] else None,
        }
        for group, counts in sorted(question_counts.items())
    }

    results = _read_jsonl(run_dir / "results.jsonl")
    inference = _read_jsonl(run_dir / "inference.jsonl")
    latest_inference = _latest_attempt_rows(inference)
    inference_error_groups: dict[str, int] = defaultdict(int)
    for row in latest_inference:
        if row.get("error"):
            inference_error_groups[f"{row['condition']}/{row['variant']}"] += 1
    inference_errors = {
        "count": sum(inference_error_groups.values()),
        "by_condition_variant": dict(sorted(inference_error_groups.items())),
    }
    token_rows = [row.get("tokens") or {} for row in inference]
    reported_costs = [row["cost"] for row in token_rows if row.get("cost") is not None]
    usage_summary = {
        "prompt_tokens": sum(row.get("prompt", 0) or 0 for row in token_rows),
        "cached_prompt_tokens": sum(row.get("cached_prompt", 0) or 0 for row in token_rows),
        "completion_tokens": sum(row.get("completion", 0) or 0 for row in token_rows),
        "reasoning_tokens": sum(row.get("reasoning", 0) or 0 for row in token_rows),
        "cost_usd": round(sum(reported_costs), 8) if reported_costs else None,
        "cost_entries": len(reported_costs),
        "uncosted_entries": len(token_rows) - len(reported_costs),
        "cost_sources": sorted(
            {row["cost_source"] for row in token_rows if row.get("cost_source")}
        ),
    }
    performance: dict[str, dict[str, float | int | None]] = {}
    grouped_results: dict[str, list[dict]] = defaultdict(list)
    task_performance: dict[str, dict[str, dict[str, float | int | None]]] = {}
    grouped_by_task: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in results:
        group = f"{row['condition']}/{row['variant']}"
        grouped_results[group].append(row)
        grouped_by_task[row["task_id"]][group].append(row)

    def performance_stats(rows: list[dict]) -> dict[str, float | int | None]:
        outcomes: dict[str, int] = defaultdict(int)
        for row in rows:
            outcomes[str(row.get("test_result", "UNKNOWN")).upper()] += 1
        passed = outcomes.get("PASS", 0)
        return {
            "cells": len(rows),
            "passed": passed,
            "failed": outcomes.get("FAIL", 0),
            "timeouts": outcomes.get("TIMEOUT", 0),
            "errors": outcomes.get("ERROR", 0),
            "pass_rate": passed / len(rows) if rows else None,
        }

    for group, rows in sorted(grouped_results.items()):
        performance[group] = performance_stats(rows)
    for task_id, groups in sorted(grouped_by_task.items()):
        task_performance[task_id] = {
            group: performance_stats(rows) for group, rows in sorted(groups.items())
        }

    swebench_sample_cells = []
    evaluation = manifest.get("evaluation", {})
    evaluation_cells = evaluation.get("cells", [])
    cell_statuses = []
    if not isinstance(evaluation_cells, list):
        evaluation_cells = []
    for cell in evaluation_cells:
        report_value = cell.get("official_report")
        if not report_value:
            continue
        report_path = run_dir / report_value
        if not report_path.is_file():
            continue
        report = json.loads(report_path.read_text(encoding="utf-8"))
        submitted = int(report.get("submitted_instances", len(report.get("submitted_ids", []))))
        completed = int(report.get("completed_instances", len(report.get("completed_ids", []))))
        resolved = int(report.get("resolved_instances", 0))
        unresolved = int(report.get("unresolved_instances", 0))
        infra_failures = int(report.get("infra_failure_instances", 0))
        ambiguous_failures = int(report.get("ambiguous_failure_instances", 0))
        empty_patches = int(report.get("empty_patch_instances", 0))
        errors = int(report.get("error_instances", len(report.get("error_ids", []))))
        reported_outcomes = resolved + unresolved
        status = cell.get("status", "unknown")
        if errors:
            status = "completed_with_errors"
        elif status == "unknown":
            status = "completed" if report_path.is_file() else "missing_report"
        cell_statuses.append(status)
        swebench_sample_cells.append(
            {
                "cell": cell["cell"],
                "run_id": cell["run_id"],
                "sample_index": _swebench_group(cell["cell"])[2],
                "status": status,
                "submitted_instances": submitted,
                "completed_instances": completed,
                "reported_outcome_instances": reported_outcomes,
                "resolved_instances": resolved,
                "unresolved_instances": unresolved,
                "infra_failure_instances": infra_failures,
                "ambiguous_failure_instances": ambiguous_failures,
                "empty_patch_instances": empty_patches,
                "error_instances": errors,
                "infra_failure_ids": report.get("infra_failure_ids", []),
                "ambiguous_failure_ids": report.get("ambiguous_failure_ids", []),
                "empty_patch_ids": report.get("empty_patch_ids", []),
                "error_ids": report.get("error_ids", []),
                "failure_reasons": report.get("failure_reasons", {}),
                "evaluation_coverage": completed / submitted if submitted else None,
                "resolution_rate": resolved / submitted if submitted else None,
            }
        )
    swebench_cells = _aggregate_swebench_samples(swebench_sample_cells)
    swebench_status = evaluation.get("status")
    if cell_statuses and any(status != "completed" for status in cell_statuses):
        swebench_status = "completed_with_errors"

    summary = {
        "schema_version": 2,
        "run_id": manifest["run_id"],
        "benchmark": "McEval-Hard paired study"
        if manifest["source_filter"] == "mceval"
        else "SWE-bench Verified",
        "model": manifest["model"],
        "tasks": len(manifest.get("task_ids", [])),
        "cells": len(cells),
        "usage": usage_summary,
        "inference_errors": inference_errors,
        "questions": {
            "by_condition_variant": question_rates,
        },
        "performance": performance,
        "performance_by_task": task_performance,
        "swebench_cells": swebench_cells,
        "swebench_sample_cells": swebench_sample_cells,
        "swebench_status": swebench_status,
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="Run directory name under runs/.")
    args = parser.parse_args()
    run_dir = ROOT / "runs" / args.run_id
    summary = summarize(run_dir)
    summary_path = run_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    manifest_path = run_dir / "run.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if summary["swebench_cells"]:
        manifest_evaluation = manifest.setdefault("evaluation", {})
        manifest_evaluation["status"] = summary["swebench_status"]
        status_by_cell = {
            cell["cell"]: cell for cell in summary["swebench_sample_cells"]
        }
        for cell in manifest_evaluation.get("cells", []):
            result = status_by_cell.get(cell.get("cell"))
            if result:
                for key in (
                    "status",
                    "submitted_instances",
                    "completed_instances",
                    "resolved_instances",
                    "unresolved_instances",
                    "infra_failure_instances",
                    "ambiguous_failure_instances",
                    "empty_patch_instances",
                    "error_instances",
                    "infra_failure_ids",
                    "ambiguous_failure_ids",
                    "empty_patch_ids",
                    "failure_reasons",
                    "error_ids",
                ):
                    cell[key] = result[key]
    manifest["analysis"] = {"status": "completed", "summary_file": "summary.json"}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Summary: {summary_path}")
    print(
        f"{summary['benchmark']} | model={summary['model']} | "
        f"tasks={summary['tasks']} | cells={summary['cells']}"
    )
    print(f"Inference cell errors: {summary['inference_errors']['count']}")
    usage = summary["usage"]
    cost = f"${usage['cost_usd']:.6f}" if usage["cost_usd"] is not None else "n/a"
    print(
        f"Usage: input={usage['prompt_tokens']:,} tokens "
        f"(cached={usage['cached_prompt_tokens']:,}), "
        f"output={usage['completion_tokens']:,}; estimated cost={cost} "
        f"({usage['cost_entries']} priced, {usage['uncosted_entries']} unpriced entries)"
    )
    for group, counts in summary["questions"]["by_condition_variant"].items():
        rate = counts["rate"]
        display = f"{rate:.1%}" if rate is not None else "n/a"
        print(f"Questions {group}: {counts['asked']}/{counts['cells']} ({display})")
    for group, stats in summary["performance"].items():
        rate = stats["pass_rate"]
        display = f"{rate:.1%}" if rate is not None else "n/a"
        print(
            f"Pass rate {group}: {stats['passed']}/{stats['cells']} ({display}); "
            f"fail={stats['failed']}, timeout={stats['timeouts']}, errors={stats['errors']}"
        )
    for cell in summary["swebench_cells"]:
        rate = cell["resolution_rate"]
        display = f"{rate:.1%}" if rate is not None else "n/a"
        print(
            f"SWE-bench {cell['cell']} across samples {cell['sample_indices']}: "
            f"{cell['resolved_instances']}/{cell['submitted_instances']} resolved ({display}); "
            f"completed={cell['completed_instances']}, "
            f"unresolved={cell['unresolved_instances']}, "
            f"ambiguous={cell['ambiguous_failure_instances']}, "
            f"infra={cell['infra_failure_instances']}, errors={cell['error_instances']}, "
            f"coverage={cell['evaluation_coverage']}"
        )


if __name__ == "__main__":
    main()
