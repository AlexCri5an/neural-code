"""Validate the completed experiment and export report-ready study analyses."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from neural_code.paths import ROOT

SCHEMA_VERSION = 3
QUESTION_LABELS = ("useful", "relevant_not_needed", "generic", "unnecessary")
PROXY_ASSESSMENTS = (
    "accurate",
    "partially_accurate",
    "incorrect",
    "unsupported",
    "appropriate_refusal",
    "inappropriate_refusal",
    "not_provided",
    "context_unavailable",
)
MODEL_DISPLAY = {"gpt-6-luna": "GPT-6 Luna", "inkling-2-mini": "Inkling-2 Mini"}
BENCHMARK_DISPLAY = {"mceval": "McEval-Hard", "swebench": "SWE-bench Verified"}
CELL_ID_PATTERN = re.compile(r"__(A|B)__(clear|underspecified)__sample-(\d+)$")
SUCCESS_OUTCOMES = {"PASS", "RESOLVED"}
ASSESSABLE_PROXY = {
    "accurate",
    "partially_accurate",
    "incorrect",
    "unsupported",
    "appropriate_refusal",
    "inappropriate_refusal",
}
ACCEPTABLE_PROXY = {"accurate", "partially_accurate", "appropriate_refusal"}


@dataclass
#one validated run keeps all inputs needed for the comparisons
class StudyRun:
    run_dir: Path
    run_id: str
    model: str
    model_family: str
    benchmark: str
    task_ids: list[str]
    cells: list[dict]
    outcomes: list[dict]
    question_events: list[dict]
    validation: dict


def read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read valid JSON from {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return data


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise ValueError(f"Required file is missing: {path}")
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object in {path}:{line_number}.")
            rows.append(row)
    return rows


def cell_key(row: dict) -> tuple:
    return (
        row.get("task_id"),
        row.get("model"),
        row.get("condition"),
        row.get("variant"),
        int(row.get("sample_index", -1)),
    )


def question_key(row: dict) -> tuple:
    return (*cell_key(row), int(row.get("turn", -1)))


def stable_seed(seed: int, token: str) -> int:
    digest = hashlib.sha256(token.encode("utf-8")).digest()
    return seed ^ int.from_bytes(digest[:4], "big")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def grouped_ratio(
    rows: list[dict],
    numerator: Callable[[dict], float],
    denominator: Callable[[dict], float],
) -> float | None:
    total_denominator = sum(denominator(row) for row in rows)
    if total_denominator <= 0:
        return None
    return sum(numerator(row) for row in rows) / total_denominator


def sign_flip_test(values: list[float], replicates: int, seed: int) -> float | None:
    if not values:
        return None
    observed = abs(sum(values) / len(values))
    rng = random.Random(seed)
    extreme = 0
    for _ in range(replicates):
        permuted = sum(value if rng.getrandbits(1) else -value for value in values) / len(values)
        extreme += abs(permuted) >= observed - 1e-15
    return (extreme + 1) / (replicates + 1)


def holm_adjust(rows: list[dict], p_key: str = "p_value") -> None:
    eligible = [(index, row[p_key]) for index, row in enumerate(rows) if row.get(p_key) is not None]
    eligible.sort(key=lambda pair: pair[1])
    running = 0.0
    count = len(eligible)
    for rank, (index, p_value) in enumerate(eligible):
        adjusted = min(1.0, (count - rank) * p_value)
        running = max(running, adjusted)
        rows[index]["holm_adjusted_p_value"] = running
    for row in rows:
        row.setdefault("holm_adjusted_p_value", None)


#match each score to exactly one extracted cell
def _load_mceval_outcomes(run_dir: Path, cells: list[dict], model: str) -> list[dict]:
    results = read_jsonl(run_dir / "results.jsonl")
    results_by_key = {}
    for result in results:
        key = cell_key(result)
        if key in results_by_key:
            raise ValueError(f"Duplicate McEval result row in {run_dir}: {key}")
        results_by_key[key] = result
    cell_keys = {cell_key(cell) for cell in cells}
    if set(results_by_key) != cell_keys:
        missing = len(cell_keys - set(results_by_key))
        extra = len(set(results_by_key) - cell_keys)
        raise ValueError(f"McEval results mismatch in {run_dir}: missing={missing}, extra={extra}")
    outcomes = []
    for result in results:
        if result.get("model") != model:
            raise ValueError(f"Model mismatch in McEval results for {run_dir}.")
        outcome = str(result.get("test_result") or "UNKNOWN").upper()
        outcomes.append(
            {
                **{key: result[key] for key in ("task_id", "model", "condition", "variant")},
                "sample_index": int(result["sample_index"]),
                "outcome": outcome,
                "success": int(outcome == "PASS"),
                "outcome_detail": result.get("error"),
            }
        )
    return outcomes


#read the official reports named by the run manifest
def _load_swebench_outcomes(
    run_dir: Path, manifest: dict, cells: list[dict], model: str
) -> list[dict]:
    evaluation_cells = manifest.get("evaluation", {}).get("cells", [])
    if not isinstance(evaluation_cells, list) or not evaluation_cells:
        raise ValueError(f"SWE-bench evaluation manifest has no cell reports in {run_dir}.")
    task_by_instance = {
        cell.get("instance_id"): cell.get("task_id")
        for cell in cells
        if cell.get("instance_id")
    }
    outcomes = []
    seen_report_groups = set()
    for evaluation_cell in evaluation_cells:
        cell_id = str(evaluation_cell.get("cell", ""))
        match = CELL_ID_PATTERN.search(cell_id)
        if not match:
            raise ValueError(f"Cannot parse condition/variant/sample from SWE cell {cell_id!r}.")
        condition, variant, sample_text = match.groups()
        sample_index = int(sample_text)
        group_key = (condition, variant, sample_index)
        if group_key in seen_report_groups:
            raise ValueError(
                f"Duplicate SWE-bench evaluation report group in {run_dir}: {group_key}"
            )
        seen_report_groups.add(group_key)
        report_value = evaluation_cell.get("official_report")
        report_path = run_dir / str(report_value or "")
        if not report_value or not report_path.is_file():
            raise ValueError(f"Missing official SWE-bench report for {cell_id}: {report_path}")
        report = read_json(report_path)
        submitted_ids = report.get("submitted_ids") or []
        resolved = set(report.get("resolved_ids") or [])
        unresolved = set(report.get("unresolved_ids") or [])
        empty = set(report.get("empty_patch_ids") or [])
        infra = set(report.get("infra_failure_ids") or [])
        ambiguous = set(report.get("ambiguous_failure_ids") or [])
        errors = set(report.get("error_ids") or [])
        incomplete = set(report.get("incomplete_ids") or [])
        if int(report.get("submitted_instances", len(submitted_ids))) != len(submitted_ids):
            raise ValueError(f"submitted_ids count mismatch in {report_path}.")
        if len(submitted_ids) != len(set(submitted_ids)):
            raise ValueError(f"Duplicate instance IDs in {report_path}.")
        submitted = set(submitted_ids)
        for field, ids in (
            ("resolved_ids", resolved),
            ("unresolved_ids", unresolved),
            ("empty_patch_ids", empty),
            ("infra_failure_ids", infra),
            ("ambiguous_failure_ids", ambiguous),
            ("error_ids", errors),
            ("incomplete_ids", incomplete),
        ):
            if not ids <= submitted:
                raise ValueError(f"{field} contains unsubmitted IDs in {report_path}.")
        if resolved & unresolved:
            raise ValueError(f"Resolved and unresolved IDs overlap in {report_path}.")
        for instance_id in submitted_ids:
            task_id = task_by_instance.get(instance_id)
            if task_id is None:
                raise ValueError(f"Unknown SWE-bench instance {instance_id!r} in {report_path}.")
            if instance_id in resolved:
                detail = "RESOLVED"
                success = 1
            elif instance_id in errors:
                detail = "ERROR"
                success = 0
            elif instance_id in infra:
                detail = "INFRA_FAILURE"
                success = 0
            elif instance_id in incomplete:
                detail = "INCOMPLETE"
                success = 0
            elif instance_id in empty:
                detail = "EMPTY_PATCH"
                success = 0
            elif instance_id in ambiguous:
                detail = "AMBIGUOUS_FAILURE"
                success = 0
            elif instance_id in unresolved:
                detail = "UNRESOLVED"
                success = 0
            else:
                detail = "SUBMITTED_WITHOUT_OUTCOME"
                success = 0
            outcomes.append(
                {
                    "task_id": task_id,
                    "instance_id": instance_id,
                    "model": model,
                    "condition": condition,
                    "variant": variant,
                    "sample_index": sample_index,
                    "outcome": detail,
                    "success": success,
                    "outcome_detail": report.get("failure_reasons", {}).get(instance_id),
                }
            )
    if len(seen_report_groups) != 12:
        raise ValueError(
            f"Expected 12 SWE-bench reports (2 conditions × 2 variants × 3 samples), "
            f"found {len(seen_report_groups)} in {run_dir}."
        )
    return outcomes


#check the full task by condition by sample layout before analysis
def load_run(run_dir: Path, expected_tasks: int) -> StudyRun:
    run_dir = run_dir.expanduser().resolve()
    manifest_path = run_dir / "run.json"
    if not manifest_path.is_file():
        raise ValueError(f"Missing run manifest: {manifest_path}")
    manifest = read_json(manifest_path)
    summary = read_json(run_dir / "summary.json")
    if manifest.get("run_id") != run_dir.name or summary.get("run_id") != run_dir.name:
        raise ValueError(
            f"Run ID must equal its result folder name in {run_dir}: "
            f"manifest={manifest.get('run_id')}, summary={summary.get('run_id')}"
        )
    model = str(manifest.get("model") or "")
    if not model or summary.get("model") != model:
        raise ValueError(f"Model identity mismatch between run.json and summary.json in {run_dir}.")
    source = str(manifest.get("source_filter") or "")
    if source not in BENCHMARK_DISPLAY:
        raise ValueError(f"Unknown source_filter {source!r} in {manifest_path}.")
    benchmark = BENCHMARK_DISPLAY[source]
    slug = run_dir.name.split("_granite4.2-3b_", maxsplit=1)[0]
    family = MODEL_DISPLAY.get(slug, slug)
    task_ids = [str(value) for value in manifest.get("task_ids", [])]
    if len(task_ids) != expected_tasks or len(set(task_ids)) != expected_tasks:
        raise ValueError(
            f"Expected {expected_tasks} unique manifest tasks in {run_dir}; "
            f"found {len(task_ids)} unique={len(set(task_ids))}."
        )
    samples = int(manifest.get("samples_per_prompt", 0))
    if samples != 3:
        raise ValueError(f"Expected 3 samples per task in {run_dir}, found {samples}.")
    cells = read_jsonl(run_dir / "cells.jsonl")
    expected_cell_count = expected_tasks * 2 * 2 * samples
    if len(cells) != expected_cell_count or summary.get("cells") != expected_cell_count:
        raise ValueError(
            f"Expected {expected_cell_count} extracted cells in {run_dir}; "
            f"cells={len(cells)}, summary={summary.get('cells')}"
        )
    cell_keys = [cell_key(cell) for cell in cells]
    if len(set(cell_keys)) != len(cell_keys):
        raise ValueError(f"Duplicate extracted cell keys in {run_dir}.")
    expected_keys = {
        (task_id, model, condition, variant, sample_index)
        for task_id in task_ids
        for condition in ("A", "B")
        for variant in ("clear", "underspecified")
        for sample_index in range(samples)
    }
    if set(cell_keys) != expected_keys:
        raise ValueError(f"Extracted cells do not match the full factorial design in {run_dir}.")
    for cell in cells:
        if cell.get("model") != model:
            raise ValueError(f"Cell model mismatch in {run_dir}.")
        if cell.get("source_benchmark") != benchmark:
            raise ValueError(f"Cell benchmark mismatch in {run_dir} for {cell.get('task_id')}.")

    if source == "mceval":
        outcomes = _load_mceval_outcomes(run_dir, cells, model)
    else:
        outcomes = _load_swebench_outcomes(run_dir, manifest, cells, model)
    if len(outcomes) != expected_cell_count:
        raise ValueError(
            f"Expected {expected_cell_count} evaluated outcomes in {run_dir}; "
            f"found {len(outcomes)}."
        )
    outcome_keys = [cell_key(row) for row in outcomes]
    if len(set(outcome_keys)) != len(outcome_keys) or set(outcome_keys) != expected_keys:
        raise ValueError(f"Evaluation outcomes do not align one-to-one with cells in {run_dir}.")

    label_path = run_dir / "question_labels.jsonl"
    label_summary_path = run_dir / "question_label_summary.json"
    labels = read_jsonl(label_path)
    label_summary = read_json(label_summary_path)
    if label_summary.get("run_id") != run_dir.name:
        raise ValueError(f"Question label summary run ID mismatch in {run_dir}.")
    if label_summary.get("labeled_count") != len(labels):
        raise ValueError(f"Question label count mismatch in {run_dir}.")
    if label_summary.get("question_count") != len(labels):
        raise ValueError(f"Question label summary total mismatch in {run_dir}.")
    if label_summary.get("error_count") or label_summary.get("unclassifiable_count"):
        raise ValueError(f"Question label summary reports errors in {run_dir}.")
    if any(row.get("status") != "labeled" for row in labels):
        raise ValueError(f"Unlabeled/error question records remain in {label_path}.")
    label_keys = [question_key(row) for row in labels]
    if len(set(label_keys)) != len(label_keys):
        raise ValueError(f"Duplicate question label keys in {label_path}.")
    cell_map = {cell_key(cell): cell for cell in cells}
    expected_questions = {}
    for cell in cells:
        for question in cell.get("questions") or []:
            expected_questions[(*cell_key(cell), int(question.get("turn", -1)))] = question
    if set(label_keys) != set(expected_questions):
        missing = len(set(expected_questions) - set(label_keys))
        extra = len(set(label_keys) - set(expected_questions))
        raise ValueError(
            f"Question label rows do not match extracted question turns in {run_dir}: "
            f"missing={missing}, extra={extra}."
        )
    question_events = []
    for label in labels:
        key = question_key(label)
        question = expected_questions[key]
        if label.get("question") != question.get("text"):
            raise ValueError(f"Question text mismatch for label {label.get('label_id')}.")
        if label.get("label") not in QUESTION_LABELS:
            raise ValueError(f"Unknown question label in {label_path}: {label.get('label')!r}")
        if label.get("proxy_answer_assessment") not in PROXY_ASSESSMENTS:
            raise ValueError(
                f"Unknown proxy assessment in {label_path}: "
                f"{label.get('proxy_answer_assessment')!r}"
            )
        if (label["label"] == "useful") != bool(
            label.get("question_targets_missing_requirement")
        ):
            raise ValueError(f"Question label/target flag mismatch for {label.get('label_id')}.")
        if cell_key(label)[3] == "clear" and label["label"] != "unnecessary":
            raise ValueError(f"Clear-task question is not marked unnecessary in {label_path}.")
        if label.get("proxy_answer") is None and label["proxy_answer_assessment"] != "not_provided":
            raise ValueError(f"Missing proxy answer has an invalid assessment in {label_path}.")
        cell = cell_map[key[:5]]
        question_events.append(
            {
                **{name: cell.get(name) for name in ("task_id", "model", "condition", "variant")},
                "sample_index": int(cell["sample_index"]),
                "turn": int(question.get("turn", -1)),
                "label": label["label"],
                "proxy_answer_assessment": label["proxy_answer_assessment"],
                "proxy_answer_contains_missing_requirement": label.get(
                    "proxy_answer_contains_missing_requirement"
                ),
                "proxy_answer": label.get("proxy_answer"),
                "label_id": label.get("label_id"),
            }
        )

    inference_errors = int(summary.get("inference_errors", {}).get("count", 0))
    try:
        folder = run_dir.relative_to(ROOT).as_posix()
    except ValueError:
        folder = str(run_dir)
    validation = {
        "run_id": run_dir.name,
        "folder": folder,
        "model_family": family,
        "model": model,
        "git_commit": manifest.get("git_commit"),
        "benchmark": benchmark,
        "manifest_task_count": len(task_ids),
        "cell_count": len(cells),
        "outcome_count": len(outcomes),
        "question_turn_count": len(question_events),
        "label_count": len(labels),
        "inference_error_count": inference_errors,
        "evaluation_status": manifest.get("evaluation", {}).get("status"),
        "label_error_count": int(label_summary.get("error_count", 0)),
        "label_unclassifiable_count": int(label_summary.get("unclassifiable_count", 0)),
        "valid": True,
    }
    return StudyRun(
        run_dir,
        run_dir.name,
        model,
        family,
        benchmark,
        task_ids,
        cells,
        outcomes,
        question_events,
        validation,
    )


def _group_rows(rows: list[dict], keys: tuple[str, ...]) -> dict[tuple, list[dict]]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    return groups


def _metric_row(
    rows: list[dict],
    group: dict,
    numerator: Callable[[dict], float],
    denominator: Callable[[dict], float],
) -> dict:
    point = grouped_ratio(rows, numerator, denominator)
    return {
        **group,
        "numerator": sum(numerator(row) for row in rows),
        "denominator": sum(denominator(row) for row in rows),
        "estimate": point,
    }


#count questions and labels using the saved judge annotations
def calculate_question_metrics(runs: list[StudyRun]) -> tuple[list[dict], list[dict], list[dict]]:
    cells = [
        {
            **cell,
            "run_id": run.run_id,
            "model_family": run.model_family,
            "benchmark": run.benchmark,
        }
        for run in runs
        for cell in run.cells
        if cell.get("condition") == "B"
    ]
    events = [
        {
            **event,
            "run_id": run.run_id,
            "model_family": run.model_family,
            "benchmark": run.benchmark,
        }
        for run in runs
        for event in run.question_events
    ]
    cell_groups = _group_rows(cells, ("model_family", "model", "benchmark", "variant"))
    event_groups = _group_rows(events, ("model_family", "model", "benchmark", "variant"))
    rate_rows = []
    quality_rows = []
    for group_key, group_cells in sorted(cell_groups.items()):
        family, model, benchmark, variant = group_key
        group = {
            "model_family": family,
            "model": model,
            "benchmark": benchmark,
            "condition": "B",
            "variant": variant,
        }
        asked_keys = {
            cell_key(cell)
            for cell in group_cells
            if bool(cell.get("questions"))
        }
        event_rows = event_groups.get(group_key, [])
        rate_row = _metric_row(
            group_cells,
            {**group, "metric": "question_cell_rate"},
            lambda row: float(bool(row.get("questions"))),
            lambda _row: 1.0,
        )
        rate_row["cells_with_question"] = len(asked_keys)
        rate_row["question_turns"] = len(event_rows)
        rate_rows.append(rate_row)

        categories = set(QUESTION_LABELS)
        for category in sorted(categories):
            quality_rows.append(
                _metric_row(
                    event_rows,
                    {**group, "metric": "label_share_of_question_turns", "category": category},
                    lambda row, category=category: float(row.get("label") == category),
                    lambda _row: 1.0,
                )
            )
            category_cell_keys = {
                (*cell_key(event),)
                for event in event_rows
                if event.get("label") == category
            }
            quality_rows.append(
                _metric_row(
                    group_cells,
                    {
                        **group,
                        "metric": "cell_coverage_by_question_label",
                        "category": category,
                    },
                    lambda row, category_cell_keys=category_cell_keys: float(
                        cell_key(row) in category_cell_keys
                    ),
                    lambda _row: 1.0,
                )
            )

    proxy_groups = _group_rows(events, ("model_family", "model", "benchmark", "variant"))
    proxy_rows = []
    for group_key, group_cells in sorted(cell_groups.items()):
        family, model, benchmark, variant = group_key
        event_rows = proxy_groups.get(group_key, [])
        group = {
            "model_family": family,
            "model": model,
            "benchmark": benchmark,
            "condition": "B",
            "variant": variant,
        }
        assessable = [
            row
            for row in event_rows
            if row["proxy_answer_assessment"] in ASSESSABLE_PROXY
        ]
        for assessment in PROXY_ASSESSMENTS:
            event_estimate = _metric_row(
                event_rows,
                {
                    **group,
                    "metric": "proxy_assessment_share_of_all_question_turns",
                    "assessment": assessment,
                },
                lambda row, assessment=assessment: float(
                    row["proxy_answer_assessment"] == assessment
                ),
                lambda _row: 1.0,
            )
            event_estimate["auditable_answer_denominator"] = len(assessable)
            proxy_rows.append(event_estimate)
            proxy_rows.append(
                _metric_row(
                    assessable,
                    {
                        **group,
                        "metric": "proxy_assessment_share_of_auditable_answers",
                        "assessment": assessment,
                    },
                    lambda row, assessment=assessment: float(
                        row["proxy_answer_assessment"] == assessment
                    ),
                    lambda _row: 1.0,
                )
            )
        proxy_rows.append(
            _metric_row(
                assessable,
                {**group, "metric": "acceptable_proxy_response_rate", "assessment": "acceptable"},
                lambda row: float(row["proxy_answer_assessment"] in ACCEPTABLE_PROXY),
                lambda _row: 1.0,
            )
        )
    return rate_rows, quality_rows, proxy_rows


#compare paired task outcomes and test the condition effect
def calculate_outcome_rates(
    runs: list[StudyRun], permutations: int, seed: int
) -> tuple[list[dict], list[dict]]:
    outcomes = [
        {
            **row,
            "run_id": run.run_id,
            "model_family": run.model_family,
            "benchmark": run.benchmark,
        }
        for run in runs
        for row in run.outcomes
    ]
    groups = _group_rows(outcomes, ("model_family", "model", "benchmark", "condition", "variant"))
    rate_rows = []
    for key, rows in sorted(groups.items()):
        family, model, benchmark, condition, variant = key
        rate_rows.append(
            _metric_row(
                rows,
                {
                    "model_family": family,
                    "model": model,
                    "benchmark": benchmark,
                    "condition": condition,
                    "variant": variant,
                    "metric": "success_rate",
                    "success_definition": (
                        "PASS for McEval; resolved instance for official SWE-bench"
                    ),
                },
                lambda row: float(row["success"]),
                lambda _row: 1.0,
            )
        )

    paired_rows = []
    groups = _group_rows(outcomes, ("model_family", "model", "benchmark", "variant"))
    primary_tests = []
    for key, rows in sorted(groups.items()):
        family, model, benchmark, variant = key
        by_task_condition: dict[str, dict[str, dict[int, int]]] = defaultdict(
            lambda: {"A": {}, "B": {}}
        )
        for row in rows:
            by_task_condition[str(row["task_id"])][row["condition"]][
                int(row["sample_index"])
            ] = int(row["success"])
        task_differences = []
        task_wins = 0
        task_losses = 0
        task_ties = 0
        for task_id, by_condition in sorted(by_task_condition.items()):
            a_scores = by_condition["A"]
            b_scores = by_condition["B"]
            if set(a_scores) != set(b_scores) or len(a_scores) != 3:
                raise ValueError(
                    f"Unpaired or incomplete sample outcomes for {task_id}, {key}."
                )
            samples = sorted(a_scores)
            difference = sum(b_scores[s] - a_scores[s] for s in samples) / len(samples)
            task_differences.append(difference)
            task_wins += difference > 0
            task_losses += difference < 0
            task_ties += difference == 0
        mean_difference = sum(task_differences) / len(task_differences)
        p_value = sign_flip_test(
            task_differences,
            permutations,
            stable_seed(seed, repr((key, "condition_test"))),
        )
        result = {
            "model_family": family,
            "model": model,
            "benchmark": benchmark,
            "variant": variant,
            "metric": "B_minus_A_success_rate",
            "task_count": len(task_differences),
            "samples_per_task_condition": 3,
            "tasks_B_better": task_wins,
            "tasks_A_better": task_losses,
            "tasks_tied": task_ties,
            "A_rate": sum(
                row["success"] for row in rows if row["condition"] == "A"
            )
            / sum(row["condition"] == "A" for row in rows),
            "B_rate": sum(
                row["success"] for row in rows if row["condition"] == "B"
            )
            / sum(row["condition"] == "B" for row in rows),
            "difference_B_minus_A": mean_difference,
            "p_value": p_value,
            "p_method": "two-sided task-level paired sign-flip permutation",
        }
        paired_rows.append(result)
        primary_tests.append(result)
    holm_adjust(primary_tests)
    return rate_rows, paired_rows


def calculate_outcome_breakdown(runs: list[StudyRun]) -> list[dict]:
    outcomes = [
        {**row, "model_family": run.model_family, "benchmark": run.benchmark}
        for run in runs
        for row in run.outcomes
    ]
    groups = _group_rows(
        outcomes, ("model_family", "model", "benchmark", "condition", "variant")
    )
    breakdown = []
    for group_key, rows in sorted(groups.items()):
        family, model, benchmark, condition, variant = group_key
        details: Counter = Counter()
        for row in rows:
            outcome = str(row["outcome"])
            raw_detail = str(row.get("outcome_detail") or "")
            if outcome in {"ERROR", "FAIL"} and raw_detail:
                detail = raw_detail.split(":", maxsplit=1)[0].strip() or "unspecified_error"
            elif outcome == "TIMEOUT":
                detail = "timeout"
            elif outcome in {"INFRA_FAILURE", "AMBIGUOUS_FAILURE", "EMPTY_PATCH"}:
                detail = raw_detail or outcome.lower()
            else:
                detail = "none"
            details[(outcome, detail)] += 1
        for (outcome, detail), count in sorted(details.items()):
            breakdown.append(
                {
                    "model_family": family,
                    "model": model,
                    "benchmark": benchmark,
                    "condition": condition,
                    "variant": variant,
                    "outcome": outcome,
                    "detail_type": detail,
                    "count": count,
                    "denominator": len(rows),
                    "share": count / len(rows) if rows else None,
                }
            )
    return breakdown


def calculate_missing_requirement_retrieval(
    runs: list[StudyRun],
) -> list[dict]:
    output = []
    for run in runs:
        all_under = [
            event
            for event in run.question_events
            if event["condition"] == "B" and event["variant"] == "underspecified"
        ]
        useful_under = [event for event in all_under if event["label"] == "useful"]
        for subset_name, events in (
            ("all_underspecified_question_turns", all_under),
            ("useful_underspecified_question_turns", useful_under),
        ):
            answered = [
                event
                for event in events
                if event["proxy_answer_contains_missing_requirement"] is not None
            ]
            true_answers = sum(
                event["proxy_answer_contains_missing_requirement"] is True for event in events
            )
            base = {
                "model_family": run.model_family,
                "model": run.model,
                "benchmark": run.benchmark,
                "condition": "B",
                "subset": subset_name,
                "question_turns": len(events),
                "answers_with_retrieval_judgement": len(answered),
                "missing_proxy_answers": len(events) - len(answered),
                "retrieval_true_count": true_answers,
            }
            output.append(
                _metric_row(
                    events,
                    {
                        **base,
                        "metric": "retrieval_yield_per_question_turn",
                    },
                    lambda row: float(
                        row["proxy_answer_contains_missing_requirement"] is True
                    ),
                    lambda _row: 1.0,
                )
            )
            output.append(
                _metric_row(
                    answered,
                    {
                        **base,
                        "metric": "retrieval_rate_given_proxy_answer",
                    },
                    lambda row: float(
                        row["proxy_answer_contains_missing_requirement"] is True
                    ),
                    lambda _row: 1.0,
                )
            )
    return output


def _task_metric_values(
    rows: list[dict], value: Callable[[dict], float]
) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[str(row["task_id"])].append(value(row))
    return {task: sum(vals) / len(vals) for task, vals in grouped.items() if vals}


#compare the two model families on their shared tasks
def calculate_model_comparisons(
    runs: list[StudyRun], permutations: int, seed: int
) -> list[dict]:
    if len({run.model_family for run in runs}) != 2:
        return []
    model_families = sorted({run.model_family for run in runs})
    cells = [
        {
            **cell,
            "model_family": run.model_family,
            "benchmark": run.benchmark,
        }
        for run in runs
        for cell in run.cells
    ]
    outcomes = [
        {
            **row,
            "model_family": run.model_family,
            "benchmark": run.benchmark,
        }
        for run in runs
        for row in run.outcomes
    ]
    question_cells = []
    useful_cell_keys = {
        cell_key(event)
        for run in runs
        for event in run.question_events
        if event["label"] == "useful"
    }
    for cell in cells:
        if cell.get("condition") == "B":
            question_cells.append(
                {
                    **cell,
                    "asked": float(bool(cell.get("questions"))),
                    "useful": float(cell_key(cell) in useful_cell_keys),
                }
            )

    metric_specs = [
        ("success_rate", outcomes, lambda row: float(row["success"]), "outcome"),
        ("question_cell_rate", question_cells, lambda row: float(row["asked"]), "questions"),
        (
            "useful_question_cell_rate",
            question_cells,
            lambda row: float(row["useful"]),
            "questions",
        ),
    ]
    comparisons = []
    for metric, source_rows, value_fn, _ in metric_specs:
        grouping = (
            ("benchmark", "condition", "variant")
            if metric == "success_rate"
            else ("benchmark", "variant")
        )
        groups = _group_rows(source_rows, grouping)
        for group_key, group_rows in sorted(groups.items()):
            group_info = dict(zip(grouping, group_key, strict=True))
            by_model = {
                family: _task_metric_values(
                    [row for row in group_rows if row["model_family"] == family], value_fn
                )
                for family in model_families
            }
            common_tasks = sorted(
                set(by_model[model_families[0]]) & set(by_model[model_families[1]])
            )
            if len(common_tasks) < 2:
                continue
            differences = [
                by_model[model_families[0]][task] - by_model[model_families[1]][task]
                for task in common_tasks
            ]
            p_value = sign_flip_test(
                differences,
                permutations,
                stable_seed(seed, repr((metric, group_key, "model_test"))),
            )
            comparisons.append(
                {
                    **group_info,
                    "metric": metric,
                    "model_1": model_families[0],
                    "model_2": model_families[1],
                    "task_count": len(common_tasks),
                    "difference_model_1_minus_model_2": sum(differences) / len(differences),
                    "p_value": p_value,
                    "p_method": "two-sided task-level paired sign-flip permutation",
                }
            )
    holm_adjust(comparisons)
    return comparisons


#keep cross-benchmark differences descriptive because tasks differ
def calculate_benchmark_contrasts(
    runs: list[StudyRun],
    paired_effects: list[dict],
) -> list[dict]:
    rows = []
    cells = [
        {**cell, "model_family": run.model_family, "benchmark": run.benchmark}
        for run in runs
        for cell in run.cells
    ]
    outcomes = [
        {**outcome, "model_family": run.model_family, "benchmark": run.benchmark}
        for run in runs
        for outcome in run.outcomes
    ]
    questions = [
        {**event, "model_family": run.model_family, "benchmark": run.benchmark}
        for run in runs
        for event in run.question_events
    ]
    analysis_specs = [
        (
            "B_underspecified_question_cell_rate",
            cells,
            lambda row: row["condition"] == "B" and row["variant"] == "underspecified",
        ),
        (
            "B_clear_unnecessary_question_rate",
            cells,
            lambda row: row["condition"] == "B" and row["variant"] == "clear",
        ),
        (
            "underspecified_useful_question_share",
            questions,
            lambda row: row["condition"] == "B" and row["variant"] == "underspecified",
        ),
        (
            "B_underspecified_success_rate",
            outcomes,
            lambda row: row["condition"] == "B" and row["variant"] == "underspecified",
        ),
    ]
    for model_family in sorted({run.model_family for run in runs}):
        for metric_name, source, filter_fn in analysis_specs:
            grouped = {}
            for benchmark in BENCHMARK_DISPLAY.values():
                selected = [
                    row
                    for row in source
                    if row["model_family"] == model_family
                    and row["benchmark"] == benchmark
                    and filter_fn(row)
                ]
                if metric_name == "B_underspecified_success_rate":
                    grouped[benchmark] = _task_metric_values(
                        selected, lambda row: float(row["success"])
                    )
                elif metric_name == "underspecified_useful_question_share":
                    grouped[benchmark] = selected
                elif metric_name in {
                    "B_underspecified_question_cell_rate",
                    "B_clear_unnecessary_question_rate",
                }:
                    grouped[benchmark] = _task_metric_values(
                        selected, lambda row: float(bool(row.get("questions")))
                    )
                else:
                    grouped[benchmark] = _task_metric_values(
                        selected, lambda row: float(row["label"] == "useful")
                    )
            left_name, right_name = "McEval-Hard", "SWE-bench Verified"
            left = grouped.get(left_name, [])
            right = grouped.get(right_name, [])
            if not left or not right:
                continue
            if metric_name == "underspecified_useful_question_share":
                def question_rate(row: dict) -> float:
                    return float(row["label"] == "useful")

                def event_denominator(_row: dict) -> float:
                    return 1.0

                left_estimate = grouped_ratio(left, question_rate, event_denominator)
                right_estimate = grouped_ratio(right, question_rate, event_denominator)
            else:
                left_estimate = sum(left.values()) / len(left)
                right_estimate = sum(right.values()) / len(right)
            estimate = right_estimate - left_estimate
            rows.append(
                {
                    "model_family": model_family,
                    "metric": metric_name,
                    "benchmark_1": left_name,
                    "benchmark_1_estimate": left_estimate,
                    "benchmark_1_task_count": (
                        len({row["task_id"] for row in left})
                        if isinstance(left, list)
                        else len(left)
                    ),
                    "benchmark_2": right_name,
                    "benchmark_2_estimate": right_estimate,
                    "benchmark_2_task_count": (
                        len({row["task_id"] for row in right})
                        if isinstance(right, list)
                        else len(right)
                    ),
                    "difference_benchmark_2_minus_benchmark_1": estimate,
                    "interpretation": "Descriptive benchmark contrast; task sets differ.",
                }
            )

    effect_groups = _group_rows(paired_effects, ("model_family", "variant", "benchmark"))
    for model_family in sorted({run.model_family for run in runs}):
        for variant in ("clear", "underspecified"):
            mceval = effect_groups.get((model_family, variant, "McEval-Hard"), [])
            swe = effect_groups.get((model_family, variant, "SWE-bench Verified"), [])
            if not mceval or not swe:
                continue
            effect_mceval = float(mceval[0]["difference_B_minus_A"])
            effect_swe = float(swe[0]["difference_B_minus_A"])
            mceval_task = [
                row
                for run in runs
                if run.model_family == model_family and run.benchmark == "McEval-Hard"
                for row in run.outcomes
                if row["variant"] == variant
            ]
            swe_task = [
                row
                for run in runs
                if run.model_family == model_family and run.benchmark == "SWE-bench Verified"
                for row in run.outcomes
                if row["variant"] == variant
            ]
            def task_diffs(selected: list[dict]) -> list[float]:
                grouped = _group_rows(selected, ("task_id", "condition"))
                by_task: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"A": [], "B": []})
                for (task_id, condition), values in grouped.items():
                    by_task[task_id][condition] = [float(row["success"]) for row in values]
                return [
                    sum(values["B"]) / len(values["B"]) - sum(values["A"]) / len(values["A"])
                    for values in by_task.values()
                ]

            left_diffs = task_diffs(mceval_task)
            right_diffs = task_diffs(swe_task)
            rows.append(
                {
                    "model_family": model_family,
                    "metric": "B_minus_A_success_effect_interaction",
                    "variant": variant,
                    "benchmark_1": "McEval-Hard",
                    "benchmark_1_estimate": effect_mceval,
                    "benchmark_1_task_count": len(left_diffs),
                    "benchmark_2": "SWE-bench Verified",
                    "benchmark_2_estimate": effect_swe,
                    "benchmark_2_task_count": len(right_diffs),
                    "difference_benchmark_2_minus_benchmark_1": effect_swe - effect_mceval,
                    "interpretation": (
                        "Difference-in-differences; benchmark task sets are distinct."
                    ),
                }
            )
    return rows


#show outcome rates by question behavior without calling it causal
def calculate_question_outcome_association(
    runs: list[StudyRun],
) -> list[dict]:
    output = []
    for run in runs:
        label_by_cell: dict[tuple, set[str]] = defaultdict(set)
        for event in run.question_events:
            label_by_cell[cell_key(event)].add(event["label"])
        outcomes_by_cell = {cell_key(row): row for row in run.outcomes}
        for variant in ("clear", "underspecified"):
            selected_cells = [
                cell
                for cell in run.cells
                if cell.get("condition") == "B" and cell.get("variant") == variant
            ]
            behavior_rows = []
            for cell in selected_cells:
                categories = label_by_cell.get(cell_key(cell), set())
                if not categories:
                    behavior = "no_question"
                elif "useful" in categories:
                    behavior = "at_least_one_useful_question"
                elif "unnecessary" in categories:
                    behavior = "unnecessary_question_only"
                elif "relevant_not_needed" in categories:
                    behavior = "relevant_not_needed_only"
                else:
                    behavior = "generic_only"
                outcome = outcomes_by_cell[cell_key(cell)]
                behavior_rows.append(
                    {
                        "task_id": cell["task_id"],
                        "model_family": run.model_family,
                        "model": run.model,
                        "benchmark": run.benchmark,
                        "variant": variant,
                        "question_behavior": behavior,
                        "success": float(outcome["success"]),
                    }
                )
            groups = _group_rows(behavior_rows, ("question_behavior",))
            for (behavior,), rows in sorted(groups.items()):
                output.append(
                    _metric_row(
                        rows,
                        {
                            "model_family": run.model_family,
                            "model": run.model,
                            "benchmark": run.benchmark,
                            "condition": "B",
                            "variant": variant,
                            "question_behavior": behavior,
                            "metric": "success_rate_given_question_behavior",
                            "interpretation": (
                                "Observational association; not a causal effect."
                            ),
                        },
                        lambda row: float(row["success"]),
                        lambda _row: 1.0,
                    )
                )
    return output


#write stable csv output even when the process stops mid-run
def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    if not fieldnames:
        fieldnames = ["status"]
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as stream:
        temp_path = Path(stream.name)
        writer = csv.DictWriter(
            stream, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    temp_path.replace(path)


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        temp_path = Path(stream.name)
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    temp_path.replace(path)


def _format_rate(value: float | None) -> str:
    if value is None:
        return "NA"
    return f"{value:.1%}"


def _markdown_table(rows: list[dict], columns: list[tuple[str, str]]) -> str:
    header = "| " + " | ".join(label for _, label in columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    body = []
    for row in rows:
        cells = [str(row.get(key, "")) for key, _ in columns]
        body.append("| " + " | ".join(value.replace("|", "\\|") for value in cells) + " |")
    return "\n".join([header, divider, *body])


#turn the analysis rows into the markdown tables used in the report
def write_report(
    output_dir: Path, artifacts: dict[str, list[dict]], metadata: dict
) -> None:
    validation_table = [
        {
            "model": run["model_family"],
            "benchmark": run["benchmark"],
            "tasks": run["manifest_task_count"],
            "cells": run["cell_count"],
            "questions": run["question_turn_count"],
            "labels": run["label_count"],
            "inference errors": run["inference_error_count"],
        }
        for run in metadata["run_validation"]
    ]
    question_table = []
    for row in artifacts["question_rates"]:
        question_table.append(
            {
                "Model": row["model_family"],
                "Benchmark": row["benchmark"],
                "Variant": row["variant"],
                "Asked / cells": f"{row['cells_with_question']} / {int(row['denominator'])}",
                "Question-cell rate": _format_rate(row["estimate"]),
                "Turns": row["question_turns"],
            }
        )
    effect_table = []
    for row in artifacts["paired_condition_effects"]:
        effect_table.append(
            {
                "Model": row["model_family"],
                "Benchmark": row["benchmark"],
                "Variant": row["variant"],
                "A rate": f"{row['A_rate']:.1%}",
                "B rate": f"{row['B_rate']:.1%}",
                "B−A": _format_rate(row["difference_B_minus_A"]),
                "p": f"{row['p_value']:.4g}" if row.get("p_value") is not None else "NA",
                "p Holm": (
                    f"{row['holm_adjusted_p_value']:.4g}"
                    if row.get("holm_adjusted_p_value") is not None
                    else "NA"
                ),
            }
        )
    label_table = []
    for row in artifacts["question_quality"]:
        if row["metric"] == "label_share_of_question_turns":
            label_table.append(
                {
                    "Model": row["model_family"],
                    "Benchmark": row["benchmark"],
                    "Variant": row["variant"],
                    "Label": row["category"],
                    "Count": int(row["numerator"]),
                    "Question turns": int(row["denominator"]),
                    "Share": _format_rate(row["estimate"]),
                }
            )
    proxy_table = []
    for row in artifacts["proxy_quality"]:
        if row["metric"] == "proxy_assessment_share_of_all_question_turns":
            proxy_table.append(
                {
                    "Model": row["model_family"],
                    "Benchmark": row["benchmark"],
                    "Variant": row["variant"],
                    "Assessment": row["assessment"],
                    "Count / turns": f"{int(row['numerator'])} / {int(row['denominator'])}",
                    "Share": _format_rate(row["estimate"]),
                }
            )
    benchmark_table = [
        {
            "Model": row["model_family"],
            "Metric": row["metric"],
            "McEval": _format_rate(row["benchmark_1_estimate"]),
            "SWE-bench": _format_rate(row["benchmark_2_estimate"]),
            "SWE−McEval": _format_rate(row["difference_benchmark_2_minus_benchmark_1"]),
        }
        for row in artifacts["benchmark_contrasts"]
    ]
    model_table = [
        {
            "Metric": row["metric"],
            "Benchmark": row.get("benchmark", ""),
            "Condition": row.get("condition", "B"),
            "Variant": row["variant"],
            "Contrast": f"{row['model_1']} − {row['model_2']}",
            "Difference": _format_rate(row["difference_model_1_minus_model_2"]),
            "Holm p": (
                f"{row['holm_adjusted_p_value']:.4g}"
                if row.get("holm_adjusted_p_value") is not None
                else "NA"
            ),
        }
        for row in artifacts["model_comparisons"]
    ]
    retrieval_table = [
        {
            "Model": row["model_family"],
            "Benchmark": row["benchmark"],
            "Question subset": row["subset"],
            "Metric": row["metric"],
            "Retrieved / turns": f"{int(row['numerator'])} / {int(row['denominator'])}",
            "Rate": _format_rate(row["estimate"]),
        }
        for row in artifacts["proxy_missing_requirement_retrieval"]
    ]
    report = [
        "# Experimental Results",
        "",
        "## Run coverage",
        "",
        (
            "This table summarizes task, cell, question, and recorded inference-error counts "
            "for each run."
        ),
        "",
        _markdown_table(
            validation_table,
            [("model", "Model"), ("benchmark", "Benchmark"), ("tasks", "Tasks"),
             ("cells", "Cells"), ("questions", "Question turns"), ("labels", "Labels"),
             ("inference errors", "Recorded inference errors")],
        ),
        "",
        "## Clarification rates",
        "",
        (
            "This table reports the proportion of Condition B cells with at least one question, "
            "separately by task variant."
        ),
        "",
        _markdown_table(
            question_table,
            [("Model", "Model"), ("Benchmark", "Benchmark"), ("Variant", "Variant"),
             ("Asked / cells", "Cells with a question / total cells"),
             ("Question-cell rate", "Rate"),
             ("Turns", "Question turns")],
        ),
        "",
        "## Question labels",
        "",
        (
            "This table shows the judge-label distribution among question turns for clear and "
            "underspecified tasks."
        ),
        "",
        _markdown_table(
            label_table,
            [("Model", "Model"), ("Benchmark", "Benchmark"), ("Variant", "Variant"),
             ("Label", "Label"), ("Count", "Count"), ("Question turns", "Question turns"),
             ("Share", "Share")],
        ),
        "",
        "## Proxy-answer assessments",
        "",
        (
            "This table gives proxy-answer assessment counts and proportions using all question "
            "turns as the denominator."
        ),
        "",
        _markdown_table(
            proxy_table,
            [("Model", "Model"), ("Benchmark", "Benchmark"), ("Variant", "Variant"),
             ("Assessment", "Assessment"), ("Count / turns", "Count / turns"),
             ("Share", "Share")],
        ),
        "",
        "## Recovery of omitted requirements",
        "",
        (
            "This table measures recovery of the omitted requirement, both including and "
            "excluding absent proxy answers from the denominator."
        ),
        "",
        _markdown_table(
            retrieval_table,
            [("Model", "Model"), ("Benchmark", "Benchmark"),
             ("Question subset", "Question subset"), ("Metric", "Metric"),
             ("Retrieved / turns", "Retrieved / eligible turns"),
             ("Rate", "Rate")],
        ),
        "",
        "## Paired task outcomes",
        "",
        (
            "This table compares Conditions A and B on matched tasks and samples, reporting "
            "the B-minus-A success difference."
        ),
        "",
        _markdown_table(
            effect_table,
            [("Model", "Model"), ("Benchmark", "Benchmark"), ("Variant", "Variant"),
             ("A rate", "Condition A"), ("B rate", "Condition B"),
             ("B−A", "Difference"),
             ("p", "Permutation p-value"), ("p Holm", "Holm-adjusted p-value")],
        ),
        "",
        "## Cross-benchmark contrasts",
        "",
        (
            "This table contrasts benchmark-level estimates descriptively because the two "
            "benchmarks use different task sets."
        ),
        "",
        _markdown_table(
            benchmark_table,
            [("Model", "Model"), ("Metric", "Metric"), ("McEval", "McEval"),
             ("SWE-bench", "SWE-bench"),
             ("SWE−McEval", "Difference")],
        ),
        "",
        "## Model contrasts",
        "",
        (
            "This table reports paired model differences for success and clarification metrics "
            "on shared tasks."
        ),
        "",
        _markdown_table(
            model_table,
            [("Metric", "Metric"), ("Benchmark", "Benchmark"), ("Condition", "Condition"),
             ("Variant", "Variant"), ("Contrast", "Contrast"),
             ("Difference", "Difference"),
             ("Holm p", "Holm-adjusted p-value")],
        ),
        "",
    ]
    path = output_dir / "report_tables.md"
    path.write_text("\n".join(report), encoding="utf-8")


#validate every input before replacing the saved analysis outputs
def run_analysis(
    run_dirs: list[Path],
    output_dir: Path,
    expected_tasks: int = 50,
    permutation_replicates: int = 20_000,
    seed: int = 20_261_213,
) -> dict:
    if len(run_dirs) != 4:
        raise ValueError(f"Expected exactly four result run directories, received {len(run_dirs)}.")
    if permutation_replicates < 1_000:
        raise ValueError("Use at least 1,000 permutation replicates for report analysis.")
    runs = [load_run(path, expected_tasks) for path in run_dirs]
    identities = [(run.model_family, run.benchmark) for run in runs]
    if len(set(identities)) != 4:
        raise ValueError("Inputs must contain one run for each model × benchmark combination.")
    expected_combinations = {
        (model, benchmark)
        for model in MODEL_DISPLAY.values()
        for benchmark in BENCHMARK_DISPLAY.values()
    }
    if set(identities) != expected_combinations:
        raise ValueError(
            f"Expected model × benchmark combinations {sorted(expected_combinations)}, "
            f"found {sorted(set(identities))}."
        )

    output_dir = output_dir.expanduser().resolve()
    results_root = (ROOT / "results").resolve()
    if output_dir == results_root or results_root in output_dir.parents:
        raise ValueError("Analysis output must be outside results/ to keep raw runs separate.")
    if any(run.run_dir == output_dir or run.run_dir in output_dir.parents for run in runs):
        raise ValueError("Output directory must not be inside a raw results run directory.")
    output_dir.mkdir(parents=True, exist_ok=True)

    question_rates, question_quality, proxy_quality = calculate_question_metrics(runs)
    outcome_rates, paired_effects = calculate_outcome_rates(
        runs, permutation_replicates, seed
    )
    artifacts = {
        "question_rates": question_rates,
        "question_quality": question_quality,
        "proxy_quality": proxy_quality,
        "outcome_rates": outcome_rates,
        "outcome_breakdown": calculate_outcome_breakdown(runs),
        "proxy_missing_requirement_retrieval": calculate_missing_requirement_retrieval(runs),
        "paired_condition_effects": paired_effects,
        "question_outcome_association": calculate_question_outcome_association(runs),
        "model_comparisons": calculate_model_comparisons(
            runs, permutation_replicates, seed
        ),
        "benchmark_contrasts": calculate_benchmark_contrasts(
            runs, paired_effects
        ),
    }
    validation = {
        "schema_version": SCHEMA_VERSION,
        "all_runs_structurally_valid": all(run.validation["valid"] for run in runs),
        "inference_errors_retained_as_non_success_outcomes": True,
        "run_count": len(runs),
        "expected_tasks_per_run": expected_tasks,
        "expected_cells_per_run": expected_tasks * 2 * 2 * 3,
        "total_cells": sum(len(run.cells) for run in runs),
        "total_evaluated_outcomes": sum(len(run.outcomes) for run in runs),
        "total_question_turns": sum(len(run.question_events) for run in runs),
        "total_question_labels": sum(len(run.question_events) for run in runs),
        "runs": [run.validation for run in runs],
        "label_categories": list(QUESTION_LABELS),
        "proxy_assessment_categories": list(PROXY_ASSESSMENTS),
    }
    input_hashes = {}
    for run in runs:
        paths = {
            run.run_dir / "run.json",
            run.run_dir / "summary.json",
            run.run_dir / "cells.jsonl",
            run.run_dir / "question_labels.jsonl",
            run.run_dir / "question_label_summary.json",
        }
        if run.benchmark == "McEval-Hard":
            paths.add(run.run_dir / "results.jsonl")
        else:
            manifest = read_json(run.run_dir / "run.json")
            paths.update(
                run.run_dir / str(cell["official_report"])
                for cell in manifest.get("evaluation", {}).get("cells", [])
                if cell.get("official_report")
            )
        for path in sorted(paths):
            try:
                path_key = str(path.relative_to(ROOT))
            except ValueError:
                path_key = str(path)
            input_hashes[path_key] = file_sha256(path)
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "analysis_version": "study-analysis-v1.2",
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "random_seed": seed,
        "python_version": sys.version.split()[0],
        "permutation_replicates": permutation_replicates,
        "primary_test": "two-sided task-level paired sign-flip permutation",
        "primary_test_family": "eight A/B success contrasts; Holm adjustment",
        "runs": [run.run_id for run in runs],
        "input_file_sha256": input_hashes,
        "analysis_script_sha256": file_sha256(Path(__file__).resolve()),
        "run_validation": [run.validation for run in runs],
        "judge_label_validation": (
            "Annotations were produced by one automated judge; no independent human "
            "adjudication is included in this analysis."
        ),
        "definitions": {
            "asked_cell": "Condition B cell with at least one extracted clarification question.",
            "question_turn": (
                "One extracted turn; multiple turns in a cell count as multiple question events."
            ),
            "useful_question_share": (
                "Useful turns divided by all question turns in the underspecified B group."
            ),
            "useful_cell_coverage": (
                "Underspecified B cells with a useful question divided by all such B cells."
            ),
            "proxy_auditable_denominator": (
                "Answers assessed as something other than not_provided or context_unavailable."
            ),
            "acceptable_proxy_response": sorted(ACCEPTABLE_PROXY),
            "success": (
                "McEval PASS; SWE-bench officially resolved. All evaluated cells remain "
                "in the denominator."
            ),
            "paired_effect": (
                "Task-mean success in B minus A, preserving all three samples within each task."
            ),
            "p_value_interpretation": (
                "Sign-flip permutation over task-level paired differences; tasks are the "
                "independent clusters."
            ),
            "multiplicity": (
                "Holm step-down adjustment across eight model × benchmark × variant A/B tests."
            ),
        },
    }
    for name, rows in artifacts.items():
        _write_csv(output_dir / f"{name}.csv", rows)
    _write_json(output_dir / "data_validation.json", validation)
    _write_json(output_dir / "analysis_metadata.json", metadata)
    write_report(output_dir, artifacts, metadata)
    return {"output_dir": str(output_dir), **validation}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dirs",
        nargs="+",
        required=True,
        help="Exactly four results/<run-folder> paths: both models × both benchmarks.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("analysis/final"))
    parser.add_argument("--expected-tasks", type=int, default=50)
    parser.add_argument("--permutation-replicates", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20_261_213)
    args = parser.parse_args()
    run_dirs = [
        path if Path(path).is_absolute() else (ROOT / path).resolve() for path in args.run_dirs
    ]
    output_dir = (
        args.output_dir
        if args.output_dir.is_absolute()
        else (ROOT / args.output_dir).resolve()
    )
    try:
        result = run_analysis(
            run_dirs,
            output_dir,
            args.expected_tasks,
            args.permutation_replicates,
            args.seed,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(
        f"Validated {result['run_count']} runs: {result['total_cells']} cells, "
        f"{result['total_evaluated_outcomes']} outcomes, "
        f"{result['total_question_turns']} question turns."
    )
    print(f"Analysis outputs: {result['output_dir']}")


if __name__ == "__main__":
    main()
