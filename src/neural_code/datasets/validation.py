"""Validate all task pairs in data/curated/mceval_pairs.jsonl before inference runs.

Checks performed:
  1. underspecified_prompt has no raw test assertions; retained doctests are flagged for review.
  2. clear_prompt != underspecified_prompt (constraint was actually removed).
  3. Test suite contains both 'def check' and 'assert'.
  4. Required fields are present and non-empty.

Exit codes:
  0 — no critical issues found
  1 — one or more critical issues detected
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

from neural_code.datasets.fingerprints import (
    mceval_prompt_fingerprint,
    mceval_prompt_fingerprint_from_cells,
    mceval_prompt_fingerprint_from_file,
)
from neural_code.paths import ROOT

DATA_PATH = ROOT / "data/curated/mceval_pairs.jsonl"

console = Console()

REQUIRED_FIELDS = [
    "task_id",
    "clear_prompt",
    "underspecified_prompt",
    "deleted_text",
    "tests",
]


#catch test code that should not appear in the task prompt
def has_raw_assertions(text: str) -> bool:
    """Return True if text contains raw hidden-test assertions."""
    return any("assert candidate" in line.strip() for line in text.splitlines())


def has_doctest_examples(text: str) -> bool:
    """Return True if text contains doctest prompts that may need curator review."""
    return any(line.strip().startswith((">>>", "...")) for line in text.splitlines())


#collect problems without changing the saved task
def validate_task(task: dict, *, strict_prompt_checks: bool = False) -> list[tuple[str, str]]:
    """Return a list of (severity, description) issues for one task."""
    issues: list[tuple[str, str]] = []

    for field in REQUIRED_FIELDS:
        val = task.get(field)
        if not val or (isinstance(val, str) and not val.strip()):
            issues.append(("critical", f"Missing or empty field: {field}"))

    underspec = task.get("underspecified_prompt", "")
    if underspec and has_raw_assertions(underspec):
        issues.append(
            (
                "critical" if strict_prompt_checks else "warning",
                "underspecified_prompt includes unit-test assertions from the recorded inputs",
            )
        )
    elif underspec and has_doctest_examples(underspec):
        issues.append(
            (
                "critical" if strict_prompt_checks else "warning",
                "underspecified_prompt retains doctests; review that outputs do not "
                "reveal the deleted requirement",
            )
        )

    clear = task.get("clear_prompt", "")
    if clear and underspec and clear.strip() == underspec.strip():
        issues.append(("critical", "clear_prompt == underspecified_prompt (no change made)"))

    tests = task.get("tests", "")
    if tests:
        if "def check" not in tests:
            issues.append(("critical", "tests missing 'def check'"))
        if "assert" not in tests:
            issues.append(("critical", "tests missing 'assert'"))

    return issues


def _read_jsonl(path: Path) -> list[dict]:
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


#compare historical run records with the current prompt source
def validate_recorded_runs(source_fingerprint: str) -> list[tuple[str, str, str]]:
    """Check historical McEval cells against the current prompt source fingerprint."""
    issues = []
    results_root = ROOT / "results"
    if not results_root.is_dir():
        return issues

    for run_dir in sorted(path for path in results_root.iterdir() if path.is_dir()):
        manifest_path = run_dir / "run.json"
        cells_path = run_dir / "cells.jsonl"
        if not manifest_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            issues.append((run_dir.name, "critical", f"cannot read run manifest: {exc}"))
            continue
        if manifest.get("source_filter") != "mceval":
            continue
        if not cells_path.is_file():
            issues.append((run_dir.name, "warning", "incomplete run; prompt hash not checked"))
            continue
        try:
            cells = _read_jsonl(cells_path)
            recorded_cells_fingerprint = mceval_prompt_fingerprint_from_cells(cells)
        except (OSError, ValueError) as exc:
            issues.append((run_dir.name, "critical", f"cannot verify recorded prompts: {exc}"))
            continue

        recorded_config_fingerprint = manifest.get("config_sha256", {}).get(
            "mceval_prompt_set"
        )
        if recorded_cells_fingerprint != source_fingerprint:
            issues.append(
                (
                    run_dir.name,
                    "critical",
                    "saved McEval prompts differ from the current curated prompts",
                )
            )
        elif recorded_config_fingerprint != source_fingerprint:
            issues.append(
                (
                    run_dir.name,
                    "critical",
                    "manifest McEval prompt fingerprint is missing or does not match",
                )
            )
        else:
            issues.append(
                (
                    run_dir.name,
                    "info",
                    f"recorded McEval prompts match (sha256 {source_fingerprint})",
                )
            )
    return issues


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict-prompt-checks",
        action="store_true",
        help="Treat prompt-embedded tests and retained doctests as errors.",
    )
    args = parser.parse_args()
    if not DATA_PATH.exists():
        console.print(f"[bold red]ERROR:[/bold red] File not found: {DATA_PATH}")
        sys.exit(1)

    with open(DATA_PATH, encoding="utf-8") as f:
        tasks = [json.loads(line) for line in f if line.strip()]

    source_fingerprint = mceval_prompt_fingerprint(tasks)
    combined_fingerprint = mceval_prompt_fingerprint_from_file(
        ROOT / "data/combined_dataset.jsonl"
    )
    if combined_fingerprint != source_fingerprint:
        console.print(
            "[bold red]ERROR:[/bold red] Curated and combined McEval prompt fingerprints "
            "do not match. Rebuild the combined dataset before using it."
        )
        sys.exit(1)
    console.print(f"McEval prompt fingerprint: {source_fingerprint}")

    console.print(f"\n[bold]Validating {len(tasks)} McEval tasks from:[/bold] {DATA_PATH}\n")

    total_issues: list[dict] = []
    critical_count = 0
    info_count = 0

    for task in tasks:
        tid = task.get("task_id", "<unknown>")
        issues = validate_task(task, strict_prompt_checks=args.strict_prompt_checks)
        for severity, desc in issues:
            total_issues.append({"task_id": tid, "severity": severity, "issue": desc})
            if severity == "critical":
                critical_count += 1

    recorded_run_issues = validate_recorded_runs(source_fingerprint)
    for run_id, severity, desc in recorded_run_issues:
        total_issues.append({"task_id": run_id, "severity": severity, "issue": desc})
        critical_count += severity == "critical"
        info_count += severity == "info"

    if not total_issues:
        console.print("[bold green]✓ All tasks passed validation — no issues found.[/bold green]\n")
        sys.exit(0)

    table = Table(title="Validation Issues", show_header=True, header_style="bold red")
    table.add_column("Task ID", style="cyan", no_wrap=True)
    table.add_column("Severity", justify="center")
    table.add_column("Issue")

    for entry in total_issues:
        colour = {
            "critical": "red",
            "warning": "yellow",
            "info": "green",
        }[entry["severity"]]
        table.add_row(
            entry["task_id"],
            f"[{colour}]{entry['severity'].upper()}[/{colour}]",
            entry["issue"],
        )

    console.print(table)
    console.print(
        f"\n[bold]Summary:[/bold] {len(total_issues)} issue(s) across {len(tasks)} tasks "
        f"({critical_count} critical, {info_count} verified run fingerprints).\n"
    )

    if critical_count > 0:
        console.print(
            "[bold red]FAIL:[/bold red] Critical issues detected. "
            "Fix them before running inference.\n"
        )
        sys.exit(1)
    else:
        console.print(
            "[bold yellow]WARN:[/bold yellow] Non-critical issues detected. "
            "Review before running inference.\n"
        )
        sys.exit(0)


if __name__ == "__main__":
    main()
