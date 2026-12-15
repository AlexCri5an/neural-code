import pytest

from neural_code.datasets.fingerprints import (
    mceval_prompt_fingerprint,
    mceval_prompt_fingerprint_from_cells,
)


def _record(task_id: str, clear: str, underspecified: str) -> dict:
    return {
        "task_id": task_id,
        "source_benchmark": "McEval-Hard",
        "clear_prompt": clear,
        "underspecified_prompt": underspecified,
    }


def test_mceval_fingerprint_ignores_row_order_and_other_benchmarks():
    first = _record("task-a", "clear a", "underspecified a")
    second = _record("task-b", "clear b", "underspecified b")
    unrelated = {"task_id": "swe-task", "source_benchmark": "SWE-bench Verified"}

    assert mceval_prompt_fingerprint([first, second, unrelated]) == (
        mceval_prompt_fingerprint([unrelated, second, first])
    )


def test_run_cell_fingerprint_matches_curated_prompt_fingerprint():
    record = _record("task-a", "clear a", "underspecified a")
    cells = [
        {
            "task_id": record["task_id"],
            "source_benchmark": "McEval-Hard",
            "condition": "A",
            "variant": "clear",
            "sample_index": 0,
            "prompt": record["clear_prompt"],
        },
        {
            "task_id": record["task_id"],
            "source_benchmark": "McEval-Hard",
            "condition": "B",
            "variant": "underspecified",
            "sample_index": 0,
            "prompt": record["underspecified_prompt"],
        },
    ]

    assert mceval_prompt_fingerprint_from_cells(cells) == mceval_prompt_fingerprint([record])


def test_run_cell_fingerprint_rejects_inconsistent_prompt_replays():
    cells = [
        {
            "task_id": "task-a",
            "source_benchmark": "McEval-Hard",
            "variant": "clear",
            "prompt": "one version",
        },
        {
            "task_id": "task-a",
            "source_benchmark": "McEval-Hard",
            "variant": "clear",
            "prompt": "different version",
        },
    ]

    with pytest.raises(ValueError, match="Inconsistent clear prompts"):
        mceval_prompt_fingerprint_from_cells(cells)
