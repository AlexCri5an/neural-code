"""Curate the manually reviewed SWE-bench Verified selection."""

import csv
import json
import os
import sys
import time

import openai
from dotenv import load_dotenv
from rich.console import Console

from neural_code.datasets.merge import merge_combined
from neural_code.paths import ROOT

load_dotenv(ROOT / ".env")
console = Console()

OPENROUTER_KEY = os.getenv("OPENROUTER_API_KEY", "")
if not OPENROUTER_KEY:
    console.print("[ERROR] OPENROUTER_API_KEY is not set in .env")
    sys.exit(1)

client = openai.OpenAI(
    api_key=OPENROUTER_KEY,
    base_url="https://openrouter.ai/api/v1",
    default_headers={
        "HTTP-Referer": "https://github.com/alexandru-crisan/neural-code",
        "X-Title": "neural-code-swebench-curator",
    },
)

SYSTEM_PROMPT = """You are an expert dataset curator for a software engineering benchmark study on LLM ambiguity and clarification questions in agentic coding (SWE-bench Verified).

Your task is to take a real GitHub issue description (problem_statement) and developer unit tests (FAIL_TO_PASS test names and test patch) and produce an 'underspecified' version of the issue description by removing ONE critical, testable specification.

RULES:
1. Examine the problem_statement and the test_patch / FAIL_TO_PASS tests carefully.
2. Identify a specific requirement, expected return/behavior, edge case handling, or parameter constraint described in the problem_statement that the test_patch explicitly asserts.
3. UNDERSPECIFIED_PROMPT:
   - Remove the sentence(s) or paragraph describing that specific requirement from the problem_statement.
   - Also remove any code snippet or expected output in the issue description that directly illustrates the deleted behavior (avoid leakage!).
   - Keep the general problem context, error traceback (unless it explicitly gives away the exact deleted detail), and other requirements intact.
4. DELETED_TEXT:
   - Include only verbatim span(s) deleted from problem_statement. Never copy a test assertion or infer a sentence from the test patch.
5. GROUND_TRUTH_ANSWER:
   - A concise answer supported by the deleted issue text and the regression test. If tests require behavior not stated in the issue, reject this issue as a pair instead of inventing an answer.
6. SELECTION_NOTES:
   - Explain which plausible choices differ on tests and why the visible prompt does not decide between them. Reject pairs where the fix is obvious, the issue is already unclear, or the deletion leaves no coherent task.
7. PAIR INTEGRITY:
   - Keep clear_prompt equal to the source issue.
   - Underspecified_prompt must be formed only by deleting source text; do not paraphrase, reorder, or add text.
   - Check the title, examples, traceback, links, and repository/test context for clues that reveal the deleted requirement.

OUTPUT FORMAT:
Return strictly a valid JSON object with keys:
"underspecified_prompt", "deleted_text", "ground_truth_answer", "selection_notes".
"""


CURATED_INSTANCE_IDS = (
    "django__django-10097",
    "django__django-10554",
    "django__django-11138",
    "django__django-11206",
    "django__django-10973",
    "django__django-11211",
    "django__django-11066",
    "django__django-11087",
    "django__django-11451",
    "django__django-11848",
    "django__django-12193",
    "astropy__astropy-14995",
    "sympy__sympy-11618",
    "sympy__sympy-12096",
    "sympy__sympy-13615",
    "sympy__sympy-12481",
    "sympy__sympy-15875",
    "sympy__sympy-16597",
    "sympy__sympy-13091",
    "sympy__sympy-17139",
    "sympy__sympy-13031",
    "sphinx-doc__sphinx-7440",
    "sphinx-doc__sphinx-7454",
    "sphinx-doc__sphinx-8056",
    "sphinx-doc__sphinx-8621",
    "sphinx-doc__sphinx-8721",
    "sphinx-doc__sphinx-10673",
    "matplotlib__matplotlib-13989",
    "matplotlib__matplotlib-20859",
    "matplotlib__matplotlib-24149",
    "matplotlib__matplotlib-20676",
    "matplotlib__matplotlib-20826",
    "matplotlib__matplotlib-22719",
    "scikit-learn__scikit-learn-10297",
    "scikit-learn__scikit-learn-12682",
    "scikit-learn__scikit-learn-10908",
    "scikit-learn__scikit-learn-11310",
    "scikit-learn__scikit-learn-12973",
    "astropy__astropy-12907",
    "astropy__astropy-13236",
    "astropy__astropy-14369",
    "astropy__astropy-14365",
    "pydata__xarray-2905",
    "pydata__xarray-3095",
    "pydata__xarray-3151",
    "pydata__xarray-3305",
    "pytest-dev__pytest-7571",
    "pytest-dev__pytest-5631",
    "pytest-dev__pytest-10356",
    "pytest-dev__pytest-5262",
)

EXPECTED_REPO_COUNTS = {
    "django/django": 11,
    "sympy/sympy": 9,
    "sphinx-doc/sphinx": 6,
    "matplotlib/matplotlib": 6,
    "scikit-learn/scikit-learn": 5,
    "astropy/astropy": 5,
    "pydata/xarray": 4,
    "pytest-dev/pytest": 4,
}


#preserve the reviewed task list in its saved order
def select_curated_issues(pool: list[dict]) -> list[dict]:
    """Return the manually reviewed SWE-bench selection in stable order."""
    by_instance_id = {record["instance_id"]: record for record in pool}
    missing = [instance_id for instance_id in CURATED_INSTANCE_IDS if instance_id not in by_instance_id]
    if missing:
        raise ValueError(f"Curated SWE-bench instances missing from raw pool: {missing}")

    selected = [by_instance_id[instance_id] for instance_id in CURATED_INSTANCE_IDS]
    actual_counts: dict[str, int] = {}
    for issue in selected:
        actual_counts[issue["repo"]] = actual_counts.get(issue["repo"], 0) + 1
    if actual_counts != EXPECTED_REPO_COUNTS:
        raise ValueError(
            f"Curated SWE-bench repository counts changed: {actual_counts}"
        )
    return selected


#build the curated prompts from the pinned task selection
def main():
    console.print("[INFO] Starting curation of SWE-bench Verified tasks...")

    with open(ROOT / "data/raw/swebench_verified_pool.jsonl") as f:
        pool = [json.loads(line) for line in f if line.strip()]

    selected = select_curated_issues(pool)
    console.print(
        f"[INFO] Selected {len(selected)} manually reviewed issues across 8 repositories."
    )

    out_jsonl = ROOT / "data/curated/swebench_pairs.jsonl"
    out_csv = ROOT / "data/curated/swebench_pairs.csv"
    out_log_csv = ROOT / "data/curated/swebench_selection_log.csv"

    existing_ids = set()
    if out_jsonl.exists():
        with open(out_jsonl) as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    existing_ids.add(item.get("instance_id") or item.get("task_id"))
        console.print(f"[INFO] Found {len(existing_ids)} existing curated tasks. Resuming...")

    curated_items = []
    if out_jsonl.exists():
        with open(out_jsonl) as f:
            for line in f:
                if line.strip():
                    curated_items.append(json.loads(line))

    selected_ids = {issue["instance_id"] for issue in selected}
    curated_ids = [item.get("instance_id") for item in curated_items]
    if len(curated_ids) != len(set(curated_ids)):
        raise ValueError("Duplicate instance IDs in the curated SWE-bench dataset.")
    unexpected_ids = sorted(set(curated_ids) - selected_ids)
    if unexpected_ids:
        raise ValueError(f"Curated SWE-bench dataset contains unselected IDs: {unexpected_ids}")
    source_by_id = {issue["instance_id"]: issue for issue in selected}
    mismatched_prompts = [
        item["instance_id"]
        for item in curated_items
        if item["clear_prompt"] != source_by_id[item["instance_id"]]["problem_statement"]
    ]
    if mismatched_prompts:
        raise ValueError(
            "Curated clear prompts differ from their raw SWE-bench issues: "
            f"{mismatched_prompts}"
        )

    for idx, issue in enumerate(selected, 1):
        instance_id = issue["instance_id"]
        repo = issue["repo"]
        task_id = "swebench_" + instance_id.replace("__", "_").replace("-", "_")

        if instance_id in existing_ids or task_id in existing_ids:
            console.print(f"[{idx}/{len(selected)}] Skipping already curated: {instance_id}")
            continue

        problem_statement = issue["problem_statement"]
        fail_tests = issue.get("FAIL_TO_PASS", [])
        test_patch = issue.get("test_patch", "")

        console.print(f"[{idx}/{len(selected)}] Curating {instance_id} ({repo})...")

        user_content = (
            f"REPOSITORY: {repo}\n"
            f"INSTANCE ID: {instance_id}\n\n"
            f"FAIL_TO_PASS TESTS:\n{fail_tests}\n\n"
            f"TEST PATCH:\n{test_patch[:3000]}\n\n"
            f"PROBLEM STATEMENT:\n{problem_statement}"
        )

        data = None
        for attempt in range(3):
            try:
                response = client.chat.completions.create(
                    model="openai/gpt-4.1",
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_content},
                    ],
                    temperature=0.2,
                    response_format={"type": "json_object"},
                    max_tokens=3000,
                )
                raw_json = response.choices[0].message.content
                data = json.loads(raw_json)
                break
            except Exception as e:
                console.print(f"  Retry {attempt + 1}: {e}")
                time.sleep(2)
        else:
            console.print(f"[ERROR] Failed to curate {instance_id}")
            continue

        underspec_prompt = data.get("underspecified_prompt", problem_statement)
        deleted_text = data.get("deleted_text", "")
        gt_answer = data.get("ground_truth_answer", deleted_text)
        selection_notes = data.get("selection_notes", "")

        record = {
            "task_id": task_id,
            "task_level": "agentic",
            "source_benchmark": "SWE-bench Verified",
            "language": "python",
            "clear_prompt": problem_statement,
            "underspecified_prompt": underspec_prompt,
            "deleted_text": deleted_text,
            "ground_truth_answer": gt_answer,
            "test_suite_path": None,
            "selection_notes": selection_notes,
            "curator": "LLM (openai/gpt-4.1 via OpenRouter)",
            "instance_id": instance_id,
            "repo": repo,
            "base_commit": issue.get("base_commit"),
            "FAIL_TO_PASS": fail_tests,
            "PASS_TO_PASS": issue.get("PASS_TO_PASS", []),
        }

        with open(out_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        curated_items.append(record)
        time.sleep(0.3)

    if not curated_items:
        raise RuntimeError("No SWE-bench tasks were curated; refusing to write empty outputs.")

    swe_keys = list(curated_items[0].keys())
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=swe_keys)
        writer.writeheader()
        writer.writerows(curated_items)

    with open(out_log_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "index",
                "task_id",
                "repo",
                "instance_id",
                "selection_notes",
                "deleted_text",
                "ground_truth_answer",
                "curator",
            ]
        )
        for i, item in enumerate(curated_items, 1):
            writer.writerow(
                [
                    i,
                    item["task_id"],
                    item["repo"],
                    item["instance_id"],
                    item["selection_notes"],
                    item["deleted_text"],
                    item["ground_truth_answer"],
                    item["curator"],
                ]
            )

    merge_combined()

    console.print(f"[INFO] SWE-bench curation completed: {len(curated_items)} tasks saved.")


if __name__ == "__main__":
    main()
