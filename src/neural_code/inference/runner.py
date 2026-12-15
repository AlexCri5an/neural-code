"""Run inference experiments on McEval-Hard and SWE-bench Verified tasks."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

import openai
import yaml
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from neural_code.datasets.fingerprints import mceval_prompt_fingerprint_from_file
from neural_code.paths import ROOT
from neural_code.pipeline.conversation_runner import ConversationRunner
from neural_code.pipeline.prompter import Prompter
from neural_code.pipeline.user_proxy import UserProxy
from neural_code.swebench.official_batch import official_runtime_settings
from neural_code.utils.config import ExperimentConfig, TaskPair
from neural_code.utils.logger import PipelineLogger
from neural_code.utils.rate_limiter import RateLimitedClient

load_dotenv(ROOT / ".env")
console = Console()


#load only tasks from the requested benchmark and split
def load_tasks(
    source: str | None, n: int | None, task_id: str | None, random_pick: bool = False
) -> list[dict]:
    path = ROOT / "data/combined_dataset.jsonl"
    with open(path, encoding="utf-8") as f:
        all_items = [json.loads(line) for line in f if line.strip()]

    if task_id:
        target_ids = {t.strip() for t in task_id.split(",") if t.strip()}
        items = [
            x
            for x in all_items
            if x.get("task_id") in target_ids or x.get("instance_id") in target_ids
        ]
        if not items:
            console.print(f"[ERROR] None of tasks '{task_id}' found in combined_dataset.jsonl")
            sys.exit(1)
        return items

    if source == "mceval":
        items = [x for x in all_items if x["source_benchmark"] == "McEval-Hard"]
    elif source == "swebench":
        items = [x for x in all_items if x["source_benchmark"] == "SWE-bench Verified"]
    else:
        items = all_items

    if random_pick:
        random.shuffle(items)
    return items[:n] if n else items


def make_task_pair(record: dict) -> TaskPair:
    return TaskPair(**{k: v for k, v in record.items() if k in TaskPair.model_fields})


#record file contents rather than relying on file names
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


CellKey = tuple[str, str, str, str, int]
CODE_PHASES = {"direct_code", "final_code", "forced_code"}


#keep completed attempts so an interrupted run can resume
def completed_cells(entries: list) -> dict[CellKey, list]:
    """Return cells with a terminal model result that can safely be kept on resume."""
    candidates: dict[CellKey, list] = {}
    for entry in entries:
        key = (
            entry.task_id,
            entry.model,
            entry.condition,
            entry.variant,
            entry.sample_index,
        )
        candidates.setdefault(key, []).append(entry)

    grouped: dict[CellKey, list] = {}
    for key, records in candidates.items():
        attempts: dict[str, list] = {}
        for entry in records:
            attempts.setdefault(entry.attempt_id or "legacy", []).append(entry)
        successful_attempts = [
            attempt
            for attempt in attempts.values()
            if any(
                entry.phase in CODE_PHASES
                and (
                    entry.final_code is not None
                    or entry.prediction_patch is not None
                    or (
                        entry.task_level == "agentic"
                        and entry.parsed_output.type == "empty"
                        and not entry.error
                    )
                )
                for entry in attempt
            )
        ]
        if successful_attempts:
            grouped[key] = max(
                successful_attempts,
                key=lambda attempt: max(entry.timestamp for entry in attempt),
            )
        else:
            errored_attempts = [
                attempt
                for attempt in attempts.values()
                if any(entry.error for entry in attempt)
            ]
            if errored_attempts:
                grouped[key] = max(
                    errored_attempts,
                    key=lambda attempt: max(entry.timestamp for entry in attempt),
                )
    return grouped


#ignore worker count so the same run can resume with new parallelism
def resume_fingerprint(manifest: dict) -> str:
    """Hash the experiment definition while allowing worker and sample expansion on resume."""
    fields = (
        "model",
        "model_api_base",
        "model_api_key_env",
        "model_settings",
        "proxy_model",
        "proxy_api_base",
        "proxy_api_key_env",
        "source_filter",
        "task_ids",
        "instance_ids",
        "swebench_tasks",
        "agent_runtime",
        "conditions",
        "variants",
        "config_sha256",
        "source_sha256",
    )
    payload = {key: manifest.get(key) for key in fields}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


#check local task files before asking a model to solve them
def validate_swebench_definitions(
    tasks: list[dict],
) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """Check curated task metadata against the official local task definitions."""
    images: dict[str, str] = {}
    definition_hashes: dict[str, dict[str, str]] = {}
    for task in tasks:
        if task.get("source_benchmark") != "SWE-bench Verified":
            continue
        instance_id = task.get("instance_id")
        task_dir = ROOT / "vendor" / "swe-bench-tasks" / "tasks" / str(instance_id)
        task_yaml = task_dir / "task.yaml"
        dockerfile = task_dir / "Dockerfile"
        if not task_yaml.is_file() or not dockerfile.is_file():
            raise ValueError(
                f"Official task definition missing for {instance_id}: {task_dir}. "
                "Restore vendor/swe-bench-tasks before SWE-bench inference."
            )
        definition = yaml.safe_load(task_yaml.read_text(encoding="utf-8"))
        for field in ("repo", "base_commit"):
            if definition.get(field) != task.get(field):
                raise ValueError(
                    f"SWE-bench {field} mismatch for {instance_id}: "
                    f"curated data={task.get(field)!r}, official task definition="
                    f"{definition.get(field)!r}."
                )
        if not definition.get("image"):
            raise ValueError(f"Official task definition has no Docker image for {instance_id}")
        images[instance_id] = definition["image"]
        definition_hashes[instance_id] = {
            "task_yaml": sha256_file(task_yaml),
            "Dockerfile": sha256_file(dockerfile),
        }
    return images, definition_hashes


#run the cells for one task and keep failures attached to that task
def run_task(
    record: dict,
    logger: PipelineLogger,
    runner: ConversationRunner,
    model_name: str,
    n_samples: int,
    condition_ids: tuple[str, ...],
    variants: tuple[str, ...] = ("clear", "underspecified"),
    finished_cells: dict[CellKey, list] | None = None,
) -> tuple[dict, str]:
    task = make_task_pair(record)

    row: dict = {
        "task_id": task.task_id,
        "source": record["source_benchmark"],
        "language": record.get("language", ""),
    }

    cond_summaries = []
    for cond in condition_ids:
        for var in variants:
            summary_key = f"{cond}_{var}"
            question = None
            max_turns = 0
            code_cells = 0
            cell_errors = 0

            for sample_index in range(n_samples):
                cell_key = (task.task_id, model_name, cond, var, sample_index)
                previous_attempt = (finished_cells or {}).get(cell_key)
                if previous_attempt:
                    terminal = max(
                        previous_attempt,
                        key=lambda entry: (entry.turn_index, entry.timestamp),
                    )
                    if terminal.final_code or terminal.prediction_patch:
                        code_cells += 1
                    max_turns = max(
                        max_turns,
                        max((entry.turn_index for entry in previous_attempt), default=0),
                    )
                    if cond == "B" and question is None:
                        first_question = next(
                            (
                                entry.parsed_output.question_text
                                for entry in sorted(
                                    previous_attempt,
                                    key=lambda entry: (entry.turn_index, entry.timestamp),
                                )
                                if entry.phase == "clarification_question"
                                and entry.parsed_output.question_text
                            ),
                            None,
                        )
                        question = first_question
                    continue

                res = runner.run(
                    task=task,
                    condition=cond,
                    variant=var,
                    model_name=model_name,
                    sample_index=sample_index,
                )
                max_turns = max(max_turns, res.n_turns)
                if res.final_code:
                    code_cells += 1
                if res.error:
                    cell_errors += 1
                if cond == "B" and question is None and res.history:
                    q = res.history[0].get("question")
                    if q:
                        question = q

            row[f"{summary_key}_turns"] = max_turns
            row[f"{summary_key}_question"] = question
            row[f"{summary_key}_errors"] = cell_errors
            cond_summaries.append(
                f"{cond}|{var[:5]}: code={code_cells}/{n_samples} "
                f"errors={cell_errors} [turns={max_turns}]"
            )

    return row, " | ".join(cond_summaries)


#load settings, validate inputs, then run and record the experiment
def main() -> None:
    parser = argparse.ArgumentParser(description="Run neural-code inference experiment.")
    parser.add_argument(
        "--source", choices=["mceval", "swebench"], required=True, help="Benchmark source filter."
    )
    parser.add_argument("--n", type=int, default=None, help="Maximum number of tasks to evaluate.")
    parser.add_argument(
        "--samples", type=int, default=None, help="Override the configured samples per prompt."
    )
    parser.add_argument("--task", default=None, help="Specific task ID or instance ID.")
    parser.add_argument(
        "--model", default=None, help="Model name override (must exist in configs/experiment.yaml)."
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Unique run name (default: source, model, and UTC timestamp).",
    )
    parser.add_argument(
        "--random", action="store_true", help="Randomly sample tasks instead of taking the first N."
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="Maximum tasks to run concurrently during inference."
    )
    parser.add_argument(
        "--condition",
        choices=["A", "B"],
        default=None,
        help="Optional condition filter (A or B).",
    )
    parser.add_argument(
        "--variant",
        choices=["clear", "underspecified"],
        default=None,
        help="Optional prompt variant filter (clear or underspecified).",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    config = ExperimentConfig.from_yaml(ROOT / "configs/experiment.yaml")
    prompter = Prompter.from_yaml(
        ROOT / "configs/prompts.yaml",
        max_clarification_turns=config.sampling.max_clarification_turns,
    )
    configured_models = {model.name: model for model in config.models}
    condition_ids = tuple(condition.id for condition in config.conditions)
    if condition_ids != ("A", "B"):
        parser.error("configs/experiment.yaml must define conditions A then B")
    selected_conditions = (args.condition,) if args.condition else condition_ids
    selected_variants = (args.variant,) if args.variant else ("clear", "underspecified")
    n_samples = args.samples if args.samples is not None else config.sampling.n_samples
    if n_samples < 1:
        parser.error("--samples must be at least 1")

    model_name = args.model if args.model else config.models[0].name
    model_config = configured_models.get(model_name)
    if model_config is None:
        parser.error(f"Model {model_name!r} is not listed in configs/experiment.yaml")

    model_api_key = os.getenv(model_config.api_key_env, "")
    if not model_api_key:
        console.print(
            f"[ERROR] {model_config.api_key_env} not configured in .env "
            f"(required by model {model_name})"
        )
        sys.exit(1)

    proxy_api_key = ""
    if config.sampling.proxy_model:
        proxy_api_key = os.getenv(config.sampling.proxy_api_key_env, "")
        if not proxy_api_key:
            console.print(
                f"[ERROR] {config.sampling.proxy_api_key_env} not configured in .env "
                f"(required by proxy model {config.sampling.proxy_model})"
            )
            sys.exit(1)

    with open(ROOT / "configs/prompts.yaml") as f:
        prompt_templates = yaml.safe_load(f)
    proxy_tpl = prompt_templates["user_proxy"]["system"]

    tasks = load_tasks(args.source, args.n, args.task, args.random)
    try:
        task_images, task_definition_hashes = validate_swebench_definitions(tasks)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))

    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    model_slug = model_name.split("/")[-1].replace(".", "-")
    run_id = args.run_id or f"{args.source}-{model_slug}-{ts}"
    if not run_id or any(character in run_id for character in ("/", "\\", "..")):
        parser.error("--run-id must be a simple directory name")
    run_dir = ROOT / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_handle = open(run_dir / ".inference.lock", "a+", encoding="utf-8")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error(f"Inference for RUN_ID={run_id} is already active in another process.")
    log_path = run_dir / "inference.jsonl"
    manifest_path = run_dir / "run.json"
    run_dir_nonempty = any(path.name != ".inference.lock" for path in run_dir.iterdir())
    existing_manifest = None
    if run_dir_nonempty:
        if not manifest_path.is_file():
            parser.error(
                f"Run directory {run_dir} contains files but lacks a resumable manifest. "
                "Choose a new RUN_ID."
            )
        try:
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            parser.error(f"Cannot read existing run manifest {manifest_path}: {exc}")
    logger = PipelineLogger(log_path)

    try:
        git_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        git_commit = None
    manifest = {
        "schema_version": 2,
        "run_id": run_id,
        "status": "running",
        "started_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "git_commit": git_commit,
        "model": model_name,
        "model_api_base": model_config.api_base,
        "model_api_key_env": model_config.api_key_env,
        "model_settings": model_config.model_dump(exclude={"api_key_env"}),
        "proxy_model": config.sampling.proxy_model,
        "proxy_api_base": config.sampling.proxy_api_base,
        "proxy_api_key_env": config.sampling.proxy_api_key_env,
        "source_filter": args.source,
        "task_ids": [task.get("task_id") for task in tasks],
        "instance_ids": [task.get("instance_id") for task in tasks if task.get("instance_id")],
        "swebench_tasks": [
            {
                "instance_id": task.get("instance_id"),
                "repo": task.get("repo"),
                "base_commit": task.get("base_commit"),
            }
            for task in tasks
            if task.get("source_benchmark") == "SWE-bench Verified"
        ],
        "agent_runtime": (
            {
                **official_runtime_settings(),
                "task_images": task_images,
                "task_definition_sha256": task_definition_hashes,
            }
            if args.source == "swebench"
            else None
        ),
        "samples_per_prompt": n_samples,
        "inference_workers": args.workers,
        "conditions": [
            condition.model_dump()
            for condition in config.conditions
            if condition.id in selected_conditions
        ],
        "variants": list(selected_variants),
        "config_sha256": {
            "experiment.yaml": sha256_file(ROOT / "configs/experiment.yaml"),
            "prompts.yaml": sha256_file(ROOT / "configs/prompts.yaml"),
            "combined_dataset.jsonl": sha256_file(ROOT / "data/combined_dataset.jsonl"),
            "mceval_prompt_set": mceval_prompt_fingerprint_from_file(
                ROOT / "data/combined_dataset.jsonl"
            ),
        },
        "source_sha256": {
            path: sha256_file(ROOT / path)
            for path in (
                "src/neural_code/swebench/official_batch.py",
                "src/neural_code/swebench/official_model.py",
                "src/neural_code/inference/runner.py",
                "src/neural_code/pipeline/conversation_runner.py",
                "src/neural_code/pipeline/prompter.py",
                "src/neural_code/pipeline/user_proxy.py",
                "src/neural_code/utils/config.py",
                "src/neural_code/utils/logger.py",
                "src/neural_code/utils/rate_limiter.py",
                "src/neural_code/analysis/summary.py",
                "src/neural_code/pipeline/response_parser.py",
                "src/neural_code/reporting/extract.py",
                "src/neural_code/evaluation/swebench_executor.py",
            )
        },
        "run_directory": str(run_dir.resolve()),
        "inference_file": "inference.jsonl",
    }
    manifest["resume_fingerprint"] = resume_fingerprint(manifest)
    if existing_manifest is not None:
        if existing_manifest.get("resume_fingerprint") != manifest["resume_fingerprint"]:
            parser.error(
                f"RUN_ID={run_id} belongs to a different experiment definition "
                "(model, task list, prompts, config, or code changed). "
                "Use the original settings or choose a new RUN_ID."
            )
        prev_samples = existing_manifest.get("samples_per_prompt")
        if prev_samples is not None and n_samples < prev_samples:
            parser.error(
                f"RUN_ID={run_id} already has samples_per_prompt={prev_samples}; "
                f"cannot resume with smaller --samples={n_samples}."
            )
        manifest["started_at"] = existing_manifest.get("started_at", manifest["started_at"])
        resume_attempt = {
            "started_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "inference_workers": args.workers,
        }
        if existing_manifest.get("model_api_base") != manifest["model_api_base"]:
            resume_attempt["model_api_base_change"] = {
                "from": existing_manifest["model_api_base"],
                "to": manifest["model_api_base"],
            }
        if (
            existing_manifest.get("config_sha256", {}).get("experiment.yaml")
            != manifest["config_sha256"]["experiment.yaml"]
        ):
            resume_attempt["experiment_config_sha256_change"] = {
                "from": existing_manifest.get("config_sha256", {}).get("experiment.yaml"),
                "to": manifest["config_sha256"]["experiment.yaml"],
            }
        previous_source_hashes = existing_manifest.get("source_sha256", {})
        current_source_hashes = manifest["source_sha256"]
        runner_path = "src/neural_code/inference/runner.py"
        if previous_source_hashes.get(runner_path) != current_source_hashes.get(runner_path):
            resume_attempt["resume_code_sha256_change"] = {
                "from": previous_source_hashes.get(runner_path),
                "to": current_source_hashes.get(runner_path),
            }
        manifest["resume_attempts"] = existing_manifest.get("resume_attempts", []) + [
            resume_attempt
        ]
        for key in ("finished_at", "failure", "extraction", "evaluation"):
            manifest.pop(key, None)
    else:
        manifest["resume_attempts"] = []

    old_entries = logger.load_all() if existing_manifest is not None else []
    finished_cells = completed_cells(old_entries)
    pending_cells = (
        len(tasks) * len(selected_conditions) * len(selected_variants) * n_samples
        - len(finished_cells)
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    mc_count = sum(1 for t in tasks if t["source_benchmark"] == "McEval-Hard")
    swe_count = sum(1 for t in tasks if t["source_benchmark"] == "SWE-bench Verified")

    console.print(f"[INFO] Initializing experiment: model={model_name}")
    console.print(f"[INFO] Proxy model: {config.sampling.proxy_model} (separate from tested model)")
    console.print(f"[INFO] Model API: {model_config.api_base} ({model_config.api_key_env})")
    if config.sampling.proxy_model:
        console.print(
            f"[INFO] Proxy API: {config.sampling.proxy_api_base} "
            f"({config.sampling.proxy_api_key_env})"
        )
    console.print(
        f"[INFO] Loaded {len(tasks)} tasks (McEval-Hard: {mc_count}, SWE-bench: {swe_count})"
    )
    console.print(
        f"[INFO] Planned output cells: {len(tasks) * 4 * n_samples}; "
        f"pending: {pending_cells} "
        f"(extra proxy and retry calls depend on model responses)"
    )
    if existing_manifest is not None:
        console.print(
            f"[INFO] Resuming RUN_ID={run_id}: keeping {len(finished_cells)} completed cells "
            f"and regenerating {pending_cells} incomplete cells."
        )
    console.print(f"[INFO] Inference workers: {args.workers}")
    console.print(f"[INFO] Run directory: {run_dir}")
    console.print(f"[INFO] Raw inference log: {log_path}\n")

    #return the original index so parallel results stay in dataset order
    def infer_task(index: int, record: dict) -> tuple[int, dict, str]:
        task_pair = make_task_pair(record)
        model_headers = (
            {
                "HTTP-Referer": "https://github.com/alexandru-crisan/neural-code",
                "X-Title": "neural-code-inference",
            }
            if urlparse(model_config.api_base).hostname == "openrouter.ai"
            else None
        )
        proxy_headers = (
            {
                "HTTP-Referer": "https://github.com/alexandru-crisan/neural-code",
                "X-Title": "neural-code-inference",
            }
            if urlparse(config.sampling.proxy_api_base).hostname == "openrouter.ai"
            else None
        )
        with ExitStack() as clients:
            model_inner_client = clients.enter_context(
                openai.OpenAI(
                    api_key=model_api_key,
                    base_url=model_config.api_base,
                    timeout=300.0,
                    max_retries=0,
                    default_headers=model_headers,
                )
            )
            model_client = RateLimitedClient(model_inner_client, max_retries=1, base_delay=1.0)
            proxy = None
            if config.sampling.proxy_model:
                proxy_inner_client = clients.enter_context(
                    openai.OpenAI(
                        api_key=proxy_api_key,
                        base_url=config.sampling.proxy_api_base,
                        timeout=300.0,
                        max_retries=0,
                        default_headers=proxy_headers,
                    )
                )
                proxy = UserProxy(
                    original_task=task_pair.clear_prompt,
                    deleted_part=task_pair.deleted_text,
                    client=RateLimitedClient(proxy_inner_client, max_retries=1, base_delay=1.0),
                    model=config.sampling.proxy_model,
                    proxy_system_template=proxy_tpl,
                    ground_truth_answer=task_pair.ground_truth_answer,
                )
            runner = ConversationRunner(
                prompter=prompter,
                client=model_client,
                logger=logger,
                config=config,
                user_proxy=proxy,
            )
            row, task_summary = run_task(
                record,
                logger,
                runner,
                model_name,
                n_samples,
                selected_conditions,
                selected_variants,
                finished_cells,
            )
        return index, row, task_summary

    results_by_index: dict[int, dict] = {}
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(infer_task, index, record): (index, record)
                for index, record in enumerate(tasks, 1)
            }
            for future in as_completed(futures):
                index, record = futures[future]
                _, row, task_summary = future.result()
                results_by_index[index] = row
                tid = record.get("task_id", record.get("instance_id", "?"))
                console.print(
                    f"[{len(results_by_index)}/{len(tasks)}] {tid} "
                    f"({record['source_benchmark']}): {task_summary}"
                )
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["finished_at"] = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        manifest["failure"] = {
            "type": type(exc).__name__,
            "message": str(exc)[:1000],
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        raise

    results = [results_by_index[index] for index in range(1, len(tasks) + 1)]
    cell_errors = sum(
        value
        for row in results
        for key, value in row.items()
        if key.endswith("_errors")
    )

    console.print("\n[INFO] Inference completed. Evaluation is the next pipeline step:")

    table = Table(title="Generation Summary", show_header=True, header_style="bold")
    table.add_column("Task ID", style="cyan")
    table.add_column("Benchmark", style="dim")
    table.add_column("B (Clear) Q?", justify="center")
    table.add_column("B (Underspec) Q?", justify="center")

    for r in results:
        table.add_row(
            r["task_id"],
            "McEval" if "McEval" in r["source"] else "SWE-bench",
            "YES" if r.get("B_clear_question") else "NO",
            "YES" if r.get("B_underspecified_question") else "NO",
        )
    console.print(table)
    console.print(f"\n[INFO] Raw inference log: {log_path}")
    manifest["status"] = "completed_with_errors" if cell_errors else "completed"
    manifest["cell_errors"] = cell_errors
    manifest["finished_at"] = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    console.print(f"[INFO] Run manifest: {manifest_path}")

    console.print(f"[INFO] Next: make extract RUN_ID={run_id}")


if __name__ == "__main__":
    main()
