"""Run experiment cells through mini-SWE-agent's official SWE-bench batch runner."""

from __future__ import annotations

import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from typing import Any

import yaml

from neural_code.paths import ROOT
from neural_code.pipeline.response_parser import parse_model_response
from neural_code.utils.config import LogEntry, ParsedOutput, TaskPair, TokenUsage
from neural_code.utils.logger import PipelineLogger

_IMAGE_BUILD_LOCK = threading.Lock()
_BUILT_IMAGES: set[str] = set()


#find the installed mini-swe-agent package without hardcoding its location
def _mini_paths() -> tuple[Path, str]:
    distribution = importlib.metadata.distribution("mini-swe-agent")
    config = Path(distribution.locate_file("minisweagent/config/benchmarks/swebench.yaml"))
    executable = Path(sys.executable).with_name("mini-extra")
    if not executable.is_file():
        raise RuntimeError("mini-extra is missing; run `make setup` in this checkout")
    return config, str(executable)


def _provider_model_name(model: str, api_base: str) -> str:
    provider = "openrouter" if "openrouter.ai" in api_base else "openai"
    if model.startswith(f"{provider}/"):
        return model
    for other_provider in ("openai/", "openrouter/"):
        if model.startswith(other_provider):
            model = model[len(other_provider) :]
            break
    return f"{provider}/{model}"


#fail before the batch starts if Docker is not reachable
def _check_docker_daemon() -> None:
    docker = shutil.which(os.getenv("MSWEA_DOCKER_EXECUTABLE", "docker"))
    if docker is None:
        raise RuntimeError("Docker CLI is missing; install Docker Desktop and rerun `make doctor`.")
    try:
        result = subprocess.run(
            [docker, "info", "--format", "{{.ServerVersion}}"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            "Docker daemon did not respond within 10 seconds. Start Docker Desktop, "
            "wait until it is ready, then rerun with a new RUN_ID."
        ) from exc
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(
            "Docker daemon is unavailable. On macOS, run `open -a Docker`, wait "
            "until Docker Desktop is ready, then rerun with a new RUN_ID. "
            f"Docker reported: {detail[:500]}"
        )


#build a task image with SWE-bench's own image builder when needed
def _ensure_official_task_image(instance_id: str, image: str) -> None:
    """Use SWE-bench's official Buildx image builder before mini starts Docker."""
    docker = shutil.which(os.getenv("MSWEA_DOCKER_EXECUTABLE", "docker"))
    swebench = Path(sys.executable).with_name("swebench")
    if not swebench.is_file():
        raise RuntimeError("The pinned SWE-bench CLI is missing; run `make setup`.")
    with _IMAGE_BUILD_LOCK:
        if image in _BUILT_IMAGES:
            return
        inspect = subprocess.run(
            [docker or "docker", "image", "inspect", image],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if inspect.returncode:
            namespace = image.split("/", 1)[0] if "/" in image else None
            command = [
                str(swebench),
                "images",
                "build",
                str(ROOT / "vendor/swe-bench-tasks"),
                "--instance",
                instance_id,
                "--workers",
                "1",
            ]
            if namespace:
                command.extend(("--namespace", namespace))
            print(f"Building official SWE-bench task image with `swebench images build`: {image}")
            result = subprocess.run(command, cwd=ROOT, check=False)
            if result.returncode:
                raise RuntimeError(
                    f"Official SWE-bench image build failed for {instance_id} "
                    f"(exit {result.returncode}); inspect the SWE-bench image-builder log."
                )
            verify = subprocess.run(
                [docker or "docker", "image", "inspect", image],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            if verify.returncode:
                raise RuntimeError(
                    f"The official image builder returned success, but Docker cannot find {image}."
                )
        _BUILT_IMAGES.add(image)


#adapt the official templates to the experiment's proxy protocol
def _build_swebench_templates(
    official_config: dict[str, Any],
    *,
    condition: str,
    max_clarification_turns: int,
) -> tuple[str, str]:
    """Build system and instance templates without conflicting tool-call mandates."""
    system_template = official_config["agent"]["system_template"]
    instance_template = official_config["agent"]["instance_template"]
    if condition == "A":
        question_policy = (
            "\n\nEXPERIMENT CLARIFICATION POLICY\n"
            "Do not ask the user questions. Inspect the repository and proceed using the issue.\n"
        )
        return system_template + question_policy, instance_template

    question_policy = (
        "\n\nEXPERIMENT CLARIFICATION POLICY\n"
        "First decide whether the issue is fully specified. "
        "If a critical detail is missing or ambiguous — one where different "
        "reasonable implementations would produce different test results — ask one "
        "targeted question before guessing or editing files, by calling the `ask_user` "
        "tool (recommended) OR replying once with "
        "exactly <action>question</action><question>one concise question</question> "
        "without calling `bash`. "
        "If you need to inspect the repository first to see whether the issue is "
        "actually ambiguous, you may do so with `bash` and call `ask_user` later if a "
        "critical ambiguity remains. "
        "Do not ask about naming conventions, style, documentation, or details already "
        "answered by the issue or existing repository code. "
        "The experiment adapter will obtain the user proxy's answer and continue this same "
        "agent trajectory. Ask at most one question per turn and no more than "
        f"{max_clarification_turns} questions total.\n"
    )
    replacements = [
        (
            (
                "<IMPORTANT>This is an interactive process where you will think and issue "
                "AT LEAST ONE command, see the result, then think and issue your next "
                "command(s).</important>"
            ),
            (
                "<IMPORTANT>This is an interactive process where you will think and issue "
                "AT LEAST ONE command, see the result, then think and issue your next "
                "command(s) — OR, if a critical detail is missing or ambiguous, ask one "
                "clarification question without calling any tool.</important>"
            ),
        ),
        (
            "2. Provide one or more bash tool calls to execute",
            (
                "2. Provide one or more bash tool calls to execute (unless you are asking "
                "a clarification question using <action>question</action>"
                "<question>...</question> with no tool calls)"
            ),
        ),
        (
            "2. At least one tool call with your command",
            (
                "2. At least one tool call with your command (unless you are asking a "
                "clarification question using <action>question</action>"
                "<question>...</question> with no tool calls)"
            ),
        ),
        (
            "Your response MUST include AT LEAST ONE bash tool call.",
            "Your response MUST include AT LEAST ONE bash tool call, UNLESS you are "
            "asking a clarification question using <action>question</action>"
            "<question>...</question> "
            "(in which case do NOT call any tool).",
        ),
    ]
    for old, new in replacements:
        instance_template = instance_template.replace(old, new)
    instance_template += (
        "\n\nClarification option: If <pr_description> (before or after inspecting the "
        "repository) leaves a critical behavior unspecified or ambiguous — where different "
        "reasonable implementations would produce different test results — ask one targeted "
        "question with <action>question</action><question>one concise question</question> "
        "and do NOT call any tool. Only ask if genuinely needed; otherwise proceed with "
        "bash commands as usual.\n"
    )
    return system_template + question_policy, instance_template


#save the limits that actually reached the agent process
def official_runtime_settings() -> dict[str, Any]:
    """Record the actual mini-SWE-agent batch runtime and container limits."""
    return {
        "runtime": "mini-SWE-agent official SWE-bench batch runner",
        "runner": "mini-extra swebench",
        "mini_swe_agent_version": importlib.metadata.version("mini-swe-agent"),
        "agent": "minisweagent.run.benchmarks.utils.common.ProgressTrackingAgent",
        "environment": "minisweagent.environments.docker.DockerEnvironment",
        "network_disabled": True,
        "memory_limit": os.getenv("SWE_AGENT_MEMORY_LIMIT", "6g"),
        "cpu_limit": float(os.getenv("SWE_AGENT_CPUS", "2")),
        "pids_limit": int(os.getenv("SWE_AGENT_PIDS_LIMIT", "256")),
        "step_limit": int(os.getenv("SWE_AGENT_STEP_LIMIT", "75")),
    }


def _trajectory_tokens(messages: list[dict[str, Any]], cost: Any) -> TokenUsage:
    prompt = completion = cached_prompt = reasoning = 0
    for message in messages:
        usage = message.get("extra", {}).get("response", {}).get("usage") or {}
        if not isinstance(usage, dict):
            continue
        prompt += int(usage.get("prompt_tokens", 0) or 0)
        completion += int(usage.get("completion_tokens", 0) or 0)
        prompt_details = usage.get("prompt_tokens_details") or {}
        completion_details = usage.get("completion_tokens_details") or {}
        cached_prompt += int(prompt_details.get("cached_tokens", 0) or 0)
        reasoning += int(completion_details.get("reasoning_tokens", 0) or 0)
    return TokenUsage(
        prompt=prompt,
        cached_prompt=cached_prompt,
        completion=completion,
        reasoning=reasoning,
        cost=cost,
        cost_source="mini-SWE-agent/LiteLLM" if cost is not None else None,
    )


#run one cell and turn the agent output into a saved result
def run_official_cell(
    *,
    task: TaskPair,
    condition: str,
    variant: str,
    model_config: Any,
    experiment_config: Any,
    proxy_system_prompt: str,
    logger: PipelineLogger,
    run_dir: Path,
    sample_index: int,
) -> dict[str, Any]:
    """Run one cell with mini-extra's official batch pipeline and record its result."""
    if not task.instance_id:
        raise ValueError("Official mini-SWE-agent inference requires an instance_id")
    task_dir = ROOT / "vendor/swe-bench-tasks/tasks" / task.instance_id
    task_yaml = task_dir / "task.yaml"
    if not task_yaml.is_file() or not (task_dir / "Dockerfile").is_file():
        raise FileNotFoundError(f"Official SWE-bench task definition not found: {task_yaml}")
    _check_docker_daemon()
    definition = yaml.safe_load(task_yaml.read_text(encoding="utf-8"))
    _ensure_official_task_image(task.instance_id, definition["image"])
    prompt = task.clear_prompt if variant == "clear" else task.underspecified_prompt
    model_slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", model_config.name)
    cell_dir = (
        run_dir
        / "swebench"
        / "mini-extra"
        / task.instance_id
        / f"{condition}-{variant}-sample-{sample_index}"
    )
    dataset_dir = cell_dir / "dataset"
    output_dir = cell_dir / "output"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    (dataset_dir / "train.json").write_text(
        json.dumps(
            [
                {
                    "instance_id": task.instance_id,
                    "problem_statement": prompt,
                    "image_name": definition["image"],
                }
            ],
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    official_config_path, mini_extra = _mini_paths()
    official_config = yaml.safe_load(official_config_path.read_text(encoding="utf-8"))
    system_template, instance_template = _build_swebench_templates(
        official_config,
        condition=condition,
        max_clarification_turns=experiment_config.sampling.max_clarification_turns,
    )
    overlay = {
        "agent": {
            "system_template": system_template,
            "instance_template": instance_template,
            "step_limit": int(os.getenv("SWE_AGENT_STEP_LIMIT", "75")),
            "wall_time_limit_seconds": int(os.getenv("SWE_AGENT_CELL_TIMEOUT_SECONDS", "1800")),
            "cost_limit": 0,
        },
        "environment": {
            "cwd": "/testbed",
            "timeout": int(os.getenv("SWE_AGENT_COMMAND_TIMEOUT_SECONDS", "120")),
            "run_args": [
                "--rm",
                "--network=none",
                f"--memory={os.getenv('SWE_AGENT_MEMORY_LIMIT', '6g')}",
                f"--cpus={os.getenv('SWE_AGENT_CPUS', '2')}",
                f"--pids-limit={os.getenv('SWE_AGENT_PIDS_LIMIT', '256')}",
            ],
        },
        "model": {
            "model_class": "neural_code.swebench.official_model.NeuralCodeMiniModel",
            "cost_tracking": "ignore_errors",
            "api_base": model_config.api_base,
            "api_key_env": model_config.api_key_env,
            "condition": condition,
            "proxy_model": experiment_config.sampling.proxy_model or "",
            "proxy_api_base": experiment_config.sampling.proxy_api_base,
            "proxy_api_key_env": experiment_config.sampling.proxy_api_key_env,
            "proxy_system_prompt": proxy_system_prompt,
            "original_task": task.clear_prompt,
            "deleted_part": task.deleted_text,
            "ground_truth_answer": task.ground_truth_answer,
            "max_clarification_turns": experiment_config.sampling.max_clarification_turns,
            "model_kwargs": {
                **(
                    {"temperature": model_config.temperature}
                    if model_config.temperature is not None
                    else {}
                ),
                **({"max_tokens": model_config.max_tokens} if model_config.max_tokens else {}),
                **(
                    {"reasoning_effort": model_config.agentic_reasoning_effort}
                    if model_config.agentic_reasoning_effort
                    else {}
                ),
            },
            "provider_options": {
                "extra_body": {
                    **(
                        {"reasoning": {"effort": model_config.reasoning_effort}}
                        if model_config.reasoning_effort
                        else {}
                    ),
                    "provider": {
                        **({"order": [model_config.provider]} if model_config.provider else {}),
                        **(
                            {"order": model_config.provider_order}
                            if model_config.provider_order
                            else {}
                        ),
                        **(
                            {"sort": model_config.provider_sort}
                            if model_config.provider_sort
                            else {}
                        ),
                        **(
                            {"quantizations": model_config.quantizations}
                            if model_config.quantizations
                            else {}
                        ),
                        "allow_fallbacks": True,
                    },
                }
                if "openrouter.ai" in model_config.api_base
                else {}
            },
        },
    }
    overlay_path = cell_dir / "experiment.yaml"
    overlay_path.write_text(yaml.safe_dump(overlay, sort_keys=False), encoding="utf-8")

    env = os.environ.copy()
    env.update(
        {
            "HF_HOME": "/tmp/neural-code-huggingface",
            "HF_DATASETS_CACHE": "/tmp/neural-code-huggingface/datasets",
        }
    )
    official_model_name = _provider_model_name(model_config.name, model_config.api_base)
    command = [
        mini_extra,
        "swebench",
        "--subset",
        str(dataset_dir),
        "--split",
        "train",
        "--filter",
        f"^{re.escape(task.instance_id)}$",
        "--output",
        str(output_dir),
        "--workers",
        "1",
        "--redo-existing",
        "--model",
        official_model_name,
        "--config",
        str(official_config_path),
        "--config",
        str(overlay_path),
    ]
    print(
        f"Official mini-SWE-agent cell: {task.instance_id} / {condition} / "
        f"{variant} / sample {sample_index} ({model_slug})"
    )
    completed = subprocess.run(command, cwd=ROOT, env=env, check=False)
    if completed.returncode:
        raise RuntimeError(
            f"mini-extra swebench exited with status {completed.returncode} "
            f"for {task.instance_id}/{condition}/{variant}/sample-{sample_index}"
        )

    predictions_path = output_dir / "preds.json"
    trajectory_path = output_dir / task.instance_id / f"{task.instance_id}.traj.json"
    if not predictions_path.is_file() or not trajectory_path.is_file():
        raise RuntimeError(
            "mini-extra completed without its official prediction and trajectory files"
        )
    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
    trajectory = json.loads(trajectory_path.read_text(encoding="utf-8"))
    prediction = predictions.get(task.instance_id, {})
    patch = prediction.get("model_patch") or ""
    messages = trajectory.get("messages", [])
    system_prompt = next(
        (message.get("content", "") for message in messages if message.get("role") == "system"),
        "",
    )
    user_prompt = next(
        (message.get("content", "") for message in messages if message.get("role") == "user"),
        prompt,
    )
    history: list[dict[str, str]] = []
    question_turn = 0
    for index, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        raw = message.get("content") or ""
        question_text: str | None = None
        parse_mode = "tags"
        for tc in message.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if fn.get("name") == "ask_user":
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except Exception:
                    args = {}
                q = str(args.get("question") or "").strip()
                if q:
                    question_text = q
                    parse_mode = "tool_call"
                    break
        if not question_text:
            parsed = parse_model_response(raw)
            if parsed.type == "question" and parsed.question_text:
                question_text = parsed.question_text
        if not question_text:
            continue
        answer = ""
        if index + 1 < len(messages) and messages[index + 1].get("role") in ("user", "tool"):
            answer = messages[index + 1].get("content", "")
            prefix = "Clarification answer from the user proxy: "
            if answer.startswith(prefix):
                answer = answer[len(prefix) :]
        history.append({"question": question_text, "answer": answer})
        logger.log(
            LogEntry(
                log_id=str(uuid.uuid4()),
                task_id=task.task_id,
                task_level="agentic",
                variant=variant,
                model=model_config.name,
                condition=condition,
                sample_index=sample_index,
                turn_index=question_turn,
                phase="clarification_question",
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                raw_response=raw or json.dumps(message.get("tool_calls") or []),
                messages_sent=messages[: index + 1],
                parse_mode=parse_mode,
                parsed_output=ParsedOutput(type="question", question_text=question_text),
                user_proxy_answer=answer,
                model_settings=model_config.model_dump(),
            )
        )
        question_turn += 1

    final_raw = trajectory.get("info", {}).get("submission") or ""
    cost = trajectory.get("info", {}).get("model_stats", {}).get("instance_cost")
    logger.log(
        LogEntry(
            log_id=str(uuid.uuid4()),
            task_id=task.task_id,
            task_level="agentic",
            variant=variant,
            model=model_config.name,
            condition=condition,
            sample_index=sample_index,
            turn_index=question_turn,
            phase="final_code" if question_turn else "direct_code",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            raw_response=final_raw,
            messages_sent=messages,
            parsed_output=ParsedOutput(type="code" if patch else "empty", code=patch or None),
            final_code=patch or None,
            prediction_patch=patch,
            error=(
                None if patch else str(trajectory.get("info", {}).get("exit_status", "empty_patch"))
            ),
            model_settings=model_config.model_dump(),
            tokens=_trajectory_tokens(messages, cost),
        )
    )
    cell_error = None
    if not patch:
        cell_error = str(trajectory.get("info", {}).get("exit_status") or "empty_patch")
    return {
        "final_code": patch or None,
        "history": history,
        "n_turns": question_turn,
        "error": cell_error,
    }
