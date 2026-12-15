"""Build the official SWE-bench images referenced by a run manifest, serially."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from neural_code.paths import ROOT


def _run(command: list[str], *, capture: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        check=False,
        capture_output=capture,
    )


#reuse images already named in the run manifest
def _image_map(manifest: dict[str, Any]) -> dict[str, str]:
    runtime = manifest.get("agent_runtime") or {}
    images = runtime.get("task_images") or {}
    if not images:
        raise ValueError("Run manifest has no agent_runtime.task_images mapping")
    tasks = {task.get("instance_id") for task in manifest.get("swebench_tasks", [])}
    missing = sorted(tasks - images.keys())
    if missing:
        raise ValueError(f"Run manifest is missing image names for task(s): {', '.join(missing)}")
    return {instance: images[instance] for instance in sorted(tasks)}


#build missing task images one at a time to limit disk pressure
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="Run directory name under runs/.")
    parser.add_argument(
        "--task-repo",
        type=Path,
        default=ROOT / "vendor/swe-bench-tasks",
        help="Official SWE-bench task definitions checkout.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List missing images without building.",
    )
    args = parser.parse_args()

    run_dir = ROOT / "runs" / args.run_id
    manifest_path = run_dir / "run.json"
    if not manifest_path.is_file():
        parser.error(f"Run manifest not found: {manifest_path}")
    if not args.task_repo.is_dir():
        parser.error(f"SWE-bench task repo not found: {args.task_repo}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        images = _image_map(manifest)
    except (json.JSONDecodeError, ValueError) as exc:
        parser.error(str(exc))

    docker = shutil.which("docker")
    swebench = Path(sys.executable).with_name("swebench")
    if not docker:
        parser.error("Docker CLI missing; install Docker Desktop and run `make doctor`.")
    if not swebench.is_file():
        parser.error("Pinned SWE-bench CLI missing; run `make setup`.")

    if args.dry_run:
        for instance, image in images.items():
            inspect = _run([docker, "image", "inspect", image], capture=True)
            print(f"{'present' if inspect.returncode == 0 else 'to build'}  {instance}  {image}")
        return

    info = _run([docker, "info", "--format", "{{.OSType}}/{{.Architecture}}"], capture=True)
    if info.returncode:
        parser.error("Docker daemon is unavailable. Start Docker Desktop, then rerun this command.")
    buildx = _run([docker, "buildx", "inspect", "--bootstrap"], capture=True)
    if buildx.returncode or "linux/amd64" not in buildx.stdout:
        parser.error("Docker Buildx is not ready for linux/amd64; run `make doctor` first.")

    status_path = run_dir / "swebench-image-build.json"
    status: dict[str, Any] = {
        "run_id": args.run_id,
        "task_repo": str(args.task_repo.resolve()),
        "started_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "images": {},
    }

    #save progress so a later run can skip completed images
    def save_status() -> None:
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")

    for position, (instance, image) in enumerate(images.items(), 1):
        inspect = _run([docker, "image", "inspect", image], capture=True)
        if inspect.returncode == 0:
            result = "already_present"
        else:
            print(f"[{position}/{len(images)}] Building {instance}: {image}", flush=True)
            namespace = image.split("/", 1)[0] if "/" in image else None
            command = [
                str(swebench),
                "images",
                "build",
                str(args.task_repo.resolve()),
                "--instance",
                instance,
                "--workers",
                "1",
            ]
            if namespace:
                command.extend(("--namespace", namespace))
            built = _run(command)
            if built.returncode:
                status["failed_instance"] = instance
                status["finished_at"] = datetime.now(UTC).isoformat().replace("+00:00", "Z")
                save_status()
                raise SystemExit(built.returncode)
            verify = _run([docker, "image", "inspect", image], capture=True)
            if verify.returncode:
                status["failed_instance"] = instance
                status["finished_at"] = datetime.now(UTC).isoformat().replace("+00:00", "Z")
                save_status()
                raise SystemExit(f"Build reported success but Docker cannot inspect {image}.")
            result = "built_and_verified"

        status["images"][instance] = {"image": image, "status": result}
        save_status()
        print(f"[{position}/{len(images)}] {result}: {instance}", flush=True)

    status["finished_at"] = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    status["status"] = "completed"
    save_status()
    print(f"All {len(images)} SWE-bench images are available locally. Status: {status_path}")


if __name__ == "__main__":
    main()
