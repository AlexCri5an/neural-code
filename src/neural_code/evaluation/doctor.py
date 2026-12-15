"""Report readiness of both benchmark evaluation paths without changing state."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

from neural_code.evaluation.mceval_executor import DEFAULT_IMAGE
from neural_code.paths import ROOT

console = Console()


#capture command output so each check can report a useful status
def command_output(command: list[str]) -> tuple[int, str]:
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
    return result.returncode, (result.stdout + result.stderr).strip()


#check both evaluation paths before starting a benchmark run
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pull-mceval-image",
        action="store_true",
        help="Pull the official McEval runtime image if missing.",
    )
    args = parser.parse_args()

    checks: list[tuple[str, str, bool]] = []
    docker = shutil.which("docker")
    checks.append(("Docker CLI", docker or "not found", docker is not None))
    if docker:
        code, info = command_output([docker, "info", "--format", "{{.OSType}}/{{.Architecture}}"])
        checks.append(("Docker daemon", info or "not reachable", code == 0))
        code, platforms = command_output([docker, "buildx", "inspect", "--bootstrap"])
        amd64_ready = code == 0 and "linux/amd64" in platforms
        checks.append(
            ("Buildx linux/amd64", "available" if amd64_ready else "unavailable", amd64_ready)
        )

        mceval_image = os.getenv("MCEVAL_DOCKER_IMAGE", DEFAULT_IMAGE)
        code, _ = command_output([docker, "image", "inspect", mceval_image])
        if code and args.pull_mceval_image:
            code, detail = command_output(
                [
                    docker,
                    "pull",
                    "--platform",
                    os.getenv("MCEVAL_DOCKER_PLATFORM", "linux/amd64"),
                    mceval_image,
                ]
            )
            if code:
                console.print(f"[red]McEval image pull failed:[/red] {detail}")
            code, _ = command_output([docker, "image", "inspect", mceval_image])
        checks.append(("Official McEval image", mceval_image, code == 0))

    swebench = shutil.which("swebench")
    if swebench is None:
        venv_cli = Path(sys.executable).with_name("swebench")
        if venv_cli.is_file():
            swebench = str(venv_cli)
    checks.append(
        ("Official SWE-bench CLI", "installed" if swebench else "missing", swebench is not None)
    )
    mini_extra = shutil.which("mini-extra")
    if mini_extra is None:
        venv_mini = Path(sys.executable).with_name("mini-extra")
        if venv_mini.is_file():
            mini_extra = str(venv_mini)
    checks.append(
        (
            "Official mini-SWE-agent batch runner",
            "installed" if mini_extra else "missing",
            mini_extra is not None,
        )
    )
    task_repo = ROOT / "vendor/swe-bench-tasks"
    if task_repo.is_dir() and swebench:
        code, detail = command_output([swebench, "dataset", "check", str(task_repo)])
        checks.append(("Official SWE task repo", detail or "invalid", code == 0))
    else:
        checks.append(("Official SWE task repo", "missing at vendor/swe-bench-tasks", False))

    table = Table(title="Evaluation setup", show_header=True)
    table.add_column("Component")
    table.add_column("Status")
    table.add_column("Ready", justify="center")
    for name, status, ready in checks:
        table.add_row(name, status, "yes" if ready else "NO")
    console.print(table)
    sys.exit(0 if all(ready for _, _, ready in checks) else 1)


if __name__ == "__main__":
    main()
