"""Command-line entry point for the neural-code experiment toolkit."""

from __future__ import annotations

import importlib
import sys

COMMANDS = {
    "validate": "neural_code.datasets.validation",
    "download": "neural_code.datasets.download",
    "merge-tasks": "neural_code.datasets.merge",
    "curate-mceval": "neural_code.datasets.curate_mceval",
    "curate-swebench": "neural_code.datasets.curate_swebench",
    "infer": "neural_code.inference.runner",
    "extract": "neural_code.reporting.extract",
    "evaluate-mceval": "neural_code.evaluation.mceval",
    "evaluate-swebench": "neural_code.evaluation.swebench",
    "build-swebench-images": "neural_code.evaluation.build_swebench_images",
    "doctor": "neural_code.evaluation.doctor",
    "analyze": "neural_code.analysis.summary",
    "label-questions": "neural_code.analysis.question_labeler",
    "analyze-study": "neural_code.analysis.study_analysis",
}


def main() -> None:
    """Dispatch ``neural-code <command> [options]`` to a command module."""
    if len(sys.argv) < 2 or sys.argv[1] in {"-h", "--help"}:
        available = "\n".join(f"  {name}" for name in COMMANDS)
        print(f"Usage: neural-code <command> [options]\n\nCommands:\n{available}")
        return

    name = sys.argv.pop(1)
    module_name = COMMANDS.get(name)
    if module_name is None:
        available = ", ".join(COMMANDS)
        raise SystemExit(f"Unknown command {name!r}. Available commands: {available}")
    module = importlib.import_module(module_name)
    module.main()
