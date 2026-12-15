from copy import deepcopy

from neural_code.inference.runner import resume_fingerprint


def _manifest() -> dict:
    return {
        "model": "inkling-2-mini:latest",
        "model_api_base": "https://example/v1",
        "model_settings": {"name": "inkling-2-mini:latest", "api_base": "https://example/v1"},
        "source_filter": "mceval",
        "task_ids": ["task-1"],
        "instance_ids": [],
        "swebench_tasks": [],
        "agent_runtime": None,
        "conditions": [{"id": "A", "name": "direct_generation"}],
        "variants": ["clear"],
        "config_sha256": {
            "experiment.yaml": "experiment-hash",
            "prompts.yaml": "prompts-hash",
            "combined_dataset.jsonl": "data-hash",
        },
        "source_sha256": {"src/neural_code/inference/runner.py": "runner-hash"},
    }


def test_same_experiment_definition_has_same_fingerprint():
    manifest = _manifest()

    assert resume_fingerprint(manifest) == resume_fingerprint(deepcopy(manifest))


def test_changed_experiment_setting_changes_fingerprint():
    original = _manifest()
    changed = deepcopy(original)
    changed["model_api_base"] = "https://new.example/v1"

    assert resume_fingerprint(original) != resume_fingerprint(changed)
