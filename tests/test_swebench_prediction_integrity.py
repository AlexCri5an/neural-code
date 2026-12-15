import json

from neural_code.evaluation.swebench_executor import export_predictions


def test_prediction_export_does_not_repair_or_rewrite_patch(tmp_path):
    patch = (
        "diff --git a/pkg/example.py b/pkg/example.py\r\n"
        "--- a/pkg/example.py\r\n"
        "+++ b/pkg/example.py\r\n"
        "@@ -9,99 +9,1 @@\r\n"
        "-old\r\n"
        "+new\r\n"
    )
    cells_path = tmp_path / "cells.jsonl"
    cells_path.write_text(
        json.dumps(
            {
                "source_benchmark": "SWE-bench Verified",
                "model": "test/model",
                "condition": "A",
                "variant": "clear",
                "sample_index": 0,
                "instance_id": "org__repo-1",
                "generated_output": patch,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    [prediction_path] = export_predictions(cells_path, tmp_path / "predictions")
    prediction = json.loads(prediction_path.read_text(encoding="utf-8"))

    assert prediction["model_patch"] == patch
