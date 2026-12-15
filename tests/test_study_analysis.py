import tempfile
from pathlib import Path

from neural_code.analysis.study_analysis import run_analysis
from neural_code.paths import ROOT


def test_checked_in_study_runs_regenerate_point_estimates_and_permutation_tests():
    run_ids = (
        "gpt-6-luna_granite4.2-3b_mceval_50tasks-3samples",
        "gpt-6-luna_granite4.2-3b_swebench_50tasks-3samples",
        "inkling-2-mini_granite4.2-3b_mceval_50tasks-3samples",
        "inkling-2-mini_granite4.2-3b_swebench_50tasks-3samples",
    )
    run_dirs = [ROOT / "results" / run_id for run_id in run_ids]

    with tempfile.TemporaryDirectory() as temp_dir:
        output_dir = Path(temp_dir) / "analysis"
        result = run_analysis(
            run_dirs,
            output_dir,
            permutation_replicates=1_000,
            seed=20_261_213,
        )

        assert result["run_count"] == 4
        assert result["total_cells"] == 2_400
        assert result["total_evaluated_outcomes"] == 2_400
        report = (output_dir / "report_tables.md").read_text(encoding="utf-8")
        assert "95% CI" not in report
        assert "bootstrap" not in report.lower()
        for csv_path in output_dir.glob("*.csv"):
            csv_text = csv_path.read_text(encoding="utf-8")
            assert "ci_95" not in csv_text
