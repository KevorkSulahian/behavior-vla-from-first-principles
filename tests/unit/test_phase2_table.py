import json

from behavior_course.metrics.phase2 import phase2_table


def test_phase2_table_reads_runs_and_skips_smoke(tmp_path):
    for name, smoke in [("A3_x", False), ("A3_smoke_y", True)]:
        d = tmp_path / name
        (d / "eval_libero_spatial").mkdir(parents=True)
        (d / "run.json").write_text(json.dumps({"run": "A3", "title": "t", "part": "A", "label": "BASELINE_MODEL",
                                                "steps": 10, "smoke": smoke}))
        (d / "eval_libero_spatial/eval_info.json").write_text(json.dumps({"overall": {"n_success": 7, "n_episodes": 10}}))
    df = phase2_table(tmp_path)
    assert len(df) == 1 and df.success.iloc[0] == 0.7 and df.ci95_low.iloc[0] < 0.7 < df.ci95_high.iloc[0]
    assert len(phase2_table(tmp_path, include_smoke=True)) == 2
