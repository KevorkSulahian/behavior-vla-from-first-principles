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


def _run(tmp_path, name, successes_by_task):
    d = tmp_path / name
    (d / "eval_libero_spatial").mkdir(parents=True)
    per = [{"task_id": i, "metrics": {"successes": s}} for i, s in enumerate(successes_by_task)]
    k = sum(map(sum, successes_by_task)); n = sum(map(len, successes_by_task))
    (d / "eval_libero_spatial/eval_info.json").write_text(json.dumps({"per_task": per, "overall": {"n_success": k, "n_episodes": n}}))
    return d


def test_paired_vs_baseline_matches_episodes(tmp_path):
    from behavior_course.metrics.phase2 import episode_outcomes, paired_vs_baseline
    base = _run(tmp_path, "A3", [[1, 0, 0, 1], [0, 0, 1, 1]])
    run = _run(tmp_path, "B1", [[1, 1, 0, 1], [0, 1, 1, 0]])
    assert len(episode_outcomes(run)) == 8
    r = paired_vs_baseline(run, base).iloc[0]
    assert r.episodes == 8 and r.run_only == 2 and r.baseline_only == 1 and abs(r["diff"] - 1 / 8) < 1e-12
    assert r.ci95_low <= r["diff"] <= r.ci95_high
    same = paired_vs_baseline(base, base).iloc[0]
    assert same["diff"] == 0 and same.ci95_low == 0 == same.ci95_high
