import json

from behavior_course.viz import runs


def _run(tmp_path, name, outcomes, log):
    """A minimal run folder: run.json, train.log and eval_<suite>/eval_info.json (no videos)."""
    f = tmp_path / name
    (f / "eval_libero_spatial").mkdir(parents=True)
    (f / "run.json").write_text(json.dumps({"run": name, "title": "t", "steps": 100, "seed": 1000,
                                            "commands": {"train": ["x", "--batch_size=16"]}}))
    (f / "train.log").write_text(log)
    per_task = [{"task_id": t, "metrics": {"successes": s, "video_paths": [f"/x/libero_spatial_{t}/eval_episode_{k}.mp4"
                                                                          for k in range(len(s))]}}
                for t, s in enumerate(outcomes)]
    (f / "eval_libero_spatial/eval_info.json").write_text(json.dumps({"per_task": per_task, "overall": {}}))
    return f


def test_loss_curve_uses_samples_and_drops_replayed_steps(tmp_path):
    log = ("step:50 smpl:800 loss:3.0\rstep:100 smpl:1.6K loss:2.0\nstep:150 smpl:2.4K loss:1.5\n"
           "===== retry\nstep:100 smpl:1.6K loss:1.9\nstep:150 smpl:2.4K loss:1.4\n")
    f = _run(tmp_path, "R", [[True]], log)
    d = runs.loss_curve(f)
    assert list(d.step) == [50, 100, 150] and list(d.loss) == [3.0, 1.9, 1.4]


def test_pick_rollouts_distinct_and_by_rule(tmp_path):
    run = _run(tmp_path, "R", [[True, False, False]], "")
    base = _run(tmp_path, "B", [[True, True, False]], "")
    picks = runs.pick_rollouts(run, base)
    keys = [(p["task"], p["episode"]) for p in picks]
    assert keys == [(0, 1), (0, 0), (0, 2)] and len(set(keys)) == len(keys)
    assert runs.success_table(run, base).iloc[0]["success"] == "1/3"
