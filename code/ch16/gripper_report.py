"""Chapter 16 as one script: grasps, failed grasps and the closure rule in the LIBERO-Goal demonstrations.

Finds every closure of the gripper in the demonstrations, derives the paper's data-driven closure table (task x stage,
from the training episodes), checks which closures PiBehavior's table rule and a width-only rule would reopen, counts
false firings on held-out demonstrations with the true stage and with chapter 14's tracked stages, and asks the
chapter 10 policy what it commands at the frame where each closure is tightest. Writes
artifacts/minivla/ch16_gripper.json, which the chapter reads.

  python3 code/ch16/gripper_report.py
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from minivla.ch09 import (
    InstructionTokenizer,
    MiniVLA,
    MiniVLAConfig,
    default_data_root,
    load_libero_goal,
)
from minivla.ch10 import ChunkSampler, episode_tasks, sample_actions, split_episodes
from minivla.ch14 import VotingTracker, forward_filter, stage_labels
from minivla.ch16 import closure_table, gripper_closures, gripper_opening, gripper_retry_rule

ROOT = Path(__file__).resolve().parents[2]
N_STAGES = 4
CLOSED_BELOW = 0.0025       # m: below every closure that held something in the training demonstrations (see chapter)


def load_policy(path, device):
    ckpt = torch.load(path, map_location=device)
    model = MiniVLA(MiniVLAConfig(**ckpt["config"])).to(device).eval()
    model.load_state_dict(ckpt["model"])
    return model


@torch.no_grad()
def predicted_open_share(model, sampler, rows, device):
    """For each frame in rows: the share of the policy's one-step chunk that commands 'open' (raw action[6] < 0)."""
    b = sampler.batch(np.asarray(rows), device)
    prefix, pmask = model.embed_prefix(b["images"], b["text_ids"], b["text_mask"], b["state"])
    torch.manual_seed(0)
    chunk = sampler.denormalise(sample_actions(model, prefix, pmask, 1).float().cpu().numpy())
    return (chunk[..., 6] < 0).mean(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", default=str(ROOT / "data/minivla/checkpoints/minivla_ch10.pt"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(ROOT / "artifacts/minivla/ch16_gripper.json"))
    a = ap.parse_args()
    if not default_data_root().exists():
        raise SystemExit("LIBERO-Goal cache not found: run python3 code/data/prepare_libero_goal.py first")
    data = load_libero_goal()
    data = {k: (v if k == "meta" else np.asarray(v)) for k, v in data.items()}
    ep, task = data["episode"], data["task"]
    train_eps, val_eps = split_episodes(episode_tasks(data))
    stages = stage_labels(data, N_STAGES)
    opening = gripper_opening(data)
    table = closure_table(data, stages, train_eps)
    close = data["action"][:, 6] > 0
    chunk = np.zeros((16, 7))

    # every closure, judged at its tightest frame
    closures = gripper_closures(data)
    per_episode = {}
    for c in closures:
        per_episode[c["episode"]] = per_episode.get(c["episode"], 0) + 1
    for c in closures:
        rows = np.arange(c["first"], c["last"] + 1)
        tight = int(rows[np.argmin(opening[rows])])
        c.update(tight=tight, stage=int(stages[tight]), table=float(table[c["task"], stages[tight]]),
                 retried=c["number"] < per_episode[c["episode"]], held_out=bool(np.isin(c["episode"], val_eps)))
        c["table_rule"] = gripper_retry_rule(c["task"], c["stage"], opening[tight], chunk, table, CLOSED_BELOW)[1]
        c["width_rule"] = gripper_retry_rule(c["task"], c["stage"], opening[tight], chunk, table, CLOSED_BELOW,
                                             use_table=False)[1]

    # false firings on held-out demonstrations (each one ended in success): table rule with true / tracked stages
    ch14 = json.loads((ROOT / "artifacts/minivla/ch14_stage.json").read_text())
    median = ch14["train_episode_length_median"]
    firings = {}
    for every in (1, 10):
        for name in ("true stage", "voting tracker", "forward filter"):
            fired_calls, calls, fired_eps = 0, 0, 0
            for e in ch14["val_episodes"]:
                rows = np.flatnonzero(ep == e["episode"])[::every]
                probs, true = np.array(e["probs"])[::every], np.array(e["stage"])[::every]
                if name == "true stage":
                    s = true
                elif name == "voting tracker":
                    tracker = VotingTracker(N_STAGES)
                    s = np.array([tracker.update(p) for p in probs.argmax(1)])
                else:
                    s = forward_filter(probs, 1 - every / (median / N_STAGES))
                fired = [gripper_retry_rule(task[r], st, opening[r], chunk, table, CLOSED_BELOW)[1]
                         for r, st in zip(rows, s, strict=True)]
                fired_calls, calls, fired_eps = fired_calls + sum(fired), calls + len(rows), fired_eps + any(fired)
            firings[f"{name}, every {every}"] = {"share_of_calls": fired_calls / calls, "episodes": fired_eps}
    # the width rule on held-out frames needs no stage
    val_rows = np.isin(ep, val_eps)
    width_fired = val_rows & close & (opening < CLOSED_BELOW)
    firings["width rule, every 1"] = {"share_of_calls": float(width_fired.sum() / val_rows.sum()),
                                      "episodes": int(len(np.unique(ep[width_fired])))}

    # the policy at each closure's tightest frame
    model = load_policy(a.checkpoint, a.device)
    tokenizer = InstructionTokenizer(data["meta"]["instructions"])
    sampler = ChunkSampler(data, train_eps, model.cfg.horizon, tokenizer)
    tight = np.array([c["tight"] for c in closures])
    pred = predicted_open_share(model, sampler, tight, a.device)
    demo = np.array([(data["action"][np.minimum(t + np.arange(model.cfg.horizon), sampler.end[t]), 6] < 0).mean()
                     for t in tight])
    for c, p, d in zip(closures, pred, demo, strict=True):
        c.update(policy_open=float(p), demo_open=float(d))

    out = {"n_stages": N_STAGES, "closed_below_m": CLOSED_BELOW, "episodes": int(ep.max() + 1),
           "instructions": data["meta"]["instructions"], "table": table.round(4).tolist(),
           "closures": closures, "firings_held_out": firings,
           "first_close_fraction": [float((c["first"] - np.flatnonzero(ep == c["episode"])[0])
                                          / np.sum(ep == c["episode"])) for c in closures if c["number"] == 1]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, separators=(",", ":")))
    tight_ones = [c for c in closures if c["min_opening"] < CLOSED_BELOW]
    print(f"{len(closures)} closures; {len(tight_ones)} tighter than {CLOSED_BELOW * 1000} mm; "
          f"table rule fires on {sum(c['table_rule'] for c in closures)}, width rule on "
          f"{sum(c['width_rule'] for c in closures)}")
    for name, f in firings.items():
        print(f"held-out firings, {name}: {f['share_of_calls']:.4f} of calls, {f['episodes']} episodes")
    for c in tight_ones:
        print(f"  episode {c['episode']} task {c['task']}: {c['min_opening'] * 1000:.2f} mm, retried {c['retried']}, "
              f"policy open {c['policy_open']:.2f} vs demo {c['demo_open']:.2f}")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
