"""Chapter 15 as one script: what does a leaking attention mask do to a jointly trained stage head?

Trains MiniVLAStageHead twice on LIBERO-Goal, identical in seed, batches, noise and flow times, once with PiBehavior's
block mask (isolate=True) and once with MiniVLA's single bidirectional prefix (isolate=False), with the true stage as
the input token (teacher forcing) and PiBehavior's loss (flow matching + 0.1 x stage cross-entropy). Then, on the
held-out episodes: the stage head's accuracy given the true stage, given a wrong one, and in closed loop, where the
stage input is the voting tracker's estimate built from the head's own predictions, as at run time. Writes
artifacts/minivla/ch15_leak.json, which the chapter reads.

  python3 code/ch15/leak_experiment.py            # about 10 minutes on a laptop GPU
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from minivla.ch09 import InstructionTokenizer, MiniVLAConfig, default_data_root, load_libero_goal
from minivla.ch10 import ChunkSampler, episode_tasks, sample_actions, split_episodes
from minivla.ch14 import VotingTracker, stage_labels
from minivla.ch15 import MiniVLAStageHead, stage_head_loss

ROOT = Path(__file__).resolve().parents[2]
N_STAGES = 4


def train(make_model, data, sampler, labels, steps, batch, seed, device, log_every=50):
    """Train make_model() with the true stage as input and PiBehavior's loss; returns the model and a history of
    the flow loss, stage loss and batch stage accuracy (means over each log_every steps)."""
    torch.manual_seed(seed)
    model = make_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    rng, gen = np.random.default_rng(seed), torch.Generator().manual_seed(seed)
    beta = torch.distributions.Beta(1.5, 1.0)
    autocast = torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda"))
    history, window, start = {"step": [], "flow": [], "stage_ce": [], "stage_acc": []}, [], time.time()
    for step in range(1, steps + 1):
        idx = np.sort(rng.choice(sampler.index, batch))
        b = sampler.batch(idx, device)
        noise = torch.randn(b["actions"].shape, generator=gen).to(device)
        t = (beta.sample((batch,)) * 0.999 + 0.001).to(device)
        with autocast:
            prefix, pmask = model.embed_prefix(b["images"], b["text_ids"], b["text_mask"], b["state"],
                                               torch.as_tensor(data["task"][idx]), torch.as_tensor(labels[idx]))
            loss, fm, ce, acc = stage_head_loss(model, prefix, pmask, b["actions"], torch.as_tensor(labels[idx]),
                                                noise=noise, t=t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        window.append((fm.item(), ce.item(), acc.item()))
        if step % log_every == 0:
            f, c, a = np.mean(window, 0)
            for k, v in zip(("step", "flow", "stage_ce", "stage_acc"), (step, f, c, a), strict=True):
                history[k].append(round(float(v), 4))
            window = []
            if step % 500 == 0:
                print(f"  step {step}: flow {f:.3f}, stage CE {c:.3f}, stage acc {a:.2f}, "
                      f"{time.time() - start:.0f} s")
    return model.eval(), history


@torch.no_grad()
def open_loop(model, data, sampler, labels, idx, stage_input, device, batch=512):
    """Stage-head predictions and one-step chunk errors on frames idx, with the given stage as the input token."""
    preds, errors = [], []
    for s in range(0, len(idx), batch):
        rows = idx[s:s + batch]
        b = sampler.batch(rows, device)
        prefix, pmask = model.embed_prefix(b["images"], b["text_ids"], b["text_mask"], b["state"],
                                           torch.as_tensor(data["task"][rows]), torch.as_tensor(stage_input[rows]))
        preds.append(model.predict_stage(prefix, pmask).argmax(1).cpu().numpy())
        torch.manual_seed(0)
        errors.append((sample_actions(model, prefix, pmask, 1) - b["actions"]).square().mean((1, 2)).float().cpu())
    return np.concatenate(preds), torch.cat(errors).numpy()


@torch.no_grad()
def closed_loop(model, data, sampler, episodes, device):
    """Run every held-out episode frame by frame: the stage input is the voting tracker's current stage, and the
    tracker is updated with the head's prediction from that input. Returns the tracked stages per episode."""
    ep = data["episode"]
    rows = [np.flatnonzero(ep == e) for e in episodes]
    trackers = [VotingTracker(N_STAGES) for _ in episodes]
    tracked = [[] for _ in episodes]
    for k in range(max(len(r) for r in rows)):
        live = [i for i, r in enumerate(rows) if k < len(r)]
        idx = np.array([rows[i][k] for i in live])
        b = sampler.batch(idx, device)
        current = torch.tensor([trackers[i].stage for i in live])
        prefix, pmask = model.embed_prefix(b["images"], b["text_ids"], b["text_mask"], b["state"],
                                           torch.as_tensor(data["task"][idx]), current)
        pred = model.predict_stage(prefix, pmask).argmax(1).cpu().numpy()
        for i, p in zip(live, pred, strict=True):
            tracked[i].append(trackers[i].stage)          # the stage the policy acted on at this frame
            trackers[i].update(p)
    return tracked


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(ROOT / "artifacts/minivla/ch15_leak.json"))
    a = ap.parse_args()
    if not default_data_root().exists():
        raise SystemExit("LIBERO-Goal cache not found: run python3 code/data/prepare_libero_goal.py first")
    data = load_libero_goal()
    data = {k: (v if k == "meta" else np.asarray(v)) for k, v in data.items()}
    tokenizer = InstructionTokenizer(data["meta"]["instructions"])
    cfg = MiniVLAConfig(vocab=len(tokenizer))
    train_eps, val_eps = split_episodes(episode_tasks(data), seed=a.seed)
    train_s = ChunkSampler(data, train_eps, cfg.horizon, tokenizer)
    val_s = ChunkSampler(data, val_eps, cfg.horizon, tokenizer, stats=train_s.stats)
    labels = stage_labels(data, N_STAGES)
    idx = val_s.index
    wrong = (labels + 2) % N_STAGES

    out = {"steps": a.steps, "batch": a.batch, "seed": a.seed, "n_stages": N_STAGES, "frames": int(len(idx)),
           "episodes": int(len(val_eps)), "runs": {}}
    for name, isolate in (("block mask (PiBehavior)", True), ("no mask (leaking)", False)):
        print(name)
        model, history = train(lambda iso=isolate: MiniVLAStageHead(cfg, n_stages=N_STAGES, isolate=iso), data, train_s,
                               labels, a.steps, a.batch, a.seed, a.device)
        pred_true, err_true = open_loop(model, data, val_s, labels, idx, labels, a.device)
        pred_wrong, _ = open_loop(model, data, val_s, labels, idx, wrong, a.device)
        tracked = closed_loop(model, data, val_s, val_eps, a.device)
        truth = [labels[data["episode"] == e] for e in val_eps]
        run = {"history": history,
               "acc_true_input": float((pred_true == labels[idx]).mean()),
               "acc_wrong_input": float((pred_wrong == labels[idx]).mean()),
               "copies_wrong_input": float((pred_wrong == wrong[idx]).mean()),
               "action_error_true_input": float(err_true.mean()),
               "closed_loop_wrong": float(np.mean(np.concatenate([np.array(t) != y for t, y in
                                                                   zip(tracked, truth, strict=True)]))),
               "closed_loop_final_stage": [int(t[-1]) for t in tracked],
               "tracked": tracked, "truth": [y.tolist() for y in truth]}
        out["runs"][name] = run
        print(f"  head accuracy: true input {run['acc_true_input']:.3f}, wrong input {run['acc_wrong_input']:.3f} "
              f"(copies it {run['copies_wrong_input']:.3f}); closed loop wrong {run['closed_loop_wrong']:.3f}; "
              f"action error {run['action_error_true_input']:.3f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, separators=(",", ":")))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
