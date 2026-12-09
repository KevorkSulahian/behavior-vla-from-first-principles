"""Chapter 20 as one script: PiBehavior's FAST auxiliary loss on MiniVLA.

Fits chapter 11's FAST tokenizer on training chunks, encodes every frame's chunk once, then trains MiniVLAFAST for
3,000 steps with the FAST loss weighted 0 (plain flow matching, same architecture) and 0.05 (PiBehavior's weight), two
seeds, paired. Records the held-out chunk error, the held-out FAST token accuracy, and, at the end of training, the cosine
between the two losses' gradients on the shared VLM parameters (8 training batches). Writes artifacts/minivla/ch20_fast.json, which the
chapter reads.

  python3 code/ch20/fast_aux.py        # about 15 minutes on a laptop GPU
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from minivla.ch09 import InstructionTokenizer, MiniVLAConfig, default_data_root, load_libero_goal
from minivla.ch10 import ChunkSampler, episode_tasks, sample_actions, split_episodes
from minivla.ch11 import FASTTokenizer, action_chunks
from minivla.ch17 import train_short
from minivla.ch20 import MiniVLAFAST, fast_aux_loss, fast_token_table

ROOT = Path(__file__).resolve().parents[2]
MAX_TOKENS = 48


class TokenSampler(ChunkSampler):
    """The chapter 10 sampler, with each batch's FAST tokens (looked up in a precomputed table) added."""

    def __init__(self, *args, token_table, **kw):
        super().__init__(*args, **kw)
        self.token_table = token_table

    def batch(self, idx, device="cpu"):
        b = super().batch(idx, device)
        b["fast_tokens"] = torch.as_tensor(self.token_table[np.asarray(idx)], device=device)
        return b


def all_chunks(data, sampler):
    """The raw action chunk of every frame in the cache (the chunk sampler's construction)."""
    idx = np.arange(len(data["episode"]))
    rows = np.minimum(idx[:, None] + np.arange(sampler.horizon), sampler.end[idx][:, None])
    return np.asarray(data["action"])[rows]


def shared_vlm_cosine(model, b, tokens, device, seed):
    """Cosine between the gradients of the flow loss and of the FAST loss on the VLM stream and embeddings, which
    both losses reach."""
    gen = torch.Generator().manual_seed(seed)
    noise = torch.randn(b["actions"].shape, generator=gen).to(device)
    t = torch.rand(len(noise), generator=gen).to(device)
    shared = [p for n, p in model.named_parameters()
              if (".vlm." in n or n.startswith(("patches", "words", "state_in"))) and p.requires_grad]
    grads = []
    for pick in (1, 2):                                      # index into (total, flow, FAST, accuracy)
        model.zero_grad(set_to_none=True)
        prefix, pmask = model.embed_prefix(b["images"], b["text_ids"], b["text_mask"], b["state"])
        fast_aux_loss(model, prefix, pmask, b["actions"], tokens, noise, t)[pick].backward()
        grads.append(torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten() for p in shared]))
    model.zero_grad(set_to_none=True)
    return float(torch.nn.functional.cosine_similarity(grads[0], grads[1], dim=0))


@torch.no_grad()
def evaluate(model, sampler, idx, token_table, device, batch=512):
    """Held-out chunk error (10 Euler steps, fixed noise) and FAST next-token accuracy (teacher forced)."""
    gen, errs, correct, total = torch.Generator().manual_seed(123), [], 0, 0
    for s in range(0, len(idx), batch):
        rows = idx[s:s + batch]
        b = sampler.batch(rows, device)
        prefix, pmask = model.embed_prefix(b["images"], b["text_ids"], b["text_mask"], b["state"])
        noise = torch.randn(b["actions"].shape, generator=gen).to(device)
        errs.append((sample_actions(model, prefix, pmask, 10, noise=noise) - b["actions"]).square().mean((1, 2))
                    .float().cpu())
        tokens = torch.as_tensor(token_table[rows], device=device)
        _, logits = model.prefix_with_fast(prefix, pmask, tokens)
        real = tokens >= 0
        correct += int((logits.argmax(-1)[real] == tokens[real]).sum())
        total += int(real.sum())
    return float(torch.cat(errs).mean()), correct / total


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--weights", type=float, nargs="+", default=[0.0, 0.05])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(ROOT / "artifacts/minivla/ch20_fast.json"))
    a = ap.parse_args()
    if not default_data_root().exists():
        raise SystemExit("LIBERO-Goal cache not found: run python3 code/data/prepare_libero_goal.py first")
    data = load_libero_goal()
    data = {k: (v if k == "meta" else np.asarray(v)) for k, v in data.items()}
    tokenizer = InstructionTokenizer(data["meta"]["instructions"])
    cfg = MiniVLAConfig(vocab=len(tokenizer))
    train_eps, val_eps = split_episodes(episode_tasks(data))
    train = ChunkSampler(data, train_eps, cfg.horizon, tokenizer)
    val = ChunkSampler(data, val_eps, cfg.horizon, tokenizer, stats=train.stats)

    start = time.time()
    fast = FASTTokenizer(cfg.horizon, cfg.action_dim, scale=10, vocab_size=1024).fit(
        action_chunks(data, train_eps, cfg.horizon, 3000, seed=0))
    token_table, truncated = fast_token_table(fast, all_chunks(data, train), MAX_TOKENS)
    lengths = (token_table >= 0).sum(1)
    print(f"FAST tokens for {len(token_table):,} chunks in {time.time() - start:.0f} s: median {np.median(lengths):.0f}, "
          f"max {lengths.max()}, truncated {truncated:.2%}")

    token_train = TokenSampler(data, train_eps, cfg.horizon, tokenizer, token_table=token_table)
    out = {"steps": a.steps, "seeds": a.seeds, "weights": a.weights, "max_tokens": MAX_TOKENS,
           "token_lengths": np.bincount(lengths).tolist(), "truncated": truncated, "runs": []}
    probe_rng = np.random.default_rng(7)
    for seed in a.seeds:
        for weight in a.weights:
            cosines = []

            def loss(model, b, eps, t, weight=weight):
                prefix, pmask = model.embed_prefix(b["images"], b["text_ids"], b["text_mask"], b["state"])
                return fast_aux_loss(model, prefix, pmask, b["actions"], b["fast_tokens"], eps, t, weight=weight)[0]

            run_start = time.time()
            torch.manual_seed(seed)
            model, history = train_short(MiniVLAFAST(cfg), token_train, steps=a.steps, seed=seed, device=a.device,
                                         loss=loss)
            seconds = time.time() - run_start
            error, accuracy = evaluate(model, val, val.index, token_table, a.device)
            model.train()
            for k in range(8):                                 # gradient agreement at the end of training
                rows = np.sort(probe_rng.choice(train.index, 64))
                b = train.batch(rows, a.device)
                cosines.append(shared_vlm_cosine(model, b, torch.as_tensor(token_table[rows], device=a.device),
                                                 a.device, seed=k))
            model.eval()
            out["runs"].append({"seed": seed, "weight": weight, "loss": [round(v, 4) for v in history],
                                "seconds": seconds, "error_10_steps": error, "fast_accuracy": accuracy,
                                "grad_cosine_end": cosines})
            print(f"seed {seed} weight {weight}: held-out error {error:.3f}, FAST token accuracy {accuracy:.1%}, "
                  f"gradient cosine flow vs FAST on the VLM {np.mean(cosines):+.3f}, {seconds:.0f} s")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, separators=(",", ":")))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
