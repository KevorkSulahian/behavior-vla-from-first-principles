# %% [markdown]
# # Chapter 15: exercise solutions (MiniVLA)
#
# Exercise 1 runs on a CPU without data. Exercises 2 and 3 train MiniVLAStageHead for 3,000 steps per run on the
# LIBERO-Goal cache (about two minutes each on a laptop GPU), with the training loop of `leak_experiment.py`.

# %%
import sys

import numpy as np
import torch

from behavior_course.data.provenance import REPO_ROOT
from minivla.ch09 import InstructionTokenizer, MiniVLAConfig, load_libero_goal
from minivla.ch10 import ChunkSampler, episode_tasks, split_episodes
from minivla.ch14 import stage_labels
from minivla.ch15 import MiniVLAStageHead, reachable

sys.path.insert(0, str(REPO_ROOT / "code/ch15"))
from leak_experiment import closed_loop, open_loop, train  # noqa: E402

# %% [markdown]
# ## Exercise 1: a leak through two hops
#
# Keep the block mask, but relax one entry that looks harmless: the image and word tokens may read the *state* token.
# They still cannot read the stage token directly, but the state token can, so after two layers the stage reaches the
# head's tokens through it. Prove it with reachability, then confirm it numerically with models of 1, 2 and 4 layers.


# %%
class TwoHopLeak(MiniVLAStageHead):
    """The block mask with one relaxed entry: block 0 (images, words) may also read the state token."""

    def __init__(self, cfg, **kw):
        super().__init__(cfg, isolate=True, **kw)

    def _masks(self, prefix_mask, H):
        mask, positions = super()._masks(prefix_mask, H)
        P = prefix_mask.shape[1]
        mask = mask.clone()
        mask[:, : P - 2, P - 1] = prefix_mask[:, : P - 2]      # block 0 reads the state token (the last prefix token)
        return mask, positions


torch.manual_seed(0)
images = torch.randint(0, 256, (1, 2, 64, 64, 3), dtype=torch.uint8)
words, word_mask = torch.randint(1, 25, (1, 16)), torch.ones(1, 16, dtype=torch.bool)
for n_layers in (1, 2, 4):
    torch.manual_seed(0)
    model = TwoHopLeak(MiniVLAConfig(vocab=25, n_layers=n_layers)).eval()
    logits = []
    for stage in range(4):
        prefix, pmask = model.embed_prefix(images, words, word_mask, torch.zeros(1, 8), torch.tensor([3]),
                                           torch.tensor([stage]))
        logits.append(model.predict_stage(prefix, pmask))
    P = pmask.shape[1]
    M = model._masks(pmask, 0)[0][0].numpy()
    print(f"{n_layers} layer(s): stage reaches the head's tokens through the mask: "
          f"{reachable(M, n_layers)[: P - 2, P - 2].any()!s:5s}; largest change in the head's logits "
          f"{max((x - logits[0]).abs().max().item() for x in logits):.2e}")

# %% [markdown]
# One layer is safe; two or more are not. A one-layer test, or a check of the mask entry (head tokens, stage token)
# alone, would pass this mask.

# %% [markdown]
# ## Exercise 2: does the two-hop path leak after training?
#
# A path existing does not mean training will use it. Train the two-hop model as the chapter trained the others and
# give it a wrong stage.

# %%
device = "cuda" if torch.cuda.is_available() else "cpu"
data = load_libero_goal()
data = {k: (v if k == "meta" else np.asarray(v)) for k, v in data.items()}
tokenizer = InstructionTokenizer(data["meta"]["instructions"])
cfg = MiniVLAConfig(vocab=len(tokenizer))
train_eps, val_eps = split_episodes(episode_tasks(data))
train_s = ChunkSampler(data, train_eps, cfg.horizon, tokenizer)
val_s = ChunkSampler(data, val_eps, cfg.horizon, tokenizer, stats=train_s.stats)
labels = stage_labels(data, 4)
idx, wrong = val_s.index, (stage_labels(data, 4) + 2) % 4

makers = {"block mask": lambda: MiniVLAStageHead(cfg, isolate=True),
          "no mask": lambda: MiniVLAStageHead(cfg, isolate=False),
          "two-hop leak": lambda: TwoHopLeak(cfg)}
models = {name: train(make, data, train_s, labels, 3000, 64, 0, device, log_every=1000)[0]
          for name, make in makers.items()}

for name, model in models.items():
    pred_true, _ = open_loop(model, data, val_s, labels, idx, labels, device)
    pred_wrong, _ = open_loop(model, data, val_s, labels, idx, wrong, device)
    print(f"{name:13s} held-out stage accuracy: true input {(pred_true == labels[idx]).mean():.1%}, wrong input "
          f"{(pred_wrong == labels[idx]).mean():.1%} (copies it {(pred_wrong == wrong[idx]).mean():.1%})")

# %% [markdown]
# The two-hop path is used, but not as a copy. With the true stage the two-hop head beats the masked one by about ten
# points, which it can only do by reading the stage; given a wrong stage it barely copies it and falls to a little
# below the masked head. Two layers of attention through a state token pass a weak, mixed signal, so the head learns to use the stage
# as a hint next to the images. That makes this leak harder to see than the direct one: the wrong-input test that
# exposes the direct leak almost passes here, and only the comparison with an isolated model, or the mask proof,
# reveals it.

# %% [markdown]
# ## Exercise 3: what the leak costs the actions
#
# The chapter scored the stage. The policy acts on the stage it is given, so score the actions too: the one-step chunk
# error on every held-out frame when the stage input is the closed-loop tracker's estimate, next to the error with the
# true stage.

# %%


@torch.no_grad()
def closed_loop_action_error(model):
    tracked = closed_loop(model, data, val_s, val_eps, device)
    stage_input = labels.copy()
    for e, t in zip(val_eps, tracked, strict=True):
        stage_input[data["episode"] == e] = t
    _, err = open_loop(model, data, val_s, labels, idx, stage_input, device)
    return err.mean()


for name, model in models.items():
    _, err_true = open_loop(model, data, val_s, labels, idx, labels, device)
    print(f"{name:13s} action error: true stage {err_true.mean():.3f}, closed-loop stage "
          f"{closed_loop_action_error(model):.3f}")

# %% [markdown]
# The mask costs nothing with the true stage (all three action errors are within noise of each other; one seed) and
# matters in closed loop: the leaking model acts on a stage that lags behind, and its actions get much worse; the
# two-hop model lies in between. The masked model's closed-loop error is barely above its teacher-forced one, because
# its stage head, and therefore the tracker, is as good at run time as in training.

