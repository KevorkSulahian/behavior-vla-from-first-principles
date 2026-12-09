# %% [markdown]
# # Chapter 20: exercise solutions (MiniVLA)
#
# The exercise trains MiniVLAFAST for 3,000 steps per weight with the paired loop of chapter 17 (one seed), reusing
# the pieces of `fast_aux.py`, so it needs the LIBERO-Goal cache and, realistically, a GPU.

# %%
import sys

import numpy as np
import torch

from behavior_course.data.provenance import REPO_ROOT
from behavior_course.viz import lab
from minivla.ch09 import InstructionTokenizer, MiniVLAConfig, load_libero_goal
from minivla.ch10 import ChunkSampler, episode_tasks, split_episodes
from minivla.ch11 import FASTTokenizer, action_chunks
from minivla.ch17 import train_short
from minivla.ch20 import MiniVLAFAST, fast_aux_loss, fast_token_table

sys.path.insert(0, str(REPO_ROOT / "code/ch20"))
from fast_aux import MAX_TOKENS, TokenSampler, all_chunks, evaluate, shared_vlm_cosine  # noqa: E402

device = "cuda" if torch.cuda.is_available() else "cpu"
data = load_libero_goal()
data = {k: (v if k == "meta" else np.asarray(v)) for k, v in data.items()}
tokenizer = InstructionTokenizer(data["meta"]["instructions"])
cfg = MiniVLAConfig(vocab=len(tokenizer))
train_eps, val_eps = split_episodes(episode_tasks(data))
train = ChunkSampler(data, train_eps, cfg.horizon, tokenizer)
val = ChunkSampler(data, val_eps, cfg.horizon, tokenizer, stats=train.stats)
fast = FASTTokenizer(cfg.horizon, cfg.action_dim, scale=10, vocab_size=1024).fit(
    action_chunks(data, train_eps, cfg.horizon, 3000, seed=0))
token_table, _ = fast_token_table(fast, all_chunks(data, train), MAX_TOKENS)
token_train = TokenSampler(data, train_eps, cfg.horizon, tokenizer, token_table=token_table)

# %% [markdown]
# ## Exercise: turn the FAST weight up
#
# Weight 0 and 0.05 repeat the chapter's seed-0 runs; 0.5 and 1.0 make the token task as important as the actions.

# %%
results = {}
for weight in (0.0, 0.05, 0.5, 1.0):
    def loss(model, b, eps, t, weight=weight):
        prefix, pmask = model.embed_prefix(b["images"], b["text_ids"], b["text_mask"], b["state"])
        return fast_aux_loss(model, prefix, pmask, b["actions"], b["fast_tokens"], eps, t, weight=weight)[0]

    torch.manual_seed(0)
    model, _ = train_short(MiniVLAFAST(cfg), token_train, steps=3000, seed=0, device=device, loss=loss)
    error, accuracy = evaluate(model, val, val.index, token_table, device)
    model.train()
    rng = np.random.default_rng(7)
    cosines = []
    for k in range(8):
        rows = np.sort(rng.choice(train.index, 64))
        cosines.append(shared_vlm_cosine(model, train.batch(rows, device),
                                         torch.as_tensor(token_table[rows], device=device), device, seed=k))
    results[weight] = (error, accuracy, float(np.mean(cosines)))
    print(f"FAST weight {weight:4.2f}: held-out chunk error {error:.3f}, FAST accuracy {accuracy:.1%}, "
          f"gradient cosine {np.mean(cosines):+.3f}")

# %%
weights = list(results)
lab.lines([str(w) for w in weights], {"held-out chunk error": [results[w][0] for w in weights]}, "FAST weight",
          "held-out chunk error (10 steps)", markers=True)

# %% [markdown]
# Even at weight 1, where the token task counts as much as the actions, the auxiliary loss does not hurt the actions:
# the two gradients stay nearly orthogonal on the shared VLM, so turning one up barely disturbs the other. In this seed
# every weight is a little better than none, but the chapter's second seed showed 0.05 slightly worse, so read the
# differences as noise. FAST accuracy stops near 15% at any weight: 3,000 steps are few for a 1,024-token vocabulary.

