"""Chapter 11 as one script: fit the FAST tokenizer on LIBERO-Goal training chunks, report it, and save it.

Fits `minivla.ch11.FASTTokenizer` (quantile map, DCT, scale-and-round, frequency-first flattening, byte-pair encoding)
on action chunks from the training episodes of chapter 10's split, measures tokens per chunk and the round-trip error
on held-out episodes, and saves the fitted tokenizer for chapter 20's auxiliary loss.

  python3 code/ch11/fit_fast_tokenizer.py                       # horizon 16, scale 10, vocabulary 1024
  python3 code/ch11/fit_fast_tokenizer.py --scale 20 --vocab 512
"""
import argparse
import pickle
from pathlib import Path

import numpy as np

from minivla.ch09 import default_data_root, load_libero_goal
from minivla.ch10 import episode_tasks, split_episodes
from minivla.ch11 import FASTTokenizer, action_chunks

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--horizon", type=int, default=16)
    ap.add_argument("--scale", type=float, default=10.0)
    ap.add_argument("--vocab", type=int, default=1024)
    ap.add_argument("--fit-chunks", type=int, default=3000)
    ap.add_argument("--out", default=str(ROOT / "data/minivla/fast_tokenizer.pkl"))
    a = ap.parse_args()
    if not default_data_root().exists():
        raise SystemExit("LIBERO-Goal cache not found: run python3 code/data/prepare_libero_goal.py first")
    data = load_libero_goal()
    train_eps, val_eps = split_episodes(episode_tasks(data))
    tok = FASTTokenizer(a.horizon, 7, a.scale, a.vocab).fit(action_chunks(data, train_eps, a.horizon, a.fit_chunks))
    held = action_chunks(data, val_eps, a.horizon, 500, seed=1)
    lengths = np.array([len(tok.encode(c)) for c in held])
    err = np.array([np.abs(tok.decode(tok.encode(c)) - c).max(0) for c in held]).mean(0)
    print(f"{len(tok.bpe.merges)} merges; held-out chunks: {lengths.mean():.1f} tokens on average "
          f"(range {lengths.min()}-{lengths.max()}) for {a.horizon * 7} values")
    print("largest round-trip error per dimension (mean over chunks):", np.round(err, 3).tolist())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "wb") as f:
        pickle.dump(tok, f)
    print("saved", a.out)


if __name__ == "__main__":
    main()
