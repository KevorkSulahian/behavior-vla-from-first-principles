"""GeCO reproduction (NeurIPS 2026, arXiv 2603.17834, Table 5): planning-level OOD detection metrics.

Inputs are the per-planning-call scores written by experiments/lerobot/eval_variant.py (--geco / --fm-score) to
<run>/eval_<suite>/ood_scores.json. ID = libero_goal (the training suite), OOD = libero_spatial.

Protocol (App. D), with our choices where the paper is silent, marked (ours):
  * J = 20 planning calls sampled at random per episode (all calls if fewer, ours), seed fixed. Short episodes
    therefore contribute fewer calls; auroc_equal_weight gives every episode the same total weight instead (ours).
  * AUROC over all sampled calls, OOD = positive class, higher score = more OOD.
  * Operating point: the threshold whose ID retention ("TPR" in the paper) is closest to 0.90; report the fraction of
    OOD calls flagged ("TNR" in the paper). The same rule is applied to the baseline (ours: the paper does not say).
  * 95% interval: bootstrap over EPISODES (calls inside an episode are correlated), 2000 resamples, with the J-call
    subsample redrawn in every resample (ours).
  * Online filters (moving average, leaky bucket) run over the residuals r_k of the refinement steps INSIDE one
    planning call (App. D); an episode stops at the first planning call that triggers. Time Saved = 1 - t_report /
    T_total on OOD episodes, t_report = env step of that call; T_total = the episode horizon (paper: 300; LIBERO-Spatial
    in LeRobot: 280); a never-triggered episode counts t_report = T_total (ours).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def auroc(neg: np.ndarray, pos: np.ndarray) -> float:
    """P(score_pos > score_neg) + 0.5 P(tie): the Mann-Whitney form of the area under the ROC curve."""
    neg, pos = np.asarray(neg, float), np.asarray(pos, float)
    allv = np.concatenate([neg, pos])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):  # average ranks over ties
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    r_pos = ranks[len(neg):].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def auroc_weighted(neg, pos, w_neg, w_pos) -> float:
    """Weighted Mann-Whitney AUROC: sum over (pos, neg) pairs of w_pos w_neg [s_pos > s_neg] (+ half for ties)."""
    neg, pos = np.asarray(neg, float), np.asarray(pos, float)
    w_neg, w_pos = np.asarray(w_neg, float), np.asarray(w_pos, float)
    o = np.argsort(neg, kind="mergesort")
    sn, cw = neg[o], np.concatenate([[0.0], np.cumsum(w_neg[o])])
    below = cw[np.searchsorted(sn, pos, side="left")]
    equal = cw[np.searchsorted(sn, pos, side="right")] - below
    return float((w_pos * (below + 0.5 * equal)).sum() / (w_pos.sum() * w_neg.sum()))


def operating_point(neg: np.ndarray, pos: np.ndarray, target_keep: float = 0.90) -> dict:
    """Threshold θ (flag if score > θ) whose ID retention is closest to target_keep; returns θ, keep, flag."""
    neg, pos = np.asarray(neg, float), np.asarray(pos, float)
    cands = np.unique(np.concatenate([neg, pos]))
    keep = np.searchsorted(np.sort(neg), cands, side="right") / len(neg)  # fraction of ID with score <= θ
    k = int(np.abs(keep - target_keep).argmin())
    th = float(cands[k])
    return {"threshold": th, "id_kept": float((neg <= th).mean()), "ood_flagged": float((pos > th).mean())}


def load_scores(path: Path) -> tuple[str, list[np.ndarray]]:
    """Per-episode score sequences (the first score column) from one ood_scores.json."""
    d = json.loads(Path(path).read_text())
    calls = [c for c in d["calls"] if c[0] >= 0]  # calls before the first reset() are not part of an episode
    eps: dict[int, list[float]] = {}
    for c in calls:
        eps.setdefault(int(c[0]), []).append(float(c[1]))
    return d["kind"], [np.asarray(eps[k]) for k in sorted(eps)]


def load_step_norms(path: Path) -> list[list[np.ndarray]] | None:
    """Per episode, per planning call: the residual norm after every refinement step (GeCO runs that recorded it)."""
    d = json.loads(Path(path).read_text())
    calls = [c for c in d["calls"] if c[0] >= 0]
    if not calls or len(calls[0]) < 4:
        return None
    eps: dict[int, list[np.ndarray]] = {}
    for c in calls:
        eps.setdefault(int(c[0]), []).append(np.asarray(c[3], float))
    return [eps[k] for k in sorted(eps)]


def sample_calls(episodes: list[np.ndarray], J: int = 20, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [e if len(e) <= J else e[np.sort(rng.choice(len(e), J, replace=False))] for e in episodes]


def _equal_weight(eps):
    return np.concatenate(eps), np.concatenate([np.full(len(e), 1.0 / len(e)) for e in eps])


def detection_table(id_eps: list[np.ndarray], ood_eps: list[np.ndarray], J: int = 20, n_boot: int = 2000,
                    seed: int = 0) -> dict:
    """AUROC on J sampled calls per episode (+ episode-bootstrap 95% CI, subsample redrawn each time), the 90%-retention
    operating point, and the equal-weight-per-episode AUROC over all calls (+ CI)."""
    ids, oods = sample_calls(id_eps, J, seed), sample_calls(ood_eps, J, seed + 1)
    neg, pos = np.concatenate(ids), np.concatenate(oods)
    (an, wn), (ap, wp) = _equal_weight(id_eps), _equal_weight(ood_eps)
    out = {"auroc": auroc(neg, pos), "auroc_equal_weight": auroc_weighted(an, ap, wn, wp),
           "n_id_calls": len(neg), "n_ood_calls": len(pos), "n_id_episodes": len(ids), "n_ood_episodes": len(oods),
           **operating_point(neg, pos)}
    rng = np.random.default_rng(seed + 2)
    boots, boots_eq = [], []
    for _ in range(n_boot):
        bi = [id_eps[i] for i in rng.integers(0, len(id_eps), len(id_eps))]
        bo = [ood_eps[i] for i in rng.integers(0, len(ood_eps), len(ood_eps))]
        si, so = sample_calls(bi, J, int(rng.integers(1 << 30))), sample_calls(bo, J, int(rng.integers(1 << 30)))
        boots.append(auroc(np.concatenate(si), np.concatenate(so)))
        (bn, bwn), (bp, bwp) = _equal_weight(bi), _equal_weight(bo)
        boots_eq.append(auroc_weighted(bn, bp, bwn, bwp))
    out["auroc_ci95"] = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))
    out["auroc_equal_weight_ci95"] = (float(np.percentile(boots_eq, 2.5)), float(np.percentile(boots_eq, 97.5)))
    return out


def time_saved(eps_steps: list[list[np.ndarray]], rule, exec_steps: int = 10, T_total: int = 280) -> dict:
    """App. D online use. eps_steps: per episode, per planning call, the residuals r_k of that call's refinement steps.
    rule(r) -> index or None flags a call; planning call j happens at env step j * exec_steps, and the episode stops at
    the first flagged call. Returns mean Time Saved and the fraction of episodes stopped."""
    saved, n_flag = [], 0
    for calls in eps_steps:
        j = next((j for j, r in enumerate(calls) if rule(r) is not None), None)
        t = T_total if j is None else min(T_total, j * exec_steps)
        n_flag += j is not None
        saved.append(1.0 - t / T_total)
    return {"time_saved": float(np.mean(saved)) if saved else float("nan"),
            "episodes_flagged": n_flag / max(1, len(eps_steps))}


# ---- Calibrated online filters (Table 5's "Moving Avg" and "Leaky Bucket" rows) --------------------------------------
# App. D fixes absolute thresholds, (τ_ma, τ, λ, B) = (0.6, 0.5, 0, 0.7), for residual norms on the paper's scale. Our
# residuals live on another scale (a 50 x 7 chunk), so those thresholds flag every call. To keep the filters' shape and
# move only their scale, each filter is turned into one scalar per planning call whose threshold can be calibrated with
# the paper's own operating-point rule (keep ≈ 90% of ID calls):
#   * moving average (w = 5): flag iff max_k mean(r_{k-w+1..k}) > θ, so the scalar is that maximum (ours: for k < w
#     the mean of what exists);
#   * leaky bucket with the paper's λ = 0 and B/τ = 0.7/0.5: scale both by c (τ = 0.5c, B = 0.7c). With λ = 0 the bucket
#     only fills, b_K = Σ_k (r_k - 0.5c)+, and it triggers iff Σ_k (r_k - 0.5c)+ ≥ 0.7c. The left side falls and the
#     right side rises with c, so there is one crossing c*; the call triggers at scale c iff c ≤ c*. The scalar is c*.
# The residuals are r_1..r_K, the norms after each refinement step (App. D: {r_k}_{k=1}^K); r_0 at the initial noise is
# dropped (ours: the paper's indexing is the only guide).

def ma_stat(r, w: int = 5) -> float:
    """Largest moving average (window w, the mean of what exists for k < w) of the step residuals of one call."""
    r = np.asarray(r, float)
    return float(max(r[max(0, k - w + 1):k + 1].mean() for k in range(len(r))))


def lb_stat(r, tau: float = 0.5, cap: float = 0.7, iters: int = 80) -> float:
    """The largest common scale c of (τ, B) at which the paper's λ = 0 leaky bucket still triggers on these residuals."""
    r = np.asarray(r, float)
    f = lambda c: np.clip(r - tau * c, 0, None).sum() - cap * c  # noqa: E731  decreasing in c, f(0) = Σ r ≥ 0
    lo, hi = 0.0, 2.0 * max(float(r.max()), 1e-12) / tau + 1.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) >= 0 else (lo, mid)
    return lo


def moving_average_over_calls(scores, w: int = 5) -> np.ndarray:
    """Causal moving average over the planning calls of one episode (ours: the paper's 'Baseline (Moving Avg)' is not
    defined; its baseline has one scalar per call, so the only sequence to average is the calls themselves)."""
    s = np.asarray(scores, float)
    return np.array([s[max(0, j - w + 1):j + 1].mean() for j in range(len(s))])


def stop_time_saved(eps_scores: list[np.ndarray], threshold: float, exec_steps: int = 10,
                    T_total: int = 280) -> dict:
    """Early reporting on per-call scalars: an episode stops at the first call whose score exceeds threshold (call j at
    env step j * exec_steps). Returns mean Time Saved and the fraction of episodes stopped."""
    saved, n = [], 0
    for s in eps_scores:
        hit = np.flatnonzero(np.asarray(s) > threshold)
        t = T_total if len(hit) == 0 else min(T_total, int(hit[0]) * exec_steps)
        n += len(hit) > 0
        saved.append(1.0 - t / T_total)
    return {"time_saved": float(np.mean(saved)), "episodes_stopped": n / max(1, len(eps_scores))}


def filter_table(id_eps: list[np.ndarray], ood_eps: list[np.ndarray], J: int = 20, seed: int = 0,
                 exec_steps: int = 10, T_total: int = 280) -> dict:
    """One detector's Table 5 row from per-call scalars: AUROC on J sampled calls per episode, the operating point
    (≈ 90% of sampled ID calls kept), and, at that threshold, Time Saved on OOD episodes and the fraction of ID episodes
    wrongly stopped (every call of every episode, in order)."""
    neg, pos = np.concatenate(sample_calls(id_eps, J, seed)), np.concatenate(sample_calls(ood_eps, J, seed + 1))
    op = operating_point(neg, pos)
    ts = stop_time_saved(ood_eps, op["threshold"], exec_steps, T_total)
    wrong = stop_time_saved(id_eps, op["threshold"], exec_steps, T_total)["episodes_stopped"]
    return {"auroc": auroc(neg, pos), "tnr_ood_flagged": op["ood_flagged"], "tpr_id_kept": op["id_kept"],
            "threshold": op["threshold"], "time_saved": ts["time_saved"], "ood_episodes_stopped": ts["episodes_stopped"],
            "id_episodes_wrongly_stopped": wrong}
