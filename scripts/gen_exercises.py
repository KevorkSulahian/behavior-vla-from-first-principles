"""Generate exercise files (starter / solution / hints / public tests) for Modules 07-35.

Each spec: name, signature+docstring (starter), solution body, hint text, test body.
Run: uv run python scripts/gen_exercises.py   (idempotent; never overwrites a starter a learner edited
unless --force).
"""

import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "exercises"
FORCE = "--force" in sys.argv

SPECS = [
 ("ex07_grad", "import numpy as np\n\n\ndef numerical_grad(f, x, h=1e-5):\n    \"\"\"Central-difference gradient of scalar f at vector x.\"\"\"\n",
  "    x = np.asarray(x, float)\n    g = np.zeros_like(x)\n    for i in range(len(x)):\n        e = np.zeros_like(x); e[i] = h\n        g[i] = (f(x + e) - f(x - e)) / (2 * h)\n    return g\n",
  "Perturb one coordinate at a time by ±h; divide the difference by 2h.",
  "import numpy as np\n\ndef test_grad(ex):\n    g = ex('ex07_grad').numerical_grad(lambda x: (x ** 2).sum() + 3 * x[0], [1.0, -2.0])\n    assert np.allclose(g, [5.0, -4.0], atol=1e-6)\n"),
 ("ex08_attention", "import numpy as np\n\n\ndef attention_np(Q, K, V, mask=None):\n    \"\"\"softmax(QK^T/sqrt(d) masked with -inf) @ V. Return (out, weights).\"\"\"\n",
  "    s = Q @ K.T / np.sqrt(Q.shape[-1])\n    if mask is not None:\n        s = np.where(mask, s, -np.inf)\n    s = s - s.max(-1, keepdims=True)\n    w = np.exp(s); w /= w.sum(-1, keepdims=True)\n    return w @ V, w\n",
  "Subtract the row max before exp for stability; masked entries must be exactly 0 after softmax.",
  "import numpy as np\nfrom behavior_course.attention.core import attention_np as ref, causal_mask\n\ndef test_attn(ex):\n    r = np.random.default_rng(0); Q, K, V = r.normal(size=(3, 5, 4))\n    o, w = ex('ex08_attention').attention_np(Q, K, V, causal_mask(5))\n    o2, w2 = ref(Q, K, V, causal_mask(5))\n    assert np.allclose(o, o2) and np.allclose(w, w2)\n"),
 ("ex09_expert", "import numpy as np\n\n\ndef prefix_suffix_mask(n_prefix: int, n_suffix: int) -> np.ndarray:\n    \"\"\"Bool [N,N]: prefix bidirectional among itself, cannot see suffix; suffix sees everything.\"\"\"\n",
  "    n = n_prefix + n_suffix\n    m = np.ones((n, n), bool)\n    m[:n_prefix, n_prefix:] = False\n    return m\n",
  "Start from all True, then block the prefix rows on suffix columns.",
  "import numpy as np\nfrom behavior_course.attention.core import make_attn_mask\n\ndef test_mask(ex):\n    m = ex('ex09_expert').prefix_suffix_mask(3, 2)\n    ref = make_attn_mask(np.ones((1, 5), bool), np.array([0, 0, 0, 1, 0], bool))[0]\n    assert np.array_equal(m, ref)\n"),
 ("ex10_fm", "import torch\n\n\ndef fm_loss(model, a, noise, t, cond=None):\n    \"\"\"PiBehavior convention: x_t = t*noise + (1-t)*a, target u = noise - a, MSE.\"\"\"\n",
  "    x_t = t[:, None] * noise + (1 - t[:, None]) * a\n    return ((model(x_t, t, cond) - (noise - a)) ** 2).mean()\n",
  "t is [B]; broadcast with t[:, None]. The target does not depend on t.",
  "import torch\nfrom behavior_course.flow import fm\n\ndef test_loss(ex):\n    torch.manual_seed(0); m = fm.VelocityMLP(3); a, n, t = torch.randn(8, 3), torch.randn(8, 3), torch.rand(8)\n    assert torch.allclose(ex('ex10_fm').fm_loss(m, a, n, t), fm.fm_loss(m, a, n, t))\n"),
 ("ex11_fast", "import numpy as np\n\n\ndef quantile_normalize(x, q01, q99):\n    \"\"\"Clip to [q01,q99], map to [-1,1] (TokenizeFASTActions).\"\"\"\n",
  "    x = np.clip(x, q01, q99)\n    return 2.0 * (x - q01) / np.maximum(q99 - q01, 1e-6) - 1.0\n",
  "Clip first, then affine-map; guard the denominator.",
  "import numpy as np\n\ndef test_q(ex):\n    f = ex('ex11_fast').quantile_normalize\n    assert np.allclose(f(np.array([-5, 0, 0.5, 5.0]), 0.0, 1.0), [-1, -1, 0, 1])\n"),
 ("ex12_chunks", "import numpy as np\n\n\ndef make_delta_chunks(states, actions, horizon, mask):\n    \"\"\"[T,D],[T,D] -> [T-H+1,H,D]; masked dims minus the CHUNK-START state.\"\"\"\n",
  "    m = np.asarray(mask, bool)\n    out = []\n    for i in range(len(states) - horizon + 1):\n        c = actions[i:i + horizon].copy(); c[:, m] -= states[i, m]; out.append(c)\n    return np.array(out)\n",
  "Every row of chunk i subtracts states[i], not states[i+k].",
  "import numpy as np\nfrom behavior_course.data import actions as A\nfrom behavior_course.robotics.r1pro import DELTA_MASK\n\ndef test_chunks(ex):\n    s, a = A.random_walk_demo(40, 23, np.random.default_rng(1))\n    assert np.allclose(ex('ex12_chunks').make_delta_chunks(s, a, 30, DELTA_MASK), A.make_delta_chunks(s, a, 30))\n"),
 ("ex13_taskemb", "import numpy as np\n\n\ndef lookup_via_onehot(E, tau):\n    \"\"\"Return E[tau] computed as onehot(tau) @ E.\"\"\"\n",
  "    oh = np.zeros(E.shape[0]); oh[tau] = 1.0\n    return oh @ E\n",
  "A one-hot row vector times the table selects one row.",
  "import numpy as np\n\ndef test_lookup(ex):\n    E = np.arange(12.0).reshape(4, 3)\n    assert np.allclose(ex('ex13_taskemb').lookup_via_onehot(E, 2), E[2])\n"),
 ("ex14_tracker", "import numpy as np\nfrom collections import deque\nfrom behavior_course.robotics.r1pro import TASK_NUM_STAGES\n\n\nclass Tracker:\n    def __init__(self, task_id):\n        self.task_id, self.current_stage, self.history = task_id, 0, deque(maxlen=3)\n\n    def update(self, logits) -> int:\n        \"\"\"Implement the pinned voting rules (advance >=2/3, skip 3/3 on s+2 -> s+1, back 3/3 on s-1).\"\"\"\n",
  "        mx = TASK_NUM_STAGES[self.task_id] - 1\n        self.history.append(min(int(np.argmax(logits)), mx))\n        if len(self.history) == 3 and self.current_stage + 1 <= mx:\n            s = self.current_stage; h = list(self.history)\n            if sum(p == s + 1 for p in h) >= 2 or all(p == s + 2 for p in h):\n                self.current_stage = s + 1; self.history.clear()\n            elif all(p == s - 1 for p in h) and s > 0:\n                self.current_stage = s - 1; self.history.clear()\n        return self.current_stage\n",
  "Only act when the history is full AND s+1 is a valid stage. Clear history after any move.",
  "import numpy as np\nfrom behavior_course.system2.tracker import StageTracker\n\ndef test_tracker(ex):\n    r = np.random.default_rng(0)\n    for task in (0, 2, 40):\n        a, b = ex('ex14_tracker').Tracker(task), StageTracker(task)\n        for _ in range(200):\n            lg = r.normal(size=15); lg[r.integers(0, 15)] += 3\n            assert a.update(lg) == b.update(lg)\n"),
 ("ex15_mask", "import numpy as np\nfrom behavior_course.attention.core import make_attn_mask\n\n\ndef stage_can_see_base(ar):\n    \"\"\"Given the PiBehavior prefix ar_mask (image..., base, stage x4, state...), return\n    (base_can_see_stage, stage_can_see_base).\"\"\"\n",
  "    m = make_attn_mask(np.ones((1, len(ar)), bool), np.asarray(ar, bool))[0]\n    b = list(ar).index(True) - 1\n    st = b + 1\n    return bool(m[b, st]), bool(m[st, b])\n",
  "The base token is the one just before the first True in ar_mask.",
  "from behavior_course.attention.core import pibehavior_layout\n\ndef test_iso(ex):\n    g, ar, p = pibehavior_layout(with_fast=False)\n    assert ex('ex15_mask').stage_can_see_base(list(ar[:p])) == (False, True)\n"),
 ("ex16_gripper", "import numpy as np\n\n\ndef always_open_fix(state, actions, side_idx, closed_thr=-0.98):\n    \"\"\"If state[side_idx] < thr: return tile(state) with that gripper set to 1.0, else actions.\"\"\"\n",
  "    if state[side_idx] < closed_thr:\n        out = np.tile(state, (actions.shape[0], 1)); out[:, side_idx] = 1.0\n        return out\n    return actions\n",
  "The production rule replaces the WHOLE chunk with the current state.",
  "import numpy as np\n\ndef test_fix(ex):\n    s = np.zeros(23); s[14] = -1; a = np.ones((30, 23))\n    o = ex('ex16_gripper').always_open_fix(s, a, 14)\n    assert np.all(o[:, 14] == 1) and np.allclose(o[:, :14], 0)\n    assert ex('ex16_gripper').always_open_fix(np.zeros(23), a, 14) is a\n"),
 ("ex17_shortcut", "import numpy as np\n\n\ndef shortcut_error(a, eps, t):\n    \"\"\"a, eps: [N,H]. x_t = t*eps+(1-t)a; estimate a by chunk-mean(x_t)/(1-t); return MSE.\"\"\"\n",
  "    x = t * eps + (1 - t) * a\n    est = np.repeat(x.mean(1, keepdims=True), a.shape[1], 1) / (1 - t)\n    return float(((est - a) ** 2).mean())\n",
  "With a nearly constant a and white eps, the mean averages the noise away.",
  "import numpy as np\n\ndef test_sc(ex):\n    r = np.random.default_rng(0); a = np.repeat(r.normal(size=(2000, 1)), 30, 1)\n    e_w = ex('ex17_shortcut').shortcut_error(a, r.normal(size=(2000, 30)), 0.5)\n    e_c = ex('ex17_shortcut').shortcut_error(a, np.repeat(r.normal(size=(2000, 1)), 30, 1), 0.5)\n    assert e_w < 0.05 and e_c > 0.8\n"),
 ("ex18_kvmix", "import torch\n\n\ndef kv_mix(W, b, cache):\n    \"\"\"W [L,L], b [L,H,Dh], cache [L,B,T,H,Dh] -> mixed cache (einsum 'ds,sbtkh->dbtkh').\"\"\"\n",
  "    return torch.einsum('ds,sbtkh->dbtkh', W, cache) + b[:, None, None]\n",
  "Broadcast the bias over batch and time with [:, None, None].",
  "import torch\n\ndef test_mix(ex):\n    c = torch.randn(4, 2, 3, 1, 5)\n    assert torch.equal(ex('ex18_kvmix').kv_mix(torch.eye(4), torch.zeros(4, 1, 5), c), c)\n"),
 ("ex19_variance", "import numpy as np\n\n\ndef var_of_mean(sigma2, K):\n    \"\"\"Variance of the mean of K iid draws with variance sigma2.\"\"\"\n",
  "    return sigma2 / K\n", "Var(sum)/K^2 with Var(sum)=K sigma2.",
  "def test_v(ex):\n    assert ex('ex19_variance').var_of_mean(2.0, 15) == 2.0 / 15\n"),
 ("ex20_loss", "def total_loss(l_act, l_stage, l_fast, ws=0.1, wf=0.05):\n    \"\"\"PiBehavior total loss (shipped weights).\"\"\"\n",
  "    return l_act + ws * l_stage + wf * l_fast\n", "Action loss has weight 1.",
  "import pytest\n\ndef test_l(ex):\n    assert ex('ex20_loss').total_loss(0.4, 0.3, 2.0) == pytest.approx(0.53)\n"),
 ("ex21_jump", "import numpy as np\n\n\ndef boundary_jumps(executed_chunks):\n    \"\"\"List of [E,D] executed chunks -> norms of (first of next - last of previous).\"\"\"\n",
  "    return [float(np.linalg.norm(b[0] - a[-1])) for a, b in zip(executed_chunks, executed_chunks[1:], strict=False)]\n",
  "Pair consecutive chunks with zip(c, c[1:]).",
  "import numpy as np\n\ndef test_j(ex):\n    c = [np.zeros((3, 2)), np.ones((3, 2))]\n    assert np.isclose(ex('ex21_jump').boundary_jumps(c)[0], np.sqrt(2))\n"),
 ("ex22_inpaint", "import numpy as np\nfrom scipy.linalg import solve\n\n\ndef correction_matrix(Sigma, O, U):\n    \"\"\"Sigma_UO Sigma_OO^-1 via a PD solve with ridge 1e-6*max(mean diag,1).\"\"\"\n",
  "    S_OO = Sigma[np.ix_(O, O)]; S_UO = Sigma[np.ix_(U, O)]\n    eps = 1e-6 * max(float(np.mean(np.diag(S_OO))), 1.0)\n    return solve(S_OO + eps * np.eye(len(O)), S_UO.T, assume_a='pos').T\n",
  "Solve (S_OO) X = S_UO^T, then transpose X.",
  "import numpy as np\nfrom behavior_course.inpainting.correlated import correction_matrix as ref\nfrom behavior_course.math.cholesky import temporal_ar1_correlation\n\ndef test_c(ex):\n    S = temporal_ar1_correlation(8, 0.9); O, U = np.arange(3), np.arange(3, 8)\n    assert np.allclose(ex('ex22_inpaint').correction_matrix(S, O, U), ref(S, O, U))\n"),
 ("ex23_compress", "import numpy as np\n\n\ndef compress(actions, n_exec=26, n_steps=20):\n    \"\"\"Cubic-resample first n_exec actions to n_steps; scale dims 0:3 by n_exec/n_steps.\"\"\"\n",
  "    from scipy.interpolate import interp1d\n    a = actions[:n_exec]\n    src, dst = np.linspace(0, n_exec - 1, n_exec), np.linspace(0, n_exec - 1, n_steps)\n    out = np.stack([interp1d(src, a[:, d], kind='cubic')(dst) for d in range(a.shape[1])], 1)\n    out[:, :3] *= n_exec / n_steps\n    return out\n",
  "Only base velocities (0:3) are scaled.",
  "import numpy as np\nfrom behavior_course.inpainting.correlated import compress as ref\n\ndef test_c(ex):\n    a = np.random.default_rng(0).normal(size=(30, 23))\n    assert np.allclose(ex('ex23_compress').compress(a), ref(a))\n"),
 ("ex31_qscore", "def q_score(episodes):\n    \"\"\"episodes: list of dict(task, satisfied, total) -> (q_score, binary_success),\n    averaging per task first, then over tasks.\"\"\"\n",
  "    from collections import defaultdict\n    per = defaultdict(list)\n    for e in episodes:\n        per[e['task']].append(e['satisfied'] / e['total'])\n    q = sum(sum(v) / len(v) for v in per.values()) / len(per)\n    b = sum(sum(x == 1.0 for x in v) / len(v) for v in per.values()) / len(per)\n    return q, b\n",
  "Average within a task first; tasks with more episodes must not get more weight.",
  "import pytest\n\ndef test_q(ex):\n    e = [dict(task='a', satisfied=1, total=1), dict(task='a', satisfied=0, total=1), dict(task='b', satisfied=2, total=4)]\n    q, b = ex('ex31_qscore').q_score(e)\n    assert q == pytest.approx((0.5 + 0.5) / 2) and b == pytest.approx(0.25)\n"),
]

for name, sig, sol, hint, test in SPECS:
    num = name.split("_")[0][2:]
    starter = ROOT / "starter" / f"{name}.py"
    if FORCE or not starter.exists():
        starter.write_text(sig + "    raise NotImplementedError  # TODO\n")
    (ROOT / "solutions" / f"{name}.py").write_text(sig + sol)
    (ROOT / "hints" / f"ex{num}.md").write_text(hint + "\n")
    (ROOT / "tests" / f"test_ex{num}.py").write_text(textwrap.dedent(test))
print(len(SPECS), "exercises generated")
