"""Execute original pinned function bodies and compare with Track A re-implementations."""
import types

import numpy as np

from behavior_course.attention.core import make_attn_mask, pibehavior_full_mask, pibehavior_layout
from behavior_course.data.actions import normalize
from behavior_course.data.upstream_exec import function_source, load_function
from behavior_course.inpainting.correlated import interpolate_actions


def test_make_attn_mask_matches_openpi(upstream):
    orig = load_function(upstream / "openpi/src/openpi/models/pi0.py", "make_attn_mask", jnp=np)
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = int(rng.integers(2, 12))
        im = rng.random((2, n)) > 0.2
        ar = rng.random(n) > 0.6
        assert np.array_equal(orig(im, ar), make_attn_mask(im, ar))


def test_interpolate_matches_wrapper(upstream):
    orig = load_function(upstream / "src/b1k/shared/eval_b1k_wrapper.py", "_interpolate_actions", "B1KPolicyWrapper", np=np)
    a = np.random.default_rng(1).normal(size=(26, 23))
    assert np.allclose(orig(None, a, 20), interpolate_actions(a, 20))


def test_per_timestamp_normalize_matches(upstream):
    orig = load_function(upstream / "src/b1k/transforms_normalize.py", "_normalize", "NormalizeWithPerTimestamp", NormStats=object)
    rng = np.random.default_rng(2)
    x = rng.normal(size=(30, 32)); mu = rng.normal(size=(30, 32)); sd = rng.random((30, 32))
    stats = types.SimpleNamespace(per_timestamp_mean=mu, per_timestamp_std=sd, mean=None, std=None)
    assert np.allclose(orig(types.SimpleNamespace(use_per_timestamp=True), x, stats), normalize(x, mu, sd))


def test_kv_einsum_string(upstream):
    src = function_source(upstream / "src/b1k/models/pi_behavior.py", "__call__", "KVCacheTransform")
    assert src.count("'ds,sbtkh->dbtkh'") == 2


def test_prefix_ar_mask_pattern_in_source(upstream):
    src = (upstream / "src/b1k/models/pi_behavior.py").read_text()
    assert "ar_mask += [False] + [True, False, False, False]" in src
    assert "ar_mask += [True] * shifted_tokens.shape[1]" in src
    assert "ar_mask += [True] + ([False] * (self.action_horizon - 1))" in src
    g, ar, p = pibehavior_layout()
    assert pibehavior_full_mask(g, ar, p).shape == (len(g), len(g))


def test_correction_rules_behaviour(upstream):
    from behavior_course.system2.gripper import load_production_rules
    R = load_production_rules(upstream)
    state = np.zeros(23); state[14] = -1.0  # left gripper fully closed
    acts = np.random.default_rng(0).normal(size=(30, 23))
    out, stage = R.apply_correction_rules(1, 3, state, acts)       # task 1: always-open left
    assert stage == 3 and np.all(out[:, 14] == 1.0) and np.allclose(out[:, :14], 0)
    out, stage = R.apply_correction_rules(0, 4, np.zeros(23), acts)  # radio stage 4 -> 2 always
    assert stage == 2
    out, stage = R.apply_correction_rules(38, 0, np.r_[np.zeros(22), -1.0], acts)  # spraying: right allowed
    assert stage == 0 and np.allclose(out, acts)
