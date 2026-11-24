import numpy as np

from behavior_course.attention.core import attention_np as ref
from behavior_course.attention.core import causal_mask


def test_attn(ex):
    r = np.random.default_rng(0); Q, K, V = r.normal(size=(3, 5, 4))
    o, w = ex('ex08_attention').attention_np(Q, K, V, causal_mask(5))
    o2, w2 = ref(Q, K, V, causal_mask(5))
    assert np.allclose(o, o2) and np.allclose(w, w2)
