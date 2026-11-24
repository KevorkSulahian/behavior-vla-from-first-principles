import numpy as np

from behavior_course.inpainting.correlated import correction_matrix as ref
from behavior_course.math.cholesky import temporal_ar1_correlation


def test_c(ex):
    S = temporal_ar1_correlation(8, 0.9); O, U = np.arange(3), np.arange(3, 8)
    assert np.allclose(ex('ex22_inpaint').correction_matrix(S, O, U), ref(S, O, U))
