"""C-INP-002: padded 960-dim conditioning == 690-dim real conditioning on the real dims."""
import numpy as np

from behavior_course.inpainting.correlated import correction_matrix, index_sets
from behavior_course.math.cholesky import shrink


def test_padding_does_not_change_real_correction(real_corr):
    S960 = shrink(real_corr["Sigma"], 0.5)
    O, U = index_sets(4, 32, 30, 32)
    M960 = correction_matrix(S960, O, U)
    real = [i for i in range(960) if i % 32 < 23]
    S690 = S960[np.ix_(real, real)]
    O2, U2 = index_sets(4, 23, 30, 23)
    M690 = correction_matrix(S690, O2, U2)
    # map rows/cols of the 960 version onto real dims
    rows = [k for k, u in enumerate(U) if u % 32 < 23]
    cols = [k for k, o in enumerate(O) if o % 32 < 23]
    assert np.allclose(M960[np.ix_(rows, cols)], M690, atol=1e-6)
    pad_rows = [k for k, u in enumerate(U) if u % 32 >= 23]
    assert np.abs(M960[pad_rows]).max() < 1e-9
