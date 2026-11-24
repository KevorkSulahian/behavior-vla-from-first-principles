"""Module 04 — linear algebra primitives, written out longhand.

Status: TOY_ANALOGUE. Nothing here is PiBehavior code; it is the vocabulary needed to
read it (e.g. the einsum 'ds,sbtkh->dbtkh' in KVCacheTransform is a matrix product
over the layer axis — see Module 18).
"""

from __future__ import annotations

import numpy as np


def dot_manual(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"length mismatch {len(a)} vs {len(b)}")
    return sum(x * y for x, y in zip(a, b, strict=True))


def matmul_manual(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    """C[i][j] = dot(row i of A, column j of B). Shapes [m,k] @ [k,n] -> [m,n]."""
    m, k = len(A), len(A[0])
    k2, n = len(B), len(B[0])
    if k != k2:
        raise ValueError(f"inner dimensions differ: [{m},{k}] @ [{k2},{n}]")
    return [[dot_manual(A[i], [B[r][j] for r in range(k)]) for j in range(n)] for i in range(m)]


def matmul_trace(A: np.ndarray, B: np.ndarray) -> list[dict]:
    """Return every (i, j, terms, result) step of A @ B — used by the interactive figure."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    steps = []
    for i in range(A.shape[0]):
        for j in range(B.shape[1]):
            terms = [(A[i, r], B[r, j]) for r in range(A.shape[1])]
            steps.append({"i": i, "j": j, "terms": terms, "value": float(sum(a * b for a, b in terms))})
    return steps


def is_symmetric(M: np.ndarray, tol: float = 1e-10) -> bool:
    M = np.asarray(M, float)
    return M.shape[0] == M.shape[1] and bool(np.allclose(M, M.T, atol=tol))


def is_positive_definite(M: np.ndarray, tol: float = 0.0) -> bool:
    """Symmetric and every eigenvalue > tol. (eigvalsh assumes symmetry, so check it first.)"""
    if not is_symmetric(M):
        return False
    return bool(np.linalg.eigvalsh(np.asarray(M, float)).min() > tol)


def rotation_2d(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])
