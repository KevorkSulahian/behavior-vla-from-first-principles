def matmul_manual(A, B):
    if len(A[0]) != len(B):
        raise ValueError("inner dimensions differ")
    return [[sum(A[i][r] * B[r][j] for r in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]
