"""Faster versions of lu_nopivot (exercise 7, task 2b): same L and U, fewer Python loops."""
import numpy as np
from scipy.linalg import solve_triangular


def lu_rows(A):
    """j loop replaced: one row operation is one NumPy call, N^2/2 calls in total."""
    n = A.shape[0]
    U = np.array(A, dtype=float)
    L = np.eye(n)
    for k in range(n - 1):
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]
            U[i, k:] -= L[i, k] * U[k, k:]
    return L, U


def lu_outer(A):
    """i and j loop replaced: one rank-1 update of the remaining block per pivot, N calls in total."""
    n = A.shape[0]
    U = np.array(A, dtype=float)
    L = np.eye(n)
    for k in range(n - 1):
        L[k+1:, k] = U[k+1:, k] / U[k, k]
        U[k+1:, k:] -= np.outer(L[k+1:, k], U[k, k:])
    return L, U


def lu_block(A, nb=64):
    """Eliminate nb columns at once; the rest is updated with one matrix product per block."""
    n = A.shape[0]
    U = np.array(A, dtype=float)
    L = np.eye(n)
    for k in range(0, n, nb):
        p, r = slice(k, k + nb), slice(k + nb, n)
        L[p, p], U[p, p] = lu_outer(U[p, p])
        U[p, r] = solve_triangular(L[p, p], U[p, r], lower=True, unit_diagonal=True)
        L[r, p] = solve_triangular(U[p, p], U[r, p].T, trans="T").T       # L21 U11 = A21
        U[r, r] -= L[r, p] @ U[p, r]
        U[r, p] = 0
    return L, U
