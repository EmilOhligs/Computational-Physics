"""Tests for exercise 7 (LU decomposition)."""
import numpy as np
import pytest

from experiments import epsilon_errors, fit_slope, random_matrix
from lu_fast import lu_block, lu_outer, lu_rows
from my_lu import back_subst, forward_subst, gauss_solve_pivot, lu_nopivot, lu_solve_nopivot


# --- my_lu.py (task 1) against the checks of the notebook ---

def test_my_lu_lecture_example():
    L, U = lu_nopivot(np.array([[1, 2, 3], [1, 1, 1], [3, 3, 1]]))
    assert np.allclose(L, [[1, 0, 0], [1, 1, 0], [3, 3, 1]])
    assert np.allclose(U, [[1, 2, 3], [0, -1, -2], [0, 0, -2]])


def test_my_lu_solves_agree_with_numpy():
    A, b = random_matrix(8), np.arange(8.0)
    x = np.linalg.solve(A, b)
    assert np.allclose(lu_solve_nopivot(*lu_nopivot(A), b), x)
    assert np.allclose(gauss_solve_pivot(A, b), x)
    assert np.allclose(forward_subst(np.tril(A), b), np.linalg.solve(np.tril(A), b))
    assert np.allclose(back_subst(np.triu(A), b), np.linalg.solve(np.triu(A), b))


# --- fast versions (2b) ---

# 1 and 2: no / one elimination step; 64: exactly one block; 65 and 130: incomplete last block
@pytest.mark.parametrize("lu", [lu_rows, lu_outer, lu_block])
@pytest.mark.parametrize("n", [1, 2, 7, 64, 65, 130])
def test_fast_lu_gives_the_same_factors(lu, n):
    A = random_matrix(n)
    L0, U0 = lu_nopivot(A)
    L, U = lu(A)
    np.testing.assert_allclose(L, L0, atol=1e-13)
    np.testing.assert_allclose(U, U0, atol=1e-13 * n)


@pytest.mark.parametrize("lu", [lu_rows, lu_outer, lu_block])
def test_fast_lu_accepts_integers_and_leaves_input_unchanged(lu):
    A = np.array([[1, 2, 3], [1, 1, 1], [3, 3, 1]])
    A0 = A.copy()
    L, U = lu(A)
    assert np.allclose(L, [[1, 0, 0], [1, 1, 0], [3, 3, 1]])
    assert np.allclose(U, [[1, 2, 3], [0, -1, -2], [0, 0, -2]])
    assert np.array_equal(A, A0)


# --- helpers of the experiments ---

def test_fit_slope_finds_the_exponent_of_a_power_law():
    N = np.array([20, 50, 100, 200])
    assert fit_slope(N, 3e-9 * N**3.0) == pytest.approx(3)


def test_epsilon_errors_without_pivoting_grow_until_the_result_is_useless():
    without, _ = epsilon_errors([1e-20, 1e-8, 1e-1])
    assert without[0] == pytest.approx(1)      # x = (0, 1) instead of (1, 1)
    assert 1e-10 < without[1] < 1e-7           # about machine epsilon / eps
    assert without[2] < 1e-14


def test_epsilon_errors_with_pivoting_stay_at_machine_precision():
    _, with_pivot = epsilon_errors(10.0 ** -np.arange(1, 21))
    assert np.all(with_pivot < 1e-15)
