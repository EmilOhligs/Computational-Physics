"""Tests for exercise 9, task 2 (experiments with steepest descent, CG, GMRES, preconditioners)."""
import numpy as np
import pytest

from experiments import (count_steps, gmres_history, ilu_preconditioner, jacobi_preconditioner,
                         kappa_estimate, loglog_slope, scaled_system, scipy_steps)
from my_cg import poisson_matrix


def poisson(N):
    return poisson_matrix(N), 0.5 / N**2 * np.ones(N - 1)


# --- 2a) cost ---

def test_count_steps_matches_the_notebook():
    assert count_steps("sd", 16) == 946
    assert count_steps("cg", 16) == 8
    assert count_steps("cg", 64) == 32


@pytest.mark.parametrize("N", [64, 256])
def test_kappa_estimate_matches_the_condition_number(N):
    assert kappa_estimate(N) == pytest.approx(np.linalg.cond(poisson_matrix(N)), rel=1e-2)


def test_loglog_slope_of_a_power_law():
    x = np.array([16.0, 32, 64, 128])
    assert loglog_slope(x, 3 * x**2) == pytest.approx(2.0)


# --- 2b) not symmetric: GMRES ---

def test_scaled_system_keeps_the_solution_but_loses_symmetry():
    A, b = poisson(64)
    SA, Sb, s = scaled_system(64, seed=0)
    assert np.all((1 <= s) & (s <= 10))
    assert np.allclose(np.linalg.solve(SA, Sb), np.linalg.solve(A, b))
    assert not np.allclose(SA, SA.T)
    assert np.array_equal(scaled_system(64, seed=0)[2], s)


def test_gmres_without_restart_converges_within_n_steps():
    SA, Sb, _ = scaled_system(64, seed=0)
    hist = gmres_history(SA, Sb, restart=63)
    assert len(hist) <= 63
    assert hist[-1] < 1e-8


def test_gmres_residual_never_grows_without_restart():
    SA, Sb, _ = scaled_system(64, seed=0)
    hist = gmres_history(SA, Sb, restart=63)
    assert np.all(np.diff(hist) <= 1e-12)


def test_restart_20_needs_more_steps_than_no_restart():
    SA, Sb, _ = scaled_system(64, seed=0)
    assert len(gmres_history(SA, Sb, restart=20)) > len(gmres_history(SA, Sb, restart=63))


# --- 2c) preconditioners ---

def test_jacobi_changes_nothing_for_A():
    A, b = poisson(64)
    assert scipy_steps("cg", A, b, M=jacobi_preconditioner(A)) == scipy_steps("cg", A, b)


def test_jacobi_helps_gmres_on_SA():
    SA, Sb, _ = scaled_system(64, seed=0)
    assert scipy_steps("gmres", SA, Sb, M=jacobi_preconditioner(SA)) < scipy_steps("gmres", SA, Sb)


def test_ilu_solves_the_tridiagonal_systems_in_one_step():
    A, b = poisson(64)
    SA, Sb, _ = scaled_system(64, seed=0)
    assert scipy_steps("cg", A, b, M=ilu_preconditioner(A)) == 1
    assert scipy_steps("gmres", SA, Sb, M=ilu_preconditioner(SA)) == 1
