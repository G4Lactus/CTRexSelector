"""Solver-family bindings: construction, paths, and cross-solver oracles.

Data is pre-standardized (unit-L2 columns, centered response) and the
solvers run with normalize=False, mirroring the C++ test conventions.
"""

from __future__ import annotations

import numpy as np
import pytest

from ctrex_selector_neo.ctsolvers.lars_based import (
    CTLASSO_Solver,
    CTENET_Solver,
    CTENETAug_Solver,
    CTIENET_Solver,
    CTIENETAug_Solver,
)
from ctrex_selector_neo.ctsolvers.omp_based import CTOMP_Solver


N, P, L = 80, 12, 24  # two dummy layers of p (IEN layer contract)


def _standardize(A):
    A = A - A.mean(axis=0, keepdims=True)
    return A / np.linalg.norm(A, axis=0, keepdims=True)


@pytest.fixture()
def problem():
    rng = np.random.default_rng(20260815)

    def cn(*shape):
        return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2.0)

    x = np.empty((N, P), dtype=np.complex128)
    x[:, 0] = cn(N)
    for j in range(1, P):
        x[:, j] = 0.7 * x[:, j - 1] + np.sqrt(1 - 0.7**2) * cn(N)
    d = cn(N, L)

    beta = np.zeros(P, dtype=np.complex128)
    for k, amp in enumerate([2.0, -1.5, 1.0, -0.8]):
        beta[k] = amp * np.exp(1j * np.pi * k / 3)
    y = x @ beta + 0.5 * cn(N)

    x = np.asfortranarray(_standardize(x))
    d = np.asfortranarray(_standardize(d))
    y = np.require(y - y.mean(), dtype=np.complex128, requirements=["F", "W"])
    groups = np.asarray([j // 4 for j in range(P)], dtype=np.int32)
    return x, d, y, groups


def _run(solver, t_stop=0, early_stop=False):
    solver.execute_step(T_stop=t_stop, early_stop=early_stop)
    return solver


def test_ctlasso_smoke_and_drop_accounting(problem):
    x, d, y, _ = problem
    s = _run(CTLASSO_Solver(x.copy(order="F"), d.copy(order="F"), y.copy(),
                            normalize=False))
    assert s.get_num_steps() > 0
    neg = sum(1 for step in s.get_actions() for a in step if a < 0)
    # drops that re-entered count in num_removals; collinear rejections are
    # negative actions of never-active columns, so num_removals <= neg
    assert s.get_num_removals() <= neg or neg == 0
    assert 0.0 <= s.get_cycling_ratio() < 1.0


def test_ctenet_native_and_aug_agree(problem):
    x, d, y, _ = problem
    native = _run(CTENET_Solver(x.copy(order="F"), d.copy(order="F"),
                                y.copy(), lambda2=0.5, normalize=False))
    aug = _run(CTENETAug_Solver(x.copy(order="F"), d.copy(order="F"),
                                y.copy(), lambda2=0.5, normalize=False))
    assert native.get_actions() == aug.get_actions()
    bp_n, bp_a = native.get_beta_path(), aug.get_beta_path()
    ncol = min(bp_n.shape[1], bp_a.shape[1])
    assert np.max(np.abs(bp_n[:, :ncol] - bp_a[:, :ncol])) < 1e-9
    assert 0.0 <= native.get_alpha() <= 1.0
    assert native.get_l1_norm() > 0.0


def test_ctienet_native_and_aug_agree(problem):
    x, d, y, groups = problem
    native = _run(CTIENET_Solver(x.copy(order="F"), d.copy(order="F"),
                                 y.copy(), 0.5, groups, normalize=False))
    aug = _run(CTIENETAug_Solver(x.copy(order="F"), d.copy(order="F"),
                                 y.copy(), 0.5, groups, normalize=False))
    assert native.get_actions() == aug.get_actions()
    bp_n, bp_a = native.get_beta_path(), aug.get_beta_path()
    ncol = min(bp_n.shape[1], bp_a.shape[1])
    assert np.max(np.abs(bp_n[:, :ncol] - bp_a[:, :ncol])) < 1e-9
    assert np.array_equal(native.get_groups(), groups)
    assert native.get_lambda2() == pytest.approx(0.5)


def test_ctomp_orthogonality_and_tie_seed(problem):
    x, d, y, _ = problem
    s = CTOMP_Solver(x.copy(order="F"), d.copy(order="F"), y.copy(),
                     normalize=False)
    s.set_tie_seed(7)
    s.execute_step(T_stop=3, early_stop=True)
    assert s.get_count_active_dummies() == 3

    # Defining OMP property: residual orthogonal to the active span
    z = np.hstack([x, d])
    r = s.get_residuals()
    for j in s.get_actives():
        assert abs(np.vdot(z[:, j], r)) < 1e-8

    # RSS monotone
    rss = s.get_rss()
    assert all(rss[k] <= rss[k - 1] + 1e-10 for k in range(1, len(rss)))


def test_real_degeneration_stays_real(problem):
    x, d, y, _ = problem
    xr = np.asfortranarray(x.real.astype(np.complex128))
    dr = np.asfortranarray(d.real.astype(np.complex128))
    yr = np.require((y.real - y.real.mean()).astype(np.complex128),
                    requirements=["F", "W"])
    xr = np.asfortranarray(_standardize(xr))
    dr = np.asfortranarray(_standardize(dr))

    s = _run(CTLASSO_Solver(xr, dr, yr, normalize=False))
    assert np.max(np.abs(s.get_beta_path().imag)) < 1e-12
