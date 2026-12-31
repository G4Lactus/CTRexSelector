"""Solver-family bindings: construction, paths, and cross-solver oracles.

Data is pre-standardized (unit-L2 columns, centered response) and the
solvers run as readers (normalize and intercept off), mirroring the C++ test
conventions.
"""

from __future__ import annotations

import numpy as np
import pytest

from ctrex_selector.ctsolvers import CTSolverOptions, CTSolverScalingMode
from ctrex_selector.ctsolvers.lars_based import (
    CTSolverLARS,
    CTSolverENET,
    CTSolverENETAug,
    CTSolverIENET,
    CTSolverIENETAug,
)
from ctrex_selector.ctsolvers.omp_based import CTSolverOMP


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


def _reader(**fields):
    """Options of a solver that only reads X and D, with the given fields."""
    return CTSolverOptions(normalize=False, intercept=False, **fields)


def _run(solver, t_stop=0, early_stop=False):
    solver.execute_step(T_stop=t_stop, early_stop=early_stop)
    return solver


def test_ctlars_variables_only_enter(problem):
    # The solvers are forward selectors: no variable leaves the active set, and a negative action is the
    # refusal of a collinear column
    x, d, y, _ = problem
    s = _run(CTSolverLARS(x, d, y, _reader()))
    assert s.get_num_steps() > 0
    actions = [a for step in s.get_actions() for a in step]
    entered = [a - 1 for a in actions if a > 0]
    assert len(entered) == len(set(entered)) == s.get_num_actives()
    assert set(entered) == set(s.get_actives())
    assert set(-a - 1 for a in actions if a < 0) == set(s.get_dropped_indices())


def test_ctenet_native_and_aug_agree(problem):
    x, d, y, _ = problem
    native = _run(CTSolverENET(x, d, y, _reader(lambda2=0.5)))
    aug = _run(CTSolverENETAug(x, d, y, _reader(lambda2=0.5)))
    assert native.get_actions() == aug.get_actions()
    bp_n, bp_a = native.get_beta_path(), aug.get_beta_path()
    ncol = min(bp_n.shape[1], bp_a.shape[1])
    assert np.max(np.abs(bp_n[:, :ncol] - bp_a[:, :ncol])) < 1e-9
    assert 0.0 <= native.get_alpha() <= 1.0
    assert native.get_lambda2() == aug.get_lambda2() == 0.5
    assert np.allclose(native.get_lambda()[:ncol], aug.get_lambda()[:ncol], atol=1e-9)


def test_ctienet_native_and_aug_agree(problem):
    x, d, y, groups = problem
    native = _run(CTSolverIENET(x, d, y, groups, _reader(lambda2=0.5)))
    aug = _run(CTSolverIENETAug(x, d, y, groups, _reader(lambda2=0.5)))
    assert native.get_actions() == aug.get_actions()
    bp_n, bp_a = native.get_beta_path(), aug.get_beta_path()
    ncol = min(bp_n.shape[1], bp_a.shape[1])
    assert np.max(np.abs(bp_n[:, :ncol] - bp_a[:, :ncol])) < 1e-9
    assert np.array_equal(native.get_groups(), groups)
    assert native.get_num_groups() == aug.get_num_groups() == P // 4
    assert native.get_lambda2() == pytest.approx(0.5)


@pytest.mark.parametrize("solver_class", [CTSolverIENET, CTSolverIENETAug])
def test_group_ids_are_never_cut(problem, solver_class):
    x, d, y, groups = problem
    ids = groups.astype(np.int64)
    assert np.array_equal(solver_class(x, d, y, ids, _reader()).get_groups(), groups)
    for given in (ids + 0.9, ids + 2**32):
        with pytest.raises(TypeError):
            solver_class(x, d, y, given, _reader())


def test_ctomp_orthogonality_and_tie_seed(problem):
    x, d, y, _ = problem
    s = CTSolverOMP(x, d, y, _reader(tie_seed=7))
    s.execute_step(T_stop=3, early_stop=True)
    assert s.get_num_active_dummies() == 3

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

    s = _run(CTSolverLARS(xr, dr, yr, _reader()))
    assert np.max(np.abs(s.get_beta_path().imag)) < 1e-12


def test_solver_names_and_constants(problem):
    x, d, y, groups = problem
    solvers = {
        "CTLARS": CTSolverLARS(x, d, y, _reader()),
        "CTENET": CTSolverENET(x, d, y, _reader()),
        "CTENETAug": CTSolverENETAug(x, d, y, _reader()),
        "CTIENET": CTSolverIENET(x, d, y, groups, _reader()),
        "CTIENETAug": CTSolverIENETAug(x, d, y, groups, _reader()),
        "CTOMP": CTSolverOMP(x, d, y, _reader()),
    }
    for name, solver in solvers.items():
        assert solver.solver_type_to_string() == name
        assert type(solver).rank_tolerance_floor == 1e-12
        assert type(solver).correlation_tie_tolerance == 2.0**-32


def test_negative_lambda2_is_refused(problem):
    x, d, y, groups = problem
    for solver_class in (CTSolverENET, CTSolverENETAug):
        with pytest.raises(ValueError, match="lambda2"):
            solver_class(x, d, y, _reader(lambda2=-1.0))
    for solver_class in (CTSolverIENET, CTSolverIENETAug):
        with pytest.raises(ValueError, match="lambda2"):
            solver_class(x, d, y, groups, _reader(lambda2=-1.0))


def _orthogonal_problem(rng):
    """Four orthogonal columns with different norms, four orthogonal dummies, and a response without noise."""
    q, _ = np.linalg.qr(rng.standard_normal((40, 8)) + 1j * rng.standard_normal((40, 8)))
    x = np.asfortranarray(q[:, :4] * np.array([1.0, 0.5, 2.0, 3.0]))
    beta = np.array([2.0, -1.0j, 1.0 + 1.0j, 0.5])
    return x, np.asfortranarray(q[:, 4:]), x @ beta, beta


@pytest.mark.parametrize("solver_class", [CTSolverENET, CTSolverENETAug])
@pytest.mark.parametrize("fields", [
    {"normalize": False},
    {"normalize": True, "scaling_mode": CTSolverScalingMode.L2},
    {"normalize": True, "scaling_mode": CTSolverScalingMode.ZSCORE},
], ids=["not scaled", "L2", "ZSCORE"])
def test_ctenet_undoes_the_shrinkage_on_orthogonal_columns(rng, solver_class, fields):
    # The correction takes lambda2 and the norm of the column as the solver runs on it
    x, d, y, beta = _orthogonal_problem(rng)
    s = _run(solver_class(x, d, y, CTSolverOptions(intercept=False, lambda2=0.7, **fields)))
    assert np.allclose(s.get_beta()[:4], beta, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("solver_class", [CTSolverLARS, CTSolverENET, CTSolverENETAug])
def test_first_knot_is_the_largest_correlation(problem, solver_class):
    # In the unit of the columns that the solver runs on
    x, d, y, _ = problem
    s = _run(solver_class(x, d, y, _reader(lambda2=0.5)), t_stop=1, early_stop=True)
    z = np.hstack([x, d])
    assert s.get_lambda()[0] == pytest.approx(np.max(np.abs(z.conj().T @ y)), rel=1e-12)


def _in_both_modes(solver_class, problem, lambda2):
    """The solver under L2 and under ZSCORE, each on arrays of its own and with the same lambda2."""
    x, d, y, groups = problem
    groups = [groups] if solver_class in (CTSolverIENET, CTSolverIENETAug) else []
    return [solver_class(x.copy("F"), d.copy("F"), y, *groups, CTSolverOptions(lambda2=lambda2, scaling_mode=mode))
            for mode in (CTSolverScalingMode.L2, CTSolverScalingMode.ZSCORE)]


@pytest.mark.parametrize("solver_class", [CTSolverENET, CTSolverENETAug, CTSolverIENET, CTSolverIENETAug])
def test_lambda2_means_the_same_in_both_scaling_modes(problem, solver_class):
    # lambda2 is stated for columns of norm 1, and a solver that scales its columns converts it
    l2, zscore = [_run(solver) for solver in _in_both_modes(solver_class, problem, 0.5)]
    assert l2.get_lambda2() == zscore.get_lambda2() == 0.5
    assert l2.get_actions() == zscore.get_actions()
    assert np.allclose(l2.get_beta_path(), zscore.get_beta_path(), rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("solver_class", [CTSolverENET, CTSolverENETAug])
def test_alpha_is_one_number_in_both_scaling_modes(problem, solver_class):
    # The current level is the next knot, which is sqrt(n - 1) times larger under ZSCORE
    alphas = []
    for solver, norm in zip(_in_both_modes(solver_class, problem, 0.5), (1.0, np.sqrt(N - 1))):
        assert solver.get_alpha() == 1.0  # before the first step
        solver.execute_step(T_stop=1)
        alphas.append(solver.get_alpha())
        steps = solver.get_num_steps()
        solver.execute_step(T_stop=2)
        level = solver.get_lambda()[steps] / norm
        assert alphas[-1] == pytest.approx(level / (level + 0.5), rel=1e-12)
    assert alphas[0] == pytest.approx(alphas[1], rel=1e-12)
    assert 0.0 < alphas[0] < 1.0


def test_lambda2_that_overflows_on_the_columns_is_refused(problem):
    # 1e308 is finite, and 79 times 1e308 is not
    for solver_class in (CTSolverENET, CTSolverENETAug, CTSolverIENET, CTSolverIENETAug):
        with pytest.raises(ValueError, match="lambda2 must be finite, also times n - 1 under ZSCORE"):
            _in_both_modes(solver_class, problem, 1e308)


def test_tie_seed_takes_32_bits(problem):
    x, d, y, _ = problem
    largest = 2**32 - 1
    s = CTSolverOMP(x, d, y, _reader(tie_seed=largest))
    for seed in (0, largest, -1):  # a negative seed draws one
        s.set_tie_seed(seed)
    with pytest.raises(ValueError, match="tie_seed"):
        s.set_tie_seed(largest + 1)
    with pytest.raises(ValueError, match="tie_seed"):
        CTSolverOMP(x, d, y, _reader(tie_seed=largest + 1))


@pytest.mark.parametrize("name, value", [("exch_tie_alpha", -0.1), ("exch_tie_alpha", float("inf")),
                                         ("exch_tie_floor", 1.0), ("exch_tie_floor", -0.1)])
def test_tie_band_out_of_range_is_refused(problem, name, value):
    x, d, y, _ = problem
    band = {"exch_tie_alpha": 0.25, "exch_tie_floor": 0.5, name: value}
    with pytest.raises(ValueError, match=name):
        CTSolverOMP(x, d, y, _reader(**band))
    s = CTSolverOMP(x, d, y, _reader())
    with pytest.raises(ValueError, match=name):
        s.set_exchangeable_tie(band["exch_tie_alpha"], band["exch_tie_floor"])


@pytest.mark.parametrize("solver_class", [CTSolverLARS, CTSolverOMP])
def test_warning_is_recorded_and_printed_once(problem, capfd, solver_class):
    x, d, y, _ = problem
    x[:, 5] = x[:, 0]  # a copy of an active column is refused as collinear
    s = _run(solver_class(x, d, y, _reader()))
    text = "is collinear with the active set and was refused"
    recorded = [w for w in s.get_warnings() if text in w]
    assert len(recorded) == 1
    assert capfd.readouterr().err.count(text) == 1
    assert len(set(s.get_dropped_indices()) & {0, 5}) == 1
    s.clear_warnings()
    assert s.get_warnings() == []
