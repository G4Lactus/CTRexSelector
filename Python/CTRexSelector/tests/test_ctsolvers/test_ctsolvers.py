"""CT-LARS solver bindings: path computation, dummy counting, warm starts."""

from __future__ import annotations

import weakref

import numpy as np
import pytest

from ctrex_selector.ctsolvers import CTSolverOptions
from ctrex_selector.ctsolvers.lars_based import CTSolverLARS
from ctrex_selector import utils


@pytest.fixture()
def solver_problem():
    # Writable complex128 arrays in column order, which the solver uses without a
    # copy and standardizes IN PLACE (the default options)
    data = utils.generate_ccg_data(n=50, p=15, seed=42)
    X = np.array(data.X, order="F", copy=True)
    y = np.array(data.y, copy=True)
    D = np.array(utils.generate_dummies(50, 15, base_seed=99), order="F", copy=True)
    return X, D, y, data.support


def test_path_terminates_on_dummies(solver_problem):
    X, D, y, _ = solver_problem
    solver = CTSolverLARS(X, D, y)
    solver.execute_step(T_stop=3, early_stop=True)

    assert solver.get_num_active_dummies() >= 3
    path = solver.get_beta_path()
    assert path.shape[0] == X.shape[1] + D.shape[1]
    assert path.dtype == np.complex128
    assert path.shape[1] == solver.get_num_steps() + 1


def test_signal_found_before_dummies(solver_problem):
    X, D, y, support = solver_problem
    solver = CTSolverLARS(X, D, y)
    solver.execute_step(T_stop=1, early_stop=True)

    active = set(solver.get_active_predictor_indices())
    # At SNR 2 with 5 actives, most of the support enters before dummy 1
    assert len(active & set(support)) >= 3


def test_warm_start_continues_path(solver_problem):
    X, D, y, _ = solver_problem
    solver = CTSolverLARS(X, D, y)
    solver.execute_step(T_stop=1, early_stop=True)
    steps_at_1 = solver.get_num_steps()
    solver.execute_step(T_stop=2, early_stop=True)

    assert solver.get_num_steps() > steps_at_1
    assert solver.get_num_active_dummies() >= 2


def test_diagnostics_shapes(solver_problem):
    X, D, y, _ = solver_problem
    solver = CTSolverLARS(X, D, y)
    solver.execute_step(T_stop=2, early_stop=True)

    n_steps = solver.get_num_steps()
    assert len(solver.get_rss()) == n_steps + 1
    assert len(solver.get_r2()) == n_steps + 1
    assert len(solver.get_dof()) == n_steps + 1
    assert len(solver.get_cp()) == len(solver.get_cp(1.0)) == n_steps + 1
    rss = solver.get_rss()
    assert all(rss[i + 1] <= rss[i] + 1e-9 for i in range(len(rss) - 1))
    assert solver.get_beta(-1).shape == (X.shape[1] + D.shape[1],)
    assert solver.get_dummy_start_index() == X.shape[1]
    assert solver.get_num_actives() == len(solver.get_actives())


def test_writer_scales_in_place_and_restore_undoes_it(solver_problem):
    X, D, y, _ = solver_problem
    X_before, D_before, y_before = X.copy(), D.copy(), y.copy()
    solver = CTSolverLARS(X, D, y)
    assert solver.holds_preprocessed()
    assert not np.allclose(X, X_before)
    assert np.array_equal(y, y_before)  # the solver centers a copy of y
    with pytest.raises(RuntimeError):
        CTSolverLARS(X, D, y)  # a second writer on the same matrices

    solver.restore()
    assert not solver.holds_preprocessed()
    assert np.allclose(X, X_before, atol=1e-12) and np.allclose(D, D_before, atol=1e-12)
    with pytest.raises(RuntimeError):
        solver.execute_step(T_stop=1)


def test_writer_gives_the_matrices_back_at_its_end(solver_problem):
    X, D, y, _ = solver_problem
    X_before, D_before = X.copy(), D.copy()
    solver = CTSolverLARS(X, D, y)
    del solver
    assert np.allclose(X, X_before, atol=1e-12) and np.allclose(D, D_before, atol=1e-12)


def test_reader_leaves_the_matrices_alone(solver_problem):
    X, D, y, _ = solver_problem
    X_before, D_before = X.copy(), D.copy()
    options = CTSolverOptions()
    options.normalize = False
    options.intercept = False
    solver = CTSolverLARS(X, D, y, options)
    solver.execute_step(T_stop=1)
    assert not solver.holds_preprocessed()
    assert np.array_equal(X, X_before) and np.array_equal(D, D_before)


def test_solver_keeps_its_matrices_alive(solver_problem):
    # The solver views X and D, so both live as long as it does. It copies y.
    X, D, y, _ = solver_problem
    X, D = X.copy(order="F"), D.copy(order="F")
    alive = weakref.ref(X), weakref.ref(D)
    solver = CTSolverLARS(X, D, y)
    del X, D
    assert all(ref() is not None for ref in alive)
    solver.execute_step(T_stop=1)
    del solver
    assert all(ref() is None for ref in alive)


def test_thread_budget_and_tolerance_of_a_solver(solver_problem):
    X, D, y, _ = solver_problem
    solver = CTSolverLARS(X, D, y)
    assert solver.get_num_threads() == 1
    solver.set_num_threads(2)
    assert solver.get_num_threads() == 2
    with pytest.raises(ValueError):
        solver.set_num_threads(0)
    with pytest.raises(ValueError):
        solver.set_tolerance(0.0)
