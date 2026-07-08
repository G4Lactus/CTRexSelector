"""CT-LARS solver bindings: path computation, dummy counting, warm starts."""

from __future__ import annotations

import numpy as np
import pytest

from ctrex_selector_neo.ctsolvers.lars_based import CTLARS_Solver
from ctrex_selector_neo import utils


@pytest.fixture()
def solver_problem():
    # The solver standardizes X, D, y IN PLACE (normalize=True), so it
    # requires writable F-contiguous buffers; result-struct fields arrive as
    # read-only views, hence the explicit writable copies.
    data = utils.generate_ccg_data(n=50, p=15, seed=42)
    X = np.array(data.X, order="F", copy=True)
    y = np.array(data.y, copy=True)
    D = np.array(utils.generate_dummies(50, 15, seed=99), order="F", copy=True)
    return X, D, y, data.support


def test_path_terminates_on_dummies(solver_problem):
    X, D, y, _ = solver_problem
    solver = CTLARS_Solver(X, D, y, normalize=True, verbose=False)
    solver.execute_step(T_stop=3, early_stop=True)

    assert solver.get_count_active_dummies() >= 3
    path = solver.get_beta_path()
    assert path.shape[0] == X.shape[1] + D.shape[1]
    assert path.dtype == np.complex128
    assert path.shape[1] == solver.get_num_steps() + 1


def test_signal_found_before_dummies(solver_problem):
    X, D, y, support = solver_problem
    solver = CTLARS_Solver(X, D, y, normalize=True, verbose=False)
    solver.execute_step(T_stop=1, early_stop=True)

    active = set(solver.get_active_predictor_indices())
    # At SNR 2 with 5 actives, most of the support enters before dummy 1
    assert len(active & set(support)) >= 3


def test_warm_start_continues_path(solver_problem):
    X, D, y, _ = solver_problem
    solver = CTLARS_Solver(X, D, y, normalize=True, verbose=False)
    solver.execute_step(T_stop=1, early_stop=True)
    steps_at_1 = solver.get_num_steps()
    solver.execute_step(T_stop=2, early_stop=True)

    assert solver.get_num_steps() > steps_at_1
    assert solver.get_count_active_dummies() >= 2


def test_diagnostics_shapes(solver_problem):
    X, D, y, _ = solver_problem
    solver = CTLARS_Solver(X, D, y, normalize=True, verbose=False)
    solver.execute_step(T_stop=2, early_stop=True)

    n_steps = solver.get_num_steps()
    assert len(solver.get_rss()) == n_steps + 1
    assert len(solver.get_r2()) == n_steps + 1
    rss = solver.get_rss()
    assert all(rss[i + 1] <= rss[i] + 1e-9 for i in range(len(rss) - 1))
    assert solver.get_beta(-1).shape == (X.shape[1] + D.shape[1],)
