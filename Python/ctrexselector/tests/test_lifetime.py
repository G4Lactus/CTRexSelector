"""A selector and a solver keep the arrays that their C++ object views, as long as that object lives."""

from __future__ import annotations

import gc
import weakref

import numpy as np
import pytest

import ctrexselector as cx
from ctrexselector.ctsolvers.ad import CTSolverOptions
from ctrexselector.ctsolvers.ad.lars_based import (
    CTSolverENET,
    CTSolverENETAug,
    CTSolverIENET,
    CTSolverIENETAug,
    CTSolverLARS,
)
from ctrexselector.ctsolvers.ad.omp_based import CTSolverOMP

SOLVERS = [CTSolverLARS, CTSolverENET, CTSolverENETAug, CTSolverIENET, CTSolverIENETAug, CTSolverOMP]
WRITERS = [CTSolverLARS, CTSolverENET, CTSolverIENET, CTSolverOMP]  # the other two work on copies of their own
SELECTORS = [(cx.CTRexSelector, cx.CTRexControl), (cx.CTRexGVSSelector, cx.CTRexGVSControl),
             (cx.CTRexDASelector, cx.CTRexDAControl)]
N, P = 60, 15

# What the caller passes: arrays that are converted, and the one that is used as it is
KINDS = {
    "float64": lambda a: np.array(a, order="C"),
    "complex row order": lambda a: np.array(a, dtype=np.complex128, order="C"),
    "complex column order": lambda a: np.array(a, dtype=np.complex128, order="F"),
}


def _problem():
    rng = np.random.default_rng(5)
    X, D = rng.standard_normal((N, P)), rng.standard_normal((N, P))
    return X, D, 2.0 * X[:, [0, 4, 9]].sum(axis=1) + rng.standard_normal(N)


def _build(solver_class, X, D, y, **fields):
    groups = [np.arange(P) // 3] if solver_class in (CTSolverIENET, CTSolverIENETAug) else []
    return solver_class(X, D, y, *groups, CTSolverOptions(lambda2=0.5, **fields))


def _reuse_freed_memory():
    """Collects the garbage and fills blocks of the sizes of X, D and y with NaN. The caller holds them."""
    gc.collect()
    return [np.full(shape, complex(np.nan, np.nan), order="F") for shape in [(N, P), (N,), (N, 2 * P)] * 60]


def _state(solver):
    return solver.get_beta_path(), solver.get_rss(), solver.get_actions()


def _assert_same_state(a, b):
    assert np.array_equal(a[0], b[0]) and a[1:] == b[1:]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("solver_class", SOLVERS)
def test_solver_runs_on_after_the_names_are_deleted(solver_class, kind):
    given = [KINDS[kind](a) for a in _problem()]
    X, D, y = [KINDS["complex column order"](a) for a in _problem()]
    reference = _build(solver_class, X, D, y)
    solver = _build(solver_class, *given)
    held = weakref.ref(solver.X), weakref.ref(solver.D)
    given.clear()
    blocks = _reuse_freed_memory()
    assert all(ref() is not None for ref in held)
    for T_stop in (1, 3):  # a warm start, with an allocation between the calls
        solver.execute_step(T_stop)
        reference.execute_step(T_stop)
        blocks += _reuse_freed_memory()
        _assert_same_state(_state(solver), _state(reference))
    del solver
    gc.collect()
    assert all(ref() is None for ref in held)  # and not longer than the solver


@pytest.mark.parametrize("solver_class", WRITERS)
def test_held_arrays_are_the_memory_of_the_solver(solver_class):
    # A writer standardizes the memory that it views, so the held arrays show it
    solver = _build(solver_class, *_problem())
    for held in (solver.X, solver.D):
        assert np.allclose(held.mean(axis=0), 0.0, atol=1e-12)
        assert np.allclose(np.linalg.norm(held, axis=0), 1.0)  # the default scaling L2


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("solver_class", SOLVERS)
def test_solver_after_restore(solver_class, kind):
    X, D, y = _problem()
    solver = _build(solver_class, *[KINDS[kind](a) for a in (X, D, y)])
    solver.execute_step(3)
    state = _state(solver)
    held_X, held_D = solver.X, solver.D
    solver.restore()
    blocks = _reuse_freed_memory()
    assert solver.X is held_X and solver.D is held_D  # still held
    assert np.allclose(held_X, X, rtol=0.0, atol=1e-13) and np.allclose(held_D, D, rtol=0.0, atol=1e-13)
    _assert_same_state(_state(solver), state)  # the path stays readable
    # The end of a restored solver writes nothing any more
    held_X[...] = 7.0
    del solver, blocks
    gc.collect()
    assert np.all(held_X == 7.0)


@pytest.mark.parametrize("solver_class", SOLVERS)
def test_same_array_as_X_and_D(solver_class):
    X, _, y = _problem()
    reference = _build(solver_class, *[KINDS["complex column order"](a) for a in (X, X, y)])
    reference.execute_step(2)
    # A converted array gives two copies
    solver = _build(solver_class, X, X, y)
    assert not np.shares_memory(solver.X, solver.D)
    blocks = _reuse_freed_memory()
    solver.execute_step(2)
    _assert_same_state(_state(solver), _state(reference))
    del blocks

    # One array in column order is one memory: a writer refuses it and gives it back, the others only read
    X_f = KINDS["complex column order"](X)
    if solver_class in WRITERS:
        with pytest.raises(RuntimeError):
            _build(solver_class, X_f, X_f, y)
        gc.collect()
        assert np.allclose(X_f, X, rtol=0.0, atol=1e-13)
    solver = _build(solver_class, X_f, X_f, y, normalize=False, intercept=False)
    assert solver.X is X_f and solver.D is X_f
    solver.execute_step(2)
    assert np.array_equal(X_f, X)


@pytest.mark.parametrize("solver_class", SOLVERS)
def test_same_real_array_in_two_solvers(solver_class):
    # Each solver holds a copy of its own, so the end of the first one does not touch the second
    X, D, y = _problem()
    first, second = _build(solver_class, X, D, y), _build(solver_class, X, D, y)
    assert not np.shares_memory(first.X, second.X)
    first.execute_step(3)
    state = _state(first)
    del first
    blocks = _reuse_freed_memory()
    second.execute_step(3)
    _assert_same_state(_state(second), state)
    del blocks


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("selector_class, control_class", SELECTORS)
def test_selector_runs_on_after_the_names_are_deleted(selector_class, control_class, kind):
    control = control_class(seed=11, verbose=False, max_dummy_multiplier=2)
    X, _, y = [KINDS["complex column order"](a) for a in _problem()]
    reference = selector_class(X, y, 0.2, control).select()
    given = [KINDS[kind](a) for a in (X.real, y.real)]
    selector = selector_class(*given, 0.2, control)
    held = weakref.ref(selector.X)
    given.clear()
    selector.X = selector.y = None  # the compiled selector itself keeps the array that it views
    blocks = _reuse_freed_memory()
    assert held() is not None
    result = selector.select()
    assert np.array_equal(result.Phi_mat, reference.Phi_mat)
    assert np.allclose(held(), X, rtol=0.0, atol=1e-13)  # select() gave the values back
    del selector, blocks
    gc.collect()
    assert held() is None


@pytest.mark.parametrize("selector_class, control_class", SELECTORS)
def test_selector_after_restore(selector_class, control_class):
    X, _, y = _problem()
    selector = selector_class(X, y, 0.2, control_class(verbose=False))
    held = selector.X
    selector.restore()
    blocks = _reuse_freed_memory()
    assert np.allclose(held, X, rtol=0.0, atol=1e-13)
    held[...] = 7.0
    del selector, blocks
    gc.collect()
    assert np.all(held == 7.0)  # the end of a restored selector writes nothing any more
