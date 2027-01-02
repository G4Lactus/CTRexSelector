"""The arrays of the solvers: real-valued data, other memory orders, and what is used without a copy."""

from __future__ import annotations

import weakref

import numpy as np
import pytest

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
SHAPES = [(60, 15), (30, 45)]


def _problem(n, p, seed=0):
    """Real-valued X, D and y in row order (the default of NumPy) with three active variables."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    D = rng.standard_normal((n, p))
    return X, D, 2.0 * X[:, [0, 4, 9]].sum(axis=1) + rng.standard_normal(n)


def _complex(*arrays):
    """The complex128 copies in column order, with zero imaginary parts."""
    return [np.asfortranarray(a, dtype=np.complex128) for a in arrays]


def _build(solver_class, X, D, y, **fields):
    groups = [np.arange(np.shape(X)[1]) // 3] if solver_class in (CTSolverIENET, CTSolverIENETAug) else []
    return solver_class(X, D, y, *groups, CTSolverOptions(lambda2=0.5, **fields))


def _assert_same_path(a, b):
    assert a.get_num_steps() == b.get_num_steps() > 0
    assert a.get_actions() == b.get_actions()
    assert a.get_rss() == b.get_rss() and a.get_r2() == b.get_r2()
    path_a, path_b = a.get_beta_path(), b.get_beta_path()
    assert path_a.shape == path_b.shape == (path_a.shape[0], a.get_num_steps() + 1)
    for step in range(path_a.shape[1]):
        assert np.all(path_a[:, step] == path_b[:, step]), step
        assert a.get_intercept(step) == b.get_intercept(step)
    assert np.all(a.get_residuals() == b.get_residuals())
    if hasattr(a, "get_lambda"):
        assert a.get_lambda() == b.get_lambda()


@pytest.mark.parametrize("flags", [{}, {"normalize": False, "intercept": False}], ids=["writer", "reader"])
@pytest.mark.parametrize("n, p", SHAPES)
@pytest.mark.parametrize("solver_class", SOLVERS)
def test_real_path_is_the_path_of_the_complex_copy(solver_class, n, p, flags):
    X, D, y = _problem(n, p)
    before = X.copy(), D.copy(), y.copy()
    real = _build(solver_class, X, D, y, **flags)
    reference = _build(solver_class, *_complex(X, D, y), **flags)
    for T_stop in (1, 3, 6):  # warm starts, step by step
        real.execute_step(T_stop)
        reference.execute_step(T_stop)
        _assert_same_path(real, reference)
    assert np.all(real.get_beta_path().imag == 0.0)
    assert all(np.array_equal(a, b) for a, b in zip((X, D, y), before))  # the arrays of the caller keep their bits


@pytest.mark.parametrize("n, p", SHAPES)
@pytest.mark.parametrize("solver_class", SOLVERS)
def test_every_kind_of_array_gives_the_same_path(solver_class, n, p):
    rng = np.random.default_rng(1)
    X, D, y = (a + 1j * rng.standard_normal(a.shape) for a in _problem(n, p, seed=1))
    reference = _build(solver_class, *_complex(X, D, y))
    reference.execute_step(3)

    def read_only(a):
        a = np.asfortranarray(a)
        a.flags.writeable = False
        return a

    for kind in (np.ascontiguousarray, read_only, np.ndarray.tolist, lambda a: np.repeat(a, 2, axis=0)[::2]):
        given = [kind(a) for a in (X, D, y)]
        solver = _build(solver_class, *given)
        solver.execute_step(3)
        _assert_same_path(solver, reference)
        assert all(np.array_equal(a, b) for a, b in zip(given, (X, D, y)))


@pytest.mark.parametrize("solver_class", SOLVERS)
def test_column_order_is_used_without_a_copy(solver_class):
    X, D, y = _complex(*_problem(60, 15))
    solver = _build(solver_class, X, D, y)
    assert np.shares_memory(solver.X, X) and np.shares_memory(solver.D, D)
    assert solver.X is X and solver.D is D
    # A view in column order that does not own its memory, here some columns of a larger array
    wide = np.asfortranarray(np.hstack([X, D]))
    del solver
    solver = _build(solver_class, wide[:, :15], wide[:, 15:], y)
    assert np.shares_memory(solver.X, wide[:, :15]) and np.shares_memory(solver.D, wide[:, 15:])


@pytest.mark.parametrize("solver_class", WRITERS)
def test_call_without_options_takes_the_cpp_defaults(solver_class):
    # normalize, intercept and L2: centered columns of norm 1
    X, D, y = _problem(60, 15)
    groups = [np.arange(15) // 3] if solver_class is CTSolverIENET else []
    solver = solver_class(X, D, y, *groups)
    for held in (solver.X, solver.D):
        assert np.allclose(held.mean(axis=0), 0.0, atol=1e-13)
        assert np.allclose(np.linalg.norm(held, axis=0), 1.0, rtol=0.0, atol=1e-13)
    named = solver_class(X, D, y, *groups, CTSolverOptions())
    solver.execute_step(3)
    named.execute_step(3)
    _assert_same_path(solver, named)


def test_converted_arrays_are_held():
    X, D, y = _problem(60, 15)
    solver = _build(CTSolverLARS, X, D, y)
    for held, given in ((solver.X, X), (solver.D, D)):
        assert held.dtype == np.complex128 and held.flags.f_contiguous and held.flags.writeable
        assert not np.shares_memory(held, given)
    assert solver.X is solver.X  # one array, no copy per look
    alive = weakref.ref(solver.X), weakref.ref(solver.D)
    assert all(ref() is not None for ref in alive)
    solver.execute_step(3)
    del solver, held
    assert all(ref() is None for ref in alive)


@pytest.mark.parametrize("solver_class", WRITERS)
def test_restore_of_a_writer(solver_class):
    X, D, y = _problem(60, 15)
    # Real data: the held copy is standardized and gets its values back, the array of the caller is never written
    X_before, D_before = X.copy(), D.copy()
    solver = _build(solver_class, X, D, y)
    assert solver.holds_preprocessed() and not np.allclose(solver.X, X)
    solver.restore()
    assert np.allclose(solver.X, X, rtol=0.0, atol=1e-13) and np.allclose(solver.D, D, rtol=0.0, atol=1e-13)
    assert np.array_equal(X, X_before) and np.array_equal(D, D_before)
    solver.restore()  # a second call does nothing
    with pytest.raises(RuntimeError):
        solver.execute_step(1)

    # complex128 in column order: the array of the caller itself
    X_f, D_f, y_f = _complex(X, D, y)
    solver = _build(solver_class, X_f, D_f, y_f)
    assert not np.allclose(X_f, X)
    solver.restore()
    assert np.allclose(X_f, X, rtol=0.0, atol=1e-13) and np.allclose(D_f, D, rtol=0.0, atol=1e-13)


@pytest.mark.parametrize("solver_class", [CTSolverENETAug, CTSolverIENETAug])
def test_solvers_by_row_augmentation_never_write(solver_class):
    X, D, y = _complex(*_problem(60, 15))
    X_before, D_before = X.copy(), D.copy()
    solver = _build(solver_class, X, D, y)
    solver.execute_step(3)
    solver.restore()
    assert np.array_equal(X, X_before) and np.array_equal(D, D_before)


def test_array_without_a_matrix_shape_is_refused():
    X, D, y = _problem(60, 15)
    with pytest.raises(ValueError, match="X must be a matrix"):
        CTSolverLARS(X[None, :, :], D, y)
    with pytest.raises(ValueError, match="D must be a matrix"):
        CTSolverLARS(X, np.array(1.0), y)
    # A single number and a text are no arrays
    with pytest.raises(TypeError):
        CTSolverLARS(X, 1.0, y)
    with pytest.raises(TypeError):
        CTSolverLARS("no array", D, y)


def test_one_dimensional_array_is_one_column():
    X, D, y = _problem(60, 15)
    column = CTSolverLARS(X[:, 0], D, y)
    matrix = CTSolverLARS(X[:, :1], D, y)
    column.execute_step(2)
    matrix.execute_step(2)
    _assert_same_path(column, matrix)
