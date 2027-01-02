"""Base Complex T-Rex selector facade."""

from __future__ import annotations

import weakref

import numpy as np
import pytest

import ctrexselector as cx
from ctrexselector._core.ctrex_selector_methods import ad as core
from ctrexselector.ctrex_selector_methods import ad


def test_instantiation(signal_data, fast_control):
    X, y, _, _, _ = signal_data
    selector = cx.CTRexSelector(X, y, 0.2, fast_control)
    assert selector.X.flags.f_contiguous
    assert selector.X.dtype == np.complex128


def test_dimension_mismatch_raises(signal_data, fast_control):
    X, y, _, _, _ = signal_data
    with pytest.raises(ValueError):
        cx.CTRexSelector(X, y[:-1], 0.2, fast_control)


@pytest.mark.parametrize("selector_class", [cx.CTRexSelector, cx.CTRexGVSSelector, cx.CTRexDASelector])
def test_array_without_a_matrix_shape_is_refused(signal_data, selector_class):
    # The text of the solvers
    X, y, _, _, _ = signal_data
    for given, dimensions in ((X[None, :, :], 3), (np.array(1.0), 0)):
        with pytest.raises(ValueError, match=f"X must be a matrix. Got: an array with {dimensions} dimensions"):
            selector_class(given, y, 0.2)
    # A single number is no array
    with pytest.raises(TypeError, match="X must be an array of numbers"):
        selector_class(1.0, y, 0.2)


@pytest.mark.parametrize("tFDR", [1.5, -0.1, float("nan")])
def test_invalid_tfdr_raises(signal_data, fast_control, tFDR):
    X, y, _, _, _ = signal_data
    with pytest.raises(ValueError, match="tFDR"):
        cx.CTRexSelector(X, y, tFDR, fast_control)


@pytest.mark.parametrize("selector_class", [
    cx.CTRexSelector, cx.CTRexGVSSelector, cx.CTRexDASelector,
    core.CTRexSelector, core.CTRexGVSSelector, core.CTRexDASelector,
])
def test_tfdr_has_no_default(signal_data, selector_class):
    X, y, _, _, _ = signal_data
    with pytest.raises(TypeError):
        selector_class(np.asfortranarray(X), y)


@pytest.mark.parametrize("control_class", [cx.CTRexGVSControl, cx.CTRexDAControl])
@pytest.mark.parametrize("selector_class", [cx.CTRexSelector, core.CTRexSelector])
def test_derived_control_is_refused(signal_data, selector_class, control_class):
    # The plain selector would drop the fields of a derived control. The C++ constructor refuses it as well.
    X, y, _, _, _ = signal_data
    X_f = np.asfortranarray(X)
    X_before = X_f.copy()
    with pytest.raises(TypeError, match=control_class.__name__):
        selector_class(X_f, y, 0.2, control_class())
    assert np.array_equal(X_f, X_before)


def test_select_result_fields(signal_data, fast_control):
    X, y, _, p, _ = signal_data
    result = cx.CTRexSelector(X, y, 0.2, fast_control).select()

    assert isinstance(result, cx.CTRexResult)
    assert result.selected_var.shape == (p,)
    assert set(np.unique(result.selected_var)).issubset({0, 1})
    assert result.selected_indices == list(np.flatnonzero(result.selected_var))
    assert isinstance(result.v_thresh, float)
    assert result.T_stop >= 1
    assert 0 <= result.T_star <= result.T_stop
    assert result.num_dummies == result.dummy_multiplier_L * p
    assert result.FDP_hat_mat.ndim == 2
    assert result.Phi_mat.shape == (result.T_stop, p)
    assert result.Phi_prime.shape == (p,)
    assert result.voting_grid.ndim == 1


def test_properties_consistent(signal_data, fast_control):
    X, y, _, p, _ = signal_data
    selector = cx.CTRexSelector(X, y, 0.2, fast_control)
    result = selector.select()

    assert result.T_star < result.T_stop  # so the comparison below tells the two apart
    assert selector.num_selected == int(selector.selected_var.sum())
    assert all(0 <= j < p for j in selector.selected_indices)
    assert all(selector.selected_var[j] == 1 for j in selector.selected_indices)
    assert selector.T_stop >= 1 and selector.dummy_multiplier_L >= 1
    # Every getter reads the field of the result
    for name in ("v_thresh", "T_stop", "T_star", "num_dummies", "dummy_multiplier_L", "selected_indices"):
        assert getattr(selector, name) == getattr(result, name), name
    for name in ("selected_var", "R_mat", "FDP_hat_mat", "Phi_mat", "Phi_prime", "voting_grid"):
        assert np.array_equal(getattr(selector, name), getattr(result, name)), name
        assert np.array_equal(getattr(selector.get_result(), name), getattr(result, name)), name


@pytest.mark.parametrize("selector_class, control_class, fields", [
    (cx.CTRexSelector, cx.CTRexControl, {}),
    (cx.CTRexGVSSelector, cx.CTRexGVSControl, {}),
    (cx.CTRexDASelector, cx.CTRexDAControl, {"da_method": cx.DAMethod.AR1}),
], ids=["plain", "GVS", "DA-AR1"])
def test_jackknife_of_the_fdp_estimate(signal_data, selector_class, control_class, fields):
    X, y, _, _, _ = signal_data
    control = control_class(seed=11, verbose=False, max_dummy_multiplier=2, **fields)
    selector = selector_class(X, y, 0.2, control)
    assert (selector.mean_FDP_hat, selector.sd_FDP_hat) == (0.0, 0.0)  # before a run
    result = selector.select()
    # The mean lies near the estimate of the selected cell, and the standard error is far below both
    estimate = result.FDP_hat_mat[result.T_star - 1, list(result.voting_grid).index(result.v_thresh)]
    assert result.mean_FDP_hat == pytest.approx(estimate, rel=0.05)
    assert 0.0 < result.sd_FDP_hat < 0.5 * estimate
    assert (selector.mean_FDP_hat, selector.sd_FDP_hat) == (result.mean_FDP_hat, result.sd_FDP_hat)


def test_settings_and_normalization_getters(signal_data, fast_control):
    X, y, _, p, _ = signal_data
    selector = cx.CTRexSelector(X, y, 0.2, fast_control)
    assert selector.tFDR == 0.2
    assert selector.K == 20
    assert selector.max_dummy_multiplier == 2
    assert selector.use_max_T_stop is True
    assert selector.tloop_stagnation_stop is False  # AUTO of CTLARS
    # center = False: the scales are the norms of the columns, and no mean is removed
    assert np.array_equal(selector.X_means, np.zeros(p))
    assert np.allclose(selector.X_scales, np.linalg.norm(X, axis=0))
    assert selector.y_mean == 0


def test_result_before_a_run_is_empty(signal_data, fast_control):
    X, y, _, _, _ = signal_data
    selector = cx.CTRexSelector(X, y, 0.2, fast_control)
    result = selector.get_result()
    assert result.selected_var.size == 0 and result.selected_indices == []
    assert (result.T_stop, result.T_star, result.v_thresh) == (0, 0, 0.0)


def test_signal_recovered(signal_data, fast_control):
    X, y, _, _, support = signal_data
    selector = cx.CTRexSelector(X, y, 0.2, fast_control)
    selector.select()
    # The planted signal dominates at SNR ~8: expect most of it selected
    assert len(set(selector.selected_indices) & set(support)) >= 2


def test_caller_X_restored_after_select(signal_data, fast_control):
    # X is normalized in place through the zero-copy Eigen::Map during
    # select() and restored to the original values on return.
    X, y, _, _, _ = signal_data
    X_f = np.asfortranarray(X, dtype=np.complex128)
    X_before = X_f.copy()
    selector = cx.CTRexSelector(X_f, y, 0.2, fast_control)
    assert selector.X is X_f  # complex128 F-order writable: zero-copy
    assert not np.allclose(X_f, X_before)  # currently normalized
    selector.select()
    assert np.allclose(X_f, X_before, atol=1e-12)


def test_X_restored_on_garbage_collection(signal_data, fast_control):
    X, y, _, _, _ = signal_data
    X_f = np.asfortranarray(X, dtype=np.complex128)
    X_before = X_f.copy()
    selector = cx.CTRexSelector(X_f, y, 0.2, fast_control)
    del selector  # never ran select(); destructor must restore
    assert np.allclose(X_f, X_before, atol=1e-12)


def test_restore_gives_X_back_and_retires_the_selector(signal_data, fast_control):
    X, y, _, _, _ = signal_data
    X_f = np.asfortranarray(X, dtype=np.complex128)
    X_before = X_f.copy()
    selector = cx.CTRexSelector(X_f, y, 0.2, fast_control)
    assert selector.can_select()
    selector.restore()
    assert np.allclose(X_f, X_before, atol=1e-12)
    assert not selector.can_select()
    with pytest.raises(RuntimeError):
        selector.select()
    cx.CTRexSelector(X_f, y, 0.2, fast_control)  # the buffer is free again


def test_one_class_per_name():
    # The same name is the same class at both places, and the compiled classes stay in _core
    for name in ("CTRexSelector", "CTRexGVSSelector", "CTRexDASelector"):
        assert getattr(cx, name) is getattr(ad, name)
        assert getattr(cx, name) is not getattr(core, name)


@pytest.mark.parametrize("view", ["array", "transposed row order", "columns of a larger array"])
def test_column_order_is_used_without_a_copy(signal_data, fast_control, view):
    # Every writable complex128 array in column order, also a view that does not own its memory
    X, y, _, p, _ = signal_data
    X_f = {"array": lambda: np.asfortranarray(X),
           "transposed row order": lambda: np.array(X.T, order="C").T,
           "columns of a larger array": lambda: np.asfortranarray(np.hstack([X, X]))[:, :p]}[view]()
    X_before = X_f.copy()
    selector = cx.CTRexSelector(X_f, y, 0.2, fast_control)
    assert np.shares_memory(selector.X, X_f)
    assert np.allclose(np.linalg.norm(X_f, axis=0), 1.0)  # scaled in place
    selector.restore()
    assert np.allclose(X_f, X_before, rtol=0.0, atol=1e-13)


def test_read_only_array_is_copied(signal_data, fast_control):
    X, y, _, _, _ = signal_data
    X_f = np.asfortranarray(X)
    X_f.flags.writeable = False
    X_before = X_f.copy()
    selector = cx.CTRexSelector(X_f, y, 0.2, fast_control)
    assert not np.shares_memory(selector.X, X_f)
    assert selector.select().T_stop >= 1
    assert np.array_equal(X_f, X_before)


def test_second_selector_on_same_buffer_raises(signal_data, fast_control):
    X, y, _, _, _ = signal_data
    X_f = np.asfortranarray(X, dtype=np.complex128)
    first = cx.CTRexSelector(X_f, y, 0.2, fast_control)
    with pytest.raises(RuntimeError):
        cx.CTRexSelector(X_f, y, 0.2, fast_control)
    # After the first restores (select() end), the buffer is free again.
    first.select()
    cx.CTRexSelector(X_f, y, 0.2, fast_control)


def test_second_select_call_raises(signal_data, fast_control):
    X, y, _, _, _ = signal_data
    selector = cx.CTRexSelector(X, y, 0.2, fast_control)
    selector.select()
    assert not selector.can_select()
    with pytest.raises(RuntimeError):
        selector.select()


def test_row_slice_of_a_larger_array_is_refused(signal_data, fast_control):
    # The compiled class views X without a copy, and a slice of its rows has gaps between the columns
    X, y, n, _, _ = signal_data
    X_f = np.asfortranarray(X)
    X_before = X_f.copy()
    with pytest.raises(TypeError):
        core.CTRexSelector(X_f[: n - 10, :], y[: n - 10], 0.2, fast_control)
    assert np.array_equal(X_f, X_before)
    # The facade works on a copy of the slice
    assert cx.CTRexSelector(X_f[: n - 10, :], y[: n - 10], 0.2, fast_control).select().T_stop >= 1


@pytest.mark.parametrize("selector_class", [core.CTRexSelector, core.CTRexGVSSelector, core.CTRexDASelector])
def test_compiled_selector_keeps_X_alive(signal_data, selector_class):
    # The compiled selector views X and restores it at its end, so X lives as long as it does
    X, y, _, _, _ = signal_data
    X_f = np.array(X, order="F")
    alive = weakref.ref(X_f)
    selector = selector_class(X_f, y, 0.2)
    del X_f
    assert alive() is not None
    del selector
    assert alive() is None


def test_seed_of_the_control_fixes_the_run(signal_data, fast_control):
    X, y, _, _, _ = signal_data
    fast_control.seed = 2**40 + 11  # the seed is 64 bits wide
    first = cx.CTRexSelector(X, y, 0.2, fast_control).select()
    again = cx.CTRexSelector(X, y, 0.2, fast_control).select()
    fast_control.seed = 11  # the low 32 bits alone draw other dummies
    other = cx.CTRexSelector(X, y, 0.2, fast_control).select()
    assert np.array_equal(first.Phi_mat, again.Phi_mat)
    assert not np.array_equal(first.Phi_prime, other.Phi_prime)


@pytest.mark.parametrize("solver_type", [cx.CTSolverType.CTLARS, cx.CTSolverType.CTENET])
def test_scaling_modes_select_identically(signal_data, fast_control, solver_type):
    # One factor on all columns moves no path, and the selector converts lambda2 to the columns that it scaled
    X, y, n, _, _ = signal_data
    norms = np.linalg.norm(X, axis=0)
    fast_control.solver_type = solver_type
    fast_control.solver_params.lambda2 = 3.0
    results = []
    for mode, scales in ((cx.ScalingMode.L2, norms), (cx.ScalingMode.ZSCORE, norms / np.sqrt(n - 1))):
        fast_control.scaling_mode = mode
        selector = cx.CTRexSelector(X, y, 0.2, fast_control)
        assert np.allclose(selector.X_scales, scales)
        results.append(selector.select())
    assert results[0].selected_indices == results[1].selected_indices != []
    assert np.array_equal(results[0].Phi_mat, results[1].Phi_mat)


def test_lloop_strategies(signal_data, fast_control):
    X, y, _, _, _ = signal_data
    fast_control.max_dummy_multiplier = 6
    results = []
    for strategy in (cx.LLoopStrategy.SKIPL, cx.LLoopStrategy.STANDARD, cx.LLoopStrategy.HCONCAT):
        fast_control.lloop_strategy = strategy
        results.append(cx.CTRexSelector(X, y, 0.2, fast_control).select())
    skipl, standard, hconcat = results
    # SKIPL takes the maximum, and the other two stop below it with different draws
    assert skipl.dummy_multiplier_L == 6
    assert standard.dummy_multiplier_L < 6 and hconcat.dummy_multiplier_L < 6
    assert not np.array_equal(standard.Phi_mat, hconcat.Phi_mat)


def test_dummy_distributions(signal_data, fast_control):
    X, y, _, _, _ = signal_data
    occurrences = []
    for distribution in (cx.DummyDistribution.matched(), cx.DummyDistribution.complex_gaussian()):
        fast_control.dummy_distribution = distribution
        occurrences.append(cx.CTRexSelector(X, y, 0.2, fast_control).select().Phi_mat)
    assert not np.array_equal(*occurrences)


def test_matched_dummies_are_the_default_of_every_selector():
    matched = cx.DummyDistribution.Type.MATCHED
    assert cx.DummyDistribution().get_type() == matched
    for control in (cx.CTRexControl(), cx.CTRexGVSControl(), cx.CTRexDAControl()):
        assert control.dummy_distribution.type == matched


@pytest.mark.parametrize("solver_type", [cx.CTSolverType.CTIENET, cx.CTSolverType.CTIENET_AUG])
def test_solver_that_needs_groups_is_refused(signal_data, fast_control, solver_type):
    X, y, _, _, _ = signal_data
    fast_control.solver_type = solver_type
    with pytest.raises(ValueError, match=solver_type.name):
        cx.CTRexSelector(X, y, 0.2, fast_control)


def test_warning_of_a_selector_is_printed_once(signal_data, fast_control, capfd):
    # Columns of norm 80 under NONE, whose contract is the norm 1
    X, y, _, _, _ = signal_data
    fast_control.scaling_mode = cx.ScalingMode.NONE
    cx.CTRexSelector(10.0 * X, y, 0.2, fast_control)
    lines = capfd.readouterr().err.splitlines()
    assert len([line for line in lines if "NONE" in line]) == 1


@pytest.mark.parametrize("field, value", [("exch_tie_alpha", -0.1), ("exch_tie_floor", 1.0)])
def test_tie_band_of_the_control_out_of_range_is_refused(signal_data, fast_control, field, value):
    X, y, _, _, _ = signal_data
    fast_control.solver_type = cx.CTSolverType.CTOMP
    fast_control.solver_params.exch_tie_alpha = 0.25
    setattr(fast_control.solver_params, field, value)
    with pytest.raises(ValueError, match=field):
        cx.CTRexSelector(X, y, 0.2, fast_control)


def test_greedy_solver_turns_the_stagnation_stop_on(signal_data, fast_control):
    X, y, _, p, _ = signal_data
    fast_control.solver_type = cx.CTSolverType.CTOMP
    assert fast_control.tloop_stagnation_stop is None
    selector = cx.CTRexSelector(X, y, 0.2, fast_control)
    assert selector.tloop_stagnation_stop is True
    assert selector.select().selected_var.shape == (p,)


def test_selection_does_not_depend_on_the_threads(signal_data, fast_control):
    X, y, _, _, _ = signal_data
    serial = cx.CTRexSelector(X, y, 0.2, fast_control).select()
    fast_control.parallel_rnd_experiments = True
    fast_control.max_outer_threads = 2
    fast_control.max_inner_threads = 2
    parallel = cx.CTRexSelector(X, y, 0.2, fast_control).select()
    assert np.array_equal(serial.Phi_mat, parallel.Phi_mat)
    assert np.array_equal(serial.selected_var, parallel.selected_var)


def test_control_fields_roundtrip():
    ctrl = cx.CTRexControl()
    ctrl.K = 30
    ctrl.max_dummy_multiplier = 5
    ctrl.opt_thresh = 0.8
    ctrl.solver_params.tol = 1e-9
    assert ctrl.K == 30
    assert ctrl.max_dummy_multiplier == 5
    assert ctrl.opt_thresh == pytest.approx(0.8)
    assert ctrl.solver_params.tol == 1e-9
