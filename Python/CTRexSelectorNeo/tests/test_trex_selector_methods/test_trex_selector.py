"""Base Complex T-Rex selector facade."""

from __future__ import annotations

import numpy as np
import pytest

import ctrex_selector_neo as cx


def test_instantiation(signal_data, fast_control):
    X, y, _, _, _ = signal_data
    selector = cx.CTRexSelector(X, y, tFDR=0.2, ctrl=fast_control,
                                seed=11, verbose=False)
    assert selector.X.flags.f_contiguous
    assert selector.X.dtype == np.complex128


def test_dimension_mismatch_raises(signal_data, fast_control):
    X, y, _, _, _ = signal_data
    with pytest.raises(Exception):
        cx.CTRexSelector(X, y[:-1], tFDR=0.2, ctrl=fast_control,
                         seed=11, verbose=False)


def test_invalid_tfdr_raises(signal_data, fast_control):
    X, y, _, _, _ = signal_data
    with pytest.raises(Exception):
        cx.CTRexSelector(X, y, tFDR=1.5, ctrl=fast_control,
                         seed=11, verbose=False)


def test_select_result_fields(signal_data, fast_control):
    X, y, _, p, _ = signal_data
    selector = cx.CTRexSelector(X, y, tFDR=0.2, ctrl=fast_control,
                                seed=11, verbose=False)
    result = selector.select()

    assert result.selected_var.shape == (p,)
    assert set(np.unique(result.selected_var)).issubset({0, 1})
    assert isinstance(result.v_thresh, float)
    assert result.T_stop >= 1
    assert result.num_dummies % p == 0
    assert result.fdp_hat_mat.ndim == 2
    assert result.phi_mat.shape[1] == p
    assert result.phi_prime.shape == (p,)
    assert result.voting_grid.ndim == 1


def test_properties_consistent(signal_data, fast_control):
    X, y, _, p, _ = signal_data
    selector = cx.CTRexSelector(X, y, tFDR=0.2, ctrl=fast_control,
                                seed=11, verbose=False)
    selector.select()

    assert selector.num_selected == int(selector.selected_var.sum())
    assert all(0 <= j < p for j in selector.selected_indices)
    assert all(selector.selected_var[j] == 1 for j in selector.selected_indices)
    assert selector.T_stop >= 1 and selector.L >= 1


def test_signal_recovered(signal_data, fast_control):
    X, y, _, _, support = signal_data
    selector = cx.CTRexSelector(X, y, tFDR=0.2, ctrl=fast_control,
                                seed=11, verbose=False)
    selector.select()
    # The planted signal dominates at SNR ~8: expect most of it selected
    assert len(set(selector.selected_indices) & set(support)) >= 2


def test_caller_X_restored_after_select(signal_data, fast_control):
    # X is normalized in place through the zero-copy Eigen::Map during
    # select() and restored to the original values on return.
    X, y, _, _, _ = signal_data
    X_f = np.asfortranarray(X, dtype=np.complex128)
    X_before = X_f.copy()
    selector = cx.CTRexSelector(X_f, y, tFDR=0.2, ctrl=fast_control,
                                seed=11, verbose=False)
    assert selector.X is X_f  # complex128 F-order writable: zero-copy
    assert not np.allclose(X_f, X_before)  # currently normalized
    selector.select()
    assert np.allclose(X_f, X_before, atol=1e-12)


def test_X_restored_on_garbage_collection(signal_data, fast_control):
    X, y, _, _, _ = signal_data
    X_f = np.asfortranarray(X, dtype=np.complex128)
    X_before = X_f.copy()
    selector = cx.CTRexSelector(X_f, y, tFDR=0.2, ctrl=fast_control,
                                seed=11, verbose=False)
    del selector  # never ran select(); destructor must restore
    assert np.allclose(X_f, X_before, atol=1e-12)


def test_second_selector_on_same_buffer_raises(signal_data, fast_control):
    X, y, _, _, _ = signal_data
    X_f = np.asfortranarray(X, dtype=np.complex128)
    first = cx.CTRexSelector(X_f, y, tFDR=0.2, ctrl=fast_control,
                             seed=11, verbose=False)
    with pytest.raises(RuntimeError):
        cx.CTRexSelector(X_f, y, tFDR=0.2, ctrl=fast_control,
                         seed=12, verbose=False)
    # After the first restores (select() end), the buffer is free again.
    first.select()
    cx.CTRexSelector(X_f, y, tFDR=0.2, ctrl=fast_control,
                     seed=12, verbose=False)


def test_second_select_call_raises(signal_data, fast_control):
    X, y, _, _, _ = signal_data
    selector = cx.CTRexSelector(X, y, tFDR=0.2, ctrl=fast_control,
                                seed=11, verbose=False)
    selector.select()
    with pytest.raises(RuntimeError):
        selector.select()


@pytest.mark.parametrize("mode", [cx.ScalingMode.L2, cx.ScalingMode.ZSCORE])
def test_scaling_modes_select_identically(signal_data, fast_control, mode):
    # Uniform column rescaling leaves the LARS path order invariant, so both
    # modes must produce the same selection for the plain CTRex.
    X, y, _, p, _ = signal_data
    fast_control.scaling_mode = mode
    selector = cx.CTRexSelector(X, y, tFDR=0.2, ctrl=fast_control,
                                seed=11, verbose=False)
    result = selector.select()
    baseline_ctrl = cx.CTRexControlParameter()
    baseline_ctrl.K = fast_control.K
    baseline_ctrl.max_dummy_multiplier = fast_control.max_dummy_multiplier
    baseline = cx.CTRexSelector(X, y, tFDR=0.2, ctrl=baseline_ctrl,
                                seed=11, verbose=False).select()
    assert np.array_equal(result.selected_var, baseline.selected_var)


@pytest.mark.parametrize("strategy", [
    cx.LLoopStrategy.SKIPL,
    cx.LLoopStrategy.STANDARD,
    cx.LLoopStrategy.HCONCAT,
])
def test_lloop_strategies(signal_data, fast_control, strategy):
    X, y, _, p, _ = signal_data
    fast_control.lloop_strategy = strategy
    selector = cx.CTRexSelector(X, y, tFDR=0.2, ctrl=fast_control,
                                seed=11, verbose=False)
    result = selector.select()
    assert result.selected_var.shape == (p,)


@pytest.mark.parametrize("dist_factory", [
    cx.DummyDistribution.ComplexGaussian,
    cx.DummyDistribution.ComplexCircularUniform,
])
def test_dummy_distributions(signal_data, fast_control, dist_factory):
    X, y, _, p, _ = signal_data
    fast_control.dummy_distribution = dist_factory()
    selector = cx.CTRexSelector(X, y, tFDR=0.2, ctrl=fast_control,
                                seed=11, verbose=False)
    result = selector.select()
    assert result.selected_var.shape == (p,)


def test_control_parameter_roundtrip():
    ctrl = cx.CTRexControlParameter()
    ctrl.K = 30
    ctrl.max_dummy_multiplier = 5
    ctrl.opt_threshold = 0.8
    assert ctrl.K == 30
    assert ctrl.max_dummy_multiplier == 5
    assert ctrl.opt_threshold == pytest.approx(0.8)
