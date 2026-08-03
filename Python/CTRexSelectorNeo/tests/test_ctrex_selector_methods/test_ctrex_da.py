"""Dependency-aware Complex T-Rex selector facade."""

from __future__ import annotations

import numpy as np
import pytest

import ctrex_selector_neo as cx


@pytest.mark.parametrize("method", [
    cx.DAMethod.AR1,
    cx.DAMethod.EQUI,
    cx.DAMethod.BT,
    cx.DAMethod.NN,
])
def test_da_methods(grouped_data, fast_control, method):
    X, y, _, p, _ = grouped_data
    da_ctrl = cx.CTRexDAControlParameter()
    da_ctrl.method = method
    selector = cx.CTRexDASelector(X, y, tFDR=0.2, da_control=da_ctrl,
                                  ctrex_control=fast_control,
                                  seed=11, verbose=False)
    result = selector.select()

    assert result.method == method
    assert result.selected_var.shape == (p,)
    is_bt_style = method in (cx.DAMethod.BT, cx.DAMethod.NN)
    assert (len(result.rho_grid) > 0) == is_bt_style


def test_da_result_fields(grouped_data, fast_control):
    X, y, _, _, _ = grouped_data
    da_ctrl = cx.CTRexDAControlParameter()
    da_ctrl.method = cx.DAMethod.BT
    selector = cx.CTRexDASelector(X, y, tFDR=0.2, da_control=da_ctrl,
                                  ctrex_control=fast_control,
                                  seed=11, verbose=False)
    result = selector.select()

    assert isinstance(result.rho_thresh, float)
    assert isinstance(result.cor_coef, float)
    assert isinstance(result.fdp_hat_array_bt, list)
    assert isinstance(result.phi_array_bt, list)
    assert len(result.fdp_hat_array_bt) == len(result.rho_grid)
    # The base SelectionResult fields are inherited
    assert result.phi_prime.ndim == 1


def test_da_base_properties_work(grouped_data, fast_control):
    X, y, _, p, _ = grouped_data
    selector = cx.CTRexDASelector(X, y, tFDR=0.2,
                                  ctrex_control=fast_control,
                                  seed=11, verbose=False)
    selector.select()
    assert selector.num_selected == int(selector.selected_var.sum())
    assert all(0 <= j < p for j in selector.selected_indices)


def test_da_prior_groups(grouped_data, fast_control):
    X, y, _, p, _ = grouped_data
    level = [j // 5 for j in range(p)]
    da_ctrl = cx.CTRexDAControlParameter()
    da_ctrl.prior_groups = [level, level]
    selector = cx.CTRexDASelector(X, y, tFDR=0.2, da_control=da_ctrl,
                                  ctrex_control=fast_control,
                                  seed=11, verbose=False)
    result = selector.select()
    assert result.method == cx.DAMethod.PRIOR_GROUPS
    # Constrained sub-clustering: the rho grid is subsampled from the pooled
    # within-group dendrogram heights (default length min(20, p)) and ends at
    # the conservative rho = 1 singleton anchor.
    assert len(result.rho_grid) == min(20, p)
    assert result.rho_grid[-1] == 1.0


def test_da_validation_raises(grouped_data, fast_control):
    X, y, _, _, _ = grouped_data
    da_ctrl = cx.CTRexDAControlParameter()
    da_ctrl.rho_thr_DA = 1.5
    with pytest.raises(Exception):
        cx.CTRexDASelector(X, y, tFDR=0.2, da_control=da_ctrl,
                           ctrex_control=fast_control, seed=11, verbose=False)
