"""Dependency-aware Complex T-Rex selector facade."""

from __future__ import annotations

import numpy as np
import pytest

import ctrexselector as cx
from ctrexselector.ml_methods.clustering import LinkageMethod


@pytest.mark.parametrize("method", [
    cx.DAMethod.AR1,
    cx.DAMethod.BT,
    cx.DAMethod.NN,
])
def test_da_methods(grouped_data, fast_da_control, method):
    X, y, _, p, _ = grouped_data
    fast_da_control.da_method = method
    result = cx.CTRexDASelector(X, y, 0.2, fast_da_control).select()

    assert result.da_method_used == method
    assert result.selected_var.shape == (p,)
    is_bt_style = method in (cx.DAMethod.BT, cx.DAMethod.NN)
    assert (len(result.rho_grid) > 0) == is_bt_style
    if not is_bt_style:
        assert result.rho_thresh == cx.NO_RHO_THRESH
        assert -1.0 <= result.corr_coef_used <= 1.0


def test_da_result_fields(grouped_data, fast_da_control):
    X, y, _, _, _ = grouped_data
    fast_da_control.da_method = cx.DAMethod.BT
    selector = cx.CTRexDASelector(X, y, 0.2, fast_da_control)
    result = selector.select()

    assert isinstance(result, cx.CTRexDAResult) and isinstance(result, cx.CTRexResult)
    assert isinstance(result.rho_thresh, float)
    assert isinstance(result.corr_coef_used, float)
    assert isinstance(result.FDP_hat_array_bt, list)
    assert isinstance(result.Phi_array_bt, list)
    assert len(result.FDP_hat_array_bt) == len(result.rho_grid)
    assert len(result.R_array_bt) == len(result.rho_grid)
    # The base CTRexResult fields are inherited
    assert result.Phi_prime.ndim == 1
    # Every getter reads the field of the result
    for name in ("da_method_used", "corr_coef_used", "rho_thresh", "T_star"):
        assert getattr(selector, name) == getattr(result, name), name
    assert np.array_equal(selector.rho_grid, result.rho_grid)
    for name in ("FDP_hat_array_bt", "Phi_array_bt", "R_array_bt"):
        assert np.array_equal(getattr(selector, name), getattr(result, name)), name


def test_da_base_properties_work(signal_data, fast_da_control):
    # AR1 on columns without groups gives a selection
    X, y, _, _, _ = signal_data
    fast_da_control.da_method = cx.DAMethod.AR1
    selector = cx.CTRexDASelector(X, y, 0.2, fast_da_control)
    result = selector.select()
    assert selector.num_selected == len(result.selected_indices) > 0
    assert selector.selected_indices == result.selected_indices
    assert np.array_equal(selector.selected_var, result.selected_var)


def test_da_prior_groups(grouped_data, fast_da_control):
    X, y, _, p, _ = grouped_data
    level = [j // 5 for j in range(p)]
    fast_da_control.prior_groups = [level, level]
    result = cx.CTRexDASelector(X, y, 0.2, fast_da_control).select()
    assert result.da_method_used == cx.DAMethod.PRIOR_GROUPS
    # Constrained sub-clustering: the rho grid is subsampled from the pooled
    # within-group dendrogram heights (default length min(20, p)) and ends at
    # the conservative rho = 1 anchor.
    assert len(result.rho_grid) == min(20, p)
    assert result.rho_grid[-1] == 1.0


def test_da_ar1_supplied_coefficient(grouped_data, fast_da_control):
    X, y, _, _, _ = grouped_data
    fast_da_control.da_method = cx.DAMethod.AR1
    fast_da_control.corr_coef = 0.25
    selector = cx.CTRexDASelector(X, y, 0.2, fast_da_control)
    selector.select()
    assert selector.corr_coef_used == 0.25


def test_da_ar1_estimates_by_the_mean_modulus(grouped_data, fast_da_control):
    # The columns of a group are copies with random phases, which the moduli do not see
    X, y, _, p, _ = grouped_data
    fast_da_control.da_method = cx.DAMethod.AR1
    selector = cx.CTRexDASelector(X, y, 0.2, fast_da_control)
    selector.select()
    unit = X / np.linalg.norm(X, axis=0)
    coherence = [abs(np.vdot(unit[:, j], unit[:, j + 1])) for j in range(p - 1)]
    assert selector.corr_coef_used == pytest.approx(np.mean(coherence), abs=1e-12)
    assert selector.corr_coef_used > 0.7


def test_da_methods_are_those_of_the_library(grouped_data, fast_da_control):
    assert list(cx.DAMethod.__members__) == ["AR1", "BT", "NN", "PRIOR_GROUPS"]
    # A number that is no method is refused, also beside prior groups
    X, y, _, p, _ = grouped_data
    fast_da_control.da_method = cx.DAMethod(4)
    for groups in ([], [[j // 5 for j in range(p)]]):
        fast_da_control.prior_groups = groups
        with pytest.raises(ValueError, match="da_method"):
            cx.CTRexDASelector(X, y, 0.2, fast_da_control)


def test_da_validation_raises(grouped_data, fast_da_control):
    X, y, _, _, _ = grouped_data
    fast_da_control.rho_thresh_da = 1.5
    with pytest.raises(ValueError, match="rho_thresh_da"):
        cx.CTRexDASelector(X, y, 0.2, fast_da_control)


def test_da_refuses_a_grid_of_one_point(grouped_data, fast_da_control):
    X, y, _, p, _ = grouped_data
    fast_da_control.hc_grid_length = 1
    with pytest.raises(ValueError, match="hc_grid_length = 1 leaves da_method = BT"):
        cx.CTRexDASelector(X, y, 0.2, fast_da_control)
    fast_da_control.prior_groups = [[j // 5 for j in range(p)]]
    with pytest.raises(ValueError, match="hc_grid_length = 1 leaves da_method = PRIOR_GROUPS"):
        cx.CTRexDASelector(X, y, 0.2, fast_da_control)
    # NN takes its one point at rho = 0, where all columns are neighbors
    fast_da_control.prior_groups = []
    fast_da_control.da_method = cx.DAMethod.NN
    assert list(cx.CTRexDASelector(X, y, 0.2, fast_da_control).select().rho_grid) == [0.0]


def test_da_warns_of_prior_groups_without_a_pair(grouped_data, fast_da_control, capfd):
    X, y, _, p, _ = grouped_data
    fast_da_control.prior_groups = [list(range(p))]
    result = cx.CTRexDASelector(X, y, 0.2, fast_da_control).select()
    lines = capfd.readouterr().err.splitlines()
    assert len([line for line in lines if "no group of prior_groups holds two columns" in line]) == 1
    assert result.selected_indices == [] and list(result.rho_grid) == [1.0]


def test_da_takes_wpgma_linkage(grouped_data, fast_da_control):
    # The rho grid comes from the merge heights, which differ from those of average linkage
    X, y, _, p, _ = grouped_data
    grids = []
    for linkage in (LinkageMethod.AVERAGE, LinkageMethod.WPGMA):
        fast_da_control.hc_linkage = linkage
        grids.append(cx.CTRexDASelector(X, y, 0.2, fast_da_control).select().rho_grid)
    assert len(grids[0]) == len(grids[1]) == min(20, p)
    assert np.max(np.abs(grids[0] - grids[1])) > 1e-6


def test_da_refuses_ward_linkage(grouped_data, fast_da_control):
    X, y, _, _, _ = grouped_data
    fast_da_control.hc_linkage = LinkageMethod.WARD
    with pytest.raises(ValueError):
        cx.CTRexDASelector(X, y, 0.2, fast_da_control)
