"""GVS Complex T-Rex selector facade."""

from __future__ import annotations

import numpy as np
import pytest

import ctrex_selector as cx
from ctrex_selector.ml_methods import SVDMethod


def test_gvs_select_and_result(grouped_data, fast_gvs_control):
    X, y, _, p, _ = grouped_data
    selector = cx.CTRexGVSSelector(X, y, 0.2, fast_gvs_control)
    result = selector.select()

    assert isinstance(result, cx.CTRexGVSResult) and isinstance(result, cx.CTRexResult)
    assert result.selected_var.shape == (p,)
    assert result.gvs_type == cx.GVSType.EN
    assert result.num_groups >= 1
    assert result.hc_linkage_used == "single"
    assert result.assigned_groups.shape == (p,)
    assert set(result.assigned_groups) == set(range(result.num_groups))  # 0-based, no gaps
    assert result.group_labels == []
    # Every getter reads the field of the result
    for name in ("gvs_type", "lambda2_used", "num_groups", "hc_linkage_used", "group_labels", "T_star"):
        assert getattr(selector, name) == getattr(result, name), name
    assert np.array_equal(selector.assigned_groups, result.assigned_groups)
    assert np.array_equal(selector.get_result().selected_var, result.selected_var)


def test_gvs_result_before_a_run(grouped_data, fast_gvs_control):
    X, y, _, _, _ = grouped_data
    result = cx.CTRexGVSSelector(X, y, 0.2, fast_gvs_control).get_result()
    assert (result.lambda2_used, result.num_groups) == (-1.0, 0)
    assert result.assigned_groups.size == 0


def test_gvs_clustering_recovers_groups(grouped_data, fast_gvs_control):
    X, y, _, p, _ = grouped_data
    selector = cx.CTRexGVSSelector(X, y, 0.2, fast_gvs_control)
    selector.select()
    # 6 groups of 5 phase-rotated copies at 0.1 noise -> exact recovery
    assert selector.num_groups == p // 5
    assert np.array_equal(selector.assigned_groups, np.arange(p) // 5)


def test_gvs_prior_groups_and_labels(grouped_data, fast_gvs_control):
    X, y, _, p, _ = grouped_data
    fast_gvs_control.prior_groups = [j // 10 for j in range(p)]
    fast_gvs_control.group_labels = ["a", "b", "c"]
    result = cx.CTRexGVSSelector(X, y, 0.2, fast_gvs_control).select()
    assert (result.num_groups, result.hc_linkage_used) == (3, "prior")
    assert result.group_labels == ["a", "b", "c"]
    assert np.array_equal(result.assigned_groups, np.arange(p) // 10)


def test_gvs_group_labels_need_prior_groups(grouped_data, fast_gvs_control):
    X, y, _, _, _ = grouped_data
    fast_gvs_control.group_labels = ["a", "b", "c"]
    with pytest.raises(ValueError, match="group_labels"):
        cx.CTRexGVSSelector(X, y, 0.2, fast_gvs_control)


def test_gvs_explicit_lambda2_respected(grouped_data, fast_gvs_control):
    X, y, _, _, _ = grouped_data
    fast_gvs_control.lambda2 = 0.42
    selector = cx.CTRexGVSSelector(X, y, 0.2, fast_gvs_control)
    selector.select()
    assert selector.lambda2_used == pytest.approx(0.42)
    assert not selector.lambda2_cv_diagnostics.ran


def test_gvs_en_track_default_is_the_fixed_lambda2(grouped_data, fast_gvs_control):
    # No value and no rule: the EN track takes a fixed lambda2 and runs no cross-validation
    X, y, _, _, _ = grouped_data
    selector = cx.CTRexGVSSelector(X, y, 0.2, fast_gvs_control)
    result = selector.select()
    assert result.lambda2_used == cx.CTRexGVSSelector.default_lambda2_en == 3.0
    assert not selector.lambda2_cv_diagnostics.ran
    assert not result.lambda2_cv_diagnostics.ran


def test_gvs_ridge_cv_rule(grouped_data, fast_gvs_control):
    X, y, _, p, _ = grouped_data
    fast_gvs_control.lambda2_method = cx.GVSLambda2Method.CV_1SE_CCD
    selector = cx.CTRexGVSSelector(X, y, 0.2, fast_gvs_control)
    result = selector.select()
    assert result.lambda2_used > 0.0
    assert result.lambda2_cv_diagnostics.ran
    assert result.selected_var.shape == (p,)


def test_gvs_ienet_rule_and_diagnostics(grouped_data, fast_gvs_control):
    X, y, _, p, _ = grouped_data
    fast_gvs_control.gvs_type = cx.GVSType.IEN
    fast_gvs_control.lambda2_method = cx.GVSLambda2Method.CV_1SE_IEN_CCD
    fast_gvs_control.cv_n_lambda2 = 15  # keep the 2D scan cheap in tests
    fast_gvs_control.cv_n_lambda1 = 12
    selector = cx.CTRexGVSSelector(X, y, 0.2, fast_gvs_control)
    result = selector.select()
    assert result.lambda2_used > 0.0
    assert result.selected_var.shape == (p,)
    diag = selector.lambda2_cv_diagnostics
    assert diag.ran
    assert diag.seconds > 0.0
    assert diag.support_cap > 0
    assert diag.num_profile_at_edge >= 0


@pytest.mark.parametrize("rule", [
    cx.GVSLambda2Method.CV_1SE_IEN_CCD,
    cx.GVSLambda2Method.CV_MIN_IEN_CCD,
])
def test_gvs_ienet_rule_requires_ien_track(grouped_data, fast_gvs_control, rule):
    X, y, _, _, _ = grouped_data
    X_f = np.asfortranarray(X)
    X_before = X_f.copy()
    fast_gvs_control.gvs_type = cx.GVSType.EN
    fast_gvs_control.lambda2_method = rule
    with pytest.raises(ValueError, match="gvs_type = IEN"):
        cx.CTRexGVSSelector(X_f, y, 0.2, fast_gvs_control)
    assert np.array_equal(X_f, X_before)  # refused at construction, before X is touched


@pytest.mark.parametrize("gvs_type", [cx.GVSType.EN, cx.GVSType.IEN])
def test_gvs_types(grouped_data, fast_gvs_control, gvs_type):
    X, y, _, p, _ = grouped_data
    fast_gvs_control.gvs_type = gvs_type
    fast_gvs_control.cv_n_lambda2 = 15  # not a tuner test: keep the 2D scan cheap
    fast_gvs_control.cv_n_lambda1 = 12
    result = cx.CTRexGVSSelector(X, y, 0.2, fast_gvs_control).select()
    assert result.gvs_type == gvs_type
    assert result.selected_var.shape == (p,)
    assert set(np.unique(result.selected_var)).issubset({0, 1})


@pytest.mark.parametrize("gvs_type, native, augmented, other", [
    (cx.GVSType.EN, cx.CTSolverType.CTENET, cx.CTSolverType.CTENET_AUG, cx.CTSolverType.CTIENET),
    (cx.GVSType.IEN, cx.CTSolverType.CTIENET, cx.CTSolverType.CTIENET_AUG, cx.CTSolverType.CTENET_AUG),
])
def test_gvs_solver_of_the_track(grouped_data, fast_gvs_control, gvs_type, native, augmented, other):
    # The solver by row augmentation is the cross-check of the native one
    X, y, _, _, _ = grouped_data
    fast_gvs_control.gvs_type = gvs_type
    fast_gvs_control.lambda2 = 1.0
    results = []
    for solver_type in (native, augmented):
        fast_gvs_control.solver_type = solver_type
        results.append(cx.CTRexGVSSelector(X, y, 0.2, fast_gvs_control).select())
    assert np.array_equal(results[0].selected_var, results[1].selected_var)
    # A solver of the other track is refused
    fast_gvs_control.solver_type = other
    with pytest.raises(ValueError, match=rf"gvs_type = {gvs_type.name}\. Got: {other.name}\."):
        cx.CTRexGVSSelector(X, y, 0.2, fast_gvs_control)


def test_gvs_solver_defaults_and_refusal(grouped_data, fast_gvs_control):
    X, y, _, _, _ = grouped_data
    assert fast_gvs_control.solver_type == cx.CTSolverType.CTENET
    fast_gvs_control.solver_type = cx.CTSolverType.CTLARS
    with pytest.raises(ValueError, match="CTLARS"):
        cx.CTRexGVSSelector(X, y, 0.2, fast_gvs_control)


def test_gvs_svd_method(grouped_data, fast_gvs_control):
    X, y, _, p, _ = grouped_data
    for method in (SVDMethod.JACOBI, SVDMethod.DIVIDE_AND_CONQUER):
        fast_gvs_control.svd_method = method
        result = cx.CTRexGVSSelector(X, y, 0.2, fast_gvs_control).select()
        assert result.selected_var.shape == (p,)
    # A number that is no method is refused
    fast_gvs_control.svd_method = SVDMethod(9)
    with pytest.raises(ValueError, match="svd_method"):
        cx.CTRexGVSSelector(X, y, 0.2, fast_gvs_control)


def test_gvs_takes_no_other_control(grouped_data, fast_control, fast_da_control):
    X, y, _, _, _ = grouped_data
    for control in (fast_control, fast_da_control):
        with pytest.raises(TypeError):
            cx.CTRexGVSSelector(X, y, 0.2, control)
