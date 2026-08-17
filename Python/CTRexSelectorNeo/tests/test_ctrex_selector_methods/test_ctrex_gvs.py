"""GVS Complex T-Rex selector facade."""

from __future__ import annotations

import numpy as np
import pytest

import ctrex_selector_neo as cx


def test_gvs_select_and_info(grouped_data, fast_control):
    X, y, _, p, _ = grouped_data
    selector = cx.CTRexGVSSelector(X, y, tFDR=0.2,
                                   ctrex_control=fast_control,
                                   seed=11, verbose=False)
    result = selector.select()

    assert result.selected_var.shape == (p,)
    info = selector.gvs_info
    assert info.lambda2_used > 0.0
    assert info.max_clusters >= 1
    assert sum(info.cluster_sizes) == p
    assert len(info.cluster_labels) == p


def test_gvs_clustering_recovers_groups(grouped_data, fast_control):
    X, y, _, p, _ = grouped_data
    selector = cx.CTRexGVSSelector(X, y, tFDR=0.2,
                                   ctrex_control=fast_control,
                                   seed=11, verbose=False)
    selector.select()
    # 6 groups of 5 phase-rotated copies at 0.1 noise -> exact recovery
    assert selector.gvs_info.max_clusters == p // 5


def test_gvs_explicit_lambda2_respected(grouped_data, fast_control):
    X, y, _, _, _ = grouped_data
    gvs_ctrl = cx.CTRexGVSControlParameter()
    gvs_ctrl.lambda_2 = 0.42
    selector = cx.CTRexGVSSelector(X, y, tFDR=0.2, gvs_control=gvs_ctrl,
                                   ctrex_control=fast_control,
                                   seed=11, verbose=False)
    selector.select()
    assert selector.gvs_info.lambda2_used == pytest.approx(0.42)


def test_gvs_enet_ccd_oracle(grouped_data, fast_control):
    X, y, _, p, _ = grouped_data
    gvs_ctrl = cx.CTRexGVSControlParameter()
    gvs_ctrl.lambda_method = cx.LambdaSelectionMethod.EnetCCD_1SE
    selector = cx.CTRexGVSSelector(X, y, tFDR=0.2, gvs_control=gvs_ctrl,
                                   ctrex_control=fast_control,
                                   seed=11, verbose=False)
    result = selector.select()
    assert selector.gvs_info.lambda2_used > 0.0
    assert result.selected_var.shape == (p,)


def test_gvs_ienet_oracle_and_diagnostics(grouped_data, fast_control):
    X, y, _, p, _ = grouped_data
    gvs_ctrl = cx.CTRexGVSControlParameter()
    gvs_ctrl.gvs_type = cx.GVSType.cIEN
    gvs_ctrl.lambda_method = cx.LambdaSelectionMethod.IenetCCD_1SE
    gvs_ctrl.cv_n_lambda2 = 15  # keep the 2D scan cheap in tests
    gvs_ctrl.cv_n_lambda1 = 12
    selector = cx.CTRexGVSSelector(X, y, tFDR=0.2, gvs_control=gvs_ctrl,
                                   ctrex_control=fast_control,
                                   seed=11, verbose=False)
    result = selector.select()
    assert selector.gvs_info.lambda2_used > 0.0
    assert result.selected_var.shape == (p,)
    diag = selector.lambda2_cv_diagnostics
    assert diag.ran
    assert diag.seconds > 0.0
    assert diag.support_cap > 0


def test_gvs_ienet_oracle_requires_ien_track(grouped_data, fast_control):
    X, y, _, _, _ = grouped_data
    gvs_ctrl = cx.CTRexGVSControlParameter()
    gvs_ctrl.gvs_type = cx.GVSType.cEN
    gvs_ctrl.lambda_method = cx.LambdaSelectionMethod.IenetCCD_1SE
    selector = cx.CTRexGVSSelector(X, y, tFDR=0.2, gvs_control=gvs_ctrl,
                                   ctrex_control=fast_control,
                                   seed=11, verbose=False)
    with pytest.raises(ValueError):
        selector.select()


def test_gvs_explicit_lambda2_skips_tuner(grouped_data, fast_control):
    X, y, _, _, _ = grouped_data
    gvs_ctrl = cx.CTRexGVSControlParameter()
    gvs_ctrl.lambda_2 = 0.42
    selector = cx.CTRexGVSSelector(X, y, tFDR=0.2, gvs_control=gvs_ctrl,
                                   ctrex_control=fast_control,
                                   seed=11, verbose=False)
    selector.select()
    assert not selector.lambda2_cv_diagnostics.ran


@pytest.mark.parametrize("gvs_type", [cx.GVSType.cEN, cx.GVSType.cIEN])
def test_gvs_types(grouped_data, fast_control, gvs_type):
    X, y, _, p, _ = grouped_data
    gvs_ctrl = cx.CTRexGVSControlParameter()
    gvs_ctrl.gvs_type = gvs_type
    gvs_ctrl.cv_n_lambda2 = 15  # not a tuner test: keep the 2D scan cheap
    gvs_ctrl.cv_n_lambda1 = 12
    selector = cx.CTRexGVSSelector(X, y, tFDR=0.2, gvs_control=gvs_ctrl,
                                   ctrex_control=fast_control,
                                   seed=11, verbose=False)
    result = selector.select()
    assert result.selected_var.shape == (p,)
    assert set(np.unique(result.selected_var)).issubset({0, 1})
