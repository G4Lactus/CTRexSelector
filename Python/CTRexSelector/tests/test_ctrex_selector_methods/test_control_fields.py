"""The fields of the controls and options reach the C++ member of their name."""

from __future__ import annotations

import numpy as np
import pytest

import ctrex_selector as cx
from ctrex_selector.ctsolvers import CTSolverOptions


def _numeric_fields(obj):
    """Names of the writable int and float fields of a bound object, without the flags."""
    names = [name for name in dir(type(obj)) if not name.startswith("_")
             and isinstance(getattr(type(obj), name), property)]
    return [name for name in names if type(getattr(obj, name)) in (int, float)]


@pytest.mark.parametrize("bound_class, count", [
    (cx.CTRexControl, 7),
    (cx.CTRexGVSControl, 15),
    (cx.CTRexDAControl, 10),
    (cx.CTSolverParams, 4),
    (CTSolverOptions, 6),
])
def test_no_two_fields_share_a_member(bound_class, count):
    obj = bound_class()
    names = _numeric_fields(obj)
    assert len(names) == count
    values = {name: type(getattr(obj, name))(k) for k, name in enumerate(names, start=100)}
    for name, value in values.items():
        setattr(obj, name, value)
    assert {name: getattr(obj, name) for name in names} == values


# One value out of range per field. The refusal of the C++ library names the member that it read.
REFUSED = [
    (cx.CTRexSelector, cx.CTRexControl, "K", 1),
    (cx.CTRexSelector, cx.CTRexControl, "max_dummy_multiplier", 0),
    (cx.CTRexSelector, cx.CTRexControl, "opt_thresh", 1.5),
    (cx.CTRexSelector, cx.CTRexControl, "max_outer_threads", 0),
    (cx.CTRexSelector, cx.CTRexControl, "max_inner_threads", 0),
    (cx.CTRexSelector, cx.CTRexControl, "tloop_max_stagnant_steps", 0),
    (cx.CTRexGVSSelector, cx.CTRexGVSControl, "corr_max", 1.5),
    (cx.CTRexGVSSelector, cx.CTRexGVSControl, "lambda2", float("inf")),
    (cx.CTRexDASelector, cx.CTRexDAControl, "hc_grid_length", 10**6),
    (cx.CTRexDASelector, cx.CTRexDAControl, "rho_thresh_da", 1.5),
]


@pytest.mark.parametrize("selector_class, control_class, field, value", REFUSED,
                         ids=[f"{row[1].__name__}-{row[2]}" for row in REFUSED])
def test_refusal_names_the_field(signal_data, selector_class, control_class, field, value):
    X, y, _, _, _ = signal_data
    control = control_class()
    setattr(control, field, value)
    with pytest.raises(ValueError, match=rf"{selector_class.__name__}: {field}\b"):
        selector_class(X, y, 0.2, control)


@pytest.mark.parametrize("field, value", [("lambda2", -1.0), ("tol", 0.0)])
def test_refusal_names_the_solver_parameter(signal_data, field, value):
    X, y, _, _, _ = signal_data
    control = cx.CTRexControl()
    setattr(control.solver_params, field, value)
    with pytest.raises(ValueError, match=rf"solver_params\.{field}\b"):
        cx.CTRexSelector(X, y, 0.2, control)


@pytest.mark.parametrize("gvs_type, rule, field, value", [
    (cx.GVSType.EN, cx.GVSLambda2Method.CV_1SE_CCD, "cv_n_lambda", 0),
    (cx.GVSType.EN, cx.GVSLambda2Method.CV_1SE_CCD, "cv_n_folds", 1),
    (cx.GVSType.IEN, cx.GVSLambda2Method.CV_1SE_IEN_CCD, "cv_n_lambda2", 0),
    (cx.GVSType.IEN, cx.GVSLambda2Method.CV_1SE_IEN_CCD, "cv_n_lambda1", 0),
])
def test_refusal_names_the_cv_size(signal_data, gvs_type, rule, field, value):
    # These sizes are checked for the rule that will run
    X, y, _, _, _ = signal_data
    control = cx.CTRexGVSControl()
    control.gvs_type = gvs_type
    control.lambda2_method = rule
    setattr(control, field, value)
    with pytest.raises(ValueError, match=rf"\b{field} = {value}\b"):
        cx.CTRexGVSSelector(X, y, 0.2, control)


def test_flags_of_the_solver_options():
    # Flags of one type: each is set alone
    for name in ("normalize", "intercept", "precentered", "verbose"):
        options = CTSolverOptions()
        before = {other: getattr(options, other) for other in ("normalize", "intercept", "precentered", "verbose")}
        setattr(options, name, not before[name])
        after = {other: getattr(options, other) for other in before}
        assert after == {**before, name: not before[name]}


def test_center_removes_the_means(signal_data):
    X, y, _, _, _ = signal_data
    control = cx.CTRexControl()
    control.center = True
    selector = cx.CTRexSelector(X, y, 0.2, control)
    assert np.allclose(selector.X_means, X.mean(axis=0))
    assert np.isclose(selector.y_mean, y.mean())
