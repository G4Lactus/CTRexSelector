"""The defaults of the controls and the solver structs are those of C++, and a keyword changes its field alone."""

from __future__ import annotations

import pytest

import ctrexselector as cx
from ctrexselector.ctsolvers.ad import CTSolverOptions, CTSolverScalingMode
from ctrexselector.ml_methods import SVDMethod
from ctrexselector.ml_methods.clustering import LinkageMethod

MATCHED = cx.DummyDistribution.Type.MATCHED

# Every field with its default in ctrex_solver_dispatch.hpp and ctsolver_options.hpp
PARAMS = {
    "lambda2": 0.1,
    "tol": 2.0**-52,
    "exch_tie_alpha": 0.0,
    "exch_tie_floor": 0.5,
}
OPTIONS = {
    "normalize": True,
    "intercept": True,
    "precentered": False,
    "scaling_mode": CTSolverScalingMode.L2,
    "verbose": False,
    "n_threads": 1,
    "tol": 2.0**-52,
    "tie_seed": 0,
    "exch_tie_alpha": 0.0,
    "exch_tie_floor": 0.5,
    "lambda2": 0.1,
}

# Every field with its default in ctrex.hpp, ctrex_gvs.hpp and ctrex_da.hpp
BASE = {
    "K": 20,
    "max_dummy_multiplier": 10,
    "use_max_T_stop": True,
    "opt_thresh": 0.75,
    "dummy_distribution": MATCHED,
    "lloop_strategy": cx.LLoopStrategy.STANDARD,
    "parallel_rnd_experiments": False,
    "max_outer_threads": 1,
    "max_inner_threads": 1,
    "center": False,
    "scaling_mode": cx.ScalingMode.L2,
    "solver_type": cx.CTSolverType.CTLARS,
    "solver_params": PARAMS,
    "tloop_stagnation_stop": None,
    "tloop_max_stagnant_steps": 5,
    "seed": -1,
    "verbose": True,
}
GVS = BASE | {
    "solver_type": cx.CTSolverType.CTENET,
    "gvs_type": cx.GVSType.EN,
    "prior_groups": [],
    "group_labels": [],
    "hc_linkage": LinkageMethod.SINGLE,
    "corr_max": 0.5,
    "lambda2": -1.0,
    "lambda2_method": cx.GVSLambda2Method.AUTO,
    "cv_lambda_min_ratio": 1e-3,
    "cv_n_lambda": 100,
    "cv_n_folds": 10,
    "cv_n_lambda2": 100,
    "cv_n_lambda1": 40,
    "cv_dfmax_ratio": 0.8,
    "cv_seed": -1,
    "svd_method": SVDMethod.JACOBI,
}
DA = BASE | {
    "solver_params": PARAMS | {"exch_tie_alpha": 0.25},  # the tie band of CTOMP is on
    "da_method": cx.DAMethod.BT,
    "corr_coef": -2.0,
    "rho_thresh_da": 0.02,
    "hc_linkage": LinkageMethod.SINGLE,
    "hc_grid_length": 0,
    "prior_groups": [],
}
CONTROLS = [(cx.CTRexControl, BASE), (cx.CTRexGVSControl, GVS), (cx.CTRexDAControl, DA)]
STRUCTS = [*CONTROLS, (cx.CTSolverParams, PARAMS), (CTSolverOptions, OPTIONS)]

# One value per field that is not its default
OTHER_BASE = {
    "K": 50,
    "max_dummy_multiplier": 3,
    "use_max_T_stop": False,
    "opt_thresh": 0.9,
    "dummy_distribution": cx.DummyDistribution.complex_gaussian(),
    "lloop_strategy": cx.LLoopStrategy.HCONCAT,
    "parallel_rnd_experiments": True,
    "max_outer_threads": 4,
    "max_inner_threads": 3,
    "center": True,
    "scaling_mode": cx.ScalingMode.ZSCORE,
    "solver_type": cx.CTSolverType.CTOMP,
    "tloop_stagnation_stop": True,
    "tloop_max_stagnant_steps": 7,
    "seed": 2**40 + 1,
    "verbose": False,
}
OTHER_GVS = OTHER_BASE | {
    "gvs_type": cx.GVSType.IEN,
    "prior_groups": [0, 0, 1],
    "group_labels": ["a", "b"],
    "hc_linkage": LinkageMethod.AVERAGE,
    "corr_max": 0.7,
    "lambda2": 1.5,
    "lambda2_method": cx.GVSLambda2Method.CV_1SE_CCD,
    "cv_lambda_min_ratio": 1e-2,
    "cv_n_lambda": 30,
    "cv_n_folds": 5,
    "cv_n_lambda2": 20,
    "cv_n_lambda1": 15,
    "cv_dfmax_ratio": 0.4,
    "cv_seed": 9,
    "svd_method": SVDMethod.DIVIDE_AND_CONQUER,
}
OTHER_DA = OTHER_BASE | {
    "da_method": cx.DAMethod.NN,
    "corr_coef": 0.3,
    "rho_thresh_da": 0.1,
    "hc_linkage": LinkageMethod.COMPLETE,
    "hc_grid_length": 8,
    "prior_groups": [[0, 0, 1], [0, 1, 2]],
}
OTHER_PARAMS = {
    "lambda2": 0.7,
    "tol": 1e-9,
    "exch_tie_alpha": 0.25,
    "exch_tie_floor": 0.6,
}
OTHER_OPTIONS = OTHER_PARAMS | {
    "normalize": False,
    "intercept": False,
    "precentered": True,
    "scaling_mode": CTSolverScalingMode.ZSCORE,
    "verbose": True,
    "n_threads": 3,
    "tie_seed": 2**40 + 1,
}
KEYWORDS = [(struct_class, name, value)
            for struct_class, others in ((cx.CTRexControl, OTHER_BASE), (cx.CTRexGVSControl, OTHER_GVS),
                                         (cx.CTRexDAControl, OTHER_DA), (cx.CTSolverParams, OTHER_PARAMS),
                                         (CTSolverOptions, OTHER_OPTIONS))
            for name, value in others.items()]


def _plain(value):
    """A value that == compares: the type of a dummy distribution, the fields of the solver parameters."""
    if isinstance(value, cx.DummyDistribution):
        return value.type
    if isinstance(value, cx.CTSolverParams):
        return _state(value)
    return value


def _state(struct):
    """Every field of a control or a solver struct with its value."""
    names = [name for name in dir(type(struct)) if isinstance(getattr(type(struct), name), property)]
    return {name: _plain(getattr(struct, name)) for name in names}


@pytest.mark.parametrize("struct_class, defaults", STRUCTS)
def test_defaults_are_those_of_the_cpp_struct(struct_class, defaults):
    assert _state(struct_class()) == defaults


def test_every_field_has_a_keyword_test():
    for struct_class, defaults in STRUCTS:
        tested = {name for row_class, name, _ in KEYWORDS if row_class is struct_class}
        assert tested | {"solver_params"} == set(defaults) | {"solver_params"}  # solver_params has a test of its own


def test_control_left_out_stands_for_the_defaults(signal_data):
    X, y, _, _, _ = signal_data
    for selector_class in (cx.CTRexSelector, cx.CTRexGVSSelector, cx.CTRexDASelector):
        selector = selector_class(X, y, 0.2)
        assert (selector.K, selector.max_dummy_multiplier, selector.use_max_T_stop) == (20, 10, True)


@pytest.mark.parametrize("struct_class, name, value", KEYWORDS,
                         ids=[f"{row[0].__name__}-{row[1]}" for row in KEYWORDS])
def test_keyword_changes_its_field_alone(struct_class, name, value):
    defaults = _state(struct_class())
    state = _state(struct_class(**{name: value}))
    assert state[name] == _plain(value) != defaults[name]
    assert state == defaults | {name: _plain(value)}
    # The keyword and the assignment are the same thing
    struct = struct_class()
    setattr(struct, name, value)
    assert _state(struct) == state


def test_keyword_solver_params():
    params = cx.CTSolverParams(tol=1e-9)
    control = cx.CTRexControl(solver_params=params)
    assert _state(control) == BASE | {"solver_params": PARAMS | {"tol": 1e-9}}
    params.tol = 1e-3  # the control holds a copy
    assert control.solver_params.tol == 1e-9


def test_replaced_solver_params_switch_the_tie_band_of_da_off():
    replaced = cx.CTRexDAControl(solver_params=cx.CTSolverParams(tol=1e-9))
    assert _state(replaced) == DA | {"solver_params": PARAMS | {"tol": 1e-9}}
    # One field that is set in place leaves the band on
    changed = cx.CTRexDAControl()
    changed.solver_params.tol = 1e-9
    assert _state(changed) == DA | {"solver_params": PARAMS | {"tol": 1e-9, "exch_tie_alpha": 0.25}}


def test_several_keywords_and_a_later_assignment():
    control = cx.CTRexGVSControl(seed=7, verbose=False, corr_max=0.6)
    control.K = 30
    assert _state(control) == GVS | {"seed": 7, "verbose": False, "corr_max": 0.6, "K": 30}


@pytest.mark.parametrize("struct_class, defaults", STRUCTS)
def test_unknown_keyword_is_refused_by_name(struct_class, defaults):
    # tFDR is an argument of the selector, and writes_design() a method of the options
    known = next(iter(defaults))
    for name in ("k", "tFDR", "eps", "writes_design", "__class__"):
        with pytest.raises(TypeError, match=rf"{struct_class.__name__}\(\).*'{name}'"):
            struct_class(**{known: defaults[known], name: 1})


def test_field_of_another_control_is_refused():
    with pytest.raises(TypeError, match="'corr_max'"):
        cx.CTRexControl(corr_max=0.6)
    with pytest.raises(TypeError, match="'da_method'"):
        cx.CTRexGVSControl(da_method=cx.DAMethod.NN)


def test_no_positional_argument():
    for struct_class, _ in STRUCTS:
        with pytest.raises(TypeError):
            struct_class(1)


def test_keyword_of_a_wrong_type_is_refused_by_name():
    with pytest.raises(TypeError, match=r"CTRexControl\(\): the keyword 'K' .* str\."):
        cx.CTRexControl(seed=1, K="many")
    with pytest.raises(TypeError, match=r"CTSolverOptions\(\): the keyword 'tol' .* str\."):
        CTSolverOptions(tol="small")
