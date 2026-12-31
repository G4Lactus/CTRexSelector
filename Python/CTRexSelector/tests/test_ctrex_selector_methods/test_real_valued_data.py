"""Real-valued data and arrays of another memory order: the selectors convert them and run."""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

import ctrex_selector as cx
from ctrex_selector.utils import generate_matched_dummies

# The selector, its control, the fields that are set, and whether every data set below gives a selection.
# T-Rex+DA leaves many of them empty with its default BT, so AR1 stands beside it.
RUNS = [
    (cx.CTRexSelector, cx.CTRexControl, {}, True),
    (cx.CTRexGVSSelector, cx.CTRexGVSControl, {}, True),
    (cx.CTRexDASelector, cx.CTRexDAControl, {}, False),
    (cx.CTRexDASelector, cx.CTRexDAControl, {"da_method": cx.DAMethod.AR1}, True),
]


def _regression(n, p, seed, kind):
    """A regression with three active variables, X in row order (the default of NumPy)."""
    rng = np.random.default_rng(seed)

    def draw(*shape):
        real = rng.standard_normal(shape)
        return real if kind == "real" else (real + 1j * rng.standard_normal(shape)) / np.sqrt(2.0)

    X = draw(n, p)
    y = 1.5 * X[:, [0, 5, 10]].sum(axis=1) + draw(n)
    return X, y


def _run(selector_class, control_class, X, y, **fields):
    control = control_class(seed=11, verbose=False, max_dummy_multiplier=3, **fields)
    return selector_class(X, y, 0.2, control).select()


def _assert_same_run(a, b):
    assert a.selected_indices == b.selected_indices
    assert (a.T_stop, a.T_star, a.num_dummies, a.v_thresh) == (b.T_stop, b.T_star, b.num_dummies, b.v_thresh)
    assert (a.mean_FDP_hat, a.sd_FDP_hat) == (b.mean_FDP_hat, b.sd_FDP_hat)
    assert np.array_equal(a.Phi_mat, b.Phi_mat)
    assert np.array_equal(a.FDP_hat_mat, b.FDP_hat_mat)


@pytest.mark.parametrize("kind", ["real", "complex"])
@pytest.mark.parametrize("n, p", [(100, 40), (60, 90)])
@pytest.mark.parametrize("selector_class, control_class, fields, selects", RUNS,
                         ids=["plain", "GVS", "DA-BT", "DA-AR1"])
def test_type_and_order_do_not_change_the_run(selector_class, control_class, fields, selects, n, p, kind):
    # The reference is the complex128 copy in column order, which the selector takes without a conversion
    for seed in range(4):
        X, y = _regression(n, p, seed, kind)
        assert X.dtype == y.dtype == (np.float64 if kind == "real" else np.complex128)
        reference = _run(selector_class, control_class, np.asfortranarray(X, dtype=np.complex128),
                         y.astype(np.complex128), **fields)
        assert np.any(reference.Phi_mat > 0.0)
        assert reference.selected_indices or not selects
        for order in ("C", "F"):
            X_given, y_given = np.array(X, order=order), y.copy()
            _assert_same_run(_run(selector_class, control_class, X_given, y_given, **fields), reference)
            assert np.allclose(X_given, X, rtol=0.0, atol=1e-13) and np.array_equal(y_given, y)
            if kind == "real" or order == "C":  # a converted array is a copy, so the original keeps its bits
                assert np.array_equal(X_given, X)


def test_mixed_types_are_converted():
    X, y = _regression(60, 20, 0, "real")
    reference = _run(cx.CTRexSelector, cx.CTRexControl, X, y)
    _assert_same_run(_run(cx.CTRexSelector, cx.CTRexControl, X, y + 0j), reference)
    _assert_same_run(_run(cx.CTRexSelector, cx.CTRexControl, X + 0j, y), reference)
    integers = np.round(10 * X).astype(np.int64)
    _assert_same_run(_run(cx.CTRexSelector, cx.CTRexControl, integers, y),
                     _run(cx.CTRexSelector, cx.CTRexControl, integers.astype(np.complex128), y))


@pytest.mark.parametrize("kind", ["real", "complex"])
def test_array_in_row_order_is_converted_once(kind):
    X, y = _regression(2000, 100, 0, kind)
    control = cx.CTRexControl(verbose=False)
    tracemalloc.start()
    try:
        selector = cx.CTRexSelector(X, y, 0.2, control)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert selector.X.nbytes <= peak < 1.5 * selector.X.nbytes


def test_dummy_of_a_real_column_is_real():
    # The default MATCHED takes over the circularity quotient of a column, which is 1 for a real one
    X, _ = _regression(60, 20, 0, "real")
    centered = X - X.mean(axis=0) + 0j
    quotients = np.sum(centered**2, axis=0) / np.sum(np.abs(centered) ** 2, axis=0)
    assert np.allclose(quotients, 1.0)
    D = generate_matched_dummies(60, 20, base_seed=3, quotients=np.ones(20))
    assert np.all(D.imag == 0.0) and np.all(np.linalg.norm(D, axis=0) > 0.0)
