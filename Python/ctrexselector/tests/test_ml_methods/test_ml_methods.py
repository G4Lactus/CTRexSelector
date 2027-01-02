"""ML methods layer: scalers, moments, clustering, ridge, enet, SVD, PCA."""

from __future__ import annotations

import numpy as np
import pytest

from ctrexselector import ml_methods as ml, utils
from ctrexselector.ctsolvers.ad import CTSolverOptions
from ctrexselector.ctsolvers.ad.lars_based import CTSolverLARS
from ctrexselector.ml_methods.clustering import (
    LinkageMethod,
    agglomerative_cluster,
    cut_tree_by_height,
    group_indices_by_label,
)


@pytest.fixture()
def X(rng):
    return (rng.standard_normal((40, 8))
            + 1j * rng.standard_normal((40, 8))) / np.sqrt(2)


@pytest.fixture()
def y(rng):
    return (rng.standard_normal(40) + 1j * rng.standard_normal(40)) / np.sqrt(2)


def test_z_score_scaler(X):
    scaler = ml.ZScoreScaler()
    X_scaled = scaler.fit_transform(X)
    stds = scaler.get_scales()
    n = X.shape[0]
    assert np.allclose(X_scaled.mean(axis=0), 0.0, atol=1e-12)
    col_std = np.sqrt(np.sum(np.abs(X_scaled) ** 2, axis=0) / (n - 1))
    assert np.allclose(col_std, 1.0, atol=1e-12)
    assert stds.shape == (8,)


@pytest.mark.parametrize("norm_type, order", [(ml.NormType.L2, 2), (ml.NormType.L1, 1)], ids=["L2", "L1"])
def test_lp_norm_scaler_gives_the_norm_one_and_its_inverse_gives_x_back(X, norm_type, order):
    X = X.copy()
    X[:, 3] = 2.0 - 1.0j  # a constant column, which is listed and not scaled to the norm 1
    ordinary = [j for j in range(X.shape[1]) if j != 3]
    scaler = ml.LpNormScaler(norm_type)
    X_scaled = scaler.fit_transform(X)
    assert scaler.get_norm_type() == norm_type
    assert scaler.get_dropped_indices() == [3]
    assert np.allclose(X_scaled[:, ordinary].mean(axis=0), 0.0, atol=1e-12)
    assert np.allclose(np.linalg.norm(X_scaled[:, ordinary], ord=order, axis=0), 1.0, rtol=0.0, atol=1e-12)
    assert np.allclose(scaler.inverse_transform(X_scaled), X, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("value", [0, 1, 4, 1.0, np.int64(1), None, "True", ml.NormType.L2], ids=repr)
def test_scaler_switches_refuse_what_is_no_bool(value):
    # A thread count in the place of a switch would be converted to a bool and lost
    for call in (lambda: ml.ZScoreScaler(value), lambda: ml.ZScoreScaler(center=value),
                 lambda: ml.ZScoreScaler(True, value), lambda: ml.ZScoreScaler(scale=value),
                 lambda: ml.LpNormScaler(ml.NormType.L2, value), lambda: ml.LpNormScaler(center=value),
                 lambda: ml.LpNormScaler(ml.NormType.L2, True, value), lambda: ml.LpNormScaler(scale=value)):
        with pytest.raises(TypeError):
            call()


def test_scaler_refusals_are_value_errors_and_runtime_errors(X):
    with pytest.raises(ValueError, match=r"ZScoreScaler: n_threads must be >= 1\. Got: 0"):
        ml.ZScoreScaler(n_threads=0)
    scaler = ml.ZScoreScaler()
    with pytest.raises(RuntimeError, match=r"ZScoreScaler: transform\(\) called before fit\(\)"):
        scaler.transform(X)
    with pytest.raises(RuntimeError, match=r"ZScoreScaler: get_scales\(\) called before fit\(\)"):
        scaler.get_scales()
    scaler.fit(X)
    scales = scaler.get_scales()
    not_finite = 2.0 * X
    not_finite[2, 5] = np.nan
    with pytest.raises(ValueError, match=r"ZScoreScaler: fit\(\): X\(2, 5\) is not finite"):
        scaler.fit(not_finite)
    assert np.array_equal(scaler.get_scales(), scales)  # a refused fit leaves the earlier one


def _lars_solver():
    rng = np.random.default_rng(3)
    draw = lambda *shape: np.asfortranarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))  # noqa: E731
    return CTSolverLARS(draw(20, 4), draw(20, 4), draw(20), CTSolverOptions())


# Every place that takes a thread count, as a call with that count
THREAD_COUNT_CALLS = {
    "ZScoreScaler": lambda n: ml.ZScoreScaler(n_threads=n),
    "ZScoreScaler.set_num_threads": lambda n: ml.ZScoreScaler().set_num_threads(n),
    "LpNormScaler": lambda n: ml.LpNormScaler(n_threads=n),
    "LpNormScaler.set_num_threads": lambda n: ml.LpNormScaler().set_num_threads(n),
    "ElasticNet": lambda n: ml.ElasticNet(n_threads=n),
    "ElasticNet.set_num_threads": lambda n: ml.ElasticNet().set_num_threads(n),
    "SVD": lambda n: ml.SVD(n_threads=n),
    "SVD.set_num_threads": lambda n: ml.SVD().set_num_threads(n),
    "PCA": lambda n: ml.PCA(n_threads=n),
    "PCA.set_num_threads": lambda n: ml.PCA().set_num_threads(n),
    "Ridge.solve": lambda n: ml.Ridge.solve(np.eye(3, dtype=complex), np.ones(3, dtype=complex), 0.1, n_threads=n),
    "generate_dummies": lambda n: utils.generate_dummies(4, 2, 1, n_threads=n),
    "circularity_quotients": lambda n: utils.circularity_quotients(np.eye(3, dtype=complex), n_threads=n),
    "generate_matched_dummies": lambda n: utils.generate_matched_dummies(4, 2, 1, np.zeros(2, dtype=complex),
                                                                         n_threads=n),
    "utils.set_num_threads": lambda n: utils.set_num_threads(utils.set_num_threads(n)),  # sets the former one again
    "CTSolverOptions": lambda n: CTSolverOptions(n_threads=n),
    "CTSolverOptions.n_threads": lambda n: setattr(CTSolverOptions(), "n_threads", n),
    "CTSolverLARS.set_num_threads": lambda n: _lars_solver().set_num_threads(n),
}


@pytest.mark.parametrize("name", sorted(THREAD_COUNT_CALLS))
def test_a_thread_count_takes_an_integer_alone(name):
    # pybind11 converts every object with __index__, so a bool and an enumerator would pass as a count
    call = THREAD_COUNT_CALLS[name]
    call(2)
    call(np.int64(2))
    for value in (True, False, np.bool_(True), ml.NormType.L2, ml.SVDMethod.JACOBI, 2.0, "2"):
        with pytest.raises(TypeError):
            call(value)


def test_the_threshold_of_a_scaler_takes_a_number_alone(X):
    for scaler in (ml.ZScoreScaler(), ml.LpNormScaler()):
        for value in (0, 0.5, np.float64(1e-8), np.float32(0.25), np.int64(0)):
            assert scaler.fit(X, value).is_fitted()
            assert scaler.fit_transform(X, thresh=value).shape == X.shape
        for value in (True, False, ml.NormType.L1, "0.5", None):
            with pytest.raises(TypeError):
                scaler.fit(X, value)
            with pytest.raises(TypeError):
                scaler.fit_transform(X, thresh=value)


def test_center_y(y):
    y_centered, mean = ml.center_y(y)
    assert abs(y_centered.mean()) < 1e-12
    assert np.isclose(mean, y.mean())


def test_moments_hermitian(X):
    M = ml.hermitian_second_moment(X)
    assert np.allclose(M, M.conj().T, atol=1e-12)  # Hermitian
    D = ml.corr_distance_matrix(X)
    assert np.allclose(np.diag(D), 0.0, atol=1e-12)
    assert np.all(D >= -1e-12) and np.all(D <= 1.0 + 1e-12)


def test_agglomerative_cluster_and_cutree(X):
    D = ml.corr_distance_matrix(X)
    merges = agglomerative_cluster(D, LinkageMethod.SINGLE)
    assert len(merges) == X.shape[1] - 1
    heights = [m.distance for m in merges]
    assert heights == sorted(heights)  # sorted by height

    labels = cut_tree_by_height(merges, X.shape[1], 0.5)
    assert len(labels) == X.shape[1]
    clusters = group_indices_by_label(labels)
    assert sum(len(c) for c in clusters) == X.shape[1]


def test_agglomerative_cluster_wpgma_weighs_both_parts_of_a_cluster_equally():
    # The last object meets {0, 1, 2}, merged from {0, 1} and {2}, at the distances 0.6, 0.6 and 0.9
    D = np.array([[0.0, 0.1, 0.2, 0.6],
                  [0.1, 0.0, 0.2, 0.6],
                  [0.2, 0.2, 0.0, 0.9],
                  [0.6, 0.6, 0.9, 0.0]])
    for method, last in ((LinkageMethod.WPGMA, (0.6 + 0.9) / 2), (LinkageMethod.AVERAGE, (0.6 + 0.6 + 0.9) / 3)):
        assert [m.distance for m in agglomerative_cluster(D, method)] == pytest.approx([0.1, 0.2, last], rel=1e-14)


def test_agglomerative_cluster_tie_tolerance():
    # Two pairs whose distances differ by 1e-12: a level of its own each, one level under the tolerance
    D = np.array([[0.0, 0.3, 0.9, 0.9],
                  [0.3, 0.0, 0.9, 0.9],
                  [0.9, 0.9, 0.0, 0.3 + 1e-12],
                  [0.9, 0.9, 0.3 + 1e-12, 0.0]])
    exact = [m.distance for m in agglomerative_cluster(D, LinkageMethod.SINGLE)]
    tied = [m.distance for m in agglomerative_cluster(D, LinkageMethod.SINGLE, tie_tolerance=1e-9)]
    assert exact[0] < exact[1]
    assert tied[0] == tied[1] == 0.3


@pytest.mark.parametrize("n_threads", [None, 1, 2])
def test_ridge_solves_normal_equations(X, y, n_threads):
    lam = 0.5
    beta = ml.Ridge.solve(X, y, lam, n_threads=n_threads)
    lhs = (X.conj().T @ X + lam * np.eye(X.shape[1])) @ beta
    rhs = X.conj().T @ y
    assert np.allclose(lhs, rhs, atol=1e-8)


def test_enet_ridge_matches_closed_form(rng):
    # alpha=0 on pre-standardized data reduces to the standardized closed form
    n, p = 40, 6
    X = (rng.standard_normal((n, p)) + 1j * rng.standard_normal((n, p)))
    X = X - X.mean(axis=0)
    X = X / np.sqrt(np.sum(np.abs(X) ** 2, axis=0) / n)
    y = (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    y = y - y.mean()
    y = y / np.sqrt(np.sum(np.abs(y) ** 2) / n)

    lam = 0.7
    en = ml.ElasticNet()
    en.fit_grid(X, y, np.array([lam]), alpha=0.0, standardize=False,
                intercept=False)

    A = X.conj().T @ X / n + lam * np.eye(p)
    expected = np.linalg.solve(A, X.conj().T @ y / n)
    assert np.array_equal(en.get_lambdas(), [lam])
    assert np.allclose(en.get_coef()[:, 0], expected, atol=1e-6)


def test_enet_fit_builds_a_grid_and_fit_grid_takes_one(X, y):
    built = ml.ElasticNet()
    built.fit(X, y, 0.5, n_lambda=20)  # the third argument is alpha
    assert built.get_converged() and built.get_num_nonconverged() == 0
    lambdas = built.get_lambdas()
    assert np.all(np.diff(lambdas) < 0)

    supplied = ml.ElasticNet(n_threads=2)
    assert supplied.get_num_threads() == 2
    supplied.fit_grid(X, y, lambdas[::-1].copy(), alpha=0.5)  # the third argument is the grid
    assert np.array_equal(supplied.get_lambdas(), lambdas)
    assert np.allclose(supplied.get_coef(), built.get_coef(), atol=1e-8)
    assert supplied.predict(X).shape == (X.shape[0], lambdas.size)

    # fit() takes a grid as well. A grid of one value is a grid and no alpha, also when the other arguments need a
    # conversion
    supplied.fit(X.real, y, np.array([0.7]))
    assert np.array_equal(supplied.get_lambdas(), [0.7])


def test_enet_fit_returns_the_object(X, y):
    grid = np.array([0.4, 0.1, 0.05])
    model = ml.ElasticNet()
    assert model.fit(X, y, alpha=0.5, n_lambda=20) is model
    assert model.fit(X, y, grid, alpha=0.5) is model
    assert model.fit_grid(X, y, grid, alpha=0.5) is model
    cv = ml.ElasticNetCV()
    assert cv.fit(X, y, n_folds=5, n_lambda=20) is cv

    # a chain on a temporary object gives the numbers of separate calls
    assert np.array_equal(ml.ElasticNet().fit_grid(X, y, grid, alpha=0.5).get_coef(), model.get_coef())
    assert ml.ElasticNetCV().fit(X, y, n_folds=5, n_lambda=20).get_cv_1se() == cv.get_cv_1se()


def test_enet_cv_deterministic(X, y):
    cv_a, cv_b = ml.ElasticNetCV(), ml.ElasticNetCV()
    cv_a.fit(X, y, alpha=0.0, n_folds=5, n_lambda=25, seed=7)
    cv_b.fit(X, y, alpha=0.0, n_folds=5, n_lambda=25, seed=7)
    assert np.allclose(cv_a.get_cv_mse(), cv_b.get_cv_mse())
    assert cv_a.get_index_1se() <= cv_a.get_index_min()  # descending grid
    assert cv_a.get_cv_1se() >= cv_a.get_cv_min() - 1e-12


@pytest.mark.parametrize("method", [ml.SVDMethod.JACOBI, ml.SVDMethod.DIVIDE_AND_CONQUER])
def test_svd_reconstruction(X, method):
    result = ml.SVD(method).compute(X)
    X_rec = result.U @ np.diag(result.S) @ result.V.conj().T
    assert np.allclose(X_rec, X, atol=1e-10)
    assert np.all(np.diff(result.S) <= 1e-12)  # descending


def test_pca_shapes_and_variance(X):
    result = ml.PCA().fit(X, n_components=3)
    assert result.Z.shape == (X.shape[0], 3)
    assert result.V.shape == (X.shape[1], 3)
    assert np.all(result.explained_variance >= 0)
    assert np.all(np.diff(result.explained_variance) <= 1e-12)


@pytest.mark.parametrize("bad", [np.nan, np.inf, 1j * np.nan, -1j * np.inf])
def test_svd_and_pca_refuse_a_value_that_is_not_finite(X, bad):
    X = X.copy()
    X[3, 2] = bad
    for method in (ml.SVDMethod.JACOBI, ml.SVDMethod.DIVIDE_AND_CONQUER):
        with pytest.raises(ValueError, match=r"SVD: X\(3, 2\) is not finite"):
            ml.SVD(method).compute(X)
        with pytest.raises(ValueError, match=r"PCA: X\(3, 2\) is not finite"):
            ml.PCA(svd_method=method).fit(X)


def test_pca_refuses_an_enumerator_as_the_number_of_components(X):
    # An SVDMethod converts to an integer, so it was taken as a number of components
    with pytest.raises(TypeError, match="n_components must be an integer. Got an SVDMethod"):
        ml.PCA().fit(X, ml.SVDMethod.DIVIDE_AND_CONQUER)
    with pytest.raises(TypeError, match="n_components must be an integer"):
        ml.PCA().fit(X, 2.5)
    assert ml.PCA().fit(X, 3).Z.shape == (X.shape[0], 3)
    assert ml.PCA(svd_method=ml.SVDMethod.DIVIDE_AND_CONQUER).fit(X, np.int64(3)).Z.shape == (X.shape[0], 3)


@pytest.mark.parametrize("call, argument", [
    (lambda X, method: ml.PCA().fit(X, method), "svd_method"),
    (lambda X, method: ml.PCA().fit(X, n_components=method), "svd_method"),
    (lambda X, method: ml.SVD().compute(X, method), "method"),
    (lambda X, method: ml.SVD().compute(X, n_components=method), "method"),
])
def test_an_svd_method_as_n_components_is_sent_to_the_constructor(X, call, argument):
    for method in (ml.SVDMethod.JACOBI, ml.SVDMethod.DIVIDE_AND_CONQUER):
        with pytest.raises(TypeError, match=rf"n_components.*SVDMethod.*constructor.*\b{argument}\b"):
            call(X, method)


def _shifted(X):
    """X with a mean and a scale of its own in every column, so that both settings of the PCA change the result."""
    columns = np.arange(X.shape[1])
    return X * (0.5 + columns % 4) + (1.0 - 0.25 * columns + 0.5j * (columns % 3))


def _fitted(model):
    return (model.get_means(), model.get_norms(), model.get_loadings(), model.get_explained_variance(),
            model.get_scores())


def _assert_same_arrays(given, expected):
    assert len(given) == len(expected)
    for a, b in zip(given, expected):
        assert a.dtype == b.dtype and np.array_equal(a, b)


def test_svd_and_pca_constructors_take_keywords_and_have_defaults(rng):
    # From 16 columns on the two algorithms round differently, so the bits tell which one ran
    X = _shifted((rng.standard_normal((60, 40)) + 1j * rng.standard_normal((60, 40))) / np.sqrt(2))
    jacobi, divide = ml.SVDMethod.JACOBI, ml.SVDMethod.DIVIDE_AND_CONQUER

    def factors(solver):
        result = solver.compute(X)
        return result.U, result.S, result.V

    _assert_same_arrays(factors(ml.SVD()), factors(ml.SVD(method=jacobi, n_threads=None)))
    _assert_same_arrays(factors(ml.SVD(divide, 1)), factors(ml.SVD(method=divide, n_threads=1)))
    assert not np.array_equal(ml.SVD().compute(X).V, ml.SVD(divide).compute(X).V)

    def fit(model):
        model.fit(X)
        return _fitted(model)

    by_default = fit(ml.PCA())
    _assert_same_arrays(by_default, fit(ml.PCA(center=True, normalize=False, svd_method=jacobi, n_threads=None)))
    _assert_same_arrays(fit(ml.PCA(False, True, divide, 1)),
                        fit(ml.PCA(center=False, normalize=True, svd_method=divide, n_threads=1)))
    for other in ({"center": False}, {"normalize": True}, {"svd_method": divide}):
        assert not np.array_equal(fit(ml.PCA(**other))[-1], by_default[-1])


@pytest.mark.parametrize("center", [True, False])
@pytest.mark.parametrize("normalize", [True, False])
def test_pca_returns_a_result_and_the_accessors_equal_it(X, center, normalize):
    X = np.asfortranarray(_shifted(X))  # complex and in column order: the array that C++ reads without a copy
    before = X.copy()
    model = ml.PCA(center=center, normalize=normalize)
    for n_components, r in ((-1, 8), (3, 3)):
        result = model.fit(X, n_components)
        assert isinstance(result, ml.PCAResult)
        assert result.Z.shape == (40, r) and result.V.shape == (8, r) and result.explained_variance.shape == (r,)
        _assert_same_arrays((model.get_scores(), model.get_loadings(), model.get_explained_variance()),
                            (result.Z, result.V, result.explained_variance))

    means = X.mean(axis=0) if center else np.zeros(8)
    norms = np.linalg.norm(X - means, axis=0) if normalize else np.ones(8)
    # Worst case over 2,000 data sets: 1.1e-15 for the means, 5.7e-16 for the norms
    assert np.allclose(model.get_means(), means, rtol=0.0, atol=1e-13)
    assert np.allclose(model.get_norms(), norms, rtol=1e-13, atol=0.0)

    # An accessor returns a copy, and no call writes into the array of the caller
    for get in (model.get_means, model.get_norms, model.get_loadings, model.get_explained_variance, model.get_scores):
        kept = get().copy()
        get()[...] = 7.0
        assert np.array_equal(get(), kept)
    model.transform(X)
    assert np.array_equal(X, before)


@pytest.mark.parametrize("center", [True, False])
@pytest.mark.parametrize("normalize", [True, False])
def test_pca_transform_gives_the_scores_and_projects_new_rows(X, center, normalize):
    X, X_new = _shifted(X[:30]), _shifted(X[30:])
    model = ml.PCA(center=center, normalize=normalize)
    result = model.fit(X, 5)
    # Worst case over 2,000 data sets: 4.5e-15 for the scores, 1.9e-16 for the new rows
    assert np.linalg.norm(model.transform(X) - result.Z) <= 1e-12 * np.linalg.norm(result.Z)
    expected = (X_new - model.get_means()) / model.get_norms() @ model.get_loadings()
    assert np.linalg.norm(model.transform(X_new) - expected) <= 1e-12 * np.linalg.norm(expected)
    for other in (X_new[:, :-1], np.hstack([X_new, X_new[:, :1]])):
        with pytest.raises(ValueError, match=f"Got: {other.shape[1]} columns and 8 in the fit"):
            model.transform(other)


def test_pca_accessors_and_transform_raise_before_a_fit(X):
    model = ml.PCA()
    calls = {name: getattr(model, name) for name in
             ("get_means", "get_norms", "get_loadings", "get_explained_variance", "get_scores")}
    calls["transform"] = lambda: model.transform(X)
    for name, call in calls.items():
        with pytest.raises(RuntimeError, match=rf"PCA: {name}\(\) called before fit\(\)"):
            call()
    model.fit(X)
    kept = _fitted(model)
    with pytest.raises(ValueError, match="n_components"):
        model.fit(2.0 * X, 9)
    _assert_same_arrays(_fitted(model), kept)  # a refused refit leaves the earlier fit


@pytest.mark.parametrize("value", [0, 1, 3, 1.0, np.int64(1), None, "True", ml.SVDMethod.JACOBI,
                                   ml.SVDMethod.DIVIDE_AND_CONQUER], ids=repr)
def test_pca_switches_refuse_what_is_no_bool(value):
    for call in (lambda: ml.PCA(value), lambda: ml.PCA(center=value),
                 lambda: ml.PCA(True, value), lambda: ml.PCA(normalize=value)):
        with pytest.raises(TypeError):
            call()


@pytest.mark.parametrize("center", [True, False])
@pytest.mark.parametrize("normalize", [True, False])
def test_pca_switches_take_a_numpy_bool(X, center, normalize):
    X = _shifted(X)
    expected = ml.PCA(center, normalize)
    expected.fit(X)
    for model in (ml.PCA(np.bool_(center), np.bool_(normalize)),
                  ml.PCA(center=np.bool_(center), normalize=np.bool_(normalize))):
        model.fit(X)
        _assert_same_arrays(_fitted(model), _fitted(expected))


# The function with n_components by position and by keyword, and its name in the error text
COMPONENT_CALLS = [
    (lambda X, n: ml.PCA().fit(X, n), "PCA.fit()"),
    (lambda X, n: ml.PCA().fit(X, n_components=n), "PCA.fit()"),
    (lambda X, n: ml.SVD().compute(X, n), "SVD.compute()"),
    (lambda X, n: ml.SVD().compute(X, n_components=n), "SVD.compute()"),
]


def _type_error_of(call, X, n_components):
    with pytest.raises(TypeError) as info:
        call(X, n_components)
    return str(info.value)


@pytest.mark.parametrize("call, name", COMPONENT_CALLS)
def test_n_components_beyond_64_bits_is_a_type_error_with_the_value(X, call, name):
    for value in (2**63, -2**63 - 1, 2**70, np.uint64(2**63)):
        assert _type_error_of(call, X, value) == (
            f"{name}: n_components must be a signed 64-bit integer. Got: {int(value)}")
    # An integer that fits is a number that X does not have
    for value in (2**63 - 1, -2**63):
        with pytest.raises(ValueError, match=f"n_components.*Got: .*{value}"):
            call(X, value)
    # An object that is no integer is named by its type
    for value, kind in ((2.5, "float"), (1e30, "float"), (None, "NoneType"), ("3", "str"), ([3], "list")):
        assert _type_error_of(call, X, value) == f"{name}: n_components must be an integer. Got: <class '{kind}'>"


@pytest.mark.parametrize("call, name", COMPONENT_CALLS)
def test_n_components_refuses_a_bool(X, call, name):
    # True is an integer for Python and would keep one component
    for value in (True, False):
        assert _type_error_of(call, X, value) == f"{name}: n_components must be an integer. Got: <class 'bool'>"
    # A NumPy bool and an enumerator of another enumeration convert to an integer as well
    for value in (np.bool_(True), ml.NormType.L2):
        assert _type_error_of(call, X, value).startswith(f"{name}: n_components must be an integer. Got: <class ")


@pytest.mark.parametrize("call, name", COMPONENT_CALLS)
def test_n_components_too_long_for_a_text_is_a_type_error(X, call, name):
    # Python prints no integer of more than 4300 digits by default
    assert _type_error_of(call, X, 10**5000).startswith(f"{name}: n_components must be a signed 64-bit integer.")


def _beyond_the_range(X, what):
    """X with a finite column 3 whose norm (2e308) or whose sum (5.7e308) exceeds the range of a double."""
    X = np.asfortranarray(np.tile(X, (10, 1)) if what == "norm" else X[:12])
    rows = np.arange(X.shape[0])
    X[:, 3] = np.where(rows % 2 == 0, 1e307, -1e307) if what == "norm" else 5e307 * (1.0 - 0.01 * rows)
    return X


def test_pca_takes_a_column_whose_sum_is_beyond_the_range_of_a_double(X):
    # The mean is taken from the entries divided by n. Without normalize the variance is beyond the range.
    large = _beyond_the_range(X, "sum")
    model = ml.PCA(center=True, normalize=True)
    model.fit(large)
    assert np.isclose(model.get_means()[3], 4.725e307, rtol=1e-12, atol=0.0)
    with pytest.raises(ValueError, match="PCA: the explained variance exceeds the range of a double"):
        ml.PCA(center=True, normalize=False).fit(large)


@pytest.mark.parametrize("what, center, normalize", [("norm", True, True), ("norm", False, True)])
def test_pca_refuses_a_column_beyond_the_range_of_a_double(X, what, center, normalize):
    large = _beyond_the_range(X, what)
    before = large.copy()
    assert np.all(np.isfinite(large))
    model = ml.PCA(center=center, normalize=normalize)
    model.fit(X, 3)
    kept = _fitted(model)
    with pytest.raises(ValueError) as info:
        model.fit(large)
    assert str(info.value) == (
        "PCA: the sum or the norm of column 3 of X exceeds the range of a double. Scale X down.")
    _assert_same_arrays(_fitted(model), kept)
    assert np.array_equal(large, before)


def test_pca_without_centering_reports_the_own_norm_of_a_constant_column(X):
    X = _shifted(X)
    X[:, 4] = 0.3 + 0.4j  # of modulus 0.5
    model = ml.PCA(center=False, normalize=True)
    result = model.fit(X)
    # Worst case over 2,000 data sets: 2.3e-16 for the norm, 7.9e-15 for the column
    own_norm = 0.5 * np.sqrt(40)
    assert model.get_norms()[4] == pytest.approx(own_norm, rel=1e-13, abs=0.0)
    column = (result.Z @ result.V.conj().T)[:, 4]
    assert np.linalg.norm(column - (0.3 + 0.4j) / own_norm) <= 1e-12

    centered = ml.PCA(normalize=True)
    centered.fit(X)
    assert centered.get_norms()[4] == 1.0


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("method", [ml.SVDMethod.JACOBI, ml.SVDMethod.DIVIDE_AND_CONQUER])
def test_pca_of_a_real_array_equals_the_one_of_its_complex_copy(rng, normalize, method):
    X = _shifted(rng.standard_normal((50, 20))).real
    X_new = rng.standard_normal((4, 20))

    def fit(X, X_new):
        model = ml.PCA(normalize=normalize, svd_method=method)
        result = model.fit(X)
        return *_fitted(model), result.Z, result.V, result.explained_variance, model.transform(X_new)

    expected = fit(X.astype(np.complex128), X_new.astype(np.complex128))
    for kind in (np.ascontiguousarray, np.asfortranarray, np.ndarray.tolist):
        _assert_same_arrays(fit(kind(X), kind(X_new)), expected)


@pytest.mark.parametrize("model_class", [ml.SVD, ml.PCA])
def test_svd_and_pca_take_the_thread_budget_of_the_library(model_class):
    assert model_class().get_num_threads() == 1
    former = utils.set_num_threads(3)
    try:
        by_default, by_none = model_class(), model_class(n_threads=None)
        assert model_class(n_threads=2).get_num_threads() == 2
    finally:
        utils.set_num_threads(former)
    # The budget is the one at the construction
    assert by_default.get_num_threads() == by_none.get_num_threads() == 3
    assert model_class(n_threads=None).get_num_threads() == 1

    by_none.set_num_threads(4)
    for refused in (0, -1):
        text = f"{model_class.__name__}: n_threads must be >= 1. Got: {refused}"
        with pytest.raises(ValueError, match=text):
            by_none.set_num_threads(refused)
        with pytest.raises(ValueError, match=text):
            model_class(n_threads=refused)
    assert by_none.get_num_threads() == 4


@pytest.mark.parametrize("n_components", [0, -2, 9])
def test_pca_refuses_other_component_counts(X, n_components):
    # X is 40 x 8, so at most 8 components exist, and -1 stands for all
    with pytest.raises(ValueError, match="n_components"):
        ml.PCA().fit(X, n_components=n_components)
    assert ml.PCA().fit(X).Z.shape == (40, 8)


def test_enet_predict_refuses_another_number_of_columns(X, y):
    en = ml.ElasticNet()
    with pytest.raises(ValueError, match="one column per coefficient of the fit. Got: .* and 0 coefficients"):
        en.predict(X)  # no fit yet
    en.fit(X, y, 0.5)
    assert en.predict(X[:7]).shape == (7, en.get_coef().shape[1])
    for other in (X[:, :-1], np.hstack([X, X[:, :1]])):
        with pytest.raises(ValueError, match=f"Got: {other.shape[1]} columns and {X.shape[1]} coefficients"):
            en.predict(other)


def test_enet_refuses_a_fit_without_a_sweep(X, y):
    with pytest.raises(ValueError, match="max_iter"):
        ml.ElasticNet().fit(X, y, 0.5, max_iter=0)
    with pytest.raises(ValueError, match="max_iter"):
        ml.ElasticNet().fit_grid(X, y, np.array([0.5]), max_iter=0)
    with pytest.raises(ValueError, match="max_iter"):
        ml.ElasticNetCV().fit(X, y, max_iter=0)


@pytest.mark.parametrize("name, value", [
    ("n_lambda", 1), ("lambda_min_ratio", 10.0), ("lambda_min_ratio", 0.0), ("tol", 0.0), ("tol", float("nan")),
])
def test_enet_refuses_a_grid_or_a_tolerance_that_is_none(X, y, name, value):
    for model in (ml.ElasticNet(), ml.ElasticNetCV()):
        with pytest.raises(ValueError, match=name):
            model.fit(X, y, **{name: value})


def test_enet_cv_counts_the_fits_without_convergence(X, y):
    cv = ml.ElasticNetCV()
    cv.fit(X, y, n_folds=5, n_lambda=10)
    assert cv.get_num_nonconverged() == 0
    cv.fit(X, y, n_folds=5, n_lambda=10, max_iter=1)
    assert cv.get_num_nonconverged() == 6 * cv.get_lambdas().size  # the full data and five folds
