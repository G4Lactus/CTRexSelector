"""ML methods layer: scalers, moments, clustering, ridge, enet, SVD, PCA."""

from __future__ import annotations

import numpy as np
import pytest

from ctrexselector import ml_methods as ml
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


def test_scale_X(X):
    X_scaled, stds = ml.scale_X(X)
    n = X.shape[0]
    assert np.allclose(X_scaled.mean(axis=0), 0.0, atol=1e-12)
    col_std = np.sqrt(np.sum(np.abs(X_scaled) ** 2, axis=0) / (n - 1))
    assert np.allclose(col_std, 1.0, atol=1e-12)
    assert stds.shape == (8,)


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
    result = ml.SVD.compute(X, method)
    X_rec = result.U @ np.diag(result.S) @ result.V.conj().T
    assert np.allclose(X_rec, X, atol=1e-10)
    assert np.all(np.diff(result.S) <= 1e-12)  # descending


def test_pca_shapes_and_variance(X):
    result = ml.PCA.fit(X, n_components=3)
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
            ml.SVD.compute(X, method)
        with pytest.raises(ValueError, match=r"PCA: X\(3, 2\) is not finite"):
            ml.PCA.fit(X, svd_method=method)


def test_pca_refuses_an_enumerator_as_the_number_of_components(X):
    # An SVDMethod converts to an integer, so it was taken as a number of components
    with pytest.raises(TypeError, match="n_components must be an integer. Got an SVDMethod"):
        ml.PCA.fit(X, ml.SVDMethod.DIVIDE_AND_CONQUER)
    with pytest.raises(TypeError, match="n_components must be an integer"):
        ml.PCA.fit(X, 2.5)
    assert ml.PCA.fit(X, 3).Z.shape == (X.shape[0], 3)
    assert ml.PCA.fit(X, np.int64(3), ml.SVDMethod.DIVIDE_AND_CONQUER).Z.shape == (X.shape[0], 3)


@pytest.mark.parametrize("n_components", [0, -2, 9])
def test_pca_refuses_other_component_counts(X, n_components):
    # X is 40 x 8, so at most 8 components exist, and -1 stands for all
    with pytest.raises(ValueError, match="n_components"):
        ml.PCA.fit(X, n_components=n_components)
    assert ml.PCA.fit(X).Z.shape == (40, 8)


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
