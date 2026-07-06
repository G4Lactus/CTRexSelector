"""ML methods layer: scalers, moments, clustering, ridge, enet, SVD, PCA."""

from __future__ import annotations

import numpy as np
import pytest

from ctrex_selector_neo import ml_methods as ml


@pytest.fixture()
def X(rng):
    return (rng.standard_normal((40, 8))
            + 1j * rng.standard_normal((40, 8))) / np.sqrt(2)


@pytest.fixture()
def y(rng):
    return (rng.standard_normal(40) + 1j * rng.standard_normal(40)) / np.sqrt(2)


def test_scale_x(X):
    X_scaled, stds = ml.scale_x(X)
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
    D = ml.correlation_distance_matrix(X)
    assert np.allclose(np.diag(D), 0.0, atol=1e-12)
    assert np.all(D >= -1e-12) and np.all(D <= 1.0 + 1e-12)


def test_hclust_and_cutree(X):
    D = ml.correlation_distance_matrix(X)
    merges = ml.hclust(D, ml.LinkageMethod.Single)
    assert len(merges) == X.shape[1] - 1
    heights = [m.distance for m in merges]
    assert heights == sorted(heights)  # sorted by height

    labels = ml.cutree_by_height(merges, X.shape[1], 0.5)
    assert len(labels) == X.shape[1]
    clusters = ml.clusters_from_labels(labels)
    assert sum(len(c) for c in clusters) == X.shape[1]


def test_ridge_solves_normal_equations(X, y):
    lam = 0.5
    beta = ml.ridge_solve(X, y, lam)
    lhs = (X.conj().T @ X + lam * np.eye(X.shape[1])) @ beta
    rhs = X.conj().T @ y
    assert np.allclose(lhs, rhs, atol=1e-8)


def test_lambda_cv_selects_from_grid(X, y):
    result = ml.lambda_cv(X, y, epsilon=1e-3, L=20, nfolds=5, seed=0)
    assert result.lambdas.shape == (21,)
    assert result.best_lambda in result.lambdas
    assert result.lambda_1se >= result.best_lambda - 1e-12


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
    en = ml.ComplexEnetGaussian()
    en.fit_at(X, y, np.array([lam]), alpha=0.0, standardize=False,
              intercept=False)

    A = X.conj().T @ X / n + lam * np.eye(p)
    expected = np.linalg.solve(A, X.conj().T @ y / n)
    assert np.allclose(en.coef()[:, 0], expected, atol=1e-6)


def test_enet_cv_deterministic(X, y):
    cv_a, cv_b = ml.ComplexEnetCV(), ml.ComplexEnetCV()
    cv_a.fit(X, y, alpha=0.0, n_folds=5, n_lambda=25, seed=7)
    cv_b.fit(X, y, alpha=0.0, n_folds=5, n_lambda=25, seed=7)
    assert np.allclose(cv_a.cv_mse(), cv_b.cv_mse())
    assert cv_a.index_1se() <= cv_a.index_min()  # descending grid
    assert cv_a.cv_1se() >= cv_a.cv_min() - 1e-12


def test_svd_reconstruction(X):
    result = ml.svd_compute(X)
    X_rec = result.U @ np.diag(result.S) @ result.V.conj().T
    assert np.allclose(X_rec, X, atol=1e-10)
    assert np.all(np.diff(result.S) <= 1e-12)  # descending


def test_pca_shapes_and_variance(X):
    result = ml.pca_compute(X, num_components=3)
    assert result.Z.shape == (X.shape[0], 3)
    assert result.V.shape == (X.shape[1], 3)
    assert np.all(result.explained_variance >= 0)
    assert np.all(np.diff(result.explained_variance) <= 1e-12)
