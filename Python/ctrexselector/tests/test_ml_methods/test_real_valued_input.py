"""Every function that takes a complex array takes a real one, and gives what its complex copy gives."""

from __future__ import annotations

import numpy as np
import pytest

from ctrexselector import metrics, ml_methods as ml, utils
from ctrexselector.ml_methods.clustering import LinkageMethod, agglomerative_cluster, cut_tree_by_height


def _z_score(X):
    scaler = ml.ZScoreScaler()
    return scaler.fit_transform(X), scaler.get_scales()


def _elastic_net(fit, X, y, alpha_or_grid):
    net = ml.ElasticNet()
    fit(net, X, y, alpha_or_grid)
    return net.get_lambdas(), net.get_coef(), net.get_intercepts(), net.get_dev_ratio(), net.predict(X)


def _elastic_net_cv(X, y):
    cv = ml.ElasticNetCV()
    cv.fit(X, y, n_folds=5, n_lambda=20)
    return cv.get_lambdas(), cv.get_cv_mse(), cv.get_cv_sem(), cv.get_cv_min(), cv.get_cv_1se()


def _svd(X, method):
    result = ml.SVD(method).compute(X)
    return result.U, result.S, result.V


def _pca(X):
    result = ml.PCA().fit(X, n_components=3)
    return result.Z, result.V, result.explained_variance


def _clusters(X):
    merges = agglomerative_cluster(ml.corr_distance_matrix(X), LinkageMethod.AVERAGE)
    return [m.distance for m in merges], cut_tree_by_height(merges, np.shape(X)[1], 0.8)


# Name, function, and which arrays it takes: the matrix, the matrix and the response, or two columns
CASES = {
    "ZScoreScaler": (_z_score, "X"),
    "center_y": (ml.center_y, "y"),
    "hermitian_second_moment": (ml.hermitian_second_moment, "X"),
    "complex_covariance": (ml.complex_covariance, "X"),
    "complex_corr": (ml.complex_corr, "square"),
    "corr_distance_matrix": (ml.corr_distance_matrix, "X"),
    "agglomerative_cluster": (_clusters, "X"),
    "Ridge.solve": (lambda X, y: ml.Ridge.solve(X, y, 0.5), "Xy"),
    "ElasticNet.fit": (lambda X, y: _elastic_net(ml.ElasticNet.fit, X, y, 0.5), "Xy"),
    "ElasticNet.fit_grid": (lambda X, y: _elastic_net(ml.ElasticNet.fit_grid, X, y, [0.5, 0.1]), "Xy"),
    "ElasticNetCV": (_elastic_net_cv, "Xy"),
    "SVD Jacobi": (lambda X: _svd(X, ml.SVDMethod.JACOBI), "X"),
    "SVD divide and conquer": (lambda X: _svd(X, ml.SVDMethod.DIVIDE_AND_CONQUER), "X"),
    "PCA": (_pca, "X"),
    "fdp_dense": (metrics.fdp_dense, "two"),
    "tpp_dense": (metrics.tpp_dense, "two"),
    "circularity_quotients": (utils.circularity_quotients, "X"),
    "generate_matched_dummies": (lambda q: utils.generate_matched_dummies(10, 30, 7, q), "quotients"),
}


def _parts(result):
    return [np.asarray(part) for part in (result if isinstance(result, tuple) else (result,))]


@pytest.mark.parametrize("n, p", [(50, 12), (20, 32)])
@pytest.mark.parametrize("name", CASES)
def test_real_input_gives_the_result_of_the_complex_copy(name, n, p):
    function, takes = CASES[name]
    rng = np.random.default_rng(3)
    X = rng.standard_normal((n, p))
    y = 2.0 * X[:, 0] + rng.standard_normal(n)
    sparse = np.where(rng.random((2, p)) < 0.5, X[:2], 0.0)
    given = {"X": (X,), "y": (y,), "Xy": (X, y), "square": (X.T @ X,), "two": (sparse[0], sparse[1]),
             "quotients": (np.tanh(X[0]),)}[takes]
    reference = _parts(function(*[np.asfortranarray(a, dtype=np.complex128) for a in given]))
    assert any(np.any(part != 0) for part in reference)
    for kind in (np.ascontiguousarray, np.asfortranarray, np.ndarray.tolist):
        arrays = [kind(a) for a in given]
        result = _parts(function(*arrays))
        assert len(result) == len(reference)
        for part, expected in zip(result, reference):
            assert part.dtype == expected.dtype and np.array_equal(part, expected)
        assert all(np.array_equal(a, b) for a, b in zip(arrays, given))  # no array of the caller is written


def test_scalers_return_the_result_and_write_nothing():
    # Both return a new array, for complex data in column order too. The in-place forms are in C++ only.
    rng = np.random.default_rng(4)
    X = np.asfortranarray(rng.standard_normal((30, 4)) + 1j * rng.standard_normal((30, 4)))
    X_before, y_before = X.copy(), X[:, 0].copy()
    y = y_before.copy()
    X_scaled = ml.ZScoreScaler().fit_transform(X)
    y_centered, _ = ml.center_y(y)
    assert not np.shares_memory(X_scaled, X) and not np.shares_memory(y_centered, y)
    assert np.array_equal(X, X_before) and np.array_equal(y, y_before)


def test_arrays_of_another_shape_are_refused():
    X, y = np.ones((6, 2)), np.ones(6)
    with pytest.raises(ValueError, match="X must be a matrix"):
        ml.SVD().compute(np.ones((2, 2, 2)))
    with pytest.raises(ValueError, match="y must be a vector"):
        ml.Ridge.solve(X, np.ones((6, 2)), 0.5)
    with pytest.raises(ValueError, match="beta must be a vector"):
        metrics.fdp_dense(y, np.ones((3, 2)))
    # One column is a vector, and a vector is one column
    assert np.array_equal(ml.Ridge.solve(X, y[:, None], 0.5), ml.Ridge.solve(X, y, 0.5))
    assert np.array_equal(utils.circularity_quotients(X[:, 0] * np.arange(6)), [1.0])
