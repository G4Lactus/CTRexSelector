"""Utils layer: synthetic data, dummies, metrics, threads."""

from __future__ import annotations

import numpy as np

from ctrex_selector_neo import utils


def test_generate_ccg_data_shapes_and_dtypes():
    data = utils.generate_ccg_data(n=50, p=15, seed=7)
    assert data.X.shape == (50, 15) and data.X.dtype == np.complex128
    assert data.y.shape == (50,) and data.y.dtype == np.complex128
    assert data.beta.shape == (15,)
    assert len(data.support) == 5  # default beta_cardinality
    assert all(abs(data.beta[j]) > 0 for j in data.support)


def test_generate_ccg_data_config():
    config = utils.SyntheticCCGConfig()
    config.beta_cardinality = 3
    config.snr_linear = 5.0
    data = utils.generate_ccg_data(n=40, p=10, seed=1, config=config)
    assert len(data.support) == 3
    assert data.snr_linear == 5.0


def test_generate_dummies_distributions():
    from ctrex_selector_neo.ctrex_selector_methods import DummyDistribution

    D_gauss = utils.generate_dummies(100, 8, seed=3)
    assert D_gauss.shape == (100, 8) and D_gauss.dtype == np.complex128
    # CN(0,1): unit total variance (loose statistical bound)
    assert abs(np.mean(np.abs(D_gauss) ** 2) - 1.0) < 0.15

    D_circ = utils.generate_dummies(
        50, 4, seed=3, distribution=DummyDistribution.ComplexCircularUniform())
    assert np.allclose(np.abs(D_circ), 1.0)  # unit modulus


def test_metrics_index_based():
    assert utils.compute_fdp([0, 1, 2], [0, 1]) == 1.0 / 3.0
    assert utils.compute_tpp([0, 1, 2], [0, 1]) == 1.0
    assert utils.compute_fdp([], [0]) == 0.0


def test_metrics_dense():
    beta_hat = np.array([1 + 1j, 0.0, 0.5j], dtype=np.complex128)
    beta_true = np.array([1 + 1j, 0.0, 0.0], dtype=np.complex128)
    assert utils.compute_fdp_dense(beta_hat, beta_true) == 0.5
    assert utils.compute_tpp_dense(beta_hat, beta_true) == 1.0


def test_threads_roundtrip():
    max_threads = utils.get_max_threads()
    assert max_threads >= 1
    utils.set_num_threads(max_threads)  # no-op safe


def test_mix_seed_deterministic():
    assert utils.mix_seed(42, 3) == utils.mix_seed(42, 3)
    assert utils.mix_seed(42, 3) != utils.mix_seed(42, 4)
