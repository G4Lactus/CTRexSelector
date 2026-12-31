"""Utils layer: synthetic data, dummies, threads."""

from __future__ import annotations

import numpy as np
import pytest

from ctrex_selector import utils
from ctrex_selector.ctrex_selector_methods import DummyDistribution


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


def test_generate_ccg_data_refusals():
    config = utils.SyntheticCCGConfig()
    config.sd_xr = -1.0
    with pytest.raises(ValueError, match="sd_xr"):
        utils.generate_ccg_data(n=20, p=5, seed=1, config=config)
    config = utils.SyntheticCCGConfig()
    config.beta_cardinality = 0  # no signal, so no SNR
    with pytest.raises(ValueError, match="SNR.*Set noise_power"):
        utils.generate_ccg_data(n=20, p=5, seed=1, config=config)
    config.noise_power = 1.0
    null_model = utils.generate_ccg_data(n=20, p=5, seed=1, config=config)
    assert null_model.support == [] and null_model.snr_linear == 0.0


@pytest.mark.parametrize("value", [-1.0, np.nan, np.inf])
def test_a_noise_power_out_of_range_is_refused(value):
    config = utils.SyntheticCCGConfig()
    config.noise_power = value
    with pytest.raises(ValueError, match="^generate_ccg_data: noise_power must be >= 0 and finite"):
        utils.generate_ccg_data(n=20, p=5, seed=1, config=config)


@pytest.mark.parametrize("n, p", [(20, 60), (60, 20)])
def test_the_noise_power_sets_the_noise_and_without_one_the_snr_does(n, p):
    config = utils.SyntheticCCGConfig()
    assert config.noise_power is None and not hasattr(config, "set_snr")
    of_snr = utils.generate_ccg_data(n=n, p=p, seed=1, config=config)
    assert of_snr.snr_linear == 2.0
    assert of_snr.noise_power == pytest.approx(np.mean(np.abs(of_snr.y_true) ** 2) / 2.0, rel=1e-12)
    # The value decides, whatever the target SNR says
    config.noise_power = of_snr.noise_power
    config.snr_linear = 17.0
    of_power = utils.generate_ccg_data(n=n, p=p, seed=1, config=config)
    assert np.array_equal(of_power.y, of_snr.y)
    assert of_power.snr_linear == pytest.approx(2.0, rel=1e-12)
    config.noise_power = None
    assert utils.generate_ccg_data(n=n, p=p, seed=1, config=config).snr_linear == 17.0


def test_generate_dummies_complex_gaussian():
    D_gauss = utils.generate_dummies(100, 8, base_seed=3)
    assert D_gauss.shape == (100, 8) and D_gauss.dtype == np.complex128
    # CN(0,1): unit total variance (loose statistical bound)
    assert abs(np.mean(np.abs(D_gauss) ** 2) - 1.0) < 0.15
    # The default is the proper complex Gaussian, and col_offset continues the seed's domain
    explicit = utils.generate_dummies(100, 3, base_seed=3, dist=DummyDistribution.complex_gaussian(), col_offset=5)
    assert np.array_equal(explicit, D_gauss[:, 5:])


def test_generate_dummies_refuses_matched():
    with pytest.raises(ValueError, match="generate_matched_dummies"):
        utils.generate_dummies(50, 4, base_seed=3, dist=DummyDistribution.matched())


@pytest.mark.parametrize("n, p", [(-1, 4), (4, -1)])
def test_dummies_refuse_a_negative_size(n, p):
    with pytest.raises(ValueError, match="^generate_dummies: n and p"):
        utils.generate_dummies(n, p, base_seed=3)
    with pytest.raises(ValueError, match="^generate_matched_dummies: n and p"):
        utils.generate_matched_dummies(n, p, base_seed=3, quotients=[1.0])


def test_dummies_refuse_a_size_product_beyond_the_index_type():
    # 2^32 times 2^32 wraps to 0 entries in 64 bits, so no memory is asked for before the refusal
    with pytest.raises(ValueError, match="^generate_dummies: n \\* p must fit"):
        utils.generate_dummies(2**32, 2**32, base_seed=3)
    with pytest.raises(ValueError, match="^generate_matched_dummies: n \\* p must fit"):
        utils.generate_matched_dummies(2**32, 2**32, base_seed=3, quotients=[1.0])


def test_generate_matched_dummies_hold_their_quotients():
    quotients = np.array([0.0, 0.5, 0.3 - 0.4j, 1.0, -1.0], dtype=np.complex128)
    D = utils.generate_matched_dummies(60, 10, base_seed=3, quotients=quotients)
    centered = D - D.mean(axis=0)
    assert np.allclose(np.linalg.norm(centered, axis=0), 1.0)
    realized = np.sum(centered**2, axis=0) / np.sum(np.abs(centered) ** 2, axis=0)
    assert np.allclose(realized, np.tile(quotients, 2), atol=1e-12)
    assert np.all(D[:, 3].imag == 0.0)  # the quotient 1 is a real column


@pytest.mark.parametrize("n, p", [(200, 12), (20, 60)])
def test_circularity_quotients(n, p):
    rng = np.random.default_rng(8)
    re, im = rng.standard_normal((n, p)), rng.standard_normal((n, p))
    # Between a real and a proper column, with a phase and a mean that differ from column to column
    X = (re + 1j * im * np.linspace(0.0, 1.0, p)) * np.exp(1j * np.arange(p)) + np.arange(p) * (1.0 - 2.0j)
    q = utils.circularity_quotients(X)
    centered = X - X.mean(axis=0)
    expected = np.sum(centered**2, axis=0) / np.sum(np.abs(centered) ** 2, axis=0)
    assert q.shape == (p,) and q.dtype == np.complex128
    assert np.allclose(q, expected, rtol=0.0, atol=1e-12)
    assert np.all(np.abs(q) <= 1.0)
    assert np.array_equal(utils.circularity_quotients(X, n_threads=2), q)
    # They are what a matched dummy takes over
    D = utils.generate_matched_dummies(n, p, base_seed=5, quotients=q)
    assert np.allclose(utils.circularity_quotients(D), q, rtol=0.0, atol=1e-12)


def test_circularity_quotients_of_special_columns():
    rng = np.random.default_rng(9)
    real = rng.standard_normal(500)
    proper = rng.standard_normal(500) + 1j * rng.standard_normal(500)
    X = np.column_stack([real, 1j * real, proper, np.zeros(500), np.full(500, 0.1 + 0.2j)])
    q = utils.circularity_quotients(X)
    assert q[0] == 1.0 and q[1] == -1.0
    assert abs(q[2]) < 0.2
    assert q[3] == q[4] == 0.0  # a zero and a constant column have no pattern
    assert np.array_equal(utils.circularity_quotients(rng.standard_normal((30, 4))), np.ones(4))  # float64


def test_thread_budget_roundtrip():
    # The budget of the library starts at 1, whatever the machine has
    assert utils.get_max_threads() >= 1
    assert utils.get_num_threads() == 1
    assert utils.set_num_threads(2) == 1  # returns the former budget
    try:
        assert utils.get_num_threads() == 2
        with pytest.raises(ValueError):
            utils.set_num_threads(0)
        assert utils.get_num_threads() == 2
    finally:
        utils.set_num_threads(1)


def test_mix_seed_values():
    # The values of the C++ test
    assert utils.mix_seed(42, 7) == 0x1B1881E8
    assert utils.mix_seed64(42, 7) == 0x35CA405CFA2C2C2E
