"""Shared fixtures: fixed-seed complex test problems."""

from __future__ import annotations

import numpy as np
import pytest

import ctrex_selector as cx


@pytest.fixture()
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


@pytest.fixture()
def signal_data(rng):
    """Small complex regression problem with a planted 3-variable signal.

    Returns (X, y, n, p, support). X is C-ordered on purpose — the Python
    facade must coerce it to F-contiguous complex128.
    """
    n, p = 60, 20
    X = (rng.standard_normal((n, p)) + 1j * rng.standard_normal((n, p))) / np.sqrt(2)
    support = [0, 5, 10]
    beta = np.zeros(p, dtype=np.complex128)
    beta[support] = 1.0 + 1.0j
    y_true = X @ beta
    noise_sd = np.sqrt(np.mean(np.abs(y_true) ** 2) / 8.0 / 2.0)
    y = y_true + noise_sd * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    return X, y, n, p, support


@pytest.fixture()
def grouped_data(rng):
    """Correlated grouped complex design (phase-rotated copies of a base)."""
    n, p, grp = 80, 30, 5
    num_groups = p // grp
    base = (rng.standard_normal((n, num_groups))
            + 1j * rng.standard_normal((n, num_groups))) / np.sqrt(2)
    noise = (rng.standard_normal((n, p))
             + 1j * rng.standard_normal((n, p))) / np.sqrt(2)
    X = np.empty((n, p), dtype=np.complex128)
    for j in range(p):
        theta = rng.uniform(0.0, 2.0 * np.pi)
        X[:, j] = base[:, j // grp] * np.exp(1j * theta) + 0.1 * noise[:, j]
    support = [0, 10, 20]
    beta = np.zeros(p, dtype=np.complex128)
    beta[support] = 1.0 + 1.0j
    y_true = X @ beta
    noise_sd = np.sqrt(np.mean(np.abs(y_true) ** 2) / 8.0 / 2.0)
    y = y_true + noise_sd * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    return X, y, n, p, support


def _fast(control):
    """Settings for test speed (few dummies), a fixed seed, and no output."""
    control.K = 20
    control.max_dummy_multiplier = 2
    control.seed = 11
    control.verbose = False
    return control


@pytest.fixture()
def fast_control() -> cx.CTRexControl:
    """Control of the plain selector tuned for test speed."""
    return _fast(cx.CTRexControl())


@pytest.fixture()
def fast_gvs_control() -> cx.CTRexGVSControl:
    """Control of T-Rex+GVS tuned for test speed."""
    return _fast(cx.CTRexGVSControl())


@pytest.fixture()
def fast_da_control() -> cx.CTRexDAControl:
    """Control of T-Rex+DA tuned for test speed."""
    return _fast(cx.CTRexDAControl())
