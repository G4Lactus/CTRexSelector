"""Metrics of a selection against the true support."""

from __future__ import annotations

import numpy as np
import pytest

from ctrex_selector import metrics, utils


def test_counts():
    selected, support = [0, 1, 2, 7, 9], [0, 1, 4]
    assert metrics.true_positives(selected, support) == 2
    assert metrics.false_positives(selected, support) == 3
    assert metrics.false_negatives(selected, support) == 1


def test_metrics_index_based():
    assert metrics.fdp([0, 1, 2], [0, 1]) == 1.0 / 3.0
    assert metrics.tpp([0, 1, 2], [0, 1]) == 1.0
    assert metrics.tpp([0], [0, 1, 2, 3]) == 0.25
    assert metrics.precision([0, 1, 2], [0, 1]) == pytest.approx(2.0 / 3.0)
    assert metrics.recall([0], [0, 1, 2, 3]) == 0.25


def test_f1():
    assert metrics.f1([0, 1, 2, 7, 9], [0, 1, 4]) == 0.5  # 2 * 2 / (5 + 3)
    assert metrics.f1([3], [0]) == 0.0


@pytest.mark.parametrize("selected, support", [([0, 1, 2, 7, 9], [0, 1, 4]), ([], [0]), ([3], [])])
def test_summary_holds_the_numbers_of_the_functions(selected, support):
    summary = metrics.summary(selected, support)
    assert isinstance(summary, metrics.MetricsSummary)
    for name in ("true_positives", "false_positives", "false_negatives", "fdp", "tpp", "precision", "f1"):
        assert getattr(summary, name) == getattr(metrics, name)(selected, support), name


def test_metrics_of_empty_sets():
    for metric in (metrics.fdp, metrics.tpp, metrics.precision, metrics.recall, metrics.f1):
        assert metric([], [0]) == 0.0
    assert metrics.fdp([3], []) == 1.0  # every selection is false
    assert metrics.tpp([3], []) == 0.0


def test_metrics_dense():
    beta_hat = np.array([1 + 1j, 0.0, 0.5j], dtype=np.complex128)
    beta = np.array([1 + 1j, 0.0, 0.0], dtype=np.complex128)
    assert metrics.fdp_dense(beta_hat, beta) == 0.5
    assert metrics.tpp_dense(beta_hat, beta) == 1.0
    assert metrics.fdp_dense(beta_hat, beta, eps=0.6) == 0.0  # the modulus 0.5 counts as zero


def test_metrics_are_no_part_of_utils():
    for name in metrics.__all__:
        assert not hasattr(utils, name)
