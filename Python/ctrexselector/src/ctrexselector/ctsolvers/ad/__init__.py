"""Augmented-dummy (AD) terminating solvers, which run on ``[X, D]`` (compiled re-exports)."""

from __future__ import annotations

from ..._core.ctsolvers.ad import CTSolverOptions, CTSolverScalingMode

from . import lars_based
from . import omp_based

__all__ = ["CTSolverOptions", "CTSolverScalingMode", "lars_based", "omp_based"]
