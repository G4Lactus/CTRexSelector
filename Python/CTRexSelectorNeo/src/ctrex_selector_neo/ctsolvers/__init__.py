"""Terminating solvers (compiled re-exports)."""

from __future__ import annotations

from .._core.ctsolvers import ScalingMode

from . import lars_based

__all__ = ["ScalingMode", "lars_based"]
