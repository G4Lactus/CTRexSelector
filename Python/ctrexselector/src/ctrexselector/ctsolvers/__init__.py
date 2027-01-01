"""Terminating solvers, one subpackage per dummy mechanism.

``ad`` holds the augmented-dummy solvers, which run on the augmented design
``[X, D]``.
"""

from __future__ import annotations

from . import ad

__all__ = ["ad"]
