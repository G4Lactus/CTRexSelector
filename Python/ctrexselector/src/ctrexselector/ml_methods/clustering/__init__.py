"""Hierarchical agglomerative clustering (compiled re-exports)."""

from __future__ import annotations

from ..._core.ml_methods.clustering import (
    LinkageMethod,
    MergeStep,
    agglomerative_cluster,
    cut_tree_by_height,
    group_indices_by_label,
)

__all__ = [
    "LinkageMethod",
    "MergeStep",
    "agglomerative_cluster",
    "cut_tree_by_height",
    "group_indices_by_label",
]
