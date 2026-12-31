"""
Metrics of a selection against the true support
"""
from __future__ import annotations
import collections.abc
import numpy
import numpy.typing
import typing
__all__: list[str] = ['false_negatives', 'false_positives', 'fdp', 'fdp_dense', 'precision', 'recall', 'tpp', 'tpp_dense', 'true_positives']
def false_negatives(selected_indices: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], true_support: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> int:
    """
    Number of active variables that are not selected.
    """
def false_positives(selected_indices: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], true_support: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> int:
    """
    Number of selected variables that are not active.
    """
def fdp(selected_indices: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], true_support: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> float:
    """
    False discovery proportion: the false positives over the selected variables, 0 for an empty selection.
    """
def fdp_dense(beta_hat: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], beta: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], eps: typing.SupportsFloat | typing.SupportsIndex = 2.220446049250313e-16) -> float:
    """
    False discovery proportion from the estimated and the true coefficients. A variable counts when |beta| > eps.
    """
def precision(selected_indices: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], true_support: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> float:
    """
    True positives over the selected variables, 0 for an empty selection.
    """
def recall(selected_indices: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], true_support: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> float:
    """
    True positives over the active variables, 0 without an active variable.
    """
def tpp(selected_indices: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], true_support: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> float:
    """
    True positive proportion: the true positives over the active variables, 0 without an active variable.
    """
def tpp_dense(beta_hat: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], beta: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], eps: typing.SupportsFloat | typing.SupportsIndex = 2.220446049250313e-16) -> float:
    """
    True positive proportion from the estimated and the true coefficients. A variable counts when |beta| > eps.
    """
def true_positives(selected_indices: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], true_support: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> int:
    """
    Number of selected variables that are active.
    """
