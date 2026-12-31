"""
Metrics of a selection against the true support
"""
from __future__ import annotations
import collections.abc
import numpy
import numpy.typing
import typing
__all__: list[str] = ['MetricsSummary', 'f1', 'false_negatives', 'false_positives', 'fdp', 'fdp_dense', 'precision', 'recall', 'summary', 'tpp', 'tpp_dense', 'true_positives']
class MetricsSummary:
    """
    The counts and the rates of a selection against the true support. The recall is left out, because it is the same number as tpp.
    """
    @property
    def f1(self) -> float:
        """
        F1 score, the number of f1().
        """
    @property
    def false_negatives(self) -> int:
        """
        Number of active variables that are not selected.
        """
    @property
    def false_positives(self) -> int:
        """
        Number of selected variables that are not active.
        """
    @property
    def fdp(self) -> float:
        """
        False discovery proportion, the number of fdp().
        """
    @property
    def precision(self) -> float:
        """
        The number of precision().
        """
    @property
    def tpp(self) -> float:
        """
        True positive proportion, the number of tpp().
        """
    @property
    def true_positives(self) -> int:
        """
        Number of selected variables that are active.
        """
def f1(selected_indices: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], true_support: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> float:
    """
    F1 score, the harmonic mean of the precision and the recall: 2 * true positives / (selected + active variables), 0 when no selected variable is active.
    """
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
def summary(selected_indices: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], true_support: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> MetricsSummary:
    """
    All counts and rates of a selection in one pass over it, as a MetricsSummary. Every field has the value of the function of its name.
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
