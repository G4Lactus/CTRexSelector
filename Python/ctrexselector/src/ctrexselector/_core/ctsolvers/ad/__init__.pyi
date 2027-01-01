"""
Augmented-dummy (AD) solvers, which run on [X, D]
"""
from __future__ import annotations
import typing
from . import lars_based
from . import omp_based
__all__: list[str] = ['CTSolverOptions', 'CTSolverScalingMode', 'L2', 'ZSCORE', 'lars_based', 'omp_based']
class CTSolverScalingMode:
    """
    Scaling of the columns of a solver that normalizes.

    Members:

      L2 : Divide the columns by their L2 norm (default).

      ZSCORE : Divide the columns by their L2 norm over sqrt(n - 1), so their squared norm is n - 1. This is the sample SD of a centered column.
    """
    L2: typing.ClassVar[CTSolverScalingMode]
    """
    Divide the columns by their L2 norm (default).
    """

    ZSCORE: typing.ClassVar[CTSolverScalingMode]
    """
    Divide the columns by their L2 norm over sqrt(n - 1), so their squared norm is n - 1. This is the sample SD of a centered column.
    """

    __members__: typing.ClassVar[dict[str, CTSolverScalingMode]]
    @typing.overload
    def __eq__(self, other: CTSolverScalingMode, /) -> bool:
        ...
    @typing.overload
    def __eq__(self, other: typing.Any, /) -> bool:
        ...
    def __getstate__(self, /) -> int:
        ...
    def __hash__(self, /) -> int:
        ...
    def __index__(self, /) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self, /) -> int:
        ...
    @typing.overload
    def __ne__(self, other: CTSolverScalingMode, /) -> bool:
        ...
    @typing.overload
    def __ne__(self, other: typing.Any, /) -> bool:
        ...
    def __repr__(self, /) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex, /) -> None:
        ...
    def __str__(self, /) -> str:
        ...
    @property
    def name(self, /) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class CTSolverOptions:
    """
    Every input of a T-solver except X, D, y and the groups of the informed elastic net. Each solver reads the fields of its family. The options hold at construction only. The defaults are those of a direct call. A selector sets other ones.
    """
    def __init__(self, **kwargs: typing.Any) -> None:
        """
        Every keyword sets the field of its name, and every other field keeps its default. The fields stay writable afterwards.

        Fields: exch_tie_alpha, exch_tie_floor, intercept, lambda2, n_threads, normalize, precentered, scaling_mode, tie_seed, tol, verbose.
        """
    def writes_design(self) -> bool:
        """
        Whether a solver with these options writes into X and D.
        """
    @property
    def exch_tie_alpha(self) -> float:
        """
        Width of the exchangeable-tie band of the greedy solvers, finite and >= 0 (default 0 = off).
        """
    @exch_tie_alpha.setter
    def exch_tie_alpha(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def exch_tie_floor(self) -> float:
        """
        Minimum |correlation| of an exchangeable-tie candidate, in [0, 1) (default 0.5).
        """
    @exch_tie_floor.setter
    def exch_tie_floor(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def intercept(self) -> bool:
        """
        Center X and D in place and the solver's own copy of y, and fit an intercept (default True).
        """
    @intercept.setter
    def intercept(self, arg0: bool) -> None:
        ...
    @property
    def lambda2(self) -> float:
        """
        L2 (ridge or group-ridge) penalty weight, finite and >= 0 (default 0.1). Read by the elastic nets. It is stated for columns of norm 1, and whoever scales the columns converts it: a solver with normalize applies it times 1 under L2 and times n - 1 under ZSCORE, and refuses it when the product is not finite. With normalize = False nothing is converted, and the penalty acts relative to the squared norm of each column.
        """
    @lambda2.setter
    def lambda2(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def n_threads(self) -> int:
        """
        Thread budget of the solver's own regions (default 1, at least 1).
        """
    @n_threads.setter
    def n_threads(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def normalize(self) -> bool:
        """
        Scale the columns of X and D in place (default True).
        """
    @normalize.setter
    def normalize(self, arg0: bool) -> None:
        ...
    @property
    def precentered(self) -> bool:
        """
        The caller centered X, D and y: the solver counts the intercept and touches no data (default False).
        """
    @precentered.setter
    def precentered(self, arg0: bool) -> None:
        ...
    @property
    def scaling_mode(self) -> CTSolverScalingMode:
        """
        Scaling of the columns when normalize is True (default L2).
        """
    @scaling_mode.setter
    def scaling_mode(self, arg0: CTSolverScalingMode) -> None:
        ...
    @property
    def tie_seed(self) -> int:
        """
        Seed of the tie-break engine. 0 (default) to 2^32 - 1: a fixed seed. < 0: from the hardware entropy source. A larger seed is refused.
        """
    @tie_seed.setter
    def tie_seed(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def tol(self) -> float:
        """
        Numerical tolerance, positive and finite (default machine epsilon).
        """
    @tol.setter
    def tol(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def verbose(self) -> bool:
        """
        Print status and diagnostics (default False).
        """
    @verbose.setter
    def verbose(self, arg0: bool) -> None:
        ...
L2: CTSolverScalingMode
"""
Divide the columns by their L2 norm (default).
"""

ZSCORE: CTSolverScalingMode
"""
Divide the columns by their L2 norm over sqrt(n - 1), so their squared norm is n - 1. This is the sample SD of a centered column.
"""

