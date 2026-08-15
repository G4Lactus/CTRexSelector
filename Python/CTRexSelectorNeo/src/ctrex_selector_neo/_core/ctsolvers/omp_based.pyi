"""
OMP-based terminating solvers
"""
from __future__ import annotations
import ctrex_selector_neo._core.ctsolvers
import numpy
import numpy.typing
import typing
__all__: list[str] = ['CTOMP_Solver']
class CTOMP_Solver:
    """
    Complex terminating orthogonal matching pursuit (greedy selection by |x^H r|, full complex LS refit per step; exchangeable tie-break support).
    """
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]", "flags.writeable"], normalize: bool = True, intercept: bool = False, verbose: bool = False, scaling_mode: ctrex_selector_neo._core.ctsolvers.ScalingMode = ...) -> None:
        ...
    def execute_step(self, T_stop: typing.SupportsInt | typing.SupportsIndex = 0, early_stop: bool = True) -> None:
        """
        Compute/continue the path, stopping after T_stop dummies entered (0 = full path).
        """
    def get_actions(self) -> list[list[int]]:
        """
        Per-step signed 1-based actions (+j add, -j drop).
        """
    def get_active_dummy_indices(self) -> list[int]:
        """
        Active DUMMY indices (unified index space).
        """
    def get_active_predictor_indices(self) -> list[int]:
        """
        Active ORIGINAL predictor indices.
        """
    def get_actives(self) -> list[int]:
        """
        Active variable indices (unified 0-based; dummies >= p).
        """
    def get_beta(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]"]:
        """
        Complex coefficients at a path step (-1 = last).
        """
    def get_beta_path(self) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]"]:
        """
        Complex coefficient path (p_total x steps).
        """
    def get_count_active_dummies(self) -> int:
        """
        Number of dummies in the active set.
        """
    def get_intercept(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> complex:
        """
        Complex intercept at a path step.
        """
    def get_num_steps(self) -> int:
        """
        Number of path steps taken so far.
        """
    def get_r2(self) -> list[float]:
        """
        R^2 per step.
        """
    def get_residuals(self) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]"]:
        """
        Complex residual vector at the current step.
        """
    def get_rss(self) -> list[float]:
        """
        RSS (sum |r|^2) per step.
        """
    def get_warnings(self) -> list[str]:
        """
        Recorded warnings (dropped columns, numerical issues).
        """
    def set_exchangeable_tie(self, alpha: typing.SupportsFloat | typing.SupportsIndex, floor: typing.SupportsFloat | typing.SupportsIndex = 0.5) -> None:
        """
        Configure the exchangeable tie-break band (greedy solvers; 0 = off).
        """
    def set_tie_seed(self, seed: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Seed the tie-break RNG (AUG wrappers forward to their inner solver).
        """
