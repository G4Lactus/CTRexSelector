"""
LARS-based terminating solvers
"""
from __future__ import annotations
import ctrex_selector_neo._core.ctsolvers
import numpy
import numpy.typing
import typing
__all__: list[str] = ['CTLARS_Solver']
class CTLARS_Solver:
    """
    Terminating complex LARS solver (CT-LARS). X, D, y are accessed zero-copy via Eigen::Map; with normalize=True the buffers are standardized in place (see restore()). Warm-startable: repeated execute_step calls with growing T_stop continue the path.
    """
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]", "flags.writeable"], normalize: bool = True, intercept: bool = False, verbose: bool = False, scaling_mode: ctrex_selector_neo._core.ctsolvers.ScalingMode = ...) -> None:
        """
        Construct the solver over complex X (n x p), dummies D (n x num_dummies), and response y (n).
        """
    def execute_step(self, T_stop: typing.SupportsInt | typing.SupportsIndex = 0, early_stop: bool = True) -> None:
        """
        Compute/continue the CT-LARS path, stopping after T_stop dummies entered (0 = full path).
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
    def get_lambda(self) -> list[float]:
        """
        Max correlation modulus per step (regularization sequence).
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
    def restore(self, X: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]", "flags.writeable"]) -> None:
        """
        Undo the in-place standardization of X and D.
        """
