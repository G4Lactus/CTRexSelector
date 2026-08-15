"""
LARS-based terminating solvers
"""
from __future__ import annotations
import ctrex_selector_neo._core.ctsolvers
import numpy
import numpy.typing
import typing
__all__: list[str] = ['CTENETAug_Solver', 'CTENET_Solver', 'CTIENETAug_Solver', 'CTIENET_Solver', 'CTLARS_Solver', 'CTLASSO_Solver']
class CTENETAug_Solver:
    """
    Row-augmented complex elastic net (inner CT-LASSO on d2*[X; d1*I]); machine-precision equivalent to CTENET_Solver.
    """
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]", "flags.writeable"], lambda2: typing.SupportsFloat | typing.SupportsIndex, normalize: bool = True, intercept: bool = False, verbose: bool = False, scaling_mode: ctrex_selector_neo._core.ctsolvers.ScalingMode = ..., use_lars_inner: bool = False) -> None:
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
    def get_lambda2(self) -> float:
        """
        Ridge parameter of the augmentation.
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
class CTENET_Solver:
    """
    Native complex terminating elastic net (CT-LARS-EN with the Hermitian Gram modification; lambda2 >= 0, 0 = CT-LASSO).
    """
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]", "flags.writeable"], lambda2: typing.SupportsFloat | typing.SupportsIndex, normalize: bool = True, intercept: bool = False, verbose: bool = False, scaling_mode: ctrex_selector_neo._core.ctsolvers.ScalingMode = ...) -> None:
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
    def get_alpha(self) -> float:
        """
        EN mixing parameter lambda1 / (lambda1 + lambda2).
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
    def get_l1_norm(self) -> float:
        """
        L1 norm (sum of moduli) of the active coefficients.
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
class CTIENETAug_Solver:
    """
    Group-augmented complex informed elastic net (inner CT-LASSO on [X; B], B(m,j) = sqrt(l2)/sqrt(p_m)); equivalent to CTIENET_Solver.
    """
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]", "flags.writeable"], lambda2: typing.SupportsFloat | typing.SupportsIndex, groups: typing.Annotated[numpy.typing.ArrayLike, numpy.int32, "[m, 1]"], normalize: bool = True, intercept: bool = False, verbose: bool = False, scaling_mode: ctrex_selector_neo._core.ctsolvers.ScalingMode = ..., use_lars_inner: bool = False) -> None:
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
    def get_groups(self) -> typing.Annotated[numpy.typing.NDArray[numpy.int32], "[m, 1]"]:
        """
        Group assignment (0-based, length p).
        """
    def get_intercept(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> complex:
        """
        Complex intercept at a path step.
        """
    def get_lambda2(self) -> float:
        """
        Group-penalty parameter.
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
class CTIENET_Solver:
    """
    Native pathwise complex informed elastic net (group penalty (l2/2) sum_m |1_m^H beta|^2 / p_m; groups 0-based contiguous).
    """
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]", "flags.writeable", "flags.f_contiguous"], D: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]", "flags.writeable"], lambda2: typing.SupportsFloat | typing.SupportsIndex, groups: typing.Annotated[numpy.typing.ArrayLike, numpy.int32, "[m, 1]"], normalize: bool = True, intercept: bool = False, verbose: bool = False, scaling_mode: ctrex_selector_neo._core.ctsolvers.ScalingMode = ...) -> None:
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
    def get_groups(self) -> typing.Annotated[numpy.typing.NDArray[numpy.int32], "[m, 1]"]:
        """
        Group assignment (0-based, length p).
        """
    def get_intercept(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> complex:
        """
        Complex intercept at a path step.
        """
    def get_lambda2(self) -> float:
        """
        Group-penalty parameter.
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
class CTLASSO_Solver:
    """
    Terminating complex LASSO (CT-LARS plus the complex modulus-minimum drop rule; supports variable cycling).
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
    def get_cycling_ratio(self) -> float:
        """
        Removals / additions ratio (cycling diagnostic).
        """
    def get_intercept(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> complex:
        """
        Complex intercept at a path step.
        """
    def get_num_removals(self) -> int:
        """
        Total number of variable removals (drops).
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
