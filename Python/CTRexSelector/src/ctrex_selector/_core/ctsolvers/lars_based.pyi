"""
LARS-based terminating solvers
"""
from __future__ import annotations
import collections.abc
import ctrex_selector._core.ctsolvers
import numpy
import numpy.typing
import typing
__all__: list[str] = ['CTSolverENET', 'CTSolverENETAug', 'CTSolverIENET', 'CTSolverIENETAug', 'CTSolverLARS']
class CTSolverLARS:
    """
    Terminating complex LARS solver (CT-LARS). With normalize or intercept the held X and D are standardized in place (see restore()). Warm-startable: repeated execute_step calls with growing T_stop continue the path.
    """
    correlation_tie_tolerance: typing.ClassVar[float] = 2.3283064365386963e-10
    """
    Relative tolerance within which the path solvers take two correlation moduli as tied.
    """

    rank_tolerance_floor: typing.ClassVar[float] = 1e-12
    """
    Floor of the rank test of a new column, relative to its squared norm.
    """

    def __init__(self, X: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], D: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], y: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], options: ctrex_selector._core.ctsolvers.CTSolverOptions = ...) -> None:
        """
        Construct the solver over X (n x p), dummies D (n x num_dummies), and response y (n), complex or real. A writable complex128 array in column order is used without a copy, any other X or D is converted into one. Every other input is a field of the options.
        """
    def clear_warnings(self) -> None:
        """
        Clear the recorded warnings.
        """
    def execute_step(self, T_stop: typing.SupportsInt | typing.SupportsIndex = 0, early_stop: bool = True) -> None:
        """
        Run the solver, or continue an earlier run, until T_stop dummies are active. With T_stop = 0 or early_stop = False it runs until the active set is full, no column is left or the active columns fit the response. No other thread may use the solver during the run.
        """
    def get_actions(self) -> list[list[int]]:
        """
        Per-step signed 1-based actions: +(j + 1) is the entry of the 0-based variable j, -(j + 1) its refusal as collinear.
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
        Active variable indices in the order of their entry (unified 0-based, dummies >= p).
        """
    def get_beta(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]"]:
        """
        Complex coefficients at a path step (-1 = last).
        """
    def get_beta_path(self) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]"]:
        """
        Complex coefficient path on the original scale, dense (p_total x (steps + 1)).
        """
    @typing.overload
    def get_cp(self) -> list[float]:
        """
        Estimated Mallow's Cp values at each step.
        """
    @typing.overload
    def get_cp(self, sigma_hat_sq: typing.SupportsFloat | typing.SupportsIndex) -> list[float]:
        """
        Estimated Mallow's Cp values at each step for a given noise variance.
        """
    def get_dof(self) -> list[int]:
        """
        Degrees of freedom at each step.
        """
    def get_dropped_indices(self) -> list[int]:
        """
        Indices of the variables without variation and of those that were refused as collinear (unified index space).
        """
    def get_dummy_start_index(self) -> int:
        """
        Index of the first dummy (unified index space).
        """
    def get_inactives(self) -> list[int]:
        """
        Inactive variable indices (unified index space).
        """
    def get_intercept(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> complex:
        """
        Complex intercept at a path step, 0 without an intercept.
        """
    def get_lambda(self) -> list[float]:
        """
        Level at the start of every step, the knots of the path: the modulus that the correlations of the active columns share, in the unit of the columns that the solver runs on. Under ZSCORE it is sqrt(n - 1) times the one under L2.
        """
    def get_num_active_dummies(self) -> int:
        """
        Number of active dummies.
        """
    def get_num_actives(self) -> int:
        """
        Number of active variables.
        """
    def get_num_steps(self) -> int:
        """
        Number of path steps taken so far.
        """
    def get_num_threads(self) -> int:
        """
        Thread budget of the solver's own regions.
        """
    def get_r2(self) -> list[float]:
        """
        R^2 per step.
        """
    def get_residuals(self) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]"]:
        """
        Complex residuals of the n data rows at the current step.
        """
    def get_rss(self) -> list[float]:
        """
        RSS (sum |r|^2) per step.
        """
    def get_warnings(self) -> list[str]:
        """
        Recorded warnings (dropped columns, collinear refusals, numerical issues).
        """
    def holds_preprocessed(self) -> bool:
        """
        Whether the solver holds X and D preprocessed in place.
        """
    def restore(self) -> None:
        """
        Undo the in-place standardization of the held arrays, the attributes X and D. An array that was converted at the construction was never written, so there the held copy alone gets its values back. A no-op for a solver that did not standardize in place, which can run on. Any other one raises in execute_step() afterwards.
        """
    def set_exchangeable_tie(self, alpha: typing.SupportsFloat | typing.SupportsIndex, floor: typing.SupportsFloat | typing.SupportsIndex = 0.5) -> None:
        """
        Configure the exchangeable tie-break band of the greedy solvers: alpha finite and >= 0 (0 = off), floor in [0, 1).
        """
    def set_num_threads(self, n_threads: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the thread budget of the solver's own regions, at least 1.
        """
    def set_tie_seed(self, seed: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Seed the tie-break engine, as CTSolverOptions.tie_seed: 0 to 2^32 - 1 is a fixed seed, a negative one draws a seed, and a larger one is refused.
        """
    def set_tolerance(self, tol: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Set the numerical tolerance, positive and finite.
        """
    def solver_type_to_string(self) -> str:
        """
        Name of the solver.
        """
    @property
    def D(self) -> numpy.typing.NDArray[numpy.complex128]:
        """
        The dummies that the solver holds, by the rule of X.
        """
    @property
    def X(self) -> numpy.typing.NDArray[numpy.complex128]:
        """
        The design matrix that the solver holds: the array of the caller when it is a writable complex128 array in column order, else the converted copy.
        """
class CTSolverENET:
    """
    CT-ENET, a heuristic in the style of the elastic net, realized as a ridge-modified CT-LARS path. Variables only enter. It is no solver of the elastic-net criterion. The lambda2 penalty pulls strongly correlated variables, whether they are active or null. So a group of them that mixes actives and nulls cannot work. The coefficients are the naive ones times 1 + lambda2 when the solver scales its columns, and times 1 + lambda2 / ||x_j||^2 with normalize = False.
    """
    correlation_tie_tolerance: typing.ClassVar[float] = 2.3283064365386963e-10
    """
    Relative tolerance within which the path solvers take two correlation moduli as tied.
    """

    rank_tolerance_floor: typing.ClassVar[float] = 1e-12
    """
    Floor of the rank test of a new column, relative to its squared norm.
    """

    def __init__(self, X: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], D: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], y: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], options: ctrex_selector._core.ctsolvers.CTSolverOptions = ...) -> None:
        """
        Construct the solver over X (n x p), dummies D (n x num_dummies), and response y (n), complex or real. A writable complex128 array in column order is used without a copy, any other X or D is converted into one. Every other input is a field of the options.
        """
    def clear_warnings(self) -> None:
        """
        Clear the recorded warnings.
        """
    def execute_step(self, T_stop: typing.SupportsInt | typing.SupportsIndex = 0, early_stop: bool = True) -> None:
        """
        Run the solver, or continue an earlier run, until T_stop dummies are active. With T_stop = 0 or early_stop = False it runs until the active set is full, no column is left or the active columns fit the response. No other thread may use the solver during the run.
        """
    def get_actions(self) -> list[list[int]]:
        """
        Per-step signed 1-based actions: +(j + 1) is the entry of the 0-based variable j, -(j + 1) its refusal as collinear.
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
        Active variable indices in the order of their entry (unified 0-based, dummies >= p).
        """
    def get_alpha(self) -> float:
        """
        Level / (level + lambda2) with the current level, both for columns of norm 1, so L2 and ZSCORE give the same number. The level is the lambda1 of the elastic-net criterion only while one variable is active. 1 before the first step and without a penalty.
        """
    def get_beta(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]"]:
        """
        Complex coefficients at a path step (-1 = last).
        """
    def get_beta_path(self) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]"]:
        """
        Complex coefficient path on the original scale, dense (p_total x (steps + 1)).
        """
    @typing.overload
    def get_cp(self) -> list[float]:
        """
        Estimated Mallow's Cp values at each step.
        """
    @typing.overload
    def get_cp(self, sigma_hat_sq: typing.SupportsFloat | typing.SupportsIndex) -> list[float]:
        """
        Estimated Mallow's Cp values at each step for a given noise variance.
        """
    def get_dof(self) -> list[int]:
        """
        Degrees of freedom at each step.
        """
    def get_dropped_indices(self) -> list[int]:
        """
        Indices of the variables without variation and of those that were refused as collinear (unified index space).
        """
    def get_dummy_start_index(self) -> int:
        """
        Index of the first dummy (unified index space).
        """
    def get_inactives(self) -> list[int]:
        """
        Inactive variable indices (unified index space).
        """
    def get_intercept(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> complex:
        """
        Complex intercept at a path step, 0 without an intercept.
        """
    def get_lambda(self) -> list[float]:
        """
        Level at the start of every step, the knots of the path: the modulus that the correlations of the active columns share, in the unit of the columns that the solver runs on. Under ZSCORE it is sqrt(n - 1) times the one under L2.
        """
    def get_lambda2(self) -> float:
        """
        Ridge parameter as it was given, for columns of norm 1.
        """
    def get_num_active_dummies(self) -> int:
        """
        Number of active dummies.
        """
    def get_num_actives(self) -> int:
        """
        Number of active variables.
        """
    def get_num_steps(self) -> int:
        """
        Number of path steps taken so far.
        """
    def get_num_threads(self) -> int:
        """
        Thread budget of the solver's own regions.
        """
    def get_r2(self) -> list[float]:
        """
        R^2 per step.
        """
    def get_residuals(self) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]"]:
        """
        Complex residuals of the n data rows at the current step.
        """
    def get_rss(self) -> list[float]:
        """
        RSS (sum |r|^2) per step.
        """
    def get_warnings(self) -> list[str]:
        """
        Recorded warnings (dropped columns, collinear refusals, numerical issues).
        """
    def holds_preprocessed(self) -> bool:
        """
        Whether the solver holds X and D preprocessed in place.
        """
    def restore(self) -> None:
        """
        Undo the in-place standardization of the held arrays, the attributes X and D. An array that was converted at the construction was never written, so there the held copy alone gets its values back. A no-op for a solver that did not standardize in place, which can run on. Any other one raises in execute_step() afterwards.
        """
    def set_exchangeable_tie(self, alpha: typing.SupportsFloat | typing.SupportsIndex, floor: typing.SupportsFloat | typing.SupportsIndex = 0.5) -> None:
        """
        Configure the exchangeable tie-break band of the greedy solvers: alpha finite and >= 0 (0 = off), floor in [0, 1).
        """
    def set_num_threads(self, n_threads: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the thread budget of the solver's own regions, at least 1.
        """
    def set_tie_seed(self, seed: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Seed the tie-break engine, as CTSolverOptions.tie_seed: 0 to 2^32 - 1 is a fixed seed, a negative one draws a seed, and a larger one is refused.
        """
    def set_tolerance(self, tol: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Set the numerical tolerance, positive and finite.
        """
    def solver_type_to_string(self) -> str:
        """
        Name of the solver.
        """
    @property
    def D(self) -> numpy.typing.NDArray[numpy.complex128]:
        """
        The dummies that the solver holds, by the rule of X.
        """
    @property
    def X(self) -> numpy.typing.NDArray[numpy.complex128]:
        """
        The design matrix that the solver holds: the array of the caller when it is a writable complex128 array in column order, else the converted copy.
        """
class CTSolverENETAug:
    """
    The cross-check of CTSolverENET: CT-LARS on the ridge-augmented system. Its numbers are those of CTSolverENET up to rounding at the default tolerance. It works on copies of its own and never writes X or D.
    """
    correlation_tie_tolerance: typing.ClassVar[float] = 2.3283064365386963e-10
    """
    Relative tolerance within which the path solvers take two correlation moduli as tied.
    """

    rank_tolerance_floor: typing.ClassVar[float] = 1e-12
    """
    Floor of the rank test of a new column, relative to its squared norm.
    """

    def __init__(self, X: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], D: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], y: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], options: ctrex_selector._core.ctsolvers.CTSolverOptions = ...) -> None:
        """
        Construct the solver over X (n x p), dummies D (n x num_dummies), and response y (n), complex or real. A writable complex128 array in column order is used without a copy, any other X or D is converted into one. Every other input is a field of the options.
        """
    def clear_warnings(self) -> None:
        """
        Clear the recorded warnings.
        """
    def execute_step(self, T_stop: typing.SupportsInt | typing.SupportsIndex = 0, early_stop: bool = True) -> None:
        """
        Run the solver, or continue an earlier run, until T_stop dummies are active. With T_stop = 0 or early_stop = False it runs until the active set is full, no column is left or the active columns fit the response. No other thread may use the solver during the run.
        """
    def get_actions(self) -> list[list[int]]:
        """
        Per-step signed 1-based actions: +(j + 1) is the entry of the 0-based variable j, -(j + 1) its refusal as collinear.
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
        Active variable indices in the order of their entry (unified 0-based, dummies >= p).
        """
    def get_alpha(self) -> float:
        """
        Level / (level + lambda2) with the current level, both for columns of norm 1, so L2 and ZSCORE give the same number. The level is the lambda1 of the elastic-net criterion only while one variable is active. 1 before the first step and without a penalty.
        """
    def get_beta(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]"]:
        """
        Complex coefficients at a path step (-1 = last).
        """
    def get_beta_path(self) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]"]:
        """
        Complex coefficient path on the original scale, dense (p_total x (steps + 1)).
        """
    @typing.overload
    def get_cp(self) -> list[float]:
        """
        Estimated Mallow's Cp values at each step.
        """
    @typing.overload
    def get_cp(self, sigma_hat_sq: typing.SupportsFloat | typing.SupportsIndex) -> list[float]:
        """
        Estimated Mallow's Cp values at each step for a given noise variance.
        """
    def get_dof(self) -> list[int]:
        """
        Degrees of freedom at each step.
        """
    def get_dropped_indices(self) -> list[int]:
        """
        Indices of the variables without variation and of those that were refused as collinear (unified index space).
        """
    def get_dummy_start_index(self) -> int:
        """
        Index of the first dummy (unified index space).
        """
    def get_inactives(self) -> list[int]:
        """
        Inactive variable indices (unified index space).
        """
    def get_intercept(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> complex:
        """
        Complex intercept at a path step, 0 without an intercept.
        """
    def get_lambda(self) -> list[float]:
        """
        Level at the start of every step, the knots of the path: the modulus that the correlations of the active columns share, in the unit of the columns that the solver runs on. Under ZSCORE it is sqrt(n - 1) times the one under L2.
        """
    def get_lambda2(self) -> float:
        """
        Ridge parameter as it was given, for columns of norm 1.
        """
    def get_num_active_dummies(self) -> int:
        """
        Number of active dummies.
        """
    def get_num_actives(self) -> int:
        """
        Number of active variables.
        """
    def get_num_steps(self) -> int:
        """
        Number of path steps taken so far.
        """
    def get_num_threads(self) -> int:
        """
        Thread budget of the solver's own regions.
        """
    def get_r2(self) -> list[float]:
        """
        R^2 per step.
        """
    def get_residuals(self) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]"]:
        """
        Complex residuals of the n data rows at the current step.
        """
    def get_rss(self) -> list[float]:
        """
        RSS (sum |r|^2) per step.
        """
    def get_warnings(self) -> list[str]:
        """
        Recorded warnings (dropped columns, collinear refusals, numerical issues).
        """
    def holds_preprocessed(self) -> bool:
        """
        Whether the solver holds X and D preprocessed in place.
        """
    def restore(self) -> None:
        """
        Undo the in-place standardization of the held arrays, the attributes X and D. An array that was converted at the construction was never written, so there the held copy alone gets its values back. A no-op for a solver that did not standardize in place, which can run on. Any other one raises in execute_step() afterwards.
        """
    def set_exchangeable_tie(self, alpha: typing.SupportsFloat | typing.SupportsIndex, floor: typing.SupportsFloat | typing.SupportsIndex = 0.5) -> None:
        """
        Configure the exchangeable tie-break band of the greedy solvers: alpha finite and >= 0 (0 = off), floor in [0, 1).
        """
    def set_num_threads(self, n_threads: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the thread budget of the solver's own regions, at least 1.
        """
    def set_tie_seed(self, seed: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Seed the tie-break engine, as CTSolverOptions.tie_seed: 0 to 2^32 - 1 is a fixed seed, a negative one draws a seed, and a larger one is refused.
        """
    def set_tolerance(self, tol: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Set the numerical tolerance, positive and finite.
        """
    def solver_type_to_string(self) -> str:
        """
        Name of the solver.
        """
    @property
    def D(self) -> numpy.typing.NDArray[numpy.complex128]:
        """
        The dummies that the solver holds, by the rule of X.
        """
    @property
    def X(self) -> numpy.typing.NDArray[numpy.complex128]:
        """
        The design matrix that the solver holds: the array of the caller when it is a writable complex128 array in column order, else the converted copy.
        """
class CTSolverIENET:
    """
    CT-IENET, a heuristic in the style of the informed elastic net, realized as a CT-LARS path with the group penalty (lambda2 / 2) sum_m |1_m^H beta|^2 / p_m. Variables only enter. The penalty acts on the mean of the coefficients of a group. Where they are alike, it penalizes the direction that carries the signal, so the informed elastic net loses power on such groups. It is kept as the published method. The coefficients are the naive ones, without a correction for the penalty.
    """
    correlation_tie_tolerance: typing.ClassVar[float] = 2.3283064365386963e-10
    """
    Relative tolerance within which the path solvers take two correlation moduli as tied.
    """

    rank_tolerance_floor: typing.ClassVar[float] = 1e-12
    """
    Floor of the rank test of a new column, relative to its squared norm.
    """

    def __init__(self, X: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], D: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], y: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], groups: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], options: ctrex_selector._core.ctsolvers.CTSolverOptions = ...) -> None:
        """
        Construct the solver over X (n x p), dummies D (n x num_dummies), response y (n), complex or real, and the groups (one 0-based id per predictor, ids 0 to M - 1 without gaps). With lambda2 > 0 the number of dummies is a multiple of p. A writable complex128 array in column order is used without a copy, any other X or D is converted into one. Every other input is a field of the options.
        """
    def clear_warnings(self) -> None:
        """
        Clear the recorded warnings.
        """
    def execute_step(self, T_stop: typing.SupportsInt | typing.SupportsIndex = 0, early_stop: bool = True) -> None:
        """
        Run the solver, or continue an earlier run, until T_stop dummies are active. With T_stop = 0 or early_stop = False it runs until the active set is full, no column is left or the active columns fit the response. No other thread may use the solver during the run.
        """
    def get_actions(self) -> list[list[int]]:
        """
        Per-step signed 1-based actions: +(j + 1) is the entry of the 0-based variable j, -(j + 1) its refusal as collinear.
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
        Active variable indices in the order of their entry (unified 0-based, dummies >= p).
        """
    def get_beta(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]"]:
        """
        Complex coefficients at a path step (-1 = last).
        """
    def get_beta_path(self) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]"]:
        """
        Complex coefficient path on the original scale, dense (p_total x (steps + 1)).
        """
    @typing.overload
    def get_cp(self) -> list[float]:
        """
        Estimated Mallow's Cp values at each step.
        """
    @typing.overload
    def get_cp(self, sigma_hat_sq: typing.SupportsFloat | typing.SupportsIndex) -> list[float]:
        """
        Estimated Mallow's Cp values at each step for a given noise variance.
        """
    def get_dof(self) -> list[int]:
        """
        Degrees of freedom at each step.
        """
    def get_dropped_indices(self) -> list[int]:
        """
        Indices of the variables without variation and of those that were refused as collinear (unified index space).
        """
    def get_dummy_start_index(self) -> int:
        """
        Index of the first dummy (unified index space).
        """
    def get_groups(self) -> typing.Annotated[numpy.typing.NDArray[numpy.int32], "[m, 1]"]:
        """
        Group assignment (0-based, length p).
        """
    def get_inactives(self) -> list[int]:
        """
        Inactive variable indices (unified index space).
        """
    def get_intercept(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> complex:
        """
        Complex intercept at a path step, 0 without an intercept.
        """
    def get_lambda(self) -> list[float]:
        """
        Level at the start of every step, the knots of the path: the modulus that the correlations of the active columns share, in the unit of the columns that the solver runs on. Under ZSCORE it is sqrt(n - 1) times the one under L2.
        """
    def get_lambda2(self) -> float:
        """
        Group-penalty parameter as it was given, for columns of norm 1.
        """
    def get_num_active_dummies(self) -> int:
        """
        Number of active dummies.
        """
    def get_num_actives(self) -> int:
        """
        Number of active variables.
        """
    def get_num_groups(self) -> int:
        """
        Number of groups M.
        """
    def get_num_steps(self) -> int:
        """
        Number of path steps taken so far.
        """
    def get_num_threads(self) -> int:
        """
        Thread budget of the solver's own regions.
        """
    def get_r2(self) -> list[float]:
        """
        R^2 per step.
        """
    def get_residuals(self) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]"]:
        """
        Complex residuals of the n data rows at the current step.
        """
    def get_rss(self) -> list[float]:
        """
        RSS (sum |r|^2) per step.
        """
    def get_warnings(self) -> list[str]:
        """
        Recorded warnings (dropped columns, collinear refusals, numerical issues).
        """
    def holds_preprocessed(self) -> bool:
        """
        Whether the solver holds X and D preprocessed in place.
        """
    def restore(self) -> None:
        """
        Undo the in-place standardization of the held arrays, the attributes X and D. An array that was converted at the construction was never written, so there the held copy alone gets its values back. A no-op for a solver that did not standardize in place, which can run on. Any other one raises in execute_step() afterwards.
        """
    def set_exchangeable_tie(self, alpha: typing.SupportsFloat | typing.SupportsIndex, floor: typing.SupportsFloat | typing.SupportsIndex = 0.5) -> None:
        """
        Configure the exchangeable tie-break band of the greedy solvers: alpha finite and >= 0 (0 = off), floor in [0, 1).
        """
    def set_num_threads(self, n_threads: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the thread budget of the solver's own regions, at least 1.
        """
    def set_tie_seed(self, seed: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Seed the tie-break engine, as CTSolverOptions.tie_seed: 0 to 2^32 - 1 is a fixed seed, a negative one draws a seed, and a larger one is refused.
        """
    def set_tolerance(self, tol: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Set the numerical tolerance, positive and finite.
        """
    def solver_type_to_string(self) -> str:
        """
        Name of the solver.
        """
    @property
    def D(self) -> numpy.typing.NDArray[numpy.complex128]:
        """
        The dummies that the solver holds, by the rule of X.
        """
    @property
    def X(self) -> numpy.typing.NDArray[numpy.complex128]:
        """
        The design matrix that the solver holds: the array of the caller when it is a writable complex128 array in column order, else the converted copy.
        """
class CTSolverIENETAug:
    """
    The cross-check of CTSolverIENET: CT-LARS on the group-augmented system [X; B] with B(m, j) = sqrt(lambda2 / p_m) for j in group m. Its numbers are those of CTSolverIENET up to rounding, without ties. It works on copies of its own and never writes X or D.
    """
    correlation_tie_tolerance: typing.ClassVar[float] = 2.3283064365386963e-10
    """
    Relative tolerance within which the path solvers take two correlation moduli as tied.
    """

    rank_tolerance_floor: typing.ClassVar[float] = 1e-12
    """
    Floor of the rank test of a new column, relative to its squared norm.
    """

    def __init__(self, X: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], D: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], y: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], groups: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], options: ctrex_selector._core.ctsolvers.CTSolverOptions = ...) -> None:
        """
        Construct the solver over X (n x p), dummies D (n x num_dummies), response y (n), complex or real, and the groups (one 0-based id per predictor, ids 0 to M - 1 without gaps). With lambda2 > 0 the number of dummies is a multiple of p. A writable complex128 array in column order is used without a copy, any other X or D is converted into one. Every other input is a field of the options.
        """
    def clear_warnings(self) -> None:
        """
        Clear the recorded warnings.
        """
    def execute_step(self, T_stop: typing.SupportsInt | typing.SupportsIndex = 0, early_stop: bool = True) -> None:
        """
        Run the solver, or continue an earlier run, until T_stop dummies are active. With T_stop = 0 or early_stop = False it runs until the active set is full, no column is left or the active columns fit the response. No other thread may use the solver during the run.
        """
    def get_actions(self) -> list[list[int]]:
        """
        Per-step signed 1-based actions: +(j + 1) is the entry of the 0-based variable j, -(j + 1) its refusal as collinear.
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
        Active variable indices in the order of their entry (unified 0-based, dummies >= p).
        """
    def get_beta(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]"]:
        """
        Complex coefficients at a path step (-1 = last).
        """
    def get_beta_path(self) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]"]:
        """
        Complex coefficient path on the original scale, dense (p_total x (steps + 1)).
        """
    @typing.overload
    def get_cp(self) -> list[float]:
        """
        Estimated Mallow's Cp values at each step.
        """
    @typing.overload
    def get_cp(self, sigma_hat_sq: typing.SupportsFloat | typing.SupportsIndex) -> list[float]:
        """
        Estimated Mallow's Cp values at each step for a given noise variance.
        """
    def get_dof(self) -> list[int]:
        """
        Degrees of freedom at each step.
        """
    def get_dropped_indices(self) -> list[int]:
        """
        Indices of the variables without variation and of those that were refused as collinear (unified index space).
        """
    def get_dummy_start_index(self) -> int:
        """
        Index of the first dummy (unified index space).
        """
    def get_groups(self) -> typing.Annotated[numpy.typing.NDArray[numpy.int32], "[m, 1]"]:
        """
        Group assignment (0-based, length p).
        """
    def get_inactives(self) -> list[int]:
        """
        Inactive variable indices (unified index space).
        """
    def get_intercept(self, step: typing.SupportsInt | typing.SupportsIndex = -1) -> complex:
        """
        Complex intercept at a path step, 0 without an intercept.
        """
    def get_lambda(self) -> list[float]:
        """
        Level at the start of every step, the knots of the path: the modulus that the correlations of the active columns share, in the unit of the columns that the solver runs on. Under ZSCORE it is sqrt(n - 1) times the one under L2.
        """
    def get_lambda2(self) -> float:
        """
        Group-penalty parameter as it was given, for columns of norm 1.
        """
    def get_num_active_dummies(self) -> int:
        """
        Number of active dummies.
        """
    def get_num_actives(self) -> int:
        """
        Number of active variables.
        """
    def get_num_groups(self) -> int:
        """
        Number of groups M.
        """
    def get_num_steps(self) -> int:
        """
        Number of path steps taken so far.
        """
    def get_num_threads(self) -> int:
        """
        Thread budget of the solver's own regions.
        """
    def get_r2(self) -> list[float]:
        """
        R^2 per step.
        """
    def get_residuals(self) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]"]:
        """
        Complex residuals of the n data rows at the current step.
        """
    def get_rss(self) -> list[float]:
        """
        RSS (sum |r|^2) per step.
        """
    def get_warnings(self) -> list[str]:
        """
        Recorded warnings (dropped columns, collinear refusals, numerical issues).
        """
    def holds_preprocessed(self) -> bool:
        """
        Whether the solver holds X and D preprocessed in place.
        """
    def restore(self) -> None:
        """
        Undo the in-place standardization of the held arrays, the attributes X and D. An array that was converted at the construction was never written, so there the held copy alone gets its values back. A no-op for a solver that did not standardize in place, which can run on. Any other one raises in execute_step() afterwards.
        """
    def set_exchangeable_tie(self, alpha: typing.SupportsFloat | typing.SupportsIndex, floor: typing.SupportsFloat | typing.SupportsIndex = 0.5) -> None:
        """
        Configure the exchangeable tie-break band of the greedy solvers: alpha finite and >= 0 (0 = off), floor in [0, 1).
        """
    def set_num_threads(self, n_threads: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the thread budget of the solver's own regions, at least 1.
        """
    def set_tie_seed(self, seed: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Seed the tie-break engine, as CTSolverOptions.tie_seed: 0 to 2^32 - 1 is a fixed seed, a negative one draws a seed, and a larger one is refused.
        """
    def set_tolerance(self, tol: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Set the numerical tolerance, positive and finite.
        """
    def solver_type_to_string(self) -> str:
        """
        Name of the solver.
        """
    @property
    def D(self) -> numpy.typing.NDArray[numpy.complex128]:
        """
        The dummies that the solver holds, by the rule of X.
        """
    @property
    def X(self) -> numpy.typing.NDArray[numpy.complex128]:
        """
        The design matrix that the solver holds: the array of the caller when it is a writable complex128 array in column order, else the converted copy.
        """
