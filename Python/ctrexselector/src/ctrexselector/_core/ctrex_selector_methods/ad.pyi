"""
Augmented-dummy (AD) complex T-Rex selectors: classical, GVS, DA
"""
from __future__ import annotations
import collections.abc
import ctrexselector._core.ml_methods
import ctrexselector._core.ml_methods.clustering
import numpy
import numpy.typing
import typing
__all__: list[str] = ['AR1', 'AUTO', 'AUTO_ESTIMATE_CORRELATION', 'BT', 'CTENET', 'CTENET_AUG', 'CTIENET', 'CTIENET_AUG', 'CTLARS', 'CTOMP', 'CTRexControl', 'CTRexDAControl', 'CTRexDAResult', 'CTRexDASelector', 'CTRexGVSControl', 'CTRexGVSResult', 'CTRexGVSSelector', 'CTRexResult', 'CTRexSelector', 'CTSolverParams', 'CTSolverType', 'CV_1SE_CCD', 'CV_1SE_IEN_CCD', 'CV_MIN_IEN_CCD', 'DAMethod', 'DummyDistribution', 'EN', 'GVSLambda2Method', 'GVSType', 'HCONCAT', 'IEN', 'L2', 'LLoopStrategy', 'Lambda2CVDiagnostics', 'NN', 'NONE', 'NO_RHO_THRESH', 'PRIOR_GROUPS', 'SKIPL', 'STANDARD', 'ScalingMode', 'ZSCORE']
class ScalingMode:
    """
    Column scaling convention applied to X (in place) and to the dummy blocks, after the optional centering.

    Members:

      L2 : Divide each column by its L2 norm (default).

      ZSCORE : Divide each column by its L2 norm over sqrt(n - 1), so its squared norm is n - 1. This is the sample SD of a centered column.

      NONE : Leave the scale of the columns to the caller. With center they are still centered. The plain selector and T-Rex+DA give their dummies the norm 1, so the columns of X should have the norm 1 as well. The cluster dummies of T-Rex+GVS follow the norms of the columns of X. A lambda2 is not converted, so it fits columns of norm 1. A warning is given when a norm lies outside [0.25, 4].
    """
    L2: typing.ClassVar[ScalingMode]
    """
    Divide each column by its L2 norm (default).
    """

    NONE: typing.ClassVar[ScalingMode]
    """
    Leave the scale of the columns to the caller. With center they are still centered. The plain selector and T-Rex+DA give their dummies the norm 1, so the columns of X should have the norm 1 as well. The cluster dummies of T-Rex+GVS follow the norms of the columns of X. A lambda2 is not converted, so it fits columns of norm 1. A warning is given when a norm lies outside [0.25, 4].
    """

    ZSCORE: typing.ClassVar[ScalingMode]
    """
    Divide each column by its L2 norm over sqrt(n - 1), so its squared norm is n - 1. This is the sample SD of a centered column.
    """

    __members__: typing.ClassVar[dict[str, ScalingMode]]
    @typing.overload
    def __eq__(self, other: ScalingMode, /) -> bool:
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
    def __ne__(self, other: ScalingMode, /) -> bool:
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
class LLoopStrategy:
    """
    Strategy of the L-loop (dummy-count calibration).

    Members:

      SKIPL : Skip the L-loop: fixed dummies = max_dummy_multiplier * p. With a multiplier of 10 or more, a path solver and no stagnation stop it can exceed the target FDR, and the selector warns.

      STANDARD : Fresh dummies at each L iteration (default).

      HCONCAT : Horizontally expand the dummy matrices (reuses earlier draws).
    """
    HCONCAT: typing.ClassVar[LLoopStrategy]
    """
    Horizontally expand the dummy matrices (reuses earlier draws).
    """

    SKIPL: typing.ClassVar[LLoopStrategy]
    """
    Skip the L-loop: fixed dummies = max_dummy_multiplier * p. With a multiplier of 10 or more, a path solver and no stagnation stop it can exceed the target FDR, and the selector warns.
    """

    STANDARD: typing.ClassVar[LLoopStrategy]
    """
    Fresh dummies at each L iteration (default).
    """

    __members__: typing.ClassVar[dict[str, LLoopStrategy]]
    @typing.overload
    def __eq__(self, other: LLoopStrategy, /) -> bool:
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
    def __ne__(self, other: LLoopStrategy, /) -> bool:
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
class DummyDistribution:
    """
    The kind of the dummies that a selector draws (default MATCHED).
    """
    class Type:
        """
        Dummy distribution type enumeration.

        Members:

          MATCHED : Each dummy holds the circularity quotient of a column of X exactly and is random otherwise. In T-Rex+GVS a Gaussian draw with the covariance and the pseudo-covariance of the cluster.

          COMPLEX_GAUSSIAN : Proper (circularly-symmetric) complex Gaussian CN(0, 1), whatever X is. In T-Rex+GVS a proper draw with the covariance of the cluster.
        """
        COMPLEX_GAUSSIAN: typing.ClassVar[DummyDistribution.Type]
        """
        Proper (circularly-symmetric) complex Gaussian CN(0, 1), whatever X is. In T-Rex+GVS a proper draw with the covariance of the cluster.
        """

        MATCHED: typing.ClassVar[DummyDistribution.Type]
        """
        Each dummy holds the circularity quotient of a column of X exactly and is random otherwise. In T-Rex+GVS a Gaussian draw with the covariance and the pseudo-covariance of the cluster.
        """

        __members__: typing.ClassVar[dict[str, DummyDistribution.Type]]
        @typing.overload
        def __eq__(self, other: DummyDistribution.Type, /) -> bool:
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
        def __ne__(self, other: DummyDistribution.Type, /) -> bool:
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
    @staticmethod
    def complex_gaussian() -> DummyDistribution:
        """
        The proper complex Gaussian type: CN(0, 1) dummies, whatever X is.
        """
    @staticmethod
    def matched() -> DummyDistribution:
        """
        The matched type: a dummy follows a column of X, and in T-Rex+GVS its cluster.
        """
    @typing.overload
    def __init__(self) -> None:
        """
        The default, MATCHED.
        """
    @typing.overload
    def __init__(self, type: DummyDistribution.Type) -> None:
        ...
    def get_type(self) -> DummyDistribution.Type:
        """
        Distribution type.
        """
    @property
    def type(self) -> DummyDistribution.Type:
        """
        Distribution type (default MATCHED).
        """
    @type.setter
    def type(self, arg0: DummyDistribution.Type) -> None:
        ...
class CTSolverType:
    """
    Solver used for the K random experiments.

    Members:

      CTLARS : Complex terminating LARS (default of the plain selector and of T-Rex+DA).

      CTENET : CT-ENET, a heuristic in the style of the elastic net: a ridge-modified CT-LARS path (default of T-Rex+GVS).

      CTENET_AUG : The cross-check of CTENET: CT-LARS on the row-augmented system.

      CTIENET : CT-IENET, a heuristic in the style of the informed elastic net: a CT-LARS path with the group penalty (T-Rex+GVS only).

      CTIENET_AUG : The cross-check of CTIENET: CT-LARS on the group-augmented system (T-Rex+GVS only).

      CTOMP : Complex terminating orthogonal matching pursuit, a step-wise solver.
    """
    CTENET: typing.ClassVar[CTSolverType]
    """
    CT-ENET, a heuristic in the style of the elastic net: a ridge-modified CT-LARS path (default of T-Rex+GVS).
    """

    CTENET_AUG: typing.ClassVar[CTSolverType]
    """
    The cross-check of CTENET: CT-LARS on the row-augmented system.
    """

    CTIENET: typing.ClassVar[CTSolverType]
    """
    CT-IENET, a heuristic in the style of the informed elastic net: a CT-LARS path with the group penalty (T-Rex+GVS only).
    """

    CTIENET_AUG: typing.ClassVar[CTSolverType]
    """
    The cross-check of CTIENET: CT-LARS on the group-augmented system (T-Rex+GVS only).
    """

    CTLARS: typing.ClassVar[CTSolverType]
    """
    Complex terminating LARS (default of the plain selector and of T-Rex+DA).
    """

    CTOMP: typing.ClassVar[CTSolverType]
    """
    Complex terminating orthogonal matching pursuit, a step-wise solver.
    """

    __members__: typing.ClassVar[dict[str, CTSolverType]]
    @typing.overload
    def __eq__(self, other: CTSolverType, /) -> bool:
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
    def __ne__(self, other: CTSolverType, /) -> bool:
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
class CTSolverParams:
    """
    Solver-specific hyperparameters travelling alongside the type.
    """
    def __init__(self, **kwargs: typing.Any) -> None:
        """
        Every keyword sets the field of its name, and every other field keeps its default. The fields stay writable afterwards.

        Fields: exch_tie_alpha, exch_tie_floor, lambda2, tol.
        """
    @property
    def exch_tie_alpha(self) -> float:
        """
        Width of the exchangeable-tie band of CTOMP, finite and >= 0 (default 0 = off). A CTRexDAControl starts at 0.25, and a caller who replaces its solver_params as a whole sets 0 again. The other solvers do not read it. T-Rex+GVS refuses any value but the default.
        """
    @exch_tie_alpha.setter
    def exch_tie_alpha(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def exch_tie_floor(self) -> float:
        """
        Minimum |correlation| of an exchangeable-tie candidate, in [0, 1) (default 0.5), read when exch_tie_alpha > 0. T-Rex+GVS refuses any value but the default.
        """
    @exch_tie_floor.setter
    def exch_tie_floor(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def lambda2(self) -> float:
        """
        Ridge or group penalty of the elastic-net solvers, >= 0 (default 0.1), stated for columns of norm 1. The selector applies it times 1 under L2, times n - 1 under ZSCORE, and as it is under NONE. A value that is not finite, also after this product, is refused at construction. T-Rex+GVS reads the lambda2 of its own control and refuses any value but the default here.
        """
    @lambda2.setter
    def lambda2(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def tol(self) -> float:
        """
        Numerical tolerance of the solver, positive and finite (default machine epsilon).
        """
    @tol.setter
    def tol(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class CTRexControl:
    """
    Control parameters of the Complex T-Rex selector.
    """
    def __init__(self, **kwargs: typing.Any) -> None:
        """
        Every keyword sets the field of its name, and every other field keeps its default. The fields stay writable afterwards.

        Fields: K, center, dummy_distribution, lloop_strategy, max_dummy_multiplier, max_inner_threads, max_outer_threads, opt_thresh, parallel_rnd_experiments, scaling_mode, seed, solver_params, solver_type, tloop_max_stagnant_steps, tloop_stagnation_stop, use_max_T_stop, verbose.
        """
    @property
    def K(self) -> int:
        """
        Number of random experiments (default 20, at least 2).
        """
    @K.setter
    def K(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def center(self) -> bool:
        """
        Center X and y before scaling (complex intercept absorption). Default False: sensing models (steering / Vandermonde / Fourier dictionaries) have no intercept, and centering annihilates constant atoms. Enable only when the model contains a complex intercept. A dummy keeps the share of its mean that the columns of X show, 0 under center.
        """
    @center.setter
    def center(self, arg0: bool) -> None:
        ...
    @property
    def dummy_distribution(self) -> DummyDistribution:
        """
        Kind of the dummies. MATCHED (default) gives each dummy the circularity quotient of a column of X. COMPLEX_GAUSSIAN is the proper complex Gaussian dummy of the published selector. It holds the target FDR for proper columns and can exceed it for others.
        """
    @dummy_distribution.setter
    def dummy_distribution(self, arg0: DummyDistribution) -> None:
        ...
    @property
    def lloop_strategy(self) -> LLoopStrategy:
        """
        L-loop strategy (default STANDARD).
        """
    @lloop_strategy.setter
    def lloop_strategy(self, arg0: LLoopStrategy) -> None:
        ...
    @property
    def max_dummy_multiplier(self) -> int:
        """
        Maximum dummy multiplier (default 10, at least 1).
        """
    @max_dummy_multiplier.setter
    def max_dummy_multiplier(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def max_inner_threads(self) -> int:
        """
        Thread budget of the solvers and of the column passes of the selector (default 1, at least 1).
        """
    @max_inner_threads.setter
    def max_inner_threads(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def max_outer_threads(self) -> int:
        """
        Threads of the parallel K-loop (default 1, at least 1), capped at K. Not read while parallel_rnd_experiments is False.
        """
    @max_outer_threads.setter
    def max_outer_threads(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def opt_thresh(self) -> float:
        """
        Voting level of the L-loop FDP check, in [0, 1] (default 0.75).
        """
    @opt_thresh.setter
    def opt_thresh(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def parallel_rnd_experiments(self) -> bool:
        """
        Run the K random experiments in parallel (default False: in sequence). It takes effect with max_outer_threads above 1.
        """
    @parallel_rnd_experiments.setter
    def parallel_rnd_experiments(self, arg0: bool) -> None:
        ...
    @property
    def scaling_mode(self) -> ScalingMode:
        """
        Scaling of the columns of X (in place) and of the dummies (default L2). Every solver selects the same under L2 and ZSCORE, up to ties that rounding decides. A lambda2 is stated for columns of norm 1, and the selector converts it to the columns that it scaled. NONE leaves the scale to the caller and converts nothing, see ScalingMode.NONE.
        """
    @scaling_mode.setter
    def scaling_mode(self, arg0: ScalingMode) -> None:
        ...
    @property
    def seed(self) -> int:
        """
        Seed of the dummy generation, 64 bits wide. A seed >= 0 makes the run reproducible, a negative seed (default -1) draws from the hardware entropy source.
        """
    @seed.setter
    def seed(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def solver_params(self) -> CTSolverParams:
        """
        Solver hyperparameters.
        """
    @solver_params.setter
    def solver_params(self, arg0: CTSolverParams) -> None:
        ...
    @property
    def solver_type(self) -> CTSolverType:
        """
        Solver of the K random experiments (default CTLARS, in a CTRexGVSControl CTENET). The plain selector and T-Rex+DA refuse CTIENET and CTIENET_AUG, which need groups.
        """
    @solver_type.setter
    def solver_type(self, arg0: CTSolverType) -> None:
        ...
    @property
    def tloop_max_stagnant_steps(self) -> int:
        """
        Consecutive non-increasing T-loop iterations before the stagnation stop fires (default 5, at least 1).
        """
    @tloop_max_stagnant_steps.setter
    def tloop_max_stagnant_steps(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def tloop_stagnation_stop(self) -> bool | None:
        """
        T-loop stagnation stop. None (default) = AUTO by solver family: on for greedy solvers (CTOMP), off for the path solvers.
        """
    @tloop_stagnation_stop.setter
    def tloop_stagnation_stop(self, arg0: bool | None) -> None:
        ...
    @property
    def use_max_T_stop(self) -> bool:
        """
        Cap T_stop at min(num_dummies, ceil(n / 2)) (default True).
        """
    @use_max_T_stop.setter
    def use_max_T_stop(self, arg0: bool) -> None:
        ...
    @property
    def verbose(self) -> bool:
        """
        Verbose progress output (default True).
        """
    @verbose.setter
    def verbose(self, arg0: bool) -> None:
        ...
class CTRexResult:
    """
    Result of the Complex T-Rex selection.
    """
    @property
    def FDP_hat_mat(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Estimated FDP per (T, V) cell (T_stop x v_len).
        """
    @property
    def Phi_mat(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Relative occurrences per T (T_stop x p).
        """
    @property
    def Phi_prime(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Deflated occurrences at the final T (p): capped at 1 from above, negative values kept. For T_stop > 1 this is not the step of the selection, which is taken at T_star < T_stop.
        """
    @property
    def R_mat(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Number of selected variables per (T, V) cell. It has T_stop - 1 rows when T_stop > 1, because the selection leaves the final T out, else one row.
        """
    @property
    def T_star(self) -> int:
        """
        Stopping time of the selection: the selected variables are those whose relative occurrence at T_star dummies exceeds v_thresh. 0 when no (T, V) cell is feasible.
        """
    @property
    def T_stop(self) -> int:
        """
        Final T_stop reached by the T-loop. The selection is taken at T_star.
        """
    @property
    def dummy_multiplier_L(self) -> int:
        """
        Calibrated dummy multiplier L (num_dummies / p).
        """
    @property
    def mean_FDP_hat(self) -> float:
        """
        Mean of the jackknife pseudo-values of the FDP estimate of the selection, cut to [0, 1]. It only shows the bias of the estimate and is no better one. The estimate stays the estimated FDP of the selected cell (T_star, v_thresh). 0 before a run and for an empty selection.
        """
    @property
    def num_dummies(self) -> int:
        """
        Calibrated number of dummies.
        """
    @property
    def sd_FDP_hat(self) -> float:
        """
        Standard error of the FDP estimate of the selection, from the jackknife over the K random experiments. It describes the influence of the dummies and carries no confidence level. 0 before a run and for an empty selection.
        """
    @property
    def selected_indices(self) -> list[int]:
        """
        0-based indices of the selected variables, ascending.
        """
    @property
    def selected_var(self) -> typing.Annotated[numpy.typing.NDArray[numpy.int32], "[m, 1]"]:
        """
        0/1 selection indicator over the p original variables.
        """
    @property
    def v_thresh(self) -> float:
        """
        Winning voting threshold, exactly 1.0 when no (T, V) cell is feasible.
        """
    @property
    def voting_grid(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Voting grid of the T-Rex paper: (K + 2i) / (2K) for i = 0, 1, ... while below 1.
        """
class CTRexSelector:
    """
    Complex T-Rex selector: FDR-controlled variable selection for high-dimensional complex-valued linear regression. X is accessed zero-copy: normalized IN PLACE at construction and restored to its original values up to rounding at the end of select(), by restore(), or when the selector is garbage-collected. Constructing a second live selector on the same buffer raises. y is copied, and the copy is centered only under CTRexControl.center.
    """
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]"], tFDR: typing.SupportsFloat | typing.SupportsIndex, ctrex_control: CTRexControl = ...) -> None:
        """
        Construct the selector on X (n x p) and y (n) at the target FDR level tFDR in [0, 1]. The control is copied. A derived control belongs to its own selector and raises TypeError.
        """
    def can_select(self) -> bool:
        """
        Whether select() can still run: True before a run, False after select() and after restore().
        """
    def get_FDP_hat_mat(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Estimated FDP per (T, V) cell.
        """
    def get_K(self) -> int:
        """
        Number of random experiments.
        """
    def get_Phi_mat(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Relative occurrences per T.
        """
    def get_Phi_prime(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Deflated occurrences at the final T.
        """
    def get_R_mat(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Number of selected variables per (T, V) cell.
        """
    def get_T_star(self) -> int:
        """
        Stopping time of the selection (CTRexResult.T_star).
        """
    def get_T_stop(self) -> int:
        """
        Final T_stop of the T-loop.
        """
    def get_X_means(self) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]"]:
        """
        Column means removed from X (p, zero without centering).
        """
    def get_X_scales(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Column scales divided out of X (p, one under ScalingMode.NONE).
        """
    def get_dummy_multiplier_L(self) -> int:
        """
        Calibrated dummy multiplier L (num_dummies / p).
        """
    def get_max_dummy_multiplier(self) -> int:
        """
        Maximum dummy multiplier.
        """
    def get_mean_FDP_hat(self) -> float:
        """
        Mean of the jackknife pseudo-values of the FDP estimate, which only shows its bias (CTRexResult.mean_FDP_hat).
        """
    def get_num_dummies(self) -> int:
        """
        Calibrated number of dummies.
        """
    def get_num_selected(self) -> int:
        """
        Number of selected variables.
        """
    def get_result(self) -> CTRexResult:
        """
        The result of the run, as select() returned it. Before select() the matrices are empty and T_stop, T_star and v_thresh are 0.
        """
    def get_sd_FDP_hat(self) -> float:
        """
        Standard error of the FDP estimate of the selection (CTRexResult.sd_FDP_hat).
        """
    def get_selected_indices(self) -> list[int]:
        """
        0-based indices of the selected variables, ascending.
        """
    def get_selected_var(self) -> typing.Annotated[numpy.typing.NDArray[numpy.int32], "[m, 1]"]:
        """
        0/1 selection indicator (CTRexResult.selected_var).
        """
    def get_tFDR(self) -> float:
        """
        Target FDR level.
        """
    def get_tloop_stagnation_stop(self) -> bool:
        """
        The resolved stagnation-stop setting (AUTO already replaced by the default of the solver family).
        """
    def get_use_max_T_stop(self) -> bool:
        """
        Whether T_stop is capped at min(num_dummies, ceil(n / 2)).
        """
    def get_v_thresh(self) -> float:
        """
        Winning voting threshold.
        """
    def get_voting_grid(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Voting grid.
        """
    def get_y_mean(self) -> complex:
        """
        Mean removed from y (zero without centering).
        """
    def restore(self) -> None:
        """
        Give X back before select(): undo the in-place normalization and release the buffer claim. Idempotent, and a no-op after select(). A restored selector cannot run.
        """
    def select(self) -> CTRexResult:
        """
        Run the full selection (L-loop, T-loop, voting) and return a CTRexResult. A selector runs once: a second call raises, and so does a call after restore(). Releases the GIL so the C++ OpenMP parallelism can run. No other thread may use the selector during the run.
        """
class GVSType:
    """
    GVS penalty flavor. CTRexGVSControl.solver_type names the solver of the track.

    Members:

      EN : Complex Elastic Net, ridge penalty in CTENET (default) or in its cross-check CTENET_AUG.

      IEN : Complex Informed Elastic Net, group penalty in CTIENET (default) or in its cross-check CTIENET_AUG.
    """
    EN: typing.ClassVar[GVSType]
    """
    Complex Elastic Net, ridge penalty in CTENET (default) or in its cross-check CTENET_AUG.
    """

    IEN: typing.ClassVar[GVSType]
    """
    Complex Informed Elastic Net, group penalty in CTIENET (default) or in its cross-check CTIENET_AUG.
    """

    __members__: typing.ClassVar[dict[str, GVSType]]
    @typing.overload
    def __eq__(self, other: GVSType, /) -> bool:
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
    def __ne__(self, other: GVSType, /) -> bool:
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
class GVSLambda2Method:
    """
    Rule for lambda2 where the control gives no value (lambda2 < 0). Every rule returns lambda2 for columns of norm 1, and it fits an intercept exactly when center is set. The CV_*_IEN_CCD rules read the groups and need gvs_type = IEN. They cross-validate the informed elastic-net criterion by coordinate descent, over a grid of lambda2 and with the best lambda1 for each value. Their picks follow the units of y.

    Members:

      CV_1SE_CCD : One-standard-error value of a ridge regression of the response on X (made for the EN track). The response is divided by its root mean square first, so the rule does not depend on the units of y.

      CV_1SE_IEN_CCD : One-standard-error value of the informed elastic net (IEN only).

      CV_MIN_IEN_CCD : Value of the smallest error of the informed elastic net (IEN only).

      AUTO : No rule: the fixed CTRexGVSSelector.default_lambda2 on both tracks (default).
    """
    AUTO: typing.ClassVar[GVSLambda2Method]
    """
    No rule: the fixed CTRexGVSSelector.default_lambda2 on both tracks (default).
    """

    CV_1SE_CCD: typing.ClassVar[GVSLambda2Method]
    """
    One-standard-error value of a ridge regression of the response on X (made for the EN track). The response is divided by its root mean square first, so the rule does not depend on the units of y.
    """

    CV_1SE_IEN_CCD: typing.ClassVar[GVSLambda2Method]
    """
    One-standard-error value of the informed elastic net (IEN only).
    """

    CV_MIN_IEN_CCD: typing.ClassVar[GVSLambda2Method]
    """
    Value of the smallest error of the informed elastic net (IEN only).
    """

    __members__: typing.ClassVar[dict[str, GVSLambda2Method]]
    @typing.overload
    def __eq__(self, other: GVSLambda2Method, /) -> bool:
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
    def __ne__(self, other: GVSLambda2Method, /) -> bool:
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
class CTRexGVSControl(CTRexControl):
    """
    Control of T-Rex+GVS: the fields of CTRexControl and the GVS ones. solver_type names the solver: CTENET (default) or CTENET_AUG with EN, CTIENET (which the default CTENET stands for) or CTIENET_AUG with IEN. Any other solver is refused.
    """
    def __init__(self, **kwargs: typing.Any) -> None:
        """
        Every keyword sets the field of its name, and every other field keeps its default. The fields stay writable afterwards.

        Fields: K, center, corr_max, cv_dfmax_ratio, cv_lambda_min_ratio, cv_n_folds, cv_n_lambda, cv_n_lambda1, cv_n_lambda2, cv_seed, dummy_distribution, group_labels, gvs_type, hc_linkage, lambda2, lambda2_method, lloop_strategy, max_dummy_multiplier, max_inner_threads, max_outer_threads, opt_thresh, parallel_rnd_experiments, prior_groups, scaling_mode, seed, solver_params, solver_type, svd_method, tloop_max_stagnant_steps, tloop_stagnation_stop, use_max_T_stop, verbose.
        """
    @property
    def corr_max(self) -> float:
        """
        Correlation threshold in (0, 1): the tree is cut at height 1 - corr_max (default 0.5).
        """
    @corr_max.setter
    def corr_max(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def cv_dfmax_ratio(self) -> float:
        """
        CV_*_IEN_CCD only: support cap of the lambda_1 paths as a share of the rows of the smallest training fold, finite (default 0.8). A path ends at its first point with more nonzero coefficients. A value <= 0 switches the cap off, and a larger one takes longer.
        """
    @cv_dfmax_ratio.setter
    def cv_dfmax_ratio(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def cv_lambda_min_ratio(self) -> float:
        """
        Grid ratio of CV_1SE_CCD, its smallest lambda over its largest one (default 1e-3). A value outside (0, 1) is refused at construction when this rule runs.
        """
    @cv_lambda_min_ratio.setter
    def cv_lambda_min_ratio(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def cv_n_folds(self) -> int:
        """
        Folds of every lambda2 rule, in [2, n] (default 10). The smallest training fold needs 2 rows, so 2 folds need n >= 4.
        """
    @cv_n_folds.setter
    def cv_n_folds(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def cv_n_lambda(self) -> int:
        """
        Grid size of CV_1SE_CCD, at least 2 (default 100).
        """
    @cv_n_lambda.setter
    def cv_n_lambda(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def cv_n_lambda1(self) -> int:
        """
        CV_*_IEN_CCD only: nuisance lambda_1 path length, at least 2 (default 40, profiled out).
        """
    @cv_n_lambda1.setter
    def cv_n_lambda1(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def cv_n_lambda2(self) -> int:
        """
        CV_*_IEN_CCD only: lambda2 grid size of the 2D scan, at least 2 (default 100).
        """
    @cv_n_lambda2.setter
    def cv_n_lambda2(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def cv_seed(self) -> int:
        """
        Seed for the CV fold permutation. Negative (default -1) = derived from the selector seed. A rule reads only the low 32 bits of either seed, so 5 and 5 + 2**32 give the same folds.
        """
    @cv_seed.setter
    def cv_seed(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def group_labels(self) -> list[str]:
        """
        Optional names of the groups of prior_groups, one per group. Refused without prior_groups.
        """
    @group_labels.setter
    def group_labels(self, arg0: collections.abc.Sequence[str]) -> None:
        ...
    @property
    def gvs_type(self) -> GVSType:
        """
        Penalty flavor (default EN).
        """
    @gvs_type.setter
    def gvs_type(self, arg0: GVSType) -> None:
        ...
    @property
    def hc_linkage(self) -> ctrexselector._core.ml_methods.clustering.LinkageMethod:
        """
        Clustering linkage: SINGLE (default), COMPLETE, AVERAGE or WPGMA. WARD is refused at construction, also beside prior_groups, because its merge heights are no coherence distances.
        """
    @hc_linkage.setter
    def hc_linkage(self, arg0: ctrexselector._core.ml_methods.clustering.LinkageMethod) -> None:
        ...
    @property
    def lambda2(self) -> float:
        """
        L2 penalty, stated for columns of norm 1, as the default and the pick of a rule are. The selector applies it times 1 under L2, times n - 1 under ZSCORE, and as it is under NONE. A value that is not finite, also after this product, is refused at construction. Negative (default -1) = the choice of lambda2_method. 0 switches the grouping effect of the solver off.
        """
    @lambda2.setter
    def lambda2(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def lambda2_method(self) -> GVSLambda2Method:
        """
        Read when lambda2 < 0. AUTO (default) stands for the fixed CTRexGVSSelector.default_lambda2 on both tracks, and every other value names a cross-validation rule. A CV_*_IEN_CCD rule with gvs_type = EN is refused at construction.
        """
    @lambda2_method.setter
    def lambda2_method(self, arg0: GVSLambda2Method) -> None:
        ...
    @property
    def prior_groups(self) -> list[int]:
        """
        Optional prior cluster assignment (length p, ids from 0 to M - 1 without gaps). Empty (default) = auto-clustering (HAC). Reading the field returns a copy, so a change needs an assignment.
        """
    @prior_groups.setter
    def prior_groups(self, arg0: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> None:
        ...
    @property
    def svd_method(self) -> ctrexselector._core.ml_methods.SVDMethod:
        """
        Algorithm of the SVD behind the factor of a MATCHED cluster with fewer than n / 2 members (default JACOBI). DIVIDE_AND_CONQUER is faster from about 20 members on. COMPLEX_GAUSSIAN does not read the field.
        """
    @svd_method.setter
    def svd_method(self, arg0: ctrexselector._core.ml_methods.SVDMethod) -> None:
        ...
class Lambda2CVDiagnostics:
    """
    What a lambda2 CV tuner did.
    """
    @property
    def at_grid_edge(self) -> bool:
        """
        The returned lambda2 is the first or the last value of the grid, so it is an edge of the search and no optimum of the cross-validation. The last value of a grid that CV_1SE_CCD cut short does not count.
        """
    @property
    def dfmax_ratio(self) -> float:
        """
        The cv_dfmax_ratio behind support_cap. 0 when no CV_*_IEN_CCD rule ran.
        """
    @property
    def grid_index(self) -> int:
        """
        0-based index of the returned lambda2 on the grid of the tuner, which descends for CV_1SE_CCD and ascends for the CV_*_IEN_CCD rules. 0 beside a grid_size of 0 when no tuner ran.
        """
    @property
    def grid_size(self) -> int:
        """
        Number of lambda2 values on the grid of the tuner (0: no tuner ran).
        """
    @property
    def low_dimensional(self) -> bool:
        """
        p <= support_cap, or no cap: the cap cannot bind.
        """
    @property
    def num_nonconverged(self) -> int:
        """
        Number of fits of the cross-validation that stopped at the limit of the sweeps without convergence (0 = healthy).
        """
    @property
    def num_profile_at_edge(self) -> int:
        """
        Number of lambda2 values whose profiled lambda_1 optimum landed on a truncation edge (0 = healthy).
        """
    @property
    def profile_at_edge(self) -> bool:
        """
        The profiled lambda_1 optimum of the returned lambda2 is the last fitted point of its lambda_1 path.
        """
    @property
    def profile_at_support_cap(self) -> bool:
        """
        profile_at_edge, and the support cap ended that path. A larger cv_dfmax_ratio moves this edge.
        """
    @property
    def ran(self) -> bool:
        """
        A CV tuner ran (False: lambda2 came from the caller or is a fixed default).
        """
    @property
    def seconds(self) -> float:
        """
        Wall-clock seconds spent resolving lambda2.
        """
    @property
    def support_cap(self) -> int:
        """
        Support cap (glmnet dfmax) applied, or -1 when disabled.
        """
class CTRexGVSResult(CTRexResult):
    """
    Result of the GVS Complex T-Rex selection: the fields of CTRexResult and the grouping and lambda2 of the run.
    """
    @property
    def assigned_groups(self) -> typing.Annotated[numpy.typing.NDArray[numpy.int32], "[m, 1]"]:
        """
        0-based group id per variable (length p).
        """
    @property
    def group_labels(self) -> list[str]:
        """
        Names of the groups, as supplied (empty when none were).
        """
    @property
    def gvs_type(self) -> GVSType:
        """
        Penalty of the grouped selection that was applied.
        """
    @property
    def hc_linkage_used(self) -> str:
        """
        Origin of the groups: 'prior' when they were supplied, else the linkage: 'single', 'complete', 'average' or 'wpgma'.
        """
    @property
    def lambda2_cv_diagnostics(self) -> Lambda2CVDiagnostics:
        """
        What the lambda2 tuner did to arrive at lambda2_used.
        """
    @property
    def lambda2_used(self) -> float:
        """
        lambda2 of the run: the supplied value, the fixed default, or the pick of the rule lambda2_method, for columns of norm 1 in every scaling mode. -1 before a run.
        """
    @property
    def num_groups(self) -> int:
        """
        Number of groups M, supplied or found by the clustering.
        """
class CTRexGVSSelector(CTRexSelector):
    """
    Complex T-Rex selector with grouped variable selection (coherence clustering or prior groups, cluster dummies, and the EN or IEN penalty in the solver).
    """
    default_lambda2: typing.ClassVar[float] = 3.0
    """
    lambda2 where the control gives no value and no rule, on both tracks and for columns of norm 1.
    """

    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]"], tFDR: typing.SupportsFloat | typing.SupportsIndex, gvs_control: CTRexGVSControl = ...) -> None:
        """
        Construct the selector on X (n x p) and y (n) at the target FDR level tFDR in [0, 1]. The control is copied.
        """
    def get_assigned_groups(self) -> typing.Annotated[numpy.typing.NDArray[numpy.int32], "[m, 1]"]:
        """
        0-based group id per variable.
        """
    def get_group_labels(self) -> list[str]:
        """
        Names of the groups, as supplied.
        """
    def get_gvs_type(self) -> GVSType:
        """
        Penalty of the grouped selection that was applied.
        """
    def get_hc_linkage_used(self) -> str:
        """
        Origin of the groups: 'prior' or the name of the linkage.
        """
    def get_lambda2_cv_diagnostics(self) -> Lambda2CVDiagnostics:
        """
        Health record of the lambda2 CV tuner run. Every rule fills ran, seconds, grid_index, grid_size, at_grid_edge and num_nonconverged, and the CV_*_IEN_CCD rules alone fill the other fields.
        """
    def get_lambda2_used(self) -> float:
        """
        lambda2 of the run, for columns of norm 1 (-1 before a run).
        """
    def get_num_groups(self) -> int:
        """
        Number of groups M.
        """
    def get_result(self) -> CTRexGVSResult:
        """
        The result of the run, as select() returned it and widened by the GVS fields. Before select() it holds the defaults.
        """
class DAMethod:
    """
    Neighbor-definition method for the dependency-aware deflation.

    Members:

      AR1 : Windowed deflation over ordered predictors (AR(1) model).

      BT : Binary-tree dendrogram cut over a rho grid (default).

      NN : Nearest-neighbor correlation threshold sweep.

      PRIOR_GROUPS : Constrained sub-clustering within user-supplied groups.
    """
    AR1: typing.ClassVar[DAMethod]
    """
    Windowed deflation over ordered predictors (AR(1) model).
    """

    BT: typing.ClassVar[DAMethod]
    """
    Binary-tree dendrogram cut over a rho grid (default).
    """

    NN: typing.ClassVar[DAMethod]
    """
    Nearest-neighbor correlation threshold sweep.
    """

    PRIOR_GROUPS: typing.ClassVar[DAMethod]
    """
    Constrained sub-clustering within user-supplied groups.
    """

    __members__: typing.ClassVar[dict[str, DAMethod]]
    @typing.overload
    def __eq__(self, other: DAMethod, /) -> bool:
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
    def __ne__(self, other: DAMethod, /) -> bool:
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
class CTRexDAControl(CTRexControl):
    """
    Control of the dependency-aware selector: the fields of CTRexControl and the dependency-aware ones. A fresh control has solver_params.exch_tie_alpha = 0.25, the tie band of CTOMP. A caller who replaces solver_params as a whole switches the band off again.
    """
    def __init__(self, **kwargs: typing.Any) -> None:
        """
        Every keyword sets the field of its name, and every other field keeps its default. The fields stay writable afterwards.

        Fields: K, center, corr_coef, da_method, dummy_distribution, hc_grid_length, hc_linkage, lloop_strategy, max_dummy_multiplier, max_inner_threads, max_outer_threads, opt_thresh, parallel_rnd_experiments, prior_groups, rho_thresh_da, scaling_mode, seed, solver_params, solver_type, tloop_max_stagnant_steps, tloop_stagnation_stop, use_max_T_stop, verbose.
        """
    @property
    def corr_coef(self) -> float:
        """
        AR1: correlation coefficient of neighboring columns in [-1, 1], of which the magnitude counts. AUTO_ESTIMATE_CORRELATION (default) requests the estimate, the mean modulus of the coherence of neighboring columns.
        """
    @corr_coef.setter
    def corr_coef(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def da_method(self) -> DAMethod:
        """
        Neighbor-definition method (default BT). PRIOR_GROUPS replaces it if prior_groups is set.
        """
    @da_method.setter
    def da_method(self, arg0: DAMethod) -> None:
        ...
    @property
    def hc_grid_length(self) -> int:
        """
        Number of rho-grid points, in [2, p] for BT and PRIOR_GROUPS and in [1, p] for NN. 0 (default) -> min(20, p). One point is refused for BT and PRIOR_GROUPS, because a variable without a proportional column is then never selected.
        """
    @hc_grid_length.setter
    def hc_grid_length(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def hc_linkage(self) -> ctrexselector._core.ml_methods.clustering.LinkageMethod:
        """
        BT/PRIOR_GROUPS clustering linkage: SINGLE (default), COMPLETE, AVERAGE or WPGMA. WARD is refused.
        """
    @hc_linkage.setter
    def hc_linkage(self, arg0: ctrexselector._core.ml_methods.clustering.LinkageMethod) -> None:
        ...
    @property
    def prior_groups(self) -> list[list[int]]:
        """
        Prior group labels (L levels x p, non-negative). Non-empty forces PRIOR_GROUPS. Hard merge constraints for the within-group sub-clustering, not deflation neighborhoods. Without a group of two columns nothing is selected, and select() warns. Reading the field returns a copy, so a change needs an assignment.
        """
    @prior_groups.setter
    def prior_groups(self, arg0: collections.abc.Sequence[collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]]) -> None:
        ...
    @property
    def rho_thresh_da(self) -> float:
        """
        Correlation threshold that sets the window of AR1, in [0, 1) (default 0.02). The other methods do not read it and refuse a value outside [0, 1].
        """
    @rho_thresh_da.setter
    def rho_thresh_da(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class CTRexDAResult(CTRexResult):
    """
    Result of the dependency-aware selection: the fields of CTRexResult and the dependency-aware ones. mean_FDP_hat and sd_FDP_hat belong to the deflated estimate of the selected cell.
    """
    @property
    def FDP_hat_array_bt(self) -> list[typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]]:
        """
        Per-rho estimated FDP arrays (BT, NN and PRIOR_GROUPS).
        """
    @property
    def Phi_array_bt(self) -> list[typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]]:
        """
        Per-rho relative-occurrence arrays (BT, NN and PRIOR_GROUPS).
        """
    @property
    def R_array_bt(self) -> list[typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]]:
        """
        Per-rho selection-count arrays (BT, NN and PRIOR_GROUPS).
        """
    @property
    def corr_coef_used(self) -> float:
        """
        Correlation coefficient of AR1, as supplied or estimated. 0 for the other methods.
        """
    @property
    def da_method_used(self) -> DAMethod:
        """
        Dependency-aware method of the run.
        """
    @property
    def rho_grid(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Grid of correlation thresholds, ascending (empty for AR1).
        """
    @property
    def rho_thresh(self) -> float:
        """
        Correlation threshold of the selected cell of the grid (BT, NN and PRIOR_GROUPS). NO_RHO_THRESH (-2) for AR1, when no cell meets the target, and before a run.
        """
class CTRexDASelector(CTRexSelector):
    """
    Dependency-aware Complex T-Rex selector: deflates each variable's selection frequency by a penalty derived from its correlated neighbors. NN can exceed a small target on groups of columns at a correlation of about 0.8 with one active variable per group and weak signals, with CT-LARS as well as with CT-OMP (mean FDP 0.18 and 0.21 at a target of 0.1 in complex data, n = 60, p = 150, 100 data sets each).
    """
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]"], tFDR: typing.SupportsFloat | typing.SupportsIndex, da_control: CTRexDAControl = ...) -> None:
        """
        Construct the selector on X (n x p) and y (n) at the target FDR level tFDR in [0, 1]. The control is copied.
        """
    def get_FDP_hat_array_bt(self) -> list[typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]]:
        """
        FDP estimates of BT, NN and PRIOR_GROUPS, one matrix per threshold.
        """
    def get_Phi_array_bt(self) -> list[typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]]:
        """
        Deflated relative occurrences of BT, NN and PRIOR_GROUPS, one matrix per threshold.
        """
    def get_R_array_bt(self) -> list[typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]]:
        """
        Numbers of selected variables of BT, NN and PRIOR_GROUPS, one matrix per threshold.
        """
    def get_corr_coef_used(self) -> float:
        """
        Correlation coefficient of AR1 (0 for the other methods).
        """
    def get_da_method_used(self) -> DAMethod:
        """
        Dependency-aware method of the run.
        """
    def get_result(self) -> CTRexDAResult:
        """
        The result of the run, as select() returned it and widened by the dependency-aware fields. Before select() it holds the defaults.
        """
    def get_rho_grid(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Grid of correlation thresholds (empty for AR1).
        """
    def get_rho_thresh(self) -> float:
        """
        Correlation threshold of the selected cell, or NO_RHO_THRESH without one.
        """
AR1: DAMethod
"""
Windowed deflation over ordered predictors (AR(1) model).
"""

AUTO: GVSLambda2Method
"""
No rule: the fixed CTRexGVSSelector.default_lambda2 on both tracks (default).
"""

AUTO_ESTIMATE_CORRELATION: float = -2.0
BT: DAMethod
"""
Binary-tree dendrogram cut over a rho grid (default).
"""

CTENET: CTSolverType
"""
CT-ENET, a heuristic in the style of the elastic net: a ridge-modified CT-LARS path (default of T-Rex+GVS).
"""

CTENET_AUG: CTSolverType
"""
The cross-check of CTENET: CT-LARS on the row-augmented system.
"""

CTIENET: CTSolverType
"""
CT-IENET, a heuristic in the style of the informed elastic net: a CT-LARS path with the group penalty (T-Rex+GVS only).
"""

CTIENET_AUG: CTSolverType
"""
The cross-check of CTIENET: CT-LARS on the group-augmented system (T-Rex+GVS only).
"""

CTLARS: CTSolverType
"""
Complex terminating LARS (default of the plain selector and of T-Rex+DA).
"""

CTOMP: CTSolverType
"""
Complex terminating orthogonal matching pursuit, a step-wise solver.
"""

CV_1SE_CCD: GVSLambda2Method
"""
One-standard-error value of a ridge regression of the response on X (made for the EN track). The response is divided by its root mean square first, so the rule does not depend on the units of y.
"""

CV_1SE_IEN_CCD: GVSLambda2Method
"""
One-standard-error value of the informed elastic net (IEN only).
"""

CV_MIN_IEN_CCD: GVSLambda2Method
"""
Value of the smallest error of the informed elastic net (IEN only).
"""

EN: GVSType
"""
Complex Elastic Net, ridge penalty in CTENET (default) or in its cross-check CTENET_AUG.
"""

HCONCAT: LLoopStrategy
"""
Horizontally expand the dummy matrices (reuses earlier draws).
"""

IEN: GVSType
"""
Complex Informed Elastic Net, group penalty in CTIENET (default) or in its cross-check CTIENET_AUG.
"""

L2: ScalingMode
"""
Divide each column by its L2 norm (default).
"""

NN: DAMethod
"""
Nearest-neighbor correlation threshold sweep.
"""

NONE: ScalingMode
"""
Leave the scale of the columns to the caller. With center they are still centered. The plain selector and T-Rex+DA give their dummies the norm 1, so the columns of X should have the norm 1 as well. The cluster dummies of T-Rex+GVS follow the norms of the columns of X. A lambda2 is not converted, so it fits columns of norm 1. A warning is given when a norm lies outside [0.25, 4].
"""

NO_RHO_THRESH: float = -2.0
PRIOR_GROUPS: DAMethod
"""
Constrained sub-clustering within user-supplied groups.
"""

SKIPL: LLoopStrategy
"""
Skip the L-loop: fixed dummies = max_dummy_multiplier * p. With a multiplier of 10 or more, a path solver and no stagnation stop it can exceed the target FDR, and the selector warns.
"""

STANDARD: LLoopStrategy
"""
Fresh dummies at each L iteration (default).
"""

ZSCORE: ScalingMode
"""
Divide each column by its L2 norm over sqrt(n - 1), so its squared norm is n - 1. This is the sample SD of a centered column.
"""

