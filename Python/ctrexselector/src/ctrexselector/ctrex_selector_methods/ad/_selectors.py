"""The selector classes of the package, around the classes of the compiled extension.

They convert their arrays, hold them, and read every value from the compiled
selector. The compiled classes take X as a writable complex128 array in Fortran
order alone and stay in ``ctrexselector._core``.
"""

from __future__ import annotations

import numpy as np

from ..._core.ctrex_selector_methods.ad import (
    CTRexControl,
    CTRexDAControl,
    CTRexDAResult,
    CTRexDASelector as PyCTRexDASelector,
    CTRexGVSControl,
    CTRexGVSResult,
    CTRexGVSSelector as PyCTRexGVSSelector,
    CTRexResult,
    CTRexSelector as PyCTRexSelector,
    DAMethod,
    GVSType,
    Lambda2CVDiagnostics,
)


def _holds_a_bool(a) -> bool:
    """Whether a list or a tuple holds a bool or a boolean array at any depth, or
    holds itself: NumPy makes no array of numbers of such a list. A list is opened
    once and no call is nested, so a list of any depth ends as well."""
    path, on_path, without = [], set(), set()
    entry = a
    while True:
        if isinstance(entry, (bool, np.bool_)):
            return True
        if isinstance(entry, np.ndarray):
            if entry.dtype.kind == "b":
                return True
        elif isinstance(entry, (list, tuple)) and id(entry) not in without:
            if id(entry) in on_path:
                return True
            on_path.add(id(entry))
            path.append((entry, iter(entry)))
        while path:
            try:
                entry = next(path[-1][1])
                break
            except StopIteration:
                finished, _ = path.pop()
                on_path.discard(id(finished))
                without.add(id(finished))
        else:
            return False


def _as_complex_fortran(a: np.ndarray, name: str) -> np.ndarray:
    """The array itself when it is a writable F-contiguous complex128 array, else a
    converted copy. Real-valued data and integers get zero imaginary parts. A
    single number, a boolean mask, an array of texts or objects and a list that
    holds a bool are no array of numbers and raise ``TypeError``."""
    rule = f"{name} must be an array of numbers: integers, reals or complex numbers."
    if isinstance(a, (bool, np.bool_)) or np.isscalar(a):
        raise TypeError(f"{rule} Got: a single value of the type {type(a).__name__}.")
    # NumPy converts a list of numbers and bools to reals, so the bools of a list are looked for before
    if not isinstance(a, np.ndarray) and _holds_a_bool(a):
        raise TypeError(f"{rule} Got: a {type(a).__name__} that holds a bool, a boolean array or itself.")
    numbers = np.asarray(a)
    if numbers.dtype.kind not in "iufc":
        raise TypeError(f"{rule} Got: the type {numbers.dtype}.")
    # The type and the order in one conversion. "A" asks for aligned data, "E" for no subclass of ndarray.
    return np.require(numbers, dtype=np.complex128, requirements=["F", "W", "A", "E"])


def _as_design(X: np.ndarray) -> np.ndarray:
    """X by the rule of ``_as_complex_fortran()``. A one-dimensional array is one
    column, and any other array that is no matrix raises ``ValueError``."""
    X = _as_complex_fortran(X, "X")
    if X.ndim not in (1, 2):
        raise ValueError(f"X must be a matrix. Got: an array with {X.ndim} dimensions.")
    return X


class CTRexSelector:
    """Complex T-Rex selector: FDR-controlled variable selection.

    Parameters
    ----------
    X : ndarray, shape (n, p), complex or real
        Design matrix, accessed zero-copy when already complex128,
        F-contiguous, and writable. An array of another type or memory order,
        real-valued data included, is converted into a copy, stored as
        ``self.X``. The operating array is normalized IN PLACE
        at construction and restored to its original values up to rounding at
        the end of ``select()``, by ``restore()``, or when the selector is
        garbage-collected. At most one live selector may hold a given array;
        a second raises ``RuntimeError``.
    y : ndarray, shape (n,), complex or real
        Response vector. The selector works on a copy.
    tFDR : float
        Target FDR level in [0, 1], without a default.
    ctrex_control : CTRexControl, optional
        The control: the algorithmic settings, the ``seed`` and the output
        ``verbose``. The defaults apply when it is omitted. A derived control
        belongs to its own selector and raises ``TypeError``.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, tFDR: float,
                 ctrex_control: CTRexControl | None = None):
        self.X = _as_design(X)
        self.y = _as_complex_fortran(y, "y")
        if ctrex_control is None:
            ctrex_control = CTRexControl()
        self._selector = PyCTRexSelector(self.X, self.y, tFDR, ctrex_control)

    def select(self) -> CTRexResult:
        """Run the selection (releases the GIL for C++ OpenMP parallelism).

        A selector runs once: a second call raises ``RuntimeError``, and so
        does a call after ``restore()``. No other thread may use the selector
        during the run.
        """
        return self._selector.select()

    def can_select(self) -> bool:
        """Whether ``select()`` can still run: True before a run, False after
        ``select()`` and after ``restore()``."""
        return self._selector.can_select()

    def get_result(self) -> CTRexResult:
        """The result of the run, as ``select()`` returned it. Before
        ``select()`` the matrices are empty and ``T_stop``, ``T_star`` and
        ``v_thresh`` are 0."""
        return self._selector.get_result()

    def restore(self) -> None:
        """Give X back before ``select()``: undo the in-place normalization
        and release the buffer claim. Idempotent, and a no-op after
        ``select()``. A restored selector cannot run."""
        self._selector.restore()

    # -- the settings --------------------------------------------------------

    @property
    def tFDR(self) -> float:
        """Target FDR level."""
        return self._selector.get_tFDR()

    @property
    def K(self) -> int:
        """Number of random experiments."""
        return self._selector.get_K()

    @property
    def max_dummy_multiplier(self) -> int:
        """Maximum dummy multiplier."""
        return self._selector.get_max_dummy_multiplier()

    @property
    def use_max_T_stop(self) -> bool:
        """Whether T_stop is capped at min(num_dummies, ceil(n / 2))."""
        return self._selector.get_use_max_T_stop()

    @property
    def tloop_stagnation_stop(self) -> bool:
        """The resolved stagnation-stop setting (AUTO already replaced by the
        default of the solver family)."""
        return self._selector.get_tloop_stagnation_stop()

    # -- the normalization of the constructor --------------------------------

    @property
    def X_means(self) -> np.ndarray:
        """Column means removed from X (p, zero without centering)."""
        return self._selector.get_X_means()

    @property
    def X_scales(self) -> np.ndarray:
        """Column scales divided out of X (p, one under ScalingMode.NONE)."""
        return self._selector.get_X_scales()

    @property
    def y_mean(self) -> complex:
        """Mean removed from y (zero without centering)."""
        return self._selector.get_y_mean()

    # -- the result, field by field (empty or 0 before select()) -------------

    @property
    def selected_var(self) -> np.ndarray:
        """0/1 selection indicator over the p original variables."""
        return self._selector.get_selected_var()

    @property
    def selected_indices(self) -> list[int]:
        """0-based indices of the selected variables, ascending."""
        return self._selector.get_selected_indices()

    @property
    def num_selected(self) -> int:
        """Number of selected variables."""
        return self._selector.get_num_selected()

    @property
    def num_dummies(self) -> int:
        """Calibrated number of dummies."""
        return self._selector.get_num_dummies()

    @property
    def dummy_multiplier_L(self) -> int:
        """Calibrated dummy multiplier L (num_dummies / p)."""
        return self._selector.get_dummy_multiplier_L()

    @property
    def T_stop(self) -> int:
        """Final T_stop of the T-loop; the selection is taken at T_star."""
        return self._selector.get_T_stop()

    @property
    def T_star(self) -> int:
        """Stopping time of the selection, 0 when no (T, V) cell is
        feasible."""
        return self._selector.get_T_star()

    @property
    def v_thresh(self) -> float:
        """Winning voting threshold."""
        return self._selector.get_v_thresh()

    @property
    def voting_grid(self) -> np.ndarray:
        """Voting grid."""
        return self._selector.get_voting_grid()

    @property
    def FDP_hat_mat(self) -> np.ndarray:
        """Estimated FDP per (T, V) cell."""
        return self._selector.get_FDP_hat_mat()

    @property
    def Phi_mat(self) -> np.ndarray:
        """Relative occurrences per T."""
        return self._selector.get_Phi_mat()

    @property
    def Phi_prime(self) -> np.ndarray:
        """Deflated occurrences at the final T."""
        return self._selector.get_Phi_prime()

    @property
    def R_mat(self) -> np.ndarray:
        """Number of selected variables per (T, V) cell."""
        return self._selector.get_R_mat()

    @property
    def mean_FDP_hat(self) -> float:
        """Mean of the jackknife pseudo-values of the FDP estimate of the
        selection. It only shows the bias of the estimate and is no better
        one."""
        return self._selector.get_mean_FDP_hat()

    @property
    def sd_FDP_hat(self) -> float:
        """Standard error of the FDP estimate of the selection, from the
        jackknife over the K random experiments."""
        return self._selector.get_sd_FDP_hat()


class CTRexGVSSelector(CTRexSelector):
    """Complex T-Rex selector with grouped variable selection (EN/IEN).

    Parameters
    ----------
    X, y, tFDR
        As for ``CTRexSelector``.
    gvs_control : CTRexGVSControl, optional
        The control: the fields of ``CTRexControl`` and the GVS ones, on one
        level. A fresh control names the solver ``CTSolverType.CTENET``.
    """

    default_lambda2: float = PyCTRexGVSSelector.default_lambda2
    """lambda2 of both tracks where the control gives no value and no rule, for
    columns of norm 1."""

    def __init__(self, X: np.ndarray, y: np.ndarray, tFDR: float,
                 gvs_control: CTRexGVSControl | None = None):
        self.X = _as_design(X)
        self.y = _as_complex_fortran(y, "y")
        if gvs_control is None:
            gvs_control = CTRexGVSControl()
        self._selector: PyCTRexGVSSelector = PyCTRexGVSSelector(
            self.X, self.y, tFDR, gvs_control)

    def select(self) -> CTRexGVSResult:
        """Run the selection; returns the result widened by the GVS fields.
        No other thread may use the selector during the run."""
        self._selector.select()
        return self._selector.get_result()

    def get_result(self) -> CTRexGVSResult:
        """The result of the run, as ``select()`` returned it. Before
        ``select()`` it holds the defaults."""
        return self._selector.get_result()

    @property
    def gvs_type(self) -> GVSType:
        """Penalty of the grouped selection that was applied."""
        return self._selector.get_gvs_type()

    @property
    def lambda2_used(self) -> float:
        """lambda2 of the run, for columns of norm 1 in every scaling mode (-1
        before a run)."""
        return self._selector.get_lambda2_used()

    @property
    def num_groups(self) -> int:
        """Number of groups M."""
        return self._selector.get_num_groups()

    @property
    def hc_linkage_used(self) -> str:
        """Origin of the groups: ``"prior"`` or the name of the linkage."""
        return self._selector.get_hc_linkage_used()

    @property
    def assigned_groups(self) -> np.ndarray:
        """0-based group id per variable."""
        return self._selector.get_assigned_groups()

    @property
    def group_labels(self) -> list[str]:
        """Names of the groups, as supplied."""
        return self._selector.get_group_labels()

    @property
    def lambda2_cv_diagnostics(self) -> Lambda2CVDiagnostics:
        """Health record of the lambda2 CV tuner run.

        ``ran`` is False when no rule ran: lambda2 was supplied or is the
        fixed default. Every rule fills ``ran``, ``seconds``, ``grid_index``,
        ``grid_size`` and ``at_grid_edge``, and the CV_*_IEN_CCD rules alone
        fill the other fields. A pick from the edge of the search is used as
        it is, and ``select()`` warns.
        """
        return self._selector.get_lambda2_cv_diagnostics()


class CTRexDASelector(CTRexSelector):
    """Dependency-aware Complex T-Rex selector (AR1/BT/NN/PRIOR_GROUPS).

    Parameters
    ----------
    X, y, tFDR
        As for ``CTRexSelector``.
    da_control : CTRexDAControl, optional
        The control: the fields of ``CTRexControl`` and the dependency-aware
        ones, on one level. A fresh control sets
        ``solver_params.exch_tie_alpha`` to 0.25, and replacing
        ``solver_params`` as a whole switches this tie band off again.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, tFDR: float,
                 da_control: CTRexDAControl | None = None):
        self.X = _as_design(X)
        self.y = _as_complex_fortran(y, "y")
        if da_control is None:
            da_control = CTRexDAControl()
        self._selector: PyCTRexDASelector = PyCTRexDASelector(
            self.X, self.y, tFDR, da_control)

    def select(self) -> CTRexDAResult:
        """Run the selection; returns the result widened by the
        dependency-aware fields. No other thread may use the selector during
        the run."""
        self._selector.select()
        return self._selector.get_result()

    def get_result(self) -> CTRexDAResult:
        """The result of the run, as ``select()`` returned it. Before
        ``select()`` it holds the defaults."""
        return self._selector.get_result()

    @property
    def da_method_used(self) -> DAMethod:
        """Dependency-aware method of the run."""
        return self._selector.get_da_method_used()

    @property
    def corr_coef_used(self) -> float:
        """Correlation coefficient of AR1 (0 for the other methods)."""
        return self._selector.get_corr_coef_used()

    @property
    def rho_grid(self) -> np.ndarray:
        """Grid of correlation thresholds (empty for AR1)."""
        return self._selector.get_rho_grid()

    @property
    def rho_thresh(self) -> float:
        """Correlation threshold of the selected cell, or ``NO_RHO_THRESH``
        without one."""
        return self._selector.get_rho_thresh()

    @property
    def FDP_hat_array_bt(self) -> list[np.ndarray]:
        """FDP estimates of BT, NN and PRIOR_GROUPS, one matrix per
        threshold."""
        return self._selector.get_FDP_hat_array_bt()

    @property
    def Phi_array_bt(self) -> list[np.ndarray]:
        """Deflated relative occurrences of BT, NN and PRIOR_GROUPS, one
        matrix per threshold."""
        return self._selector.get_Phi_array_bt()

    @property
    def R_array_bt(self) -> list[np.ndarray]:
        """Numbers of selected variables of BT, NN and PRIOR_GROUPS, one
        matrix per threshold."""
        return self._selector.get_R_array_bt()
