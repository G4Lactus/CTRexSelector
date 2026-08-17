"""CTRexSelectorNeo: the complex-valued T-Rex selector.

FDR-controlled variable selection for high-dimensional complex-valued linear
regression, wrapping the CTRexSelector C++ core.
"""

from __future__ import annotations

import os

# Guard against duplicate OpenMP runtimes on macOS (numpy's and ours); must be
# set before the compiled extension is imported.
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from importlib.metadata import PackageNotFoundError, version as _pkg_version

import numpy as np

try:
    __version__ = _pkg_version("CTRexSelectorNeo")
except PackageNotFoundError:  # Running from a source tree without install
    __version__ = "0+unknown"

from . import ml_methods
from . import ctsolvers
from . import utils

# Compiled classes (aliased; the pure-Python facades below shadow the names)
from .ctrex_selector_methods import (
    BTSelectionMode,
    CTRexControlParameter,
    CTRexDAControlParameter,
    CTRexDASelector as PyCTRexDASelector,
    CTRexGVSControlParameter,
    CTRexGVSSelector as PyCTRexGVSSelector,
    CTRexSelector as PyCTRexSelector,
    DAMethod,
    DASelectionResult,
    DummyDistribution,
    ENSolverType,
    GVSInfo,
    GVSType,
    IENSolverType,
    Lambda2CVDiagnostics,
    LambdaSelectionMethod,
    LLoopStrategy,
    ScalingMode,
    SelectionResult,
    SolverHyperparameters,
    SolverTypeForCTRex,
)


def _as_complex_fortran(a: np.ndarray) -> np.ndarray:
    """Coerce to a writable F-contiguous complex128 array (Eigen column-major)."""
    return np.require(
        np.asarray(a, dtype=np.complex128), requirements=["F", "W", "O"]
    )


class CTRexSelector:
    """Complex T-Rex selector: FDR-controlled variable selection.

    Parameters
    ----------
    X : ndarray, shape (n, p), complex
        Design matrix, accessed zero-copy when already complex128,
        F-contiguous, and writable (otherwise a converted copy is made and
        stored as ``self.X``). The operating array is normalized IN PLACE
        during ``select()`` and restored to its original values afterwards
        (or when the selector is garbage-collected). At most one live
        selector may hold a given array; a second raises ``RuntimeError``.
    y : ndarray, shape (n,), complex
        Response vector.
    tFDR : float
        Target FDR level in (0, 1].
    ctrl : CTRexControlParameter, optional
        Algorithmic control (K, dummy strategy, distribution, ...).
    seed : int
        Seed for the dummy generation (< 0: random).
    verbose : bool
        Progress output.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, tFDR: float = 0.1,
                 ctrl: CTRexControlParameter | None = None,
                 seed: int = -1, verbose: bool = True):
        self.X = _as_complex_fortran(X)
        self.y = _as_complex_fortran(y)
        if ctrl is None:
            ctrl = CTRexControlParameter()
        self._selector = PyCTRexSelector(self.X, self.y, tFDR, ctrl, seed,
                                         verbose)
        self._result: SelectionResult | None = None

    def select(self) -> SelectionResult:
        """Run the selection (releases the GIL for C++ OpenMP parallelism)."""
        self._result = self._selector.select()
        return self._result

    # -- convenience accessors over the last select() result -----------------

    @property
    def result(self) -> SelectionResult:
        if self._result is None:
            raise RuntimeError("Call select() first.")
        return self._result

    @property
    def selected_var(self) -> np.ndarray:
        """0/1 selection indicator over the p original variables."""
        return self.result.selected_var

    @property
    def selected_indices(self) -> np.ndarray:
        """0-based indices of the selected variables."""
        return np.flatnonzero(self.result.selected_var)

    @property
    def num_selected(self) -> int:
        return int(np.count_nonzero(self.result.selected_var))

    @property
    def v_thresh(self) -> float:
        return self.result.v_thresh

    @property
    def T_stop(self) -> int:
        return int(self.result.T_stop)

    @property
    def num_dummies(self) -> int:
        return int(self.result.num_dummies)

    @property
    def L(self) -> int:
        """Calibrated dummy factor L (num_dummies / p)."""
        return int(self.result.dummy_factor_L)

    @property
    def voting_grid(self) -> np.ndarray:
        return self.result.voting_grid

    @property
    def fdp_hat_mat(self) -> np.ndarray:
        return self.result.fdp_hat_mat

    @property
    def phi_mat(self) -> np.ndarray:
        return self.result.phi_mat

    @property
    def phi_prime(self) -> np.ndarray:
        return self.result.phi_prime

    @property
    def r_mat(self) -> np.ndarray:
        return self.result.r_mat


class CTRexGVSSelector(CTRexSelector):
    """Complex T-Rex selector with grouped variable selection (cEN/cIEN)."""

    def __init__(self, X: np.ndarray, y: np.ndarray, tFDR: float = 0.1,
                 gvs_control: CTRexGVSControlParameter | None = None,
                 ctrex_control: CTRexControlParameter | None = None,
                 seed: int = -1, verbose: bool = True):
        self.X = _as_complex_fortran(X)
        self.y = _as_complex_fortran(y)
        if gvs_control is None:
            gvs_control = CTRexGVSControlParameter()
        if ctrex_control is None:
            ctrex_control = CTRexControlParameter()
        self._selector: PyCTRexGVSSelector = PyCTRexGVSSelector(
            self.X, self.y, tFDR, gvs_control, ctrex_control, seed, verbose)
        self._result: SelectionResult | None = None

    @property
    def gvs_info(self) -> GVSInfo:
        """GVS diagnostics (lambda_2 used, clusters); valid after select()."""
        return self._selector.getGVSInfo()

    @property
    def lambda2_cv_diagnostics(self) -> Lambda2CVDiagnostics:
        """Health record of the lambda_2 CV tuner run; valid after select().

        ``ran`` is False when lambda_2 was user-supplied; the structural
        fields (n_profile_at_edge, support_cap, low_dimensional) are filled
        by the IenetCCD_* oracles only.
        """
        return self._selector.getLambda2CVDiagnostics()


class CTRexDASelector(CTRexSelector):
    """Dependency-aware Complex T-Rex selector (AR1/EQUI/BT/NN/PRIOR_GROUPS)."""

    def __init__(self, X: np.ndarray, y: np.ndarray, tFDR: float = 0.1,
                 da_control: CTRexDAControlParameter | None = None,
                 ctrex_control: CTRexControlParameter | None = None,
                 seed: int = -1, verbose: bool = True):
        self.X = _as_complex_fortran(X)
        self.y = _as_complex_fortran(y)
        if da_control is None:
            da_control = CTRexDAControlParameter()
        if ctrex_control is None:
            ctrex_control = CTRexControlParameter()
        self._selector: PyCTRexDASelector = PyCTRexDASelector(
            self.X, self.y, tFDR, da_control, ctrex_control, seed, verbose)
        self._result: SelectionResult | None = None

    def select(self) -> DASelectionResult:
        """Run the selection; returns the dependency-aware result."""
        self._selector.select()
        self._result = self._selector.getDAResult()
        return self._result


__all__ = [
    "BTSelectionMode",
    "CTRexControlParameter",
    "CTRexDAControlParameter",
    "CTRexDASelector",
    "CTRexGVSControlParameter",
    "CTRexGVSSelector",
    "CTRexSelector",
    "DAMethod",
    "DASelectionResult",
    "DummyDistribution",
    "ENSolverType",
    "GVSInfo",
    "GVSType",
    "IENSolverType",
    "Lambda2CVDiagnostics",
    "LambdaSelectionMethod",
    "LLoopStrategy",
    "ScalingMode",
    "SelectionResult",
    "SolverHyperparameters",
    "SolverTypeForCTRex",
    # Submodules
    "ml_methods",
    "ctsolvers",
    "utils",
]
