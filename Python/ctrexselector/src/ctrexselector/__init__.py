"""CTRexSelector: the complex-valued T-Rex selector.

FDR-controlled variable selection for high-dimensional complex-valued linear
regression, wrapping the CTRexSelector C++ core.
"""

from __future__ import annotations

import os

# NumPy can bring a second OpenMP runtime into the process. The LLVM runtime stops
# a process with two copies unless this variable allows them, so it is set before
# the extension is imported. A value that the user set stays as it is.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from importlib.metadata import PackageNotFoundError, version as _pkg_version

try:
    __version__ = _pkg_version("ctrexselector")
except PackageNotFoundError:  # Running from a source tree without install
    __version__ = "0+unknown"

from . import metrics
from . import ml_methods
from . import ctsolvers
from . import utils

from . import ctrex_selector_methods
from .ctrex_selector_methods.ad import (
    AUTO_ESTIMATE_CORRELATION,
    NO_RHO_THRESH,
    CTRexControl,
    CTRexDAControl,
    CTRexDAResult,
    CTRexDASelector,
    CTRexGVSControl,
    CTRexGVSResult,
    CTRexGVSSelector,
    CTRexResult,
    CTRexSelector,
    CTSolverParams,
    CTSolverType,
    DAMethod,
    DummyDistribution,
    GVSLambda2Method,
    GVSType,
    Lambda2CVDiagnostics,
    LLoopStrategy,
    ScalingMode,
)

__all__ = [
    "AUTO_ESTIMATE_CORRELATION",
    "NO_RHO_THRESH",
    "CTRexControl",
    "CTRexDAControl",
    "CTRexDAResult",
    "CTRexDASelector",
    "CTRexGVSControl",
    "CTRexGVSResult",
    "CTRexGVSSelector",
    "CTRexResult",
    "CTRexSelector",
    "CTSolverParams",
    "CTSolverType",
    "DAMethod",
    "DummyDistribution",
    "GVSLambda2Method",
    "GVSType",
    "Lambda2CVDiagnostics",
    "LLoopStrategy",
    "ScalingMode",
    # Submodules
    "metrics",
    "ml_methods",
    "ctsolvers",
    "ctrex_selector_methods",
    "utils",
]
