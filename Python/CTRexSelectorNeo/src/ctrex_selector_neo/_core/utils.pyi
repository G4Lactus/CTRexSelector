"""
Utility classes and functions
"""
from __future__ import annotations
import collections.abc
import ctrex_selector_neo._core.ctrex_selector_methods
import numpy
import numpy.typing
import typing
__all__: list[str] = ['SyntheticCCGConfig', 'SyntheticCCGData', 'compute_fdp', 'compute_fdp_dense', 'compute_tpp', 'compute_tpp_dense', 'generate_ccg_data', 'generate_dummies', 'get_max_threads', 'mix_seed', 'mix_seed64', 'set_num_threads']
class SyntheticCCGConfig:
    """
    Configuration of the synthetic WCCCG regression generator.
    """
    def __init__(self) -> None:
        ...
    @property
    def beta_cardinality(self) -> int:
        """
        Number of active (non-zero) coefficients.
        """
    @beta_cardinality.setter
    def beta_cardinality(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def beta_value(self) -> complex:
        """
        Complex value assigned to active coefficients.
        """
    @beta_value.setter
    def beta_value(self, arg0: typing.SupportsComplex | typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def noise_power(self) -> float:
        """
        Explicit noise power (used when set_snr is False).
        """
    @noise_power.setter
    def noise_power(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def sd_xi(self) -> float:
        """
        SD of the imaginary predictor component.
        """
    @sd_xi.setter
    def sd_xi(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def sd_xr(self) -> float:
        """
        SD of the real predictor component.
        """
    @sd_xr.setter
    def sd_xr(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def set_snr(self) -> bool:
        """
        Derive noise power from the target SNR.
        """
    @set_snr.setter
    def set_snr(self, arg0: bool) -> None:
        ...
    @property
    def snr_linear(self) -> float:
        """
        Target linear SNR (used when set_snr is True).
        """
    @snr_linear.setter
    def snr_linear(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class SyntheticCCGData:
    """
    Synthetic complex regression problem (X, y, truth).
    """
    @property
    def X(self) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]"]:
        """
        Complex design matrix (n x p).
        """
    @property
    def beta(self) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]"]:
        """
        True complex coefficient vector (p).
        """
    @property
    def noise_power(self) -> float:
        """
        Noise power used.
        """
    @property
    def snr_linear(self) -> float:
        """
        Realized linear SNR.
        """
    @property
    def support(self) -> list[int]:
        """
        0-based indices of the true support.
        """
    @property
    def y(self) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]"]:
        """
        Noisy complex response (n).
        """
    @property
    def y_true(self) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]"]:
        """
        Noise-free response X @ beta (n).
        """
def compute_fdp(selected_indices: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], true_support: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> float:
    """
    False discovery proportion from index sets.
    """
def compute_fdp_dense(beta_hat: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128, "[m, 1]"], beta_true: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128, "[m, 1]"], eps: typing.SupportsFloat | typing.SupportsIndex = 1e-15) -> float:
    """
    FDP from dense complex coefficient vectors (|beta| > eps).
    """
def compute_tpp(selected_indices: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], true_support: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> float:
    """
    True positive proportion from index sets.
    """
def compute_tpp_dense(beta_hat: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128, "[m, 1]"], beta_true: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128, "[m, 1]"], eps: typing.SupportsFloat | typing.SupportsIndex = 1e-15) -> float:
    """
    TPP from dense complex coefficient vectors (|beta| > eps).
    """
def generate_ccg_data(n: typing.SupportsInt | typing.SupportsIndex, p: typing.SupportsInt | typing.SupportsIndex, seed: typing.SupportsInt | typing.SupportsIndex, config: SyntheticCCGConfig = ...) -> SyntheticCCGData:
    """
    Generate a synthetic complex-valued sparse regression problem (port of ctlars::generate_ccg_data).
    """
def generate_dummies(n: typing.SupportsInt | typing.SupportsIndex, p: typing.SupportsInt | typing.SupportsIndex, seed: typing.SupportsInt | typing.SupportsIndex, distribution: ctrex_selector_neo._core.ctrex_selector_methods.DummyDistribution = ..., col_offset: typing.SupportsInt | typing.SupportsIndex = 0) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]"]:
    """
    Generate an (n x p) complex dummy matrix with per-column hashed 64-bit seeding (CN(0,1) or circular-uniform). col_offset places the block at a global column index within the seed's domain (prefix-stable incremental growth).
    """
def get_max_threads() -> int:
    """
    Maximum number of OpenMP threads (1 without OpenMP).
    """
def mix_seed(base: typing.SupportsInt | typing.SupportsIndex, index: typing.SupportsInt | typing.SupportsIndex) -> int:
    """
    Deterministic per-index seed derivation (MurmurHash3 finalizer, 32-bit).
    """
def mix_seed64(base: typing.SupportsInt | typing.SupportsIndex, index: typing.SupportsInt | typing.SupportsIndex) -> int:
    """
    Deterministic per-index seed derivation (splitmix64 finalizer, 64-bit; injective in the index for a fixed base).
    """
def set_num_threads(num_threads: typing.SupportsInt | typing.SupportsIndex) -> None:
    """
    Set the number of OpenMP threads (no-op without OpenMP).
    """
