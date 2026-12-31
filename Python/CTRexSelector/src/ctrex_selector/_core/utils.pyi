"""
Utility classes and functions
"""
from __future__ import annotations
import ctrex_selector._core.ctrex_selector_methods
import numpy
import numpy.typing
import typing
__all__: list[str] = ['SyntheticCCGConfig', 'SyntheticCCGData', 'circularity_quotients', 'generate_ccg_data', 'generate_dummies', 'generate_matched_dummies', 'get_max_threads', 'get_num_threads', 'mix_seed', 'mix_seed64', 'set_num_threads']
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
    def beta_value(self, arg0: complex | typing.SupportsComplex | typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def noise_power(self) -> float | None:
        """
        Noise power E[|z|^2], finite and >= 0, or None (default). With a value it sets the noise, and snr_linear is not read. A model without a signal has no SNR and needs a value.
        """
    @noise_power.setter
    def noise_power(self, arg0: typing.SupportsFloat | typing.SupportsIndex | None) -> None:
        ...
    @property
    def sd_xi(self) -> float:
        """
        SD of the imaginary predictor component, finite and >= 0.
        """
    @sd_xi.setter
    def sd_xi(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def sd_xr(self) -> float:
        """
        SD of the real predictor component, finite and >= 0.
        """
    @sd_xr.setter
    def sd_xr(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def snr_linear(self) -> float:
        """
        Target linear SNR, which sets the noise when noise_power is None.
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
        Noise power of the model, the variance E[|z|^2] with which the noise is drawn.
        """
    @property
    def snr_linear(self) -> float:
        """
        Linear SNR of the model, the power of y_true over noise_power. The noise as drawn has another power, so the SNR of the sample differs from it.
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
def circularity_quotients(X: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], n_threads: typing.SupportsInt | typing.SupportsIndex | None = None) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]"]:
    """
    Circularity quotient of each column of X, sum c^2 / sum |c|^2 with c the column minus its mean: 1 for a real column, -1 for a purely imaginary one, near 0 for a proper one, of modulus at most 1. 0 for a zero column and for a constant one. generate_matched_dummies() takes them. n_threads: None = the budget of the library.
    """
def generate_ccg_data(n: typing.SupportsInt | typing.SupportsIndex, p: typing.SupportsInt | typing.SupportsIndex, seed: typing.SupportsInt | typing.SupportsIndex, config: SyntheticCCGConfig = ...) -> SyntheticCCGData:
    """
    Generate a synthetic complex-valued sparse regression problem: a complex Gaussian X, equal coefficients on a random support and proper complex Gaussian noise.
    """
def generate_dummies(n: typing.SupportsInt | typing.SupportsIndex, p: typing.SupportsInt | typing.SupportsIndex, base_seed: typing.SupportsInt | typing.SupportsIndex, dist: ctrex_selector._core.ctrex_selector_methods.DummyDistribution = ..., col_offset: typing.SupportsInt | typing.SupportsIndex = 0, n_threads: typing.SupportsInt | typing.SupportsIndex | None = None) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]"]:
    """
    Generate an (n x p) complex dummy matrix with per-column hashed 64-bit seeding. dist is COMPLEX_GAUSSIAN (the default here). MATCHED is refused, because it needs the quotients (generate_matched_dummies()). col_offset places the block at a global column index within the seed's domain (prefix-stable incremental growth). n_threads: None = the budget of the library. The draws do not depend on it.
    """
def generate_matched_dummies(n: typing.SupportsInt | typing.SupportsIndex, p: typing.SupportsInt | typing.SupportsIndex, base_seed: typing.SupportsInt | typing.SupportsIndex, quotients: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], col_offset: typing.SupportsInt | typing.SupportsIndex = 0, n_threads: typing.SupportsInt | typing.SupportsIndex | None = None) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]"]:
    """
    Generate an (n x p) matrix of dummies that hold given circularity quotients: column j takes quotients[(col_offset + j) % len(quotients)], of modulus at most 1. Minus its mean the column has norm 1 and sum c^2 / sum |c|^2 is the quotient.
    """
def get_max_threads() -> int:
    """
    Number of threads that the OpenMP runtime can run here (1 without OpenMP). An upper bound for a budget, not the budget.
    """
def get_num_threads() -> int:
    """
    Default thread budget of the library, 1 at the start.
    """
def mix_seed(base: typing.SupportsInt | typing.SupportsIndex, index: typing.SupportsInt | typing.SupportsIndex) -> int:
    """
    Deterministic per-index seed derivation (MurmurHash3 finalizer, 32-bit).
    """
def mix_seed64(base: typing.SupportsInt | typing.SupportsIndex, index: typing.SupportsInt | typing.SupportsIndex) -> int:
    """
    Deterministic per-index seed derivation (splitmix64 finalizer, 64-bit; injective in the index for a fixed base).
    """
def set_num_threads(n_threads: typing.SupportsInt | typing.SupportsIndex) -> int:
    """
    Set the default thread budget of the library, at least 1, and return the former one. The thread count of the process stays as it is.
    """
