"""
Complex-valued machine learning methods
"""
from __future__ import annotations
import numpy
import numpy.typing
import typing
from . import clustering
__all__: list[str] = ['DIVIDE_AND_CONQUER', 'ElasticNet', 'ElasticNetCV', 'JACOBI', 'PCA', 'PCAResult', 'Ridge', 'SVD', 'SVDMethod', 'SVDResult', 'center_y', 'clustering', 'complex_corr', 'complex_covariance', 'corr_distance_matrix', 'hermitian_second_moment', 'scale_X']
class Ridge:
    """
    Static solver for complex ridge regression.
    """
    @staticmethod
    def solve(X: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], y: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], lambda_: typing.SupportsFloat | typing.SupportsIndex, n_threads: typing.SupportsInt | typing.SupportsIndex | None = None) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]"]:
        """
        Solve the complex ridge problem (X^H X + lambda I) beta = X^H y (primal/dual dispatch on the problem shape).
        """
class ElasticNet:
    """
    Complex pathwise coordinate-descent elastic net (glmnet-style; phase-preserving magnitude soft-threshold).
    """
    def __init__(self, n_threads: typing.SupportsInt | typing.SupportsIndex | None = None) -> None:
        ...
    @typing.overload
    def fit(self, X: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], y: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], lambda_grid: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], alpha: typing.SupportsFloat | typing.SupportsIndex = 1.0, standardize: bool = True, intercept: bool = True, max_iter: typing.SupportsInt | typing.SupportsIndex = 100000, tol: typing.SupportsFloat | typing.SupportsIndex = 1e-07) -> ElasticNet:
        """
        Fit the path at a caller-supplied lambda grid. max_iter is at least 1, and tol is positive and finite.
        """
    @typing.overload
    def fit(self, X: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], y: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], alpha: typing.SupportsFloat | typing.SupportsIndex = 1.0, n_lambda: typing.SupportsInt | typing.SupportsIndex = 100, lambda_min_ratio: typing.SupportsFloat | typing.SupportsIndex = -1.0, standardize: bool = True, intercept: bool = True, max_iter: typing.SupportsInt | typing.SupportsIndex = 100000, tol: typing.SupportsFloat | typing.SupportsIndex = 1e-07) -> ElasticNet:
        """
        Fit the path over an auto-generated glmnet-style lambda grid. n_lambda is at least 2, and lambda_min_ratio lies in (0, 1) or is negative for the automatic one. max_iter is at least 1, and tol is positive and finite.
        """
    def fit_grid(self, X: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], y: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], lambda_grid: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], alpha: typing.SupportsFloat | typing.SupportsIndex = 1.0, standardize: bool = True, intercept: bool = True, max_iter: typing.SupportsInt | typing.SupportsIndex = 100000, tol: typing.SupportsFloat | typing.SupportsIndex = 1e-07) -> ElasticNet:
        """
        Fit the path at a caller-supplied lambda grid. max_iter is at least 1, and tol is positive and finite.
        """
    def get_coef(self) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]"]:
        """
        Complex coefficient path (p x n_lambda), original scale.
        """
    def get_converged(self) -> bool:
        """
        Whether every lambda reached the convergence tolerance.
        """
    def get_dev_ratio(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Fraction of null deviance explained per lambda.
        """
    def get_intercepts(self) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]"]:
        """
        Complex intercepts per lambda.
        """
    def get_lambdas(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Lambda grid used (descending).
        """
    def get_num_nonconverged(self) -> int:
        """
        Number of lambda points that hit max_iter.
        """
    def get_num_threads(self) -> int:
        """
        Thread budget of predict().
        """
    def predict(self, X_new: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128]) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]"]:
        """
        Predictions for new data (n_new x n_lambda). Raises ValueError when X_new has another number of columns than the fit, also before a fit.
        """
    def set_num_threads(self, n_threads: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the thread budget of predict(), at least 1. fit() takes one thread.
        """
class ElasticNetCV:
    """
    K-fold cross-validated complex elastic net (cv.glmnet analogue; SE across folds).
    """
    def __init__(self) -> None:
        ...
    def fit(self, X: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], y: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], alpha: typing.SupportsFloat | typing.SupportsIndex = 0.0, n_folds: typing.SupportsInt | typing.SupportsIndex = 10, n_lambda: typing.SupportsInt | typing.SupportsIndex = 100, lambda_min_ratio: typing.SupportsFloat | typing.SupportsIndex = -1.0, seed: typing.SupportsInt | typing.SupportsIndex = 0, standardize: bool = True, intercept: bool = True, max_iter: typing.SupportsInt | typing.SupportsIndex = 100000, tol: typing.SupportsFloat | typing.SupportsIndex = 1e-07) -> ElasticNetCV:
        """
        Fit K-fold CV over a shared full-data lambda grid. n_lambda is at least 2, and lambda_min_ratio lies in (0, 1) or is negative for the automatic one. max_iter is at least 1, and tol is positive and finite.
        """
    def get_cv_1se(self) -> float:
        """
        lambda.1se
        """
    def get_cv_min(self) -> float:
        """
        lambda.min
        """
    def get_cv_mse(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Mean CV MSE per lambda.
        """
    def get_cv_sem(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Standard error of the CV MSE per lambda.
        """
    def get_index_1se(self) -> int:
        """
        0-based index of lambda.1se.
        """
    def get_index_min(self) -> int:
        """
        0-based index of lambda.min.
        """
    def get_lambdas(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Lambda grid used (descending).
        """
    def get_num_nonconverged(self) -> int:
        """
        Number of fits, one per lambda on the full data and on every fold, that stopped at max_iter without convergence.
        """
class SVDMethod:
    """
    Algorithm of the SVD.

    Members:

      JACOBI : Jacobi SVD (default), slow on large matrices.

      DIVIDE_AND_CONQUER : Eigen's BDCSVD, about 30 times faster on large matrices.
    """
    DIVIDE_AND_CONQUER: typing.ClassVar[SVDMethod]
    """
    Eigen's BDCSVD, about 30 times faster on large matrices.
    """

    JACOBI: typing.ClassVar[SVDMethod]
    """
    Jacobi SVD (default), slow on large matrices.
    """

    __members__: typing.ClassVar[dict[str, SVDMethod]]
    @typing.overload
    def __eq__(self, other: SVDMethod, /) -> bool:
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
    def __ne__(self, other: SVDMethod, /) -> bool:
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
class SVDResult:
    """
    Thin complex SVD factors: X = U diag(S) V^H.
    """
    @property
    def S(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        ...
    @property
    def U(self) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]"]:
        ...
    @property
    def V(self) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]"]:
        ...
class SVD:
    """
    Complex SVD solver. The object holds the algorithm and the thread budget, and compute() takes the matrix.
    """
    def __init__(self, method: SVDMethod = SVDMethod.JACOBI, n_threads: typing.SupportsInt | typing.SupportsIndex | None = None) -> None:
        ...
    def compute(self, X: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], n_components: typing.SupportsInt | typing.SupportsIndex = -1) -> SVDResult:
        """
        Thin SVD of X with its n_components leading triplets. n_components lies in [1, min(n, p)], and -1 (default) keeps all.
        """
    def get_num_threads(self) -> int:
        """
        Thread budget of compute().
        """
    def set_num_threads(self, n_threads: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the thread budget of compute(), at least 1. Only DIVIDE_AND_CONQUER uses the threads.
        """
class PCAResult:
    """
    Complex PCA result: scores Z, loadings V, explained variance.
    """
    @property
    def V(self) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]"]:
        ...
    @property
    def Z(self) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]"]:
        ...
    @property
    def explained_variance(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        ...
class PCA:
    """
    Complex PCA over the SVD of the centered data matrix. The object holds the settings, fit() takes the data, and the getters and transform() read the last fit. center subtracts the complex mean of each column, and normalize then divides each column by its norm.
    """
    def __init__(self, center: bool = True, normalize: bool = False, svd_method: SVDMethod = SVDMethod.JACOBI, n_threads: typing.SupportsInt | typing.SupportsIndex | None = None) -> None:
        ...
    def fit(self, X: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], n_components: typing.SupportsInt | typing.SupportsIndex = -1) -> PCAResult:
        """
        Fit X, which is never written, and return the result. n_components lies in [1, min(n, p)], and -1 (default) keeps all.
        """
    def get_explained_variance(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Explained variance per component.
        """
    def get_loadings(self) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]"]:
        """
        Loadings (p x r), the V of the result.
        """
    def get_means(self) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]"]:
        """
        Column means of the fitted X, zeros without centering.
        """
    def get_norms(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Column norms of the fitted X after the centering, ones without normalization. A zero column, and under center=True a column that is constant about its mean, is divided by 1 and reported as 1. Under center=False a constant column that is not zero has its own norm.
        """
    def get_num_threads(self) -> int:
        """
        Thread budget of transform() and of the SVD in fit().
        """
    def get_scores(self) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]"]:
        """
        Scores of the fitted X (n x r), the Z of the result.
        """
    def set_num_threads(self, n_threads: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set the thread budget of transform() and of the SVD in fit(), at least 1. In fit() only DIVIDE_AND_CONQUER uses the threads.
        """
    def transform(self, X_new: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128]) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]"]:
        """
        Scores of new rows on the fitted components: ((X_new - means) / norms) V. Raises ValueError when X_new has another number of columns than the fit, and RuntimeError before a fit, as every getter of the fit.
        """
def center_y(y: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128]) -> tuple[typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]"], complex]:
    """
    Center a copy of a response vector. Returns (y_centered, mean). y_centered is a complex128 array, also for a real y, and y itself is never written.
    """
def complex_corr(cov: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128]) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]"]:
    """
    Complex correlation from a (Hermitian) covariance/moment matrix.
    """
def complex_covariance(X: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128]) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]"]:
    """
    Centered complex covariance matrix.
    """
def corr_distance_matrix(X: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128]) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
    """
    Coherence distance 1 - |rho| from the uncentered Hermitian moment.
    """
def hermitian_second_moment(X: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128]) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]"]:
    """
    Hermitian second moment X^H X / (n-1) of X as it is, without centering. complex_covariance() centers the columns.
    """
def scale_X(X: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], eps: typing.SupportsFloat | typing.SupportsIndex = 2.220446049250313e-16) -> tuple[typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]"], typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]]:
    """
    Standardize the columns of a copy (center, divide by sqrt(sum |x|^2 / (n-1))). Returns (X_scaled, column_stds). X_scaled is a complex128 array, also for a real X, and X itself is never written.
    """
DIVIDE_AND_CONQUER: SVDMethod
"""
Eigen's BDCSVD, about 30 times faster on large matrices.
"""

JACOBI: SVDMethod
"""
Jacobi SVD (default), slow on large matrices.
"""

