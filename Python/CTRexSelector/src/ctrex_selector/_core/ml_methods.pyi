"""
Complex-valued machine learning methods
"""
from __future__ import annotations
import collections.abc
import numpy
import numpy.typing
import typing
__all__: list[str] = ['AVERAGE', 'COMPLETE', 'DIVIDE_AND_CONQUER', 'ElasticNet', 'ElasticNetCV', 'JACOBI', 'LinkageMethod', 'MergeStep', 'PCA', 'PCAResult', 'Ridge', 'SINGLE', 'SVD', 'SVDMethod', 'SVDResult', 'WARD', 'WPGMA', 'agglomerative_cluster', 'center_y', 'complex_corr', 'complex_covariance', 'corr_distance_matrix', 'cut_tree_by_height', 'group_indices_by_label', 'hermitian_second_moment', 'scale_X']
class LinkageMethod:
    """
    Agglomeration linkage (R hclust method names).

    Members:

      SINGLE : R 'single'.

      COMPLETE : R 'complete'.

      AVERAGE : R 'average'.

      WPGMA : R 'mcquitty': the distance to a merged cluster is the mean of the distances to its two parts, whatever their sizes.

      WARD : R 'ward.D2'.
    """
    AVERAGE: typing.ClassVar[LinkageMethod]
    """
    R 'average'.
    """

    COMPLETE: typing.ClassVar[LinkageMethod]
    """
    R 'complete'.
    """

    SINGLE: typing.ClassVar[LinkageMethod]
    """
    R 'single'.
    """

    WARD: typing.ClassVar[LinkageMethod]
    """
    R 'ward.D2'.
    """

    WPGMA: typing.ClassVar[LinkageMethod]
    """
    R 'mcquitty': the distance to a merged cluster is the mean of the distances to its two parts, whatever their sizes.
    """

    __members__: typing.ClassVar[dict[str, LinkageMethod]]
    @typing.overload
    def __eq__(self, other: LinkageMethod, /) -> bool:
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
    def __ne__(self, other: LinkageMethod, /) -> bool:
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
class MergeStep:
    """
    One dendrogram merge (SciPy/fastcluster id convention).
    """
    @property
    def cluster1(self) -> int:
        ...
    @property
    def cluster2(self) -> int:
        ...
    @property
    def distance(self) -> float:
        ...
    @property
    def new_cluster_size(self) -> int:
        ...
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
    def fit(self, X: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], y: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], lambda_grid: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], alpha: typing.SupportsFloat | typing.SupportsIndex = 1.0, standardize: bool = True, intercept: bool = True, max_iter: typing.SupportsInt | typing.SupportsIndex = 100000, tol: typing.SupportsFloat | typing.SupportsIndex = 1e-07) -> None:
        """
        Fit the path at a caller-supplied lambda grid. max_iter is at least 1, and tol is positive and finite.
        """
    @typing.overload
    def fit(self, X: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], y: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], alpha: typing.SupportsFloat | typing.SupportsIndex = 1.0, n_lambda: typing.SupportsInt | typing.SupportsIndex = 100, lambda_min_ratio: typing.SupportsFloat | typing.SupportsIndex = -1.0, standardize: bool = True, intercept: bool = True, max_iter: typing.SupportsInt | typing.SupportsIndex = 100000, tol: typing.SupportsFloat | typing.SupportsIndex = 1e-07) -> None:
        """
        Fit the path over an auto-generated glmnet-style lambda grid. n_lambda is at least 2, and lambda_min_ratio lies in (0, 1) or is negative for the automatic one. max_iter is at least 1, and tol is positive and finite.
        """
    def fit_grid(self, X: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], y: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], lambda_grid: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"], alpha: typing.SupportsFloat | typing.SupportsIndex = 1.0, standardize: bool = True, intercept: bool = True, max_iter: typing.SupportsInt | typing.SupportsIndex = 100000, tol: typing.SupportsFloat | typing.SupportsIndex = 1e-07) -> None:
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
    def fit(self, X: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], y: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], alpha: typing.SupportsFloat | typing.SupportsIndex = 0.0, n_folds: typing.SupportsInt | typing.SupportsIndex = 10, n_lambda: typing.SupportsInt | typing.SupportsIndex = 100, lambda_min_ratio: typing.SupportsFloat | typing.SupportsIndex = -1.0, seed: typing.SupportsInt | typing.SupportsIndex = 0, standardize: bool = True, intercept: bool = True, max_iter: typing.SupportsInt | typing.SupportsIndex = 100000, tol: typing.SupportsFloat | typing.SupportsIndex = 1e-07) -> None:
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
    Complex SVD solver.
    """
    @staticmethod
    def compute(X: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], method: SVDMethod = SVDMethod.JACOBI, n_threads: typing.SupportsInt | typing.SupportsIndex | None = None) -> SVDResult:
        """
        Thin SVD of a complex matrix. Only DIVIDE_AND_CONQUER uses the threads.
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
    Complex PCA over the SVD of the centered data matrix.
    """
    @staticmethod
    def fit(X: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], n_components: typing.SupportsInt | typing.SupportsIndex = -1, svd_method: SVDMethod = SVDMethod.JACOBI, n_threads: typing.SupportsInt | typing.SupportsIndex | None = None) -> PCAResult:
        """
        Complex PCA of X. n_components lies in [1, min(n, p)], and -1 (default) keeps all. Only DIVIDE_AND_CONQUER uses the threads.
        """
def agglomerative_cluster(distances: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], method: LinkageMethod, tie_tolerance: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> list[MergeStep]:
    """
    Agglomerative clustering on a precomputed distance matrix; returns height-sorted merges (matches R stats::hclust). Two distances that differ by at most tie_tolerance are tied (0: exact comparison).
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
def cut_tree_by_height(merges: collections.abc.Sequence[MergeStep], n_objects: typing.SupportsInt | typing.SupportsIndex, height: typing.SupportsFloat | typing.SupportsIndex, tie_tolerance: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> list[int]:
    """
    Cut the dendrogram of n_objects objects at a height (R cutree(h=...) semantics); returns 1-based labels by first appearance. tie_tolerance is the one of the clustering.
    """
def group_indices_by_label(labels: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> list[list[int]]:
    """
    Group 0-based observation indices by cluster label.
    """
def hermitian_second_moment(X: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128]) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]"]:
    """
    Hermitian second moment X^H X / (n-1) of X as it is, without centering. complex_covariance() centers the columns.
    """
def scale_X(X: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128], eps: typing.SupportsFloat | typing.SupportsIndex = 2.220446049250313e-16) -> tuple[typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]"], typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]]:
    """
    Standardize the columns of a copy (center, divide by sqrt(sum |x|^2 / (n-1))). Returns (X_scaled, column_stds). X_scaled is a complex128 array, also for a real X, and X itself is never written.
    """
AVERAGE: LinkageMethod
"""
R 'average'.
"""

COMPLETE: LinkageMethod
"""
R 'complete'.
"""

DIVIDE_AND_CONQUER: SVDMethod
"""
Eigen's BDCSVD, about 30 times faster on large matrices.
"""

JACOBI: SVDMethod
"""
Jacobi SVD (default), slow on large matrices.
"""

SINGLE: LinkageMethod
"""
R 'single'.
"""

WARD: LinkageMethod
"""
R 'ward.D2'.
"""

WPGMA: LinkageMethod
"""
R 'mcquitty': the distance to a merged cluster is the mean of the distances to its two parts, whatever their sizes.
"""

