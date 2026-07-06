"""
Complex-valued machine learning methods
"""
from __future__ import annotations
import collections.abc
import numpy
import numpy.typing
import typing
__all__: list[str] = ['Average', 'Complete', 'ComplexEnetCV', 'ComplexEnetGaussian', 'LinkageMethod', 'MergeStep', 'PCAResult', 'RidgeCVResult', 'SVDResult', 'Single', 'WardD2', 'center_y', 'clusters_from_labels', 'complex_correlation', 'complex_covariance', 'correlation_distance_matrix', 'cutree_by_height', 'hclust', 'hermitian_second_moment', 'lambda_cv', 'lambda_grid', 'pca_compute', 'ridge_solve', 'scale_x', 'svd_compute']
class ComplexEnetCV:
    """
    K-fold cross-validated complex elastic net (cv.glmnet analogue; SE across folds).
    """
    def __init__(self) -> None:
        ...
    def cv_1se(self) -> float:
        """
        lambda.1se
        """
    def cv_min(self) -> float:
        """
        lambda.min
        """
    def cv_mse(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        ...
    def cv_sem(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        ...
    def fit(self, X: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128, "[m, n]"], y: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128, "[m, 1]"], alpha: typing.SupportsFloat | typing.SupportsIndex = 0.0, n_folds: typing.SupportsInt | typing.SupportsIndex = 10, n_lambda: typing.SupportsInt | typing.SupportsIndex = 100, lambda_min_ratio: typing.SupportsFloat | typing.SupportsIndex = -1.0, seed: typing.SupportsInt | typing.SupportsIndex = 0, standardize: bool = True, intercept: bool = True, max_iter: typing.SupportsInt | typing.SupportsIndex = 100000, tol: typing.SupportsFloat | typing.SupportsIndex = 1e-07) -> None:
        """
        Fit K-fold CV over a shared full-data lambda grid.
        """
    def index_1se(self) -> int:
        ...
    def index_min(self) -> int:
        ...
    def lambdas(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        ...
class ComplexEnetGaussian:
    """
    Complex pathwise coordinate-descent elastic net (glmnet-style; phase-preserving magnitude soft-threshold).
    """
    def __init__(self) -> None:
        ...
    def coef(self) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]"]:
        """
        Complex coefficient path (p x n_lambda), original scale.
        """
    def converged(self) -> bool:
        ...
    def dev_ratio(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Fraction of null deviance explained per lambda.
        """
    def fit(self, X: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128, "[m, n]"], y: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128, "[m, 1]"], alpha: typing.SupportsFloat | typing.SupportsIndex = 1.0, n_lambda: typing.SupportsInt | typing.SupportsIndex = 100, lambda_min_ratio: typing.SupportsFloat | typing.SupportsIndex = -1.0, standardize: bool = True, intercept: bool = True, use_strong_rule: bool = False, max_iter: typing.SupportsInt | typing.SupportsIndex = 100000, tol: typing.SupportsFloat | typing.SupportsIndex = 1e-07) -> None:
        """
        Fit the path over an auto-generated glmnet-style lambda grid.
        """
    def fit_at(self, X: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128, "[m, n]"], y: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128, "[m, 1]"], lambda_grid: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[m, 1]"], alpha: typing.SupportsFloat | typing.SupportsIndex = 1.0, standardize: bool = True, intercept: bool = True, use_strong_rule: bool = False, max_iter: typing.SupportsInt | typing.SupportsIndex = 100000, tol: typing.SupportsFloat | typing.SupportsIndex = 1e-07) -> None:
        """
        Fit the path at a caller-supplied lambda grid.
        """
    def intercepts(self) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]"]:
        """
        Complex intercepts per lambda.
        """
    def lambdas(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Lambda grid used (descending).
        """
    def n_nonconverged(self) -> int:
        ...
    def predict(self, X_new: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]", "flags.f_contiguous"]) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]"]:
        """
        Predictions for new data (n_new x n_lambda).
        """
class LinkageMethod:
    """
    Agglomeration linkage (R hclust method names).
    
    Members:
    
      Single
    
      Complete
    
      Average
    
      WardD2
    """
    Average: typing.ClassVar[LinkageMethod]  # value = <LinkageMethod.Average: 2>
    Complete: typing.ClassVar[LinkageMethod]  # value = <LinkageMethod.Complete: 1>
    Single: typing.ClassVar[LinkageMethod]  # value = <LinkageMethod.Single: 0>
    WardD2: typing.ClassVar[LinkageMethod]  # value = <LinkageMethod.WardD2: 3>
    __members__: typing.ClassVar[dict[str, LinkageMethod]]  # value = {'Single': <LinkageMethod.Single: 0>, 'Complete': <LinkageMethod.Complete: 1>, 'Average': <LinkageMethod.Average: 2>, 'WardD2': <LinkageMethod.WardD2: 3>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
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
class RidgeCVResult:
    """
    Result of the complex ridge cross-validation.
    """
    @property
    def best_lambda(self) -> float:
        ...
    @property
    def cv_errors(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        ...
    @property
    def lambda_1se(self) -> float:
        ...
    @property
    def lambdas(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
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
def center_y(y: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128, "[m, 1]"]) -> tuple[typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]"], complex]:
    """
    Center a complex response vector. Returns (y_centered, mean).
    """
def clusters_from_labels(labels: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> list[list[int]]:
    """
    Group 0-based observation indices by cluster label.
    """
def complex_correlation(cov: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]", "flags.f_contiguous"]) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]"]:
    """
    Complex correlation from a (Hermitian) covariance/moment matrix.
    """
def complex_covariance(X: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]", "flags.f_contiguous"]) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]"]:
    """
    Centered complex covariance matrix.
    """
def correlation_distance_matrix(X: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]", "flags.f_contiguous"]) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
    """
    Coherence distance 1 - |rho| from the uncentered Hermitian moment (R complex_corr_dist).
    """
def cutree_by_height(merges: collections.abc.Sequence[MergeStep], p: typing.SupportsInt | typing.SupportsIndex, h: typing.SupportsFloat | typing.SupportsIndex) -> list[int]:
    """
    Cut the dendrogram at height h (R cutree(h=...) semantics); returns 1-based labels by first appearance.
    """
def hclust(dist: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]", "flags.f_contiguous"], method: LinkageMethod) -> list[MergeStep]:
    """
    Agglomerative clustering on a precomputed distance matrix; returns height-sorted merges (matches R stats::hclust).
    """
def hermitian_second_moment(X: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]", "flags.f_contiguous"]) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]"]:
    """
    UNCENTERED Hermitian second moment X^H X / (n-1) (R complex_cov quirk, deliberate).
    """
def lambda_cv(X: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128, "[m, n]"], y: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128, "[m, 1]"], epsilon: typing.SupportsFloat | typing.SupportsIndex = 0.001, L: typing.SupportsInt | typing.SupportsIndex = 100, nfolds: typing.SupportsInt | typing.SupportsIndex = 10, seed: typing.SupportsInt | typing.SupportsIndex = 0) -> RidgeCVResult:
    """
    K-fold CV for the complex ridge lambda (R lambda_cv port, including its across-grid 1-SE quirk).
    """
def lambda_grid(X: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]"], epsilon: typing.SupportsFloat | typing.SupportsIndex, L: typing.SupportsInt | typing.SupportsIndex) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
    """
    Log-spaced ridge lambda grid anchored at max_j |x_j^H y| / n.
    """
def pca_compute(X: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]", "flags.f_contiguous"], num_components: typing.SupportsInt | typing.SupportsIndex = -1) -> PCAResult:
    """
    Complex PCA over the SVD of the centered data matrix.
    """
def ridge_solve(X: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]"], lambda_: typing.SupportsFloat | typing.SupportsIndex) -> typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]"]:
    """
    Solve the complex ridge problem (X^H X + lambda I) beta = X^H y (primal/dual dispatch on the problem shape).
    """
def scale_x(X: typing.Annotated[numpy.typing.ArrayLike, numpy.complex128, "[m, n]"], eps: typing.SupportsFloat | typing.SupportsIndex = 2.220446049250313e-16) -> tuple[typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]"], typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]]:
    """
    Standardize columns (R scale_x semantics: center, divide by sqrt(sum |x|^2 / (n-1))). Returns (X_scaled, column_stds).
    """
def svd_compute(X: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]", "flags.f_contiguous"], jacobi_threshold: typing.SupportsInt | typing.SupportsIndex = 16) -> SVDResult:
    """
    Thin complex SVD (Jacobi for small problems, BDC above).
    """
Average: LinkageMethod  # value = <LinkageMethod.Average: 2>
Complete: LinkageMethod  # value = <LinkageMethod.Complete: 1>
Single: LinkageMethod  # value = <LinkageMethod.Single: 0>
WardD2: LinkageMethod  # value = <LinkageMethod.WardD2: 3>
