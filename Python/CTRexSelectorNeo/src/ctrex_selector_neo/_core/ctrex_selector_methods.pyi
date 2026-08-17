"""
Complex T-Rex selector variants
"""
from __future__ import annotations
import collections.abc
import ctrex_selector_neo._core.ml_methods
import numpy
import numpy.typing
import typing
__all__: list[str] = ['AR1', 'AUTO', 'BT', 'BTSelectionMode', 'CTENET', 'CTENET_AUG', 'CTIENET', 'CTIENET_AUG', 'CTLARS', 'CTLASSO', 'CTOMP', 'CTRexControlParameter', 'CTRexDAControlParameter', 'CTRexDASelector', 'CTRexGVSControlParameter', 'CTRexGVSSelector', 'CTRexSelector', 'DAMethod', 'DASelectionResult', 'DummyDistribution', 'ENSolverType', 'EQUI', 'EnetCCD_1SE', 'EnetCCD_min', 'FeasibleOnly', 'GVSInfo', 'GVSType', 'HCONCAT', 'IENSolverType', 'IenetCCD_1SE', 'IenetCCD_min', 'L2', 'LLoopStrategy', 'Lambda2CVDiagnostics', 'LambdaSelectionMethod', 'NN', 'NONE', 'PRIOR_GROUPS', 'RFaithful', 'RidgeCV_1SE', 'SKIPL', 'STANDARD', 'ScalingMode', 'SelectionResult', 'SolverHyperparameters', 'SolverTypeForCTRex', 'ZSCORE', 'cEN', 'cIEN']
class BTSelectionMode:
    """
    Cell-selection policy for BT-style 3-D selection.
    
    Members:
    
      FeasibleOnly : FDR-safe: winners restricted to FDP-feasible cells (default).
    
      RFaithful : Reproduces the R reference whole-array scan.
    """
    FeasibleOnly: typing.ClassVar[BTSelectionMode]  # value = <BTSelectionMode.FeasibleOnly: 0>
    RFaithful: typing.ClassVar[BTSelectionMode]  # value = <BTSelectionMode.RFaithful: 1>
    __members__: typing.ClassVar[dict[str, BTSelectionMode]]  # value = {'FeasibleOnly': <BTSelectionMode.FeasibleOnly: 0>, 'RFaithful': <BTSelectionMode.RFaithful: 1>}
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
class CTRexControlParameter:
    """
    Control parameters of the Complex T-Rex selector.
    """
    def __init__(self) -> None:
        ...
    @property
    def K(self) -> int:
        """
        Number of random experiments (default 20).
        """
    @K.setter
    def K(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def center(self) -> bool:
        """
        Center X and y before scaling (complex intercept absorption). Default False: sensing models (steering / Vandermonde / Fourier dictionaries) have no intercept, and centering annihilates constant atoms. Enable only when the model has a complex intercept to absorb. X and y only — white dummy blocks are ALWAYS centered (reference convention).
        """
    @center.setter
    def center(self, arg0: bool) -> None:
        ...
    @property
    def dummy_distribution(self) -> DummyDistribution:
        """
        Complex dummy distribution.
        """
    @dummy_distribution.setter
    def dummy_distribution(self, arg0: DummyDistribution) -> None:
        ...
    @property
    def eps(self) -> float:
        """
        Numerical zero threshold.
        """
    @eps.setter
    def eps(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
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
        Maximum dummy multiplier (default 10).
        """
    @max_dummy_multiplier.setter
    def max_dummy_multiplier(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def opt_threshold(self) -> float:
        """
        L-loop FDP voting level (default 0.75).
        """
    @opt_threshold.setter
    def opt_threshold(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def parallel_rnd_experiments(self) -> bool:
        """
        Run the K experiments OpenMP-parallel.
        """
    @parallel_rnd_experiments.setter
    def parallel_rnd_experiments(self, arg0: bool) -> None:
        ...
    @property
    def scaling_mode(self) -> ScalingMode:
        """
        Column scaling convention (default L2; ZSCORE = unit-SD; NONE = user-managed with a unit-L2 contract — see the ScalingMode.NONE doc). L2 and ZSCORE give identical selections for the plain CTRex; NONE on a unit-L2 design equals L2.
        """
    @scaling_mode.setter
    def scaling_mode(self, arg0: ScalingMode) -> None:
        ...
    @property
    def solver_params(self) -> SolverHyperparameters:
        """
        Solver hyperparameters (lambda2, tie-break, ...).
        """
    @solver_params.setter
    def solver_params(self, arg0: SolverHyperparameters) -> None:
        ...
    @property
    def solver_type(self) -> SolverTypeForCTRex:
        """
        Solver used for the K random experiments (default CTLARS).
        """
    @solver_type.setter
    def solver_type(self, arg0: SolverTypeForCTRex) -> None:
        ...
    @property
    def tloop_max_stagnant_steps(self) -> int:
        """
        Consecutive non-increasing iterations before the stagnation stop fires (default 5).
        """
    @tloop_max_stagnant_steps.setter
    def tloop_max_stagnant_steps(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def tloop_stagnation_stop(self) -> bool | None:
        """
        T-loop stagnation stop; None = AUTO by solver family (ON for greedy solvers).
        """
    @tloop_stagnation_stop.setter
    def tloop_stagnation_stop(self, arg0: bool | None) -> None:
        ...
    @property
    def use_max_T_stop(self) -> bool:
        """
        Cap T_stop at min(num_dummies, ceil(n/2)).
        """
    @use_max_T_stop.setter
    def use_max_T_stop(self, arg0: bool) -> None:
        ...
class CTRexDAControlParameter:
    """
    Control parameters of the dependency-aware selector (the nested base control is supplied separately at construction).
    """
    def __init__(self) -> None:
        ...
    @property
    def bt_selection_mode(self) -> BTSelectionMode:
        """
        BT cell-selection policy (default FeasibleOnly).
        """
    @bt_selection_mode.setter
    def bt_selection_mode(self, arg0: BTSelectionMode) -> None:
        ...
    @property
    def cor_coef(self) -> float:
        """
        AR1/EQUI correlation; -2.0 = auto-estimate.
        """
    @cor_coef.setter
    def cor_coef(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def hc_grid_length(self) -> int:
        """
        Rho-grid points for BT/NN/PRIOR_GROUPS (0 -> min(20, p)).
        """
    @hc_grid_length.setter
    def hc_grid_length(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def hc_linkage(self) -> ctrex_selector_neo._core.ml_methods.LinkageMethod:
        """
        BT clustering linkage (default Single).
        """
    @hc_linkage.setter
    def hc_linkage(self, arg0: ctrex_selector_neo._core.ml_methods.LinkageMethod) -> None:
        ...
    @property
    def method(self) -> DAMethod:
        """
        Neighbor-definition method (default BT; ignored if prior_groups is set).
        """
    @method.setter
    def method(self, arg0: DAMethod) -> None:
        ...
    @property
    def prior_groups(self) -> list[list[int]]:
        """
        Prior group labels (L levels x p, non-negative); non-empty forces PRIOR_GROUPS. Hard merge constraints for the within-group sub-clustering, not deflation neighborhoods.
        """
    @prior_groups.setter
    def prior_groups(self, arg0: collections.abc.Sequence[collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]]) -> None:
        ...
    @property
    def rho_thr_DA(self) -> float:
        """
        Skip threshold (EQUI) / AR1 window input.
        """
    @rho_thr_DA.setter
    def rho_thr_DA(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class CTRexDASelector(CTRexSelector):
    """
    Dependency-aware Complex T-Rex selector: deflates each variable's selection frequency by a penalty derived from its correlated neighbors.
    """
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]", "flags.writeable"], tFDR: typing.SupportsFloat | typing.SupportsIndex = 0.1, da_control: CTRexDAControlParameter = ..., ctrex_control: CTRexControlParameter = ..., seed: typing.SupportsInt | typing.SupportsIndex = -1, verbose: bool = True) -> None:
        ...
    def getDAResult(self) -> DASelectionResult:
        """
        Dependency-aware selection result (valid after select()).
        """
class CTRexGVSControlParameter:
    """
    Control parameters of the GVS Complex T-Rex selector (the nested base control is supplied separately at construction).
    """
    def __init__(self) -> None:
        ...
    @property
    def aug_use_lars_inner(self) -> bool:
        """
        AUG wrappers: pure CT-LARS inner solver.
        """
    @aug_use_lars_inner.setter
    def aug_use_lars_inner(self, arg0: bool) -> None:
        ...
    @property
    def corr_max(self) -> float:
        """
        Tree cut at height 1 - corr_max (default 0.5).
        """
    @corr_max.setter
    def corr_max(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def cv_L(self) -> int:
        """
        Ridge CV grid density (default 100).
        """
    @cv_L.setter
    def cv_L(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def cv_epsilon(self) -> float:
        """
        Ridge CV grid ratio (default 1e-3).
        """
    @cv_epsilon.setter
    def cv_epsilon(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def cv_n_lambda1(self) -> int:
        """
        IenetCCD_* only: nuisance lambda_1 path length (default 40; profiled out).
        """
    @cv_n_lambda1.setter
    def cv_n_lambda1(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def cv_n_lambda2(self) -> int:
        """
        IenetCCD_* only: lambda_2 grid size of the 2D scan (default 100; warm-started, sublinear cost).
        """
    @cv_n_lambda2.setter
    def cv_n_lambda2(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def cv_nfolds(self) -> int:
        """
        Ridge CV folds (default 10).
        """
    @cv_nfolds.setter
    def cv_nfolds(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def cv_seed(self) -> int:
        """
        Seed for the CV fold permutation; negative = derive from the selector seed.
        """
    @cv_seed.setter
    def cv_seed(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def en_solver(self) -> ENSolverType:
        """
        cEN solver realization (default native CTENET).
        """
    @en_solver.setter
    def en_solver(self, arg0: ENSolverType) -> None:
        ...
    @property
    def gvs_type(self) -> GVSType:
        """
        Penalty flavor (default cEN).
        """
    @gvs_type.setter
    def gvs_type(self, arg0: GVSType) -> None:
        ...
    @property
    def hc_linkage(self) -> ctrex_selector_neo._core.ml_methods.LinkageMethod:
        """
        Clustering linkage (default Single).
        """
    @hc_linkage.setter
    def hc_linkage(self, arg0: ctrex_selector_neo._core.ml_methods.LinkageMethod) -> None:
        ...
    @property
    def ien_solver(self) -> IENSolverType:
        """
        cIEN solver realization (default CTIENET_AUG).
        """
    @ien_solver.setter
    def ien_solver(self, arg0: IENSolverType) -> None:
        ...
    @property
    def lambda_2(self) -> float:
        """
        L2 penalty; negative = auto via the lambda oracle.
        """
    @lambda_2.setter
    def lambda_2(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def lambda_method(self) -> LambdaSelectionMethod:
        """
        Oracle used when lambda_2 < 0 (default AUTO: cEN -> EnetCCD_1SE, cIEN -> IenetCCD_1SE).
        """
    @lambda_method.setter
    def lambda_method(self, arg0: LambdaSelectionMethod) -> None:
        ...
    @property
    def prior_groups(self) -> list[int]:
        """
        Optional flat prior cluster labels (length p, 0-based contiguous); empty = auto-cluster (HAC).
        """
    @prior_groups.setter
    def prior_groups(self, arg0: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> None:
        ...
class CTRexGVSSelector(CTRexSelector):
    """
    Complex T-Rex selector with grouped variable selection (coherence clustering + cEN/cIEN row augmentation).
    """
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]", "flags.writeable"], tFDR: typing.SupportsFloat | typing.SupportsIndex = 0.1, gvs_control: CTRexGVSControlParameter = ..., ctrex_control: CTRexControlParameter = ..., seed: typing.SupportsInt | typing.SupportsIndex = -1, verbose: bool = True) -> None:
        ...
    def getGVSInfo(self) -> GVSInfo:
        """
        GVS diagnostics (lambda_2 used, clusters).
        """
    def getLambda2CVDiagnostics(self) -> Lambda2CVDiagnostics:
        """
        Health record of the lambda_2 CV tuner run (structural fields filled by the IenetCCD_* oracles only).
        """
class CTRexSelector:
    """
    Complex T-Rex selector: FDR-controlled variable selection for high-dimensional complex-valued linear regression. X is accessed zero-copy: normalized IN PLACE at construction and restored to the original values at the end of select() (or when the selector is garbage-collected). Constructing a second live selector on the same buffer raises. y is copied and centered internally.
    """
    def __init__(self, X: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, n]", "flags.writeable", "flags.f_contiguous"], y: typing.Annotated[numpy.typing.NDArray[numpy.complex128], "[m, 1]", "flags.writeable"], tFDR: typing.SupportsFloat | typing.SupportsIndex = 0.1, ctrl: CTRexControlParameter = ..., seed: typing.SupportsInt | typing.SupportsIndex = -1, verbose: bool = True) -> None:
        ...
    def select(self) -> SelectionResult:
        """
        Run the full selection (L-loop, T-loop, voting); returns a SelectionResult. Releases the GIL so the C++ OpenMP parallelism can run.
        """
class DAMethod:
    """
    Neighbor-definition method for the dependency-aware deflation.
    
    Members:
    
      AR1 : Windowed deflation over ordered predictors (AR(1) model).
    
      EQUI : Global equicorrelation (all-vs-all).
    
      BT : Binary-tree dendrogram cut over a rho grid.
    
      NN : Nearest-neighbor correlation threshold sweep.
    
      PRIOR_GROUPS : User-supplied group labels per hierarchy level.
    """
    AR1: typing.ClassVar[DAMethod]  # value = <DAMethod.AR1: 0>
    BT: typing.ClassVar[DAMethod]  # value = <DAMethod.BT: 2>
    EQUI: typing.ClassVar[DAMethod]  # value = <DAMethod.EQUI: 1>
    NN: typing.ClassVar[DAMethod]  # value = <DAMethod.NN: 3>
    PRIOR_GROUPS: typing.ClassVar[DAMethod]  # value = <DAMethod.PRIOR_GROUPS: 4>
    __members__: typing.ClassVar[dict[str, DAMethod]]  # value = {'AR1': <DAMethod.AR1: 0>, 'EQUI': <DAMethod.EQUI: 1>, 'BT': <DAMethod.BT: 2>, 'NN': <DAMethod.NN: 3>, 'PRIOR_GROUPS': <DAMethod.PRIOR_GROUPS: 4>}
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
class DASelectionResult(SelectionResult):
    """
    Dependency-aware selection result (widens SelectionResult).
    """
    @property
    def cor_coef(self) -> float:
        """
        Correlation coefficient used (AR1/EQUI).
        """
    @property
    def fdp_hat_array_bt(self) -> list[typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]]:
        """
        Per-rho estimated FDP arrays (BT-style only).
        """
    @property
    def method(self) -> DAMethod:
        """
        Neighbor-definition method used.
        """
    @property
    def phi_array_bt(self) -> list[typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]]:
        """
        Per-rho relative-occurrence arrays (BT-style only).
        """
    @property
    def r_array_bt(self) -> list[typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]]:
        """
        Per-rho selection-count arrays (BT-style only).
        """
    @property
    def rho_grid(self) -> list[float]:
        """
        Rho calibration grid (empty for AR1/EQUI).
        """
    @property
    def rho_thresh(self) -> float:
        """
        Winning rho threshold (correlation coefficient for AR1/EQUI).
        """
class DummyDistribution:
    """
    Complex dummy-variable distribution configuration.
    """
    class Type:
        """
        Dummy distribution type enumeration.
        
        Members:
        
          ComplexGaussian : Circularly-symmetric complex Gaussian CN(0, 1).
        
          ComplexCircularUniform : Unit-modulus uniform phase exp(i U(0, 2 pi)).
        """
        ComplexCircularUniform: typing.ClassVar[DummyDistribution.Type]  # value = <Type.ComplexCircularUniform: 1>
        ComplexGaussian: typing.ClassVar[DummyDistribution.Type]  # value = <Type.ComplexGaussian: 0>
        __members__: typing.ClassVar[dict[str, DummyDistribution.Type]]  # value = {'ComplexGaussian': <Type.ComplexGaussian: 0>, 'ComplexCircularUniform': <Type.ComplexCircularUniform: 1>}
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
    @staticmethod
    def ComplexCircularUniform() -> DummyDistribution:
        """
        exp(i U(0, 2 pi)) dummies (R 'Complex Circular Uniform').
        """
    @staticmethod
    def ComplexGaussian() -> DummyDistribution:
        """
        CN(0, 1) dummies (R 'Complex Gaussian').
        """
    @typing.overload
    def __init__(self) -> None:
        ...
    @typing.overload
    def __init__(self, type: DummyDistribution.Type) -> None:
        ...
    def get_type(self) -> DummyDistribution.Type:
        ...
class ENSolverType:
    """
    Solver realizing the cEN penalty.
    
    Members:
    
      CTENET : Native Gram-modification CT-LARS-EN (default).
    
      CTENET_AUG : Row-augmented wrapper (inner CT-LASSO).
    """
    CTENET: typing.ClassVar[ENSolverType]  # value = <ENSolverType.CTENET: 0>
    CTENET_AUG: typing.ClassVar[ENSolverType]  # value = <ENSolverType.CTENET_AUG: 1>
    __members__: typing.ClassVar[dict[str, ENSolverType]]  # value = {'CTENET': <ENSolverType.CTENET: 0>, 'CTENET_AUG': <ENSolverType.CTENET_AUG: 1>}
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
class GVSInfo:
    """
    GVS diagnostics (valid after select()).
    """
    @property
    def cluster_labels(self) -> list[int]:
        """
        Per-variable cluster labels in [1, max_clusters].
        """
    @property
    def cluster_sizes(self) -> list[int]:
        """
        Cluster sizes (cluster order).
        """
    @property
    def lambda2_used(self) -> float:
        """
        L2 penalty actually used (given or CV-selected).
        """
    @property
    def max_clusters(self) -> int:
        """
        Number of clusters at the cut.
        """
class GVSType:
    """
    GVS penalty flavor.
    
    Members:
    
      cEN : Complex Elastic Net (ridge penalty in the solver).
    
      cIEN : Complex Informed Elastic Net (group penalty in the solver).
    """
    __members__: typing.ClassVar[dict[str, GVSType]]  # value = {'cEN': <GVSType.cEN: 0>, 'cIEN': <GVSType.cIEN: 1>}
    cEN: typing.ClassVar[GVSType]  # value = <GVSType.cEN: 0>
    cIEN: typing.ClassVar[GVSType]  # value = <GVSType.cIEN: 1>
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
class IENSolverType:
    """
    Solver realizing the cIEN penalty.
    
    Members:
    
      CTIENET : Native pathwise CT-LARS-IEN.
    
      CTIENET_AUG : Theorem-1 group-augmented wrapper (default).
    """
    CTIENET: typing.ClassVar[IENSolverType]  # value = <IENSolverType.CTIENET: 0>
    CTIENET_AUG: typing.ClassVar[IENSolverType]  # value = <IENSolverType.CTIENET_AUG: 1>
    __members__: typing.ClassVar[dict[str, IENSolverType]]  # value = {'CTIENET': <IENSolverType.CTIENET: 0>, 'CTIENET_AUG': <IENSolverType.CTIENET_AUG: 1>}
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
class LLoopStrategy:
    """
    Strategy of the L-loop (dummy-count calibration).
    
    Members:
    
      SKIPL : Skip the L-loop: fixed dummies = max_dummy_multiplier * p.
    
      STANDARD : Fresh dummies at each L iteration (R reference).
    
      HCONCAT : Horizontally expand the dummy matrices (reuses draws).
    """
    HCONCAT: typing.ClassVar[LLoopStrategy]  # value = <LLoopStrategy.HCONCAT: 2>
    SKIPL: typing.ClassVar[LLoopStrategy]  # value = <LLoopStrategy.SKIPL: 0>
    STANDARD: typing.ClassVar[LLoopStrategy]  # value = <LLoopStrategy.STANDARD: 1>
    __members__: typing.ClassVar[dict[str, LLoopStrategy]]  # value = {'SKIPL': <LLoopStrategy.SKIPL: 0>, 'STANDARD': <LLoopStrategy.STANDARD: 1>, 'HCONCAT': <LLoopStrategy.HCONCAT: 2>}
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
class Lambda2CVDiagnostics:
    """
    Health record of one lambda_2 CV tuner run.
    """
    @property
    def low_dimensional(self) -> bool:
        """
        p <= support_cap: the cap cannot bind.
        """
    @property
    def n_profile_at_edge(self) -> int:
        """
        lambda_2 values whose profiled lambda_1 optimum landed on a truncation edge (0 = healthy).
        """
    @property
    def ran(self) -> bool:
        """
        A CV tuner ran (False: lambda_2 was user-supplied).
        """
    @property
    def seconds(self) -> float:
        """
        Wall-clock seconds spent resolving lambda_2.
        """
    @property
    def support_cap(self) -> int:
        """
        Support cap (glmnet dfmax) applied, or -1.
        """
class LambdaSelectionMethod:
    """
    Oracle for the auto-selected L2 penalty lambda_2. The EN-shaped oracles calibrate in the identity-ridge geometry — wrong for the cIEN track; the IenetCCD_* oracles run the IEN-geometry 2D CV. Prefer the 1SE rules (prediction-CV is biased toward small lambda_2; *_min can pin to the grid edge).
    
    Members:
    
      RidgeCV_1SE : Legacy complex ridge CV lambda_1se (R CTrex quirk 1SE band; kept for parity).
    
      EnetCCD_1SE : Complex glmnet-CCD ridge CV lambda.1se, LARS-scaled by p/2.
    
      EnetCCD_min : Complex glmnet-CCD ridge CV lambda.min, LARS-scaled by p/2.
    
      IenetCCD_1SE : IEN-geometry 2D CCD CV lambda.1se on the solver scale (cIEN only; recommended for the cIEN track).
    
      IenetCCD_min : IEN-geometry 2D CCD CV lambda.min on the solver scale (cIEN only).
    
      AUTO : Track default (the control default): cEN -> EnetCCD_1SE, cIEN -> IenetCCD_1SE.
    """
    AUTO: typing.ClassVar[LambdaSelectionMethod]  # value = <LambdaSelectionMethod.AUTO: 5>
    EnetCCD_1SE: typing.ClassVar[LambdaSelectionMethod]  # value = <LambdaSelectionMethod.EnetCCD_1SE: 1>
    EnetCCD_min: typing.ClassVar[LambdaSelectionMethod]  # value = <LambdaSelectionMethod.EnetCCD_min: 2>
    IenetCCD_1SE: typing.ClassVar[LambdaSelectionMethod]  # value = <LambdaSelectionMethod.IenetCCD_1SE: 3>
    IenetCCD_min: typing.ClassVar[LambdaSelectionMethod]  # value = <LambdaSelectionMethod.IenetCCD_min: 4>
    RidgeCV_1SE: typing.ClassVar[LambdaSelectionMethod]  # value = <LambdaSelectionMethod.RidgeCV_1SE: 0>
    __members__: typing.ClassVar[dict[str, LambdaSelectionMethod]]  # value = {'RidgeCV_1SE': <LambdaSelectionMethod.RidgeCV_1SE: 0>, 'EnetCCD_1SE': <LambdaSelectionMethod.EnetCCD_1SE: 1>, 'EnetCCD_min': <LambdaSelectionMethod.EnetCCD_min: 2>, 'IenetCCD_1SE': <LambdaSelectionMethod.IenetCCD_1SE: 3>, 'IenetCCD_min': <LambdaSelectionMethod.IenetCCD_min: 4>, 'AUTO': <LambdaSelectionMethod.AUTO: 5>}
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
class ScalingMode:
    """
    Column scaling convention applied to X (in place) and to the dummy blocks.
    
    Members:
    
      L2 : Unit-L2 columns (default).
    
      ZSCORE : Unit-SD columns.
    
      NONE : Leave the design columns untouched (user-managed scaling). Contract: the design should be unit-L2-commensurate — the dummy blocks follow the unit-L2 standard, and a warning fires when column norms stray far from 1 (z-scored data should use ZSCORE instead).
    """
    L2: typing.ClassVar[ScalingMode]  # value = <ScalingMode.L2: 0>
    NONE: typing.ClassVar[ScalingMode]  # value = <ScalingMode.NONE: 2>
    ZSCORE: typing.ClassVar[ScalingMode]  # value = <ScalingMode.ZSCORE: 1>
    __members__: typing.ClassVar[dict[str, ScalingMode]]  # value = {'L2': <ScalingMode.L2: 0>, 'ZSCORE': <ScalingMode.ZSCORE: 1>, 'NONE': <ScalingMode.NONE: 2>}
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
class SelectionResult:
    """
    Return value of CTRexSelector.select().
    """
    @property
    def T_stop(self) -> int:
        """
        Final T_stop reached by the T-loop.
        """
    @property
    def dummy_factor_L(self) -> int:
        """
        Calibrated dummy factor L (num_dummies / p).
        """
    @property
    def fdp_hat_mat(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Estimated FDP per (T, V) cell.
        """
    @property
    def num_dummies(self) -> int:
        """
        Calibrated number of dummies.
        """
    @property
    def phi_mat(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Relative occurrences per T (T_stop x p).
        """
    @property
    def phi_prime(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Deflated occurrences at the final T (p).
        """
    @property
    def r_mat(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        Number of selected variables per (T, V) cell.
        """
    @property
    def selected_var(self) -> typing.Annotated[numpy.typing.NDArray[numpy.int32], "[m, 1]"]:
        """
        0/1 selection indicator over the p original variables.
        """
    @property
    def v_thresh(self) -> float:
        """
        Winning voting threshold.
        """
    @property
    def voting_grid(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Voting grid.
        """
class SolverHyperparameters:
    """
    Solver-specific hyperparameters travelling with the type.
    """
    def __init__(self) -> None:
        ...
    @property
    def exch_tie_alpha(self) -> float:
        """
        Exchangeable tie-break band width (greedy solvers under CT-Rex DA; recommended 0.25 there; 0 = off).
        """
    @exch_tie_alpha.setter
    def exch_tie_alpha(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def exch_tie_floor(self) -> float:
        """
        Minimum |correlation| for exchangeable ties.
        """
    @exch_tie_floor.setter
    def exch_tie_floor(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def groups(self) -> typing.Annotated[numpy.typing.NDArray[numpy.int32], "[m, 1]"]:
        """
        Group assignment for CTIENET/CTIENET_AUG (0-based contiguous, length p; GVS supplies it).
        """
    @groups.setter
    def groups(self, arg0: typing.Annotated[numpy.typing.ArrayLike, numpy.int32, "[m, 1]"]) -> None:
        ...
    @property
    def lambda2(self) -> float:
        """
        Ridge / group penalty (EN/IEN families; working column scale).
        """
    @lambda2.setter
    def lambda2(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def tol(self) -> float:
        """
        Numerical tolerance forwarded to the solver.
        """
    @tol.setter
    def tol(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def use_lars_inner(self) -> bool:
        """
        AUG wrappers: pure CT-LARS inner solver.
        """
    @use_lars_inner.setter
    def use_lars_inner(self, arg0: bool) -> None:
        ...
class SolverTypeForCTRex:
    """
    Solver used for the K random experiments.
    
    Members:
    
      CTLARS : Complex terminating LARS (default).
    
      CTLASSO : Complex terminating LASSO (modulus-minimum drops).
    
      CTENET : Native Gram-modification complex elastic net.
    
      CTENET_AUG : Row-augmented complex elastic net.
    
      CTIENET : Native pathwise complex informed EN (GVS-only).
    
      CTIENET_AUG : Group-augmented complex informed EN (GVS-only).
    
      CTOMP : Complex terminating orthogonal matching pursuit.
    """
    CTENET: typing.ClassVar[SolverTypeForCTRex]  # value = <SolverTypeForCTRex.CTENET: 2>
    CTENET_AUG: typing.ClassVar[SolverTypeForCTRex]  # value = <SolverTypeForCTRex.CTENET_AUG: 3>
    CTIENET: typing.ClassVar[SolverTypeForCTRex]  # value = <SolverTypeForCTRex.CTIENET: 4>
    CTIENET_AUG: typing.ClassVar[SolverTypeForCTRex]  # value = <SolverTypeForCTRex.CTIENET_AUG: 5>
    CTLARS: typing.ClassVar[SolverTypeForCTRex]  # value = <SolverTypeForCTRex.CTLARS: 0>
    CTLASSO: typing.ClassVar[SolverTypeForCTRex]  # value = <SolverTypeForCTRex.CTLASSO: 1>
    CTOMP: typing.ClassVar[SolverTypeForCTRex]  # value = <SolverTypeForCTRex.CTOMP: 6>
    __members__: typing.ClassVar[dict[str, SolverTypeForCTRex]]  # value = {'CTLARS': <SolverTypeForCTRex.CTLARS: 0>, 'CTLASSO': <SolverTypeForCTRex.CTLASSO: 1>, 'CTENET': <SolverTypeForCTRex.CTENET: 2>, 'CTENET_AUG': <SolverTypeForCTRex.CTENET_AUG: 3>, 'CTIENET': <SolverTypeForCTRex.CTIENET: 4>, 'CTIENET_AUG': <SolverTypeForCTRex.CTIENET_AUG: 5>, 'CTOMP': <SolverTypeForCTRex.CTOMP: 6>}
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
AR1: DAMethod  # value = <DAMethod.AR1: 0>
AUTO: LambdaSelectionMethod  # value = <LambdaSelectionMethod.AUTO: 5>
BT: DAMethod  # value = <DAMethod.BT: 2>
CTENET: ENSolverType  # value = <ENSolverType.CTENET: 0>
CTENET_AUG: ENSolverType  # value = <ENSolverType.CTENET_AUG: 1>
CTIENET: IENSolverType  # value = <IENSolverType.CTIENET: 0>
CTIENET_AUG: IENSolverType  # value = <IENSolverType.CTIENET_AUG: 1>
CTLARS: SolverTypeForCTRex  # value = <SolverTypeForCTRex.CTLARS: 0>
CTLASSO: SolverTypeForCTRex  # value = <SolverTypeForCTRex.CTLASSO: 1>
CTOMP: SolverTypeForCTRex  # value = <SolverTypeForCTRex.CTOMP: 6>
EQUI: DAMethod  # value = <DAMethod.EQUI: 1>
EnetCCD_1SE: LambdaSelectionMethod  # value = <LambdaSelectionMethod.EnetCCD_1SE: 1>
EnetCCD_min: LambdaSelectionMethod  # value = <LambdaSelectionMethod.EnetCCD_min: 2>
FeasibleOnly: BTSelectionMode  # value = <BTSelectionMode.FeasibleOnly: 0>
HCONCAT: LLoopStrategy  # value = <LLoopStrategy.HCONCAT: 2>
IenetCCD_1SE: LambdaSelectionMethod  # value = <LambdaSelectionMethod.IenetCCD_1SE: 3>
IenetCCD_min: LambdaSelectionMethod  # value = <LambdaSelectionMethod.IenetCCD_min: 4>
L2: ScalingMode  # value = <ScalingMode.L2: 0>
NN: DAMethod  # value = <DAMethod.NN: 3>
NONE: ScalingMode  # value = <ScalingMode.NONE: 2>
PRIOR_GROUPS: DAMethod  # value = <DAMethod.PRIOR_GROUPS: 4>
RFaithful: BTSelectionMode  # value = <BTSelectionMode.RFaithful: 1>
RidgeCV_1SE: LambdaSelectionMethod  # value = <LambdaSelectionMethod.RidgeCV_1SE: 0>
SKIPL: LLoopStrategy  # value = <LLoopStrategy.SKIPL: 0>
STANDARD: LLoopStrategy  # value = <LLoopStrategy.STANDARD: 1>
ZSCORE: ScalingMode  # value = <ScalingMode.ZSCORE: 1>
cEN: GVSType  # value = <GVSType.cEN: 0>
cIEN: GVSType  # value = <GVSType.cIEN: 1>
