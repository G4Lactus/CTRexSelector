# CTRexSelector

C++ implementation of the **Complex-Valued T-Rex Selector** — FDR-controlled
variable selection for high-dimensional **complex-valued** linear regression
(array signal processing / DOA estimation, spectral and Fourier-dictionary
models), with a Python package on top.

Platforms: a C++20 library (Linux, macOS, Windows) and a Python ≥ 3.10 package
(`CTRexSelector`, wheels for manylinux x86_64, macOS arm64 and Windows x64).
There is no R package: the complex-valued selector is pursued in C++ and
Python only.

The project mirrors the architecture of the real-valued
[TRexSelector C++ project](https://github.com/G4Lactus/TRexSelector) and ports
the algorithms of the R reference packages **CTrex** (complex T-Rex core +
grouped variable selection) and **ctlars** (complex terminating LARS). The
complex LARS math follows Graff et al., *"Reduced-order modeling using dynamic
mode decomposition and least angle regression"* (LARS4DMD), Section III:
Hermitian inner products `<p, q> = p^H q`, complex signum phase alignment
`sgn_C(z) = z/|z|`, and the closed-form complex step size. The dependency-aware
selector and the solver family beyond CT-LARS have no complex R original and
were ported from the real-valued C++ reference with the complex math derived
alongside.

## Layout

```text
Python/
└── CTRexSelector/              # pybind11 Python package (import ctrex_selector)
cpp/
├── CMakeLists.txt              # C++20, Eigen + OpenMP + cereal, GoogleTest tests
├── cmake/                      # compiler options, package config template
├── src/
│   ├── ctrex_utils/            # types, logging, OpenMP shim, serialization,
│   │                           # 64-bit seeded data/dummy/noise generation, metrics
│   ├── ctrex_ml_methods/       # complex scalers, Hermitian moments + coherence
│   │                           # distance, hclust/cutree, ridge (+CV), EN/IEN CCD (+CV),
│   │                           # SVD, PCA
│   ├── ctsolvers/              # terminating solvers: lars_based/ (CT-LARS, CT-LASSO,
│   │                           # CT-ENet, CT-IENet, augmented wrappers), omp_based/ (CT-OMP)
│   └── ctrex_selector_methods/ # CTRex core + GVS + dependency-aware (DA) selectors,
│                               # data normalizer, solver dispatch, experiment runner
├── demos/                      # demo_ctrex, demo_ctrex_da
└── tests/                      # GoogleTest suite + R-exported fixtures
```

## Selectors

- **`CTRexSelector`** (`ctrex_core`) — the FDR-controlled base selector: K random
  experiments with complex dummies (complex-Gaussian or circular-uniform), the
  T-loop / L-loop calibration (`LLoopStrategy::{SKIPL, STANDARD, HCONCAT}`),
  the FDP estimator and the voting threshold. Any solver of the family below
  drives the experiments (`solver_type`, default CT-LARS); greedy solvers get a
  T-loop stagnation stop (`tloop_stagnation_stop`, AUTO = on for CT-OMP).
- **`CTRexGVSSelector`** (`ctrex_gvs`) — grouped variable selection. Columns are
  clustered on the coherence distance `1 - |rho|` (`hc_linkage`, `corr_max`, or
  user `prior_groups`), cluster-structured dummies are drawn, and the penalty is
  realized inside the solver: **cEN** via the native CT-ENet (`ENSolverType::CTENET`,
  default) or the row-augmented wrapper; **cIEN** via the group-augmented
  CT-IENet wrapper (`IENSolverType::CTIENET_AUG`, default) or the native
  pathwise CT-IENet. The `lambda_2` oracle (`LambdaSelectionMethod`) is complex
  ridge CV (`RidgeCV_1SE`), glmnet-style CCD CV (`EnetCCD_1SE` / `EnetCCD_min`)
  or, for the cIEN geometry, a 2-D CCD CV (`IenetCCD_1SE` / `IenetCCD_min`);
  `AUTO` (default) picks the track default. `getLambda2CVDiagnostics()` exposes
  the tuner's health record; `cv_seed` fixes the folds.
- **`CTRexDASelector`** (`ctrex_da`) — dependency-aware selection. Deflates each
  variable's selection frequency by a penalty derived from its correlated
  neighbors; neighbor methods `AR1`, `EQUI` (2-D calibration) and `BT`, `NN`,
  `PRIOR_GROUPS` (3-D `(T, V, rho)` calibration; `PRIOR_GROUPS` is constrained
  sub-clustering within the user's groups). `BTSelectionMode::FeasibleOnly`
  (default) keeps the winner FDP-feasible; `RFaithful` reproduces the R scan.
  Deflation/FDP/selection math is real, only the correlation estimation is
  complex. Ward linkage is rejected here (its heights are not coherence
  distances).

## Terminating solvers (`ctsolvers`)

| Solver | Class | Notes |
| --- | --- | --- |
| CT-LARS | `CTLARS_Solver` | complex LARS, rank-1 Cholesky updates, Kahan correlations; matches R `ctlars` |
| CT-LASSO | `CTLASSO_Solver` | LASSO drops at the **modulus minimum** along the step (exact real degeneration); drop is its own breakpoint |
| CT-ENet | `CTENET_Solver` / `CTENETAug_Solver` | native Gram-modification elastic net / row-augmented wrapper (paths agree to machine precision) |
| CT-IENet | `CTIENET_Solver` / `CTIENETAug_Solver` | informed elastic net (group penalty) — native pathwise / Theorem-1 group augmentation |
| CT-OMP | `CTOMP_Solver` | complex orthogonal matching pursuit with an optional exchangeability-calibrated tie-break |

All solvers derive from `CTSolver_Base` (in-place normalization of the caller's
matrices, warm starts, sparse beta-path storage with streaming aggregation in
the selector) and are created through one dispatch layer
(`SolverTypeForCTRex`, `SolverHyperparameters`).

## Data semantics

The selectors operate on the caller's `X` **through an `Eigen::Map`**: the
columns are scaled in place at construction (`ScalingMode::L2` by default,
`ZSCORE`, or `NONE` for pre-scaled unit-L2 input) and restored at the end of
`select()` or on destruction; a process-wide buffer registry rejects a second
live selector on the same buffer. **Centering is opt-in** (`center = false` by
default): it is the algebraic statement of an unpenalized intercept, not data
hygiene — for no-intercept designs (steering / Vandermonde / Fourier
dictionaries) it would annihilate constant atoms. `y` follows the same switch.
Coherence clustering (GVS, DA) always runs on the raw column directions,
whatever the centering setting. Near-zero-scale columns warn at construction,
non-finite correlation input throws before it can reach the clustering.

Seeding is 64-bit end to end (`mix_seed64`, per-experiment block seeds, tie
and CV seeds derived from the user seed), and every draw goes through the
library's own distribution transforms over the standard engines
(`ctrex_utils/random/portable_distributions.hpp`: 53-bit uniforms,
Marsaglia-polar normals, unbiased index sampling, Fisher–Yates shuffles) —
`std::normal_distribution` and friends are implementation-defined, so a
seeded run would otherwise differ between Linux, macOS and Windows. The K
experiments run in parallel under OpenMP and exceptions thrown inside them
propagate to the caller.

## Scope notes (deliberate differences from the real-valued reference)

- Complex-only: the numeric core is hardcoded to `std::complex<double>` /
  `Eigen::MatrixXcd`.
- L-loop strategies `SKIPL`, `STANDARD`, `HCONCAT` only.
- No coordinate-descent solver family, no Tikhonov selector, no screening /
  biobank variants, no SPCA, no memory mapping; solver warm starts are
  in-memory.
- Dynamic tree cut is intentionally not supported (fixed-height cut only).
- Release builds use `-O3 -funroll-loops` (plus `-march=native` unless
  `CTREX_PORTABLE_BUILD=ON`) and **no** `-ffast-math`: the selector's failure
  modes are diagnosed through NaN/Inf detection, which fast-math folds away.
  Bit-pattern classification helpers (`utils/fp_classify`) remain the
  canonical NaN/Inf checks in headers.

## Building

Requirements: CMake ≥ 3.26 (≥ 3.30 with MSVC), a C++20 compiler (macOS:
Homebrew LLVM for OpenMP), Eigen3, cereal, GoogleTest. On macOS:

```sh
brew install llvm libomp eigen cereal googletest
```

Then:

```sh
cd cpp
cmake --preset release        # or: debug, asan-ubsan, tidy, release-libs, vcpkg-release
cmake --build build/release -j
ctest --test-dir build/release
```

Windows builds take their dependencies from the vcpkg manifest
(`cpp/vcpkg.json`, preset `vcpkg-release`). Continuous integration builds and
tests the library on Ubuntu, macOS and Windows
([cpp-tests.yml](.github/workflows/cpp-tests.yml)).

Demo (reproduces `Demo_ctrex.R`: n=1000, p=1500, 10 actives, SNR 2, tFDR 0.1):

```sh
./build/release/bin/demo_ctrex           # or: demo_ctrex n p actives snr tFDR seed
```

Dependency-aware demo (correlated grouped design; the BT method recovers the
clean group members and deflates the correlated shadows):

```sh
./build/release/bin/demo_ctrex_da        # or: demo_ctrex_da n p group_size active_groups tFDR seed
```

Install + consume from another CMake project:

```sh
cmake --preset local-install && cmake --build build/release-portable -j
cmake --install build/release-portable   # -> cpp/install
# consumer: find_package(CTRexSelector) + CTRexSelector::ctrex_selector_methods
```

## Validation

The test suite (182 tests) combines property tests (LARS equi-correlation
invariant up to the first drop, KKT stationarity oracles for CT-LASSO /
CT-ENet / CT-IENet, native-vs-augmented path equivalence, warm start ≡ cold
start, least-squares convergence, FDR control on synthetic data, scaling-mode
invariance of the selections, seeding and tie-break properties, OpenMP
exception propagation) with **cross-language equivalence fixtures** exported
from the R reference packages (`cpp/tests/fixtures/generate_fixtures.R`):

- CT-LARS reproduces the R `ctlars` solution path exactly (β-history, active
  set order, SSR/R², dummy counting),
- `scale_x`, `complex_cov`, coherence distance, complex ridge, λ-grid/CV and
  `hclust`/`cutree` (single/complete/average/ward.D2) match R within
  tolerance,
- the FDP estimator (`Phi_prime_fun`, `fdp_hat`, `select_var_fun`) matches R
  to 1e-12.

Solvers without an R original (CT-LASSO, CT-ENet, CT-IENet, CT-OMP) are
validated by their optimality conditions and by exact degeneration to the
real-valued case.

## Python package

[Python/CTRexSelector](Python/CTRexSelector/) wraps the C++ core with pybind11
(`pip install .` from that directory; `import ctrex_selector`). It exposes the
three selectors, the full solver family, the complex ml methods, and the
data-generation/metric utilities, with type stubs and a 69-test pytest suite.
Wheels for Linux/macOS/Windows are built by
[python-wheels.yml](.github/workflows/python-wheels.yml) (cibuildwheel; every
wheel must pass the test suite). See the package
[README](Python/CTRexSelector/README.md) for details.

Simulation studies and demos live in the companion repository
`CTRex_Examples` (C++ and Python legs).

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).
