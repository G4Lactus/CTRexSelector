# CTRexSelector

C++ implementation of the **Complex-Valued T-Rex Selector** — FDR-controlled variable
selection for high-dimensional **complex-valued** linear regression (e.g. array signal
processing / DOA estimation, spectral models).

This project mirrors the architecture of the real-valued
[TRexSelector C++ project](../TRexSelector) and ports the algorithms of the R reference
packages:

- **CTrex** (R): complex T-Rex selector (core + grouped variable selection, GVS),
- **ctlars** (R): complex terminating LARS (CT-LARS) solver.

The complex LARS math follows Graff et al., *"Reduced-order modeling using dynamic mode
decomposition and least angle regression"* (LARS4DMD), Section III (complex LARS):
Hermitian inner products `<p, q> = p^H q`, complex signum phase alignment
`sgn_C(z) = z/|z|`, and the closed-form complex step size.

## Layout

```
Python/
└── CTRexSelectorNeo/           # pybind11 Python package (import ctrex_selector_neo)
cpp/
├── CMakeLists.txt              # C++20, Eigen + OpenMP + cereal, GTest tests
├── cmake/                      # compiler options, package config template
├── src/
│   ├── ctrex_utils/            # types, logging, OpenMP shim, serialization, data generation
│   ├── ctrex_ml_methods/       # complex scalers, cov/corr, clustering, ridge (+CV),
│   │                           # elastic-net CCD (+CV), SVD, PCA
│   ├── ctsolvers/              # CT-LARS solver (terminating complex LARS)
│   └── ctrex_selector_methods/ # CTRex core selector + GVS + dependency-aware (DA)
└── tests/                      # GoogleTest suite + R-exported fixtures
```

Data semantics (as in the real-valued reference): the selectors operate on the
caller's `X` **through an `Eigen::Map`** — normalized in place at construction
(L2 columns by default; z-score via `scaling_mode = ScalingMode::ZSCORE`) and
restored to the original values at the end of `select()` or on destruction. A
process-wide buffer registry rejects a second live selector on the same buffer.
`y` is copied and centered internally.

Scope notes (deliberate differences from the real-valued reference):

- Complex-only: the numeric core is hardcoded to `std::complex<double>` / `Eigen::MatrixXcd`.
- L-loop strategies: `SKIPL`, `STANDARD`, `HCONCAT` only.
- Solvers: CT-LARS only; GVS cEN/cIEN are realized via row augmentation (as in the R
  reference), not via dedicated elastic-net solvers.
- No screening/biobank variants, no memory mapping; solver warm starts are in-memory.
- Dynamic tree cut is intentionally not supported (fixed-height cut only); it was an
  experiment in the R reference with no practical value.

## Selectors

- **`CTRexSelector`** (`ctrex_core`) — the base FDR-controlled selector.
- **`CTRexGVSSelector`** (`ctrex_gvs`) — grouped variable selection (cEN / cIEN) via
  coherence clustering + row augmentation. The auto `lambda_2` oracle is complex ridge
  CV by default, or a complex glmnet-style coordinate-descent CV
  (`LambdaSelectionMethod::EnetCCD_1SE` / `EnetCCD_min`).
- **`CTRexDASelector`** (`ctrex_da`) — dependency-aware selection. Deflates each
  variable's selection frequency by a penalty derived from its correlated neighbors;
  neighbor methods `AR1`, `EQUI` (2-D calibration) and `BT`, `NN`, `PRIOR_GROUPS`
  (3-D `(T, V, rho)` calibration). Ported from the real-valued reference (no complex R
  original); the deflation/FDP/selection math is real, only correlation estimation is
  complex (Hermitian inner products + magnitude).

A standalone complex elastic-net solver (`ComplexEnetGaussian` / `ComplexEnetCV`, a
glmnet-style pathwise CCD with a complex magnitude soft-threshold) lives in
`ctrex_ml_methods/model_selection/` and doubles as the GVS `lambda_2` oracle.

## Building

Requirements: CMake ≥ 3.26, a C++20 compiler (macOS: Homebrew LLVM for OpenMP),
Eigen3, cereal, GoogleTest. On macOS:

```sh
brew install llvm libomp eigen cereal googletest
```

Then:

```sh
cd cpp
cmake --preset release        # or: debug, asan-ubsan, tidy, release-libs
cmake --build build/release -j
ctest --test-dir build/release
```

Demo (reproduces `Demo_ctrex.R`: n=1000, p=1500, 10 actives, SNR 2, tFDR 0.1):

```sh
./build/release/bin/demo_ctrex           # or: demo_ctrex n p actives snr tFDR seed
```

Dependency-aware demo (correlated grouped design; the BT method recovers the clean
group members and deflates the correlated shadows):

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

The test suite (101 tests) combines property tests (LARS equi-correlation
invariant, warm start ≡ cold start, least-squares convergence, FDR control on
synthetic data, complex elastic-net KKT stationarity and ridge closed form,
dependency-aware AR(1) estimator recovery) with **cross-language equivalence
fixtures** exported from the R reference packages
(`cpp/tests/fixtures/generate_fixtures.R`):

- CT-LARS reproduces the R `ctlars` solution path exactly (β-history, active
  set order, SSR/R², dummy counting),
- `scale_x`, `complex_cov`, coherence distance, complex ridge, λ-grid/CV and
  `hclust`/`cutree` (single/complete/average/ward.D2) match R bit-for-bit
  within tolerance,
- the FDP estimator (`Phi_prime_fun`, `fdp_hat`, `select_var_fun`) matches R
  to 1e-12.

All tests pass in Debug and in Release (`-march=native -ffast-math`).

## Python package

[Python/CTRexSelectorNeo](Python/CTRexSelectorNeo/) wraps the C++ core with
pybind11 (`pip install .` from that directory; import as `ctrex_selector_neo`).
It exposes the three selectors, the CT-LARS solver, the complex ml methods, and
the data-generation/metric utilities, with type stubs and a 60-test pytest
suite. Wheels for Linux/macOS/Windows are built by
[.github/workflows/python-wheels.yml](.github/workflows/python-wheels.yml)
(cibuildwheel; every wheel must pass the test suite). See the package
[README](Python/CTRexSelectorNeo/README.md) for details.

## License

GPL-3.0-only. See [LICENSE](LICENSE).
