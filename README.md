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
cpp/
├── CMakeLists.txt              # C++20, Eigen + OpenMP + cereal, GTest tests
├── cmake/                      # compiler options, package config template
├── src/
│   ├── utils/                  # types, logging, OpenMP shim, serialization, data generation
│   ├── ml_methods/             # complex scalers, cov/corr, clustering, ridge (+CV), SVD, PCA
│   ├── tsolvers/               # CT-LARS solver (terminating complex LARS)
│   └── trex_selector_methods/  # CTRex core selector + GVS variant
└── tests/                      # GoogleTest suite + R-exported fixtures
```

Scope notes (deliberate differences from the real-valued reference):

- Complex-only: the numeric core is hardcoded to `std::complex<double>` / `Eigen::MatrixXcd`.
- L-loop strategies: `SKIPL`, `STANDARD`, `HCONCAT` only.
- Solvers: CT-LARS only; GVS cEN/cIEN are realized via row augmentation (as in the R
  reference), not via dedicated elastic-net solvers.
- No screening/biobank variants, no memory mapping; solver warm starts are in-memory.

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

## License

GPL-3.0-only. See [LICENSE](LICENSE).
