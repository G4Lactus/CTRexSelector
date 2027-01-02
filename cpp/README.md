# CTRexSelector, the C++ library

**The C++20 core of the complex-valued Terminating-Random Experiments (CT-Rex) selector.**

The library holds three selectors, which aim to control the false discovery rate (FDR), and the terminating solvers that
run inside them. The [README of the repository](../README.md) explains the method. This one covers how the library is
built, installed and used, and the [guide](#guide) treats each part in detail.

---

## Quick start

This program draws synthetic data and selects variables at a target FDR of 0.1.

```cpp
#include <iostream>

#include <ctrex_selector_methods/ad/ctrex_core/ctrex.hpp>
#include <cutils/datageneration/utils_datagen.hpp>

namespace tc = ctrex::ctrex_selector_methods::ad::ctrex_core;
namespace datagen = ctrex::utils::datageneration::datagen;

int main() {
    // Synthetic data: 300 rows, 500 columns, seed 42
    auto data = datagen::generate_data(300, 500, 42);
    Eigen::Map<ctrex::ct::MatrixXcd> X(data.X.data(), data.X.rows(), data.X.cols());
    Eigen::Map<ctrex::ct::VectorXcd> y(data.y.data(), data.y.size());

    tc::CTRexControl control;
    control.seed = 42;
    control.verbose = false;
    tc::CTRexSelector selector(X, y, 0.1, control);  // target FDR 0.1
    const tc::CTRexResult result = selector.select();

    for (const std::size_t j : result.selected_indices) { std::cout << j << " "; }  // 0-based
    std::cout << "\n";
}
```

* The target FDR is the third argument and has no default. The control holds every other setting, and without a control
  the defaults hold.
* A selector runs once. It scales the columns of `X` in place and restores them when `select()` ends, so `X` is not
  copied.
* The other two selectors work in the same way with a control of their own.

---

## Requirements

| Software                                | Remark                                                                 |
| --------------------------------------- | ---------------------------------------------------------------------- |
| CMake 3.26                              | 3.30 with Visual Studio                                                |
| A C++20 compiler                        | Homebrew LLVM on macOS, for its OpenMP runtime                         |
| Eigen 5                                 | Eigen 3.4 is refused at configure time                                 |
| Open Multi-Processing (OpenMP)          | required, unless `-DCTREX_WITH_OPENMP=OFF` is set                      |
| Basic Linear Algebra Subprograms (BLAS) | Accelerate on macOS, OpenBLAS on Linux, not used on Windows by default |
| cereal                                  | writes the files of a solver                                           |
| GoogleTest                              | for the tests                                                          |

On macOS one command installs them:

```sh
brew install llvm libomp eigen cereal googletest
```

Ubuntu 24.04 packages only Eigen 3.4, so Eigen 5 is installed from its release there. OpenBLAS is the package
`libopenblas-dev`. The workflow [cpp-tests.yml](../.github/workflows/cpp-tests.yml) holds all commands for Linux.

---

## Building

```sh
cd cpp
cmake --preset release
cmake --build build/release -j 4
ctest --test-dir build/release
```

Further presets are `debug`, `release-native` (tuned to this machine), `release-libs` (no tests and no demos),
`asan-ubsan` (with sanitizers) and `tidy` (with clang-tidy). An option goes behind the preset, as in
`cmake --preset release -DCTREX_USE_BLAS=OFF`.

| Option                 | Default                | Meaning                                                       |
| ---------------------- | ---------------------- | ------------------------------------------------------------- |
| `CTREX_USE_BLAS`       | `ON`, `OFF` on Windows | products of Eigen run in a BLAS library                       |
| `CTREX_WITH_OPENMP`    | `ON`                   | parallel regions, `OFF` gives a library with one thread       |
| `CTREX_PORTABLE_BUILD` | `ON`                   | `OFF` tunes the build to this machine and refuses its install |
| `CTREX_BUILD_TESTS`    | `ON`                   | builds the tests, which need GoogleTest                       |
| `CTREX_BUILD_DEMOS`    | `ON`                   | builds the two demos                                          |

With GCC and Clang a release build uses `-O3 -funroll-loops` and no `-ffast-math`, because the library checks for values
that are infinite or not a number, and fast-math removes these checks. A build with `CTREX_PORTABLE_BUILD=OFF` adds
`-march=native` to every target. Eigen aligns its memory by that flag, so such a library must not be mixed with a
program built without it.

### Windows

The dependencies come from the manifest `vcpkg.json`, and the environment variable `VCPKG_ROOT` names the folder of
vcpkg. Visual Studio keeps several configurations in one build folder, so the build and the test command name the one
they mean:

```sh
cmake --preset vcpkg-release
cmake --build --preset vcpkg-release-build
ctest --test-dir build/vcpkg-release -C Release
```

The test programs need the OpenMP runtime of Visual Studio (`libomp140.x86_64.dll`) on the `PATH`.

---

## Using the library in a project

```sh
cmake --preset local-install && cmake --build build/release-portable -j 4
cmake --install build/release-portable   # -> cpp/install
```

The `CMakeLists.txt` of the project then holds two lines, and `-DCMAKE_PREFIX_PATH=<prefix>` names the install prefix.

```cmake
find_package(CTRexSelector REQUIRED)
target_link_libraries(my_app PRIVATE CTRexSelector::ctrex_selector_methods)
```

The target brings the include folder, Eigen and cereal. It asks for OpenMP and for a BLAS library only when
CTRexSelector was built with them, and then for the BLAS vendor of that build unless `BLA_VENDOR` is set.

Every install empties the folder `include/CTRexSelector` of the prefix first, so no header of an older version stays
behind. A folder of that name that this project did not write is refused and kept.

---

## What the library provides

### Selectors (`src/ctrex_selector_methods/`)

| Selector           | Task                                                                 | Control           |
| ------------------ | -------------------------------------------------------------------- | ----------------- |
| `CTRexSelector`    | selects single variables                                             | `CTRexControl`    |
| `CTRexGVSSelector` | grouped variable selection (GVS) for groups that are active together | `CTRexGVSControl` |
| `CTRexDASelector`  | dependency-aware (DA) selection of one variable per group, a trial   | `CTRexDAControl`  |

### Terminating solvers (`src/ctsolvers/`)

A terminating solver runs on the columns of `X` beside the dummies and stops when a given number of dummies is active.
Every selector runs on one of these solvers, and each of them can also be used [on its
own](docs/pages/05-ctsolvers.md#a-solver-without-a-selector).

| Solver   | Complex terminating form of                    | Class                               |
| -------- | ---------------------------------------------- | ----------------------------------- |
| CT-LARS  | least angle regression (LARS), the default     | `CTSolverLARS`                      |
| CT-ENet  | the elastic net, a CT-LARS path with a ridge   | `CTSolverENET`, `CTSolverENETAug`   |
| CT-IENet | the informed elastic net, with a group penalty | `CTSolverIENET`, `CTSolverIENETAug` |
| CT-OMP   | orthogonal matching pursuit (OMP)              | `CTSolverOMP`                       |

### Machine learning methods and metrics (`src/cml_methods/`, `src/cmetrics/`)

| Header                              | Names                                         | Content                      |
| ----------------------------------- | --------------------------------------------- | ---------------------------- |
| `scaler_methods/z_score_scaler.hpp` | `ZScoreScaler`                                | columns of unit deviation    |
| `scaler_methods/lp_norm_scaler.hpp` | `LpNormScaler`                                | columns of L1 or L2 norm 1   |
| `scaler_methods/complex_scaler.hpp` | `center_y_inplace`                            | centering of a response      |
| `stats/complex_moments.hpp`         | `complex_covariance`, `corr_distance_matrix`  | moments, coherence distance  |
| `agglomerative_cluster.hpp`         | `agglomerative_cluster`, `cut_tree_by_height` | hierarchical clustering      |
| `ridge_regression/ridge.hpp`        | `Ridge`                                       | ridge regression             |
| `model_selection/enet_cv_ccd.hpp`   | `ElasticNet`                                  | elastic net                  |
| `model_selection/ienet_cv_ccd.hpp`  | `InformedElasticNet`                          | informed elastic net         |
| `svd/svd.hpp`                       | `SVD`                                         | singular value decomposition |
| `pca/pca.hpp`                       | `PCA`                                         | principal component analysis |
| `cmetrics/metrics.hpp`              | `fdp`, `tpp`, `precision`, `f1`, `summary`    | metrics of a selection       |

The paths in the table start at `src/cml_methods/`, and the one of the metrics starts at `src/`. The clustering header
lies in `clustering/hierarchical/agglomerative/`. The namespaces are `ctrex::ml_methods` and `ctrex::metrics`, without
the leading c of the folders.

The two elastic nets run a cyclic coordinate descent, and the classes `ElasticNetCV` and `InformedElasticNetCV` choose
their penalty by cross-validation. `agglomerative_cluster` offers single, complete, average and Ward linkage and the
weighted pair group method with arithmetic mean (WPGMA). The metrics compare a selection with the true support, and
`summary` returns the counts and the rates in one pass. The F1 score is the harmonic mean of the precision and the
share of the active variables that are found.

### Utilities (`src/cutils/`)

Synthetic data, seeded dummies, portable random draws, the thread budget, the logger and the checks for values that are
not finite. The namespace is `ctrex::utils`. The matrix and vector types of the library are in `ctrex::utils::types`,
and `ctrex::ct` is the short name of that namespace, as in `ctrex::ct::MatrixXcd`.

---

## Guide

| Page                                                     | Content                                        |
| -------------------------------------------------------- | ---------------------------------------------- |
| [The selector](docs/pages/01-ctrex-selector.md)          | calibration, settings, results, seeds          |
| [Grouped variable selection](docs/pages/02-ctrex-gvs.md) | when to use it, two tracks, `lambda2`          |
| [Dependency-aware selection](docs/pages/03-ctrex-da.md)  | neighbor methods, limits, nearly equal columns |
| [Data and dummies](docs/pages/04-data-and-dummies.md)    | scaling, centering, checks, matched dummies    |
| [Terminating solvers](docs/pages/05-ctsolvers.md)        | what each solver computes, ties, options       |

---

## Demos

`demo_ctrex` selects from 1,500 variables with 1,000 observations, 10 active variables, a signal-to-noise ratio of 2 and
a target FDR of 0.1.

```sh
./build/release/bin/demo_ctrex           # or: demo_ctrex n p n_actives snr tFDR seed
```

`demo_ctrex_da` compares the plain selector with the dependency-aware one on a strongly correlated design. The design
has 200 rows and 60 columns in 12 groups of 5. In 3 of the groups the first column is active, and the other 4 have a
coherence of about 0.89 to it. The target FDR is 0.2.

```sh
./build/release/bin/demo_ctrex_da        # or: demo_ctrex_da n p group_size n_active_groups tFDR seed
```

Over the seeds 1 to 100 the false discovery proportion (FDP) of the plain selector is 0.48 on average and above the
target in 98 runs. With the dependency-aware selector it is 0.03. That selector finds 57% of the active variables with
CT-LARS, and with CT-OMP it finds all of them in 97 runs.

---

## Tests

The suite combines property tests with tests against a second computation. The property tests cover the equal
correlations along a path, the agreement of the native solvers with their wrappers, the equality of a warm and a cold
start, FDR control on synthetic data, the same selections under both scaling modes, seeds, ties and exceptions.

A second computation follows the definition of a quantity in the test itself. It covers every step of the path of
CT-LARS, the scaling of the columns, the clustering, the FDP estimate with the selection on the whole voting grid, and
its jackknife. The linkage WPGMA is compared with numbers of the function `hclust` in R. CT-ENet and CT-IENet are
checked against the path of CT-LARS on their augmented system, and CT-OMP against a plain computation of its steps, on
complex-valued and on real-valued data. Continuous integration runs the suite on Ubuntu, macOS and Windows. The script
`tests/install_smoke/run_install_smoke.sh` installs a build into a temporary folder and compiles small programs against
it.

---

## Differences from the real-valued library

The library follows the architecture of the real-valued [TRexSelector](https://github.com/trexselector/TRexSelector) and
differs from it on purpose in these points:

* The numbers are `std::complex<double>` throughout. Real-valued data are passed as complex numbers.
* The number of dummies is calibrated by the strategies `SKIPL`, `STANDARD` and `HCONCAT` alone.
* There is no screening selector, no biobank selector, no Tikhonov selector, no sparse principal component analysis and
  no memory mapping.
* The terminating solvers are the four above. The real-valued library has more of them, such as further forms of
  matching pursuit and of forward selection.
* A solver does not report its memory, no check of the memory precedes a $p \times p$ matrix, the elastic net has no
  engine for little memory, and there are no information criteria of a selection.
* The selectors keep the solvers of their experiments in memory. Only a solver without a selector can be saved to a
  file.

---

## License

GPL-3.0-or-later. See [LICENSE](../LICENSE).
