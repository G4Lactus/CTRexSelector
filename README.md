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
│   ├── cutils/                 # types, logging, OpenMP shim, serialization,
│   │                           # seeded data/noise generation, 64-bit seeded dummies
│   ├── cmetrics/               # metrics of a selection (counts, FDP, TPP)
│   ├── cml_methods/            # complex scalers, Hermitian moments + coherence
│   │                           # distance, hclust/cutree, ridge, EN/IEN CCD (+CV),
│   │                           # SVD, PCA
│   ├── ctsolvers/              # terminating solvers: lars_based/ (CT-LARS, CT-ENet,
│   │                           # CT-IENet, augmented wrappers), omp_based/ (CT-OMP)
│   └── ctrex_selector_methods/ # CTRex core + GVS + dependency-aware (DA) selectors,
│                               # data normalizer, solver dispatch, experiment runner
├── demos/                      # demo_ctrex, demo_ctrex_da
└── tests/                      # GoogleTest suite + R-exported fixtures, install smoke test
tools/
└── check_line_length.py        # the ruler of 120 characters, a step of the CI
```

## Selectors

- **`CTRexSelector`** (`ctrex_core`) — the FDR-controlled base selector: K random
  experiments with dummies that match the columns of `X` (or with proper complex
  Gaussian ones, see [Data semantics](#data-semantics)), the T-loop / L-loop
  calibration (`LLoopStrategy::{SKIPL, STANDARD, HCONCAT}`), the estimator of the
  false discovery proportion (FDP) and the voting threshold. Every solver of the family below
  drives the experiments (`solver_type`, default CT-LARS), except the two
  CT-IENet variants, which need a group assignment (see `CTRexGVSSelector`).
  Greedy solvers get a T-loop stagnation stop (`tloop_stagnation_stop`, AUTO =
  on for CT-OMP).
- **`CTRexGVSSelector`** (`ctrex_gvs`) — grouped variable selection. Columns are
  clustered on the coherence distance `1 - |rho|` (`hc_linkage`, `corr_max`, or
  user `prior_groups`), the dummies are drawn cluster by cluster to match the
  clusters of `X` (or as proper complex Gaussian ones, see
  [Data semantics](#data-semantics)), and the penalty is realized inside the
  solver, which `solver_type` names on both tracks. The **EN**
  track runs the native CT-ENet (`CTENET`, the default) or its row-augmented
  wrapper (`CTENET_AUG`). The **IEN** track runs the native pathwise CT-IENet
  (`CTIENET`, which the default `CTENET` stands for there) or its group-augmented
  wrapper (`CTIENET_AUG`). The wrappers cross-check the paths of the natives.
  `lambda2` sets the grouping effect of the EN track. A large value makes the
  solver rank the variables by their correlation with the response, so the
  members of a group enter together, and 0 switches the effect off. The default
  of the EN track is the fixed value 3 for columns of norm 1, where the gain of
  grouping is reached. The rule `CV_1SE_CCD` of `GVSLambda2Method` takes the
  one-standard-error value of a cross-validated ridge regression over the scale
  of the response instead, and it reads `X` and `y` alone. The default of the IEN
  track is a two-dimensional cross-validation by cyclic coordinate descent (CCD)
  in the IEN geometry (`CV_1SE_IEN_CCD`, beside it `CV_MIN_IEN_CCD`).
  `get_lambda2_cv_diagnostics()` exposes the health record of a rule that ran, and
  `cv_seed` fixes the folds.
- **`CTRexDASelector`** (`ctrex_da`) — dependency-aware selection. Deflates each
  variable's selection frequency by a penalty derived from its correlated
  neighbors. The neighbor methods are `AR1` with a 2-D calibration and `BT`, `NN`
  and `PRIOR_GROUPS` with a 3-D `(T, V, rho)` calibration, where `PRIOR_GROUPS` is
  constrained sub-clustering within the user's groups. `AR1` compares a variable
  with a window of the column order. By default its width follows the mean
  coherence of neighboring columns, which does not depend on the phases of the
  columns, and a supplied `corr_coef` sets it instead. Two active variables inside
  one window can remove each other.
  `BT`, `NN` and `PRIOR_GROUPS` select the largest count among the cells whose
  estimated FDP is at most the target, a tie going to the highest voting level,
  then the highest `rho`, then the latest `T`. At a correlation of about 0.9
  within the groups and without independent predictors these three methods can
  exceed the target FDR (evidence from the real-valued reference). On a chain of
  columns whose correlation decays with their distance, for which `AR1` is made,
  `BT` and `NN` can exceed a small target as well.
  Deflation/FDP/selection math is real, only the correlation estimation is
  complex. Ward linkage is rejected here (its heights are not coherence
  distances).

## Terminating solvers (`ctsolvers`)

| Solver | Class | Notes |
| --- | --- | --- |
| CT-LARS | `CTSolverLARS` | complex LARS, rank-1 Cholesky updates, Kahan correlations; matches R `ctlars` |
| CT-ENet | `CTSolverENET` / `CTSolverENETAug` | complex LARS on the ridge-augmented system — native Gram modification / row-augmented wrapper |
| CT-IENet | `CTSolverIENET` / `CTSolverIENETAug` | complex LARS on the group-augmented system — native pathwise / Theorem-1 augmentation |
| CT-OMP | `CTSolverOMP` | complex orthogonal matching pursuit with an optional exchangeability-calibrated tie-break |

CT-ENet and CT-IENet are T-solvers that work as heuristics in the style of the
elastic net and of the informed elastic net. They are no solvers of these
criteria.

They are modifications of the original CT-ENet and CT-IENet. Those solvers were
derived from their real-valued counterparts, LARS-EN and the informed elastic net
with the LASSO modification, without the knowledge that the solution path loses
its piecewise linearity in the complex domain. There the exact path is curved
between two knots. A drop of a variable has no exact basis on it, so the drop was
removed. For the same reason the library has no LASSO variant that drops
variables.

The solvers follow the complex LARS path of the ridge-augmented system (CT-IENet
of the group-augmented one), on which variables only enter. From the second
active variable on, their points are in general not minimizers of the criterion.
Below the row bound, without ties and at the default tolerance, the coefficient
paths of the native and the augmented form agree up to rounding errors.

In the real case the exact path is piecewise linear, and the real-valued
counterparts follow it exactly, as the real-valued TRexSelector does.

One variable joins per step. Candidates whose correlation moduli are tied within
$2^{-32}$ all join at the same knot, with steps of length 0 between them, so the
order of tied columns does not change the path. A column that depends on the
active ones is refused by a rank test with a floor of $10^{-12}$. Both numbers are
constants of the library and no options.

A path ends at the level zero. It reaches that level where the active columns
fit the response, and where the data hold no further direction. The level counts
as zero when it is at most 100 times the tolerance of the solver, relative to
the first knot, so the units of the response change no step. A response without
noise can be fitted before a dummy joins, above all by few variables and without
a ridge. A random experiment whose path ends there has no vote, and the selector
warns when an experiment is left without a dummy. Under centering a response
without variation counts as zero, with a warning, and nothing is selected.

All solvers derive from `CTSolverBase` (in-place normalization of the caller's
matrices, warm starts, sparse beta-path storage with streaming aggregation in
the selector) and are created through one dispatch layer
(`CTSolverType`, `CTSolverParams`).

## Data semantics

The selectors operate on the caller's `X` **through an `Eigen::Map`**. The
columns are scaled in place at construction (`ScalingMode::L2` by default,
`ZSCORE`, or `NONE` for pre-scaled unit-L2 input) and restored at the end of
`select()`, at once when `select()` ends with an exception (the selector is then
retired), when a constructor throws after the scaling, or on destruction. A
process-wide buffer registry rejects a second live selector on the same buffer.
**Centering is opt-in** (`center = false` by default). It is the algebraic
statement of an unpenalized intercept, not data hygiene, and for no-intercept
designs (steering, Vandermonde and Fourier dictionaries) it would annihilate
constant atoms. `y` follows the same switch, and the caller's `y` is never
modified.

The dummies follow the means of the columns of `X`. Each dummy keeps a share of
the mean of its draw, and this share is the largest column mean of `X`, measured
against the mean of a random column of the same norm and at most 1. So centered
columns get centered dummies, whether the selector or the caller centered them,
and a dictionary whose atoms have small means lies in between. Random columns
get dummies as they are drawn, in full from about ten columns on, and so does a
dictionary that holds the constant atom or atoms close to it. The reason is a
constant offset in `y`. A column with a mean can correlate with the offset while
a centered dummy cannot, so centered dummies on random columns would then not
hold the target FDR. In contrast, a dummy with a mean that no column has would
enter first and cost the power.

In a dictionary with the constant atom, a source at that atom is such an offset.
The dummies as drawn treat it as a source at any other atom. Centered dummies
could not see it, which finds this one source more easily and can exceed the
target FDR on a dense grid.

An offset that stays in `y` acts as noise on columns that have the mean of a
random draw, and it costs power there. Columns with larger means of their own
meet the offset more than a dummy can, and the target FDR does not hold then.
Columns that carry a common mean also correlate with each other through it, and
these dummies do not repair that. A model with an intercept therefore needs
`center = true`. Without it, the constructor warns when the typical column or
the average over the columns shows a clear mean, and when columns with a mean
stand among a majority of centered ones. Means below the level of that warning
can already cost the target when `y` has an offset. The grouped selector and the
dependency-aware methods `BT` and `PRIOR_GROUPS` cluster on the coherence of the
columns that the solvers see, and the method `NN` takes its neighbors from it.
Under `center = true` these are the centered columns, so a mean that the columns
share forms no group.

Coherences that are equal in exact arithmetic, as those of the neighbors on a
uniform steering grid, differ in their last bits with the scaling mode and the
build. The grouped selector and the methods `BT`, `PRIOR_GROUPS` and `NN`
therefore take two coherence distances within $2^{-32}$ of each other as tied.
Among tied pairs the one with the smaller column indices merges first, all
merges of a tied level get one height, and a cut takes them together or not at
all. With Ward linkage the tolerance acts on the squared distances. The method
`NN` reads its thresholds with the same tolerance. The groups then do not follow
the last bit of a distance. The rule does not make a uniform grid a good case
for `BT` and `PRIOR_GROUPS`. With single linkage all merges have one height
there. Under `BT` all columns then form one group, under `PRIOR_GROUPS` every
prior group stays whole, and the selection can be empty. `select()` warns when
this happens.

The dummies also follow the way in which a column of `X` is complex. The count of
the dummies controls the false discoveries only when a dummy and a null column
enter on equal terms, and a real column and a proper complex dummy do not when
the response is real-valued in its noise or in its signal. What has to agree is
the circularity quotient of the column, which is the sum of the squares of its
centered entries over the sum of their squared moduli.

```math
q_j = \frac{\sum_{i=1}^{n} (x_{ij} - \bar{x}_j)^2}{\sum_{i=1}^{n} |x_{ij} - \bar{x}_j|^2}
```

It is 1 for a real column, -1 for a purely imaginary one and close to 0 for a
long proper column, whose real and imaginary parts are uncorrelated with equal
variances. By default (`DummyDistribution::matched()`) each dummy takes the
quotient of one column exactly and is random otherwise. The dummies go through the
columns in turn, so every column has the same number of them. A real-valued `X`
therefore gets real dummies, and proper columns get dummies that act like proper
complex Gaussian ones. A constant column has no pattern to take over, so its
dummy is a proper one, and so are all dummies of an `X` with fewer than three
rows. `DummyDistribution::complex_gaussian()` names the proper complex Gaussian
dummies of the published selector for every `X`. They enter on equal terms with
proper columns and not with others. With other columns the selector can exceed
the target FDR, and the far end is a real-valued `X` with real-valued noise,
where it does.

The grouped selector draws its dummies cluster by cluster, and a dummy cluster
stands on equal terms with its cluster only when it shares two matrices with it.
With the $m$ columns of a cluster, as the solvers see them, in the $n \times m$
matrix $X_c$, these are the covariance and the pseudo-covariance.

```math
S_c = \frac{X_c^{\mathsf{H}} X_c}{n - 1}, \qquad P_c = \frac{X_c^{\mathsf{T}} X_c}{n - 1}
```

The pseudo-covariance is for a cluster what the circularity quotient is for one
column, and for long proper columns it is small beside the covariance. By default
a cluster dummy is matched, which makes it a Gaussian draw with both matrices. It
is real for a real cluster, and for a proper cluster it acts like a proper complex
Gaussian draw. In contrast to a dummy of the other two selectors, which holds the
quotient of its column exactly, a cluster dummy has the two matrices on average,
and the norms of its columns vary from draw to draw. In the grouped selector
`DummyDistribution::complex_gaussian()` names the cluster dummies of the published
selector, which are proper and have the covariance alone. They stand on equal
terms with proper clusters. On other clusters they are too weak when the response
is real-valued in its noise or in its signal.

A matched cluster dummy follows `X` continuously, also where the columns of a
cluster depend on each other, as the neighboring atoms of a dense grid do. For
the same groups a seeded run therefore draws the same dummies on every platform
up to rounding. For a cluster with fewer than $n / 2$ columns the selector takes
a singular value decomposition (SVD) once per run, and `svd_method` names its
algorithm. The Jacobi SVD is the default. The divide-and-conquer SVD is faster
from about 20 columns in a cluster on, and at 400 columns it takes a fraction of
a second where the Jacobi SVD takes several seconds. In a build that links
Apple's Accelerate framework, a seeded run with the divide-and-conquer SVD can
differ in its last bits between two environments of a process, such as two
shells or two directories. A run that has to repeat bit for bit therefore keeps
the Jacobi SVD.

Matched dummies have limits. They do not follow a structure along the rows, such
as one scale or one phase per row or a correlation between the rows. A few
dominant rows, and heavy tails in `X` and in the noise together, also leave a
difference between a dummy and a null column. The columns whose quotients the
dummies take include the true variables, whose pattern can differ from that of
the null ones. True variables that are closer to proper than the null columns
then raise the FDP, and true variables that are closer to real-valued cost power.
The quotient describes the centered column, so a matched dummy takes no part of a
column mean either, and the paragraphs above on the means hold for it as they
are. Finally, the dummies are drawn one by one and do not follow the coherence
between the columns of a dense grid, which the dependency-aware and the grouped
selector treat.

The cluster dummies of the grouped selector have the same limits, with two
differences. They follow the coherence within their cluster, though not the one
between two clusters. Their matrices are not centered, so without `center = true`
a mean of the columns counts as a part of the covariance.

The grouped selector is made for orthogonal groups whose variables are all
active, and for a small group of active variables beside single active
variables. For data without groups, single variable selection with the plain
selector and CT-LARS or CT-OMP is the preferred way. The grouped selector has
three limits of its own, which hold with either kind of
cluster dummy. The target FDR counts variables, while a group enters as a whole.
A null column that shares a group with a true variable is selected with it, and
the FDP on variables can then lie far above the target. On a steering matrix a
source brings the neighboring atoms of its group in this way. A few large groups
enter as blocks, which the count of the dummies does not follow. With groups of
20 columns and more and a `lambda2` of 10 or more the selector can therefore
exceed the target FDR by a few points, while it kept the target at the default
of 3. With clusters, `LLoopStrategy::SKIPL` can exceed it as well.

Before anything is written to `X`, the constructor refuses with
`std::invalid_argument` an empty `X`, a `y` of another length, a non-finite
entry of `X` or `y` (real or imaginary part), a target FDR that is not a number
or lies outside [0, 1], and a dead column of `X`. A dead column is a zero
column, a column whose squared norm underflows or overflows, and under
centering a constant column, whose centered norm is at most sqrt(machine
epsilon) times its raw norm. The test holds no absolute tolerance, so it does
not depend on the units of the data. Non-finite correlation input throws before
it can reach the clustering.

The dummy seeding is 64-bit. The plain selector and T-Rex+DA derive every block
seed from the full user seed with `mix_seed64`, while T-Rex+GVS hands both halves
of it to a `std::seed_seq`. The solver tie-break seeds are derived from the
user seed as well, and the fold seed of the grouped selector's CV, unless
`cv_seed` is set, from its low 32 bits. Every draw goes through the
library's own distribution transforms over the standard engines
(`cutils/random/portable_distributions.hpp`: 53-bit uniforms,
Marsaglia-polar normals, unbiased index sampling, Fisher–Yates shuffles) —
`std::normal_distribution` and friends are implementation-defined, so a
seeded run would otherwise differ between Linux, macOS and Windows.

The K experiments run in sequence by default. With `parallel_rnd_experiments`
they run in parallel under OpenMP on `max_outer_threads` threads, while
`max_inner_threads` is the thread budget of the solvers and of the column
passes of a selector. Every budget is one thread by default, and a selection
does not depend on these options. An exception thrown inside the experiments
propagates to the caller.

## Scope notes (deliberate differences from the real-valued reference)

- Complex-only: the numeric core is hardcoded to `std::complex<double>` /
  `Eigen::MatrixXcd`.
- L-loop strategies `SKIPL`, `STANDARD`, `HCONCAT` only.
- No coordinate-descent solver family, no Tikhonov selector, no screening /
  biobank variants, no SPCA, no memory mapping; solver warm starts are
  in-memory.
- Dynamic tree cut is intentionally not supported (fixed-height cut only).
- Release builds use `-O3 -funroll-loops` and **no** `-ffast-math`: the selector's failure
  modes are diagnosed through NaN/Inf detection, which fast-math folds away.
  Bit-pattern classification helpers (`cutils/fp_classify`) remain the
  canonical NaN/Inf checks in headers, which a consumer may compile with
  fast-math flags of its own.
- The build is portable by default. `CTREX_PORTABLE_BUILD=OFF` (preset `release-native`) adds `-march=native` to
  every target of the build tree, and such a build cannot be installed. Eigen aligns its memory by that flag, so
  a library with it and a caller without it must not be mixed.

## Building

Requirements: CMake ≥ 3.26 (≥ 3.30 with MSVC), a C++20 compiler (macOS:
Homebrew LLVM for OpenMP), Eigen 5, cereal, GoogleTest. On macOS:

```sh
brew install llvm libomp eigen cereal googletest
```

Eigen 3.4 is refused at configure time. Where a system packages only Eigen 3.4, as Ubuntu 24.04 does, Eigen 5 is
installed from its release. The workflow `.github/workflows/cpp-tests.yml` holds the commands.

OpenMP is required as well, and the configure step stops with an error when the compiler has no OpenMP runtime. With
`-DCTREX_WITH_OPENMP=OFF` the library is built without OpenMP and runs on one thread.

Then:

```sh
cd cpp
cmake --preset release        # or: debug, release-native, asan-ubsan, tidy, release-libs, vcpkg-release
cmake --build build/release -j
ctest --test-dir build/release
```

Windows builds take their dependencies from the vcpkg manifest `cpp/vcpkg.json`, and the environment variable
`VCPKG_ROOT` names the folder of vcpkg. Visual Studio keeps several configurations in one build folder, so the build
preset and the test command name theirs:

```sh
cmake --preset vcpkg-release
cmake --build --preset vcpkg-release-build
ctest --test-dir build/vcpkg-release -C Release
```

The test programs need the OpenMP runtime of Visual Studio (`libomp140.x86_64.dll`) on the `PATH`. Continuous
integration builds and tests the library on Ubuntu, macOS and Windows
([cpp-tests.yml](.github/workflows/cpp-tests.yml)).

Demo (reproduces `Demo_ctrex.R`: n=1000, p=1500, 10 actives, SNR 2, tFDR 0.1):

```sh
./build/release/bin/demo_ctrex           # or: demo_ctrex n p actives snr tFDR seed
```

Dependency-aware demo. It runs the plain selector and T-Rex+DA with `BT` (with
CT-LARS, and with CT-OMP and the exchangeable tie band 0.25) on the same
strongly correlated design, n = 200 and p = 60 in 12 groups of 5, the first
member of 3 groups active, each shadow at a coherence of about 0.89 to its
active member, tFDR 0.2. Over the seeds 1 to 100 the plain selector exceeds
the target in 98 runs (mean FDP 0.48), while both T-Rex+DA variants hold it
(mean FDP 0.03). With CT-LARS T-Rex+DA pays in power, finding 57% of the active
members on average, and with CT-OMP it recovers the full support in 97 runs:

```sh
./build/release/bin/demo_ctrex_da        # or: demo_ctrex_da n p group_size active_groups tFDR seed
```

Install + consume from another CMake project:

```sh
cmake --preset local-install && cmake --build build/release-portable -j
cmake --install build/release-portable   # -> cpp/install
```

The headers go into the folder `include/CTRexSelector` of the install prefix. Every install empties this folder first,
so a header that has left the library does not stay behind. A folder of that name that this project did not write is
refused and kept. The script `cpp/tests/install_smoke/run_install_smoke.sh` checks the install of a build folder.

The `CMakeLists.txt` of the consumer holds these lines, and `-DCMAKE_PREFIX_PATH=<prefix>` names the install prefix:

```cmake
find_package(CTRexSelector REQUIRED)
target_link_libraries(my_app PRIVATE CTRexSelector::ctrex_selector_methods)
```

The target brings the header folder, so an include reads `#include <ctrex_selector_methods/ad/ctrex_core/ctrex.hpp>`.
The package looks for Eigen and cereal, and it asks for OpenMP and for a library of the Basic Linear Algebra
Subprograms (BLAS) only when CTRexSelector was built with them. It takes the BLAS vendor of that build, unless the
consumer sets `BLA_VENDOR`.

## Validation

The test suite combines property tests (LARS equi-correlation
invariant along the paths of CT-LARS, CT-ENet and CT-IENet,
native-vs-augmented path equivalence, warm start ≡ cold
start, least-squares convergence, FDR control on synthetic data, scaling-mode
invariance of the selections, seeding and tie-break properties, OpenMP
exception propagation) with **cross-language equivalence fixtures** exported
from the R reference packages (`cpp/tests/fixtures/generate_fixtures.R`):

- CT-LARS reproduces the R `ctlars` solution path (the active set order and the
  dummy count exactly, the β-history, the residual sum of squares and R² to a
  relative 1e-8),
- `scale_x`, `complex_cov`, coherence distance, complex ridge and
  `hclust`/`cutree` (single/complete/average/ward.D2) match R within
  tolerance,
- the FDP estimator (`Phi_prime_fun`, `fdp_hat`, `select_var_fun`) matches R
  to 1e-12 on the exported input.

The selectors deviate from the CTrex R code on purpose, as the real-valued
reference does. They cap Phi' at 1 and keep the FDP estimate in [0, 1]. They
count a step in Phi' only where the votes of the variables above 0.5 grow by more
than the rounding error of their two sums, while the R code tests that growth
against the machine epsilon. They take the largest count among the cells whose
estimated FDP is at most the target, a tie going to the highest voting level and
then to the latest `T`, and report `v_thresh` exactly 1 when no cell meets the
target. Their voting grid is the one of the T-Rex paper, point i being the one
division (K + 2i) / (2K) while below 1.
It lacks the closing level 1 - eps (eps the machine epsilon) that the R grid
`seq(0.5, 1 - eps, by = 1 / K)` carries for an even K.

Solvers without an R original are validated by the conditions of their path.
CT-ENet and CT-IENet are checked against the complex LARS path of their
augmented system and by the agreement of the native and the augmented form.
CT-OMP is checked by its optimality conditions and by exact degeneration to the
real-valued case.

## Python package

[Python/CTRexSelector](Python/CTRexSelector/) wraps the C++ core with pybind11
(`pip install .` from that directory; `import ctrex_selector`). It exposes the
three selectors, the full solver family, the complex ml methods, and the
data-generation/metric utilities, with type stubs and a pytest suite.
Wheels for Linux/macOS/Windows are built by
[python-wheels.yml](.github/workflows/python-wheels.yml) (cibuildwheel; every
wheel must pass the test suite). See the package
[README](Python/CTRexSelector/README.md) for details.

Simulation studies and further demos live in the companion repository
`CTRex_Examples` (C++ and Python legs).

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).
