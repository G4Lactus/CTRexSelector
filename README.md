# CTRexSelector

CTRexSelector is the C++ implementation of the **complex-valued Terminating-Random Experiments (T-Rex) selector**. It
is made for variable selection under control of the false discovery rate (FDR) in high-dimensional complex-valued
linear regression, as it arises in array signal processing, direction-of-arrival estimation, and spectral and
Fourier-dictionary models. A Python package stands on top of the library.

The version is 0.1.0, and nothing is released yet. There is no package on the Python Package Index (PyPI), so the
library and the Python package are built from this repository.

The library is written in C++20 and runs on Linux, macOS and Windows. The Python package `CTRexSelector` needs
Python 3.10 or later, and its wheels are built for manylinux x86_64, macOS arm64 (macOS 15 or later) and Windows x64.
The complex-valued selector is pursued in C++ and Python only.

The project mirrors the architecture of the real-valued
[TRexSelector C++ project](https://github.com/trexselector/TRexSelector). The complex math of the least angle
regression (LARS) follows Graff et al., *"Reduced-order modeling using dynamic mode decomposition and least angle
regression"* (LARS4DMD), Section III, with Hermitian inner products $\langle p, q \rangle = p^{\mathsf{H}} q$, the
phase alignment by the complex signum $\mathrm{sgn}(z) = z / |z|$ and the closed-form complex step size. The solvers
beyond the complex terminating LARS (CT-LARS) were ported from the real-valued C++ project, with the complex math
derived alongside.

## Layout

```text
Python/
└── CTRexSelector/              # pybind11 Python package (import ctrex_selector)
cpp/
├── CMakeLists.txt              # C++20, Eigen + OpenMP + cereal, GoogleTest tests
├── cmake/                      # compiler options, package config template
├── src/
│   ├── cutils/                 # types, logging, OpenMP shim, serialization,
│   │                           # seeded data/noise generation, 64-bit seeded dummies,
│   │                           # portable random draws, NaN checks, buffer registry,
│   │                           # number texts, version
│   ├── cmetrics/               # metrics of a selection (counts, FDP, TPP, F1, summary)
│   ├── cml_methods/            # complex scalers, Hermitian moments + coherence
│   │                           # distance, hclust/cutree, ridge, EN/IEN CCD (+CV),
│   │                           # SVD, PCA
│   ├── ctsolvers/              # terminating solvers: lars_based/ (CT-LARS, CT-ENet,
│   │                           # CT-IENet, augmented wrappers), omp_based/ (CT-OMP)
│   └── ctrex_selector_methods/ # CTRex core + GVS + dependency-aware (DA) selectors,
│                               # data normalizer, solver dispatch, experiment runner
├── demos/                      # demo_ctrex, demo_ctrex_da
└── tests/                      # GoogleTest suite, install smoke test
tools/
└── check_line_length.py        # the ruler of 120 characters, a step of the CI
```

## Quick start

This program draws synthetic data and selects variables at a target FDR of 0.1. The section [Building](#building) says
how the library is built, installed and linked.

```cpp
#include <iostream>

#include <ctrex_selector_methods/ad/ctrex_core/ctrex.hpp>
#include <cutils/datageneration/utils_datagen.hpp>

namespace core = ctrex::ctrex_selector_methods::ad::ctrex_core;
namespace datagen = ctrex::cutils::datageneration::datagen;

int main() {
    // Synthetic data: 300 rows, 500 columns, seed 42
    auto data = datagen::generate_ccg_data(300, 500, 42);
    Eigen::Map<Eigen::MatrixXcd> X(data.X.data(), data.X.rows(), data.X.cols());
    Eigen::Map<Eigen::VectorXcd> y(data.y.data(), data.y.size());

    core::CTRexControl control;
    control.seed = 42;
    control.verbose = false;
    core::CTRexSelector selector(X, y, 0.1, control);  // target FDR 0.1
    const core::CTRexResult result = selector.select();

    for (const std::size_t j : result.selected_indices) { std::cout << j << " "; }  // 0-based
    std::cout << "\n";
}
```

The target FDR is the third argument and has no default. The control holds every other setting, and a control that is
left out stands for the defaults. A selector runs once. The other two selectors work in the same way with a control of
their own.

## Selectors

* **`CTRexSelector`** (`ctrex_core`) is the base selector with FDR control. It runs $K$ random
  experiments with dummies that match the columns of `X` (or with proper complex
  Gaussian ones, see [Data semantics](#data-semantics)). The L-loop calibrates the number of
  dummies (`LLoopStrategy::{SKIPL, STANDARD, HCONCAT}`), the T-loop raises the number of dummies that
  may join, and the estimate of the false discovery proportion (FDP) sets the voting threshold.
  Every solver of the family below can drive the experiments (`solver_type`, default CT-LARS), except the two
  solvers of the complex terminating informed elastic net (CT-IENet), which need a group assignment.
  With the complex terminating orthogonal matching pursuit (CT-OMP) the T-loop also stops when the selection does not
  grow any more (`tloop_stagnation_stop`). With `SKIPL`, a `max_dummy_multiplier` of 10 or more, a path solver and no
  stagnation stop, the FDR can exceed its target (with CT-LARS, $n = 300$, $p = 100$ and a target of 0.1 the mean FDP
  over 200 data sets is 0.115), and the selector warns.
* **`CTRexGVSSelector`** (`ctrex_gvs`) is the selector for grouped variable selection (GVS). Columns are
  clustered on the coherence distance $1 - |\rho|$ (`hc_linkage`, `corr_max`, or
  user `prior_groups`), the dummies are drawn cluster by cluster to match the
  clusters of `X` (or as proper complex Gaussian ones, see
  [Data semantics](#data-semantics)), and the penalty is realized inside the
  solver, which `solver_type` names on both tracks. The linkage is single, complete, average or the weighted pair group
  method with arithmetic mean (WPGMA). Ward linkage is refused, because its heights are not coherence distances and
  `corr_max` has no meaning on them.
  Single linkage joins columns through a chain of coherent neighbors, so the default `corr_max` of 0.5 puts all 180
  columns of a steering dictionary with 64 sensors and a grid of one degree into one group.
  The track of the elastic net (EN) is the default and the one to use. It runs the native solver of the complex
  terminating elastic net (CT-ENet, `CTENET`, the default) or its row-augmented wrapper (`CTENET_AUG`). The track of the
  informed elastic net (IEN) is the published method. It runs the native pathwise CT-IENet
  (`CTIENET`, which the default `CTENET` stands for there) or its group-augmented
  wrapper (`CTIENET_AUG`). The wrappers cross-check the paths of the natives.
  `lambda2` is the weight of the penalty, and its default is the fixed value 3 for columns of norm 1 on both tracks. On
  the EN track it sets the grouping effect. A large value makes the solver rank the variables by their correlation with
  the response, so the members of a group enter together, and 0 switches the effect off. On the IEN track the power
  falls with `lambda2` (see
  [The two tracks of the grouped selector](#the-two-tracks-of-the-grouped-selector)).
* **`CTRexDASelector`** (`ctrex_da`) is the dependency-aware (DA) selector. T-Rex+DA is a heuristic and a trial in the
  complex library, made for one active variable per group, with evidence from real-valued studies. It was ported from
  the real-valued C++ project. It deflates the selection frequency of each variable by a penalty derived from its
  correlated neighbors. The neighbor methods are `AR1` with a 2-D calibration and `BT`, `NN`
  and `PRIOR_GROUPS` with a 3-D $(T, V, \rho)$ calibration, where `PRIOR_GROUPS` is
  constrained sub-clustering within the user's groups. `AR1` compares a variable
  with a window of the column order. By default its width follows the mean
  coherence of neighboring columns, which does not depend on the phases of the
  columns, and a supplied `corr_coef` sets it instead. Two active variables inside
  one window can remove each other.
  `BT`, `NN` and `PRIOR_GROUPS` select the largest count among the cells whose
  estimated FDP is at most the target, a tie going to the highest voting level,
  then the highest $\rho$, then the latest $T$. At a correlation of about 0.9
  within the groups and without independent predictors these three methods can
  exceed the target FDR (evidence from the real-valued reference). On a chain of
  columns whose correlation decays with their distance, for which `AR1` is made,
  `BT` and `NN` can exceed a small target as well. `NN` can also exceed it on groups at a
  correlation of about 0.8 with weak signals. With $n = 60$, $p = 150$ and a target of 0.1 its mean FDP
  over 100 complex-valued data sets is 0.18 with CT-LARS and 0.21 with CT-OMP.
  CT-OMP picks the same member of a correlated group in most experiments, and the penalty then has no spread of votes to
  read. A `CTRexDAControl` therefore sets the exchangeable tie band of CT-OMP to 0.25, which draws one of the members
  that the data cannot tell apart, and `solver_params.exch_tie_alpha = 0` switches it off. The default solver CT-LARS
  does not read the band. Of exact copies of a column, also with another phase, both solvers draw one in every
  experiment, with and without the band. The copies of an active column then share the votes and usually none of them
  is selected, because the data cannot tell which one is active. For two columns with a coherence of about 0.99 and
  more that are no exact copies, the data can hardly tell it either, and the wrong one can be selected. `BT`, `NN` and
  `PRIOR_GROUPS` warn about such a pair. The usual causes are a duplicated column and a steering dictionary whose grid
  is finer than the array can resolve.
  The band was measured for `BT` in proper complex data with groups of 5 columns at a coherence of 0.9, a target of 0.1
  and 200 data sets. With $n = 100$ and $p = 300$ the mean FDP is 0.19 without the band and 0.06 with it, while the
  share of the active variables that are found falls from 0.72 to 0.53. With $n = 300$ and $p = 100$ the target holds
  either way.
  Deflation/FDP/selection math is real, only the correlation estimation is
  complex. Ward linkage is rejected here as well (its heights are not coherence
  distances).

### The two tracks of the grouped selector

The IEN track is the published method, the informed elastic net (see [References](#references)). Its group penalty acts
on the mean of the coefficients of a group. It is the group-mean part of the ridge penalty of the elastic net, without
the part that pulls the members of a group together. Where the coefficients of a group are alike, it penalizes the
direction that carries the signal, so the informed elastic net loses power on such groups. In the complex domain the
mean depends on the phases of the columns. The track is kept to document the published method and to reproduce its
results.

At a `lambda2` of 0 the two tracks are the same. From there the power of the EN track rises up to the default and stays
about there, while the power of the IEN track falls. The EN track is therefore the one to use. The table shows the
averages of the FDP and of the true positive proportion (TPP) over 400 simulated data sets. Each data set has 100 rows
and 16 groups of 5 columns with a correlation of 0.8 within the groups. All variables of 4 groups are active, the
signal-to-noise ratio is 2, and the target FDR is 0.2.

| `lambda2`   | FDP, EN | TPP, EN | FDP, IEN | TPP, IEN |
| ----------- | ------- | ------- | -------- | -------- |
| 0           | 0.115   | 0.552   | 0.115    | 0.552    |
| 1           | 0.152   | 0.813   | 0.070    | 0.462    |
| 3 (default) | 0.156   | 0.854   | 0.022    | 0.342    |
| 1,000,000   | 0.152   | 0.841   | 0.001    | 0.136    |

Three rules of `GVSLambda2Method` are options that choose `lambda2` from the data. `CV_1SE_CCD` cross-validates a ridge
regression of the response on `X` and takes its one-standard-error value. The response is divided by its root mean
square first, so the rule does not depend on the units of `y`. It is made for the EN track. `CV_1SE_IEN_CCD` and
`CV_MIN_IEN_CCD` run on the IEN track alone. They cross-validate the criterion of the informed elastic net over a grid
of `lambda2`, with the best second penalty for each value, and take the one-standard-error value and the minimum. Their
picks follow the units of `y`. There `cv_dfmax_ratio` caps the number of nonzero coefficients as a share of the rows of
the smallest training fold. Every rule fits an intercept exactly when `center = true`, as the solver does.

`get_lambda2_cv_diagnostics()` returns the record of a rule that ran, which says where the value lies on the grid of the
rule. `select()` warns when the value comes from an edge of the search, because it is then no optimum of the
cross-validation, and uses it as it is. It also warns when fits of the cross-validation stopped without convergence.

### Settings

The fields of `CTRexControl` hold for all three selectors. The target FDR is no field, because it is the third
argument of the constructor.

| Field                      | Default     | Meaning                                                                 |
| -------------------------- | ----------- | ----------------------------------------------------------------------- |
| `K`                        | 20          | number of random experiments, at least 2                                |
| `max_dummy_multiplier`     | 10          | largest number of dummies as a multiple of the $p$ columns of `X`       |
| `use_max_T_stop`           | `true`      | caps `T_stop` at half of the $n$ rows of `X`, rounded up                |
| `opt_thresh`               | 0.75        | voting level at which the L-loop reads the FDP estimate, in $[0, 1]$    |
| `dummy_distribution`       | `matched()` | kind of the dummies, see [Matched dummies](#matched-dummies)            |
| `lloop_strategy`           | `STANDARD`  | new dummies per step, `HCONCAT` adds to them, `SKIPL` takes the maximum |
| `parallel_rnd_experiments` | `false`     | runs the experiments in parallel, see [Threads](#threads)               |
| `max_outer_threads`        | 1           | threads of the parallel experiments                                     |
| `max_inner_threads`        | 1           | threads of a solver and of the column passes of the selector            |
| `center`                   | `false`     | centers `X` and the selector's copy of `y`, for an intercept            |
| `scaling_mode`             | `L2`        | scaling of the columns, see [Scaling modes](#scaling-modes-and-lambda2) |
| `solver_type`              | `CTLARS`    | solver of the experiments, `CTENET` in a `CTRexGVSControl`              |
| `solver_params`            | see below   | `lambda2`, `tol`, `exch_tie_alpha` and `exch_tie_floor` of the solver   |
| `tloop_stagnation_stop`    | automatic   | stops a T-loop without growth, on for CT-OMP alone                      |
| `tloop_max_stagnant_steps` | 5           | number of steps without growth before this stop                         |
| `seed`                     | -1          | 0 or more repeats a run, a negative one draws from the hardware         |
| `verbose`                  | `true`      | prints the progress                                                     |

The parameters in `solver_params` have the defaults of a
[solver without a selector](#a-solver-without-a-selector). In a `CTRexDAControl` alone `exch_tie_alpha` is 0.25, and a
caller who replaces its `solver_params` as a whole sets 0 again.

The progress lines are on by default. The warnings do not follow `verbose`, and
`ctrex::cutils::logging::set_warnings_enabled(false)` switches them off for the whole process.

A `CTRexGVSControl` adds these fields. T-Rex+GVS reads only `tol` of the `solver_params`, and its `lambda2` is the
one of this table.

| Field            | Default  | Meaning                                                                        |
| ---------------- | -------- | ------------------------------------------------------------------------------ |
| `gvs_type`       | `EN`     | track of the penalty, `EN` or `IEN`                                            |
| `prior_groups`   | empty    | group of each column, numbered from 0 without gaps, in place of the clustering |
| `group_labels`   | empty    | names of the groups of `prior_groups`                                          |
| `hc_linkage`     | `SINGLE` | linkage of the clustering                                                      |
| `corr_max`       | 0.5      | coherence at which the clustering is cut, in $(0, 1)$                          |
| `lambda2`        | -1       | penalty for columns of norm 1, a negative value leaves it to `lambda2_method`  |
| `lambda2_method` | `AUTO`   | rule for `lambda2`, `AUTO` names none and stands for the fixed value 3         |
| `cv_epsilon`     | 0.001    | smallest value of the grid of `CV_1SE_CCD` over the largest one, in $(0, 1)$   |
| `cv_n_lambda`    | 100      | number of values on the grid of `CV_1SE_CCD`, at least 2                       |
| `cv_n_folds`     | 10       | folds of the cross-validation of every rule, 2 folds need 4 rows               |
| `cv_n_lambda2`   | 100      | number of values of `lambda2` in the two IEN rules, at least 2                 |
| `cv_n_lambda1`   | 40       | number of values of the second penalty in these two rules, at least 2          |
| `cv_dfmax_ratio` | 0.8      | cap of the nonzero coefficients in these two rules, 0 or less for none         |
| `cv_seed`        | -1       | seed of the folds by its low 32 bits, a negative one derives it from `seed`    |
| `svd_method`     | `JACOBI` | algorithm of the decomposition behind the [cluster dummies](#cluster-dummies)  |

A `CTRexDAControl` adds these fields.

| Field            | Default   | Meaning                                                                    |
| ---------------- | --------- | -------------------------------------------------------------------------- |
| `da_method`      | `BT`      | neighbor method, `PRIOR_GROUPS` takes its place when `prior_groups` is set |
| `corr_coef`      | estimated | correlation of neighboring columns for `AR1`, in $[-1, 1]$                 |
| `rho_thresh_da`  | 0.02      | smallest correlation inside the window of `AR1`, in $[0, 1)$               |
| `hc_linkage`     | `SINGLE`  | linkage of the clustering of `BT` and `PRIOR_GROUPS`                       |
| `hc_grid_length` | 0         | values of $\rho$ for `BT`, `NN` and `PRIOR_GROUPS`, 0 is $\min(20, p)$     |
| `prior_groups`   | empty     | group labels of the $p$ columns, one list per level                        |

### Results

`select()` returns a `CTRexResult`, and `get_result()` returns it again afterwards. Every field also has a getter, such
as `get_selected_indices()`, and `can_select()` tells whether the selector can still run. A cell is a pair of a
stopping time $T$, which is a number of dummies, and a voting level.

| Field                | Type   | Meaning                                                                |
| -------------------- | ------ | ---------------------------------------------------------------------- |
| `selected_indices`   | list   | 0-based indices of the selected variables, ascending                   |
| `selected_var`       | vector | 1 for a selected variable and 0 for every other one                    |
| `v_thresh`           | number | voting level of the selection, 1 when no cell meets the target         |
| `T_star`             | number | stopping time of the selection, 0 when no cell meets the target        |
| `T_stop`             | number | last stopping time of the T-loop                                       |
| `num_dummies`        | number | number of dummies in each experiment                                   |
| `dummy_multiplier_L` | number | number of dummies as a multiple of $p$                                 |
| `voting_grid`        | vector | voting levels, ascending                                               |
| `Phi_mat`            | matrix | share of the experiments that hold a variable, one row per $T$         |
| `Phi_prime`          | vector | deflated shares $\Phi'$ at `T_stop`, from which the FDP is estimated   |
| `FDP_hat_mat`        | matrix | estimated FDP of every cell, one row per $T$                           |
| `sd_FDP_hat`         | number | standard error of the estimated FDP of the selection                   |
| `mean_FDP_hat`       | number | jackknife mean of this estimate, which only shows its bias             |
| `R_mat`              | matrix | number of selected variables per cell, without the last $T$ of several |

Every `select()` also runs a jackknife over the $K$ experiments, which leaves out one of them at a time. The estimate of
the FDP stays the one in `FDP_hat_mat`, `sd_FDP_hat` is its standard error, and `mean_FDP_hat` only shows its bias. Over
16 designs `sd_FDP_hat` was 0.95 to 1.18 times the true spread of the estimate. The estimate lies in $[0, 1]$, so a
standard error above 1/2 says that it is not reliable.

For the other two selectors `get_result()` returns a `CTRexGVSResult` or a `CTRexDAResult`, which adds the fields of the
next table.

| Result           | Field                    | Meaning                                                       |
| ---------------- | ------------------------ | ------------------------------------------------------------- |
| `CTRexGVSResult` | `lambda2_used`           | `lambda2` of the run, for columns of norm 1 in every mode     |
| `CTRexGVSResult` | `lambda2_cv_diagnostics` | record of the rule that chose it                              |
| `CTRexGVSResult` | `gvs_type`               | track of the run                                              |
| `CTRexGVSResult` | `num_groups`             | number of groups                                              |
| `CTRexGVSResult` | `assigned_groups`        | group of each column, numbered from 0                         |
| `CTRexGVSResult` | `group_labels`           | names of the groups, as supplied                              |
| `CTRexGVSResult` | `hc_linkage_used`        | linkage, `mcquitty` for WPGMA and `prior` for supplied groups |
| `CTRexDAResult`  | `da_method_used`         | neighbor method of the run                                    |
| `CTRexDAResult`  | `corr_coef_used`         | correlation that `AR1` took                                   |
| `CTRexDAResult`  | `rho_thresh`             | $\rho$ of the selected cell, -2 without one                   |
| `CTRexDAResult`  | `rho_grid`               | values of $\rho$ of `BT`, `NN` and `PRIOR_GROUPS`             |
| `CTRexDAResult`  | `FDP_hat_array_bt`       | estimated FDP, one matrix per $\rho$                          |
| `CTRexDAResult`  | `Phi_array_bt`           | deflated shares of the experiments, one matrix per $\rho$     |
| `CTRexDAResult`  | `R_array_bt`             | number of selected variables, one matrix per $\rho$           |

With `BT`, `NN` and `PRIOR_GROUPS` the fields `FDP_hat_mat`, `Phi_mat` and `Phi_prime` belong to the $\rho$ at 75% of
the grid, and `R_mat` belongs to the $\rho$ of the selected cell. `BT` and `PRIOR_GROUPS` need at least two values of
$\rho$, because the one value would be 1, where no variable has a neighbor and nothing can be selected.

### Calibration

The selectors cap $\Phi'$ at 1 and keep the FDP estimate in $[0, 1]$. They count a step in $\Phi'$ only where the votes
of the variables above 0.5 grow by more than the rounding error of their two sums. When the path of an experiment has
ended, a variable can lose a vote from one $T$ to the next. Where the factor of such a step in $\Phi'$ is negative, the
lost vote counts as zero, because it is no evidence for the variable. The selectors take the largest count among the
cells whose estimated FDP is at most the target, a tie going to the highest voting level and then to the latest $T$, and
report `v_thresh` exactly 1 when no cell meets the target. Their voting grid is the one of the T-Rex paper (see
[References](#references)), where point $i$ is the one division $(K + 2i) / (2K)$ while it is below 1.

## Terminating solvers (`ctsolvers`)

A terminating solver (T-solver) runs on the columns of `X` beside the dummies and stops when a given number of dummies
is active.

| Solver   | Class                               | Notes                                                            |
| -------- | ----------------------------------- | ---------------------------------------------------------------- |
| CT-LARS  | `CTSolverLARS`                      | complex LARS with rank-1 Cholesky updates and Kahan correlations |
| CT-ENet  | `CTSolverENET`, `CTSolverENETAug`   | complex LARS on the ridge-augmented system                       |
| CT-IENet | `CTSolverIENET`, `CTSolverIENETAug` | complex LARS on the group-augmented system                       |
| CT-OMP   | `CTSolverOMP`                       | complex orthogonal matching pursuit with an optional tie break   |

The classes with the ending `Aug` are wrappers that add the rows of the penalty to the data. The classes without it
are native and add no row.

The first idea was a complex LARS, and from it a complex least absolute shrinkage and selection operator (LASSO) and a
complex elastic net by a homotopy solver. In the complex domain these are heuristics.

CT-ENet is a heuristic in the style of the elastic net, realized as a ridge-modified CT-LARS path. Variables only enter.

The `lambda2` penalty pulls strongly correlated variables, whether they are active or null. So a group of strongly
correlated variables that mixes actives and nulls cannot work.

It is no solver of the elastic-net criterion. In the complex domain the path of the minimizers of that criterion is
curved between two knots, and a straight LARS segment does not bring a complex coefficient to zero there, so no variable
leaves. For the same reason the library has no LASSO variant.

In the real case the path is piecewise linear, and LARS-EN with the LASSO modification follows it exactly, as the
real-valued TRexSelector does.

CT-IENet is a heuristic in the style of the informed elastic net in the same way, with the group penalty in place of the
ridge. That penalty acts on the mean of the coefficients of a group and does not pull the members of a group together
(see [The two tracks of the grouped selector](#the-two-tracks-of-the-grouped-selector)). From the second active variable
on, the points of both paths are in general not minimizers of their criterion. The coefficient paths of a native solver
and its wrapper agree up to rounding at the default tolerance.

CT-OMP is a step-wise solver. It has no continuous path because of its hard orthogonalization, and it can be stopped
correctly. It works in the complex plane as in the real one.

### Steps and ties

A step, a knot and a tie mean different things for CT-LARS and for CT-OMP. In CT-LARS, CT-ENet and CT-IENet one column
is admitted or refused per step. When another column is tied with the one that joins, this step has the length 0, and
the tied column joins in the next step at the same knot. So candidates whose correlation moduli are tied within
$2^{-32}$ all join at one knot, and the order of tied columns does not change the path. Exact copies are the exception.
Without a penalty one of them joins by a draw, and the others are refused. CT-OMP has no continuous path and so no
knots. It admits the columns that are tied within the tolerance of the solver in the same step.

In every solver a column that depends on the active ones is refused by a rank test with a floor of $10^{-12}$. The
numbers $2^{-32}$ and $10^{-12}$ are constants of the library and no options.

A run ends when the given number of dummies is active. It also ends when the active set is full, when no column is left,
or when the active columns fit the response. The active set of CT-LARS and CT-OMP is full at $n$ columns, and at $n - 1$
with an intercept. The one of CT-IENet holds one more for every group with an active column, and with a ridge the one of
CT-ENet is never full. The step that fills an active set is the full least-squares step.

The response counts as fitted when the largest correlation that is left is at most 100 times the tolerance of the
solver, relative to the first one, so the units of the response change no step. CT-LARS, CT-ENet and CT-IENet ask this
before a step as well, for the correlation that the full least-squares step would leave. When nothing is left, they take
that step and end with it, so no column joins on rounding. Below a noise of about $10^{-7}$ of the signal a path that
runs to its full active set can miss its last column, which is rare on complex data and more frequent on real-valued
ones. A run that stops at a number of dummies does not come near that column.

A response without noise can be fitted before a dummy joins, above all by few variables and without a ridge. A random
experiment whose path ends before its $T$-th dummy has no candidates at that $T$, and the selector warns when an
experiment is left without a dummy. Under centering a response without variation counts as zero, with a warning, and
nothing is selected.

### A solver without a selector

All solvers derive from `CTSolverBase`. A selector builds its solvers from `CTSolverType` and `CTSolverParams`. A
solver can also run on its own with `X`, the dummies `D`, `y` and a `CTSolverOptions`, and the two CT-IENet solvers
take the groups of the columns before the options. By default such a call centers and scales `X` and `D`
in place and fits an intercept, while a selector does not center by default. `restore()` or the destructor gives both
matrices back. The two wrappers standardize copies of their own and never write `X` or `D`.

These lines go on where the quick start ends, after `select()` gave `X` back.

```cpp
#include <ctsolvers/ctsolvers.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>

Eigen::MatrixXcd dummies(300, 500);
ctrex::cutils::datageneration::dummygen::generate_dummies(dummies, 300, 500, 7);  // proper complex Gaussian, seed 7
Eigen::Map<Eigen::MatrixXcd> D(dummies.data(), dummies.rows(), dummies.cols());

ctrex::ctsolvers::ad::CTSolverOptions options;
options.lambda2 = 0.5;
ctrex::ctsolvers::ad::linear_model::lars_based::CTSolverENET solver(X, D, y, options);
solver.execute_step(3);  // stops when 3 dummies are active
for (const std::size_t j : solver.get_active_predictor_indices()) { std::cout << j << " "; }
```

A later call of `execute_step()` with a larger number goes on from there (warm start). `get_beta()` returns the
coefficients of a step. The fields of `CTSolverOptions` are these.

| Field            | Default         | Meaning                                                                      |
| ---------------- | --------------- | ---------------------------------------------------------------------------- |
| `normalize`      | `true`          | scales the columns of `X` and `D` in place                                   |
| `intercept`      | `true`          | centers `X`, `D` and the solver's copy of `y`, and fits an intercept         |
| `precentered`    | `false`         | the caller centered the data, so the solver only counts the intercept        |
| `scaling_mode`   | `L2`            | divides a column by its norm, `ZSCORE` by its norm over $\sqrt{n - 1}$       |
| `verbose`        | `false`         | prints the progress                                                          |
| `n_threads`      | 1               | threads of the passes over the design                                        |
| `tol`            | machine epsilon | tolerance of the rank test, of the largest correlation and of a fitted end   |
| `tie_seed`       | 0               | seed of the draws among tied columns, a negative one draws from the hardware |
| `exch_tie_alpha` | 0               | width of the band of the exchangeable tie break of CT-OMP, 0 switches it off |
| `exch_tie_floor` | 0.5             | smallest correlation modulus of a candidate in this band                     |
| `lambda2`        | 0.1             | weight of the penalty of CT-ENet and CT-IENet, for columns of norm 1         |

`save()` writes the state of a solver to a file, and the static function `load()` reads it and takes `X` and `D` again.
The file of CT-LARS, CT-OMP and the native CT-ENet and CT-IENet does not hold the two matrices, so they have to hold
the values that they had at `save()`. A solver that centered or scaled them in place therefore needs the standardized
columns, and `load()` refuses the raw ones with `std::invalid_argument`. Two cases cannot be seen, which are another
matrix with standardized columns and a solver with `normalize` and `intercept` both off, where nothing is checked. The
file of a wrapper holds its standardized copies, so its `load()` compares the numbers of columns alone.

## Machine learning methods and metrics

These parts of the library can also be called on their own. The headers stand in the folder
`cpp/src/cml_methods`, and that of the metrics stands in `cpp/src`.

| Header                               | Names                                        | Content                      |
| ------------------------------------ | -------------------------------------------- | ---------------------------- |
| `scaler_methods/complex_scaler.hpp`  | `scale_X_in_place`, `center_y_in_place`      | centering and scaling        |
| `stats/complex_moments.hpp`          | `complex_covariance`, `corr_distance_matrix` | moments, coherence distance  |
| `clustering/hierarchical/hclust.hpp` | `hclust`, `cut_tree_by_height`               | hierarchical clustering      |
| `ridge_regression/ridge.hpp`         | `Ridge`                                      | ridge regression             |
| `model_selection/enet_cv_ccd.hpp`    | `ElasticNet`                                 | elastic net                  |
| `model_selection/ienet_cv_ccd.hpp`   | `InformedElasticNet`                         | informed elastic net         |
| `svd/svd.hpp`                        | `SVD`                                        | singular value decomposition |
| `pca/pca.hpp`                        | `PCA`                                        | principal component analysis |
| `cmetrics/metrics.hpp`               | `fdp`, `tpp`, `precision`, `f1`, `summary`   | metrics of a selection       |

The two elastic nets run a cyclic coordinate descent. The classes `ElasticNetCV` and `InformedElasticNetCV` of the
same headers choose the penalty by cross-validation. `hclust` takes Ward linkage
beside the four linkages of the selectors. The metrics compare a selection with the true support. The F1 score is the
harmonic mean of the precision and the share of the active variables that are found, and `summary` returns the counts
and the rates in one pass.

## Data semantics

### Input and scaling

The selectors take complex-valued data. Real-valued data become complex numbers with zero imaginary parts first, for
example by `X_real.cast<std::complex<double>>()` for an Eigen matrix, and then the selector runs as usual.

The selectors operate on the caller's `X` **through an `Eigen::Map`**. The
columns are scaled in place at construction (`ScalingMode::L2` by default,
`ZSCORE`, or `NONE` for pre-scaled unit-L2 input) and restored at the end of
`select()`, at once when `select()` ends with an exception (the selector is then
retired), when a constructor throws after the scaling, or on destruction. `restore()` gives `X` back before a run.
A process-wide registry rejects a second live selector or solver that would scale the same memory, also through another
view.

**Centering is opt-in** (`center = false` by default). It is the algebraic
statement of an unpenalized intercept, not data hygiene, and for no-intercept
designs (steering, Vandermonde and Fourier dictionaries) it would annihilate
constant atoms. `y` follows the same switch, and the caller's `y` is never
modified.

### Scaling modes and `lambda2`

The scaling modes of a selector are `L2` (default), `ZSCORE` and `NONE`. The table shows the norm of a column of `X`
and of a dummy after the scaling, and what the selector does with a `lambda2`.

| Mode     | `X`            | Dummies        | Cluster dummies of T-Rex+GVS, on average | `lambda2`     |
| -------- | -------------- | -------------- | ---------------------------------------- | ------------- |
| `L2`     | 1              | 1              | 1                                        | as given      |
| `ZSCORE` | $\sqrt{n - 1}$ | $\sqrt{n - 1}$ | $\sqrt{n - 1}$                           | times $n - 1$ |
| `NONE`   | as given       | 1              | as the columns of `X`                    | as given      |

`ZSCORE` divides a column by its norm over $\sqrt{n - 1}$, which is the standard deviation of a centered column. `NONE`
leaves the scale of the columns to the caller, and with `center = true` they are still centered. The columns of `X`
should then have the norm 1, because the dummies of the plain selector and of T-Rex+DA have it. The constructor warns
when a norm lies outside $[0.25, 4]$.

A `lambda2` is stated for columns of norm 1, and whoever scales the columns converts it. So one value means one model
under `L2` and under `ZSCORE`, and also under `NONE` for columns of norm 1. With columns of another norm $c$ under
`NONE` it acts as `lambda2` over $c^2$ would on columns of norm 1. `lambda2_used` reports the value as it was stated.

A solver that runs on its own has the scaling modes `L2` (default) and `ZSCORE`, and it converts `lambda2` in the same
way. With `normalize = false` it leaves the scale to the caller and converts nothing. `get_alpha()` of CT-ENet is the
same in both modes. The knots of `get_lambda()` stand on the columns that the solver runs on, so under `ZSCORE` they are
$\sqrt{n - 1}$ times the knots under `L2`.

### Means of the columns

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

### Ties of the coherence

Coherences that are equal in exact arithmetic, as those of the neighbors on a uniform steering grid, differ in their
last bits with the scaling mode and the build. The grouped selector and the methods `BT`, `PRIOR_GROUPS` and `NN`
therefore take two coherence distances within $2^{-32}$ of each other as tied. Among tied pairs the one with the smaller
column indices merges first, all merges of a tied level get one height, and a cut takes them together or not at all. The
method `NN` reads its thresholds with the same tolerance. The groups then do not follow the last bit of a distance. The
rule does not make a uniform grid a good case for `BT` and `PRIOR_GROUPS`. With single linkage all merges have one
height there. Under `BT` all columns then form one group, under `PRIOR_GROUPS` every prior group stays whole, and the
selection can be empty. `select()` warns when this happens. It also warns when no group of `prior_groups` holds two
columns, because no variable has a neighbor then and nothing is selected.

### Matched dummies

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

### Cluster dummies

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

### Limits of the dummies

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

### Scope of the grouped selector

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

### Checks of the input

Before anything is written to `X`, the constructor refuses with `std::invalid_argument` an empty `X`, a `y` of another
length, a non-finite entry of `X` or `y` (real or imaginary part), a target FDR that is not a number between 0 and 1,
and a dead column of `X`. A dead column is a zero column, a column whose squared norm underflows or overflows, and under
centering a constant column, whose centered norm is at most $\sqrt{\epsilon}$ times its raw norm, with the machine
epsilon $\epsilon$. The test holds no absolute tolerance, so it does not depend on the units of the data. Non-finite
correlation input throws before it can reach the clustering. A constant column that the caller centered is no exact zero
but the rounding that is left of it. Without `center = true` the constructor warns when the norm of a column is at most
$2^{-26}$ times the median norm, because such a rest runs as a column of the design and takes up an offset of `y`. A
column in units that are that much smaller gets the warning as well and needs nothing under `L2` and `ZSCORE`.

### Seeds

The `seed` of a control is -1 by default, which draws from the hardware, so two runs can differ. A seed of 0 or more
repeats a run.

The dummy seeding is 64-bit. The plain selector and T-Rex+DA derive every block
seed from the full user seed with `mix_seed64`, while T-Rex+GVS hands both halves
of it to a `std::seed_seq`. The solver tie-break seeds are derived from the
user seed as well. The folds of a cross-validation in T-Rex+GVS take their seed from
its low 32 bits, unless `cv_seed` is set. Every draw goes through the
library's own distribution transforms over the standard engines
(`cutils/random/portable_distributions.hpp`), which are 53-bit uniforms,
Marsaglia-polar normals, unbiased index sampling and Fisher–Yates shuffles. The reason is that
`std::normal_distribution` and its relatives are implementation-defined, so a
seeded run would otherwise differ between Linux, macOS and Windows.

### Threads

The $K$ experiments run in sequence by default. With `parallel_rnd_experiments`
they run in parallel under Open Multi-Processing (OpenMP) on `max_outer_threads` threads, while
`max_inner_threads` is the thread budget of the solvers and of the column
passes of a selector. Every budget is one thread by default, and a selection
does not depend on these options. An exception thrown inside the experiments
propagates to the caller.

A pass over a matrix takes more than one thread only from a work of 1,000,000 entries on. The functions of the machine
learning methods take the default budget of the library, which starts at one thread, and
`ctrex::cutils::openmp::set_num_threads()` changes it.

## Scope notes (deliberate differences from the real-valued reference)

* The numeric core is complex-only, hardcoded to `std::complex<double>` and `Eigen::MatrixXcd`, and it takes real-valued
  data as complex numbers with zero imaginary parts.
* The L-loop strategies are `SKIPL`, `STANDARD` and `HCONCAT` only.
* There is no solver family by coordinate descent, no Tikhonov selector, no variant for screening or biobanks, no
  sparse principal component analysis and no memory mapping. A solver does not report its memory, no check of the
  memory precedes a $p \times p$ matrix, the elastic net has no engine for little memory, and there are no information
  criteria of a selection.
* A selector keeps the solvers of its experiments in memory between the steps. A solver that runs on its own can be
  saved to a file and loaded again.
* Dynamic tree cut is intentionally not supported (fixed-height cut only).
* With GCC and Clang, Release builds use `-O3 -funroll-loops` and **no** `-ffast-math`, because the failure
  modes of the selector are diagnosed through the detection of values that are infinite or not a number (NaN), which
  fast-math folds away. Bit-pattern classification helpers (`cutils/fp_classify`) remain the
  canonical checks for them in headers, which a consumer may compile with
  fast-math flags of its own.
* The build is portable by default. `CTREX_PORTABLE_BUILD=OFF` (preset `release-native`) adds `-march=native` to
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

Eigen hands its products to a library of the Basic Linear Algebra Subprograms (BLAS). On macOS this is Accelerate. On
Linux the default build needs OpenBLAS, which is the package `libopenblas-dev` on Ubuntu. With `-DCTREX_USE_BLAS=OFF`
the library is built without one, and this is the default on Windows.

Then:

```sh
cd cpp
cmake --preset release        # or: debug, release-native, asan-ubsan, tidy, release-libs, vcpkg-release
cmake --build build/release -j 4
ctest --test-dir build/release
```

These options go behind the preset, as in `cmake --preset release -DCTREX_USE_BLAS=OFF`.

| Option                 | Default                | Meaning                                                       |
| ---------------------- | ---------------------- | ------------------------------------------------------------- |
| `CTREX_USE_BLAS`       | `ON`, `OFF` on Windows | products of Eigen run in a BLAS library                       |
| `CTREX_WITH_OPENMP`    | `ON`                   | parallel regions, `OFF` gives a library with one thread       |
| `CTREX_PORTABLE_BUILD` | `ON`                   | `OFF` tunes the build to this machine and refuses its install |
| `CTREX_BUILD_TESTS`    | `ON`                   | builds the tests, which need GoogleTest                       |
| `CTREX_BUILD_DEMOS`    | `ON`                   | builds the two demos                                          |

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

Demo with 1,000 rows, 1,500 columns, 10 active variables, a signal-to-noise ratio of 2 and a target FDR of 0.1:

```sh
./build/release/bin/demo_ctrex           # or: demo_ctrex n p actives snr tFDR seed
```

Dependency-aware demo. It runs the plain selector and T-Rex+DA with `BT` (with
CT-LARS, and with CT-OMP and its default tie band of 0.25) on the same
strongly correlated design, $n = 200$ and $p = 60$ in 12 groups of 5, the first
member of 3 groups active, each shadow at a coherence of about 0.89 to its
active member, target FDR 0.2. Over the seeds 1 to 100 the plain selector exceeds
the target in 98 runs (mean FDP 0.48), while both T-Rex+DA variants hold it
(mean FDP 0.03). With CT-LARS T-Rex+DA pays in power, finding 57% of the active
members on average, and with CT-OMP it recovers the full support in 97 runs:

```sh
./build/release/bin/demo_ctrex_da        # or: demo_ctrex_da n p group_size active_groups tFDR seed
```

Install + consume from another CMake project:

```sh
cmake --preset local-install && cmake --build build/release-portable -j 4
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
The package looks for Eigen and cereal, and it asks for OpenMP and for a BLAS library only when CTRexSelector was built
with them. It takes the BLAS vendor of that build, unless the
consumer sets `BLA_VENDOR`.

## Validation

The test suite combines property tests with tests against a second computation. The property tests cover the equal
correlations along the paths of CT-LARS, CT-ENet and CT-IENet, the agreement of the native and the augmented paths, the
equality of a warm and a cold start, least-squares convergence, FDR control on synthetic data, the same selections
under `L2` and `ZSCORE`, seeding and tie-break properties, and the propagation of exceptions out of OpenMP regions.

A second computation follows the definition of a quantity in the test itself, and the library has to agree with it
within rounding. These parts are checked in this way, for $n > p$ and for $p > n$ where the data have rows and columns:

* every step of the path of CT-LARS and its coefficients on the scale of the raw columns,
* the centering and scaling of the columns,
* the merges, the heights and the cuts of the clustering with single, complete, average and Ward linkage,
* the FDP estimate, the count of every cell and the selection on the whole voting grid,
* the jackknife of the FDP estimate for all three selectors.

WPGMA is compared with numbers of the function `hclust` in R. CT-ENet and CT-IENet are checked against the complex LARS
path of their augmented system and by the agreement of the native and the augmented form. CT-OMP is checked by the
properties of its steps, which are a residual that is orthogonal to the active columns and a residual sum of squares
that does not grow, and by exact degeneration to the real-valued case.

## Python package

[Python/CTRexSelector](Python/CTRexSelector/) wraps the C++ core with pybind11. It is installed by `pip install .` from
that directory and imported as `ctrex_selector`. It exposes the three selectors, the full solver family, most
machine learning methods, the metrics and the generation of synthetic data, with type stubs and a pytest suite. Wheels
for Linux, macOS and Windows are built by [python-wheels.yml](.github/workflows/python-wheels.yml) with cibuildwheel,
and every wheel must pass the test suite. See the package [README](Python/CTRexSelector/README.md) for details.

## References

These papers introduce the T-Rex selector, T-Rex+GVS, T-Rex+DA and the informed elastic net, in this order. The last
two papers introduce the published selector for complex-valued data and its form with groups.

* J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector: Fast high-dimensional variable
  selection with false discovery rate control," Signal Process., vol. 231, Art. no. 109894, 2025,
  [doi: 10.1016/j.sigpro.2025.109894](https://doi.org/10.1016/j.sigpro.2025.109894).
* J. Machkour, M. Muma, and D. P. Palomar, "False discovery rate control for grouped variable selection in
  high-dimensional linear models using the T-Knock filter," in Proc. 30th Eur. Signal Process. Conf. (EUSIPCO), 2022,
  pp. 892–896, [doi: 10.23919/EUSIPCO55093.2022.9909883](https://doi.org/10.23919/EUSIPCO55093.2022.9909883).
* J. Machkour, M. Muma, and D. P. Palomar, "High-dimensional false discovery rate control for dependent variables,"
  Signal Process., vol. 234, Art. no. 109990, 2025,
  [doi: 10.1016/j.sigpro.2025.109990](https://doi.org/10.1016/j.sigpro.2025.109990).
* J. Machkour, M. Muma, and D. P. Palomar, "The informed elastic net for fast grouped variable selection and FDR control
  in genomics research," in Proc. IEEE 9th Int. Workshop Comput. Adv. Multi-Sensor Adapt. Process. (CAMSAP), 2023,
  pp. 466–470, [doi: 10.1109/CAMSAP58249.2023.10403489](https://doi.org/10.1109/CAMSAP58249.2023.10403489).
* F. Scheidt, J. Machkour, and M. Muma, "FDR control for complex-valued data with application in single snapshot
  multi-source detection and DOA estimation," in Proc. IEEE Int. Conf. Acoust., Speech, Signal Process. (ICASSP),
  2025, pp. 1–5, [doi: 10.1109/ICASSP49660.2025.10889705](https://doi.org/10.1109/ICASSP49660.2025.10889705).
* F. Scheidt and M. Muma, "FDR controlled grouped variable selection for high-dimensional complex-valued data," in
  Proc. Eur. Signal Process. Conf. (EUSIPCO), 2025, pp. 2592–2596,
  [doi: 10.23919/EUSIPCO63237.2025.11226177](https://doi.org/10.23919/EUSIPCO63237.2025.11226177).

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).
