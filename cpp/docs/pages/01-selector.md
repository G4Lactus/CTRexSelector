# The selector

`CTRexSelector` selects single variables and aims to control the false discovery rate (FDR). The grouped and the
dependency-aware selector build on it, so its calibration, its settings and its results hold for them as well. The
[README of the repository](../../../README.md#what-it-does) explains the method.

* [How it is calibrated](#how-it-is-calibrated)
* [Settings](#settings)
* [Results](#results)
* [Reliability of the estimate](#reliability-of-the-estimate)
* [Seeds](#seeds)
* [Threads](#threads)
* [Messages](#messages)

## How it is calibrated

The selector runs $K$ random experiments. Three quantities are calibrated, which are the number of dummies, the number
$T$ of dummies at which an experiment stops, and the voting level $v$ that the relative occurrence of a variable has to
exceed. The relative occurrence is the share of the experiments in which the variable is active at $T$ dummies.

1. **L-loop.** The number of dummies starts at the number $p$ of columns and grows by $p$ per step. It stops when the
   estimated false discovery proportion (FDP) at $T = 1$ and the highest voting level up to `opt_thresh` is at most the
   target, or at `max_dummy_multiplier` times $p$.
2. **T-loop.** $T$ grows by one per step, and every solver goes on from where it stopped. The loop ends when the
   estimated FDP at the highest voting level exceeds the target, when $T$ reaches the number of dummies or half of the
   $n$ rows, rounded up (`use_max_T_stop`), or when no experiment reaches $T$ dummies any more.
3. **Selection.** The last $T$ is left out when there are several. Among the other pairs $(T, v)$ whose estimated FDP is
   at most the target, the selector takes the one that selects the most variables. A tie goes to the highest $v$ and
   then to the latest $T$. When no pair meets the target, nothing is selected and `v_thresh` is 1.

Three strategies produce the dummies of the L-loop:

| `lloop_strategy`     | Dummies                                                                  |
| -------------------- | ------------------------------------------------------------------------ |
| `STANDARD` (default) | new dummies in every step                                                |
| `HCONCAT`            | the dummies of the step before, and $p$ more                             |
| `SKIPL`              | no L-loop, the largest number that `max_dummy_multiplier` allows at once |

`SKIPL` can exceed the target when the multiplier is 10 or more, the solver is not orthogonal matching pursuit and
`tloop_stagnation_stop` is off. The selector warns then. With the complex terminating least angle regression (CT-LARS),
$n = 300$, $p = 100$ and a target of 0.1 the mean FDP over 200 data sets is 0.115. With `tloop_stagnation_stop = true`
it is 0.044, and with `STANDARD` it is 0.033.

The T-loop can also end when the selection has not grown for some steps (`tloop_stagnation_stop`). By default this stop
is on only with the complex terminating orthogonal matching pursuit (CT-OMP).

**Details of the estimate.** The FDP is estimated from deflated relative occurrences $\Phi'$, which are capped at 1, and
the estimate is kept in $[0, 1]$. A step in $\Phi'$ counts only where the votes of the variables above 0.5 grow by more
than the rounding error of their sums. When the path of an experiment has ended, a variable can lose a vote from one $T$
to the next. Such a loss is no evidence for the variable and counts as zero where the factor of the step is negative.
The voting grid is the one of the T-Rex paper. Its points are $(K + 2i) / (2K)$ for $i = 0, 1, \ldots$ as long as they
are below 1.

## Settings

The fields of `CTRexControl` hold for all three selectors. The target FDR is no field, because it is the third argument
of the constructor.

| Field                      | Default     | Meaning                                                               |
| -------------------------- | ----------- | --------------------------------------------------------------------- |
| `K`                        | 20          | number of random experiments, at least 2                              |
| `max_dummy_multiplier`     | 10          | largest number of dummies as a multiple of the $p$ columns of `X`     |
| `use_max_T_stop`           | `true`      | caps `T_stop` at half of the $n$ rows of `X`, rounded up              |
| `opt_thresh`               | 0.75        | highest voting level at which the L-loop reads the FDP, in $[0, 1]$   |
| `dummy_distribution`       | `matched()` | kind, see [Matched dummies](04-data-and-dummies.md#matched-dummies)   |
| `lloop_strategy`           | `STANDARD`  | strategy of the [L-loop](#how-it-is-calibrated)                       |
| `parallel_rnd_experiments` | `false`     | runs the experiments in parallel, see [Threads](#threads)             |
| `max_outer_threads`        | 1           | threads of the parallel experiments                                   |
| `max_inner_threads`        | 1           | threads of a solver and of the column passes of the selector          |
| `center`                   | `false`     | centers `X` and the selector's copy of `y`, for an intercept          |
| `scaling_mode`             | `L2`        | scaling of the columns, see [Scaling](04-data-and-dummies.md#scaling) |
| `solver_type`              | `CTLARS`    | solver of the experiments, `CTENET` in a `CTRexGVSControl`            |
| `solver_params`            | see below   | `lambda2`, `tol`, `exch_tie_alpha` and `exch_tie_floor` of the solver |
| `tloop_stagnation_stop`    | automatic   | stops a T-loop without growth, on for CT-OMP alone                    |
| `tloop_max_stagnant_steps` | 5           | number of steps without growth before this stop                       |
| `seed`                     | -1          | 0 or more repeats a run, a negative one draws from the hardware       |
| `verbose`                  | `true`      | prints the progress                                                   |

`CTRexSelector` takes the [solvers](05-solvers.md) `CTLARS`, `CTENET`, `CTENET_AUG` and `CTOMP` of `CTSolverType` and
refuses the two of the informed elastic net, which need groups. The fields of `solver_params` have the defaults of the
[options of a solver](05-solvers.md#options), except `exch_tie_alpha` in the control of the [dependency-aware
selector](03-dependency-aware.md#ct-omp-and-its-tie-band).

## Results

A cell is a pair of a stopping time $T$ and a voting level. `select()` returns a `CTRexResult`, and `get_result()`
returns it again afterwards. Every field also has a getter, such as `get_selected_indices()`. A selector runs once, and
`can_select()` tells whether it still can.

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

The other two selectors add fields of their own, which their pages list.

## Reliability of the estimate

The estimated FDP of the selection stands in `FDP_hat_mat`, in the row of `T_star` and the column of `v_thresh`. Every
`select()` also runs a jackknife over the $K$ experiments, which leaves out one of them at a time. `sd_FDP_hat` is the
standard error of the estimated FDP with respect to the random experiments. `mean_FDP_hat` only shows the bias of the
estimate. It takes no part in the selection and can exceed the target. Over 16 designs the standard error was 0.95 to
1.18 times the true spread of the estimate over new experiments. A standard error above 1/2 says that the estimate is
not reliable, because the estimate itself lies in $[0, 1]$. Both numbers are 0 when nothing is selected.

## Seeds

A `seed` of 0 or more repeats a run. The default of -1 draws from the hardware, so two runs can differ. A seeded run
draws the same numbers on Linux, macOS and Windows up to their last bits, because the library has its own random
transforms in `cutils/random/portable_distributions.hpp` and does not use the ones of the standard library, which differ
between platforms.

All 64 bits of the seed count for the dummies. The seeds of the ties inside the solvers are derived from it as well. In
the grouped selector the folds of a cross-validation are derived from its low 32 bits unless `cv_seed` is set.

## Threads

Every number of threads is 1 by default, and a selection does not depend on it.

* `parallel_rnd_experiments = true` runs the $K$ experiments in parallel under Open Multi-Processing (OpenMP) on
  `max_outer_threads` threads. That number has to be set as well, because its default is 1.
* `max_inner_threads` is the number of threads of the solvers and of the passes over the columns. A pass takes more than
  one thread only from 1,000,000 entries on, and a solver stays on one thread while the experiments run in parallel.
* `ctrex::cutils::openmp::set_num_threads()` sets the budget of the machine learning functions, which are called without
  a selector.

An exception inside an experiment reaches the caller.

## Messages

The progress lines are on by default, and `verbose = false` switches them off. Warnings do not follow `verbose`.
`ctrex::cutils::logging::set_warnings_enabled(false)` switches them off for the whole process.
