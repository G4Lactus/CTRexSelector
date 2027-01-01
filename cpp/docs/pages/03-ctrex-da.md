# Dependency-aware selection

`CTRexDASelector` is the dependency-aware (DA) selector, T-Rex+DA. It is made for groups of correlated variables with
**one active variable per group**. It is a heuristic and a trial in the complex-valued library, with evidence from
real-valued studies.

* [How it works](#how-it-works)
* [Neighbor methods](#neighbor-methods)
* [When the target can be exceeded](#when-the-target-can-be-exceeded)
* [Columns that are nearly equal](#columns-that-are-nearly-equal)
* [CT-OMP and its tie band](#ct-omp-and-its-tie-band)
* [Settings](#settings)
* [Results](#results)

## How it works

A null variable that is correlated with an active one is often selected in its place. The votes of the experiments then
spread over the two. T-Rex+DA reads this spread. It divides the relative occurrence of a variable by a penalty between 1
and 2. The penalty is $2 - d$, where $d$ is the smallest absolute difference between the relative occurrence of the
variable and the one of a neighbor. Without a neighbor the penalty is 2, and the variable then exceeds no voting level.
The rest follows the calibration of [the selector](01-ctrex-selector.md#how-it-is-calibrated).

## Neighbor methods

| `da_method`    | Neighbors of a variable                                                                  |
| -------------- | ---------------------------------------------------------------------------------------- |
| `BT` (default) | the variables of its cluster, from a clustering tree that is cut at the coherence $\rho$ |
| `NN`           | the variables with a coherence of at least $\rho$                                        |
| `PRIOR_GROUPS` | as for `BT`, with one tree inside each group of the caller                               |
| `AR1`          | the variables in a window of the column order                                            |

`BT`, `NN` and `PRIOR_GROUPS` calibrate the coherence $\rho$ beside the number $T$ of dummies and the voting level $v$.
They take the largest selection among all triples whose estimated false discovery proportion (FDP) is at most the target
false discovery rate (FDR). A tie goes to the highest $v$, then to the highest $\rho$, then to the latest $T$.

`AR1` is made for columns whose correlation decays with their distance, and it has no such calibration. Its window
follows the mean coherence of neighboring columns, which does not depend on their phases, or a supplied `corr_coef`. Two
active variables in one window can remove each other.

With `PRIOR_GROUPS` a variable that is alone in its group is never selected, because it has no neighbor.

The linkages are the ones of the [grouped selector](02-ctrex-gvs.md#the-groups), and distances within $2^{-32}$
of each other count as tied here as well.

## When the target can be exceeded

* **Strong correlation without independent variables.** At a correlation of about 0.9 within the groups and without
  independent variables `BT`, `NN` and `PRIOR_GROUPS` can exceed the target. This evidence is real-valued.
* **Chains.** When the correlation decays with the distance of the columns, `BT` and `NN` can exceed a small target.
  `AR1` is made for this case.
* **`NN` with weak signals.** On groups at a correlation of about 0.8 with $n = 60$, $p = 150$ and a target of 0.1 the
  mean FDP over 100 complex-valued data sets is 0.18 with the complex terminating least angle regression (CT-LARS) and
  0.21 with the complex terminating orthogonal matching pursuit (CT-OMP).

On a uniform steering grid all neighboring columns have the same coherence, so a tree with single linkage has one
height. Under `BT` all columns then form one group, and under `PRIOR_GROUPS` every group of the caller stays whole. The
selection can be empty, and `select()` warns. It also warns when no group of `prior_groups` holds two columns, because
no variable has a neighbor then and nothing is selected.

## Columns that are nearly equal

When two columns are equal up to a phase, the data cannot tell which one is active. For two columns with a coherence
near 1 the data can hardly tell it either. This is a limit of the data, and no selector can lift it.

* **Exact copies.** CT-LARS and CT-OMP draw one of the copies in every experiment, also of copies with another phase.
  The copies share the votes, and usually none of them is selected.
* **A coherence of 0.99 or more.** The wrong column of the pair can be selected, and the target can be exceeded. `BT`,
  `NN` and `PRIOR_GROUPS` warn about such pairs, exact copies included, and name the first one. `PRIOR_GROUPS` looks
  inside its groups alone. `AR1` does not look at all.

The usual causes are a duplicated column and a steering dictionary whose grid is finer than the array can resolve. This
is the mean FDP of `BT` with CT-LARS over 200 data sets, with 5 pairs, one active variable in each, and a target of 0.2:

| Coherence of a pair | $n = 150$, $p = 500$ | $n = 300$, $p = 100$ |
| ------------------- | -------------------- | -------------------- |
| 0.95                | 0.02                 | 0.02                 |
| 0.99                | 0.17                 | 0.06                 |
| 0.999               | 0.39                 | 0.33                 |

## CT-OMP and its tie band

CT-OMP takes the same variable of a correlated group in most experiments, so the votes do not spread and the penalty
finds nothing to read. A `CTRexDAControl` therefore sets `solver_params.exch_tie_alpha` to 0.25. CT-OMP then draws one
of the variables that the data cannot tell apart. A value of 0 switches this band off, and so does a caller who replaces
`solver_params` as a whole. The default solver CT-LARS does not read the band.

The band was measured for `BT` with groups of 5 columns at a coherence of 0.9, a target of 0.1 and 200 data sets. With
$n = 100$ and $p = 300$ the mean FDP is 0.19 without the band and 0.06 with it, while the share of the active variables
that are found falls from 0.72 to 0.53. With $n = 300$ and $p = 100$ the target holds either way. For `NN` the band is
not enough, because the 0.21 [above](#when-the-target-can-be-exceeded) was measured with it.

## Settings

A `CTRexDAControl` has all fields of [`CTRexControl`](01-ctrex-selector.md#settings) and these. The selector takes the
same solvers as `CTRexSelector`.

| Field            | Default   | Meaning                                                                    |
| ---------------- | --------- | -------------------------------------------------------------------------- |
| `da_method`      | `BT`      | neighbor method, `PRIOR_GROUPS` takes its place when `prior_groups` is set |
| `corr_coef`      | estimated | correlation of neighboring columns for `AR1`, in $[-1, 1]$                 |
| `rho_thresh_da`  | 0.02      | correlation down to which the window of `AR1` reaches, in $[0, 1)$         |
| `hc_linkage`     | `SINGLE`  | linkage of the clustering of `BT` and `PRIOR_GROUPS`                       |
| `hc_grid_length` | 0         | values of $\rho$ for `BT`, `NN` and `PRIOR_GROUPS`, 0 is $\min(20, p)$     |
| `prior_groups`   | empty     | group labels of the $p$ columns, one list per level                        |

Several lists in `prior_groups` are levels, and two variables stay in one group only when they share their label on
every level. A `corr_coef` outside $[-1, 1]$ is replaced by the estimate, with a warning unless it is the default.

## Results

A `CTRexDAResult` has all fields of [`CTRexResult`](01-ctrex-selector.md#results) and these.

| Field              | Meaning                                                   |
| ------------------ | --------------------------------------------------------- |
| `da_method_used`   | neighbor method of the run                                |
| `corr_coef_used`   | correlation that `AR1` took                               |
| `rho_thresh`       | $\rho$ of the selected cell, -2 without one               |
| `rho_grid`         | values of $\rho$ of `BT`, `NN` and `PRIOR_GROUPS`         |
| `FDP_hat_array_bt` | estimated FDP, one matrix per $\rho$                      |
| `Phi_array_bt`     | deflated shares of the experiments, one matrix per $\rho$ |
| `R_array_bt`       | number of selected variables, one matrix per $\rho$       |

With `BT`, `NN` and `PRIOR_GROUPS` the fields `FDP_hat_mat`, `Phi_mat` and `Phi_prime` belong to the $\rho$ at 75% of
the grid, and `R_mat` belongs to the $\rho$ of the selection. `BT` and `PRIOR_GROUPS` refuse an `hc_grid_length` of 1.
The one value of $\rho$ would be 1, where only exact copies are neighbors and no other variable can be selected.
