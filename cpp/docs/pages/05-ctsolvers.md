# Terminating solvers

A terminating solver runs on the columns of `X` beside the dummies and stops when a given number of dummies is active.

* [What each solver computes](#what-each-solver-computes)
* [Ties](#ties)
* [The end of a run](#the-end-of-a-run)
* [A solver without a selector](#a-solver-without-a-selector)
* [Options](#options)
* [Saving and loading](#saving-and-loading)

## What each solver computes

| Solver   | Class                               | Notes                                                              |
| -------- | ----------------------------------- | ------------------------------------------------------------------ |
| CT-LARS  | `CTSolverLARS`                      | complex LARS, the default of `CTRexSelector` and `CTRexDASelector` |
| CT-ENet  | `CTSolverENET`, `CTSolverENETAug`   | complex LARS with a ridge, the default of `CTRexGVSSelector`       |
| CT-IENet | `CTSolverIENET`, `CTSolverIENETAug` | complex LARS with a penalty on the mean of a group                 |
| CT-OMP   | `CTSolverOMP`                       | complex orthogonal matching pursuit with an optional tie break     |

The classes with the ending `Aug` are wrappers that add the rows of the penalty to the data. The others are native and
add no row. The paths of a native solver and its wrapper agree up to rounding at the default tolerance.

The first idea was a complex least angle regression (LARS), and from it a complex least absolute shrinkage and selection
operator (LASSO) and a complex elastic net by a homotopy solver. In the complex domain these are heuristics.

**Complex terminating LARS (CT-LARS).** This is the LARS for complex-valued data. It follows [Graff et
al.](../../../README.md#references) with the Hermitian inner product $\langle p, q \rangle = p^{\mathsf{H}} q$, the
alignment of phases by $z / |z|$ and a step size in closed form. The largest correlation with the residual falls along
the path, and its level at which a variable joins is a knot of the path.

**Complex terminating elastic net (CT-ENet).** This is a heuristic in the style of the elastic net, a CT-LARS path with
a ridge. Variables only enter. Its penalty pulls strongly correlated variables, whether they are active or null, so a
group of strongly correlated variables that mixes both cannot work. It does not solve the criterion of the elastic net.
In the complex domain the minimizers of that criterion follow a curve between two knots, and a straight segment of LARS
does not bring a complex coefficient to zero, so no variable leaves. For the same reason the library has no LASSO
variant. In the real case the path is piecewise linear, and the real-valued TRexSelector follows it exactly.

**Complex terminating informed elastic net (CT-IENet).** This is a heuristic in the style of the informed elastic net in
the same way. Its penalty acts on the mean of the coefficients of a group and does not pull the variables of a group
together. From the second active variable on, the points of both paths are in general not minimizers of their criterion.

**Complex terminating orthogonal matching pursuit (CT-OMP).** This is a step-wise solver. It has no continuous path
because of its hard orthogonalization, and it can be stopped correctly. It works for complex-valued data as for
real-valued ones.

## Ties

* **CT-LARS, CT-ENet and CT-IENet** admit one column per step. A column whose correlation modulus is within $2^{-32}$ of
  the largest one, relative to it, is tied. When another column is tied with the one that joins, this step has the
  length 0, and the tied column joins in the next step at the same knot. So the order of tied columns does not change
  the path, except among exact copies.
* **CT-OMP** has no continuous path and so no knots. It admits the columns that are tied within its tolerance in the
  same step.
* **Exact copies.** CT-LARS and CT-OMP admit one of several exact copies of a column, also of copies with another phase.
  They draw it from `tie_seed` and refuse the others with a warning. At a `lambda2` of 0 CT-ENet and CT-IENet do the
  same. With a penalty nothing is drawn. CT-ENet then admits all copies, and CT-IENet admits one or two of a group.
* **Dependent columns.** A column that depends on the active ones is refused with a warning, by a rank test with a floor
  of $10^{-12}$. The test counts the penalty, and this is why a penalty can admit copies.

The numbers $2^{-32}$ and $10^{-12}$ are constants of the library and no options.

## The end of a run

A run ends in one of four cases.

1. The given number of dummies is active. This is the normal end.
2. The active set is full. It holds $n$ columns for CT-LARS and CT-OMP and $n - 1$ with an intercept. With a penalty
   CT-IENet holds one more for every group with an active column, and CT-ENet is never full. The step that fills the set
   is the full least-squares step.
3. No column is left.
4. The active columns fit the response. This holds when the largest correlation that is left is at most 100 times the
   tolerance, relative to the first one, so the units of the response do not matter. The path solvers also ask this
   before a step, for the correlation that the full least-squares step would leave. When nothing is left, they take that
   step and end with it, so no column joins on rounding.

Two consequences matter in practice.

* **A response without noise.** It can be fitted before a dummy joins, above all by few variables and without a ridge.
  An experiment whose path ends before its $T$-th dummy has no vote at that $T$, and the selector warns when an
  experiment is left without a dummy.
* **A full path at very low noise.** Below a noise of about $10^{-7}$ of the signal a path that runs to its full active
  set can miss its last column. This is rare on complex-valued data and more frequent on real-valued ones. A run that
  stops at a number of dummies does not come near that column.

Under centering a response without variation counts as zero, with a warning, and nothing is selected.

## A solver without a selector

A solver takes `X`, the dummies `D`, `y` and a `CTSolverOptions`. The two CT-IENet solvers take the groups of the
columns before the options. The groups are numbered from 0 without gaps, and with a penalty the number of dummies is a
multiple of $p$. These lines go on where the [quick start](../../README.md#quick-start) ends, after `select()` gave `X`
back.

```cpp
#include <ctsolvers/ctsolvers.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>

ctrex::ct::MatrixXcd dummies(300, 500);
ctrex::utils::datageneration::dummygen::generate_dummies(dummies, 300, 500, 7);  // proper complex Gaussian, seed 7
Eigen::Map<ctrex::ct::MatrixXcd> D(dummies.data(), dummies.rows(), dummies.cols());

ctrex::ctsolvers::ad::CTSolverOptions options;
options.lambda2 = 0.5;
ctrex::ctsolvers::ad::linear_model::lars_based::CTSolverENET solver(X, D, y, options);
solver.execute_step(3);  // stops when 3 dummies are active
for (const std::size_t j : solver.get_active_predictor_indices()) { std::cout << j << " "; }
```

* A later call of `execute_step()` with a larger number goes on from there, and a call without a number runs to the end
  of the path. `get_beta()` returns the coefficients of a step, by default of the last one, first those of `X` and then
  those of `D`.
* **The defaults differ from a selector.** A solver centers and scales `X` and `D` in place and fits an intercept, while
  a selector does not center. A solver also drops a column without variation with a warning, where a selector refuses
  it. `restore()` or the destructor gives both matrices back. The two wrappers work on copies and never write `X` or
  `D`.
* `lambda2` is stated for columns of norm 1, and the solver converts it when it scales the columns. With
  `normalize = false` it converts nothing. The knots of `get_lambda()` stand on the scaled columns, so under `ZSCORE`
  they are $\sqrt{n - 1}$ times the knots under `L2`. `get_alpha()` of CT-ENet is the share of the current level in the
  sum of this level and `lambda2`, and it is the same in both modes.

All solvers derive from `CTSolverBase`. A selector builds its solvers from `CTSolverType` and `CTSolverParams`.

## Options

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
| `exch_tie_floor` | 0.5             | smallest coherence of a candidate with the best column                       |
| `lambda2`        | 0.1             | weight of the penalty of CT-ENet and CT-IENet, for columns of norm 1         |

## Saving and loading

`save()` writes the state of a solver to a file, and the static function `load()` reads it and takes `X` and `D` again.
The file does not hold the two matrices, except for the wrappers, whose files hold their standardized copies.

`X` and `D` must have the values that they had at `save()`. A solver that centered or scaled them in place therefore
needs the standardized columns, and `load()` refuses the raw ones with `std::invalid_argument`. Two mistakes cannot be
seen. These are another matrix with standardized columns, and any matrix of the right size for a solver with `normalize`
and `intercept` both off. For a wrapper `load()` compares the numbers of columns alone. A file is read only by a build
with the same C++ standard library.
