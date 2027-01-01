# Data and dummies

This page says what a selector does with `X` and `y`, when an intercept is needed, and how the dummies follow the
columns of `X`.

* [Input](#input)
* [Scaling](#scaling)
* [Centering and the intercept](#centering-and-the-intercept)
* [Checks of the input](#checks-of-the-input)
* [Matched dummies](#matched-dummies)
* [Limits of the dummies](#limits-of-the-dummies)

## Input

A selector works on the memory of the caller through an `Eigen::Map`. It scales the columns of `X` in place and gives
them back, up to rounding, at the end of `select()`, by `restore()`, or on destruction. An exception in the constructor
or in `select()` gives them back at once. After `select()`, also one that ended with an exception, and after `restore()`
a selector cannot run again. Only one live selector or solver may scale the same memory, and a second one is refused,
also through another view. `y` is copied and never changed.

Real-valued data are converted first, for example by `X_real.cast<std::complex<double>>()`.

## Scaling

| `scaling_mode` | Norm of a column of `X` | Norm of a dummy | Norm of a cluster dummy, on average | `lambda2`     |
| -------------- | ----------------------- | --------------- | ----------------------------------- | ------------- |
| `L2` (default) | 1                       | 1               | 1                                   | as given      |
| `ZSCORE`       | $\sqrt{n - 1}$          | $\sqrt{n - 1}$  | $\sqrt{n - 1}$                      | times $n - 1$ |
| `NONE`         | as given                | 1               | as the columns of `X`               | as given      |

* `ZSCORE` divides a column by its norm over $\sqrt{n - 1}$, which is the standard deviation of a centered column.
* `NONE` leaves the scale to the caller. The columns should then have the norm 1, because the dummies of the plain and
  the dependency-aware selector have it, and the constructor warns when a norm lies outside $[0.25, 4]$. With
  `center = true` the columns are still centered.
* `lambda2` is stated for columns of norm 1, and whoever scales the columns converts it. One value therefore means one
  model under `L2` and `ZSCORE`. Under `NONE` with columns of another norm $c$ it acts as `lambda2` over $c^2$ would on
  columns of norm 1. `lambda2_used` of the grouped selector reports the value for columns of norm 1.

## Centering and the intercept

Centering is off by default. `center = true` states that the model has an intercept, and it centers `X` and the
selector's copy of `y`. An `X` and a `y` that the caller centered need it as well, so that the solvers count the
intercept. Nothing would be left of the constant column (the constant atom) of a steering or Fourier dictionary, so the
constructor refuses an `X` with such a column then.

**A model with an intercept needs `center = true`.** A constant offset that stays in `y` acts as noise on columns that
have the mean of a random draw, and it costs power there. Columns with larger means meet the offset more than a dummy
can, and the target false discovery rate (FDR) does not hold then. Columns with a common mean also correlate with each
other through it, and the dummies do not repair that.

Without centering the constructor warns when the typical column or the average over the columns shows a clear mean, and
when columns with a mean stand among a majority of centered ones. Smaller means can already cost the target when `y` has
an offset.

**Dummies follow the means of the columns.** Each dummy keeps a share of the mean of its draw. This share is the largest
column mean of `X`, measured against the mean of a random column of the same norm and at most 1. Centered columns
therefore get centered dummies, whoever centered them. Random columns get dummies as they are drawn, in full from about
ten columns on, and so does a dictionary that holds the constant atom or atoms close to it. Other dictionaries lie in
between. The two alternatives both fail. Centered dummies on random columns cannot meet an offset in `y` that the
columns meet, so the target would not hold. Dummies with a mean that no column has would enter first and cost the power.

In a dictionary with the constant atom, a source at that atom is such an offset. The dummies treat it as a source at any
other atom. Centered dummies could not see it, which finds this one source more easily and can exceed the target on a
dense grid.

The grouped and the dependency-aware selector compute their coherences from the columns that the solvers see. Under
`center = true` these are the centered columns, so a common mean forms no group.

## Checks of the input

The constructor refuses these inputs with `std::invalid_argument` before it writes to `X`:

* an empty `X`, or a `y` of another length,
* an entry of `X` or `y` that is not finite,
* a target FDR that is not a number between 0 and 1,
* a dead column. This is a zero column, a column whose squared norm underflows or overflows, and under centering a
  column whose centered norm is at most $\sqrt{\epsilon}$ times its raw norm, with the machine epsilon $\epsilon$.

No check holds an absolute tolerance, so the units of the data do not matter.

A constant column that the caller centered is no exact zero. What is left is rounding, and it runs as a column of the
design that takes up an offset of `y`. Without `center = true` the constructor therefore warns when the norm of a column
is at most $2^{-26}$ times the median norm. A column in units that are that much smaller gets the warning as well and
needs nothing under `L2` and `ZSCORE`.

## Matched dummies

The count of the dummies controls the false discoveries only when a dummy and a null column enter on equal terms. A
real-valued column and a proper complex dummy do not when the noise or the signal is real-valued. What has to agree is
the circularity quotient of the column.

```math
q_j = \frac{\sum_{i=1}^{n} (x_{ij} - \bar{x}_j)^2}{\sum_{i=1}^{n} |x_{ij} - \bar{x}_j|^2}
```

It is 1 for a real-valued column, -1 for a purely imaginary one and close to 0 for a long proper column, whose real and
imaginary parts are uncorrelated with equal variances.

* **`DummyDistribution::matched()` (default).** Each dummy has the quotient of one column exactly and is random
  otherwise. The dummies go through the columns in turn, so every column has the same number of them. A real-valued `X`
  gets real-valued dummies. For a constant column, and for an `X` with fewer than three rows, the dummy is a proper one.
* **`DummyDistribution::complex_gaussian()`.** These are the proper complex Gaussian dummies of the published selector.
  They enter on equal terms with proper columns only. With other columns the target can be exceeded, above all with a
  real-valued `X` and real-valued noise.

The grouped selector draws its dummies group by group, see [Cluster dummies](02-grouped-selection.md#cluster-dummies).

## Limits of the dummies

* **Structure along the rows.** The dummies do not follow one scale or one phase per row, or a correlation between the
  rows.
* **Dominant rows and heavy tails.** A few dominant rows, and heavy tails in `X` and in the noise together, leave a
  difference between a dummy and a null column.
* **Active columns of another kind.** The quotients also come from the active columns. When these are closer to proper
  than the null columns, the false discovery proportion rises. When they are closer to real-valued, the power falls.
* **Means.** The quotient describes the centered column, so a matched dummy does not copy the mean of its column. What
  is said [above](#centering-and-the-intercept) on means holds for it as well.
* **Dense grids.** The dummies are drawn one by one and do not follow the coherence between the columns. The grouped and
  the dependency-aware selector treat this case.
