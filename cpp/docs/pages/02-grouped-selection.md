# Grouped variable selection

`CTRexGVSSelector` is the selector for grouped variable selection (GVS). It is made for groups of correlated variables
that are active together. Its result is a selection of single variables, and the false discovery rate (FDR) that it aims
to control counts variables and not groups.

* [When to use it](#when-to-use-it)
* [How it works](#how-it-works)
* [The groups](#the-groups)
* [The two tracks](#the-two-tracks)
* [The penalty `lambda2`](#the-penalty-lambda2)
* [Cluster dummies](#cluster-dummies)
* [Settings](#settings)
* [Results](#results)

## When to use it

| Data                                                       | Selector                                             |
| ---------------------------------------------------------- | ---------------------------------------------------- |
| Orthogonal groups, all variables of an active group active | `CTRexGVSSelector`                                   |
| A small active group beside single active variables        | `CTRexGVSSelector`                                   |
| No groups                                                  | [`CTRexSelector`](01-selector.md)                    |
| Groups with one active variable                            | [`CTRexDASelector`](03-dependency-aware.md), a trial |

Three limits come from the method itself.

* **Null variables in an active group are selected with it.** A group enters as a whole, while the FDR counts variables.
  The false discovery proportion (FDP) can then lie far above the target. On a steering matrix a source brings the
  neighboring atoms of its group in this way.
* **Large groups with a large `lambda2`.** Large groups enter as blocks, which the count of the dummies does not follow.
  With groups of 20 columns or more and a `lambda2` of 10 or more the FDP can exceed the target by a few points. At the
  default of 3 the target held.
* **No calibration of the number of dummies.** With `LLoopStrategy::SKIPL` the target can be exceeded as well.

## How it works

1. The columns are clustered by their coherence, or the caller supplies the groups.
2. The dummies are drawn group by group, so that a group of dummies resembles its group in `X`.
3. The solver of every experiment carries a penalty. On the default [track](#the-two-tracks) it lets the variables of a
   group enter together.

The calibration is the one of [the selector](01-selector.md#how-it-is-calibrated).

## The groups

The clustering works on the distance $1 - |\rho|$, where $\rho$ is the coherence of two columns. `hc_linkage` names the
linkage, and the tree is cut where the coherence falls below `corr_max`. `prior_groups` replaces the clustering by
groups of the caller.

* Single, complete and average linkage and the weighted pair group method with arithmetic mean (WPGMA) are available.
  Ward linkage is refused, because its heights are no coherence distances and `corr_max` has no meaning on them.
* Single linkage joins columns through a chain of coherent neighbors. On a steering dictionary with 64 sensors and a
  grid of one degree, the default `corr_max` of 0.5 therefore puts all 180 columns into one group.
* Coherences that are equal in exact arithmetic differ in their last bits in the computer. Distances within $2^{-32}$ of
  each other count as tied. Among tied pairs the one with the smaller column indices merges first, and a cut takes all
  of them or none.

## The two tracks

`gvs_type` chooses the penalty.

* **The elastic net (EN), the default and the one to use.** Its penalty pulls correlated variables together, so the
  variables of a group enter together. It runs the complex terminating elastic net (CT-ENet) by its native solver
  `CTENET` or its wrapper `CTENET_AUG`.
* **The informed elastic net (IEN), the published method.** Its penalty acts on the mean of the coefficients of a group.
  It is the group-mean part of the ridge penalty, without the part that pulls the variables of a group together. Where
  the coefficients of a group are alike, it penalizes the direction that carries the signal and loses power. In the
  complex domain the mean also depends on the phases of the columns. The track is kept to document the published method
  and to reproduce its results. It runs the complex terminating informed elastic net (CT-IENet) by `CTIENET`, which the
  default `CTENET` stands for there, or by `CTIENET_AUG`.

The wrappers with the ending `_AUG` are a second computation that cross-checks the paths of the native solvers.

## The penalty `lambda2`

`lambda2` is the weight of the penalty for columns of norm 1, and its default is 3 on both tracks. On the EN track a
large value makes the solver rank the variables by their correlation with the response, so the variables of a group
enter together. At 0 the penalty is off, and the two tracks are the same. From there the true positive proportion (TPP)
of the EN track rises up to about the default, while the one of the IEN track falls.

| `lambda2`   | FDP, EN | TPP, EN | FDP, IEN | TPP, IEN |
| ----------- | ------- | ------- | -------- | -------- |
| 0           | 0.115   | 0.552   | 0.115    | 0.552    |
| 1           | 0.152   | 0.813   | 0.070    | 0.462    |
| 3 (default) | 0.156   | 0.854   | 0.022    | 0.342    |
| 1,000,000   | 0.152   | 0.841   | 0.001    | 0.136    |

The table shows averages over 400 simulated data sets. Each has 100 rows and 16 groups of 5 columns with a correlation
of 0.8 within the groups. All variables of 4 groups are active, the signal-to-noise ratio is 2, and the target FDR is
0.2.

Three rules choose `lambda2` from the data instead. `lambda2_method` names them, and it is read when the field `lambda2`
is negative, as it is by default.

| Rule             | Track              | Value                                                                        |
| ---------------- | ------------------ | ---------------------------------------------------------------------------- |
| `CV_1SE_CCD`     | made for EN        | one-standard-error value of a cross-validated ridge regression of `y` on `X` |
| `CV_1SE_IEN_CCD` | IEN, refused on EN | one-standard-error value of the cross-validated informed elastic net         |
| `CV_MIN_IEN_CCD` | IEN, refused on EN | minimum of the same cross-validation                                         |

* The pick of `CV_1SE_CCD` does not depend on the units of `y`. The picks of the two IEN rules follow them.
* The informed elastic net has a second penalty, which sets coefficients to zero. The IEN rules search a grid of
  `lambda2` with the best second penalty for each value. `cv_dfmax_ratio` caps the number of nonzero coefficients there,
  as a share of the rows of the smallest training fold.
* The one-standard-error value is the largest `lambda2` whose error lies within one standard error of the smallest
  error.
* A rule fits an intercept exactly when `center = true`, as the solver does. It refuses a response that is zero, or
  constant under `center = true`.
* `get_lambda2_cv_diagnostics()` says where the pick lies on the grid. `select()` warns when the pick comes from an edge
  of the search, because it is then no optimum, and uses it as it is. It also warns when fits stopped without
  convergence.

## Cluster dummies

A group of dummies stands on equal terms with its group in `X` only when it shares two matrices with it. With the $m$
columns of a group in the $n \times m$ matrix $X_c$, these are the covariance and the pseudo-covariance.

```math
S_c = \frac{X_c^{\mathsf{H}} X_c}{n - 1}, \qquad P_c = \frac{X_c^{\mathsf{T}} X_c}{n - 1}
```

The pseudo-covariance says how far the columns are from proper complex ones, as the [circularity
quotient](04-data-and-dummies.md#matched-dummies) does for one column. For long proper columns it is small.

* **Matched (default).** The dummies are Gaussian draws with both matrices. They are real for a real group and act like
  proper complex Gaussian draws for a proper one. They have the two matrices on average, so the norms of their columns
  vary from draw to draw.
* **`DummyDistribution::complex_gaussian()`.** These are the dummies of the published selector. They are proper and have
  the covariance alone. On groups that are not proper they are too weak when the noise or the signal is real-valued.

Matched dummies follow `X` continuously, also where the columns of a group depend on each other, as on a dense grid.
They do not follow the coherence between two groups. Their matrices are not centered, so without `center = true` a mean
of the columns counts as a part of the covariance. The other [limits of the
dummies](04-data-and-dummies.md#limits-of-the-dummies) hold here as well.

For the same groups a seeded run draws the same matched dummies on every platform up to rounding. For a group with fewer
than $n / 2$ columns they need a singular value decomposition, which the selector computes once per run, and
`svd_method` names its algorithm. `JACOBI` is the default. `DIVIDE_AND_CONQUER` is faster from about 20 columns on and
takes a fraction of a second at 400 columns, where `JACOBI` takes several seconds. In a build with Apple's Accelerate
its last bits can differ between two environments of a process, such as two shells, so a run that has to repeat bit for
bit keeps `JACOBI`.

## Settings

A `CTRexGVSControl` has all fields of [`CTRexControl`](01-selector.md#settings) and these. Of `solver_params` it reads
`tol` alone, and it refuses the other fields when they are not at their defaults.

| Field                 | Default  | Meaning                                                                        |
| --------------------- | -------- | ------------------------------------------------------------------------------ |
| `gvs_type`            | `EN`     | track of the penalty, `EN` or `IEN`                                            |
| `prior_groups`        | empty    | group of each column, numbered from 0 without gaps, in place of the clustering |
| `group_labels`        | empty    | names of the groups of `prior_groups`                                          |
| `hc_linkage`          | `SINGLE` | linkage of the clustering                                                      |
| `corr_max`            | 0.5      | coherence at which the clustering is cut, in $(0, 1)$                          |
| `lambda2`             | -1       | penalty for columns of norm 1, a negative value leaves it to `lambda2_method`  |
| `lambda2_method`      | `AUTO`   | rule for `lambda2`, `AUTO` names none and stands for the fixed value 3         |
| `cv_lambda_min_ratio` | 0.001    | smallest value of the grid of `CV_1SE_CCD` over the largest one, in $(0, 1)$   |
| `cv_n_lambda`         | 100      | number of values on the grid of `CV_1SE_CCD`, at least 2                       |
| `cv_n_folds`          | 10       | folds of the cross-validation of every rule, 2 folds need 4 rows               |
| `cv_n_lambda2`        | 100      | number of values of `lambda2` in the two IEN rules, at least 2                 |
| `cv_n_lambda1`        | 40       | number of values of the second penalty in these two rules, at least 2          |
| `cv_dfmax_ratio`      | 0.8      | cap of the nonzero coefficients in these two rules, 0 or less for none         |
| `cv_seed`             | -1       | seed of the folds by its low 32 bits, a negative one derives it from `seed`    |
| `svd_method`          | `JACOBI` | algorithm of the decomposition behind the [cluster dummies](#cluster-dummies)  |

## Results

A `CTRexGVSResult` has all fields of [`CTRexResult`](01-selector.md#results) and these.

| Field                    | Meaning                                                    |
| ------------------------ | ---------------------------------------------------------- |
| `lambda2_used`           | `lambda2` of the run, for columns of norm 1 in every mode  |
| `lambda2_cv_diagnostics` | record of the rule that chose it                           |
| `gvs_type`               | track of the run                                           |
| `num_groups`             | number of groups                                           |
| `assigned_groups`        | group of each column, numbered from 0                      |
| `group_labels`           | names of the groups, as supplied                           |
| `hc_linkage_used`        | linkage, `wpgma` for WPGMA and `prior` for supplied groups |
