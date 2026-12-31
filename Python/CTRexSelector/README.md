# CTRexSelector (Python)

Python interface of the **CTRexSelector** C++ library, the complex-valued T-Rex
selector. It selects variables in high-dimensional complex-valued linear
regression under control of the false discovery rate (FDR), for example in array
signal processing, direction-of-arrival estimation and spectral models. It needs
Python ≥ 3.10, and wheels are built for manylinux x86_64, macOS arm64 (macOS 15 or
later) and Windows x64. The version is 0.1.0, and nothing is released yet. There is
no package on the Python Package Index (PyPI), so it is built from source.

The package wraps the C++ core (`cpp/`) with pybind11 and carries the names, the
defaults and the behaviour of the C++ library. It exposes:

* `ctrex_selector` (top level, the same names in
  `ctrex_selector.ctrex_selector_methods`) with `CTRexSelector` (the plain
  selector), `CTRexGVSSelector` (grouped variable selection, GVS) and
  `CTRexDASelector` (dependency-aware, DA). T-Rex+DA is a heuristic and a trial in
  the complex library, made for one active variable per group, with evidence from
  real-valued studies. Each selector has one
  control (`CTRexControl`, `CTRexGVSControl`, `CTRexDAControl`) and one result
  (`CTRexResult`, `CTRexGVSResult`, `CTRexDAResult`). The enumerations of the
  controls stand beside them (`CTSolverType`, `LLoopStrategy`, `ScalingMode`,
  `GVSType`, `GVSLambda2Method`, `DAMethod`).
* `ctrex_selector.ctsolvers` with `CTSolverOptions`, the solvers `CTSolverLARS`,
  `CTSolverENET`, `CTSolverENETAug`, `CTSolverIENET` and `CTSolverIENETAug` in
  `lars_based`, and `CTSolverOMP` in `omp_based`.
* `ctrex_selector.ml_methods` with complex scalers, Hermitian moments and the
  coherence distance, hierarchical clustering (`hclust`, `cut_tree_by_height`),
  ridge regression, the complex elastic net by coordinate descent with its
  cross-validation, the singular value decomposition (SVD) and the principal
  component analysis (PCA).
* `ctrex_selector.metrics` with the metrics of a selection against the true
  support, among them the false discovery proportion (`fdp`) and the true positive
  proportion (`tpp`).
* `ctrex_selector.utils` with synthetic complex data, seeded dummies
  (`generate_dummies`, `generate_matched_dummies` with `circularity_quotients`) and
  the thread budget of the library.

Two parts of the C++ library are not exposed, which are the files of a solver (`save()` and `load()`) and the informed
elastic net by coordinate descent. The package also builds the core without a library of the Basic Linear Algebra
Subprograms (BLAS). The [README of the C++
library](https://github.com/G4Lactus/CTRexSelector/blob/main/README.md#settings) lists every field of the controls, the
results and `CTSolverOptions` in tables, and the names are the same here.

## Data

Every selector, solver and function takes complex-valued and real-valued arrays in
any memory order. The computations run on `complex128` arrays in Fortran order, and
an array of another type or memory order is converted into a copy, so the original
stays untouched. Real-valued data become complex numbers with zero imaginary
parts, and they give the result of this complex copy.

`X` is an $n \times p$ array and `y` has length $n$. A selector and a solver hold their `X`
as an attribute (a solver its dummies `D` as well). A writable `complex128` array in
Fortran order is held **without a copy**. Its columns are scaled in place at
construction and get their original values back, up to rounding, when `select()`
returns, by `restore()`, or when the object is garbage-collected. A converted copy
is scaled in the same way, and the array of the caller is never written then. At
most one live selector or solver may scale a given array, and a second one raises
`RuntimeError`.

The scaling modes of a selector are `ScalingMode.L2` (default), `ZSCORE` and `NONE`.
`L2` divides a column by its norm, and `ZSCORE` divides it by its norm over
$\sqrt{n - 1}$, which is the standard deviation of a centered column. `NONE` leaves
the scale to the caller, and the columns should then have the norm 1. A solver that
runs on its own has `L2` (default) and `ZSCORE`, and `normalize=False` leaves the
scale to the caller there. Centering is off by default (`CTRexControl.center`) and
applies to `X` and to the selector's copy of `y` together.

A `lambda2` is stated for columns of norm 1, and whoever scales the columns converts
it. So one value means one model under `L2` and under `ZSCORE`, and under `NONE` for
columns of norm 1. `lambda2_used` reports the value as it was stated.

By default each dummy of a selector follows a column of `X`
(`DummyDistribution.matched()`), so a real-valued `X` gets real-valued dummies. The
proper complex dummies of `DummyDistribution.complex_gaussian()` are made for proper
complex columns, and with a real-valued `X` they can exceed the target FDR.

## Quick start

```python
from ctrex_selector import CTRexControl, CTRexSelector
from ctrex_selector.utils import generate_ccg_data

data = generate_ccg_data(n=300, p=500, seed=42)
control = CTRexControl(seed=42, verbose=False)
selector = CTRexSelector(data.X, data.y, 0.1, control)  # target FDR level 0.1
result = selector.select()
print(result.selected_indices)  # 0-based indices of the selected variables
print(data.support)             # the true support
```

The target FDR level is the third argument and has no default. The control holds
every other setting. A keyword sets the field of its name, every other field keeps
its default, and the fields can also be set one by one afterwards
(`control.K = 50`). A control that is left out stands for the defaults. The other
two selectors work in the same way with a control of their own:

```python
import numpy as np

from ctrex_selector import CTRexGVSControl, CTRexGVSSelector

rng = np.random.default_rng(42)

def gaussian(rows, columns):
    return rng.normal(size=(rows, columns)) + 1j * rng.normal(size=(rows, columns))

# 100 groups of 5 variables, a coherence of 0.8 inside a group, all variables of 2 groups active
X = gaussian(300, 100).repeat(5, axis=1) + 0.5 * gaussian(300, 500)
y = X[:, :10].sum(axis=1) + 5 * gaussian(300, 1)[:, 0]

groups = [j // 5 for j in range(500)]
control = CTRexGVSControl(seed=42, verbose=False, prior_groups=groups)
result = CTRexGVSSelector(X, y, 0.1, control).select()
print(result.selected_indices)
print(result.num_groups, result.lambda2_used)
```

A solver can also run without a selector. It takes the dummies from the caller and
its settings as `CTSolverOptions`, which work as a control does. In contrast to a
selector it fits an intercept by default:

```python
from ctrex_selector.ctsolvers import CTSolverOptions
from ctrex_selector.ctsolvers.lars_based import CTSolverENET
from ctrex_selector.utils import circularity_quotients, generate_matched_dummies

D = generate_matched_dummies(n=300, p=500, base_seed=7, quotients=circularity_quotients(data.X))
solver = CTSolverENET(data.X, D, data.y, CTSolverOptions(lambda2=0.5))
solver.execute_step(T_stop=3)  # stop after 3 dummies
print(solver.get_active_predictor_indices())
```

The circularity quotient of a column says how far it is from a proper complex one. A
dummy with the quotient of a column of `X` enters on equal terms with it, and for a
real-valued `X` these dummies are real-valued.

## Warnings

The warnings of the library go to the standard error of the process and its progress lines to the standard output. They
do not go to the module `warnings`, so Python cannot catch or filter them. `verbose = False` in a control switches the
progress lines off.

## Threads

Every thread setting starts at 1, so a default run is serial. With
`parallel_rnd_experiments` the random experiments of a selector run on
`max_outer_threads` threads, and `max_inner_threads` is the budget of the solvers.
The selection does not depend on them.

The threads come from Open Multi-Processing (OpenMP), and the package loads an
OpenMP runtime for them. A NumPy that brings an OpenMP runtime of its own, as in
some conda environments, puts a second one into the process. The LLVM runtime stops
a process with two copies unless the environment variable `KMP_DUPLICATE_LIB_OK`
allows them, so the package sets the variable to `TRUE` when it has no value yet.
Serial runs then work, but a parallel run can crash. With such a NumPy the runs
stay serial, or the NumPy wheel of PyPI takes its place, which brings no OpenMP
runtime on macOS. When the variable is set to `FALSE` before
the import, the process stops with a message of the runtime instead.

## Building from source

Requirements: CMake >= 3.26 (>= 3.30 with MSVC), a C++20 compiler (macOS: Homebrew
LLVM for OpenMP), Eigen 5, cereal. On macOS:

```sh
brew install llvm libomp eigen cereal
```

Then, from this directory:

```sh
pip install .            # or: pip install -e . for development
pytest tests             # requires: pip install ".[dev]"
```

The type stubs under `src/ctrex_selector/_core` are generated and never edited by
hand. After a change of the bindings one command regenerates them with
pybind11-stubgen and trims the trailing blanks that the generator leaves in empty
docstring lines:

```sh
python tools/regenerate_stubs.py   # requires: pip install pybind11-stubgen
```

Wheels for Linux (manylinux_2_28 x86_64), macOS (arm64), and Windows (x64)
are built by `.github/workflows/python-wheels.yml` with cibuildwheel, and every
wheel runs the full test suite before it is accepted. A local wheel for the host
platform is built with:

```sh
pip wheel . -w dist --no-deps
```

## License

GPL-3.0-or-later. See [LICENSE](https://github.com/G4Lactus/CTRexSelector/blob/main/LICENSE). The file
`third_party/NOTICE.txt` names the libraries that a wheel contains.
