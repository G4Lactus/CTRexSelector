# CTRexSelector, the Python package

**Variable selection in complex-valued linear regression that aims to control the false discovery rate (FDR).**

The package wraps the C++ library [CTRexSelector](https://github.com/G4Lactus/CTRexSelector) with pybind11 and keeps its
names, its defaults and its behavior. The [README of the repository](https://github.com/G4Lactus/CTRexSelector) explains
the method.

---

## Installation

The version is 0.1.0, and nothing is released yet. There is no package on the Python Package Index (PyPI), so the
package is built from source. It needs Python 3.10 or later, CMake 3.26 (3.30 with Visual Studio), a C++20 compiler,
Eigen 5 and cereal. On macOS:

```sh
brew install llvm libomp eigen cereal
cd Python/ctrexselector
pip install .
```

For Linux and Windows the workflow
[python-wheels.yml](https://github.com/G4Lactus/CTRexSelector/blob/main/.github/workflows/python-wheels.yml) holds the
commands for the dependencies.

---

## Quick start

```python
from ctrexselector import CTRexControl, CTRexSelector
from ctrexselector.utils import generate_data

data = generate_data(n=300, p=500, seed=42)
control = CTRexControl(seed=42, verbose=False)
selector = CTRexSelector(data.X, data.y, 0.1, control)  # target FDR level 0.1
result = selector.select()
print(result.selected_indices)  # 0-based indices of the selected variables
print(data.support)             # the true support
```

The target FDR is the third argument and has no default. The control holds every other setting. A keyword sets the field
of its name, the other fields keep their defaults, and a field can also be set afterwards (`control.K = 50`). Without a
control the defaults hold.

### Groups of variables

The other two selectors work in the same way with a control of their own. This is the grouped selector:

```python
import numpy as np

from ctrexselector import CTRexGVSControl, CTRexGVSSelector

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

### A solver without a selector

A solver takes the dummies from the caller and its settings as `CTSolverOptions`. In contrast to a selector it fits an
intercept by default. The dummies of this example follow the columns of `X` by their [circularity
quotients](https://github.com/G4Lactus/CTRexSelector/blob/main/cpp/docs/pages/04-data-and-dummies.md#matched-dummies).

```python
from ctrexselector.ctsolvers.ad import CTSolverOptions
from ctrexselector.ctsolvers.ad.lars_based import CTSolverENET
from ctrexselector.utils import circularity_quotients, generate_matched_dummies

D = generate_matched_dummies(n=300, p=500, base_seed=7, quotients=circularity_quotients(data.X))
solver = CTSolverENET(data.X, D, data.y, CTSolverOptions(lambda2=0.5))
solver.execute_step(T_stop=3)  # stop after 3 dummies
print(solver.get_active_predictor_indices())
```

---

## What the package provides

| Module                                 | Content                                                           |
| -------------------------------------- | ----------------------------------------------------------------- |
| `ctrexselector`                        | the three selectors with their controls, results and enumerations |
| `ctrexselector.ctrex_selector_methods` | the same names, in the submodule `ad` (augmented dummies)         |
| `ctrexselector.ctsolvers.ad`           | `CTSolverOptions` and the solvers in `lars_based` and `omp_based` |
| `ctrexselector.ml_methods`             | scalers, moments, ridge regression, elastic net, decompositions   |
| `ctrexselector.ml_methods.clustering`  | hierarchical clustering                                           |
| `ctrexselector.metrics`                | metrics of a selection, such as `fdp` and `tpp`                   |
| `ctrexselector.utils`                  | synthetic data, seeded dummies, the thread budget                 |

| Selector           | Made for                                                 | Control and result                  |
| ------------------ | -------------------------------------------------------- | ----------------------------------- |
| `CTRexSelector`    | single variables                                         | `CTRexControl`, `CTRexResult`       |
| `CTRexGVSSelector` | groups of correlated variables that are active together  | `CTRexGVSControl`, `CTRexGVSResult` |
| `CTRexDASelector`  | groups with one active variable, a heuristic and a trial | `CTRexDAControl`, `CTRexDAResult`   |

The files of a solver, the informed elastic net by coordinate descent and the switch for the warnings are not exposed.

The guide of the C++ library describes every setting and every result. The names are the same in Python, but a getter of
a selector such as `get_T_star()` is the property `T_star` here.

* [The selector](https://github.com/G4Lactus/CTRexSelector/blob/main/cpp/docs/pages/01-selector.md)
* [Grouped variable
  selection](https://github.com/G4Lactus/CTRexSelector/blob/main/cpp/docs/pages/02-grouped-selection.md)
* [Dependency-aware
  selection](https://github.com/G4Lactus/CTRexSelector/blob/main/cpp/docs/pages/03-dependency-aware.md)
* [Data and dummies](https://github.com/G4Lactus/CTRexSelector/blob/main/cpp/docs/pages/04-data-and-dummies.md)
* [Terminating solvers](https://github.com/G4Lactus/CTRexSelector/blob/main/cpp/docs/pages/05-solvers.md)

---

## Arrays

`X` is an $n \times p$ array and `y` has length $n$. Complex-valued and real-valued arrays in any memory order are
taken.

* **A writable `complex128` array in Fortran order is used without a copy.** A selector or solver scales its columns in
  place and gives them back, up to rounding, when `select()` returns, by `restore()`, or when the object is
  garbage-collected. Only one live selector or solver may scale an array, and a second one raises `RuntimeError`.
* **Every other array is converted into a copy.** The original is never written. Real-valued data become complex numbers
  with zero imaginary parts.

A selector does not center by default, so a model with an intercept needs `center=True` in the control.

---

## Messages and threads

The progress lines go to the standard output of the process, and `verbose=False` switches them off. The warnings go to
its standard error and not to the module `warnings`, so Python cannot catch or filter them.

Everything runs on one thread by default. `parallel_rnd_experiments` runs the random experiments on `max_outer_threads`
threads, and `max_inner_threads` is the budget of the solvers. The selection does not depend on them.

**Two OpenMP runtimes in one process.** The threads come from Open Multi-Processing (OpenMP), and the package loads a
runtime for them. A NumPy with a runtime of its own, as in some conda environments, brings a second one. The LLVM
runtime stops such a process unless the environment variable `KMP_DUPLICATE_LIB_OK` allows it, so the package sets the
variable to `TRUE` when it has no value. Serial runs then work, but a parallel run can crash. The NumPy of PyPI brings
no OpenMP runtime on macOS and avoids this. With the value `FALSE` the process stops with a message of the runtime
instead.

---

## Development

```sh
pip install -e ".[dev]"
pytest tests
```

The type stubs under `src/ctrexselector/_core` are generated and never edited by hand. After a change of the bindings
this command writes them again:

```sh
python tools/regenerate_stubs.py   # requires: pip install pybind11-stubgen
```

The workflow
[python-wheels.yml](https://github.com/G4Lactus/CTRexSelector/blob/main/.github/workflows/python-wheels.yml) builds
wheels for Linux (manylinux_2_28 x86_64), macOS 15 or later (arm64) and Windows (x64), and every wheel passes the test
suite. The package builds the C++ core without a library of the Basic Linear Algebra Subprograms.
`pip wheel . -w dist --no-deps` builds a wheel for this machine.

---

## License

GPL-3.0-or-later. See [LICENSE](https://github.com/G4Lactus/CTRexSelector/blob/main/LICENSE). The file
`third_party/NOTICE.txt` names the libraries that a wheel contains.
