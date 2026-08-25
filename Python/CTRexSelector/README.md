# CTRexSelector (Python)

Python API for the **CTRexSelector** C++ library — the complex-valued T-Rex
selector: FDR-controlled variable selection for high-dimensional
complex-valued linear regression (array signal processing, DOA estimation,
spectral models). Python ≥ 3.10; wheels for manylinux x86_64, macOS arm64 and
Windows x64.

The package wraps the C++ core (`cpp/`) with pybind11 and exposes:

- `ctrex_selector` (top level) and `ctrex_selector.ctrex_selector_methods` —
  `CTRexSelector` (core), `CTRexGVSSelector` (grouped variable selection,
  cEN/cIEN), and `CTRexDASelector` (dependency-aware) with their
  control-parameter, diagnostics and result types (`SolverTypeForCTRex`,
  `LLoopStrategy`, `ScalingMode`, `LambdaSelectionMethod`, `DAMethod`, ...).
- `ctrex_selector.ctsolvers.lars_based` — `CTLARS_Solver`, `CTLASSO_Solver`,
  `CTENET_Solver`, `CTENETAug_Solver`, `CTIENET_Solver`, `CTIENETAug_Solver`;
  `ctrex_selector.ctsolvers.omp_based` — `CTOMP_Solver`.
- `ctrex_selector.ml_methods` — complex scalers, Hermitian moments and
  coherence distance, hierarchical clustering (`hclust`, `cutree_by_height`),
  ridge (+CV), the complex elastic-net CCD (+CV), SVD and PCA.
- `ctrex_selector.utils` — synthetic complex data generation (WCCCG), 64-bit
  seeded dummy generation (`generate_dummies`, `mix_seed`), FDP/TPP metrics,
  and the OpenMP thread controls.

All matrices are NumPy `complex128` arrays (`X`: n x p, `y`: length n).

Data semantics (mirroring the C++ library): the selectors access `X`
**zero-copy** through an `Eigen::Map` — the columns are scaled in place
(`ScalingMode.L2` by default, `ZSCORE`, or `NONE` for pre-scaled input) and
restored to the original values when `select()` returns (or the selector is
garbage-collected). Centering is opt-in (`CTRexControlParameter.center`,
default `False`) and applies to `X` and `y` together. At most one live
selector may hold a given array; constructing a second raises. The Python
facade coerces inputs to writable F-contiguous `complex128` first, so arrays
needing conversion are copied and the caller's original stays untouched.

## Quick start

```python
import numpy as np
from ctrex_selector.utils import generate_ccg_data
from ctrex_selector import CTRexSelector

data = generate_ccg_data(n=300, p=500, seed=42, beta_cardinality=5, snr=2.0)
selector = CTRexSelector(data.X, data.y, tFDR=0.1, seed=42, verbose=False)
result = selector.select()
print(np.flatnonzero(result.selected_var))  # selected variable indices
```

## Building from source

Requirements: CMake >= 3.26, a C++20 compiler (macOS: Homebrew LLVM for
OpenMP), Eigen3, cereal. On macOS:

```sh
brew install llvm libomp eigen cereal
```

Then, from this directory:

```sh
pip install .            # or: pip install -e . for development
pytest tests             # requires: pip install .[dev]
```

Wheels for Linux (manylinux_2_28 x86_64), macOS (arm64), and Windows (x64)
are built by `.github/workflows/python-wheels.yml` (cibuildwheel; every wheel
runs the full test suite before it is accepted). A local wheel for the host
platform:

```sh
pip wheel . -w dist --no-deps
```

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).
