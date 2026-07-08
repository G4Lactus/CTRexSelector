# CTRexSelectorNeo

Python API for the **CTRexSelector** C++ library — the complex-valued T-Rex
selector: FDR-controlled variable selection for high-dimensional
complex-valued linear regression (array signal processing, DOA estimation,
spectral models).

The package wraps the C++ core (`cpp/`) with pybind11 and exposes:

- `ctrex_selector_neo.ctrex_selector_methods` — `CTRexSelector` (core),
  `CTRexGVSSelector` (grouped variable selection, cEN/cIEN), and
  `CTRexDASelector` (dependency-aware) with their control-parameter and
  result types.
- `ctrex_selector_neo.ctsolvers.lars_based` — the `CTLARS` terminating complex
  LARS solver.
- `ctrex_selector_neo.ml_methods` — complex scalers, Hermitian moments and
  coherence distance, hierarchical clustering, ridge (+CV), the complex
  elastic-net CCD (+CV), SVD and PCA.
- `ctrex_selector_neo.utils` — synthetic complex data generation (WCCCG),
  dummy generation, and FDP/TPP evaluation metrics.

All matrices are NumPy `complex128` arrays (`X`: n x p, `y`: length n).

Data semantics (mirroring the real-valued TRexSelector): the selectors access
`X` **zero-copy** through an `Eigen::Map` — it is centered and scaled in place
(L2 by default, z-score via `ScalingMode.ZSCORE`) and restored to the original
values when `select()` returns (or the selector is garbage-collected). At most
one live selector may hold a given array; constructing a second raises. The
Python facade coerces inputs to writable F-contiguous `complex128` first, so
arrays needing conversion are copied and the caller's original stays untouched.

## Quick start

```python
import numpy as np
from ctrex_selector_neo.utils import generate_ccg_data
from ctrex_selector_neo.ctrex_selector_methods import CTRexSelector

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

Wheels for Linux (manylinux_2_28), macOS (arm64), and Windows are built by
`.github/workflows/python-wheels.yml` (cibuildwheel; every wheel runs the full
test suite before it is accepted). A local wheel for the host platform:

```sh
pip wheel . -w dist --no-deps
```

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).
