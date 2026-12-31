"""Every name in __all__ of every (sub)module is importable."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys

import pytest

MODULES = [
    "ctrex_selector",
    "ctrex_selector.metrics",
    "ctrex_selector.ml_methods",
    "ctrex_selector.ctrex_selector_methods",
    "ctrex_selector.ctsolvers",
    "ctrex_selector.ctsolvers.lars_based",
    "ctrex_selector.ctsolvers.omp_based",
    "ctrex_selector.utils",
]


@pytest.mark.parametrize("module_name", MODULES)
def test_all_exports_resolve(module_name):
    module = importlib.import_module(module_name)
    assert hasattr(module, "__all__")
    for name in module.__all__:
        assert getattr(module, name, None) is not None, (
            f"{module_name}.{name} in __all__ but not importable"
        )


def test_version_present():
    import ctrex_selector as cx

    assert isinstance(cx.__version__, str) and len(cx.__version__) > 0


@pytest.mark.parametrize("before, after", [(None, "TRUE"), ("FALSE", "FALSE")])
def test_import_keeps_a_set_value_of_the_openmp_variable(before, after):
    env = {name: value for name, value in os.environ.items() if name != "KMP_DUPLICATE_LIB_OK"}
    if before is not None:
        env["KMP_DUPLICATE_LIB_OK"] = before
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    code = "import os, ctrex_selector; print(os.environ['KMP_DUPLICATE_LIB_OK'])"
    flags = ["-S"] if sys.flags.no_site else []
    run = subprocess.run([sys.executable, *flags, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert run.stdout.strip() == after
