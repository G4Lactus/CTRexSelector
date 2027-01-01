"""Every name in __all__ of every (sub)module is importable."""

from __future__ import annotations

import importlib
import inspect
import os
import subprocess
import sys

import pytest

MODULES = [
    "ctrexselector",
    "ctrexselector.metrics",
    "ctrexselector.ml_methods",
    "ctrexselector.ml_methods.clustering",
    "ctrexselector.ctrex_selector_methods",
    "ctrexselector.ctrex_selector_methods.ad",
    "ctrexselector.ctsolvers",
    "ctrexselector.ctsolvers.ad",
    "ctrexselector.ctsolvers.ad.lars_based",
    "ctrexselector.ctsolvers.ad.omp_based",
    "ctrexselector.utils",
]


@pytest.mark.parametrize("module_name", MODULES)
def test_all_exports_resolve(module_name):
    module = importlib.import_module(module_name)
    assert hasattr(module, "__all__")
    for name in module.__all__:
        assert getattr(module, name, None) is not None, (
            f"{module_name}.{name} in __all__ but not importable"
        )


def test_root_lists_every_submodule():
    import ctrexselector as cx

    submodules = {name for name in cx.__all__ if inspect.ismodule(getattr(cx, name))}
    assert submodules == {"metrics", "ml_methods", "ctsolvers", "ctrex_selector_methods", "utils"}


def test_dummy_mechanism_levels():
    # One subpackage per dummy mechanism, as the folders of the C++ library
    import ctrexselector as cx
    from ctrexselector._core.ctrex_selector_methods import ad as core_selectors
    from ctrexselector._core.ctsolvers import ad as core_solvers

    assert cx.ctsolvers.__all__ == ["ad"]
    assert cx.ctrex_selector_methods.__all__ == ["ad"]
    solvers, selectors = cx.ctsolvers.ad, cx.ctrex_selector_methods.ad
    assert solvers.CTSolverOptions is core_solvers.CTSolverOptions
    assert solvers.lars_based.CTSolverLARS is core_solvers.lars_based.CTSolverLARS
    assert solvers.omp_based.CTSolverOMP is core_solvers.omp_based.CTSolverOMP
    assert selectors.CTRexControl is core_selectors.CTRexControl
    # The root exports the names of the selectors, the same objects
    for name in selectors.__all__:
        assert name in cx.__all__ and getattr(cx, name) is getattr(selectors, name), name


def test_clustering_has_its_own_submodule():
    from ctrexselector import ml_methods
    from ctrexselector.ml_methods import clustering
    from ctrexselector.ml_methods.clustering import hierarchical

    # The subpackage of the hierarchical methods exports the same objects, and ml_methods none of them
    assert hierarchical.__all__ == clustering.__all__
    for name in clustering.__all__:
        assert getattr(hierarchical, name) is getattr(clustering, name), name
        assert not hasattr(ml_methods, name), name


def test_version_present():
    import ctrexselector as cx

    assert isinstance(cx.__version__, str) and len(cx.__version__) > 0


@pytest.mark.parametrize("before, after", [(None, "TRUE"), ("FALSE", "FALSE")])
def test_import_keeps_a_set_value_of_the_openmp_variable(before, after):
    env = {name: value for name, value in os.environ.items() if name != "KMP_DUPLICATE_LIB_OK"}
    if before is not None:
        env["KMP_DUPLICATE_LIB_OK"] = before
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    code = "import os, ctrexselector; print(os.environ['KMP_DUPLICATE_LIB_OK'])"
    flags = ["-S"] if sys.flags.no_site else []
    run = subprocess.run([sys.executable, *flags, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert run.stdout.strip() == after
