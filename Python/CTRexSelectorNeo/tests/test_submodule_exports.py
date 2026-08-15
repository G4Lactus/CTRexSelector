"""Every name in __all__ of every (sub)module is importable."""

from __future__ import annotations

import importlib

import pytest

MODULES = [
    "ctrex_selector_neo",
    "ctrex_selector_neo.ml_methods",
    "ctrex_selector_neo.ctrex_selector_methods",
    "ctrex_selector_neo.ctsolvers",
    "ctrex_selector_neo.ctsolvers.lars_based",
    "ctrex_selector_neo.ctsolvers.omp_based",
    "ctrex_selector_neo.utils",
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
    import ctrex_selector_neo as cx

    assert isinstance(cx.__version__, str) and len(cx.__version__) > 0
