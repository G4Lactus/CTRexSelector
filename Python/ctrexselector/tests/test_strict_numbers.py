"""What Python hands over is taken by its kind alone. A number is a Python int or float or a NumPy number: no bool,
no enumerator, no text. A switch is a Python bool or a NumPy bool: no number, no None, no text. An array holds
numbers: integers, reals or complex numbers, and no bools, texts or objects."""

from __future__ import annotations

import inspect
import re
import sys
from typing import NamedTuple

import numpy as np
import pytest

import ctrexselector as cx
from ctrexselector import _core as core, metrics, ml_methods as ml, utils
from ctrexselector.ctsolvers.ad import CTSolverOptions
from ctrexselector.ctsolvers.ad.lars_based import (
    CTSolverENET,
    CTSolverENETAug,
    CTSolverIENET,
    CTSolverIENETAug,
    CTSolverLARS,
)
from ctrexselector.ctsolvers.ad.omp_based import CTSolverOMP
from ctrexselector.ml_methods.clustering import LinkageMethod, agglomerative_cluster

# pybind11 names a parameter that it converts itself by a protocol: typing.SupportsInt | typing.SupportsIndex for an
# integer, typing.SupportsFloat | typing.SupportsIndex for a float, and the latter behind typing.SupportsComplex for
# a complex number. Such a parameter takes every object with __index__ or __float__, so a bool and an enumerator.
CONVERTING = "typing.Supports"

# What the signature of a setter says for a number that is taken alone
NUMBER_TYPES = ("int", "float", "complex")

# The constructor and the unpickling of an enumeration, which pybind11 writes itself
ENUMERATION_MEMBERS = {"__init__": "value", "__setstate__": "state"}

SIGNATURE = re.compile(r"^(?:(\d+)\. )?(\w*)\((.*)\) -> .*$")
OVERLOAD_HEADER = re.compile(r"^(\w*)\(\*args, \*\*kwargs\)$")


class Place(NamedTuple):
    """One parameter that pybind11 converts itself."""

    module: str
    owner: str  # the class, empty for a function of a module
    function: str  # with the role of a property accessor and the number of an overload
    parameter: str
    annotation: str
    of_enumeration: bool  # __init__(value) or __setstate__(state) of an enumeration

    def __str__(self) -> str:
        kind = next((name for name in ("Complex", "Int", "Float") if f"Supports{name}" in self.annotation), "?")
        owner = f"{self.owner}." if self.owner else ""
        return f"{owner}{self.function}({self.parameter}: {self.annotation})  [{kind.lower()}]"


def _is_bound(cls: type) -> bool:
    """Whether pybind11 made the class."""
    return any(base.__name__ == "pybind11_object" for base in cls.__mro__[1:])


def _parameters(text: str) -> list[tuple[str, str]]:
    """The (name, annotation) pairs of a parameter list. A comma inside brackets or quotes separates nothing."""
    parts, depth, quote, start = [], 0, "", 0
    for k, char in enumerate(text):
        if quote:
            quote = "" if char == quote else quote
        elif char in "\"'":
            quote = char
        elif char in "[(<":
            depth += 1
        elif char in "])>":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(text[start:k])
            start = k + 1
    parts.append(text[start:])
    return [(name, annotation) for name, _, annotation in (part.strip().partition(": ") for part in parts) if name]


def _signatures(doc: str | None, names: tuple[str, ...]) -> list[tuple[str, str]]:
    """The (overload label, parameter list) pairs that pybind11 wrote into a docstring, one per overload. Empty when
    the docstring does not start with a signature under one of the names, or when a numbered overload is not read
    as a whole."""
    lines = (doc or "").splitlines()
    if not lines:
        return []
    header = OVERLOAD_HEADER.match(lines[0])
    if header is not None and header[1] in names and lines[1:2] == ["Overloaded function."]:
        found = [match for match in map(SIGNATURE.match, lines[2:]) if match and match[1] and match[2] == header[1]]
        started = [line for line in lines[2:] if re.match(rf"\d+\. {header[1]}\(", line)]
        if len(found) < 2 or len(found) != len(started):
            return []
        if [int(match[1]) for match in found] != list(range(1, len(found) + 1)):
            return []
        return [(f" [overload {match[1]}]", match[3]) for match in found]
    single = SIGNATURE.match(lines[0])
    if single is None or single[1] or single[2] not in names:
        return []
    return [("", single[3])]


class Walk:
    """Everything that is reachable from the compiled module, and every parameter that pybind11 converts itself."""

    def __init__(self, root) -> None:
        self.root = root
        self.modules: dict[str, object] = {}
        self.classes: list[type] = []
        self.places: list[Place] = []
        self.unread: list[str] = []  # callables whose docstring holds no signature, and members of an unknown kind
        self.opaque: list[str] = []  # parameters that are typed as an object, so that the binding converts by hand
        self.switches: set[tuple[str, str, str]] = set()  # (class, function, parameter) of every bool argument
        self.mapped_arrays: set[tuple[str, str, str]] = set()  # array arguments that pybind11 maps by itself
        self.arrays: set[tuple[str, str, str]] = set()  # array arguments of the array type of the bindings
        self.signatures = 0
        self._visit_module(root)

    def _visit_module(self, module) -> None:
        if module.__name__ in self.modules:
            return
        self.modules[module.__name__] = module
        for name, value in sorted(vars(module).items()):
            if inspect.ismodule(value):
                if value.__name__.startswith(self.root.__name__ + "."):
                    self._visit_module(value)
            elif inspect.isclass(value):
                self._visit_class(value)
            elif callable(value):
                self._read(module.__name__, None, name, value, (name,))
            else:
                self._visit_class(type(value))  # the class of an exported enumerator

    def _visit_class(self, cls: type) -> None:
        if not _is_bound(cls) or cls in self.classes or cls.__name__ == "pybind11_object":
            return
        self.classes.append(cls)
        for base in cls.__bases__:
            self._visit_class(base)
        for name, member in sorted(vars(cls).items()):
            if isinstance(member, property):  # also a static property
                for role, accessor in (("getter", member.fget), ("setter", member.fset), ("deleter", member.fdel)):
                    if accessor is not None:
                        self._read(cls.__module__, cls, f"{name} [{role}]", accessor, ("", name))
            elif isinstance(member, staticmethod):
                self._read(cls.__module__, cls, name, member.__func__, (name,))
            elif inspect.isclass(member):
                self._visit_class(member)
            elif type(member).__name__ in ("instancemethod", "builtin_function_or_method"):
                self._read(cls.__module__, cls, name, member, (name,))
            elif callable(member) and type(member).__name__ != "wrapper_descriptor":
                self.unread.append(f"{cls.__module__}: {cls.__qualname__}.{name} is a {type(member).__name__}")
            else:
                self._visit_class(type(member))  # the class of an enumerator

    def _read(self, module: str, cls: type | None, label: str, function, names: tuple[str, ...]) -> None:
        if label == "_pybind11_conduit_v1_":  # pybind11's own, without a signature
            return
        owner = cls.__qualname__ if cls is not None else ""
        signatures = _signatures(getattr(function, "__doc__", None), names)
        if not signatures:
            self.unread.append(f"{module}: {owner + '.' if owner else ''}{label} has no signature in its docstring")
        is_enumeration = cls is not None and hasattr(cls, "__members__")
        for overload, text in signatures:
            self.signatures += 1
            parameters = _parameters(text)
            # The keywords of a keyword constructor go to the setters, and a static property reads its class
            self.opaque += [f"{module}: {owner + '.' if owner else ''}{label}{overload}({name}: object)"
                            for name, annotation in parameters
                            if annotation.split(" = ")[0] == "object" and not name.startswith("**")
                            and not label.endswith("[getter]") and not is_enumeration]
            if "[" not in label:  # the accessor of a property carries its role in brackets
                # Also an optional bool and a bool in a list. numpy.bool is the type of an array.
                self.switches |= {(owner, label + overload, name) for name, annotation in parameters
                                  if re.search(r"(?<![\w.])bool\b", annotation.split(" = ")[0])}
            # pybind11 names an array that it maps onto a matrix of Eigen an NDArray, and the array type of the
            # bindings, which takes numbers alone, an ArrayLike
            self.mapped_arrays |= {(owner, label + overload, name) for name, annotation in parameters
                                   if "numpy.typing.NDArray" in annotation}
            self.arrays |= {(owner, label + overload, name) for name, annotation in parameters
                            if "numpy.typing.ArrayLike" in annotation}
            found = [(name, annotation) for name, annotation in parameters if CONVERTING in annotation]
            if CONVERTING in text and not found:  # the parameter list was not split as expected
                found = [("?", text)]
            member = label.split(" ")[0]
            for name, annotation in found:
                of_enumeration = is_enumeration and ENUMERATION_MEMBERS.get(member) == name
                self.places.append(Place(module, owner, label + overload, name, annotation, of_enumeration))


WALK = Walk(core)
ENUMERATIONS = [cls for cls in WALK.classes if hasattr(cls, "__members__")]
ENUMERATORS = [next(iter(cls.__members__.values())) for cls in ENUMERATIONS]


def _setter_annotation(cls: type, name: str) -> str | None:
    """The type that the setter of a property takes, as its signature says it. None without a setter."""
    member = inspect.getattr_static(cls, name)
    if not isinstance(member, property) or member.fset is None:
        return None
    signatures = _signatures(member.fset.__doc__, ("", name))
    return _parameters(signatures[0][1])[-1][1] if signatures else None


def _list_depth(annotation: str | None) -> int | None:
    """0 for a number or an optional number, 1 for a list of numbers, 2 for a list of such lists. None otherwise."""
    if annotation is None:
        return None
    depth = 0
    while annotation.startswith("collections.abc.Sequence[") and annotation.endswith("]"):
        annotation = annotation[len("collections.abc.Sequence["):-1]
        depth += 1
    annotation = annotation.removesuffix(" | None")
    return depth if annotation in NUMBER_TYPES or CONVERTING in annotation else None


def _number_fields() -> list[tuple[type, str, int]]:
    """Every (class, field, list depth) of a bound class that is constructed without arguments."""
    fields = []
    for cls in sorted(WALK.classes, key=lambda cls: (cls.__module__, cls.__qualname__)):
        # An enumeration, a result and a class that needs arguments are left out
        try:
            cls()
        except Exception:  # noqa: BLE001
            continue
        for name in sorted(dir(cls)):
            depth = None if name.startswith("_") else _list_depth(_setter_annotation(cls, name))
            if depth is not None:
                fields.append((cls, name, depth))
    return fields


NUMBER_FIELDS = _number_fields()


def _switch_fields() -> list[tuple[type, str, bool]]:
    """Every (class, field, optional) of a bound class that is constructed without arguments and whose setter takes
    a bool. An optional switch takes None as well."""
    fields = []
    for cls in sorted(WALK.classes, key=lambda cls: (cls.__module__, cls.__qualname__)):
        try:
            cls()
        except Exception:  # noqa: BLE001
            continue
        for name in sorted(dir(cls)):
            annotation = None if name.startswith("_") else _setter_annotation(cls, name)
            if annotation in ("bool", "bool | None"):
                fields.append((cls, name, annotation.endswith("None")))
    return fields


SWITCH_FIELDS = _switch_fields()

# What is no switch: pybind11 itself reads each of them by its truth value
NO_SWITCH = [0, 1, 1.0, None, "True", ENUMERATORS[0]]


def _nested(value, depth: int):
    """The value inside depth lists."""
    for _ in range(depth):
        value = [value]
    return value


# ----------------------------------------------------------------------
# The walker
# ----------------------------------------------------------------------
def test_the_walker_reaches_every_class_and_reads_every_signature():
    # Every submodule that the extension registered
    registered = {name for name in sys.modules if name == core.__name__ or name.startswith(core.__name__ + ".")}
    assert set(WALK.modules) == registered and len(registered) > 1
    # Every class that pybind11 made for the package, found through the subclasses of pybind11's base class
    base = next(base for base in ENUMERATIONS[0].__mro__ if base.__name__ == "pybind11_object")
    bound, stack = set(), [base]
    while stack:
        for cls in stack.pop().__subclasses__():
            if cls not in bound:
                bound.add(cls)
                stack.append(cls)
    of_the_package = {cls for cls in bound if cls.__module__.startswith(core.__name__)}
    assert of_the_package == set(WALK.classes)
    # Every function, method and accessor has a signature, and every overload was read
    assert WALK.unread == []
    assert WALK.signatures > len(WALK.classes)
    # No parameter hides what it takes behind the type object
    assert WALK.opaque == []
    # The names that pybind11 writes for a converted parameter are the ones that the walker looks for
    own = sorted((place.module, place.owner, place.function) for place in WALK.places if place.of_enumeration)
    assert own == sorted((cls.__module__, cls.__qualname__, name)
                         for cls in ENUMERATIONS for name in ENUMERATION_MEMBERS)
    # The fields of the structs are found, a list of numbers and a list of such lists among them
    found = {(cls.__name__, name, depth) for cls, name, depth in NUMBER_FIELDS}
    assert {("CTRexControl", "K", 0), ("CTSolverParams", "tol", 0), ("CTSolverOptions", "tie_seed", 0),
            ("SyntheticDataConfig", "noise_power", 0), ("CTRexGVSControl", "prior_groups", 1),
            ("CTRexDAControl", "prior_groups", 2)} <= found
    # The switch fields are found as well
    assert {("CTRexControl", "verbose", False), ("CTSolverOptions", "intercept", False),
            ("CTRexControl", "tloop_stagnation_stop", True)} <= {
        (cls.__name__, name, optional) for cls, name, optional in SWITCH_FIELDS}


def test_no_parameter_is_converted_by_pybind11():
    left = [place for place in WALK.places if not place.of_enumeration]
    if left:
        lines = [f"{len(left)} parameters take every object with __index__ or __float__, so a bool and an enumerator:"]
        for module in sorted({place.module for place in left}):
            of_module = [place for place in left if place.module == module]
            lines.append(f"{module} ({len(of_module)}):")
            lines.extend(f"    {place}" for place in of_module)
        pytest.fail("\n".join(lines), pytrace=False)


# ----------------------------------------------------------------------
# The fields
# ----------------------------------------------------------------------
@pytest.mark.parametrize("bound_class, field, depth", NUMBER_FIELDS,
                         ids=[f"{cls.__name__}-{name}" for cls, name, _ in NUMBER_FIELDS])
def test_a_number_field_takes_a_number_alone(bound_class, field, depth):
    obj = bound_class()
    current = getattr(obj, field)
    setattr(obj, field, current)
    assert getattr(obj, field) == current
    refused = [True, False, np.bool_(True), *ENUMERATORS, "1"]
    if depth > 0:
        numbers = _nested([0, 1], depth - 1)
        setattr(obj, field, numbers)
        assert getattr(obj, field) == numbers
        setattr(obj, field, current)
        refused = [_nested(value, depth) for value in refused]
        refused += [_nested([0, True], depth - 1), _nested(np.array([True, False]), depth - 1)]
    for value in refused:
        with pytest.raises(TypeError):
            setattr(obj, field, value)
    assert getattr(obj, field) == current  # a refused value leaves the field
    # A keyword of the constructor is typed as an object, so the signature does not show what it takes
    if "**kwargs" in bound_class.__init__.__doc__:
        assert getattr(bound_class(**{field: current}), field) == current
        with pytest.raises(TypeError):
            bound_class(**{field: refused[0]})


# ----------------------------------------------------------------------
# The switches
# ----------------------------------------------------------------------
@pytest.mark.parametrize("bound_class, field, optional", SWITCH_FIELDS,
                         ids=[f"{cls.__name__}-{name}" for cls, name, _ in SWITCH_FIELDS])
def test_a_switch_field_takes_a_bool_alone(bound_class, field, optional):
    obj = bound_class()
    current = getattr(obj, field)
    for value in (True, False, np.bool_(True), np.bool_(False)):
        setattr(obj, field, value)
        assert getattr(obj, field) is bool(value)
    setattr(obj, field, current)
    for value in NO_SWITCH:
        if value is None and optional:
            continue
        with pytest.raises(TypeError):
            setattr(obj, field, value)
    assert getattr(obj, field) is current  # a refused value leaves the field
    if "**kwargs" in bound_class.__init__.__doc__:
        assert getattr(bound_class(**{field: True}), field) is True
        with pytest.raises(TypeError):
            bound_class(**{field: 1})


_RNG = np.random.default_rng(11)
_X = np.asfortranarray(_RNG.standard_normal((24, 6)) + 1j * _RNG.standard_normal((24, 6)))
_D = np.asfortranarray(_RNG.standard_normal((24, 6)) + 1j * _RNG.standard_normal((24, 6)))
_Y = _X[:, 0] + 0.1 * (_RNG.standard_normal(24) + 1j * _RNG.standard_normal(24))
_GRID = np.array([0.5, 0.1])


def _solver(solver_class):
    groups = [np.arange(6) // 3] if solver_class in (CTSolverIENET, CTSolverIENETAug) else []
    return solver_class(_X.copy(order="F"), _D.copy(order="F"), _Y, *groups, CTSolverOptions(lambda2=0.5))


# Every bool argument of the package, as a call with that switch. The first fit() takes a grid, the second alpha.
SWITCH_CALLS = {
    ("PCA", "__init__", "center"): lambda on: ml.PCA(center=on),
    ("PCA", "__init__", "normalize"): lambda on: ml.PCA(normalize=on),
    ("ZScoreScaler", "__init__", "center"): lambda on: ml.ZScoreScaler(center=on),
    ("ZScoreScaler", "__init__", "scale"): lambda on: ml.ZScoreScaler(scale=on),
    ("LpNormScaler", "__init__", "center"): lambda on: ml.LpNormScaler(center=on),
    ("LpNormScaler", "__init__", "scale"): lambda on: ml.LpNormScaler(scale=on),
    ("ElasticNet", "fit [overload 1]", "standardize"): lambda on: ml.ElasticNet().fit(_X, _Y, _GRID, standardize=on),
    ("ElasticNet", "fit [overload 1]", "intercept"): lambda on: ml.ElasticNet().fit(_X, _Y, _GRID, intercept=on),
    ("ElasticNet", "fit [overload 2]", "standardize"): lambda on: ml.ElasticNet().fit(_X, _Y, 1.0, standardize=on),
    ("ElasticNet", "fit [overload 2]", "intercept"): lambda on: ml.ElasticNet().fit(_X, _Y, 1.0, intercept=on),
    ("ElasticNet", "fit_grid", "standardize"): lambda on: ml.ElasticNet().fit_grid(_X, _Y, _GRID, standardize=on),
    ("ElasticNet", "fit_grid", "intercept"): lambda on: ml.ElasticNet().fit_grid(_X, _Y, _GRID, intercept=on),
    ("ElasticNetCV", "fit", "standardize"): lambda on: ml.ElasticNetCV().fit(_X, _Y, n_folds=2, n_lambda=3,
                                                                             standardize=on),
    ("ElasticNetCV", "fit", "intercept"): lambda on: ml.ElasticNetCV().fit(_X, _Y, n_folds=2, n_lambda=3,
                                                                           intercept=on),
    **{(solver_class.__name__, "execute_step", "early_stop"):
       lambda on, solver_class=solver_class: _solver(solver_class).execute_step(1, early_stop=on)
       for solver_class in (CTSolverLARS, CTSolverENET, CTSolverENETAug, CTSolverIENET, CTSolverIENETAug,
                            CTSolverOMP)},
}


def test_every_switch_argument_has_its_call():
    # A new bool argument has to be added to SWITCH_CALLS, so that the test below reaches it
    assert WALK.switches == set(SWITCH_CALLS)


@pytest.mark.parametrize("key", sorted(SWITCH_CALLS), ids=[".".join(key) for key in sorted(SWITCH_CALLS)])
def test_a_switch_argument_takes_a_bool_alone(key):
    call = SWITCH_CALLS[key]
    for on in (True, False, np.bool_(True)):
        call(on)
    for value in NO_SWITCH:
        with pytest.raises(TypeError):
            call(value)


# ----------------------------------------------------------------------
# The arrays
# ----------------------------------------------------------------------
def test_every_array_argument_takes_numbers_alone_or_is_the_held_design():
    # The compiled selectors map X, which they hold and write: pybind11 takes a writable complex128 array in column
    # order alone there. Every other array argument has the array type of the bindings.
    assert WALK.mapped_arrays == {(name, "__init__", "X")
                                  for name in ("CTRexSelector", "CTRexDASelector", "CTRexGVSSelector")}


_DISTANCES = np.abs(_X[:6, :6].real) + np.abs(_X[:6, :6].real).T
_BETA = _Y[:6]
_OPTIONS = CTSolverOptions(lambda2=0.5)
_SCALERS = {"ZScoreScaler": ml.ZScoreScaler().fit(_X), "LpNormScaler": ml.LpNormScaler().fit(_X)}
_PCA = ml.PCA()
_PCA.fit(_X)
_NET = ml.ElasticNet().fit(_X, _Y, 0.5)
_SOLVERS = (CTSolverLARS, CTSolverENET, CTSolverENETAug, CTSolverIENET, CTSolverIENETAug, CTSolverOMP)
_COMPILED = core.ctrex_selector_methods.ad


def _groups(solver_class) -> list:
    return [np.arange(6) // 3] if solver_class in (CTSolverIENET, CTSolverIENETAug) else []


def _design() -> np.ndarray:
    return _X.copy(order="F")


# Every array argument of the compiled package, as a call with that array
ARRAY_CALLS = {
    ("", "fdp_dense", "beta_hat"): lambda A: metrics.fdp_dense(A, _BETA),
    ("", "fdp_dense", "beta"): lambda A: metrics.fdp_dense(_BETA, A),
    ("", "tpp_dense", "beta_hat"): lambda A: metrics.tpp_dense(A, _BETA),
    ("", "tpp_dense", "beta"): lambda A: metrics.tpp_dense(_BETA, A),
    ("", "center_y", "y"): lambda A: ml.center_y(A),
    ("", "hermitian_second_moment", "X"): lambda A: ml.hermitian_second_moment(A),
    ("", "complex_covariance", "X"): lambda A: ml.complex_covariance(A),
    ("", "complex_corr", "cov"): lambda A: ml.complex_corr(A),
    ("", "corr_distance_matrix", "X"): lambda A: ml.corr_distance_matrix(A),
    ("", "circularity_quotients", "X"): lambda A: utils.circularity_quotients(A),
    ("", "generate_matched_dummies", "quotients"): lambda A: utils.generate_matched_dummies(24, 6, 1, A),
    ("", "agglomerative_cluster", "distances"): lambda A: agglomerative_cluster(A, LinkageMethod.AVERAGE),
    ("ElasticNet", "fit [overload 1]", "X"): lambda A: ml.ElasticNet().fit(A, _Y, _GRID),
    ("ElasticNet", "fit [overload 1]", "y"): lambda A: ml.ElasticNet().fit(_X, A, _GRID),
    ("ElasticNet", "fit [overload 1]", "lambda_grid"): lambda A: ml.ElasticNet().fit(_X, _Y, A),
    ("ElasticNet", "fit [overload 2]", "X"): lambda A: ml.ElasticNet().fit(A, _Y, 0.5),
    ("ElasticNet", "fit [overload 2]", "y"): lambda A: ml.ElasticNet().fit(_X, A, 0.5),
    ("ElasticNet", "fit_grid", "X"): lambda A: ml.ElasticNet().fit_grid(A, _Y, _GRID),
    ("ElasticNet", "fit_grid", "y"): lambda A: ml.ElasticNet().fit_grid(_X, A, _GRID),
    ("ElasticNet", "fit_grid", "lambda_grid"): lambda A: ml.ElasticNet().fit_grid(_X, _Y, A),
    ("ElasticNet", "predict", "X_new"): lambda A: _NET.predict(A),
    ("ElasticNetCV", "fit", "X"): lambda A: ml.ElasticNetCV().fit(A, _Y, n_folds=2, n_lambda=3),
    ("ElasticNetCV", "fit", "y"): lambda A: ml.ElasticNetCV().fit(_X, A, n_folds=2, n_lambda=3),
    ("Ridge", "solve", "X"): lambda A: ml.Ridge.solve(A, _Y, 1.0),
    ("Ridge", "solve", "y"): lambda A: ml.Ridge.solve(_X, A, 1.0),
    ("SVD", "compute", "X"): lambda A: ml.SVD().compute(A),
    ("PCA", "fit", "X"): lambda A: ml.PCA().fit(A),
    ("PCA", "transform", "X_new"): lambda A: _PCA.transform(A),
    **{(name, method, "X_scaled" if method == "inverse_transform" else "X"):
       lambda A, scaler=scaler, method=method: getattr(scaler, method)(A)
       for name, scaler in _SCALERS.items() for method in ("fit", "transform", "fit_transform", "inverse_transform")},
    **{(name, "__init__", "y"): lambda A, name=name: getattr(_COMPILED, name)(_design(), A, 0.1)
       for name in ("CTRexSelector", "CTRexDASelector", "CTRexGVSSelector")},
    **{(solver.__name__, "__init__", "X"):
       lambda A, solver=solver: solver(A, _D.copy(order="F"), _Y, *_groups(solver), _OPTIONS) for solver in _SOLVERS},
    **{(solver.__name__, "__init__", "D"):
       lambda A, solver=solver: solver(_design(), A, _Y, *_groups(solver), _OPTIONS) for solver in _SOLVERS},
    **{(solver.__name__, "__init__", "y"):
       lambda A, solver=solver: solver(_design(), _D.copy(order="F"), A, *_groups(solver), _OPTIONS)
       for solver in _SOLVERS},
}

# The design and the response of the three selectors, which the Python layer converts before the compiled class
LAYER_CALLS = {
    **{f"X of {selector.__name__}": lambda A, selector=selector: selector(A, _Y, 0.1)
       for selector in (cx.CTRexSelector, cx.CTRexDASelector, cx.CTRexGVSSelector)},
    **{f"y of {selector.__name__}": lambda A, selector=selector: selector(_design(), A, 0.1)
       for selector in (cx.CTRexSelector, cx.CTRexDASelector, cx.CTRexGVSSelector)},
}

_ITSELF = [1.0, 2.0]
_ITSELF.append(_ITSELF)

# What holds no numbers. NumPy converts the masks and the lists with a bool to 0 and 1.
NO_NUMBERS = {
    "a boolean mask": _X.real > 0,
    "texts": np.array([["1", "2"], ["3", "4"]]),
    "objects": _X.astype(object),
    "a list with a bool": [[1.0, True], [2.0, 3.0]],
    "a list of rows with a mask": [*_X.real[:-1], _X.real[-1] > 0],
    "a list that holds itself": _ITSELF,
}


def test_every_array_argument_has_its_call():
    # A new array argument has to be added to ARRAY_CALLS, so that the test below reaches it
    assert WALK.arrays == set(ARRAY_CALLS)


@pytest.mark.parametrize("key", sorted(ARRAY_CALLS), ids=[".".join(key) for key in sorted(ARRAY_CALLS)])
@pytest.mark.parametrize("held", sorted(NO_NUMBERS))
def test_an_array_argument_refuses_what_holds_no_numbers(key, held):
    with pytest.raises(TypeError):
        ARRAY_CALLS[key](NO_NUMBERS[held])


@pytest.mark.parametrize("call", sorted(LAYER_CALLS))
@pytest.mark.parametrize("held", [*sorted(NO_NUMBERS), "a single number", "a single bool"])
def test_a_selector_refuses_what_holds_no_numbers(call, held):
    value = {"a single number": 0.5, "a single bool": True}.get(held, NO_NUMBERS.get(held))
    with pytest.raises(TypeError, match="must be an array of numbers"):
        LAYER_CALLS[call](value)


def test_a_single_number_and_complex_numbers_for_a_real_argument_are_refused():
    with pytest.raises(TypeError):
        ml.center_y(0.5)
    # The imaginary parts of a grid or of distances would be dropped
    for call in (lambda A: ml.ElasticNet().fit(_X, _Y, A), lambda A: ml.ElasticNet().fit_grid(_X, _Y, A)):
        with pytest.raises(TypeError):
            call(np.array([0.5 + 1j, 0.1]))
    with pytest.raises(TypeError):
        agglomerative_cluster(_DISTANCES.astype(complex), LinkageMethod.AVERAGE)


def test_an_array_of_integers_or_reals_is_taken_as_its_complex_copy():
    integers = np.arange(24).reshape(6, 4) % 5
    for numbers in (integers, integers.astype(float), integers.tolist()):
        scaled = ml.ZScoreScaler().fit_transform(numbers)
        assert np.array_equal(scaled, ml.ZScoreScaler().fit_transform(integers.astype(complex)))
    assert np.array_equal(ml.ElasticNet().fit(_X, _Y, [1, 0.5]).get_lambdas(), [1.0, 0.5])
    assert len(agglomerative_cluster(_DISTANCES, LinkageMethod.AVERAGE)) == 5
    assert len(agglomerative_cluster(_DISTANCES.tolist(), LinkageMethod.AVERAGE)) == 5


# ----------------------------------------------------------------------
# Three calls
# ----------------------------------------------------------------------
def test_a_boolean_mask_is_no_index_list():
    mask = np.array([True, True, False, True])
    indices = np.flatnonzero(mask)  # 0, 1, 3
    support = [0, 1, 2]
    assert metrics.true_positives(indices, support) == 2
    assert metrics.true_positives(indices.tolist(), support) == 2
    # Converted, the mask would be the indices 1, 1, 0, 1
    for given in (mask, mask.tolist()):
        with pytest.raises(TypeError):
            metrics.true_positives(given, support)
        with pytest.raises(TypeError):
            metrics.true_positives(support, given)


def test_tfdr_of_the_selector_takes_a_number_alone(signal_data, fast_control):
    X, y, _, _, _ = signal_data
    for tFDR in (0.1, np.float64(0.1)):
        assert cx.CTRexSelector(X, y, tFDR, fast_control).tFDR == 0.1
    # Converted, a bool and an enumerator would be the level 1 or 0
    for tFDR in (True, False, np.bool_(True), cx.ScalingMode.ZSCORE, cx.ScalingMode.L2, "0.1"):
        with pytest.raises(TypeError):
            cx.CTRexSelector(X, y, tFDR, fast_control)


def test_execute_step_of_a_solver_refuses_a_bool(signal_data, rng):
    X, y, n, p, _ = signal_data
    D = rng.standard_normal((n, p)) + 1j * rng.standard_normal((n, p))
    solver = CTSolverLARS(X, D, y)
    # A switch in the place of T_stop would stop the solver at the first dummy
    for T_stop in (True, False, np.bool_(True)):
        with pytest.raises(TypeError):
            solver.execute_step(T_stop)
        with pytest.raises(TypeError):
            solver.execute_step(T_stop=T_stop)
    assert solver.get_num_steps() == 0
    solver.execute_step(1)
    solver.execute_step(np.int64(2), True)
    assert solver.get_num_active_dummies() >= 2
