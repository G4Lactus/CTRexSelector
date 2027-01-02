// ============================================================================
// binding_helpers.hpp
// ============================================================================
/**
 * @file binding_helpers.hpp
 *
 * @brief Helpers that the binding headers share: the array that a solver holds, the view of a NumPy matrix, the
 * binding of a getter, and the keyword constructor of a struct.
 */
// ============================================================================
#ifndef CTREX_PYTHON_BINDING_HELPERS_HPP
#define CTREX_PYTHON_BINDING_HELPERS_HPP

#include <algorithm>
#include <complex>
#include <deque>
#include <optional>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <pybind11/gil_safe_call_once.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <cutils/types/ctrex_types.hpp>

namespace ct = ctrex::utils::types;

namespace ctrex_py {

/** @brief True for a Python bool and a NumPy bool. */
inline bool is_switch(pybind11::handle value);

/** @brief True for a Python complex, a number of is_real() and a NumPy complex number. */
inline bool is_complex(pybind11::handle value);

/** @brief True when a list or a tuple holds a bool or a boolean array at any depth, and when it holds itself: NumPy
 *  makes no array of numbers of such a list. A list is opened once, also when it stands in several places, and no
 *  call is nested, so a list of any depth ends as well. */
inline bool holds_a_switch(pybind11::handle value) {
    struct Open {
        pybind11::object list;
        Py_ssize_t next;
    };
    std::vector<Open> path;                         // the lists from the argument down to the one that is read
    std::unordered_set<const PyObject*> on_path;    // the same lists, to find a list that holds itself
    std::unordered_set<const PyObject*> without;    // lists that were read to their end and hold no bool
    pybind11::object current = pybind11::reinterpret_borrow<pybind11::object>(value);
    for (;;) {
        PyObject* const entry = current.ptr();
        // A plain number is the usual entry and no bool: PyLong_CheckExact() is false for a bool
        const bool is_plain_number =
            PyFloat_CheckExact(entry) != 0 || PyLong_CheckExact(entry) != 0 || PyComplex_CheckExact(entry) != 0;
        if (!is_plain_number) {
            if (is_switch(current)) { return true; }
            if (pybind11::isinstance<pybind11::array>(current)) {
                if (pybind11::reinterpret_borrow<pybind11::array>(current).dtype().kind() == 'b') { return true; }
            } else if ((PyList_Check(entry) != 0 || PyTuple_Check(entry) != 0) && without.count(entry) == 0) {
                if (!on_path.insert(entry).second) { return true; }
                path.push_back({std::move(current), 0});
            }
        }
        while (!path.empty() && path.back().next >= PySequence_Fast_GET_SIZE(path.back().list.ptr())) {
            on_path.erase(path.back().list.ptr());
            without.insert(path.back().list.ptr());
            path.pop_back();
        }
        if (path.empty()) { return false; }
        Open& open = path.back();
        current = pybind11::reinterpret_borrow<pybind11::object>(PySequence_Fast_GET_ITEM(open.list.ptr(), open.next));
        ++open.next;
    }
}

/** @brief Returns @p value as an array when its entries are numbers: integers, reals or complex numbers, and for a
 *  real argument no complex ones, whose imaginary parts a conversion would drop. Returns an object without a value
 *  for a single number, a boolean mask, texts and objects, and for a list that holds a bool: NumPy would convert
 *  such a list to reals, so its bools are looked for entry by entry. */
inline pybind11::object numbers_of(pybind11::handle value, bool takes_complex) {
    // An object without a value says "no array". A pybind11::array without arguments would be an empty array.
    // A single number is no array either: NumPy would make an array without a dimension of it.
    if (is_complex(value)) { return {}; }
    if (!pybind11::isinstance<pybind11::array>(value) && holds_a_switch(value)) { return {}; }
    const pybind11::array numbers = pybind11::array::ensure(value);
    if (!numbers) { return {}; }
    const char kind = numbers.dtype().kind();
    const bool of_numbers = kind == 'i' || kind == 'u' || kind == 'f' || (kind == 'c' && takes_complex);
    return of_numbers ? pybind11::object(numbers) : pybind11::object{};
}

/** @brief An array argument of numbers. An array of its own type in column order is taken as it is, and any other
 *  array or sequence of numbers (real-valued data, integers, row order) is converted into one. A boolean mask and
 *  an array of texts or objects raise the TypeError of pybind11. The stubs name it an ArrayLike. */
template <typename Scalar>
class NumberArray : public pybind11::array_t<Scalar, pybind11::array::f_style | pybind11::array::forcecast> {
public:
    using Base = pybind11::array_t<Scalar, pybind11::array::f_style | pybind11::array::forcecast>;
    using Base::Base;
    NumberArray() = default;
    NumberArray(Base array) : Base(std::move(array)) {}  // NOLINT(google-explicit-constructor): the same array
};

using ComplexArray = NumberArray<std::complex<double>>;
using RealArray = NumberArray<double>;

/** @brief Refuses an array that is no matrix. A one-dimensional array is one column.
 *  @throws pybind11::value_error that names @p name. */
inline void check_matrix(const ComplexArray& array, const char* name) {
    if (array.ndim() != 1 && array.ndim() != 2) {
        throw pybind11::value_error(std::string(name) + " must be a matrix. Got: an array with " +
                                    std::to_string(array.ndim()) + " dimensions.");
    }
}

/** @brief Returns the array that a solver holds and may write into: @p array itself when it is writable, else a copy.
 *  @throws pybind11::value_error that names @p name when the array has no or more than two dimensions. */
inline ComplexArray held_design(ComplexArray array, const char* name) {
    check_matrix(array, name);
    return array.writeable() ? array : ComplexArray(array.attr("copy")("F"));
}

/** @brief Returns the map over an array of held_design(). A one-dimensional array is one column. */
inline Eigen::Map<ct::MatrixXcd> design_map(ComplexArray& array) {
    return {array.mutable_data(), array.shape(0), array.ndim() == 2 ? array.shape(1) : 1};
}

/** @brief Returns the map over a matrix that is only read.
 *  @throws pybind11::value_error that names @p name when the array is no matrix. */
inline Eigen::Map<const ct::MatrixXcd> matrix_map(const ComplexArray& array, const char* name) {
    check_matrix(array, name);
    return {array.data(), array.shape(0), array.ndim() == 2 ? array.shape(1) : 1};
}

/** @brief Returns the map over a vector that is only read. A matrix of one column or one row is a vector.
 *  @throws pybind11::value_error that names @p name for another shape. */
inline Eigen::Map<const ct::VectorXcd> vector_map(const ComplexArray& array, const char* name) {
    const bool is_vector = array.ndim() == 1 || (array.ndim() == 2 && (array.shape(0) == 1 || array.shape(1) == 1));
    if (!is_vector) { throw pybind11::value_error(std::string(name) + " must be a vector."); }
    return {array.data(), array.size()};
}

/** @brief Returns the map over a real vector that is only read. A matrix of one column or one row is a vector.
 *  @throws pybind11::value_error that names @p name for another shape. */
inline Eigen::Map<const ct::VectorXd> real_vector_map(const RealArray& array, const char* name) {
    const bool is_vector = array.ndim() == 1 || (array.ndim() == 2 && (array.shape(0) == 1 || array.shape(1) == 1));
    if (!is_vector) { throw pybind11::value_error(std::string(name) + " must be a vector."); }
    return {array.data(), array.size()};
}

/** @brief Returns the map over a real matrix that is only read.
 *  @throws pybind11::value_error that names @p name when the array has not two dimensions. */
inline Eigen::Map<const ct::MatrixXd> real_matrix_map(const RealArray& array, const char* name) {
    if (array.ndim() != 2) {
        throw pybind11::value_error(std::string(name) + " must be a matrix. Got: an array with " +
                                    std::to_string(array.ndim()) + " dimensions.");
    }
    return {array.data(), array.shape(0), array.shape(1)};
}

/** @brief Returns the map over a NumPy matrix that the C++ classes take. pybind11 hands over a writable,
 *  Fortran-contiguous complex128 array alone (another one raises TypeError), so no gap lies between two columns. */
inline Eigen::Map<ct::MatrixXcd> design_map(Eigen::Ref<ct::MatrixXcd> M) {
    return {M.data(), M.rows(), M.cols()};
}

/** @brief Returns a map over a response vector. The selectors and the T-solvers copy the response and never write
 *  it, so the view of a read-only or converted array is enough. */
inline Eigen::Map<ct::VectorXcd> response_map(const Eigen::Ref<const ct::VectorXcd>& y) {
    return {const_cast<ct::VectorXcd::Scalar*>(y.data()), y.size()};
}

/** @brief Returns the function that binds a getter of the wrapped C++ object, Wrapper::core(). It returns a copy.
 *  @tparam Wrapper The bound wrapper class.
 *  @tparam getter Pointer to the member function without arguments. */
template <class Wrapper, auto getter>
auto core_getter() {
    return [](const Wrapper& wrapper) { return (wrapper.core().*getter)(); };
}

/** @brief Returns the names of the writable fields of a bound class, its own and those of its bases, sorted. */
inline std::vector<std::string> writable_fields(const pybind11::object& type) {
    namespace py = pybind11;
    const py::module_ builtins = py::module_::import("builtins");
    std::vector<std::string> fields;
    for (const auto entry : builtins.attr("dir")(type)) {
        const std::string name = py::str(entry);
        if (name.rfind('_', 0) == 0) { continue; }
        const py::object attribute = type.attr(name.c_str());
        if (py::isinstance(attribute, builtins.attr("property")) && !attribute.attr("fset").is_none()) {
            fields.push_back(name);
        }
    }
    return fields;
}

/** @brief Gives a bound control or options struct its constructor: every keyword sets the field of its name, and
 *  every other field keeps the default of the C++ struct. A keyword that is no field, or whose value the field does
 *  not take, raises TypeError with its name. The selector or the solver checks the ranges, as for a field that is
 *  set later. Called when all fields are bound.
 *  @param cls The bound class. @param name The name of the class in the texts. */
template <class Struct, class Class>
void def_keyword_init(Class& cls, const char* name) {
    namespace py = pybind11;
    const std::vector<std::string> fields = writable_fields(cls);
    // pybind11 keeps a pointer to the docstring, so the text lives as long as the module
    static std::deque<std::string> docs;
    std::string& doc = docs.emplace_back(
        "Every keyword sets the field of its name, and every other field keeps its default. The fields stay "
        "writable afterwards.\n\nFields: ");
    for (std::size_t k = 0; k < fields.size(); ++k) { doc += (k > 0 ? ", " : "") + fields[k]; }
    doc += ".";
    cls.def(py::init([fields, owner = std::string(name)](const py::KWArgs<py::object>& kwargs) {
                // The setters of the class do the conversion, so a keyword takes what the field takes
                const py::object object = py::cast(Struct{}, py::return_value_policy::move);
                for (const auto& [key, value] : kwargs) {
                    const std::string field = py::str(key);
                    if (std::find(fields.begin(), fields.end(), field) == fields.end()) {
                        throw py::type_error(owner + "() got an unexpected keyword argument '" + field + "'");
                    }
                    try {
                        py::setattr(object, field.c_str(), value);
                    } catch (py::error_already_set& error) {
                        if (!error.matches(PyExc_TypeError)) { throw; }
                        // The text of the setter, which lists the accepted types, stays as the cause
                        const std::string type = py::str(py::type::handle_of(value).attr("__name__"));
                        const std::string text = owner + "(): the keyword '" + field +
                                                 "' does not take this value. Got: an object of the type " + type + ".";
                        py::raise_from(error, PyExc_TypeError, text.c_str());
                        throw py::error_already_set();
                    }
                }
                return object.cast<Struct>();
            }),
            doc.c_str());
}

/** @brief The classes of NumPy that a number is tested against. */
struct NumpyClasses {
    pybind11::object integer;
    pybind11::object floating;
    pybind11::object complexfloating;
    pybind11::object boolean;
    pybind11::object timedelta;
};

/** @brief Returns the classes of NumPy for the tests below. They are looked up once, because an import at every
 *  number costs several times the conversion. The caller holds the GIL, as pybind11 does when it loads arguments. */
inline const NumpyClasses& numpy_classes() {
    PYBIND11_CONSTINIT static pybind11::gil_safe_call_once_and_store<NumpyClasses> storage;
    return storage
        .call_once_and_store_result([]() {
            const pybind11::module_ numpy = pybind11::module_::import("numpy");
            return NumpyClasses{numpy.attr("integer"), numpy.attr("floating"), numpy.attr("complexfloating"),
                                numpy.attr("bool_"), numpy.attr("timedelta64")};
        })
        .get_stored();
}

/** @brief True for a Python int and a NumPy integer. A bool and an enumerator are no integers here, although
 *  pybind11 converts every object with __index__ to one, and neither is a time span, which NumPy derives from its
 *  integers. */
inline bool is_integer(pybind11::handle value) {
    if (PyBool_Check(value.ptr())) { return false; }
    if (PyLong_Check(value.ptr())) { return true; }
    const NumpyClasses& numpy = numpy_classes();
    return pybind11::isinstance(value, numpy.integer) && !pybind11::isinstance(value, numpy.timedelta);
}

/** @brief True for a Python float, an integer of is_integer() and a NumPy floating-point number. */
inline bool is_real(pybind11::handle value) {
    if (PyFloat_Check(value.ptr()) || is_integer(value)) { return true; }
    return pybind11::isinstance(value, numpy_classes().floating);
}

inline bool is_complex(pybind11::handle value) {
    if (PyComplex_Check(value.ptr()) || is_real(value)) { return true; }
    return pybind11::isinstance(value, numpy_classes().complexfloating);
}

inline bool is_switch(pybind11::handle value) {
    return PyBool_Check(value.ptr()) || pybind11::isinstance(value, numpy_classes().boolean);
}

/** @brief A number type of the C++ side: an integer or a floating-point type, and no bool and no character. */
template <typename T>
concept Number =
    std::is_arithmetic_v<T> && !std::is_same_v<T, bool> && !pybind11::detail::is_std_char_type<T>::value;

/** @brief A number that Python hands over. It takes a number of is_integer() or is_real() alone, so a bool, an
 *  enumerator and a text raise the TypeError of pybind11, which shows the signature. The stubs name it int or
 *  float. Every number of the bindings is taken through it: strict() and number_setter() put it in place. */
template <Number T>
struct Strict {
    Strict(T number = T()) : value(number) {}  // NOLINT(google-explicit-constructor): a number in its place
    operator T() const noexcept { return value; }  // NOLINT(google-explicit-constructor)
    T value;
};

/** @brief A complex number that Python hands over. It takes a number of is_complex() alone, and the stubs name it
 *  complex. */
struct StrictComplex {
    StrictComplex(std::complex<double> number = {}) : value(number) {}  // NOLINT(google-explicit-constructor)
    operator std::complex<double>() const noexcept { return value; }  // NOLINT(google-explicit-constructor)
    std::complex<double> value;
};

/** @brief A switch that Python hands over. It takes a bool of is_switch() alone, so a number, None and a text raise
 *  the TypeError of pybind11. pybind11 itself reads every object with a truth value as a switch. */
struct StrictBool {
    StrictBool(bool on = false) : value(on) {}  // NOLINT(google-explicit-constructor): a switch in its place
    operator bool() const noexcept { return value; }  // NOLINT(google-explicit-constructor)
    bool value;
};

namespace detail {

/** @brief The type that Python hands over for a declared parameter: a Strict for a number, for an optional number
 *  and for the entries of a vector of numbers, a StrictBool for a switch, and the declared type for everything
 *  else. */
template <typename T>
struct strict_type { using type = T; };

template <typename T>
    requires std::is_same_v<std::remove_cvref_t<T>, bool> &&
             (!std::is_lvalue_reference_v<T> || std::is_const_v<std::remove_reference_t<T>>)
struct strict_type<T> { using type = StrictBool; };

template <>
struct strict_type<std::optional<bool>> { using type = std::optional<StrictBool>; };

template <>
struct strict_type<const std::optional<bool>&> { using type = std::optional<StrictBool>; };

template <typename T>
    requires Number<std::remove_cvref_t<T>> &&
             (!std::is_lvalue_reference_v<T> || std::is_const_v<std::remove_reference_t<T>>)
struct strict_type<T> { using type = Strict<std::remove_cvref_t<T>>; };

template <Number N>
struct strict_type<std::optional<N>> { using type = std::optional<Strict<N>>; };

template <Number N>
struct strict_type<const std::optional<N>&> { using type = std::optional<Strict<N>>; };

template <Number N>
struct strict_type<std::vector<N>> { using type = std::vector<Strict<N>>; };

template <Number N>
struct strict_type<const std::vector<N>&> { using type = std::vector<Strict<N>>; };

template <Number N>
struct strict_type<std::vector<std::vector<N>>> { using type = std::vector<std::vector<Strict<N>>>; };

template <Number N>
struct strict_type<const std::vector<std::vector<N>>&> { using type = std::vector<std::vector<Strict<N>>>; };

template <>
struct strict_type<std::complex<double>> { using type = StrictComplex; };

template <>
struct strict_type<const std::complex<double>&> { using type = StrictComplex; };

template <typename T>
using strict_type_t = typename strict_type<T>::type;

/** @brief Gives the value of the declared type back from what Python handed over. */
template <typename Handed>
struct plain {
    template <typename U>
    static U&& of(U&& value) { return std::forward<U>(value); }
};

template <Number N>
struct plain<Strict<N>> {
    static N of(const Strict<N>& value) { return value.value; }
};

template <Number N>
struct plain<std::optional<Strict<N>>> {
    static std::optional<N> of(const std::optional<Strict<N>>& value) {
        return value ? std::optional<N>(value->value) : std::nullopt;
    }
};

template <Number N>
struct plain<std::vector<Strict<N>>> {
    static std::vector<N> of(const std::vector<Strict<N>>& values) {
        std::vector<N> numbers;
        numbers.reserve(values.size());
        for (const Strict<N>& value : values) { numbers.push_back(value.value); }
        return numbers;
    }
};

template <Number N>
struct plain<std::vector<std::vector<Strict<N>>>> {
    static std::vector<std::vector<N>> of(const std::vector<std::vector<Strict<N>>>& lists) {
        std::vector<std::vector<N>> numbers;
        numbers.reserve(lists.size());
        for (const std::vector<Strict<N>>& list : lists) { numbers.push_back(plain<std::vector<Strict<N>>>::of(list)); }
        return numbers;
    }
};

template <>
struct plain<StrictComplex> {
    static std::complex<double> of(const StrictComplex& value) { return value.value; }
};

template <>
struct plain<StrictBool> {
    static bool of(const StrictBool& value) { return value.value; }
};

template <>
struct plain<std::optional<StrictBool>> {
    static std::optional<bool> of(const std::optional<StrictBool>& value) {
        return value ? std::optional<bool>(value->value) : std::nullopt;
    }
};

/** @brief Calls @p call with the values of the declared types. */
template <typename Call, typename... Args>
decltype(auto) call_plain(Call&& call, strict_type_t<Args>&&... handed) {
    return std::forward<Call>(call)(
        plain<std::remove_cvref_t<strict_type_t<Args>>>::of(std::forward<strict_type_t<Args>>(handed))...);
}

/** @brief The wrapper of strict() for a function object with the call operator R(Args...). */
template <typename F, typename R, typename... Args>
auto strict_function(F function, R (F::*)(Args...) const) {
    return [function = std::move(function)](strict_type_t<Args>... handed) -> R {
        return call_plain<const F&, Args...>(function, std::forward<strict_type_t<Args>>(handed)...);
    };
}

}  // namespace detail

/** @brief Returns a function that takes every number of @p function as a Strict and every switch as a StrictBool,
 *  and calls it with the plain values. It wraps the lambda of a binding, so that the body of the lambda stays as
 *  it is. A function that returns a reference into one of its number or list arguments must not be wrapped: that
 *  argument ends with the call. */
template <typename F>
    requires requires { &std::remove_cvref_t<F>::operator(); }
auto strict(F&& function) {
    using Function = std::remove_cvref_t<F>;
    return detail::strict_function<Function>(std::forward<F>(function), &Function::operator());
}

/** @brief strict() for a free function. */
template <typename R, typename... Args>
auto strict(R (*function)(Args...)) {
    return [function](detail::strict_type_t<Args>... handed) -> R {
        return detail::call_plain<R (*const&)(Args...), Args...>(
            function, std::forward<detail::strict_type_t<Args>>(handed)...);
    };
}

/** @brief strict() for a member function of Class or of one of its bases, bound on Class. */
template <typename Class, typename R, typename Base, typename... Args>
auto strict_method(R (Base::*method)(Args...)) {
    return [method](Class& self, detail::strict_type_t<Args>... handed) -> R {
        const auto call = [&self, method](Args... args) -> R { return (self.*method)(std::forward<Args>(args)...); };
        return detail::call_plain<decltype(call)&, Args...>(call, std::forward<detail::strict_type_t<Args>>(handed)...);
    };
}

/** @brief strict_method() for a const member function. */
template <typename Class, typename R, typename Base, typename... Args>
auto strict_method(R (Base::*method)(Args...) const) {
    return [method](const Class& self, detail::strict_type_t<Args>... handed) -> R {
        const auto call = [&self, method](Args... args) -> R { return (self.*method)(std::forward<Args>(args)...); };
        return detail::call_plain<decltype(call)&, Args...>(call, std::forward<detail::strict_type_t<Args>>(handed)...);
    };
}

/** @brief Returns the getter of a number field, or of a field that is a vector of numbers, for def_property(). */
template <typename Class, typename Field>
auto number_getter(Field Class::*field) {
    return [field](const Class& object) -> Field { return object.*field; };
}

/** @brief Returns the setter of such a field for def_property(). It takes a Strict, as an argument does. */
template <typename Class, typename Field>
auto number_setter(Field Class::*field) {
    static_assert(!std::is_same_v<detail::strict_type_t<Field>, Field>,
                  "number_setter(): a field of this type is not taken strictly");
    return [field](Class& object, detail::strict_type_t<Field> handed) {
        object.*field = detail::plain<detail::strict_type_t<Field>>::of(handed);
    };
}

/** @brief number_getter() for a switch field. */
template <typename Class>
auto switch_getter(bool Class::*field) {
    return number_getter(field);
}

/** @brief number_setter() for a switch field. It takes a StrictBool. */
template <typename Class>
auto switch_setter(bool Class::*field) {
    return number_setter(field);
}

}  // namespace ctrex_py

namespace pybind11::detail {

/** @brief Loads a NumberArray from an array of numbers, or from what converts into one. It stands in the place of
 *  pybind11's loader of an array_t, which converts a boolean mask and an array of objects as well. */
template <typename Scalar>
struct pyobject_caster<ctrex_py::NumberArray<Scalar>> {
    using type = ctrex_py::NumberArray<Scalar>;
    using Base = typename type::Base;

    bool load(handle src, bool convert) {
        if (!src || (!convert && !Base::check_(src))) { return false; }
        const object numbers = ctrex_py::numbers_of(src, !std::is_arithmetic_v<Scalar>);
        if (!numbers) { return false; }
        value = type(Base::ensure(numbers));
        return static_cast<bool>(value);
    }

    static handle cast(const handle& src, return_value_policy /* policy */, handle /* parent */) {
        return src.inc_ref();
    }

    PYBIND11_TYPE_CASTER(type, handle_type_name<Base>::name);
};

/** @brief Loads a StrictBool from a bool of is_switch(). */
template <>
struct type_caster<ctrex_py::StrictBool> {
    PYBIND11_TYPE_CASTER(ctrex_py::StrictBool, const_name("bool"));

    bool load(handle src, bool /* convert */) {
        if (!src || !ctrex_py::is_switch(src)) { return false; }
        const int truth = PyObject_IsTrue(src.ptr());
        if (truth < 0) {
            PyErr_Clear();
            return false;
        }
        value = ctrex_py::StrictBool(truth == 1);
        return true;
    }

    static handle cast(const ctrex_py::StrictBool& src, return_value_policy /* policy */, handle /* parent */) {
        return handle(src.value ? Py_True : Py_False).inc_ref();
    }
};

/** @brief Loads a Strict from a number of is_integer() that fits the type, or from a number of is_real(). The
 *  flag of pybind11's pass without conversion is not used: a number is taken in either pass, and nothing else. */
template <ctrex_py::Number T>
struct type_caster<ctrex_py::Strict<T>> {
    PYBIND11_TYPE_CASTER(ctrex_py::Strict<T>, const_name<std::is_integral_v<T>>("int", "float"));

    bool load(handle src, bool /* convert */) {
        if (!src) { return false; }
        if constexpr (std::is_integral_v<T>) {
            if (!ctrex_py::is_integer(src)) { return false; }
            const auto integer = reinterpret_steal<object>(PyNumber_Index(src.ptr()));
            if (!integer) { return failed(); }
            if constexpr (std::is_signed_v<T>) {
                const long long number = PyLong_AsLongLong(integer.ptr());
                if ((number == -1 && PyErr_Occurred() != nullptr) || !std::in_range<T>(number)) { return failed(); }
                value = ctrex_py::Strict<T>(static_cast<T>(number));
            } else {
                const unsigned long long number = PyLong_AsUnsignedLongLong(integer.ptr());
                if (PyErr_Occurred() != nullptr || !std::in_range<T>(number)) { return failed(); }
                value = ctrex_py::Strict<T>(static_cast<T>(number));
            }
        } else {
            if (!ctrex_py::is_real(src)) { return false; }
            const double number = PyFloat_AsDouble(src.ptr());
            if (number == -1.0 && PyErr_Occurred() != nullptr) { return failed(); }
            value = ctrex_py::Strict<T>(static_cast<T>(number));
        }
        return true;
    }

    static handle cast(const ctrex_py::Strict<T>& src, return_value_policy /* policy */, handle /* parent */) {
        if constexpr (!std::is_integral_v<T>) {
            return PyFloat_FromDouble(static_cast<double>(src.value));
        } else if constexpr (std::is_signed_v<T>) {
            return PyLong_FromLongLong(static_cast<long long>(src.value));
        } else {
            return PyLong_FromUnsignedLongLong(static_cast<unsigned long long>(src.value));
        }
    }

private:
    /** @brief Clears the error of Python, so that pybind11 raises its TypeError, and returns false. */
    static bool failed() {
        PyErr_Clear();
        return false;
    }
};

/** @brief Loads a StrictComplex from a number of is_complex(). */
template <>
struct type_caster<ctrex_py::StrictComplex> {
    PYBIND11_TYPE_CASTER(ctrex_py::StrictComplex, const_name("complex"));

    bool load(handle src, bool /* convert */) {
        if (!src || !ctrex_py::is_complex(src)) { return false; }
        const Py_complex number = PyComplex_AsCComplex(src.ptr());
        if (number.real == -1.0 && PyErr_Occurred() != nullptr) {
            PyErr_Clear();
            return false;
        }
        value = ctrex_py::StrictComplex({number.real, number.imag});
        return true;
    }

    static handle cast(const ctrex_py::StrictComplex& src, return_value_policy /* policy */, handle /* parent */) {
        return PyComplex_FromDoubles(src.value.real(), src.value.imag());
    }
};

}  // namespace pybind11::detail

#endif /* CTREX_PYTHON_BINDING_HELPERS_HPP */
