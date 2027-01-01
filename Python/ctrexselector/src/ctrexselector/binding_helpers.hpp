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
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <cutils/types/ctrex_types.hpp>

namespace ct = ctrex::utils::types;

namespace ctrex_py {

/** @brief An array argument: a complex128 array in column order is taken as it is, and any other array or sequence
 *  (real-valued data, row order) is converted into one. The stubs name it an ArrayLike. */
using ComplexArray = pybind11::array_t<std::complex<double>, pybind11::array::f_style | pybind11::array::forcecast>;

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

}  // namespace ctrex_py

#endif /* CTREX_PYTHON_BINDING_HELPERS_HPP */
