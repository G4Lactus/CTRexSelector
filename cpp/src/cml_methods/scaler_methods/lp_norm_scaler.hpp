// ===================================================================================
// lp_norm_scaler.hpp
// ===================================================================================
#ifndef CML_METHODS_SCALER_METHODS_LP_NORM_SCALER_HPP
#define CML_METHODS_SCALER_METHODS_LP_NORM_SCALER_HPP
// ===================================================================================
/**
 * @file lp_norm_scaler.hpp
 *
 * @brief Scaler that divides the columns of a complex matrix by their L1 or L2 norm.
 */
// ===================================================================================

// std includes
#include <string>

// Eigen includes
#include <Eigen/Dense>

// ml_methods includes
#include <cml_methods/scaler_methods/data_transformer.hpp>

// utils includes
#include <cutils/openmp/utils_openmp.hpp>
#include <cutils/types/ctrex_types.hpp>

// ===================================================================================

// Embedded into namespace ctrex::ml_methods::scaler_methods
namespace ctrex::ml_methods::scaler_methods {

// ===================================================================================

/** @brief Lp-norm scaling: the scale of a column is the L1 or the L2 norm of x - center, so a scaled column has the
 *  norm 1. Without centering it is the norm of the column as it is. L2 is the scale that the solvers give a column,
 *  and a lambda2 is stated for it. One row is taken, because the norm of one entry is defined. A solver that reads a
 *  centered X needs a centered y (center_y_inplace()) and precentered = true. Shaped after the class of the reference
 *  (lp_norm_scaler.hpp). */
class LpNormScaler : public DataTransformer {
public:
    /** @brief Norm of a column. */
    enum class NormType {
        /** @brief Sum of the moduli. */
        L1,
        /** @brief Euclidean norm, sqrt(sum |x|^2). Default. */
        L2
    };

    /** @brief Constructs the scaler with its settings.
     *  @param norm_type Norm of a column. @param center Subtract the complex mean of each column.
     *  @param scale Divide by the norm. @param n_threads Thread budget of the column passes (default: that of the
     *  library).
     *  @throws std::invalid_argument if @p norm_type is unknown or @p n_threads is below 1. */
    explicit LpNormScaler(NormType norm_type = NormType::L2, bool center = true, bool scale = true,
                          int n_threads = ctrex::utils::openmp::get_num_threads());

    /** @brief Returns "LpNormScaler". */
    [[nodiscard]] std::string get_name() const override { return "LpNormScaler"; }

    /** @brief Returns the norm of the scaler. */
    [[nodiscard]] NormType get_norm_type() const noexcept { return norm_type_; }

protected:
    /** @brief Returns the L1 or the L2 norm of a column around @p center. */
    [[nodiscard]] double compute_scale_stat(const Eigen::Ref<const ct::VectorXcd>& col,
                                            ct::Scalar center) const override;

private:
    /** @brief Norm of a column. */
    NormType norm_type_;
};

// ===================================================================================

} /* End of namespace ctrex::ml_methods::scaler_methods */

#endif /* CML_METHODS_SCALER_METHODS_LP_NORM_SCALER_HPP */
