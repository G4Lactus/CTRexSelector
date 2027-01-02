// ===================================================================================
// z_score_scaler.hpp
// ===================================================================================
#ifndef CML_METHODS_SCALER_METHODS_Z_SCORE_SCALER_HPP
#define CML_METHODS_SCALER_METHODS_Z_SCORE_SCALER_HPP
// ===================================================================================
/**
 * @file z_score_scaler.hpp
 *
 * @brief Scaler that divides the columns of a complex matrix by their sample standard deviation.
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

/** @brief Z-score scaling: the scale of a column is sqrt(sum |x - center|^2 / (n - 1)), the standard deviation of its
 *  complex values about their mean. A scaled column has the squared norm n - 1. Without centering the sum is taken
 *  around 0, as ScalingMode::ZSCORE of the selectors does it. One row is refused when scale is on. A solver that
 *  reads a centered X needs a centered y (center_y_inplace()) and precentered = true. Shaped after the class of the
 *  reference (z_score_scaler.hpp). */
class ZScoreScaler : public DataTransformer {
public:
    /** @brief Constructs the scaler with its settings.
     *  @param center Subtract the complex mean of each column. @param scale Divide by the standard deviation.
     *  @param n_threads Thread budget of the column passes (default: that of the library).
     *  @throws std::invalid_argument if @p n_threads is below 1. */
    explicit ZScoreScaler(bool center = true, bool scale = true,
                          int n_threads = ctrex::utils::openmp::get_num_threads())
        : DataTransformer("ZScoreScaler", center, scale, n_threads) {}

    /** @brief Returns "ZScoreScaler". */
    [[nodiscard]] std::string get_name() const override { return "ZScoreScaler"; }

protected:
    /** @brief Returns the standard deviation of a column around @p center, with the denominator n - 1. */
    [[nodiscard]] double compute_scale_stat(const Eigen::Ref<const ct::VectorXcd>& col,
                                            ct::Scalar center) const override;

    /** @brief Refuses fewer than two rows when the columns are scaled, because the denominator is n - 1.
     *  @throws std::invalid_argument with the number of rows. */
    void check_fit_preconditions(Eigen::Index n_rows) const override;
};

// ===================================================================================

} /* End of namespace ctrex::ml_methods::scaler_methods */

#endif /* CML_METHODS_SCALER_METHODS_Z_SCORE_SCALER_HPP */
