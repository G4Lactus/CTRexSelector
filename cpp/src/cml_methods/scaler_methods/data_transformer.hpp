// ===================================================================================
// data_transformer.hpp
// ===================================================================================
#ifndef CML_METHODS_SCALER_METHODS_DATA_TRANSFORMER_HPP
#define CML_METHODS_SCALER_METHODS_DATA_TRANSFORMER_HPP
// ===================================================================================
/**
 * @file data_transformer.hpp
 *
 * @brief Abstract base class of the scalers, which center and scale the columns of a complex matrix.
 */
// ===================================================================================

// std includes
#include <cstddef>
#include <string>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// utils includes
#include <cutils/openmp/utils_openmp.hpp>
#include <cutils/types/ctrex_types.hpp>

// ===================================================================================

// Embedded into namespace ctrex::ml_methods::scaler_methods
namespace ctrex::ml_methods::scaler_methods {

// ===================================================================================

/** @brief Default bound of the constant-column test, sqrt(machine epsilon), as in the selectors. Centering leaves
 *  the rounding of the mean of a constant column, and the test is relative, so it holds in every unit. */
inline constexpr double constant_column_thresh = 0x1p-26;


/** @brief Abstract base of the scalers: x' = (x - center) / scale for every column, with a complex center and a real
 *  scale. A derived class defines the statistic of a column that becomes its scale, taken around 0 without centering,
 *  as in the scale() of R. The object holds the centers, the scales and its settings. It holds no copy of X and no
 *  pointer to it. Shaped after the class DataTransformer of the reference (data_transformer.hpp). */
class DataTransformer {
public:
    virtual ~DataTransformer() = default;

    // ========================================================================
    // Core Interface
    // ========================================================================

    /** @brief Computes the centers and the scales of the columns of X (n x p), which is only read. A column whose
     *  statistic is at most @p thresh times its raw statistic, the one around 0, is constant. Its scale is the raw
     *  statistic, or 1 for a zero column, and get_dropped_indices() names it.
     *  @throws std::invalid_argument if X is empty, has too few rows, holds a NaN, an infinity or a column whose scale
     *          or centered entry exceeds the range of a double, or if @p thresh lies outside [0, 1). */
    DataTransformer& fit(const Eigen::Ref<const ct::MatrixXcd>& X, double thresh = constant_column_thresh);

    /** @brief Transforms X in place: x' = (x - center) / scale. Its values are not checked.
     *  @throws std::logic_error before fit(), or if a live selector or solver holds memory of X. Nothing is written.
     *  @throws std::invalid_argument if X has another number of columns than the fit. */
    void transform_inplace(Eigen::Ref<ct::MatrixXcd> X) const;

    /** @brief Undoes transform_inplace() in place: x = x' * scale + center. A constant column comes back as well.
     *  Throws as transform_inplace(). */
    void inverse_transform_inplace(Eigen::Ref<ct::MatrixXcd> X_scaled) const;

    /** @brief Fits X and transforms it in place. Throws as fit() and transform_inplace(), and then X is not written
     *  and an earlier fit stays. */
    DataTransformer& fit_transform_inplace(Eigen::Ref<ct::MatrixXcd> X, double thresh = constant_column_thresh);

    /** @brief Returns a transformed copy of X, which is only read. Throws as transform_inplace(), but memory that a
     *  selector or a solver holds can be read. */
    [[nodiscard]] ct::MatrixXcd transform(const Eigen::Ref<const ct::MatrixXcd>& X) const;

    /** @brief Returns a copy of X_scaled on the original scale. X_scaled is only read. Throws as transform(). */
    [[nodiscard]] ct::MatrixXcd inverse_transform(const Eigen::Ref<const ct::MatrixXcd>& X_scaled) const;

    /** @brief Fits X and returns a transformed copy of it. X is only read. Throws as fit(). */
    [[nodiscard]] ct::MatrixXcd fit_transform(const Eigen::Ref<const ct::MatrixXcd>& X,
                                              double thresh = constant_column_thresh);

    // ========================================================================
    // Accessors
    // ========================================================================

    /** @brief Returns the complex centers of the columns, zeros without centering.
     *  @throws std::logic_error before fit(). */
    [[nodiscard]] const ct::VectorXcd& get_centers() const;

    /** @brief Returns the real scales of the columns, ones without scaling.
     *  @throws std::logic_error before fit(). */
    [[nodiscard]] const ct::VectorXd& get_scales() const;

    /** @brief Returns the 0-based indices of the constant columns, ascending. It is empty without scaling.
     *  @throws std::logic_error before fit(). */
    [[nodiscard]] const std::vector<std::size_t>& get_dropped_indices() const;

    /** @brief Returns whether the columns are centered. */
    [[nodiscard]] bool get_center() const noexcept { return center_; }

    /** @brief Returns whether the columns are scaled. */
    [[nodiscard]] bool get_scale() const noexcept { return scale_; }

    /** @brief Returns whether a fit succeeded so far. */
    [[nodiscard]] bool is_fitted() const noexcept { return fitted_; }

    /** @brief Returns the thread budget of the column passes. */
    [[nodiscard]] int get_num_threads() const noexcept { return n_threads_; }

    /** @brief Sets the thread budget of the column passes. One thread computes a column, so no result depends on it.
     *  @throws std::invalid_argument if @p n_threads is below 1 (the budget stays). */
    void set_num_threads(int n_threads);

    /** @brief Returns the name of the class, which starts its error texts. */
    [[nodiscard]] virtual std::string get_name() const = 0;

protected:
    /** @brief Constructs the base with the two switches and the thread budget of the column passes.
     *  @param name Name of the derived class for the error text. get_name() is not there yet in this constructor.
     *  @throws std::invalid_argument if @p n_threads is below 1. */
    DataTransformer(const char* name, bool center, bool scale, int n_threads);

    // Protected, so that no object is cut down to its base
    DataTransformer(const DataTransformer&) = default;
    DataTransformer& operator=(const DataTransformer&) = default;
    DataTransformer(DataTransformer&&) noexcept = default;
    DataTransformer& operator=(DataTransformer&&) noexcept = default;

    /** @brief Returns the statistic of a column around @p center, a number >= 0 that follows the unit: c times the
     *  column and the center give c times the statistic. fit() asks for the one around the center and for the raw
     *  one around 0, and it measures a column again in a smaller unit when one of them is not finite.
     *  Several threads can call it, and it must not throw. */
    [[nodiscard]] virtual double compute_scale_stat(const Eigen::Ref<const ct::VectorXcd>& col,
                                                    ct::Scalar center) const = 0;

    /** @brief Returns whether the squared norm of @p n complex entries kept its digits: it is finite, and the squares
     *  that underflowed lie below its rounding. A statistic takes the stable norm of the column otherwise. */
    [[nodiscard]] static bool is_squared_norm_accurate(double squared_norm, Eigen::Index n) noexcept;

    /** @brief Refuses a number of rows for which the statistic is not defined. The base accepts every one.
     *  @throws std::invalid_argument from a derived class. */
    virtual void check_fit_preconditions(Eigen::Index n_rows) const;

private:
    /** @brief Throws std::logic_error that names @p method when no fit succeeded so far. */
    void require_fitted(const char* method) const;

    /** @brief Refuses a transform before fit() and a matrix @p name with another number of columns than the fit. */
    void check_transform(const char* method, const char* name, Eigen::Index n_cols) const;

    /** @brief The column pass of the transforms, without a check. */
    void apply(Eigen::Ref<ct::MatrixXcd> X) const;

    /** @brief The column pass of the inverse transforms, without a check. */
    void apply_inverse(Eigen::Ref<ct::MatrixXcd> X_scaled) const;

    /** @brief Complex center of each column, zeros without centering. */
    ct::VectorXcd centers_;

    /** @brief Real scale of each column, ones without scaling. */
    ct::VectorXd scales_;

    /** @brief 0-based indices of the constant columns, ascending. */
    std::vector<std::size_t> dropped_indices_;

    /** @brief Whether the columns are centered. */
    bool center_;

    /** @brief Whether the columns are scaled. */
    bool scale_;

    /** @brief True after a fit. */
    bool fitted_ = false;

    /** @brief Thread budget of the column passes, at least 1. */
    int n_threads_;
};

// ===================================================================================

} /* End of namespace ctrex::ml_methods::scaler_methods */

#endif /* CML_METHODS_SCALER_METHODS_DATA_TRANSFORMER_HPP */
