#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <ctrex_selector_methods/ad/ctrex_utils/ctrex_data_normalizer.hpp>
#include <cutils/buffer_registry.hpp>
#include <cutils/datageneration/utils_dummygen.hpp>
#include <cml_methods/scaler_methods/complex_scaler.hpp>
#include <cml_methods/scaler_methods/lp_norm_scaler.hpp>
#include <cml_methods/scaler_methods/z_score_scaler.hpp>
#include <cutils/types/ctrex_types.hpp>

namespace bufreg = ctrex::utils::buffer_registry;
namespace scaler = ctrex::ml_methods::scaler_methods;
namespace dummygen = ctrex::utils::datageneration::dummygen;
namespace dn = ctrex::ctrex_selector_methods::ad::utils::data_normalizer;
namespace ct = ctrex::utils::types;

namespace ctrex::test::ml_methods {

class ComplexScalerTest : public ::testing::Test {
protected:
    static constexpr Eigen::Index n_ = 100;
    static constexpr Eigen::Index p_ = 10;

    ct::MatrixXcd X_;

    void SetUp() override {
        X_.resize(n_, p_);
        dummygen::generate_dummies(X_, n_, p_, 7);
        // Give the columns non-trivial means and scales
        for (Eigen::Index j = 0; j < p_; ++j) {
            X_.col(j) = X_.col(j) * ct::Scalar(2.0 + double(j), -1.0)
                        + ct::VectorXcd::Constant(n_, ct::Scalar(1.0, 3.0));
        }
    }
};

TEST_F(ComplexScalerTest, CentersAndScalesToUnitStd) {
    scaler::ZScoreScaler().fit_transform_inplace(X_);

    for (Eigen::Index j = 0; j < p_; ++j) {
        // Zero complex mean
        EXPECT_NEAR(std::abs(X_.col(j).mean()), 0.0, 1e-12);
        // Unit magnitude-based std: sum |x|^2 = n - 1
        EXPECT_NEAR(X_.col(j).squaredNorm(), double(n_ - 1), 1e-9);
    }
}

TEST_F(ComplexScalerTest, NearConstantColumnIsProtected) {
    X_.col(2).setConstant(ct::Scalar(5.0, -5.0));
    scaler::ZScoreScaler z_score;
    z_score.fit_transform_inplace(X_);

    // The mean of this column has no rounding, so zeros are left, and its raw statistic becomes the scale
    for (Eigen::Index i = 0; i < n_; ++i) {
        EXPECT_DOUBLE_EQ(X_(i, 2).real(), 0.0);
        EXPECT_DOUBLE_EQ(X_(i, 2).imag(), 0.0);
    }
    EXPECT_DOUBLE_EQ(z_score.get_scales()(2), std::sqrt(50.0 * double(n_) / double(n_ - 1)));
    EXPECT_EQ(z_score.get_dropped_indices(), std::vector<std::size_t>{2});
}

/** @brief The constant column is found whatever its value is: the mean of equal numbers is rounded, and centering
 *  leaves its residue, which is no column to scale. */
TEST_F(ComplexScalerTest, AConstantColumnWithARoundedMeanIsProtected) {
    for (const auto& [n, p] : {std::pair<Eigen::Index, Eigen::Index>{30, 100}, {100, 10}, {1000, 10}}) {
        const double norm_of_a_scaled_column = std::sqrt(static_cast<double>(n - 1));
        for (const ct::Scalar value : {ct::Scalar(1234.567, 0.1), ct::Scalar(0.1, 0.0), ct::Scalar(1.0 / 3.0, 0.7),
                                       ct::Scalar(-7e5, 3e-3), ct::Scalar(1e-30, 3e-31), ct::Scalar(0.0, 0.0)}) {
            ct::MatrixXcd X(n, p);
            dummygen::generate_dummies(X, static_cast<std::size_t>(n), static_cast<std::size_t>(p), 7);
            X.col(3).setConstant(value);
            scaler::ZScoreScaler z_score;
            z_score.fit_transform_inplace(X);
            // The sum of n equal numbers is off by at most n times half the machine epsilon
            EXPECT_LE(X.col(3).norm(), static_cast<double>(n) * ct::epsilon * norm_of_a_scaled_column)
                << value << ", n = " << n;
            EXPECT_EQ(z_score.get_dropped_indices(), std::vector<std::size_t>{3}) << value << ", n = " << n;
            EXPECT_NEAR(X.col(4).squaredNorm(), static_cast<double>(n - 1), 1e-9) << value << ", n = " << n;
        }
    }
}

/** @brief The inverse transform gives the matrix back up to rounding, with a constant column whose mean is rounded, a
 *  nearly constant one and a zero one as well. */
TEST_F(ComplexScalerTest, TheInverseTransformGivesAConstantColumnBack) {
    for (const auto& [n, p] : {std::pair<Eigen::Index, Eigen::Index>{30, 100}, {100, 10}}) {
        for (const double units : {1e-100, 1.0, 1e100}) {
            ct::MatrixXcd X(n, p);
            dummygen::generate_dummies(X, static_cast<std::size_t>(n), static_cast<std::size_t>(p), 7);
            X.col(3).setConstant(ct::Scalar(1234.567, 0.1));
            X.col(5) = ct::VectorXcd::Ones(n) + 0.5 * scaler::constant_column_thresh * X.col(5);
            X.col(8).setZero();
            X *= units;
            const ct::MatrixXcd before = X;

            scaler::ZScoreScaler z_score;
            z_score.fit_transform_inplace(X);
            EXPECT_EQ(z_score.get_dropped_indices(), (std::vector<std::size_t>{3, 5, 8})) << "units " << units;
            z_score.inverse_transform_inplace(X);
            for (Eigen::Index j = 0; j < p; ++j) {
                EXPECT_LE((X.col(j) - before.col(j)).norm(), 1e-14 * before.col(j).norm())
                    << "units " << units << ", n = " << n << ", column " << j;
            }
        }
    }
}

/** @brief The test of the constant column is relative and the one of the selectors under center = true: a column in
 *  small units is scaled as in any other, and of two columns next to the bound both take the same one. */
TEST_F(ComplexScalerTest, TheConstantColumnTestIsTheOneOfTheSelectors) {
    for (const double units : {1e-100, 1e-20, 1.0, 1e20, 1e100}) {
        for (const double sd : {0.5, 2.0}) {
            // Mean 1 and deviations of about half and twice the bound times the mean, in the given units
            ct::MatrixXcd X(n_, 1);
            dummygen::generate_dummies(X, static_cast<std::size_t>(n_), 1, 21);
            X = units * (ct::MatrixXcd::Ones(n_, 1) + sd * dn::constant_column_ratio * X);
            bool refused = false;
            try {
                (void)dn::validate_X(X, /*center=*/true);
            } catch (const std::invalid_argument&) {
                refused = true;
            }
            EXPECT_EQ(refused, sd < 1.0) << "units " << units << ", sd " << sd;
            scaler::ZScoreScaler z_score;
            z_score.fit_transform_inplace(X);
            EXPECT_EQ(z_score.get_dropped_indices().size(), refused ? 1u : 0u) << "units " << units << ", sd " << sd;
            if (refused) {
                EXPECT_LE(X.col(0).norm(), dn::constant_column_ratio * std::sqrt(static_cast<double>(n_ - 1)))
                    << "units " << units;
            } else {
                EXPECT_NEAR(X.col(0).squaredNorm(), static_cast<double>(n_ - 1), 1e-9) << "units " << units;
            }

            ct::MatrixXcd ordinary = units * X_;
            scaler::ZScoreScaler().fit_transform_inplace(ordinary);
            for (Eigen::Index j = 0; j < p_; ++j) {
                EXPECT_NEAR(ordinary.col(j).squaredNorm(), static_cast<double>(n_ - 1), 1e-9) << "units " << units;
            }
        }
    }
}

/** @brief A column that varies is scaled also where its raw squared norm overflows and the one of its deviations does
 *  not. The infinite raw norm says nothing about them. */
TEST_F(ComplexScalerTest, AVaryingColumnWhoseRawNormOverflowsIsScaled) {
    for (const auto& [n, p] : {std::pair<Eigen::Index, Eigen::Index>{20, 30}, {100, 3}}) {
        ct::MatrixXcd X(n, p);
        dummygen::generate_dummies(X, static_cast<std::size_t>(n), static_cast<std::size_t>(p), 5);
        X = 3e153 * (ct::MatrixXcd::Ones(n, p) + 1e-3 * X);
        ASSERT_GT(X.col(0).squaredNorm(), std::numeric_limits<double>::max()) << "n = " << n;
        scaler::ZScoreScaler().fit_transform_inplace(X);
        for (Eigen::Index j = 0; j < p; ++j) {
            EXPECT_NEAR(X.col(j).squaredNorm(), static_cast<double>(n - 1), 1e-9) << "n = " << n << ", column " << j;
        }
    }
}

/** @brief The two norms: a centered and scaled column has the L2 norm 1, or the L1 norm 1, and its scale is the norm
 *  of the centered column. */
TEST_F(ComplexScalerTest, LpNormScalerGivesAColumnTheNormOne) {
    using NormType = scaler::LpNormScaler::NormType;
    for (const NormType norm_type : {NormType::L2, NormType::L1}) {
        const bool l1 = norm_type == NormType::L1;
        ct::MatrixXcd X = X_;
        scaler::LpNormScaler lp_norm(norm_type);
        lp_norm.fit_transform_inplace(X);
        EXPECT_EQ(lp_norm.get_norm_type(), norm_type);
        EXPECT_TRUE(lp_norm.get_dropped_indices().empty());
        for (Eigen::Index j = 0; j < p_; ++j) {
            const ct::VectorXcd centered = (X_.col(j).array() - X_.col(j).mean()).matrix();
            const double norm_of_centered = l1 ? centered.lpNorm<1>() : centered.norm();
            EXPECT_NEAR(lp_norm.get_scales()(j), norm_of_centered, 1e-12 * norm_of_centered) << "L1 " << l1;
            EXPECT_NEAR(std::abs(X.col(j).mean()), 0.0, 1e-12) << "L1 " << l1 << ", column " << j;
            EXPECT_NEAR(l1 ? X.col(j).lpNorm<1>() : X.col(j).norm(), 1.0, 1e-12) << "L1 " << l1 << ", column " << j;
        }
    }
}

/** @brief The switches: without centering the centers are zeros and the deviation is taken around 0, so the mean
 *  stays. Without scaling the scales are ones and a column is centered only. */
TEST_F(ComplexScalerTest, TheSwitchesTurnCenteringAndScalingOff) {
    ct::MatrixXcd X = X_;
    scaler::ZScoreScaler not_centered(/*center=*/false, /*scale=*/true);
    not_centered.fit_transform_inplace(X);
    EXPECT_FALSE(not_centered.get_center());
    EXPECT_EQ(not_centered.get_centers().cwiseAbs().maxCoeff(), 0.0);
    for (Eigen::Index j = 0; j < p_; ++j) {
        const double deviation_around_zero = std::sqrt(X_.col(j).squaredNorm() / static_cast<double>(n_ - 1));
        EXPECT_NEAR(not_centered.get_scales()(j), deviation_around_zero, 1e-12 * deviation_around_zero);
        EXPECT_NEAR(X.col(j).squaredNorm(), static_cast<double>(n_ - 1), 1e-9) << "column " << j;
        EXPECT_NEAR(std::abs(X.col(j).mean() - X_.col(j).mean() / deviation_around_zero), 0.0, 1e-12);
    }

    X = X_;
    scaler::ZScoreScaler not_scaled(/*center=*/true, /*scale=*/false);
    not_scaled.fit_transform_inplace(X);
    EXPECT_FALSE(not_scaled.get_scale());
    EXPECT_EQ((not_scaled.get_scales() - ct::VectorXd::Ones(p_)).cwiseAbs().maxCoeff(), 0.0);
    EXPECT_TRUE(not_scaled.get_dropped_indices().empty());
    for (Eigen::Index j = 0; j < p_; ++j) {
        const ct::VectorXcd centered = (X_.col(j).array() - X_.col(j).mean()).matrix();
        EXPECT_LE((X.col(j) - centered).norm(), 1e-12 * centered.norm()) << "column " << j;
    }
}

/** @brief One row: the z-score refuses it with scale on, because it divides by n - 1, and takes it with scale off.
 *  The norm of one entry is defined, so LpNormScaler takes the row and divides an entry by its modulus. */
TEST_F(ComplexScalerTest, ZScoreScalerRefusesOneRowAndLpNormScalerTakesIt) {
    const ct::MatrixXcd row = X_.topRows(1);
    try {
        scaler::ZScoreScaler().fit(row);
        ADD_FAILURE() << "the z-score of one row was fitted";
    } catch (const std::invalid_argument& e) {
        EXPECT_STREQ(e.what(), "ZScoreScaler: fit(): the number of rows of X must be >= 2 with scale on, because the "
                               "standard deviation divides by n - 1. Got: 1");
    }
    EXPECT_NO_THROW(scaler::ZScoreScaler(/*center=*/true, /*scale=*/false).fit(row));

    scaler::LpNormScaler lp_norm(scaler::LpNormScaler::NormType::L2, /*center=*/false);
    const ct::MatrixXcd scaled = lp_norm.fit_transform(row);
    for (Eigen::Index j = 0; j < p_; ++j) {
        EXPECT_NEAR(std::abs(scaled(0, j)), 1.0, 1e-14) << "column " << j;
    }
}

/** @brief A NaN and an infinity are refused with the text that names the first entry, and the earlier fit stays. */
TEST_F(ComplexScalerTest, FitRefusesAValueThatIsNotFiniteAndKeepsTheEarlierFit) {
    scaler::ZScoreScaler z_score;
    z_score.fit(X_);
    const ct::VectorXd scales = z_score.get_scales();

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double infinity = std::numeric_limits<double>::infinity();
    for (const ct::Scalar bad : {ct::Scalar(nan, 0.0), ct::Scalar(0.0, infinity)}) {
        ct::MatrixXcd X = 2.0 * X_;
        X(4, 6) = bad;
        X(9, 8) = bad;  // a later column, which the text does not name
        try {
            z_score.fit(X);
            ADD_FAILURE() << "a matrix with " << bad << " was fitted";
        } catch (const std::invalid_argument& e) {
            EXPECT_STREQ(e.what(), "ZScoreScaler: fit(): X(4, 6) is not finite (NaN or Inf in the real or imaginary "
                                   "part; 0-based index).");
        }
        EXPECT_TRUE(z_score.is_fitted());
        EXPECT_EQ((z_score.get_scales() - scales).cwiseAbs().maxCoeff(), 0.0) << bad;
    }
}

/** @brief A thread budget below 1 is refused by the constructors and by set_num_threads() with the name of the
 *  class, and the budget stays. */
TEST_F(ComplexScalerTest, AThreadBudgetBelowOneIsRefused) {
    try {
        (void)scaler::ZScoreScaler(/*center=*/true, /*scale=*/true, /*n_threads=*/0);
        ADD_FAILURE() << "a scaler with a budget of 0 threads was constructed";
    } catch (const std::invalid_argument& e) {
        EXPECT_STREQ(e.what(), "ZScoreScaler: n_threads must be >= 1. Got: 0");
    }
    try {
        (void)scaler::LpNormScaler(scaler::LpNormScaler::NormType::L2, true, true, /*n_threads=*/-2);
        ADD_FAILURE() << "a scaler with a budget of -2 threads was constructed";
    } catch (const std::invalid_argument& e) {
        EXPECT_STREQ(e.what(), "LpNormScaler: n_threads must be >= 1. Got: -2");
    }

    scaler::ZScoreScaler z_score(/*center=*/true, /*scale=*/true, /*n_threads=*/2);
    try {
        z_score.set_num_threads(0);
        ADD_FAILURE() << "a budget of 0 threads was set";
    } catch (const std::invalid_argument& e) {
        EXPECT_STREQ(e.what(), "ZScoreScaler: n_threads must be >= 1. Got: 0");
    }
    EXPECT_EQ(z_score.get_num_threads(), 2);
    z_score.set_num_threads(1);
    EXPECT_EQ(z_score.get_num_threads(), 1);
}

/** @brief Before a fit the transforms and the getters of the fit throw std::logic_error with the name of the class
 *  and of the method, and nothing is written. */
TEST_F(ComplexScalerTest, ATransformBeforeAFitIsRefused) {
    const scaler::ZScoreScaler z_score;
    const ct::MatrixXcd before = X_;
    EXPECT_FALSE(z_score.is_fitted());
    try {
        z_score.transform_inplace(X_);
        ADD_FAILURE() << "a transform ran before a fit";
    } catch (const std::logic_error& e) {
        EXPECT_STREQ(e.what(), "ZScoreScaler: transform_inplace() called before fit().");
    }
    EXPECT_THROW(z_score.inverse_transform_inplace(X_), std::logic_error);
    EXPECT_EQ((X_ - before).cwiseAbs().maxCoeff(), 0.0);
    EXPECT_THROW((void)z_score.transform(X_), std::logic_error);
    EXPECT_THROW((void)z_score.inverse_transform(X_), std::logic_error);
    EXPECT_THROW((void)z_score.get_centers(), std::logic_error);
    EXPECT_THROW((void)z_score.get_scales(), std::logic_error);
    EXPECT_THROW((void)z_score.get_dropped_indices(), std::logic_error);
}

/** @brief A column whose sum exceeds the range of a double is scaled when its mean and its scale lie within it: the
 *  entries are divided by the number of rows before they are summed. */
TEST_F(ComplexScalerTest, AColumnWhoseSumLeavesTheRangeIsScaled) {
    const double unit = 1e306;
    ct::MatrixXcd X = unit * X_;
    ASSERT_GT(std::abs(X.col(0).sum().imag()), std::numeric_limits<double>::max());
    scaler::ZScoreScaler in_the_unit_one;
    in_the_unit_one.fit(X_);
    scaler::ZScoreScaler z_score;
    z_score.fit_transform_inplace(X);
    for (Eigen::Index j = 0; j < p_; ++j) {
        const ct::Scalar center = in_the_unit_one.get_centers()(j);
        const double scale = in_the_unit_one.get_scales()(j);
        EXPECT_LE(std::abs(z_score.get_centers()(j) / unit - center), 1e-12 * std::abs(center)) << "column " << j;
        EXPECT_NEAR(z_score.get_scales()(j) / unit, scale, 1e-12 * scale) << "column " << j;
        EXPECT_NEAR(X.col(j).squaredNorm(), static_cast<double>(n_ - 1), 1e-9) << "column " << j;
    }
}

/** @brief A column whose entry minus the mean leaves the range is refused with its number, with centering alone as
 *  with scaling. */
TEST_F(ComplexScalerTest, AColumnWhoseCenteredEntryLeavesTheRangeIsRefused) {
    ct::MatrixXcd X = X_.topRows(3);
    X.col(4) << 1.7e308, -1.0e308, -1.0e308;  // the mean is -1e307, and 1.7e308 + 1e307 is beyond the range
    for (const bool scale : {false, true}) {
        scaler::ZScoreScaler z_score(/*center=*/true, scale);
        try {
            z_score.fit(X);
            ADD_FAILURE() << "the column was fitted, scale " << scale;
        } catch (const std::invalid_argument& e) {
            EXPECT_STREQ(e.what(), "ZScoreScaler: fit(): the sum or the norm of column 4 of X exceeds the range of a "
                                   "double. Scale X down.");
        }
        EXPECT_FALSE(z_score.is_fitted());
    }
}

/** @brief A column that varies is scaled also where its statistic about 0 is beyond the range: a statistic follows
 *  the unit, so the column is measured in a smaller one. The scale is the one of the unit 1 times the unit. */
TEST_F(ComplexScalerTest, AVaryingColumnWhoseNormAboutZeroLeavesTheRangeIsScaled) {
    const double unit = 2e307;
    ct::MatrixXcd in_the_unit_one(n_, 1);
    dummygen::generate_dummies(in_the_unit_one, static_cast<std::size_t>(n_), 1, 11);
    in_the_unit_one = ct::MatrixXcd::Ones(n_, 1) + 0.01 * in_the_unit_one;
    const ct::MatrixXcd large = unit * in_the_unit_one;
    ASSERT_GT(large.col(0).stableNorm(), std::numeric_limits<double>::max());

    using NormType = scaler::LpNormScaler::NormType;
    scaler::ZScoreScaler z_score;
    scaler::ZScoreScaler z_score_of_one;
    scaler::LpNormScaler l2(NormType::L2);
    scaler::LpNormScaler l2_of_one(NormType::L2);
    scaler::LpNormScaler l1(NormType::L1);
    scaler::LpNormScaler l1_of_one(NormType::L1);
    const auto expect_scaled = [&](scaler::DataTransformer& of_large, scaler::DataTransformer& of_one,
                                   const std::string& name) {
        const ct::MatrixXcd scaled = of_large.fit_transform(large);
        const ct::MatrixXcd expected = of_one.fit_transform(in_the_unit_one);
        const double scale = of_one.get_scales()(0);
        EXPECT_NEAR(of_large.get_scales()(0) / unit, scale, 1e-10 * scale) << name;
        EXPECT_TRUE(of_large.get_dropped_indices().empty()) << name;
        EXPECT_LE((scaled - expected).norm(), 1e-9 * expected.norm()) << name;
    };
    expect_scaled(z_score, z_score_of_one, "z-score");
    expect_scaled(l2, l2_of_one, "L2");
    expect_scaled(l1, l1_of_one, "L1");
}

/** @brief A constant column whose norm is beyond the range is listed when its scale fits: the z-score divides it by
 *  its statistic about 0, the modulus of the constant times sqrt(n / (n - 1)). The L2 norm of the same column is
 *  beyond the range, so LpNormScaler refuses it. */
TEST_F(ComplexScalerTest, AConstantColumnBeyondTheRangeIsListedOrRefused) {
    ct::MatrixXcd X = X_;
    X.col(5).setConstant(ct::Scalar(2e307, 0.0));
    scaler::ZScoreScaler z_score;
    z_score.fit(X);
    EXPECT_EQ(z_score.get_dropped_indices(), std::vector<std::size_t>{5});
    const double scale = 2e307 * std::sqrt(static_cast<double>(n_) / static_cast<double>(n_ - 1));
    EXPECT_NEAR(z_score.get_scales()(5), scale, 1e-12 * scale);

    try {
        scaler::LpNormScaler().fit(X);
        ADD_FAILURE() << "a constant column with an L2 norm beyond the range was fitted";
    } catch (const std::invalid_argument& e) {
        EXPECT_STREQ(e.what(), "LpNormScaler: fit(): the sum or the norm of column 5 of X exceeds the range of a "
                               "double. Scale X down.");
    }
}

TEST_F(ComplexScalerTest, CenterY) {
    ct::VectorXcd y(4);
    y << ct::Scalar(1.0, 1.0), ct::Scalar(3.0, -1.0),
         ct::Scalar(-2.0, 2.0), ct::Scalar(2.0, 2.0);

    const ct::Scalar mean = scaler::center_y_inplace(y);
    EXPECT_NEAR(std::abs(mean - ct::Scalar(1.0, 1.0)), 0.0, 1e-15);
    EXPECT_NEAR(std::abs(y.mean()), 0.0, 1e-15);
}

/** @brief The in-place scalers refuse memory that a live writer holds and write nothing then: the whole
 *  matrix, a block that overlaps the held columns and a column of them. The blocks on both sides are scaled,
 *  and so is everything once the holder is gone. */
TEST_F(ComplexScalerTest, TheInPlaceScalersRefuseMemoryThatAWriterHolds) {
    const ct::MatrixXcd before = X_;
    const std::string held = " shares memory with a matrix that a live CT-Rex selector or CT-solver holds";
    {
        // A writer holds the columns 2 to 7, as a selector or a solver does on its design
        const std::size_t six_columns = static_cast<std::size_t>(6 * n_) * sizeof(ct::Scalar);
        const bufreg::BufferClaim holder(X_.data() + 2 * n_, six_columns, "holder");

        // The whole matrix starts in front of the held columns and reaches into them
        try {
            scaler::ZScoreScaler().fit_transform_inplace(X_);
            ADD_FAILURE() << "a held matrix was scaled in place";
        } catch (const std::logic_error& e) {
            EXPECT_EQ(std::string(e.what()).rfind("ZScoreScaler: fit_transform_inplace(): X" + held, 0), 0u)
                << e.what();
        }
        auto overlap = X_.middleCols(6, 3);  // columns 6 to 8
        EXPECT_THROW(scaler::ZScoreScaler().fit_transform_inplace(overlap), std::logic_error);
        auto column = X_.col(3);
        try {
            scaler::center_y_inplace(column);
            ADD_FAILURE() << "a column of a held matrix was centered in place";
        } catch (const std::logic_error& e) {
            EXPECT_EQ(std::string(e.what()).rfind("center_y_inplace: y" + held, 0), 0u) << e.what();
        }
        EXPECT_EQ((X_ - before).cwiseAbs().maxCoeff(), 0.0);  // no refusal wrote anything

        // The columns in front of the held ones and behind them are scaled
        auto in_front = X_.leftCols(2);  // columns 0 and 1
        EXPECT_NO_THROW(scaler::ZScoreScaler().fit_transform_inplace(in_front));
        auto behind = X_.col(8);
        EXPECT_NO_THROW(scaler::ZScoreScaler().fit_transform_inplace(behind));
        EXPECT_NEAR(X_.col(1).squaredNorm(), static_cast<double>(n_ - 1), 1e-9);
        EXPECT_NEAR(X_.col(8).squaredNorm(), static_cast<double>(n_ - 1), 1e-9);
        EXPECT_EQ((X_.middleCols(2, 6) - before.middleCols(2, 6)).cwiseAbs().maxCoeff(), 0.0);

        // An expression without direct access to its memory cannot be asked and is centered
        auto reversed = X_.rightCols(1).reverse();
        EXPECT_NO_THROW(scaler::center_y_inplace(reversed));
    }

    // The holder is gone
    EXPECT_NO_THROW(scaler::ZScoreScaler().fit_transform_inplace(X_));
    EXPECT_NEAR(X_.col(3).squaredNorm(), static_cast<double>(n_ - 1), 1e-9);
    auto column = X_.col(3);
    EXPECT_NO_THROW(scaler::center_y_inplace(column));
}

} /* End of namespace ctrex::test::ml_methods */
