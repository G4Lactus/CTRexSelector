// ===================================================================================
// fixture_io.hpp
// ===================================================================================
#ifndef CTREX_TESTS_SUPPORT_FIXTURE_IO_HPP
#define CTREX_TESTS_SUPPORT_FIXTURE_IO_HPP
// ===================================================================================
/**
 * @file fixture_io.hpp
 *
 * @brief CSV fixture loading helpers for the R-reference comparison tests.
 *
 * @details Real matrices are stored as plain comma-separated values; complex
 * matrices as a pair of files "<name>_re.csv" / "<name>_im.csv" (written by
 * tests/fixtures/generate_fixtures.R). The fixture directory is provided by
 * the build via the CTREX_FIXTURE_DIR compile definition.
 */
// ===================================================================================

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include <cutils/types/ctrex_types.hpp>

namespace ctrex::test::support {

/** @brief Absolute path of a fixture file. */
inline std::string fixture_path(const std::string& name) {
#ifdef CTREX_FIXTURE_DIR
    return std::string(CTREX_FIXTURE_DIR) + "/" + name;
#else
    return "tests/fixtures/data/" + name;
#endif
}

/** @brief Read a real CSV matrix (no header). */
inline Eigen::MatrixXd read_real_matrix(const std::string& name) {
    std::ifstream file(fixture_path(name + ".csv"));
    if (!file.is_open()) {
        throw std::runtime_error("Fixture not found: " + fixture_path(name + ".csv"));
    }

    std::vector<std::vector<double>> rows;
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty()) { continue; }
        std::vector<double> row;
        std::stringstream ss(line);
        std::string cell;
        while (std::getline(ss, cell, ',')) {
            row.push_back(std::stod(cell));
        }
        rows.push_back(std::move(row));
    }
    if (rows.empty()) {
        throw std::runtime_error("Empty fixture: " + name);
    }

    Eigen::MatrixXd m(static_cast<Eigen::Index>(rows.size()),
                      static_cast<Eigen::Index>(rows[0].size()));
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (rows[i].size() != rows[0].size()) {
            throw std::runtime_error("Ragged fixture: " + name);
        }
        for (std::size_t j = 0; j < rows[i].size(); ++j) {
            m(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = rows[i][j];
        }
    }
    return m;
}

/** @brief Read a real CSV vector (single column). */
inline Eigen::VectorXd read_real_vector(const std::string& name) {
    const Eigen::MatrixXd m = read_real_matrix(name);
    if (m.cols() != 1) {
        throw std::runtime_error("Fixture is not a column vector: " + name);
    }
    return m.col(0);
}

/** @brief Read a complex matrix stored as <name>_re.csv / <name>_im.csv. */
inline Eigen::MatrixXcd read_complex_matrix(const std::string& name) {
    const Eigen::MatrixXd re = read_real_matrix(name + "_re");
    const Eigen::MatrixXd im = read_real_matrix(name + "_im");
    if (re.rows() != im.rows() || re.cols() != im.cols()) {
        throw std::runtime_error("Mismatched re/im fixture parts: " + name);
    }
    Eigen::MatrixXcd m(re.rows(), re.cols());
    m.real() = re;
    m.imag() = im;
    return m;
}

/** @brief Read a complex vector stored as <name>_re.csv / <name>_im.csv. */
inline Eigen::VectorXcd read_complex_vector(const std::string& name) {
    const Eigen::MatrixXcd m = read_complex_matrix(name);
    if (m.cols() != 1) {
        throw std::runtime_error("Fixture is not a column vector: " + name);
    }
    return m.col(0);
}

} /* End of namespace ctrex::test::support */

#endif /* CTREX_TESTS_SUPPORT_FIXTURE_IO_HPP */
