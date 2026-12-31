// ===================================================================================
// utils_cereal_checked_archive.hpp
// ===================================================================================
#ifndef CUTILS_SERIALIZATION_UTILS_CEREAL_CHECKED_ARCHIVE_HPP
#define CUTILS_SERIALIZATION_UTILS_CEREAL_CHECKED_ARCHIVE_HPP
// ===================================================================================
/** @file utils_cereal_checked_archive.hpp
 *  @brief A cereal input archive for the portable binary format that refuses a length the file cannot hold.
 *  @details cereal gives a container the length that its file states before it reads an element, so one damaged
 *  length can use up the memory of the machine. This archive reads the same files and compares every length with
 *  the bytes that are left. Ported from CheckedInputArchive of the real-valued reference. */
// ===================================================================================

// std includes
#include <cstdint>
#include <ios>
#include <istream>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

// CEREAL includes
#include <cereal/archives/portable_binary.hpp>
#include <cereal/cereal.hpp>

// ===================================================================================

namespace ctrex::cutils::serialization {

/**
 * @brief Reads the files of cereal::PortableBinaryOutputArchive. The stream has to be a file or a string stream,
 * because its bytes are counted at the start.
 */
class CheckedInputArchive : public cereal::InputArchive<CheckedInputArchive, cereal::AllowEmptyClassElision> {
public:
    /** @brief Opens the archive at the current position of @p stream.
     *  @throws std::runtime_error if the stream is empty or its bytes cannot be counted. */
    explicit CheckedInputArchive(std::istream& stream)
        : cereal::InputArchive<CheckedInputArchive, cereal::AllowEmptyClassElision>(this), stream_(stream) {
        const std::istream::pos_type start = stream_.tellg();
        const std::istream::pos_type end = stream_.seekg(0, std::ios::end).tellg();
        stream_.seekg(start);
        if (!stream_) { throw std::runtime_error("the size of the file cannot be measured."); }
        bytes_left_ = static_cast<std::uint64_t>(end - start);

        // The first byte of the format is the byte order of the machine that wrote the file
        std::uint8_t little_endian = 0;
        read_values<1>(&little_endian, 1);
        swaps_bytes_ = cereal::portable_binary_detail::is_little_endian() != little_endian;
    }

    /** @brief Reads @p size bytes into @p data, as values of ValueSize bytes in the byte order of this machine.
     *  @throws std::runtime_error if fewer bytes are left. */
    template <std::streamsize ValueSize>
    void read_values(void* data, std::streamsize size) {
        require_bytes(static_cast<std::uint64_t>(size));
        if (stream_.rdbuf()->sgetn(static_cast<char*>(data), size) != size) {
            throw std::runtime_error("the file cannot be read to its end.");
        }
        bytes_left_ -= static_cast<std::uint64_t>(size);
        if (swaps_bytes_) {
            auto* const bytes = static_cast<std::uint8_t*>(data);
            for (std::streamsize i = 0; i < size; i += ValueSize) {
                cereal::portable_binary_detail::swap_bytes<ValueSize>(bytes + i);
            }
        }
    }

    /** @brief Refuses a block of at least @p bytes bytes that the file does not hold any more.
     *  @throws std::runtime_error with both numbers. */
    void require_bytes(std::uint64_t bytes) const {
        if (bytes > bytes_left_) {
            throw std::runtime_error("the file states a block of at least " + std::to_string(bytes) +
                                     " bytes where " + std::to_string(bytes_left_) + " are left.");
        }
    }

private:
    std::istream& stream_;
    std::uint64_t bytes_left_{0};
    bool swaps_bytes_{false};
};


/** @brief Reads a number. */
template <class T>
    requires std::is_arithmetic_v<T>
void CEREAL_LOAD_FUNCTION_NAME(CheckedInputArchive& ar, T& value) {
    ar.template read_values<sizeof(T)>(std::addressof(value), sizeof(T));
}

/** @brief Reads the value of a named field. The format stores no names. */
template <class T>
void CEREAL_SERIALIZE_FUNCTION_NAME(CheckedInputArchive& ar, cereal::NameValuePair<T>& field) {
    ar(field.value);
}

/** @brief Reads the length of a container. Every element takes at least one byte of the file, so a length above the
 *  bytes that are left is refused before the memory is allocated. */
template <class T>
void CEREAL_SERIALIZE_FUNCTION_NAME(CheckedInputArchive& ar, cereal::SizeTag<T>& length) {
    ar(length.size);
    ar.require_bytes(static_cast<std::uint64_t>(length.size));
}

/** @brief Reads a block of numbers. */
template <class T>
void CEREAL_LOAD_FUNCTION_NAME(CheckedInputArchive& ar, cereal::BinaryData<T>& block) {
    ar.template read_values<sizeof(std::remove_pointer_t<T>)>(block.data, static_cast<std::streamsize>(block.size));
}

// ===================================================================================
} /* End of namespace ctrex::cutils::serialization */

// ===================================================================================

/** @brief The archive that writes the files of CheckedInputArchive. cereal needs the pair to read an enumeration. */
template <>
struct cereal::traits::detail::get_output_from_input<ctrex::cutils::serialization::CheckedInputArchive> {
    using type = cereal::PortableBinaryOutputArchive;
};

#endif /* CUTILS_SERIALIZATION_UTILS_CEREAL_CHECKED_ARCHIVE_HPP */
