#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace agentari {

[[nodiscard]] inline std::size_t checked_add_size(
    const std::size_t left,
    const std::size_t right,
    const std::string_view operation = "size addition") {
    if (right > std::numeric_limits<std::size_t>::max() - left) {
        throw std::overflow_error(std::string(operation));
    }
    return left + right;
}

[[nodiscard]] inline std::size_t checked_mul_size(
    const std::size_t left,
    const std::size_t right,
    const std::string_view operation = "size multiplication") {
    if (left != 0U && right > std::numeric_limits<std::size_t>::max() / left) {
        throw std::overflow_error(std::string(operation));
    }
    return left * right;
}

[[nodiscard]] inline std::size_t checked_offset(
    const std::size_t row,
    const std::size_t stride,
    const std::size_t column,
    const std::string_view operation = "buffer offset") {
    return checked_add_size(checked_mul_size(row, stride, operation), column, operation);
}

template <typename Value>
[[nodiscard]] inline std::size_t checked_bytes(
    const std::size_t element_count,
    const std::string_view operation = "allocation byte size") {
    return checked_mul_size(element_count, sizeof(Value), operation);
}

}  // namespace agentari
