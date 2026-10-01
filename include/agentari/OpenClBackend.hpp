#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace agentari::gpu {

enum class ElementwiseOperation : std::uint8_t;

// Vendor-neutral OpenCL 1.2 backend. It intentionally mirrors only the
// portable Tensor primitives and returns false whenever the host lacks a
// usable OpenCL compiler/device, allowing the CPU reference path to continue.
class OpenClComputeBackend {
public:
    struct Impl;

    explicit OpenClComputeBackend(std::size_t device_index = 0U);
    ~OpenClComputeBackend();

    OpenClComputeBackend(const OpenClComputeBackend&) = delete;
    OpenClComputeBackend& operator=(const OpenClComputeBackend&) = delete;

    [[nodiscard]] bool available() const noexcept;
    [[nodiscard]] const std::string& device_name() const noexcept;
    [[nodiscard]] const std::string& error() const noexcept;
    [[nodiscard]] std::size_t global_memory_bytes() const noexcept;

    [[nodiscard]] bool matmul(const float* left,
                              std::size_t rows,
                              std::size_t inner,
                              const float* right,
                              std::size_t columns,
                              float* output) const;
    [[nodiscard]] bool elementwise(ElementwiseOperation operation,
                                   const float* left,
                                   const float* right,
                                   std::size_t count,
                                   float* output) const;

private:
    std::unique_ptr<Impl> implementation_;
};

}  // namespace agentari::gpu
