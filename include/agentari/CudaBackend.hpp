#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace agentari::gpu {

enum class ElementwiseOperation : std::uint8_t;

// Optional FP32 GEMM backend. The class is available in every build, but it
// reports unavailable when the CUDA toolkit/runtime was not found at configure
// time. This keeps the CPU reference, OpenBLAS, and Vulkan paths portable.
//
// The current implementation reuses device scratch allocations between calls
// but stages tensor data through host memory. It is an incremental backend
// boundary, not a claim that the whole Transformer is GPU-resident yet.
class CudaComputeBackend {
public:
    struct Impl;

    // The resident cache is capped at a fraction of VRAM. It is for immutable
    // or infrequently changed parameter tensors; transient activations still
    // use reusable scratch buffers.
    explicit CudaComputeBackend(std::size_t device_index = 0U,
                                std::uint8_t resident_cache_percent = 70U);
    ~CudaComputeBackend();

    CudaComputeBackend(const CudaComputeBackend&) = delete;
    CudaComputeBackend& operator=(const CudaComputeBackend&) = delete;

    [[nodiscard]] bool available() const noexcept;
    [[nodiscard]] const std::string& device_name() const noexcept;
    [[nodiscard]] const std::string& error() const noexcept;
    [[nodiscard]] std::size_t global_memory_bytes() const noexcept;
    [[nodiscard]] std::size_t resident_cache_limit_bytes() const noexcept;
    [[nodiscard]] std::size_t resident_cache_bytes() const noexcept;
    [[nodiscard]] bool asynchronous_transfers_enabled() const noexcept;

    // Host-side parameter updates must invalidate their cached device copy.
    // Calling this for an unknown buffer is harmless. The CPU reference path
    // never depends on this cache.
    void mark_host_buffer_dirty(const float* host_data) noexcept;
    // Removes a cached host allocation before its backing vector is replaced
    // or destroyed. This prevents an unrelated future allocation at the same
    // address from inheriting a stale device copy.
    void release_host_buffer(const float* host_data) noexcept;
    void clear_resident_cache() noexcept;

    // Computes C = A * B for row-major FP32 matrices. Device buffers are
    // retained and resized only when a larger operation requires them.
    [[nodiscard]] bool matmul(const float* left,
                              std::size_t rows,
                              std::size_t inner,
                              const float* right,
                              std::size_t columns,
                              float* output) const;

    // Like matmul(), but the right operand is a stable parameter tensor that
    // may safely participate in the bounded resident cache.
    [[nodiscard]] bool matmul_parameter_right(const float* left,
                                              std::size_t rows,
                                              std::size_t inner,
                                              const float* right,
                                              std::size_t columns,
                                              float* output) const;

    // Backward GEMMs use the same row-major raw storage without allocating
    // transposed host-side copies. These are the exact FP32 products used by
    // autograd for dInput = dOutput * Weight^T and
    // dWeight = Input^T * dOutput.
    [[nodiscard]] bool matmul_right_transposed(const float* left,
                                               std::size_t rows,
                                               std::size_t inner,
                                               const float* right,
                                               std::size_t right_rows,
                                               float* output) const;
    [[nodiscard]] bool matmul_left_transposed(const float* left,
                                              std::size_t left_rows,
                                              std::size_t inner,
                                              const float* right,
                                              std::size_t columns,
                                              float* output) const;

    [[nodiscard]] bool elementwise(ElementwiseOperation operation,
                                   const float* left,
                                   const float* right,
                                   std::size_t count,
                                   float* output) const;
    [[nodiscard]] bool swiglu(const float* gate,
                              const float* value,
                              std::size_t count,
                              float* output) const;
    [[nodiscard]] bool rms_norm(const float* value,
                                const float* weight,
                                std::size_t rows,
                                std::size_t features,
                                float epsilon,
                                float* output) const;
    [[nodiscard]] bool rope(const float* value,
                            const float* cosine,
                            const float* sine,
                            std::size_t batch,
                            std::size_t heads,
                            std::size_t sequence,
                            std::size_t features,
                            std::size_t rotary_dimension,
                            std::size_t position_offset,
                            float* output) const;
    [[nodiscard]] bool attention_forward(const float* query,
                                         const float* key,
                                         const float* value,
                                         std::size_t batch,
                                         std::size_t query_heads,
                                         std::size_t key_value_heads,
                                         std::size_t query_length,
                                         std::size_t key_storage_length,
                                         std::size_t key_length,
                                         std::size_t head_dimension,
                                         std::size_t value_dimension,
                                         bool causal,
                                         std::size_t query_position_offset,
                                         float* output) const;

private:
    std::unique_ptr<Impl> implementation_;

    [[nodiscard]] bool gemm(const float* left,
                            std::size_t left_rows,
                            std::size_t left_columns,
                            const float* right,
                            std::size_t right_rows,
                            std::size_t right_columns,
                            bool left_transpose,
                            bool right_transpose,
                            bool cache_right,
                            float* output) const noexcept;
};

}  // namespace agentari::gpu
