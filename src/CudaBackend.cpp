#include "agentari/CudaBackend.hpp"
#include "agentari/VulkanBackend.hpp"

#if defined(AGENTARI_HAS_CUDA_KERNELS) && AGENTARI_HAS_CUDA_KERNELS
#include "agentari/CudaKernels.hpp"
#endif

#include <array>
#include <cstring>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <utility>

#if defined(AGENTARI_HAS_CUDA) && AGENTARI_HAS_CUDA
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#endif

namespace agentari::gpu {

struct CudaComputeBackend::Impl {
    bool available{false};
    std::string device_name{};
    std::string error{"CUDA support was not found at configure time"};
    std::size_t global_memory_bytes{0U};
    mutable std::mutex mutex{};

#if defined(AGENTARI_HAS_CUDA) && AGENTARI_HAS_CUDA
    struct ResidentBuffer {
        void* device{nullptr};
        std::size_t bytes{0U};
        std::uint64_t last_use{0U};
        bool dirty{true};
    };
    struct TransferSlot {
        void* left_host{nullptr};
        void* right_host{nullptr};
        void* auxiliary_host{nullptr};
        void* output_host{nullptr};
        std::size_t left_capacity{0U};
        std::size_t right_capacity{0U};
        std::size_t auxiliary_capacity{0U};
        std::size_t output_capacity{0U};
    };

    cublasHandle_t handle{nullptr};
    cudaStream_t stream{nullptr};
    int device_index{0};
    void* left_device{nullptr};
    void* right_device{nullptr};
    void* auxiliary_device{nullptr};
    void* output_device{nullptr};
    std::size_t left_capacity{0U};
    std::size_t right_capacity{0U};
    std::size_t auxiliary_capacity{0U};
    std::size_t output_capacity{0U};
    std::array<TransferSlot, 2U> transfer_slots{};
    std::size_t next_transfer_slot{0U};
    std::unordered_map<const float*, ResidentBuffer> resident_buffers{};
    std::size_t resident_cache_limit{0U};
    std::size_t resident_cache_bytes{0U};
    std::uint64_t residency_clock{0U};

    ~Impl() {
        (void)cudaSetDevice(device_index);
        for (auto& [host, resident] : resident_buffers) {
            (void)host;
            if (resident.device != nullptr) {
                (void)cudaFree(resident.device);
            }
        }
        for (TransferSlot& slot : transfer_slots) {
            if (slot.left_host != nullptr) {
                (void)cudaFreeHost(slot.left_host);
            }
            if (slot.right_host != nullptr) {
                (void)cudaFreeHost(slot.right_host);
            }
            if (slot.auxiliary_host != nullptr) {
                (void)cudaFreeHost(slot.auxiliary_host);
            }
            if (slot.output_host != nullptr) {
                (void)cudaFreeHost(slot.output_host);
            }
        }
        if (left_device != nullptr) {
            (void)cudaFree(left_device);
        }
        if (right_device != nullptr) {
            (void)cudaFree(right_device);
        }
        if (auxiliary_device != nullptr) {
            (void)cudaFree(auxiliary_device);
        }
        if (output_device != nullptr) {
            (void)cudaFree(output_device);
        }
        if (stream != nullptr) {
            (void)cudaStreamDestroy(stream);
        }
        if (handle != nullptr) {
            (void)cublasDestroy(handle);
        }
    }
#else
    ~Impl() = default;
#endif
};

#if defined(AGENTARI_HAS_CUDA) && AGENTARI_HAS_CUDA
namespace {

bool fits_cublas_dimension(const std::size_t value) noexcept {
    return value <= static_cast<std::size_t>(std::numeric_limits<int>::max());
}

bool checked_bytes(const std::size_t elements, std::size_t& bytes) noexcept {
    if (elements > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        return false;
    }
    bytes = elements * sizeof(float);
    return true;
}

bool checked_product(const std::size_t left,
                     const std::size_t right,
                     std::size_t& result) noexcept {
    if (left != 0U && right > std::numeric_limits<std::size_t>::max() / left) {
        return false;
    }
    result = left * right;
    return true;
}

bool ensure_device_buffer(void*& pointer,
                          std::size_t& capacity,
                          const std::size_t required_bytes) noexcept {
    if (required_bytes <= capacity) {
        return true;
    }
    if (pointer != nullptr && cudaFree(pointer) != cudaSuccess) {
        pointer = nullptr;
        capacity = 0U;
        return false;
    }
    pointer = nullptr;
    capacity = 0U;
    if (cudaMalloc(&pointer, required_bytes) != cudaSuccess) {
        return false;
    }
    capacity = required_bytes;
    return true;
}

bool select_cuda_device(CudaComputeBackend::Impl& implementation) noexcept {
    return cudaSetDevice(implementation.device_index) == cudaSuccess;
}

bool ensure_pinned_buffer(void*& pointer,
                          std::size_t& capacity,
                          const std::size_t required_bytes) noexcept {
    if (required_bytes <= capacity) {
        return true;
    }
    if (pointer != nullptr) {
        (void)cudaFreeHost(pointer);
        pointer = nullptr;
        capacity = 0U;
    }
    if (cudaHostAlloc(&pointer, required_bytes, cudaHostAllocDefault) != cudaSuccess) {
        pointer = nullptr;
        return false;
    }
    capacity = required_bytes;
    return true;
}

bool evict_resident_until(CudaComputeBackend::Impl& implementation,
                          const std::size_t required_bytes) noexcept {
    while (implementation.resident_cache_bytes >
           implementation.resident_cache_limit - required_bytes) {
        auto oldest = implementation.resident_buffers.end();
        for (auto iterator = implementation.resident_buffers.begin();
             iterator != implementation.resident_buffers.end(); ++iterator) {
            if (oldest == implementation.resident_buffers.end() ||
                iterator->second.last_use < oldest->second.last_use) {
                oldest = iterator;
            }
        }
        if (oldest == implementation.resident_buffers.end()) {
            return false;
        }
        if (oldest->second.device != nullptr && cudaFree(oldest->second.device) != cudaSuccess) {
            return false;
        }
        implementation.resident_cache_bytes -= oldest->second.bytes;
        implementation.resident_buffers.erase(oldest);
    }
    return true;
}

bool acquire_resident_buffer(CudaComputeBackend::Impl& implementation,
                             const float* host,
                             const std::size_t bytes,
                             void*& device) noexcept {
    if (host == nullptr || bytes == 0U || bytes > implementation.resident_cache_limit) {
        return false;
    }
    auto found = implementation.resident_buffers.find(host);
    if (found != implementation.resident_buffers.end() && found->second.bytes != bytes) {
        if (found->second.device != nullptr) {
            (void)cudaFree(found->second.device);
        }
        implementation.resident_cache_bytes -= found->second.bytes;
        implementation.resident_buffers.erase(found);
        found = implementation.resident_buffers.end();
    }
    if (found == implementation.resident_buffers.end()) {
        if (!evict_resident_until(implementation, bytes)) {
            return false;
        }
        CudaComputeBackend::Impl::ResidentBuffer created;
        if (cudaMalloc(&created.device, bytes) != cudaSuccess) {
            return false;
        }
        created.bytes = bytes;
        created.dirty = true;
        const auto inserted = implementation.resident_buffers.emplace(host, created);
        found = inserted.first;
        implementation.resident_cache_bytes += bytes;
    }
    if (found->second.dirty) {
        if (cudaMemcpyAsync(found->second.device, host, bytes, cudaMemcpyHostToDevice,
                            implementation.stream) != cudaSuccess) {
            return false;
        }
        found->second.dirty = false;
    }
    if (implementation.residency_clock != std::numeric_limits<std::uint64_t>::max()) {
        ++implementation.residency_clock;
    }
    found->second.last_use = implementation.residency_clock;
    device = found->second.device;
    return true;
}

bool stage_upload(void* device,
                  void*& host_staging,
                  std::size_t& host_capacity,
                  const float* source,
                  const std::size_t bytes,
                  cudaStream_t stream) noexcept {
    if (device == nullptr || source == nullptr || !ensure_pinned_buffer(host_staging, host_capacity, bytes)) {
        return false;
    }
    std::memcpy(host_staging, source, bytes);
    return cudaMemcpyAsync(device, host_staging, bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess;
}

bool stage_download(float* destination,
                    const std::size_t bytes,
                    void* device,
                    void*& host_staging,
                    std::size_t& host_capacity,
                    cudaStream_t stream) noexcept {
    if (destination == nullptr || device == nullptr ||
        !ensure_pinned_buffer(host_staging, host_capacity, bytes) ||
        cudaMemcpyAsync(host_staging, device, bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        return false;
    }
    std::memcpy(destination, host_staging, bytes);
    return true;
}

}  // namespace
#endif

bool CudaComputeBackend::gemm(const float* left,
                              const std::size_t left_rows,
                              const std::size_t left_columns,
                              const float* right,
                              const std::size_t right_rows,
                              const std::size_t right_columns,
                              const bool left_transpose,
                              const bool right_transpose,
                              const bool cache_right,
                              float* output) const noexcept {
#if !defined(AGENTARI_HAS_CUDA) || !AGENTARI_HAS_CUDA
    (void)left;
    (void)left_rows;
    (void)left_columns;
    (void)right;
    (void)right_rows;
    (void)right_columns;
    (void)left_transpose;
    (void)right_transpose;
    (void)cache_right;
    (void)output;
    return false;
#else
    if (left == nullptr || right == nullptr || output == nullptr || left_rows == 0U ||
        left_columns == 0U || right_rows == 0U || right_columns == 0U ||
        !fits_cublas_dimension(left_rows) || !fits_cublas_dimension(left_columns) ||
        !fits_cublas_dimension(right_rows) || !fits_cublas_dimension(right_columns)) {
        return false;
    }
    const std::size_t logical_left_rows =
        left_transpose ? left_columns : left_rows;
    const std::size_t logical_left_columns =
        left_transpose ? left_rows : left_columns;
    const std::size_t logical_right_rows =
        right_transpose ? right_columns : right_rows;
    const std::size_t logical_right_columns =
        right_transpose ? right_rows : right_columns;
    if (logical_left_columns != logical_right_rows ||
        !fits_cublas_dimension(logical_left_rows) ||
        !fits_cublas_dimension(logical_left_columns) ||
        !fits_cublas_dimension(logical_right_columns)) {
        return false;
    }

    std::size_t left_elements = 0U;
    std::size_t right_elements = 0U;
    std::size_t output_elements = 0U;
    std::size_t left_bytes = 0U;
    std::size_t right_bytes = 0U;
    std::size_t output_bytes = 0U;
    if (!checked_product(left_rows, left_columns, left_elements) ||
        !checked_product(right_rows, right_columns, right_elements) ||
        !checked_product(logical_left_rows, logical_right_columns, output_elements) ||
        !checked_bytes(left_elements, left_bytes) || !checked_bytes(right_elements, right_bytes) ||
        !checked_bytes(output_elements, output_bytes)) {
        return false;
    }

    std::lock_guard lock(implementation_->mutex);
    if (!select_cuda_device(*implementation_)) {
        return false;
    }
    if (!ensure_device_buffer(implementation_->left_device, implementation_->left_capacity,
                              left_bytes) ||
        !ensure_device_buffer(implementation_->output_device, implementation_->output_capacity,
                              output_bytes)) {
        return false;
    }
    Impl::TransferSlot& transfer =
        implementation_->transfer_slots[implementation_->next_transfer_slot++ %
                                        implementation_->transfer_slots.size()];
    if (!ensure_pinned_buffer(transfer.left_host, transfer.left_capacity, left_bytes) ||
        !ensure_pinned_buffer(transfer.output_host, transfer.output_capacity, output_bytes)) {
        return false;
    }
    std::memcpy(transfer.left_host, left, left_bytes);
    if (cudaMemcpyAsync(implementation_->left_device, transfer.left_host, left_bytes,
                        cudaMemcpyHostToDevice, implementation_->stream) != cudaSuccess) {
        return false;
    }
    void* right_device = nullptr;
    if (!cache_right ||
        !acquire_resident_buffer(*implementation_, right, right_bytes, right_device)) {
        if (!ensure_device_buffer(implementation_->right_device, implementation_->right_capacity,
                                  right_bytes) ||
            !ensure_pinned_buffer(transfer.right_host, transfer.right_capacity, right_bytes)) {
            return false;
        }
        std::memcpy(transfer.right_host, right, right_bytes);
        if (cudaMemcpyAsync(implementation_->right_device, transfer.right_host, right_bytes,
                            cudaMemcpyHostToDevice, implementation_->stream) != cudaSuccess) {
            return false;
        }
        right_device = implementation_->right_device;
    }

    // Raw row-major storage is also a column-major view of its transpose. The
    // transposed product is therefore evaluated in reversed operand order:
    // C_col = op(B_col) * op(A_col), while C_row = op(A_row) * op(B_row).
    constexpr float alpha = 1.0F;
    constexpr float beta = 0.0F;
    const int m = static_cast<int>(logical_right_columns);
    const int n = static_cast<int>(logical_left_rows);
    const int k = static_cast<int>(logical_left_columns);
    const cublasStatus_t status = cublasSgemm(
        implementation_->handle,
        right_transpose ? CUBLAS_OP_T : CUBLAS_OP_N,
        left_transpose ? CUBLAS_OP_T : CUBLAS_OP_N, m, n, k, &alpha,
        static_cast<const float*>(right_device), static_cast<int>(right_columns),
        static_cast<const float*>(implementation_->left_device), static_cast<int>(left_columns),
        &beta, static_cast<float*>(implementation_->output_device), m);
    if (status != CUBLAS_STATUS_SUCCESS ||
        cudaMemcpyAsync(transfer.output_host, implementation_->output_device, output_bytes,
                        cudaMemcpyDeviceToHost, implementation_->stream) != cudaSuccess ||
        cudaStreamSynchronize(implementation_->stream) != cudaSuccess) {
        return false;
    }
    std::memcpy(output, transfer.output_host, output_bytes);
    return true;
#endif
}

CudaComputeBackend::CudaComputeBackend(const std::size_t device_index,
                                       const std::uint8_t resident_cache_percent)
    : implementation_(std::make_unique<Impl>()) {
#if defined(AGENTARI_HAS_CUDA) && AGENTARI_HAS_CUDA
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
        implementation_->error = "no CUDA device was found";
        return;
    }
    if (device_index >= static_cast<std::size_t>(device_count)) {
        implementation_->error = "requested CUDA device index is unavailable";
        return;
    }
    if (cudaSetDevice(static_cast<int>(device_index)) != cudaSuccess) {
        implementation_->error = "could not select the requested CUDA device";
        return;
    }
    implementation_->device_index = static_cast<int>(device_index);
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, static_cast<int>(device_index)) != cudaSuccess) {
        implementation_->error = "could not query CUDA device properties";
        return;
    }
    if (cublasCreate(&implementation_->handle) != CUBLAS_STATUS_SUCCESS) {
        implementation_->error = "could not create the cuBLAS handle";
        return;
    }
    if (cudaStreamCreateWithFlags(&implementation_->stream, cudaStreamNonBlocking) != cudaSuccess ||
        cublasSetStream(implementation_->handle, implementation_->stream) != CUBLAS_STATUS_SUCCESS) {
        implementation_->error = "could not create the CUDA transfer stream";
        return;
    }
    implementation_->device_name = properties.name;
    implementation_->global_memory_bytes = properties.totalGlobalMem;
    std::size_t free_bytes = 0U;
    std::size_t total_bytes = 0U;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
        const std::size_t percent = std::min<std::size_t>(resident_cache_percent, 90U);
        const std::size_t percentage_budget =
            free_bytes / 100U * percent + free_bytes % 100U * percent / 100U;
        constexpr std::size_t scratch_reserve = 384U * 1024U * 1024U;
        implementation_->resident_cache_limit =
            percentage_budget > scratch_reserve ? percentage_budget - scratch_reserve : 0U;
    }
    implementation_->error.clear();
    implementation_->available = true;
#else
    (void)device_index;
    (void)resident_cache_percent;
#endif
}

CudaComputeBackend::~CudaComputeBackend() = default;

bool CudaComputeBackend::available() const noexcept {
    return implementation_->available;
}

const std::string& CudaComputeBackend::device_name() const noexcept {
    return implementation_->device_name;
}

const std::string& CudaComputeBackend::error() const noexcept {
    return implementation_->error;
}

std::size_t CudaComputeBackend::global_memory_bytes() const noexcept {
    return implementation_->global_memory_bytes;
}

std::size_t CudaComputeBackend::resident_cache_limit_bytes() const noexcept {
#if defined(AGENTARI_HAS_CUDA) && AGENTARI_HAS_CUDA
    std::lock_guard lock(implementation_->mutex);
    return implementation_->resident_cache_limit;
#else
    return 0U;
#endif
}

std::size_t CudaComputeBackend::resident_cache_bytes() const noexcept {
#if defined(AGENTARI_HAS_CUDA) && AGENTARI_HAS_CUDA
    std::lock_guard lock(implementation_->mutex);
    return implementation_->resident_cache_bytes;
#else
    return 0U;
#endif
}

bool CudaComputeBackend::asynchronous_transfers_enabled() const noexcept {
#if defined(AGENTARI_HAS_CUDA) && AGENTARI_HAS_CUDA
    return implementation_->available && implementation_->stream != nullptr;
#else
    return false;
#endif
}

void CudaComputeBackend::mark_host_buffer_dirty(const float* host_data) noexcept {
#if defined(AGENTARI_HAS_CUDA) && AGENTARI_HAS_CUDA
    if (host_data == nullptr) {
        return;
    }
    std::lock_guard lock(implementation_->mutex);
    if (const auto found = implementation_->resident_buffers.find(host_data);
        found != implementation_->resident_buffers.end()) {
        found->second.dirty = true;
    }
#else
    (void)host_data;
#endif
}

void CudaComputeBackend::release_host_buffer(const float* host_data) noexcept {
#if defined(AGENTARI_HAS_CUDA) && AGENTARI_HAS_CUDA
    if (host_data == nullptr) {
        return;
    }
    std::lock_guard lock(implementation_->mutex);
    if (!select_cuda_device(*implementation_)) {
        return;
    }
    if (const auto found = implementation_->resident_buffers.find(host_data);
        found != implementation_->resident_buffers.end()) {
        if (found->second.device != nullptr) {
            (void)cudaFree(found->second.device);
        }
        implementation_->resident_cache_bytes -= found->second.bytes;
        implementation_->resident_buffers.erase(found);
    }
#else
    (void)host_data;
#endif
}

void CudaComputeBackend::clear_resident_cache() noexcept {
#if defined(AGENTARI_HAS_CUDA) && AGENTARI_HAS_CUDA
    std::lock_guard lock(implementation_->mutex);
    if (!select_cuda_device(*implementation_)) {
        return;
    }
    for (auto& [host, resident] : implementation_->resident_buffers) {
        (void)host;
        if (resident.device != nullptr) {
            (void)cudaFree(resident.device);
        }
    }
    implementation_->resident_buffers.clear();
    implementation_->resident_cache_bytes = 0U;
#endif
}

bool CudaComputeBackend::matmul(const float* left,
                                const std::size_t rows,
                                const std::size_t inner,
                                const float* right,
                                const std::size_t columns,
                                float* output) const {
#if !defined(AGENTARI_HAS_CUDA) || !AGENTARI_HAS_CUDA
    (void)left;
    (void)rows;
    (void)inner;
    (void)right;
    (void)columns;
    (void)output;
    return false;
#else
    if (!available()) {
        return false;
    }
    return gemm(left, rows, inner, right, inner, columns, false, false, false, output);
#endif
}

bool CudaComputeBackend::matmul_parameter_right(const float* left,
                                                const std::size_t rows,
                                                const std::size_t inner,
                                                const float* right,
                                                const std::size_t columns,
                                                float* output) const {
#if !defined(AGENTARI_HAS_CUDA) || !AGENTARI_HAS_CUDA
    (void)left;
    (void)rows;
    (void)inner;
    (void)right;
    (void)columns;
    (void)output;
    return false;
#else
    return available() &&
           gemm(left, rows, inner, right, inner, columns, false, false, true, output);
#endif
}

bool CudaComputeBackend::matmul_right_transposed(const float* left,
                                                 const std::size_t rows,
                                                 const std::size_t inner,
                                                 const float* right,
                                                 const std::size_t right_rows,
                                                 float* output) const {
#if !defined(AGENTARI_HAS_CUDA) || !AGENTARI_HAS_CUDA
    (void)left;
    (void)rows;
    (void)inner;
    (void)right;
    (void)right_rows;
    (void)output;
    return false;
#else
    return available() &&
           gemm(left, rows, inner, right, right_rows, inner, false, true, false, output);
#endif
}

bool CudaComputeBackend::matmul_left_transposed(const float* left,
                                                const std::size_t left_rows,
                                                const std::size_t inner,
                                                const float* right,
                                                const std::size_t columns,
                                                float* output) const {
#if !defined(AGENTARI_HAS_CUDA) || !AGENTARI_HAS_CUDA
    (void)left;
    (void)left_rows;
    (void)inner;
    (void)right;
    (void)columns;
    (void)output;
    return false;
#else
    return available() &&
           gemm(left, left_rows, inner, right, left_rows, columns, true, false, false, output);
#endif
}

bool CudaComputeBackend::elementwise(const ElementwiseOperation operation,
                                     const float* left,
                                     const float* right,
                                     const std::size_t count,
                                     float* output) const {
#if !defined(AGENTARI_HAS_CUDA) || !AGENTARI_HAS_CUDA || \
    !defined(AGENTARI_HAS_CUDA_KERNELS) || !AGENTARI_HAS_CUDA_KERNELS
    (void)operation;
    (void)left;
    (void)right;
    (void)count;
    (void)output;
    return false;
#else
    if (!available() || left == nullptr || output == nullptr || count == 0U) {
        return false;
    }
    const bool binary = operation == ElementwiseOperation::add ||
                        operation == ElementwiseOperation::subtract ||
                        operation == ElementwiseOperation::multiply;
    if (binary && right == nullptr) {
        return false;
    }
    std::size_t bytes = 0U;
    if (!checked_bytes(count, bytes)) {
        return false;
    }
    std::lock_guard lock(implementation_->mutex);
    if (!select_cuda_device(*implementation_)) {
        return false;
    }
    if (!ensure_device_buffer(implementation_->left_device, implementation_->left_capacity, bytes) ||
        !ensure_device_buffer(implementation_->output_device, implementation_->output_capacity, bytes) ||
        (binary && !ensure_device_buffer(implementation_->right_device,
                                         implementation_->right_capacity, bytes))) {
        return false;
    }
    Impl::TransferSlot& transfer =
        implementation_->transfer_slots[implementation_->next_transfer_slot++ %
                                        implementation_->transfer_slots.size()];
    if (!stage_upload(implementation_->left_device, transfer.left_host, transfer.left_capacity,
                      left, bytes, implementation_->stream) ||
        (binary && !stage_upload(implementation_->right_device, transfer.right_host,
                                 transfer.right_capacity, right, bytes,
                                 implementation_->stream)) ||
        !agentari_cuda_elementwise_device(static_cast<int>(operation),
                                          static_cast<const float*>(implementation_->left_device),
                                          binary ? static_cast<const float*>(implementation_->right_device)
                                                 : nullptr,
                                          count,
                                          static_cast<float*>(implementation_->output_device),
                                          implementation_->stream) ||
        !stage_download(output, bytes, implementation_->output_device, transfer.output_host,
                        transfer.output_capacity, implementation_->stream)) {
        return false;
    }
    return true;
#endif
}

bool CudaComputeBackend::rms_norm(const float* value,
                                  const float* weight,
                                  const std::size_t rows,
                                  const std::size_t features,
                                  const float epsilon,
                                  float* output) const {
#if !defined(AGENTARI_HAS_CUDA) || !AGENTARI_HAS_CUDA || \
    !defined(AGENTARI_HAS_CUDA_KERNELS) || !AGENTARI_HAS_CUDA_KERNELS
    (void)value;
    (void)weight;
    (void)rows;
    (void)features;
    (void)epsilon;
    (void)output;
    return false;
#else
    if (!available() || value == nullptr || weight == nullptr || output == nullptr || rows == 0U ||
        features == 0U || !(epsilon > 0.0F)) {
        return false;
    }
    std::size_t elements = 0U;
    std::size_t value_bytes = 0U;
    std::size_t weight_bytes = 0U;
    if (!checked_product(rows, features, elements) || !checked_bytes(elements, value_bytes) ||
        !checked_bytes(features, weight_bytes)) {
        return false;
    }
    std::lock_guard lock(implementation_->mutex);
    if (!select_cuda_device(*implementation_)) {
        return false;
    }
    if (!ensure_device_buffer(implementation_->left_device, implementation_->left_capacity,
                              value_bytes) ||
        !ensure_device_buffer(implementation_->output_device, implementation_->output_capacity,
                              value_bytes)) {
        return false;
    }
    if (!ensure_device_buffer(implementation_->right_device, implementation_->right_capacity,
                              weight_bytes)) {
        return false;
    }
    Impl::TransferSlot& transfer =
        implementation_->transfer_slots[implementation_->next_transfer_slot++ %
                                        implementation_->transfer_slots.size()];
    if (!stage_upload(implementation_->left_device, transfer.left_host, transfer.left_capacity,
                      value, value_bytes, implementation_->stream) ||
        !stage_upload(implementation_->right_device, transfer.right_host, transfer.right_capacity,
                      weight, weight_bytes, implementation_->stream) ||
        !agentari_cuda_rms_norm_device(static_cast<const float*>(implementation_->left_device),
                                       static_cast<const float*>(implementation_->right_device), rows, features,
                                       epsilon, static_cast<float*>(implementation_->output_device),
                                       implementation_->stream) ||
        !stage_download(output, value_bytes, implementation_->output_device, transfer.output_host,
                        transfer.output_capacity, implementation_->stream)) {
        return false;
    }
    return true;
#endif
}

bool CudaComputeBackend::swiglu(const float* gate,
                                const float* value,
                                const std::size_t count,
                                float* output) const {
#if !defined(AGENTARI_HAS_CUDA) || !AGENTARI_HAS_CUDA || \
    !defined(AGENTARI_HAS_CUDA_KERNELS) || !AGENTARI_HAS_CUDA_KERNELS
    (void)gate;
    (void)value;
    (void)count;
    (void)output;
    return false;
#else
    if (!available() || gate == nullptr || value == nullptr || output == nullptr || count == 0U) {
        return false;
    }
    std::size_t bytes = 0U;
    if (!checked_bytes(count, bytes)) {
        return false;
    }
    std::lock_guard lock(implementation_->mutex);
    if (!select_cuda_device(*implementation_)) {
        return false;
    }
    if (!ensure_device_buffer(implementation_->left_device, implementation_->left_capacity, bytes) ||
        !ensure_device_buffer(implementation_->right_device, implementation_->right_capacity, bytes) ||
        !ensure_device_buffer(implementation_->output_device, implementation_->output_capacity, bytes)) {
        return false;
    }
    Impl::TransferSlot& transfer =
        implementation_->transfer_slots[implementation_->next_transfer_slot++ %
                                        implementation_->transfer_slots.size()];
    if (!stage_upload(implementation_->left_device, transfer.left_host, transfer.left_capacity,
                      gate, bytes, implementation_->stream) ||
        !stage_upload(implementation_->right_device, transfer.right_host, transfer.right_capacity,
                      value, bytes, implementation_->stream) ||
        !agentari_cuda_swiglu_device(static_cast<const float*>(implementation_->left_device),
                                     static_cast<const float*>(implementation_->right_device), count,
                                     static_cast<float*>(implementation_->output_device),
                                     implementation_->stream) ||
        !stage_download(output, bytes, implementation_->output_device, transfer.output_host,
                        transfer.output_capacity, implementation_->stream)) {
        return false;
    }
    return true;
#endif
}

bool CudaComputeBackend::rope(const float* value,
                              const float* cosine,
                              const float* sine,
                              const std::size_t batch,
                              const std::size_t heads,
                              const std::size_t sequence,
                              const std::size_t features,
                              const std::size_t rotary_dimension,
                              const std::size_t position_offset,
                              float* output) const {
#if !defined(AGENTARI_HAS_CUDA) || !AGENTARI_HAS_CUDA || \
    !defined(AGENTARI_HAS_CUDA_KERNELS) || !AGENTARI_HAS_CUDA_KERNELS
    (void)value;
    (void)cosine;
    (void)sine;
    (void)batch;
    (void)heads;
    (void)sequence;
    (void)features;
    (void)rotary_dimension;
    (void)position_offset;
    (void)output;
    return false;
#else
    if (!available() || value == nullptr || cosine == nullptr || sine == nullptr || output == nullptr ||
        batch == 0U || heads == 0U || sequence == 0U || features == 0U ||
        rotary_dimension == 0U || rotary_dimension > features || rotary_dimension % 2U != 0U ||
        position_offset > std::numeric_limits<std::size_t>::max() - sequence) {
        return false;
    }
    std::size_t elements = 0U;
    std::size_t rows = 0U;
    std::size_t pair_count = rotary_dimension / 2U;
    std::size_t table_elements = 0U;
    std::size_t value_bytes = 0U;
    std::size_t table_bytes = 0U;
    if (!checked_product(batch, heads, rows) || !checked_product(rows, sequence, rows) ||
        !checked_product(rows, features, elements) ||
        !checked_product(position_offset + sequence, pair_count, table_elements) ||
        !checked_bytes(elements, value_bytes) || !checked_bytes(table_elements, table_bytes)) {
        return false;
    }
    std::lock_guard lock(implementation_->mutex);
    if (!select_cuda_device(*implementation_)) {
        return false;
    }
    if (!ensure_device_buffer(implementation_->left_device, implementation_->left_capacity,
                              value_bytes) ||
        !ensure_device_buffer(implementation_->right_device, implementation_->right_capacity,
                              table_bytes) ||
        !ensure_device_buffer(implementation_->auxiliary_device, implementation_->auxiliary_capacity,
                              table_bytes) ||
        !ensure_device_buffer(implementation_->output_device, implementation_->output_capacity,
                              value_bytes)) {
        return false;
    }
    Impl::TransferSlot& transfer =
        implementation_->transfer_slots[implementation_->next_transfer_slot++ %
                                        implementation_->transfer_slots.size()];
    if (!stage_upload(implementation_->left_device, transfer.left_host, transfer.left_capacity,
                      value, value_bytes, implementation_->stream) ||
        !stage_upload(implementation_->right_device, transfer.right_host, transfer.right_capacity,
                      cosine, table_bytes, implementation_->stream) ||
        !stage_upload(implementation_->auxiliary_device, transfer.auxiliary_host,
                      transfer.auxiliary_capacity, sine, table_bytes, implementation_->stream) ||
        !agentari_cuda_rope_device(static_cast<const float*>(implementation_->left_device),
                                   static_cast<const float*>(implementation_->right_device),
                                   static_cast<const float*>(implementation_->auxiliary_device),
                                   batch, heads, sequence, features, rotary_dimension,
                                   position_offset,
                                   static_cast<float*>(implementation_->output_device),
                                   implementation_->stream) ||
        !stage_download(output, value_bytes, implementation_->output_device, transfer.output_host,
                        transfer.output_capacity, implementation_->stream)) {
        return false;
    }
    return true;
#endif
}

bool CudaComputeBackend::attention_forward(const float* query,
                                           const float* key,
                                           const float* value,
                                           const std::size_t batch,
                                           const std::size_t query_heads,
                                           const std::size_t key_value_heads,
                                           const std::size_t query_length,
                                           const std::size_t key_storage_length,
                                           const std::size_t key_length,
                                           const std::size_t head_dimension,
                                           const std::size_t value_dimension,
                                           const bool causal,
                                           const std::size_t query_position_offset,
                                           float* output) const {
#if !defined(AGENTARI_HAS_CUDA) || !AGENTARI_HAS_CUDA || \
    !defined(AGENTARI_HAS_CUDA_KERNELS) || !AGENTARI_HAS_CUDA_KERNELS
    (void)query;
    (void)key;
    (void)value;
    (void)batch;
    (void)query_heads;
    (void)key_value_heads;
    (void)query_length;
    (void)key_storage_length;
    (void)key_length;
    (void)head_dimension;
    (void)value_dimension;
    (void)causal;
    (void)query_position_offset;
    (void)output;
    return false;
#else
    if (!available() || query == nullptr || key == nullptr || value == nullptr || output == nullptr ||
        batch == 0U || query_heads == 0U || key_value_heads == 0U || query_length == 0U ||
        key_storage_length == 0U || key_length == 0U || key_length > key_storage_length ||
        head_dimension == 0U || value_dimension == 0U || query_heads % key_value_heads != 0U) {
        return false;
    }
    if (query_position_offset >
        std::numeric_limits<std::size_t>::max() - query_length) {
        return false;
    }
    std::size_t query_elements = 0U;
    std::size_t key_elements = 0U;
    std::size_t value_elements = 0U;
    std::size_t output_elements = 0U;
    std::size_t temporary = 0U;
    if (!checked_product(batch, query_heads, temporary) ||
        !checked_product(temporary, query_length, temporary) ||
        !checked_product(temporary, head_dimension, query_elements) ||
        !checked_product(batch, key_value_heads, temporary) ||
        !checked_product(temporary, key_storage_length, temporary) ||
        !checked_product(temporary, head_dimension, key_elements) ||
        !checked_product(batch, key_value_heads, temporary) ||
        !checked_product(temporary, key_storage_length, temporary) ||
        !checked_product(temporary, value_dimension, value_elements) ||
        !checked_product(batch, query_heads, temporary) ||
        !checked_product(temporary, query_length, temporary) ||
        !checked_product(temporary, value_dimension, output_elements)) {
        return false;
    }
    std::size_t query_bytes = 0U;
    std::size_t key_bytes = 0U;
    std::size_t value_bytes = 0U;
    std::size_t output_bytes = 0U;
    if (!checked_bytes(query_elements, query_bytes) || !checked_bytes(key_elements, key_bytes) ||
        !checked_bytes(value_elements, value_bytes) || !checked_bytes(output_elements, output_bytes)) {
        return false;
    }
    std::lock_guard lock(implementation_->mutex);
    if (!select_cuda_device(*implementation_)) {
        return false;
    }
    if (!ensure_device_buffer(implementation_->left_device, implementation_->left_capacity,
                              query_bytes) ||
        !ensure_device_buffer(implementation_->right_device, implementation_->right_capacity,
                              key_bytes) ||
        !ensure_device_buffer(implementation_->auxiliary_device, implementation_->auxiliary_capacity,
                              value_bytes) ||
        !ensure_device_buffer(implementation_->output_device, implementation_->output_capacity,
                              output_bytes)) {
        return false;
    }
    Impl::TransferSlot& transfer =
        implementation_->transfer_slots[implementation_->next_transfer_slot++ %
                                        implementation_->transfer_slots.size()];
    if (!stage_upload(implementation_->left_device, transfer.left_host, transfer.left_capacity,
                      query, query_bytes, implementation_->stream) ||
        !stage_upload(implementation_->right_device, transfer.right_host, transfer.right_capacity,
                      key, key_bytes, implementation_->stream) ||
        !stage_upload(implementation_->auxiliary_device, transfer.auxiliary_host,
                      transfer.auxiliary_capacity, value, value_bytes, implementation_->stream) ||
        !agentari_cuda_attention_forward_device(
            static_cast<const float*>(implementation_->left_device),
            static_cast<const float*>(implementation_->right_device),
            static_cast<const float*>(implementation_->auxiliary_device), batch, query_heads,
            key_value_heads, query_length, key_storage_length, key_length, head_dimension,
            value_dimension, causal, query_position_offset,
            static_cast<float*>(implementation_->output_device), implementation_->stream) ||
        !stage_download(output, output_bytes, implementation_->output_device, transfer.output_host,
                        transfer.output_capacity, implementation_->stream)) {
        return false;
    }
    return true;
#endif
}

}  // namespace agentari::gpu
