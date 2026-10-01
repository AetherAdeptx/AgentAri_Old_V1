#include "agentari/Tensor.hpp"
#include "agentari/CheckedMath.hpp"
#include "agentari/Kernel.hpp"
#include "agentari/Parallel.hpp"
#include "agentari/Profiler.hpp"
#include "agentari/System.hpp"
#include "agentari/CudaBackend.hpp"
#include "agentari/OpenClBackend.hpp"
#include "agentari/VulkanBackend.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <iomanip>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <unordered_set>
#include <unordered_map>
#include <utility>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace agentari::nn {
namespace {

thread_local bool gradients_enabled_state = true;
std::atomic<TensorBackend> selected_tensor_backend{TensorBackend::cpu};
std::atomic<gpu::VulkanComputeBackend*> selected_vulkan_backend{nullptr};
std::atomic<gpu::CudaComputeBackend*> selected_cuda_backend{nullptr};
std::atomic<gpu::OpenClComputeBackend*> selected_opencl_backend{nullptr};

#if AGENTARI_HAS_OPENBLAS
extern "C" {
void cblas_sgemm(int layout, int transpose_left, int transpose_right,
                 int rows, int columns, int inner, float alpha,
                 const float* left, int left_stride,
                 const float* right, int right_stride,
                 float beta, float* output, int output_stride);
void openblas_set_num_threads(int thread_count);
}

constexpr int cblas_row_major = 101;
constexpr int cblas_no_transpose = 111;
constexpr int cblas_transpose = 112;

bool cblas_dimension_fits(const std::size_t value) noexcept {
    return value <= static_cast<std::size_t>(std::numeric_limits<int>::max());
}

bool cblas_shape_fits(const std::size_t rows,
                      const std::size_t inner,
                      const std::size_t columns) noexcept {
    return cblas_dimension_fits(rows) && cblas_dimension_fits(inner) &&
           cblas_dimension_fits(columns);
}

void cblas_matmul(const float* left, const float* right, float* output,
                  const std::size_t rows, const std::size_t inner,
                  const std::size_t columns, const float beta = 0.0F,
                  const int transpose_left = cblas_no_transpose,
                  const int transpose_right = cblas_no_transpose) noexcept {
    cblas_sgemm(cblas_row_major, transpose_left, transpose_right,
                static_cast<int>(rows), static_cast<int>(columns), static_cast<int>(inner),
                1.0F, left,
                transpose_left == cblas_no_transpose ? static_cast<int>(inner)
                                                     : static_cast<int>(rows),
                right,
                transpose_right == cblas_no_transpose ? static_cast<int>(columns)
                                                      : static_cast<int>(inner),
                beta, output, static_cast<int>(columns));
}
#endif

#if defined(__x86_64__) || defined(__i386__)
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
float dot_product_avx2_fma(const float* left, const float* right, std::size_t count) noexcept {
    __m256 accumulator = _mm256_setzero_ps();
    std::size_t index = 0U;
    for (; index + 8U <= count; index += 8U) {
        accumulator = _mm256_fmadd_ps(_mm256_loadu_ps(left + index),
                                      _mm256_loadu_ps(right + index), accumulator);
    }
    alignas(32) float lanes[8]{};
    _mm256_store_ps(lanes, accumulator);
    float result = lanes[0] + lanes[1] + lanes[2] + lanes[3] +
                   lanes[4] + lanes[5] + lanes[6] + lanes[7];
    for (; index < count; ++index) {
        result += left[index] * right[index];
    }
    return result;
}
#endif
#endif

float dot_product(const float* left, const float* right, std::size_t count) noexcept {
#if defined(__x86_64__) || defined(__i386__)
#if defined(__GNUC__) || defined(__clang__)
    if (agentari::system::cpu_capabilities().avx2 &&
        agentari::system::cpu_capabilities().fma) {
        return dot_product_avx2_fma(left, right, count);
    }
#endif
#endif
    float result = 0.0F;
    for (std::size_t index = 0U; index < count; ++index) {
        result += left[index] * right[index];
    }
    return result;
}

// C += scalar * values. Keeping the output and right-hand slice contiguous
// lets projection matrices use the cache efficiently without allocating a
// full transposed copy for every matmul.
#if defined(__x86_64__) || defined(__i386__)
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
void scaled_add_avx2_fma(float* output, const float* values, const float scalar,
                         const std::size_t count) noexcept {
    const __m256 multiplier = _mm256_set1_ps(scalar);
    std::size_t index = 0U;
    for (; index + 8U <= count; index += 8U) {
        const __m256 destination = _mm256_loadu_ps(output + index);
        const __m256 source = _mm256_loadu_ps(values + index);
        _mm256_storeu_ps(output + index, _mm256_fmadd_ps(multiplier, source, destination));
    }
    for (; index < count; ++index) {
        output[index] += scalar * values[index];
    }
}
#endif
#endif

void scaled_add(float* output, const float* values, const float scalar,
                const std::size_t count) noexcept {
#if defined(__x86_64__) || defined(__i386__)
#if defined(__GNUC__) || defined(__clang__)
    if (agentari::system::cpu_capabilities().avx2 &&
        agentari::system::cpu_capabilities().fma) {
        scaled_add_avx2_fma(output, values, scalar, count);
        return;
    }
#endif
#endif
    for (std::size_t index = 0U; index < count; ++index) {
        output[index] += scalar * values[index];
    }
}

#if defined(__x86_64__) || defined(__i386__)
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2")))
void scale_in_place_avx2(float* values, const float scalar,
                         const std::size_t count) noexcept {
    const __m256 multiplier = _mm256_set1_ps(scalar);
    std::size_t index = 0U;
    for (; index + 8U <= count; index += 8U) {
        _mm256_storeu_ps(values + index,
                         _mm256_mul_ps(_mm256_loadu_ps(values + index), multiplier));
    }
    for (; index < count; ++index) {
        values[index] *= scalar;
    }
}
#endif
#endif

void scale_in_place(float* values, const float scalar, const std::size_t count) noexcept {
#if defined(__x86_64__) || defined(__i386__)
#if defined(__GNUC__) || defined(__clang__)
    if (agentari::system::cpu_capabilities().avx2) {
        scale_in_place_avx2(values, scalar, count);
        return;
    }
#endif
#endif
    for (std::size_t index = 0U; index < count; ++index) {
        values[index] *= scalar;
    }
}

void tiled_matmul(const float* left, const float* right, float* output,
                  const std::size_t rows, const std::size_t inner,
                  const std::size_t columns, const float* bias = nullptr) {
    // 64 x 128 FP32 tiles keep a right-hand block near L1/L2 size while each
    // worker exclusively owns its output row. This is exact ordinary FP32
    // GEMM arithmetic, with no model-weight packing or duplicate storage.
    constexpr std::size_t inner_tile = 64U;
    constexpr std::size_t column_tile = 128U;
    parallel::Config parallel_config;
    parallel_config.grain_size = 1U;
    // Tiny generation and unit-test projections are faster on the caller
    // thread; training windows have hundreds of rows and use the pool.
    parallel_config.minimum_parallel_work = 16U;
    parallel::parallel_for(0U, rows, [&](const std::size_t row) {
        float* output_row = output + row * columns;
        std::fill_n(output_row, columns, 0.0F);
        const float* left_row = left + row * inner;
        for (std::size_t column_begin = 0U; column_begin < columns;
             column_begin += column_tile) {
            const std::size_t active_columns =
                std::min(column_tile, columns - column_begin);
            for (std::size_t inner_begin = 0U; inner_begin < inner;
                 inner_begin += inner_tile) {
                const std::size_t inner_end = std::min(inner, inner_begin + inner_tile);
                for (std::size_t index = inner_begin; index < inner_end; ++index) {
                    scaled_add(output_row + column_begin,
                               right + index * columns + column_begin,
                               left_row[index], active_columns);
                }
            }
        }
        if (bias != nullptr) {
            for (std::size_t column = 0U; column < columns; ++column) {
                output_row[column] += bias[column];
            }
        }
    }, parallel_config);
}

void cpu_matmul(const float* left, const float* right, float* output,
                const std::size_t rows, const std::size_t inner,
                const std::size_t columns, const float* bias = nullptr) {
#if AGENTARI_HAS_OPENBLAS
    if (cblas_shape_fits(rows, inner, columns)) {
        cblas_matmul(left, right, output, rows, inner, columns);
        if (bias != nullptr) {
            parallel::Config bias_config;
            bias_config.minimum_parallel_work = 16U;
            parallel::parallel_for(0U, rows, [&](const std::size_t row) {
                float* output_row = output + row * columns;
                for (std::size_t column = 0U; column < columns; ++column) {
                    output_row[column] += bias[column];
                }
            }, bias_config);
        }
        return;
    }
#endif
    tiled_matmul(left, right, output, rows, inner, columns, bias);
}

void cpu_matmul_backward_input(const float* right,
                               const float* output_gradient,
                               float* input_gradient,
                               const std::size_t rows, const std::size_t inner,
                               const std::size_t columns) {
#if AGENTARI_HAS_OPENBLAS
    if (cblas_shape_fits(rows, inner, columns)) {
        cblas_matmul(output_gradient, right, input_gradient, rows, columns, inner,
                     1.0F, cblas_no_transpose, cblas_transpose);
        return;
    }
#endif
    parallel::Config gradient_config;
    gradient_config.minimum_parallel_work = 64U;
    parallel::parallel_for(0U, rows, [&](const std::size_t row) {
        const float* gradient_row = output_gradient + row * columns;
        for (std::size_t index = 0U; index < inner; ++index) {
            input_gradient[row * inner + index] += dot_product(
                gradient_row, right + index * columns, columns);
        }
    }, gradient_config);
}

void cpu_matmul_backward_weight(const float* left,
                                const float* output_gradient,
                                float* weight_gradient,
                                const std::size_t rows, const std::size_t inner,
                                const std::size_t columns) {
#if AGENTARI_HAS_OPENBLAS
    if (cblas_shape_fits(rows, inner, columns)) {
        cblas_matmul(left, output_gradient, weight_gradient, inner, rows, columns,
                     1.0F, cblas_transpose, cblas_no_transpose);
        return;
    }
#endif
    parallel::Config gradient_config;
    gradient_config.minimum_parallel_work = 64U;
    parallel::parallel_for(0U, inner, [&](const std::size_t index) {
        float* gradient_row = weight_gradient + index * columns;
        for (std::size_t row = 0U; row < rows; ++row) {
            scaled_add(gradient_row, output_gradient + row * columns,
                       left[row * inner + index], columns);
        }
    }, gradient_config);
}

std::size_t element_count(const Shape& shape) {
    if (shape.empty()) {
        return 1U;
    }

    std::size_t count = 1U;
    for (const std::size_t dimension : shape) {
        if (dimension == 0U) {
            count = 0U;
            continue;
        }
        count = agentari::checked_mul_size(count, dimension, "tensor shape is too large");
    }
    return count;
}

void require_defined(const Tensor& value, const char* operation) {
    if (!value.defined()) {
        throw std::invalid_argument(std::string(operation) + " received an undefined tensor");
    }
}

std::vector<std::size_t> strides_for(const Shape& shape) {
    std::vector<std::size_t> strides(shape.size(), 1U);
    std::size_t stride = 1U;
    for (std::size_t index = shape.size(); index > 0U; --index) {
        strides[index - 1U] = stride;
        const std::size_t dimension = shape[index - 1U];
        if (dimension != 0U && stride > std::numeric_limits<std::size_t>::max() / dimension) {
            throw std::overflow_error("tensor strides are too large");
        }
        stride *= dimension;
    }
    return strides;
}

std::size_t offset_for(const Shape& shape, std::initializer_list<std::size_t> indexes) {
    if (indexes.size() != shape.size()) {
        throw std::invalid_argument("tensor index rank does not match tensor rank");
    }

    const auto strides = strides_for(shape);
    std::size_t offset = 0U;
    std::size_t dimension_index = 0U;
    for (const std::size_t index : indexes) {
        if (index >= shape[dimension_index]) {
            throw std::out_of_range("tensor index is outside its shape");
        }
        if (index != 0U && strides[dimension_index] >
                                std::numeric_limits<std::size_t>::max() / index) {
            throw std::overflow_error("tensor index offset is too large");
        }
        const std::size_t contribution = index * strides[dimension_index];
        if (offset > std::numeric_limits<std::size_t>::max() - contribution) {
            throw std::overflow_error("tensor index offset is too large");
        }
        offset += contribution;
        ++dimension_index;
    }
    return offset;
}

bool should_track(const Tensor& value) {
    return gradients_enabled() && value.requires_grad();
}

bool should_track(const Tensor& left, const Tensor& right) {
    return gradients_enabled() && (left.requires_grad() || right.requires_grad());
}

// Leaf tensors (model parameters and explicit inputs) retain their gradient
// buffers so callers can inspect or optimise them. Intermediate operation
// tensors do not need a buffer during the forward pass: a gradient only exists
// once a downstream operation reaches them during backpropagation. Keeping
// this allocation lazy prevents every retained activation from carrying a
// same-sized second FP32 vector.
void ensure_gradient_storage(detail::TensorImpl& value) {
    if (value.requires_grad && value.grad.size() != value.data.size()) {
        value.grad.assign(value.data.size(), 0.0F);
    }
}

void release_gradient_storage(detail::TensorImpl& value) {
    std::vector<float>().swap(value.grad);
}

void attach_node(Tensor& output,
                 std::vector<std::shared_ptr<detail::TensorImpl>> parents,
                 std::function<void()> backward) {
    if (!output.requires_grad()) {
        return;
    }

    auto node = std::make_shared<detail::AutogradNode>();
    node->parents = std::move(parents);
    node->output = output.internal();
    node->backward = std::move(backward);
    output.internal()->creator = std::move(node);

    // Tensor constructors intentionally create gradients eagerly for leaf
    // tensors, which keeps the public parameter API simple. Once an operation
    // has an autograd node it is no longer a leaf, so its forward-pass buffer
    // can be returned to the heap until backward actually needs it.
    release_gradient_storage(*output.internal());
}

bool can_broadcast(const Tensor& source, const Shape& destination_shape) {
    if (source.shape() == destination_shape || source.numel() == 1U) {
        return true;
    }
    return source.ndim() == 1U && !destination_shape.empty() &&
           source.shape()[0] == destination_shape.back();
}

std::size_t broadcast_index(const Tensor& source,
                            std::size_t destination_index,
                            const Shape& destination_shape) {
    if (source.numel() == 1U) {
        return 0U;
    }
    if (source.shape() == destination_shape) {
        return destination_index;
    }
    return destination_index % source.shape()[0];
}

void require_binary_shapes(const Tensor& left, const Tensor& right, const char* operation) {
    require_defined(left, operation);
    require_defined(right, operation);
    const Shape destination_shape = left.numel() == 1U ? right.shape() : left.shape();
    if (!can_broadcast(left, destination_shape) || !can_broadcast(right, destination_shape)) {
        throw std::invalid_argument(std::string(operation) +
                                    " supports equal shapes, scalar broadcasting, or final-dimension broadcasting");
    }
}

float broadcast_value(const Tensor& value, std::size_t index, const Shape& destination_shape) {
    return value.values()[broadcast_index(value, index, destination_shape)];
}

Tensor binary_elementwise(const Tensor& left,
                          const Tensor& right,
                          const char* operation,
                          const std::function<float(float, float)>& forward,
                          const std::function<float(float, float, float)>& left_derivative,
                          const std::function<float(float, float, float)>& right_derivative,
                          gpu::ElementwiseOperation gpu_operation) {
    require_binary_shapes(left, right, operation);
    const Shape output_shape = left.numel() == 1U ? right.shape() : left.shape();
    std::vector<float> output_data(element_count(output_shape), 0.0F);
    bool used_vulkan = false;
    bool used_cuda = false;
    bool used_opencl = false;
    if (left.shape() == right.shape() && tensor_backend() == TensorBackend::vulkan) {
        if (gpu::VulkanComputeBackend* backend =
                selected_vulkan_backend.load(std::memory_order_acquire);
            backend != nullptr) {
            used_vulkan = backend->elementwise(gpu_operation, left.values().data(),
                                               right.values().data(), output_data.size(),
                                               output_data.data());
        }
    } else if (left.shape() == right.shape() && tensor_backend() == TensorBackend::cuda) {
        if (gpu::CudaComputeBackend* backend =
                selected_cuda_backend.load(std::memory_order_acquire);
            backend != nullptr) {
                used_cuda = backend->elementwise(gpu_operation, left.values().data(),
                                             right.values().data(), output_data.size(),
                                             output_data.data());
        }
    } else if (left.shape() == right.shape() && tensor_backend() == TensorBackend::opencl) {
        if (gpu::OpenClComputeBackend* backend =
                selected_opencl_backend.load(std::memory_order_acquire);
            backend != nullptr) {
            used_opencl = backend->elementwise(gpu_operation, left.values().data(),
                                                right.values().data(), output_data.size(),
                                                output_data.data());
        }
    }
    if (!used_vulkan && !used_cuda && !used_opencl) {
        parallel::Config parallel_config;
        parallel_config.minimum_parallel_work = 2048U;
        parallel::parallel_for(0U, output_data.size(), [&](std::size_t index) {
            output_data[index] = forward(broadcast_value(left, index, output_shape),
                                         broadcast_value(right, index, output_shape));
        }, parallel_config);
    }

    Tensor output(output_shape, std::move(output_data), should_track(left, right), false);
    const auto left_impl = left.internal();
    const auto right_impl = right.internal();
    const std::weak_ptr<detail::TensorImpl> output_impl = output.internal();
    attach_node(output, {left_impl, right_impl},
                [left_impl, right_impl, output_impl, left_derivative, right_derivative]() {
                    const auto result = output_impl.lock();
                    if (result == nullptr) {
                        return;
                    }
                    const std::size_t output_count = result->data.size();
                    const auto update_index = [&](std::size_t index) {
                        const float output_gradient = result->grad[index];
                        const std::size_t left_index = left_impl->data.size() == 1U
                                                           ? 0U
                                                           : (left_impl->shape == result->shape
                                                                  ? index
                                                                  : index % left_impl->shape[0]);
                        const std::size_t right_index = right_impl->data.size() == 1U
                                                            ? 0U
                                                            : (right_impl->shape == result->shape
                                                                   ? index
                                                                   : index % right_impl->shape[0]);
                        const float left_value = left_impl->data[left_index];
                        const float right_value = right_impl->data[right_index];
                        if (left_impl == right_impl) {
                            if (left_impl->requires_grad) {
                                // x op x has two derivative contributions to
                                // the same storage. Combining them before the
                                // write also keeps the parallel equal-shape
                                // path race-free.
                                left_impl->grad[left_index] +=
                                    left_derivative(output_gradient, left_value, right_value) +
                                    right_derivative(output_gradient, left_value, right_value);
                            }
                        } else {
                            if (left_impl->requires_grad) {
                                const float amount =
                                    left_derivative(output_gradient, left_value, right_value);
                                left_impl->grad[left_index] += amount;
                            }
                            if (right_impl->requires_grad) {
                                const float amount =
                                    right_derivative(output_gradient, left_value, right_value);
                                right_impl->grad[right_index] += amount;
                            }
                        }
                    };
                    if (left_impl->shape == result->shape && right_impl->shape == result->shape) {
                        parallel::Config parallel_config;
                        parallel_config.minimum_parallel_work = 2048U;
                        parallel::parallel_for(0U, output_count, update_index, parallel_config);
                    } else {
                        for (std::size_t index = 0U; index < output_count; ++index) {
                            update_index(index);
                        }
                    }
                });
    return output;
}

Tensor unary_elementwise(const Tensor& value,
                         const char* operation,
                         const std::function<float(float)>& forward,
                         const std::function<float(float)>& derivative,
                         gpu::ElementwiseOperation gpu_operation) {
    require_defined(value, operation);
    std::vector<float> output_data(value.numel(), 0.0F);
    bool used_vulkan = false;
    bool used_cuda = false;
    bool used_opencl = false;
    if (tensor_backend() == TensorBackend::vulkan) {
        if (gpu::VulkanComputeBackend* backend =
                selected_vulkan_backend.load(std::memory_order_acquire);
            backend != nullptr) {
            used_vulkan = backend->elementwise(gpu_operation, value.values().data(), nullptr,
                                               output_data.size(), output_data.data());
        }
    } else if (tensor_backend() == TensorBackend::cuda) {
        if (gpu::CudaComputeBackend* backend =
                selected_cuda_backend.load(std::memory_order_acquire);
            backend != nullptr) {
                used_cuda = backend->elementwise(gpu_operation, value.values().data(), nullptr,
                                             output_data.size(), output_data.data());
        }
    } else if (tensor_backend() == TensorBackend::opencl) {
        if (gpu::OpenClComputeBackend* backend =
                selected_opencl_backend.load(std::memory_order_acquire);
            backend != nullptr) {
            used_opencl = backend->elementwise(gpu_operation, value.values().data(), nullptr,
                                                output_data.size(), output_data.data());
        }
    }
    if (!used_vulkan && !used_cuda && !used_opencl) {
        parallel::Config parallel_config;
        parallel_config.minimum_parallel_work = 2048U;
        parallel::parallel_for(0U, value.numel(), [&](std::size_t index) {
            output_data[index] = forward(value.values()[index]);
        }, parallel_config);
    }

    Tensor output(value.shape(), std::move(output_data), should_track(value), false);
    const auto value_impl = value.internal();
    const std::weak_ptr<detail::TensorImpl> output_impl = output.internal();
    attach_node(output, {value_impl}, [value_impl, output_impl, derivative]() {
        const auto result = output_impl.lock();
        if (result == nullptr || !value_impl->requires_grad) {
            return;
        }
        parallel::Config parallel_config;
        parallel_config.minimum_parallel_work = 2048U;
        parallel::parallel_for(0U, result->data.size(), [&](std::size_t index) {
            value_impl->grad[index] += result->grad[index] * derivative(value_impl->data[index]);
        }, parallel_config);
    });
    return output;
}

}  // namespace

void set_tensor_backend(TensorBackend backend,
                        gpu::VulkanComputeBackend* vulkan_backend,
                        gpu::CudaComputeBackend* cuda_backend,
                        gpu::OpenClComputeBackend* opencl_backend) noexcept {
    selected_vulkan_backend.store(vulkan_backend, std::memory_order_release);
    selected_cuda_backend.store(cuda_backend, std::memory_order_release);
    selected_opencl_backend.store(opencl_backend, std::memory_order_release);
    selected_tensor_backend.store(backend, std::memory_order_release);
}

TensorBackend tensor_backend() noexcept {
    return selected_tensor_backend.load(std::memory_order_acquire);
}

void notify_tensor_data_modified(const float* host_data) noexcept {
    if (tensor_backend() != TensorBackend::cuda || host_data == nullptr) {
        return;
    }
    if (gpu::CudaComputeBackend* backend =
            selected_cuda_backend.load(std::memory_order_acquire);
        backend != nullptr) {
        backend->mark_host_buffer_dirty(host_data);
    }
}

void release_tensor_data(const float* host_data) noexcept {
    if (tensor_backend() != TensorBackend::cuda || host_data == nullptr) {
        return;
    }
    if (gpu::CudaComputeBackend* backend =
            selected_cuda_backend.load(std::memory_order_acquire);
        backend != nullptr) {
        backend->release_host_buffer(host_data);
    }
}

void set_cpu_blas_thread_count(const std::size_t thread_count) noexcept {
#if AGENTARI_HAS_OPENBLAS
    const std::size_t bounded = std::clamp(
        thread_count, std::size_t{1U},
        static_cast<std::size_t>(std::numeric_limits<int>::max()));
    openblas_set_num_threads(static_cast<int>(bounded));
#else
    (void)thread_count;
#endif
}

bool cpu_blas_available() noexcept {
#if AGENTARI_HAS_OPENBLAS
    return true;
#else
    return false;
#endif
}

NoGradGuard::NoGradGuard()
    : previous_state_(gradients_enabled_state) {
    gradients_enabled_state = false;
}

NoGradGuard::~NoGradGuard() {
    gradients_enabled_state = previous_state_;
}

bool gradients_enabled() noexcept {
    return gradients_enabled_state;
}

Tensor::Tensor(Shape shape, float value, bool requires_grad, bool allocate_gradient)
    : implementation_(std::make_shared<detail::TensorImpl>()) {
    implementation_->shape = std::move(shape);
    implementation_->data.assign(element_count(implementation_->shape), value);
    implementation_->requires_grad = requires_grad;
    if (requires_grad && allocate_gradient) {
        implementation_->grad.assign(implementation_->data.size(), 0.0F);
    }
    const std::size_t buffers = 1U + (requires_grad && allocate_gradient ? 1U : 0U);
    profile::record(profile::Event::tensor_allocation, 0U,
                    static_cast<std::uint64_t>(implementation_->data.size()) *
                        sizeof(float) * buffers);
}

Tensor::Tensor(Shape shape, std::vector<float> values, bool requires_grad,
               bool allocate_gradient)
    : implementation_(std::make_shared<detail::TensorImpl>()) {
    implementation_->shape = std::move(shape);
    const std::size_t expected_count = element_count(implementation_->shape);
    if (values.size() != expected_count) {
        throw std::invalid_argument("tensor data count does not match tensor shape");
    }
    implementation_->data = std::move(values);
    implementation_->requires_grad = requires_grad;
    if (requires_grad && allocate_gradient) {
        implementation_->grad.assign(implementation_->data.size(), 0.0F);
    }
    const std::size_t buffers = 1U + (requires_grad && allocate_gradient ? 1U : 0U);
    profile::record(profile::Event::tensor_allocation, 0U,
                    static_cast<std::uint64_t>(implementation_->data.size()) *
                        sizeof(float) * buffers);
}

Tensor::Tensor(std::shared_ptr<detail::TensorImpl> implementation)
    : implementation_(std::move(implementation)) {}

Tensor Tensor::scalar(float value, bool requires_grad, bool allocate_gradient) {
    return Tensor(Shape{}, std::vector<float>{value}, requires_grad, allocate_gradient);
}

Tensor Tensor::zeros(Shape shape, bool requires_grad) {
    return Tensor(std::move(shape), 0.0F, requires_grad);
}

Tensor Tensor::ones(Shape shape, bool requires_grad) {
    return Tensor(std::move(shape), 1.0F, requires_grad);
}

Tensor Tensor::random_normal(Shape shape,
                             float mean_value,
                             float standard_deviation,
                             std::uint64_t seed,
                             bool requires_grad) {
    if (!std::isfinite(mean_value) || !(standard_deviation >= 0.0F) ||
        !std::isfinite(standard_deviation)) {
        throw std::invalid_argument(
            "normal distribution mean and standard deviation must be finite, with non-negative deviation");
    }
    std::mt19937_64 generator(seed);
    std::normal_distribution<float> distribution(mean_value, standard_deviation);
    const std::size_t count = element_count(shape);
    std::vector<float> values(count, 0.0F);
    for (float& value : values) {
        value = distribution(generator);
    }
    return Tensor(std::move(shape), std::move(values), requires_grad);
}

bool Tensor::defined() const noexcept {
    return implementation_ != nullptr;
}

const Shape& Tensor::shape() const {
    require_defined(*this, "shape");
    return implementation_->shape;
}

std::size_t Tensor::ndim() const {
    return shape().size();
}

std::size_t Tensor::numel() const {
    require_defined(*this, "numel");
    return implementation_->data.size();
}

bool Tensor::requires_grad() const {
    return defined() && implementation_->requires_grad;
}

bool Tensor::has_grad() const {
    if (!requires_grad()) {
        return false;
    }
    return std::any_of(implementation_->grad.begin(), implementation_->grad.end(),
                       [](float value) { return value != 0.0F; });
}

const std::vector<float>& Tensor::values() const {
    require_defined(*this, "values");
    return implementation_->data;
}

std::vector<float>& Tensor::mutable_values() {
    require_defined(*this, "mutable_values");
    return implementation_->data;
}

const std::vector<float>& Tensor::grad_values() const {
    require_defined(*this, "grad_values");
    return implementation_->grad;
}

float Tensor::at(std::initializer_list<std::size_t> indexes) const {
    return values()[offset_for(shape(), indexes)];
}

float& Tensor::at(std::initializer_list<std::size_t> indexes) {
    return mutable_values()[offset_for(shape(), indexes)];
}

void Tensor::set_requires_grad(bool enabled) {
    require_defined(*this, "set_requires_grad");
    implementation_->requires_grad = enabled;
    implementation_->creator.reset();
    if (enabled) {
        implementation_->grad.assign(implementation_->data.size(), 0.0F);
    } else {
        // clear() leaves vector capacity allocated. Release the backing store
        // as well because inference-only models use this path specifically to
        // remove training memory from the resident set.
        std::vector<float>().swap(implementation_->grad);
    }
}

void Tensor::zero_grad() {
    if (requires_grad()) {
        parallel::Config parallel_config;
        parallel_config.minimum_parallel_work = 2048U;
        parallel::parallel_for(0U, implementation_->grad.size(),
                               [this](std::size_t index) {
                                   implementation_->grad[index] = 0.0F;
                               }, parallel_config);
    }
}

void Tensor::backward() const {
    require_defined(*this, "backward");
    if (numel() != 1U) {
        throw std::invalid_argument("backward() requires a scalar tensor; provide an explicit gradient otherwise");
    }
    backward(Tensor::scalar(1.0F));
}

void Tensor::backward(const Tensor& gradient) const {
    profile::Scope profile_scope(profile::Event::backward);
    require_defined(*this, "backward");
    require_defined(gradient, "backward");
    if (!requires_grad()) {
        throw std::invalid_argument("cannot backpropagate from a tensor that does not require gradients");
    }
    if (shape() != gradient.shape()) {
        throw std::invalid_argument("backward gradient shape does not match output shape");
    }
    if (std::any_of(gradient.values().begin(), gradient.values().end(),
                    [](const float value) { return !std::isfinite(value); })) {
        throw std::invalid_argument("backward gradient must contain only finite values");
    }

    std::vector<std::shared_ptr<detail::TensorImpl>> topology;
    std::unordered_set<const detail::TensorImpl*> visited;
    const std::function<void(const std::shared_ptr<detail::TensorImpl>&)> visit =
        [&topology, &visited, &visit](const std::shared_ptr<detail::TensorImpl>& value) {
            if (value == nullptr || !visited.insert(value.get()).second) {
                return;
            }
            if (value->creator != nullptr) {
                for (const auto& parent : value->creator->parents) {
                    visit(parent);
                }
            }
            topology.push_back(value);
    };
    visit(implementation_);

    // The root can itself be an operation tensor whose forward-pass gradient
    // was released by attach_node(). Materialize only the root here; all other
    // gradients are materialized just-in-time as they become parents of a
    // backpropagation node below.
    ensure_gradient_storage(*implementation_);
    parallel::Config parallel_config;
    parallel_config.minimum_parallel_work = 2048U;
    parallel::parallel_for(0U, numel(), [&](std::size_t index) {
        implementation_->grad[index] += gradient.values()[index];
    }, parallel_config);

    for (auto iterator = topology.rbegin(); iterator != topology.rend(); ++iterator) {
        const auto& value = *iterator;
        if (value->creator != nullptr && value->creator->backward) {
            // A node reads its own output gradient and writes into its
            // parents. Allocate the needed buffers at this last possible
            // moment. Topological reverse order guarantees every contribution
            // to an intermediate has arrived before its node runs.
            ensure_gradient_storage(*value);
            for (const auto& parent : value->creator->parents) {
                if (parent != nullptr) {
                    ensure_gradient_storage(*parent);
                }
            }
            value->creator->backward();

            // This is an intermediate by definition (leaves have no creator),
            // and its gradient has now been fully consumed. Releasing it here
            // lowers the backward-pass peak without changing any derivative.
            release_gradient_storage(*value);
        }
    }
}

Tensor Tensor::detach() const {
    require_defined(*this, "detach");
    return Tensor(shape(), values(), false);
}

Tensor activation_checkpoint(
    const Tensor& input,
    std::function<Tensor(const Tensor&)> function) {
    require_defined(input, "activation_checkpoint");
    if (!function) {
        throw std::invalid_argument("activation checkpoint requires a function");
    }
    if (!gradients_enabled() || !input.requires_grad()) {
        return function(input);
    }

    Shape output_shape;
    std::vector<float> output_values;
    {
        NoGradGuard no_grad;
        // NoGradGuard already suppresses graph construction. Passing the
        // original immutable input avoids a full activation-sized deep copy;
        // the saved output below remains independent of the replay graph.
        const Tensor detached_output = function(input);
        if (!detached_output.defined()) {
            throw std::runtime_error("activation checkpoint function returned no tensor");
        }
        output_shape = detached_output.shape();
        output_values = detached_output.values();
    }

    Tensor output(output_shape, std::move(output_values), true, false);
    const auto input_impl = input.internal();
    const std::weak_ptr<detail::TensorImpl> output_impl = output.internal();
    attach_node(output, {input_impl},
                [input_impl, output_impl, function = std::move(function), output_shape]() {
        const auto result = output_impl.lock();
        if (result == nullptr) {
            return;
        }
        Tensor replay_input(input_impl->shape, input_impl->data, true);
        const Tensor replay_output = function(replay_input);
        if (replay_output.shape() != output_shape) {
            throw std::runtime_error("activation checkpoint recompute shape changed");
        }
        replay_output.backward(Tensor(output_shape, result->grad, false));
        if (input_impl->requires_grad) {
            const auto& replay_gradient = replay_input.grad_values();
            parallel::Config parallel_config;
            parallel_config.minimum_parallel_work = 2048U;
            parallel::parallel_for(0U, replay_gradient.size(), [&](std::size_t index) {
                input_impl->grad[index] += replay_gradient[index];
            }, parallel_config);
        }
    });
    return output;
}

Tensor Tensor::reshape(Shape new_shape) const {
    require_defined(*this, "reshape");
    if (element_count(new_shape) != numel()) {
        throw std::invalid_argument("reshape must preserve the number of elements");
    }
    Tensor output(std::move(new_shape), values(), should_track(*this), false);
    const auto value_impl = implementation_;
    const std::weak_ptr<detail::TensorImpl> output_impl = output.internal();
    attach_node(output, {value_impl}, [value_impl, output_impl]() {
        const auto result = output_impl.lock();
        if (result == nullptr || !value_impl->requires_grad) {
            return;
        }
        parallel::Config parallel_config;
        parallel_config.minimum_parallel_work = 2048U;
        parallel::parallel_for(0U, result->grad.size(), [&](std::size_t index) {
            value_impl->grad[index] += result->grad[index];
        }, parallel_config);
    });
    return output;
}

Tensor Tensor::transpose() const {
    require_defined(*this, "transpose");
    if (ndim() != 2U) {
        throw std::invalid_argument("transpose currently requires a rank-2 tensor");
    }
    const std::size_t rows = shape()[0];
    const std::size_t columns = shape()[1];
    std::vector<float> output_data(numel(), 0.0F);
    parallel::Config parallel_config;
    parallel_config.minimum_parallel_work = 1024U;
    parallel::parallel_for(0U, rows, [&](std::size_t row) {
        for (std::size_t column = 0U; column < columns; ++column) {
            output_data[column * rows + row] = values()[row * columns + column];
        }
    }, parallel_config);

    Tensor output(Shape{columns, rows}, std::move(output_data), should_track(*this), false);
    const auto value_impl = implementation_;
    const std::weak_ptr<detail::TensorImpl> output_impl = output.internal();
    attach_node(output, {value_impl}, [value_impl, output_impl, rows, columns]() {
        const auto result = output_impl.lock();
        if (result == nullptr || !value_impl->requires_grad) {
            return;
        }
        parallel::Config gradient_config;
        gradient_config.minimum_parallel_work = 1024U;
        parallel::parallel_for(0U, rows, [&](std::size_t row) {
            for (std::size_t column = 0U; column < columns; ++column) {
                value_impl->grad[row * columns + column] += result->grad[column * rows + row];
            }
        }, gradient_config);
    });
    return output;
}

std::string Tensor::describe() const {
    require_defined(*this, "describe");
    std::ostringstream output;
    output << "Tensor(shape=[";
    for (std::size_t index = 0U; index < shape().size(); ++index) {
        if (index != 0U) {
            output << ',';
        }
        output << shape()[index];
    }
    output << "], values=[";
    const std::size_t preview_count = std::min<std::size_t>(values().size(), 12U);
    output << std::setprecision(5);
    for (std::size_t index = 0U; index < preview_count; ++index) {
        if (index != 0U) {
            output << ',';
        }
        output << values()[index];
    }
    if (preview_count < values().size()) {
        output << ",...";
    }
    output << "])";
    return output.str();
}

const std::shared_ptr<detail::TensorImpl>& Tensor::internal() const noexcept {
    return implementation_;
}

Tensor operator+(const Tensor& left, const Tensor& right) {
    return binary_elementwise(left, right, "addition",
                              [](float a, float b) { return a + b; },
                              [](float gradient, float, float) { return gradient; },
                              [](float gradient, float, float) { return gradient; },
                              gpu::ElementwiseOperation::add);
}

Tensor operator-(const Tensor& left, const Tensor& right) {
    return binary_elementwise(left, right, "subtraction",
                              [](float a, float b) { return a - b; },
                              [](float gradient, float, float) { return gradient; },
                              [](float gradient, float, float) { return -gradient; },
                              gpu::ElementwiseOperation::subtract);
}

Tensor operator*(const Tensor& left, const Tensor& right) {
    return binary_elementwise(left, right, "multiplication",
                              [](float a, float b) { return a * b; },
                              [](float gradient, float, float right_value) {
                                  return gradient * right_value;
                              },
                              [](float gradient, float left_value, float) {
                                  return gradient * left_value;
                              },
                              gpu::ElementwiseOperation::multiply);
}

Tensor operator*(const Tensor& value, float scalar) {
    return value * Tensor::scalar(scalar);
}

Tensor operator*(float scalar, const Tensor& value) {
    return value * scalar;
}

Tensor operator/(const Tensor& value, float scalar) {
    if (scalar == 0.0F || !std::isfinite(scalar)) {
        throw std::invalid_argument("tensor division requires a finite non-zero scalar");
    }
    return value * (1.0F / scalar);
}

Tensor matmul(const Tensor& left, const Tensor& right) {
    profile::Scope profile_scope(profile::Event::matmul_forward);
    require_defined(left, "matmul");
    require_defined(right, "matmul");
    if (left.ndim() != 2U || right.ndim() != 2U || left.shape()[0] == 0U ||
        left.shape()[1] == 0U || right.shape()[1] == 0U ||
        left.shape()[1] != right.shape()[0]) {
        throw std::invalid_argument("matmul requires rank-2 tensors with compatible inner dimensions");
    }

    const std::size_t rows = left.shape()[0];
    const std::size_t inner = left.shape()[1];
    const std::size_t columns = right.shape()[1];
    const auto checked_product = [](std::size_t first, std::size_t second) {
        if (first != 0U && second > std::numeric_limits<std::size_t>::max() / first) {
            throw std::overflow_error("tensor matmul shape is too large");
        }
        return first * second;
    };
    const std::size_t output_count = checked_product(rows, columns);
    std::vector<float> output_data(output_count, 0.0F);
    bool used_vulkan = false;
    bool used_cuda = false;
    bool used_opencl = false;
    if (tensor_backend() == TensorBackend::vulkan) {
        if (gpu::VulkanComputeBackend* backend =
                selected_vulkan_backend.load(std::memory_order_acquire);
            backend != nullptr) {
            used_vulkan = backend->matmul(left.values().data(), rows, inner,
                                          right.values().data(), columns,
                                          output_data.data());
        }
    } else if (tensor_backend() == TensorBackend::cuda) {
        if (gpu::CudaComputeBackend* backend =
                selected_cuda_backend.load(std::memory_order_acquire);
            backend != nullptr) {
                used_cuda = backend->matmul(left.values().data(), rows, inner,
                                        right.values().data(), columns,
                                        output_data.data());
        }
    } else if (tensor_backend() == TensorBackend::opencl) {
        if (gpu::OpenClComputeBackend* backend =
                selected_opencl_backend.load(std::memory_order_acquire);
            backend != nullptr) {
            used_opencl = backend->matmul(left.values().data(), rows, inner,
                                           right.values().data(), columns,
                                           output_data.data());
        }
    }
    if (!used_vulkan && !used_cuda && !used_opencl) {
        cpu_matmul(left.values().data(), right.values().data(), output_data.data(),
                   rows, inner, columns);
    }

    Tensor output(Shape{rows, columns}, std::move(output_data), should_track(left, right), false);
    const auto left_impl = left.internal();
    const auto right_impl = right.internal();
    const std::weak_ptr<detail::TensorImpl> output_impl = output.internal();
    attach_node(output, {left_impl, right_impl},
                [left_impl, right_impl, output_impl, rows, inner, columns]() {
                    const auto result = output_impl.lock();
                    if (result == nullptr) {
                        return;
                    }
                    if (left_impl->requires_grad) {
                        profile::Scope input_profile(profile::Event::matmul_backward_input);
                        bool used_cuda_backward = false;
                        if (tensor_backend() == TensorBackend::cuda) {
                            if (gpu::CudaComputeBackend* backend =
                                    selected_cuda_backend.load(std::memory_order_acquire);
                                backend != nullptr) {
                                std::vector<float> gradient_delta(
                                    agentari::checked_mul_size(rows, inner,
                                                               "CUDA input gradient is too large"),
                                    0.0F);
                                used_cuda_backward = backend->matmul_right_transposed(
                                    result->grad.data(), rows, columns, right_impl->data.data(),
                                    inner, gradient_delta.data());
                                if (used_cuda_backward) {
                                    scaled_add(left_impl->grad.data(), gradient_delta.data(), 1.0F,
                                               gradient_delta.size());
                                }
                            }
                        }
                        if (!used_cuda_backward) {
                            cpu_matmul_backward_input(right_impl->data.data(),
                                                      result->grad.data(), left_impl->grad.data(),
                                                      rows, inner, columns);
                        }
                    }
                    if (right_impl->requires_grad) {
                        profile::Scope weight_profile(profile::Event::matmul_backward_weight);
                        bool used_cuda_backward = false;
                        if (tensor_backend() == TensorBackend::cuda) {
                            if (gpu::CudaComputeBackend* backend =
                                    selected_cuda_backend.load(std::memory_order_acquire);
                                backend != nullptr) {
                                std::vector<float> gradient_delta(
                                    agentari::checked_mul_size(inner, columns,
                                                               "CUDA weight gradient is too large"),
                                    0.0F);
                                used_cuda_backward = backend->matmul_left_transposed(
                                    left_impl->data.data(), rows, inner, result->grad.data(),
                                    columns, gradient_delta.data());
                                if (used_cuda_backward) {
                                    scaled_add(right_impl->grad.data(), gradient_delta.data(), 1.0F,
                                               gradient_delta.size());
                                }
                            }
                        }
                        if (!used_cuda_backward) {
                            cpu_matmul_backward_weight(left_impl->data.data(),
                                                       result->grad.data(), right_impl->grad.data(),
                                                       rows, inner, columns);
                        }
                    }
                });
    return output;
}

Tensor linear_with_bias(const Tensor& input,
                        const Tensor& weight,
                        const Tensor& bias) {
    profile::Scope profile_scope(profile::Event::matmul_forward);
    require_defined(input, "linear_with_bias");
    require_defined(weight, "linear_with_bias");
    require_defined(bias, "linear_with_bias");
    if (input.ndim() != 2U || weight.ndim() != 2U || bias.ndim() != 1U ||
        input.shape()[0] == 0U || input.shape()[1] == 0U || weight.shape()[1] == 0U ||
        input.shape()[1] != weight.shape()[0] || bias.shape()[0] != weight.shape()[1]) {
        throw std::invalid_argument(
            "linear_with_bias requires [rows, inputs], [inputs, outputs], and [outputs]");
    }
    const std::size_t rows = input.shape()[0];
    const std::size_t inner = input.shape()[1];
    const std::size_t columns = weight.shape()[1];
    const std::size_t output_count = agentari::checked_mul_size(
        rows, columns, "linear output shape is too large");
    std::vector<float> output_data(output_count, 0.0F);
    bool used_vulkan = false;
    bool used_cuda = false;
    bool used_opencl = false;
    if (tensor_backend() == TensorBackend::vulkan) {
        if (gpu::VulkanComputeBackend* backend =
                selected_vulkan_backend.load(std::memory_order_acquire);
            backend != nullptr) {
            used_vulkan = backend->matmul(input.values().data(), rows, inner,
                                          weight.values().data(), columns,
                                          output_data.data());
        }
    } else if (tensor_backend() == TensorBackend::cuda) {
        if (gpu::CudaComputeBackend* backend =
                selected_cuda_backend.load(std::memory_order_acquire);
            backend != nullptr) {
                used_cuda = backend->matmul_parameter_right(input.values().data(), rows, inner,
                                                            weight.values().data(), columns,
                                                            output_data.data());
        }
    } else if (tensor_backend() == TensorBackend::opencl) {
        if (gpu::OpenClComputeBackend* backend =
                selected_opencl_backend.load(std::memory_order_acquire);
            backend != nullptr) {
            used_opencl = backend->matmul(input.values().data(), rows, inner,
                                           weight.values().data(), columns,
                                           output_data.data());
        }
    }
    if (used_vulkan || used_cuda || used_opencl) {
        parallel::Config bias_config;
        bias_config.minimum_parallel_work = 16U;
        parallel::parallel_for(0U, rows, [&](const std::size_t row) {
            float* output_row = output_data.data() + row * columns;
            for (std::size_t column = 0U; column < columns; ++column) {
                output_row[column] += bias.values()[column];
            }
        }, bias_config);
    } else {
        cpu_matmul(input.values().data(), weight.values().data(), output_data.data(),
                   rows, inner, columns, bias.values().data());
    }

    Tensor output(Shape{rows, columns}, std::move(output_data),
                  should_track(input, weight) || should_track(bias), false);
    const auto input_impl = input.internal();
    const auto weight_impl = weight.internal();
    const auto bias_impl = bias.internal();
    const std::weak_ptr<detail::TensorImpl> output_impl = output.internal();
    attach_node(output, {input_impl, weight_impl, bias_impl},
                [input_impl, weight_impl, bias_impl, output_impl,
                 rows, inner, columns]() {
        const auto result = output_impl.lock();
        if (result == nullptr) {
            return;
        }
        if (input_impl->requires_grad) {
            profile::Scope input_profile(profile::Event::matmul_backward_input);
            bool used_cuda_backward = false;
            if (tensor_backend() == TensorBackend::cuda) {
                if (gpu::CudaComputeBackend* backend =
                        selected_cuda_backend.load(std::memory_order_acquire);
                    backend != nullptr) {
                    std::vector<float> gradient_delta(
                        agentari::checked_mul_size(rows, inner, "CUDA input gradient is too large"),
                        0.0F);
                    used_cuda_backward = backend->matmul_right_transposed(
                        result->grad.data(), rows, columns, weight_impl->data.data(), inner,
                        gradient_delta.data());
                    if (used_cuda_backward) {
                        scaled_add(input_impl->grad.data(), gradient_delta.data(), 1.0F,
                                   gradient_delta.size());
                    }
                }
            }
            if (!used_cuda_backward) {
                cpu_matmul_backward_input(weight_impl->data.data(), result->grad.data(),
                                          input_impl->grad.data(), rows, inner, columns);
            }
        }
        if (weight_impl->requires_grad) {
            profile::Scope weight_profile(profile::Event::matmul_backward_weight);
            bool used_cuda_backward = false;
            if (tensor_backend() == TensorBackend::cuda) {
                if (gpu::CudaComputeBackend* backend =
                        selected_cuda_backend.load(std::memory_order_acquire);
                    backend != nullptr) {
                    std::vector<float> gradient_delta(
                        agentari::checked_mul_size(inner, columns,
                                                   "CUDA weight gradient is too large"),
                        0.0F);
                    used_cuda_backward = backend->matmul_left_transposed(
                        input_impl->data.data(), rows, inner, result->grad.data(), columns,
                        gradient_delta.data());
                    if (used_cuda_backward) {
                        scaled_add(weight_impl->grad.data(), gradient_delta.data(), 1.0F,
                                   gradient_delta.size());
                    }
                }
            }
            if (!used_cuda_backward) {
                cpu_matmul_backward_weight(input_impl->data.data(), result->grad.data(),
                                           weight_impl->grad.data(), rows, inner, columns);
            }
        }
        if (bias_impl->requires_grad) {
            parallel::Config gradient_config;
            gradient_config.minimum_parallel_work = 64U;
            parallel::parallel_for(0U, columns, [&](const std::size_t column) {
                float gradient = 0.0F;
                for (std::size_t row = 0U; row < rows; ++row) {
                    gradient += result->grad[row * columns + column];
                }
                bias_impl->grad[column] += gradient;
            }, gradient_config);
        }
    });
    return output;
}

Tensor relu(const Tensor& value) {
    return unary_elementwise(value, "relu",
                             [](float input) { return std::max(0.0F, input); },
                             [](float input) { return input > 0.0F ? 1.0F : 0.0F; },
                             gpu::ElementwiseOperation::relu);
}

Tensor silu(const Tensor& value) {
    return unary_elementwise(value, "silu",
                             [](float input) {
                                 const float sigmoid_value = 1.0F / (1.0F + std::exp(-input));
                                 return input * sigmoid_value;
                             },
                             [](float input) {
                                 const float sigmoid_value = 1.0F / (1.0F + std::exp(-input));
                                 return sigmoid_value * (1.0F + input * (1.0F - sigmoid_value));
                             },
                             gpu::ElementwiseOperation::silu);
}

Tensor swiglu_product(const Tensor& gate_pre_activation, const Tensor& value) {
    require_defined(gate_pre_activation, "swiglu_product");
    require_defined(value, "swiglu_product");
    if (gate_pre_activation.shape() != value.shape() || gate_pre_activation.numel() == 0U) {
        throw std::invalid_argument("swiglu_product requires equal non-empty tensor shapes");
    }
    std::vector<float> output_data(value.numel(), 0.0F);
    bool used_cuda = false;
    if (tensor_backend() == TensorBackend::cuda) {
        if (gpu::CudaComputeBackend* backend =
                selected_cuda_backend.load(std::memory_order_acquire);
            backend != nullptr) {
            used_cuda = backend->swiglu(gate_pre_activation.values().data(), value.values().data(),
                                        output_data.size(), output_data.data());
        }
    }
    if (!used_cuda) {
        parallel::Config parallel_config;
        parallel_config.minimum_parallel_work = 2048U;
        parallel::parallel_for(0U, output_data.size(), [&](const std::size_t index) {
            const float gate = gate_pre_activation.values()[index];
            const float sigmoid_value = 1.0F / (1.0F + std::exp(-gate));
            output_data[index] = gate * sigmoid_value * value.values()[index];
        }, parallel_config);
    }

    Tensor output(value.shape(), std::move(output_data),
                  should_track(gate_pre_activation, value), false);
    const auto gate_impl = gate_pre_activation.internal();
    const auto value_impl = value.internal();
    const std::weak_ptr<detail::TensorImpl> output_impl = output.internal();
    attach_node(output, {gate_impl, value_impl},
                [gate_impl, value_impl, output_impl]() {
        const auto result = output_impl.lock();
        if (result == nullptr) {
            return;
        }
        parallel::Config gradient_config;
        gradient_config.minimum_parallel_work = 2048U;
        parallel::parallel_for(0U, result->data.size(), [&](const std::size_t index) {
            const float gate = gate_impl->data[index];
            const float sigmoid_value = 1.0F / (1.0F + std::exp(-gate));
            const float output_gradient = result->grad[index];
            if (gate_impl->requires_grad) {
                const float silu_derivative =
                    sigmoid_value * (1.0F + gate * (1.0F - sigmoid_value));
                gate_impl->grad[index] +=
                    output_gradient * silu_derivative * value_impl->data[index];
            }
            if (value_impl->requires_grad) {
                value_impl->grad[index] += output_gradient * gate * sigmoid_value;
            }
        }, gradient_config);
    });
    return output;
}

Tensor gelu(const Tensor& value) {
    constexpr float coefficient = 0.044715F;
    constexpr float root_two_over_pi = 0.7978845608F;
    return unary_elementwise(value, "gelu",
                             [](float input) {
                                 const float inner = root_two_over_pi *
                                                      (input + coefficient * input * input * input);
                                 return 0.5F * input * (1.0F + std::tanh(inner));
                             },
                             [](float input) {
                                 const float inner = root_two_over_pi *
                                                      (input + coefficient * input * input * input);
                                 const float tanh_inner = std::tanh(inner);
                                 const float derivative_inner = root_two_over_pi *
                                                                (1.0F + 3.0F * coefficient * input * input);
                                 return 0.5F * (1.0F + tanh_inner) +
                                        0.5F * input * (1.0F - tanh_inner * tanh_inner) * derivative_inner;
                             },
                             gpu::ElementwiseOperation::gelu);
}

Tensor sigmoid(const Tensor& value) {
    return unary_elementwise(value, "sigmoid",
                             [](float input) { return 1.0F / (1.0F + std::exp(-input)); },
                             [](float input) {
                                 const float result = 1.0F / (1.0F + std::exp(-input));
                                 return result * (1.0F - result);
                             },
                             gpu::ElementwiseOperation::sigmoid);
}

Tensor sum(const Tensor& value) {
    require_defined(value, "sum");
    const std::size_t worker_count = parallel::worker_count_for(value.numel());
    std::vector<float> partials(worker_count, 0.0F);
    parallel::Config reduction_config;
    reduction_config.worker_count = worker_count;
    reduction_config.grain_size = 1U;
    reduction_config.minimum_parallel_work = 1U;
    parallel::parallel_for(0U, worker_count, [&](std::size_t worker) {
        const std::size_t begin = value.numel() * worker / worker_count;
        const std::size_t end = value.numel() * (worker + 1U) / worker_count;
        partials[worker] = std::accumulate(value.values().begin() +
                                               static_cast<std::ptrdiff_t>(begin),
                                           value.values().begin() +
                                               static_cast<std::ptrdiff_t>(end), 0.0F);
    }, reduction_config);
    const float result = std::accumulate(partials.begin(), partials.end(), 0.0F);
    Tensor output = Tensor::scalar(result, should_track(value), false);
    const auto value_impl = value.internal();
    const std::weak_ptr<detail::TensorImpl> output_impl = output.internal();
    attach_node(output, {value_impl}, [value_impl, output_impl]() {
        const auto result_impl = output_impl.lock();
        if (result_impl == nullptr || !value_impl->requires_grad) {
            return;
        }
        parallel::Config parallel_config;
        parallel_config.minimum_parallel_work = 2048U;
        parallel::parallel_for(0U, value_impl->grad.size(), [&](std::size_t index) {
            value_impl->grad[index] += result_impl->grad[0U];
        }, parallel_config);
    });
    return output;
}

Tensor mean(const Tensor& value) {
    require_defined(value, "mean");
    if (value.numel() == 0U) {
        throw std::invalid_argument("mean cannot operate on an empty tensor");
    }
    return sum(value) / static_cast<float>(value.numel());
}

Tensor softmax(const Tensor& value) {
    require_defined(value, "softmax");
    if (std::any_of(value.values().begin(), value.values().end(),
                    [](const float element) { return !std::isfinite(element); })) {
        throw std::invalid_argument("softmax input must contain only finite values");
    }
    if (value.ndim() == 0U) {
        return Tensor::ones(Shape{}, should_track(value));
    }

    const std::size_t width = value.shape().back();
    if (width == 0U) {
        throw std::invalid_argument("softmax cannot operate on an empty final dimension");
    }
    const std::size_t rows = value.numel() / width;
    std::vector<float> output_data(value.numel(), 0.0F);
    parallel::Config parallel_config;
    parallel_config.minimum_parallel_work = 64U;
    parallel::parallel_for(0U, rows, [&](std::size_t row) {
        const auto begin = value.values().begin() + static_cast<std::ptrdiff_t>(row * width);
        const auto end = begin + static_cast<std::ptrdiff_t>(width);
        const float maximum = *std::max_element(begin, end);
        float denominator = 0.0F;
        for (std::size_t column = 0U; column < width; ++column) {
            const float exponent = std::exp(value.values()[row * width + column] - maximum);
            output_data[row * width + column] = exponent;
            denominator += exponent;
        }
        for (std::size_t column = 0U; column < width; ++column) {
            output_data[row * width + column] /= denominator;
        }
    }, parallel_config);

    Tensor output(value.shape(), std::move(output_data), should_track(value), false);
    const auto value_impl = value.internal();
    const std::weak_ptr<detail::TensorImpl> output_impl = output.internal();
    attach_node(output, {value_impl}, [value_impl, output_impl, width]() {
        const auto result = output_impl.lock();
        if (result == nullptr || !value_impl->requires_grad) {
            return;
        }
        const std::size_t gradient_rows = result->data.size() / width;
        parallel::Config gradient_config;
        gradient_config.minimum_parallel_work = 64U;
        parallel::parallel_for(0U, gradient_rows, [&](std::size_t row) {
            float weighted_gradient = 0.0F;
            for (std::size_t column = 0U; column < width; ++column) {
                weighted_gradient += result->grad[row * width + column] *
                                     result->data[row * width + column];
            }
            for (std::size_t column = 0U; column < width; ++column) {
                const float probability = result->data[row * width + column];
                value_impl->grad[row * width + column] += probability *
                                                          (result->grad[row * width + column] -
                                                           weighted_gradient);
            }
        }, gradient_config);
    });
    return output;
}

Tensor cross_entropy(const Tensor& logits, const std::vector<std::size_t>& targets) {
    require_defined(logits, "cross_entropy");
    if (logits.ndim() != 2U || logits.shape()[0] == 0U ||
        logits.shape()[0] != targets.size() || logits.shape()[1] == 0U) {
        throw std::invalid_argument("cross_entropy requires [batch, classes] logits and one target per row");
    }

    const std::size_t batch = logits.shape()[0];
    const std::size_t classes = logits.shape()[1];
    if (std::any_of(logits.values().begin(), logits.values().end(),
                    [](const float value) { return !std::isfinite(value); })) {
        throw std::invalid_argument("cross_entropy logits must be finite");
    }
    for (const std::size_t target : targets) {
        if (target >= classes) {
            throw std::out_of_range("cross_entropy target is outside the class dimension");
        }
    }
    std::vector<float> probabilities(logits.numel(), 0.0F);
    std::vector<float> row_losses(batch, 0.0F);
    parallel::Config parallel_config;
    parallel_config.minimum_parallel_work = 32U;
    parallel::parallel_for(0U, batch, [&](std::size_t row) {
        if (targets[row] >= classes) {
            throw std::out_of_range("cross_entropy target is outside the class dimension");
        }
        const auto begin = logits.values().begin() + static_cast<std::ptrdiff_t>(row * classes);
        const auto end = begin + static_cast<std::ptrdiff_t>(classes);
        const float maximum = *std::max_element(begin, end);
        float denominator = 0.0F;
        for (std::size_t column = 0U; column < classes; ++column) {
            const float exponent = std::exp(logits.values()[row * classes + column] - maximum);
            probabilities[row * classes + column] = exponent;
            denominator += exponent;
        }
        if (!(denominator > 0.0F) || !std::isfinite(denominator)) {
            throw std::runtime_error("cross_entropy softmax denominator is invalid");
        }
        row_losses[row] = std::log(denominator) + maximum -
                          logits.values()[row * classes + targets[row]];
        for (std::size_t column = 0U; column < classes; ++column) {
            probabilities[row * classes + column] /= denominator;
        }
    }, parallel_config);
    const float loss = std::accumulate(row_losses.begin(), row_losses.end(), 0.0F) /
                       static_cast<float>(batch);

    Tensor output = Tensor::scalar(loss, should_track(logits), false);
    const auto logits_impl = logits.internal();
    const std::weak_ptr<detail::TensorImpl> output_impl = output.internal();
    attach_node(output, {logits_impl},
                [logits_impl, output_impl, probabilities = std::move(probabilities), targets, batch, classes]() {
                    const auto result = output_impl.lock();
                    if (result == nullptr || !logits_impl->requires_grad) {
                        return;
                    }
                    const float scale = result->grad[0U] / static_cast<float>(batch);
                    parallel::Config gradient_config;
                    gradient_config.minimum_parallel_work = 32U;
                    parallel::parallel_for(0U, batch, [&](std::size_t row) {
                        for (std::size_t column = 0U; column < classes; ++column) {
                            float gradient = probabilities[row * classes + column];
                            if (column == targets[row]) {
                                gradient -= 1.0F;
                            }
                            logits_impl->grad[row * classes + column] += scale * gradient;
                        }
                    }, gradient_config);
                });
    return output;
}

Tensor embedding(const Tensor& weights, const std::vector<std::size_t>& token_ids) {
    require_defined(weights, "embedding");
    if (weights.ndim() != 2U || weights.shape()[0] == 0U || weights.shape()[1] == 0U ||
        token_ids.empty()) {
        throw std::invalid_argument("embedding weights must have shape [vocabulary, features]");
    }
    const std::size_t vocabulary = weights.shape()[0];
    const std::size_t features = weights.shape()[1];
    for (const std::size_t token : token_ids) {
        if (token >= vocabulary) {
            throw std::out_of_range("embedding token is outside the vocabulary");
        }
    }
    if (token_ids.size() > std::numeric_limits<std::size_t>::max() / features) {
        throw std::overflow_error("embedding output is too large");
    }
    std::vector<float> output_data(token_ids.size() * features, 0.0F);
    parallel::Config parallel_config;
    parallel_config.minimum_parallel_work = 32U;
    parallel::parallel_for(0U, token_ids.size(), [&](std::size_t token_index) {
        for (std::size_t feature = 0U; feature < features; ++feature) {
            output_data[token_index * features + feature] =
                weights.values()[token_ids[token_index] * features + feature];
        }
    }, parallel_config);

    Tensor output(Shape{token_ids.size(), features}, std::move(output_data),
                  should_track(weights), false);
    const auto weights_impl = weights.internal();
    const std::weak_ptr<detail::TensorImpl> output_impl = output.internal();
    attach_node(output, {weights_impl},
                [weights_impl, output_impl, token_ids, features]() {
                    const auto result = output_impl.lock();
                    if (result == nullptr || !weights_impl->requires_grad) {
                        return;
                    }
                    for (std::size_t token_index = 0U; token_index < token_ids.size(); ++token_index) {
                        for (std::size_t feature = 0U; feature < features; ++feature) {
                            weights_impl->grad[token_ids[token_index] * features + feature] +=
                                result->grad[token_index * features + feature];
                        }
                    }
                });
    return output;
}

Tensor rms_norm(const Tensor& value, const Tensor& weight, float epsilon) {
    profile::Scope profile_scope(profile::Event::rms_norm_forward);
    require_defined(value, "rms_norm");
    require_defined(weight, "rms_norm");
    if (value.ndim() == 0U || value.shape().back() == 0U || weight.ndim() != 1U ||
        weight.shape()[0] == 0U || value.shape().back() != weight.shape()[0]) {
        throw std::invalid_argument(
            "rms_norm requires a non-empty final input dimension matching [features] weight");
    }
    if (!(epsilon > 0.0F) || !std::isfinite(epsilon)) {
        throw std::invalid_argument("rms_norm epsilon must be positive");
    }

    const std::size_t features = value.shape().back();
    const std::size_t rows = value.numel() / features;
    std::vector<float> output_data(value.numel(), 0.0F);
    bool used_cuda = false;
    if (tensor_backend() == TensorBackend::cuda) {
        if (gpu::CudaComputeBackend* backend =
                selected_cuda_backend.load(std::memory_order_acquire);
            backend != nullptr) {
            used_cuda = backend->rms_norm(value.values().data(), weight.values().data(), rows,
                                          features, epsilon, output_data.data());
        }
    }
    if (!used_cuda) {
        parallel::Config parallel_config;
        parallel_config.minimum_parallel_work = 64U;
        parallel::parallel_for(0U, rows, [&](std::size_t row) {
            const float* input_row = value.values().data() + row * features;
            const float mean_square = dot_product(input_row, input_row, features);
            const float inverse_rms = 1.0F /
                                      std::sqrt(mean_square / static_cast<float>(features) + epsilon);
            for (std::size_t feature = 0U; feature < features; ++feature) {
                output_data[row * features + feature] = value.values()[row * features + feature] *
                                                         inverse_rms * weight.values()[feature];
            }
        }, parallel_config);
    }

    Tensor output(value.shape(), std::move(output_data), should_track(value, weight), false);
    const auto value_impl = value.internal();
    const auto weight_impl = weight.internal();
    const std::weak_ptr<detail::TensorImpl> output_impl = output.internal();
    attach_node(output, {value_impl, weight_impl},
                [value_impl, weight_impl, output_impl, features, epsilon]() {
                    profile::Scope backward_profile(profile::Event::rms_norm_backward);
                    const auto result = output_impl.lock();
                    if (result == nullptr) {
                        return;
                    }
                    const std::size_t gradient_rows = value_impl->data.size() / features;
                    for (std::size_t row = 0U; row < gradient_rows; ++row) {
                        const float* input_row = value_impl->data.data() + row * features;
                        const float mean_square = dot_product(input_row, input_row, features);
                        const float inverse_rms = 1.0F /
                                                  std::sqrt(mean_square / static_cast<float>(features) + epsilon);
                        float correction = 0.0F;
                        for (std::size_t feature = 0U; feature < features; ++feature) {
                            const float output_gradient = result->grad[row * features + feature];
                            if (weight_impl->requires_grad) {
                                weight_impl->grad[feature] += output_gradient *
                                                               value_impl->data[row * features + feature] *
                                                               inverse_rms;
                            }
                            correction += output_gradient * weight_impl->data[feature] *
                                          value_impl->data[row * features + feature];
                        }
                        const float correction_scale = inverse_rms * inverse_rms * inverse_rms /
                                                      static_cast<float>(features);
                        for (std::size_t feature = 0U; feature < features; ++feature) {
                            if (value_impl->requires_grad) {
                                const float direct = result->grad[row * features + feature] *
                                                      weight_impl->data[feature] * inverse_rms;
                                value_impl->grad[row * features + feature] +=
                                    direct - value_impl->data[row * features + feature] *
                                            correction_scale * correction;
                            }
                        }
                    }
                });
    return output;
}

RopeTable::RopeTable(const std::size_t maximum_positions,
                     const std::size_t rotary_dimension,
                     const float theta)
    : maximum_positions_(maximum_positions),
      rotary_dimension_(rotary_dimension),
      theta_(theta),
      cosines_(),
      sines_() {
    if (maximum_positions_ == 0U || rotary_dimension_ == 0U ||
        rotary_dimension_ % 2U != 0U || !(theta_ > 1.0F) || !std::isfinite(theta_)) {
        throw std::invalid_argument("RoPE table dimensions and theta must be valid");
    }
    const std::size_t pair_count = rotary_dimension_ / 2U;
    const std::size_t table_size = agentari::checked_mul_size(
        maximum_positions_, pair_count, "RoPE table is too large");
    cosines_.resize(table_size);
    sines_.resize(table_size);
    std::vector<float> inverse_frequencies(pair_count, 0.0F);
    for (std::size_t pair = 0U; pair < pair_count; ++pair) {
        const float exponent = static_cast<float>(pair * 2U) /
                               static_cast<float>(rotary_dimension_);
        inverse_frequencies[pair] = 1.0F / std::pow(theta_, exponent);
    }
    for (std::size_t position = 0U; position < maximum_positions_; ++position) {
        for (std::size_t pair = 0U; pair < pair_count; ++pair) {
            const std::size_t index = position * pair_count + pair;
            const float angle = static_cast<float>(position) * inverse_frequencies[pair];
            cosines_[index] = std::cos(angle);
            sines_[index] = std::sin(angle);
        }
    }
}

std::size_t RopeTable::maximum_positions() const noexcept { return maximum_positions_; }
std::size_t RopeTable::rotary_dimension() const noexcept { return rotary_dimension_; }
float RopeTable::theta() const noexcept { return theta_; }
const float* RopeTable::cosine_data() const noexcept { return cosines_.data(); }
const float* RopeTable::sine_data() const noexcept { return sines_.data(); }

float RopeTable::cosine(const std::size_t position, const std::size_t pair) const {
    if (position >= maximum_positions_ || pair >= rotary_dimension_ / 2U) {
        throw std::out_of_range("RoPE cosine index is outside the table");
    }
    return cosines_[position * (rotary_dimension_ / 2U) + pair];
}

float RopeTable::sine(const std::size_t position, const std::size_t pair) const {
    if (position >= maximum_positions_ || pair >= rotary_dimension_ / 2U) {
        throw std::out_of_range("RoPE sine index is outside the table");
    }
    return sines_[position * (rotary_dimension_ / 2U) + pair];
}

std::shared_ptr<const RopeTable> shared_rope_table(const std::size_t maximum_positions,
                                                  const std::size_t rotary_dimension,
                                                  const float theta) {
    static std::mutex cache_mutex;
    static std::unordered_map<std::string, std::weak_ptr<const RopeTable>> cache;
    const std::string key = std::to_string(maximum_positions) + ':' +
                            std::to_string(rotary_dimension) + ':' +
                            std::to_string(std::bit_cast<std::uint32_t>(theta));
    std::scoped_lock lock(cache_mutex);
    if (const auto found = cache.find(key); found != cache.end()) {
        if (auto existing = found->second.lock()) {
            return existing;
        }
    }
    auto created = std::make_shared<const RopeTable>(
        maximum_positions, rotary_dimension, theta);
    cache[key] = created;
    return created;
}

Tensor apply_rope(const Tensor& value,
                  std::shared_ptr<const RopeTable> table,
                  const std::size_t position_offset) {
    profile::Scope profile_scope(profile::Event::rope_forward);
    require_defined(value, "apply_rope");
    if (value.ndim() != 4U || value.shape()[0] == 0U || value.shape()[1] == 0U ||
        value.shape()[2] == 0U || value.shape()[3] == 0U || table == nullptr ||
        table->rotary_dimension() > value.shape()[3]) {
        throw std::invalid_argument("apply_rope requires rank-4 input and a compatible table");
    }

    const std::size_t batch = value.shape()[0];
    const std::size_t heads = value.shape()[1];
    const std::size_t sequence = value.shape()[2];
    const std::size_t features = value.shape()[3];
    const std::size_t rotary_dimension = table->rotary_dimension();
    if (position_offset > std::numeric_limits<std::size_t>::max() - sequence ||
        position_offset + sequence > table->maximum_positions()) {
        throw std::invalid_argument("rotary position or theta is invalid");
    }
    const std::size_t pair_count = rotary_dimension / 2U;
    const float* cosine_table = table->cosine_data();
    const float* sine_table = table->sine_data();
    std::vector<float> output_data = value.values();
    bool used_cuda = false;
    if (tensor_backend() == TensorBackend::cuda) {
        if (gpu::CudaComputeBackend* backend =
                selected_cuda_backend.load(std::memory_order_acquire);
            backend != nullptr) {
            used_cuda = backend->rope(value.values().data(), cosine_table, sine_table, batch, heads,
                                      sequence, features, rotary_dimension, position_offset,
                                      output_data.data());
        }
    }
    if (!used_cuda) {
        parallel::Config parallel_config;
        parallel_config.minimum_parallel_work = 32U;
        parallel::parallel_for(0U, batch * heads * sequence, [&](std::size_t flat_index) {
            const std::size_t position = flat_index % sequence;
            const std::size_t head = (flat_index / sequence) % heads;
            const std::size_t batch_index = flat_index / (heads * sequence);
            const std::size_t absolute_position = position_offset + position;
            for (std::size_t dimension = 0U; dimension < rotary_dimension; dimension += 2U) {
                const std::size_t pair = dimension / 2U;
                const std::size_t table_index = absolute_position * pair_count + pair;
                const float cosine = cosine_table[table_index];
                const float sine = sine_table[table_index];
                const std::size_t base =
                    ((batch_index * heads + head) * sequence + position) * features;
                const float first = value.values()[base + dimension];
                const float second = value.values()[base + dimension + 1U];
                output_data[base + dimension] = first * cosine - second * sine;
                output_data[base + dimension + 1U] = first * sine + second * cosine;
            }
        }, parallel_config);
    }

    Tensor output(value.shape(), std::move(output_data), should_track(value), false);
    const auto value_impl = value.internal();
    const std::weak_ptr<detail::TensorImpl> output_impl = output.internal();
    attach_node(output, {value_impl},
                [value_impl, output_impl, table = std::move(table),
                 rotary_dimension, position_offset, pair_count]() {
        profile::Scope backward_profile(profile::Event::rope_backward);
        const auto result = output_impl.lock();
        if (result == nullptr || !value_impl->requires_grad) {
            return;
        }
        const std::size_t gradient_batch = value_impl->shape[0];
        const std::size_t gradient_heads = value_impl->shape[1];
        const std::size_t gradient_sequence = value_impl->shape[2];
        const std::size_t gradient_features = value_impl->shape[3];
        const float* gradient_cosines = table->cosine_data();
        const float* gradient_sines = table->sine_data();
        parallel::Config rope_gradient_config;
        rope_gradient_config.minimum_parallel_work = 32U;
        parallel::parallel_for(0U, gradient_batch * gradient_heads * gradient_sequence,
                               [&](std::size_t flat_index) {
            const std::size_t position = flat_index % gradient_sequence;
            const std::size_t head = (flat_index / gradient_sequence) % gradient_heads;
            const std::size_t batch_index = flat_index / (gradient_heads * gradient_sequence);
            const std::size_t absolute_position = position_offset + position;
            const std::size_t base =
                ((batch_index * gradient_heads + head) * gradient_sequence + position) * gradient_features;
            for (std::size_t dimension = 0U; dimension < rotary_dimension; dimension += 2U) {
                const std::size_t pair = dimension / 2U;
                const std::size_t table_index = absolute_position * pair_count + pair;
                const float cosine = gradient_cosines[table_index];
                const float sine = gradient_sines[table_index];
                const float gradient_first = result->grad[base + dimension];
                const float gradient_second = result->grad[base + dimension + 1U];
                value_impl->grad[base + dimension] += gradient_first * cosine +
                                                     gradient_second * sine;
                value_impl->grad[base + dimension + 1U] += -gradient_first * sine +
                                                           gradient_second * cosine;
            }
            for (std::size_t dimension = rotary_dimension; dimension < gradient_features; ++dimension) {
                value_impl->grad[base + dimension] += result->grad[base + dimension];
            }
        }, rope_gradient_config);
    });
    return output;
}

Tensor apply_rope(const Tensor& value,
                  const std::size_t rotary_dimension,
                  const float theta,
                  const std::size_t position_offset) {
    require_defined(value, "apply_rope");
    if (value.ndim() != 4U || value.shape()[2] == 0U ||
        position_offset > std::numeric_limits<std::size_t>::max() - value.shape()[2]) {
        throw std::invalid_argument("apply_rope requires valid rank-4 positions");
    }
    return apply_rope(value,
                      shared_rope_table(position_offset + value.shape()[2],
                                        rotary_dimension, theta),
                      position_offset);
}

Tensor scaled_dot_product_attention(const Tensor& query,
                                    const Tensor& key,
                                    const Tensor& value,
                                    bool causal,
                                    std::size_t query_position_offset,
                                    std::size_t active_key_length) {
    profile::Scope profile_scope(profile::Event::attention_forward);
    require_defined(query, "scaled_dot_product_attention");
    require_defined(key, "scaled_dot_product_attention");
    require_defined(value, "scaled_dot_product_attention");
    if (query.ndim() != 4U || key.ndim() != 4U || value.ndim() != 4U ||
        query.shape()[0] != key.shape()[0] || key.shape()[0] != value.shape()[0] ||
        query.shape()[0] == 0U || query.shape()[1] == 0U || key.shape()[1] == 0U ||
        query.shape()[2] == 0U || key.shape()[2] == 0U || query.shape()[3] == 0U ||
        value.shape()[3] == 0U ||
        query.shape()[1] % key.shape()[1] != 0U || query.shape()[3] != key.shape()[3] ||
        key.shape()[2] != value.shape()[2]) {
        throw std::invalid_argument("attention received incompatible [batch, heads, sequence, features] tensors");
    }

    const std::size_t batch = query.shape()[0];
    const std::size_t query_heads = query.shape()[1];
    const std::size_t key_value_heads = key.shape()[1];
    const std::size_t query_length = query.shape()[2];
    const std::size_t key_storage_length = key.shape()[2];
    const std::size_t key_length = active_key_length == 0U
                                       ? key_storage_length
                                       : active_key_length;
    if (key_length == 0U || key_length > key_storage_length) {
        throw std::invalid_argument("attention active key length is outside storage");
    }
    const std::size_t head_dimension = query.shape()[3];
    const std::size_t value_dimension = value.shape()[3];
    const float scale = 1.0F / std::sqrt(static_cast<float>(head_dimension));
    if (!std::isfinite(scale) || query_position_offset >
                                      std::numeric_limits<std::size_t>::max() - (query_length - 1U)) {
        throw std::invalid_argument("attention dimensions or query position are invalid");
    }
    const auto checked_product = [](const std::size_t left,
                                    const std::size_t right,
                                    const char* message) {
        if (left != 0U && right > std::numeric_limits<std::size_t>::max() / left) {
            throw std::overflow_error(message);
        }
        return left * right;
    };
    const std::size_t output_count = checked_product(
        checked_product(checked_product(batch, query_heads,
                                        "attention output shape is too large"),
                        query_length, "attention output shape is too large"),
        value_dimension, "attention output shape is too large");
    std::vector<float> output_data(output_count, 0.0F);
    const bool track_attention = should_track(query, key) || should_track(value);
    const std::size_t query_row_count = checked_product(
        checked_product(batch, query_heads, "attention row count is too large"),
        query_length, "attention row count is too large");
    auto softmax_maximum = track_attention
                               ? std::make_shared<std::vector<float>>(
                                     query_row_count, -std::numeric_limits<float>::infinity())
                               : std::shared_ptr<std::vector<float>>{};
    auto softmax_inverse_denominator = track_attention
                                           ? std::make_shared<std::vector<float>>(
                                                 query_row_count, 0.0F)
                                           : std::shared_ptr<std::vector<float>>{};

    // The custom CUDA attention kernel is inference-only for now. Training
    // keeps the CPU path because it retains exact online-softmax statistics
    // for the existing autograd backward implementation.
    bool used_cuda = false;
    if (!track_attention && tensor_backend() == TensorBackend::cuda) {
        if (gpu::CudaComputeBackend* backend =
                selected_cuda_backend.load(std::memory_order_acquire);
            backend != nullptr) {
            used_cuda = backend->attention_forward(
                query.values().data(), key.values().data(), value.values().data(), batch,
                query_heads, key_value_heads, query_length, key_storage_length, key_length,
                head_dimension, value_dimension, causal, query_position_offset,
                output_data.data());
        }
    }
    if (!used_cuda) {
        parallel::Config parallel_config;
        parallel_config.minimum_parallel_work = 16U;
        parallel::parallel_for(0U, batch * query_heads * query_length,
                               [&](std::size_t flat_index) {
        const std::size_t query_index = flat_index % query_length;
        const std::size_t head = (flat_index / query_length) % query_heads;
        const std::size_t batch_index = flat_index / (query_heads * query_length);
        const std::size_t queries_per_key_value_head = query_heads / key_value_heads;
        const std::size_t key_value_head = head / queries_per_key_value_head;
        const std::size_t last_key = causal
                                         ? std::min(key_length,
                                                    query_position_offset + query_index + 1U)
                                         : key_length;
        if (last_key == 0U) {
            return;
        }
        const std::size_t query_offset =
            ((batch_index * query_heads + head) * query_length + query_index) *
            head_dimension;
        const std::size_t output_offset =
            ((batch_index * query_heads + head) * query_length + query_index) *
            value_dimension;

        // Exact online softmax: maintain a rescaled numerator and denominator
        // for one query row. This avoids retaining O(sequence^2) attention
        // probabilities while producing the same causal attention result.
        float running_maximum = -std::numeric_limits<float>::infinity();
        float denominator = 0.0F;
        for (std::size_t key_index = 0U; key_index < last_key; ++key_index) {
            const std::size_t key_offset =
                ((batch_index * key_value_heads + key_value_head) * key_storage_length + key_index) *
                head_dimension;
            const float score = dot_product(query.values().data() + query_offset,
                                            key.values().data() + key_offset,
                                            head_dimension) * scale;
            const float next_maximum = std::max(running_maximum, score);
            const float previous_scale = std::isfinite(running_maximum)
                                             ? std::exp(running_maximum - next_maximum)
                                             : 0.0F;
            const float current_weight = std::exp(score - next_maximum);
            denominator = denominator * previous_scale + current_weight;
            const std::size_t value_offset =
                ((batch_index * key_value_heads + key_value_head) * key_storage_length + key_index) *
                value_dimension;
            float* output_row = output_data.data() + output_offset;
            scale_in_place(output_row, previous_scale, value_dimension);
            scaled_add(output_row, value.values().data() + value_offset,
                       current_weight, value_dimension);
            running_maximum = next_maximum;
        }
        if (!(denominator > 0.0F) || !std::isfinite(denominator)) {
            throw std::runtime_error("attention softmax denominator is invalid");
        }
        scale_in_place(output_data.data() + output_offset, 1.0F / denominator,
                       value_dimension);
        if (track_attention) {
            (*softmax_maximum)[flat_index] = running_maximum;
            (*softmax_inverse_denominator)[flat_index] = 1.0F / denominator;
        }
                               }, parallel_config);
    }

    Tensor output(Shape{batch, query_heads, query_length, value_dimension},
                  std::move(output_data), track_attention, false);
    const auto query_impl = query.internal();
    const auto key_impl = key.internal();
    const auto value_impl = value.internal();
    const std::weak_ptr<detail::TensorImpl> output_impl = output.internal();
    attach_node(output, {query_impl, key_impl, value_impl},
                [query_impl, key_impl, value_impl, output_impl,
                 softmax_maximum, softmax_inverse_denominator, causal,
                 query_position_offset, batch, query_heads, key_value_heads,
                 query_length, key_length, key_storage_length, head_dimension,
                 value_dimension, scale]() {
                    profile::Scope backward_profile(profile::Event::attention_backward);
                    const auto result = output_impl.lock();
                    if (result == nullptr) {
                        return;
                    }
                    for (std::size_t batch_index = 0U; batch_index < batch; ++batch_index) {
                        for (std::size_t head = 0U; head < query_heads; ++head) {
                            const std::size_t queries_per_key_value_head = query_heads / key_value_heads;
                            const std::size_t key_value_head = head / queries_per_key_value_head;
                            for (std::size_t query_index = 0U; query_index < query_length; ++query_index) {
                                const std::size_t last_key = causal
                                                                  ? std::min(key_length,
                                                                             query_position_offset + query_index + 1U)
                                                                  : key_length;
                                const std::size_t query_offset =
                                    ((batch_index * query_heads + head) * query_length + query_index) *
                                    head_dimension;
                                const std::size_t output_offset =
                                    ((batch_index * query_heads + head) * query_length + query_index) *
                                    value_dimension;
                                const std::size_t row_index =
                                    (batch_index * query_heads + head) * query_length + query_index;
                                const float maximum = (*softmax_maximum)[row_index];
                                const float inverse_denominator =
                                    (*softmax_inverse_denominator)[row_index];
                                const float weighted_gradient = dot_product(
                                    result->grad.data() + output_offset,
                                    result->data.data() + output_offset,
                                    value_dimension);
                                for (std::size_t key_index = 0U; key_index < last_key; ++key_index) {
                                    const std::size_t value_offset =
                                        ((batch_index * key_value_heads + key_value_head) *
                                             key_storage_length + key_index) * value_dimension;
                                    const std::size_t key_offset =
                                        ((batch_index * key_value_heads + key_value_head) *
                                             key_storage_length + key_index) * head_dimension;
                                    const float score = dot_product(
                                        query_impl->data.data() + query_offset,
                                        key_impl->data.data() + key_offset,
                                        head_dimension) * scale;
                                    const float probability =
                                        std::exp(score - maximum) * inverse_denominator;
                                    const float probability_gradient = dot_product(
                                        result->grad.data() + output_offset,
                                        value_impl->data.data() + value_offset,
                                        value_dimension);
                                    if (value_impl->requires_grad) {
                                        scaled_add(value_impl->grad.data() + value_offset,
                                                   result->grad.data() + output_offset,
                                                   probability, value_dimension);
                                    }
                                    const float score_gradient = probability *
                                                                 (probability_gradient - weighted_gradient);
                                    if (query_impl->requires_grad) {
                                        scaled_add(query_impl->grad.data() + query_offset,
                                                   key_impl->data.data() + key_offset,
                                                   score_gradient * scale, head_dimension);
                                    }
                                    if (key_impl->requires_grad) {
                                        scaled_add(key_impl->grad.data() + key_offset,
                                                   query_impl->data.data() + query_offset,
                                                   score_gradient * scale, head_dimension);
                                    }
                                }
                            }
                        }
                    }
                });
    return output;
}

Tensor concatenate_sequence(const Tensor& prefix, const Tensor& suffix) {
    require_defined(suffix, "concatenate_sequence");
    if (!prefix.defined()) {
        return suffix.detach();
    }
    if (prefix.ndim() != 4U || suffix.ndim() != 4U ||
        prefix.shape()[0] != suffix.shape()[0] || prefix.shape()[1] != suffix.shape()[1] ||
        prefix.shape()[3] != suffix.shape()[3]) {
        throw std::invalid_argument("sequence concatenation requires compatible rank-4 tensors");
    }
    const std::size_t batch = prefix.shape()[0];
    const std::size_t heads = prefix.shape()[1];
    const std::size_t prefix_length = prefix.shape()[2];
    const std::size_t suffix_length = suffix.shape()[2];
    const std::size_t features = prefix.shape()[3];
    if (batch == 0U || heads == 0U || features == 0U ||
        (prefix_length == 0U && suffix_length == 0U) ||
        prefix_length > std::numeric_limits<std::size_t>::max() - suffix_length) {
        throw std::invalid_argument("sequence concatenation dimensions are invalid");
    }
    const std::size_t sequence = prefix_length + suffix_length;
    const auto checked_product = [](const std::size_t left, const std::size_t right) {
        if (left != 0U && right > std::numeric_limits<std::size_t>::max() / left) {
            throw std::overflow_error("sequence concatenation is too large");
        }
        return left * right;
    };
    const std::size_t output_count = checked_product(
        checked_product(checked_product(batch, heads), sequence), features);
    const std::size_t work_items = checked_product(checked_product(batch, heads), sequence);
    std::vector<float> output_data(output_count, 0.0F);
    parallel::Config parallel_config;
    parallel_config.minimum_parallel_work = 32U;
    parallel::parallel_for(0U, work_items,
                           [&](std::size_t flat_index) {
                const std::size_t position = flat_index % sequence;
                const std::size_t head = (flat_index / sequence) % heads;
                const std::size_t batch_index = flat_index /
                                                 (heads * sequence);
                const bool from_prefix = position < prefix_length;
                const std::size_t source_position = from_prefix ? position : position - prefix_length;
                const std::size_t source_length = from_prefix ? prefix_length : suffix_length;
                const std::size_t source_offset =
                    ((batch_index * heads + head) * source_length + source_position) * features;
                const std::size_t output_offset =
                    ((batch_index * heads + head) * sequence + position) * features;
                for (std::size_t feature = 0U; feature < features; ++feature) {
                    output_data[output_offset + feature] =
                        (from_prefix ? prefix.values() : suffix.values())[source_offset + feature];
                }
                           }, parallel_config);
    return Tensor(Shape{batch, heads, sequence, features},
                  std::move(output_data), false);
}

Tensor split_attention_heads(const Tensor& value, std::size_t head_count) {
    require_defined(value, "split_attention_heads");
    if (value.ndim() != 2U || value.shape()[0] == 0U || value.shape()[1] == 0U ||
        head_count == 0U || value.shape()[1] % head_count != 0U) {
        throw std::invalid_argument(
            "split_attention_heads requires [sequence, heads * features] input");
    }
    const std::size_t sequence = value.shape()[0];
    const std::size_t features = value.shape()[1] / head_count;
    std::vector<float> output_data(value.numel(), 0.0F);
    parallel::Config parallel_config;
    parallel_config.minimum_parallel_work = 32U;
    parallel::parallel_for(0U, sequence, [&](std::size_t position) {
        for (std::size_t head = 0U; head < head_count; ++head) {
            for (std::size_t feature = 0U; feature < features; ++feature) {
                output_data[(head * sequence + position) * features + feature] =
                    value.values()[position * value.shape()[1] + head * features + feature];
            }
        }
    }, parallel_config);
    Tensor output(Shape{1U, head_count, sequence, features}, std::move(output_data),
                  should_track(value), false);
    const auto value_impl = value.internal();
    const std::weak_ptr<detail::TensorImpl> output_impl = output.internal();
    attach_node(output, {value_impl}, [value_impl, output_impl, sequence, head_count, features]() {
        const auto result = output_impl.lock();
        if (result == nullptr || !value_impl->requires_grad) {
            return;
        }
        const std::size_t projection_width = head_count * features;
        parallel::Config gradient_config;
        gradient_config.minimum_parallel_work = 32U;
        parallel::parallel_for(0U, sequence, [&](std::size_t position) {
            for (std::size_t head = 0U; head < head_count; ++head) {
                for (std::size_t feature = 0U; feature < features; ++feature) {
                    value_impl->grad[position * projection_width + head * features + feature] +=
                        result->grad[(head * sequence + position) * features + feature];
                }
            }
        }, gradient_config);
    });
    return output;
}

Tensor merge_attention_heads(const Tensor& value) {
    require_defined(value, "merge_attention_heads");
    if (value.ndim() != 4U || value.shape()[0] != 1U || value.shape()[1] == 0U ||
        value.shape()[2] == 0U || value.shape()[3] == 0U) {
        throw std::invalid_argument(
            "merge_attention_heads requires [1, heads, sequence, features] input");
    }
    const std::size_t heads = value.shape()[1];
    const std::size_t sequence = value.shape()[2];
    const std::size_t features = value.shape()[3];
    std::vector<float> output_data(value.numel(), 0.0F);
    parallel::Config parallel_config;
    parallel_config.minimum_parallel_work = 32U;
    parallel::parallel_for(0U, sequence, [&](std::size_t position) {
        for (std::size_t head = 0U; head < heads; ++head) {
            for (std::size_t feature = 0U; feature < features; ++feature) {
                output_data[position * heads * features + head * features + feature] =
                    value.values()[(head * sequence + position) * features + feature];
            }
        }
    }, parallel_config);
    Tensor output(Shape{sequence, heads * features}, std::move(output_data),
                  should_track(value), false);
    const auto value_impl = value.internal();
    const std::weak_ptr<detail::TensorImpl> output_impl = output.internal();
    attach_node(output, {value_impl}, [value_impl, output_impl, heads, sequence, features]() {
        const auto result = output_impl.lock();
        if (result == nullptr || !value_impl->requires_grad) {
            return;
        }
        parallel::Config gradient_config;
        gradient_config.minimum_parallel_work = 32U;
        parallel::parallel_for(0U, sequence, [&](std::size_t position) {
            for (std::size_t head = 0U; head < heads; ++head) {
                for (std::size_t feature = 0U; feature < features; ++feature) {
                    value_impl->grad[(head * sequence + position) * features + feature] +=
                        result->grad[position * heads * features + head * features + feature];
                }
            }
        }, gradient_config);
    });
    return output;
}

std::size_t argmax_last_row(const Tensor& value) {
    require_defined(value, "argmax_last_row");
    if (value.ndim() != 2U || value.shape()[0] == 0U || value.shape()[1] == 0U) {
        throw std::invalid_argument("argmax_last_row requires a rank-2 tensor with a non-empty final dimension");
    }
    const std::size_t width = value.shape()[1];
    const std::size_t start = (value.shape()[0] - 1U) * width;
    return static_cast<std::size_t>(std::distance(
        value.values().begin() + static_cast<std::ptrdiff_t>(start),
        std::max_element(value.values().begin() + static_cast<std::ptrdiff_t>(start), value.values().end())));
}

float l2_norm(const std::vector<Tensor*>& parameters) {
    std::vector<double> partials(parameters.size(), 0.0);
    parallel::Config parallel_config;
    parallel_config.minimum_parallel_work = 1U;
    parallel::parallel_for(0U, parameters.size(), [&](std::size_t parameter_index) {
        const Tensor* parameter = parameters[parameter_index];
        if (parameter == nullptr || !parameter->requires_grad()) {
            return;
        }
        for (const float gradient : parameter->grad_values()) {
            partials[parameter_index] += static_cast<double>(gradient) *
                                         static_cast<double>(gradient);
        }
    }, parallel_config);
    const double sum_of_squares = std::accumulate(partials.begin(), partials.end(), 0.0);
    return static_cast<float>(std::sqrt(sum_of_squares));
}

void clip_grad_norm(const std::vector<Tensor*>& parameters, float maximum_norm) {
    if (!(maximum_norm > 0.0F) || !std::isfinite(maximum_norm)) {
        throw std::invalid_argument("maximum gradient norm must be positive");
    }
    const float norm = l2_norm(parameters);
    if (!std::isfinite(norm)) {
        throw std::runtime_error("gradient norm is not finite");
    }
    if (norm <= maximum_norm || norm == 0.0F) {
        return;
    }
    const float scale = maximum_norm / norm;
    parallel::Config parallel_config;
    parallel_config.minimum_parallel_work = 1U;
    parallel::parallel_for(0U, parameters.size(), [&](std::size_t parameter_index) {
        Tensor* parameter = parameters[parameter_index];
        if (parameter == nullptr || !parameter->requires_grad()) {
            return;
        }
        for (float& gradient : parameter->internal()->grad) {
            gradient *= scale;
        }
    }, parallel_config);
}

}  // namespace agentari::nn
