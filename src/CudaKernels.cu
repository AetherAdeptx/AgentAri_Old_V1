#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <limits>

namespace {

constexpr int threads_per_block = 256;

bool checked_product(const std::size_t left,
                     const std::size_t right,
                     std::size_t& output) {
    if (left != 0U && right > std::numeric_limits<std::size_t>::max() / left) {
        return false;
    }
    output = left * right;
    return true;
}

bool grid_dimension_fits(const std::size_t count) {
    return count > 0U && count <= static_cast<std::size_t>(std::numeric_limits<unsigned int>::max());
}

__global__ void elementwise_kernel(const int operation,
                                   const float* left,
                                   const float* right,
                                   const std::size_t count,
                                   float* output) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    const float value = left[index];
    switch (operation) {
    case 0: output[index] = value + right[index]; break;
    case 1: output[index] = value - right[index]; break;
    case 2: output[index] = value * right[index]; break;
    case 3: output[index] = fmaxf(value, 0.0F); break;
    case 4: output[index] = value / (1.0F + expf(-value)); break;
    case 5: {
        constexpr float coefficient = 0.044715F;
        constexpr float root_two_over_pi = 0.7978845608F;
        const float inner = root_two_over_pi * (value + coefficient * value * value * value);
        output[index] = 0.5F * value * (1.0F + tanhf(inner));
        break;
    }
    case 6: output[index] = 1.0F / (1.0F + expf(-value)); break;
    default: output[index] = value; break;
    }
}

__global__ void rms_norm_kernel(const float* value,
                                const float* weight,
                                const std::size_t rows,
                                const std::size_t features,
                                const float epsilon,
                                float* output) {
    const std::size_t row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    __shared__ float sums[threads_per_block];
    float local_sum = 0.0F;
    const std::size_t offset = row * features;
    for (std::size_t feature = threadIdx.x; feature < features; feature += blockDim.x) {
        const float element = value[offset + feature];
        local_sum += element * element;
    }
    sums[threadIdx.x] = local_sum;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride /= 2U) {
        if (threadIdx.x < stride) {
            sums[threadIdx.x] += sums[threadIdx.x + stride];
        }
        __syncthreads();
    }
    const float inverse_rms = rsqrtf(sums[0U] / static_cast<float>(features) + epsilon);
    for (std::size_t feature = threadIdx.x; feature < features; feature += blockDim.x) {
        output[offset + feature] = value[offset + feature] * inverse_rms * weight[feature];
    }
}

__global__ void swiglu_kernel(const float* gate,
                              const float* value,
                              const std::size_t count,
                              float* output) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) {
        const float gate_value = gate[index];
        output[index] = gate_value / (1.0F + expf(-gate_value)) * value[index];
    }
}

__global__ void rope_kernel(const float* value,
                            const float* cosine,
                            const float* sine,
                            const std::size_t batch,
                            const std::size_t heads,
                            const std::size_t sequence,
                            const std::size_t features,
                            const std::size_t rotary_dimension,
                            const std::size_t position_offset,
                            float* output) {
    const std::size_t total = batch * heads * sequence * features;
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total) {
        return;
    }
    const std::size_t feature = index % features;
    if (feature >= rotary_dimension) {
        output[index] = value[index];
        return;
    }
    const std::size_t position = (index / features) % sequence;
    const std::size_t pair_count = rotary_dimension / 2U;
    const std::size_t pair = feature / 2U;
    const std::size_t table_index = (position_offset + position) * pair_count + pair;
    const std::size_t pair_base = index - (feature % 2U);
    const float first = value[pair_base];
    const float second = value[pair_base + 1U];
    const float cosine_value = cosine[table_index];
    const float sine_value = sine[table_index];
    output[index] = (feature % 2U == 0U) ? first * cosine_value - second * sine_value
                                          : first * sine_value + second * cosine_value;
}

__global__ void attention_forward_kernel(const float* query,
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
                                         float* output) {
    const std::size_t row = blockIdx.x;
    const std::size_t total_rows = batch * query_heads * query_length;
    if (row >= total_rows) {
        return;
    }
    __shared__ float maximum;
    __shared__ float inverse_denominator;
    const std::size_t query_index = row % query_length;
    const std::size_t head = (row / query_length) % query_heads;
    const std::size_t batch_index = row / (query_heads * query_length);
    const std::size_t queries_per_kv = query_heads / key_value_heads;
    const std::size_t kv_head = head / queries_per_kv;
    const std::size_t causal_limit = query_position_offset + query_index + 1U;
    const std::size_t visible_keys = causal
        ? (key_length < causal_limit ? key_length : causal_limit) : key_length;
    const std::size_t query_offset =
        ((batch_index * query_heads + head) * query_length + query_index) * head_dimension;
    const std::size_t output_offset =
        ((batch_index * query_heads + head) * query_length + query_index) * value_dimension;
    constexpr float negative_infinity = -CUDART_INF_F;
    if (threadIdx.x == 0U) {
        float max_value = negative_infinity;
        const float scale = rsqrtf(static_cast<float>(head_dimension));
        for (std::size_t key_index = 0U; key_index < visible_keys; ++key_index) {
            const std::size_t key_offset =
                ((batch_index * key_value_heads + kv_head) * key_storage_length + key_index) *
                head_dimension;
            float score = 0.0F;
            for (std::size_t dimension = 0U; dimension < head_dimension; ++dimension) {
                score += query[query_offset + dimension] * key[key_offset + dimension];
            }
            max_value = fmaxf(max_value, score * scale);
        }
        float denominator = 0.0F;
        for (std::size_t key_index = 0U; key_index < visible_keys; ++key_index) {
            const std::size_t key_offset =
                ((batch_index * key_value_heads + kv_head) * key_storage_length + key_index) *
                head_dimension;
            float score = 0.0F;
            for (std::size_t dimension = 0U; dimension < head_dimension; ++dimension) {
                score += query[query_offset + dimension] * key[key_offset + dimension];
            }
            denominator += expf(score * scale - max_value);
        }
        maximum = max_value;
        inverse_denominator = 1.0F / denominator;
    }
    __syncthreads();
    const float scale = rsqrtf(static_cast<float>(head_dimension));
    for (std::size_t dimension = threadIdx.x; dimension < value_dimension;
         dimension += blockDim.x) {
        float accumulated = 0.0F;
        for (std::size_t key_index = 0U; key_index < visible_keys; ++key_index) {
            const std::size_t key_offset =
                ((batch_index * key_value_heads + kv_head) * key_storage_length + key_index) *
                head_dimension;
            float score = 0.0F;
            for (std::size_t query_dimension = 0U; query_dimension < head_dimension;
                 ++query_dimension) {
                score += query[query_offset + query_dimension] * key[key_offset + query_dimension];
            }
            const std::size_t value_offset =
                ((batch_index * key_value_heads + kv_head) * key_storage_length + key_index) *
                value_dimension;
            accumulated += expf(score * scale - maximum) * inverse_denominator *
                           value[value_offset + dimension];
        }
        output[output_offset + dimension] = accumulated;
    }
}

bool launch_ok() {
    return cudaPeekAtLastError() == cudaSuccess;
}

}  // namespace

extern "C" bool agentari_cuda_elementwise_device(const int operation,
                                                   const float* left,
                                                   const float* right,
                                                   const std::size_t count,
                                                   float* output,
                                                   void* stream_handle) {
    if (left == nullptr || output == nullptr || count == 0U) {
        return false;
    }
    const std::size_t blocks = (count - 1U) / threads_per_block + 1U;
    if (!grid_dimension_fits(blocks)) {
        return false;
    }
    elementwise_kernel<<<static_cast<unsigned int>(blocks), threads_per_block, 0U,
                         static_cast<cudaStream_t>(stream_handle)>>>(operation, left, right, count,
                                                                      output);
    return launch_ok();
}

extern "C" bool agentari_cuda_swiglu_device(const float* gate,
                                              const float* value,
                                              const std::size_t count,
                                              float* output,
                                              void* stream_handle) {
    if (gate == nullptr || value == nullptr || output == nullptr || count == 0U) {
        return false;
    }
    const std::size_t blocks = (count - 1U) / threads_per_block + 1U;
    if (!grid_dimension_fits(blocks)) {
        return false;
    }
    swiglu_kernel<<<static_cast<unsigned int>(blocks), threads_per_block, 0U,
                  static_cast<cudaStream_t>(stream_handle)>>>(gate, value, count, output);
    return launch_ok();
}

extern "C" bool agentari_cuda_rms_norm_device(const float* value,
                                                const float* weight,
                                                const std::size_t rows,
                                                const std::size_t features,
                                                const float epsilon,
                                                float* output,
                                                void* stream_handle) {
    if (value == nullptr || weight == nullptr || output == nullptr || rows == 0U || features == 0U) {
        return false;
    }
    if (!grid_dimension_fits(rows)) {
        return false;
    }
    rms_norm_kernel<<<static_cast<unsigned int>(rows), threads_per_block, 0U,
                      static_cast<cudaStream_t>(stream_handle)>>>(value, weight, rows, features,
                                                                   epsilon, output);
    return launch_ok();
}

extern "C" bool agentari_cuda_rope_device(const float* value,
                                            const float* cosine,
                                            const float* sine,
                                            const std::size_t batch,
                                            const std::size_t heads,
                                            const std::size_t sequence,
                                            const std::size_t features,
                                            const std::size_t rotary_dimension,
                                            const std::size_t position_offset,
                                            float* output,
                                            void* stream_handle) {
    if (value == nullptr || cosine == nullptr || sine == nullptr || output == nullptr) {
        return false;
    }
    std::size_t total = 0U;
    if (!checked_product(batch, heads, total) || !checked_product(total, sequence, total) ||
        !checked_product(total, features, total)) {
        return false;
    }
    const std::size_t blocks = (total - 1U) / threads_per_block + 1U;
    if (!grid_dimension_fits(blocks)) {
        return false;
    }
    rope_kernel<<<static_cast<unsigned int>(blocks), threads_per_block, 0U,
                  static_cast<cudaStream_t>(stream_handle)>>>(value, cosine, sine, batch, heads,
                                                               sequence, features, rotary_dimension,
                                                               position_offset, output);
    return launch_ok();
}

extern "C" bool agentari_cuda_attention_forward_device(
    const float* query, const float* key, const float* value, const std::size_t batch,
    const std::size_t query_heads, const std::size_t key_value_heads,
    const std::size_t query_length, const std::size_t key_storage_length,
    const std::size_t key_length, const std::size_t head_dimension,
    const std::size_t value_dimension, const bool causal,
    const std::size_t query_position_offset, float* output, void* stream_handle) {
    if (query == nullptr || key == nullptr || value == nullptr || output == nullptr ||
        batch == 0U || query_heads == 0U || key_value_heads == 0U || query_length == 0U) {
        return false;
    }
    if (query_position_offset >
        std::numeric_limits<std::size_t>::max() - query_length) {
        return false;
    }
    std::size_t rows = 0U;
    if (!checked_product(batch, query_heads, rows) ||
        !checked_product(rows, query_length, rows) || !grid_dimension_fits(rows)) {
        return false;
    }
    attention_forward_kernel<<<static_cast<unsigned int>(rows), threads_per_block, 0U,
                               static_cast<cudaStream_t>(stream_handle)>>>(
        query, key, value, batch, query_heads, key_value_heads, query_length,
        key_storage_length, key_length, head_dimension, value_dimension, causal,
        query_position_offset, output);
    return launch_ok();
}
