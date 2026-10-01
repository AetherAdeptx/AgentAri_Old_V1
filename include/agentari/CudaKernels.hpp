#pragma once

#include <cstddef>

// C ABI bridge compiled by nvcc only when a CUDA compiler is present. Pointers
// are CUDA device pointers and stream_handle is a cudaStream_t represented as
// void* so the portable C++ build never needs CUDA headers.
extern "C" {

bool agentari_cuda_elementwise_device(int operation,
                                      const float* left,
                                      const float* right,
                                      std::size_t count,
                                      float* output,
                                      void* stream_handle);

bool agentari_cuda_swiglu_device(const float* gate,
                                 const float* value,
                                 std::size_t count,
                                 float* output,
                                 void* stream_handle);

bool agentari_cuda_rms_norm_device(const float* value,
                                   const float* weight,
                                   std::size_t rows,
                                   std::size_t features,
                                   float epsilon,
                                   float* output,
                                   void* stream_handle);

bool agentari_cuda_rope_device(const float* value,
                               const float* cosine,
                               const float* sine,
                               std::size_t batch,
                               std::size_t heads,
                               std::size_t sequence,
                               std::size_t features,
                               std::size_t rotary_dimension,
                               std::size_t position_offset,
                               float* output,
                               void* stream_handle);

bool agentari_cuda_attention_forward_device(const float* query,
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
                                            float* output,
                                            void* stream_handle);
}
