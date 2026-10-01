# Policy-based tensor kernels

AgentAri now has a small compile-time kernel layer in
`include/agentari/Kernel.hpp`.

`kernel::Matrix<Scalar, Backend, Layout>` owns a runtime-sized matrix while
its scalar type, backend policy, and storage layout are selected at compile
time. `RowMajor` and `ColumnMajor` are currently supported by the CPU policy.
`MatrixView` lets kernels operate on external buffers without copying them.

The existing autograd `nn::Tensor` remains the compatibility API for the
Transformer. Its matrix multiplication is routed through the generic CPU
kernel policy and supplies the existing runtime AVX2/FMA dot-product
specialization. This keeps current model code stable while allowing new
backends to specialize `BackendOperations<Backend, Scalar>`.

CMake exposes the implementation boundaries as:

- `agentari-kernels-cpu`: header-only policy and view layer.
- `agentari-kernels-vulkan`: the optional Vulkan runtime backend.
- `agentari-kernels-cuda`: the optional CUDA/cuBLAS FP32 GEMM backend.
- `agentari-kernels-opencl`: optional vendor-neutral OpenCL 1.2 matmul and
  elementwise fallback.
- `agentari-nn`: autograd, Transformer, tokenizer, and model code linked to
  the selected backend targets.

Dimensions and model configuration remain runtime values. Only choices that
benefit from specialization—scalar type, layout, and backend—are template
parameters. This avoids producing a separate binary for every vocabulary or
context size.

CUDA has an nvcc-only kernel tier. When the CUDA runtime and compiler are both
available, its C ABI bridge adds elementwise, RMSNorm, SwiGLU, RoPE, and
inference-attention kernels without exposing CUDA headers to the portable
Tensor API. CUDA parameter buffers may remain in a bounded LRU cache;
`notify_tensor_data_modified()` invalidates a cached host buffer after an
in-place optimizer or checkpoint mutation. OpenCL deliberately stays simpler:
every request is self-contained and returns `false` to select CPU if the
runtime cannot execute it.
