#include "agentari/OpenClBackend.hpp"
#include "agentari/VulkanBackend.hpp"

#include <array>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#if defined(AGENTARI_HAS_OPENCL) && AGENTARI_HAS_OPENCL
#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 120
#endif
#include <CL/cl.h>
#endif

namespace agentari::gpu {

struct OpenClComputeBackend::Impl {
    bool available{false};
    std::string device_name{};
    std::string error{"OpenCL support was not found at configure time"};
    std::size_t global_memory_bytes{0U};
    mutable std::mutex mutex{};

#if defined(AGENTARI_HAS_OPENCL) && AGENTARI_HAS_OPENCL
    cl_context context{nullptr};
    cl_command_queue queue{nullptr};
    cl_program program{nullptr};
    cl_kernel matmul_kernel{nullptr};
    cl_kernel elementwise_kernel{nullptr};

    ~Impl() {
        if (matmul_kernel != nullptr) {
            (void)clReleaseKernel(matmul_kernel);
        }
        if (elementwise_kernel != nullptr) {
            (void)clReleaseKernel(elementwise_kernel);
        }
        if (program != nullptr) {
            (void)clReleaseProgram(program);
        }
        if (queue != nullptr) {
            (void)clReleaseCommandQueue(queue);
        }
        if (context != nullptr) {
            (void)clReleaseContext(context);
        }
    }
#else
    ~Impl() = default;
#endif
};

#if defined(AGENTARI_HAS_OPENCL) && AGENTARI_HAS_OPENCL
namespace {

constexpr const char* kernel_source = R"CLC(
__kernel void agentari_matmul(__global const float* left,
                              __global const float* right,
                              const ulong rows,
                              const ulong inner,
                              const ulong columns,
                              __global float* output) {
    const ulong row = get_global_id(0);
    const ulong column = get_global_id(1);
    if (row >= rows || column >= columns) return;
    float sum = 0.0f;
    for (ulong index = 0; index < inner; ++index) {
        sum += left[row * inner + index] * right[index * columns + column];
    }
    output[row * columns + column] = sum;
}
__kernel void agentari_elementwise(const int operation,
                                   __global const float* left,
                                   __global const float* right,
                                   const ulong count,
                                   __global float* output) {
    const ulong index = get_global_id(0);
    if (index >= count) return;
    const float value = left[index];
    switch (operation) {
    case 0: output[index] = value + right[index]; break;
    case 1: output[index] = value - right[index]; break;
    case 2: output[index] = value * right[index]; break;
    case 3: output[index] = fmax(value, 0.0f); break;
    case 4: output[index] = value / (1.0f + exp(-value)); break;
    case 5: {
        const float inner = 0.7978845608f * (value + 0.044715f * value * value * value);
        output[index] = 0.5f * value * (1.0f + tanh(inner));
        break;
    }
    case 6: output[index] = 1.0f / (1.0f + exp(-value)); break;
    default: output[index] = value; break;
    }
}
)CLC";

bool checked_product(const std::size_t left, const std::size_t right,
                     std::size_t& result) noexcept {
    if (left != 0U && right > std::numeric_limits<std::size_t>::max() / left) {
        return false;
    }
    result = left * right;
    return true;
}

bool checked_bytes(const std::size_t elements, std::size_t& bytes) noexcept {
    return checked_product(elements, sizeof(float), bytes);
}

bool set_argument(cl_kernel kernel, const cl_uint index, const std::size_t size,
                  const void* value) noexcept {
    return clSetKernelArg(kernel, index, size, value) == CL_SUCCESS;
}

cl_mem make_buffer(cl_context context, const cl_mem_flags flags, const std::size_t bytes,
                   void* host_pointer) noexcept {
    cl_int error = CL_SUCCESS;
    const cl_mem buffer = clCreateBuffer(context, flags, bytes, host_pointer, &error);
    return error == CL_SUCCESS ? buffer : nullptr;
}

std::string build_log(const cl_program program, const cl_device_id device) {
    std::size_t length = 0U;
    if (clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0U, nullptr, &length) != CL_SUCCESS ||
        length == 0U) {
        return {};
    }
    std::vector<char> output(length, '\0');
    if (clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, length, output.data(), nullptr) !=
        CL_SUCCESS) {
        return {};
    }
    return std::string(output.data());
}

}  // namespace
#endif

OpenClComputeBackend::OpenClComputeBackend(const std::size_t device_index)
    : implementation_(std::make_unique<Impl>()) {
#if defined(AGENTARI_HAS_OPENCL) && AGENTARI_HAS_OPENCL
    cl_uint platform_count = 0U;
    if (clGetPlatformIDs(0U, nullptr, &platform_count) != CL_SUCCESS || platform_count == 0U) {
        implementation_->error = "no OpenCL platforms were found";
        return;
    }
    std::vector<cl_platform_id> platforms(platform_count);
    if (clGetPlatformIDs(platform_count, platforms.data(), nullptr) != CL_SUCCESS) {
        implementation_->error = "could not enumerate OpenCL platforms";
        return;
    }
    std::vector<cl_device_id> devices;
    const std::array<cl_device_type, 2U> device_types{
        static_cast<cl_device_type>(CL_DEVICE_TYPE_GPU),
        static_cast<cl_device_type>(CL_DEVICE_TYPE_ALL),
    };
    for (const cl_device_type type : device_types) {
        devices.clear();
        for (const cl_platform_id platform : platforms) {
            cl_uint count = 0U;
            if (clGetDeviceIDs(platform, type, 0U, nullptr, &count) != CL_SUCCESS || count == 0U) {
                continue;
            }
            const std::size_t begin = devices.size();
            if (count > std::numeric_limits<std::size_t>::max() - begin) {
                continue;
            }
            devices.resize(begin + count);
            if (clGetDeviceIDs(platform, type, count, devices.data() + begin, nullptr) != CL_SUCCESS) {
                devices.resize(begin);
            }
        }
        if (!devices.empty()) {
            break;
        }
    }
    if (device_index >= devices.size()) {
        implementation_->error = "requested OpenCL device index is unavailable";
        return;
    }
    const cl_device_id device = devices[device_index];
    cl_int error = CL_SUCCESS;
    implementation_->context = clCreateContext(nullptr, 1U, &device, nullptr, nullptr, &error);
    if (error != CL_SUCCESS || implementation_->context == nullptr) {
        implementation_->error = "could not create OpenCL context";
        return;
    }
    implementation_->queue = clCreateCommandQueue(implementation_->context, device, 0U, &error);
    if (error != CL_SUCCESS || implementation_->queue == nullptr) {
        implementation_->error = "could not create OpenCL command queue";
        return;
    }
    const std::size_t source_length = std::strlen(kernel_source);
    const char* source = kernel_source;
    implementation_->program = clCreateProgramWithSource(implementation_->context, 1U, &source,
                                                           &source_length, &error);
    if (error != CL_SUCCESS || implementation_->program == nullptr) {
        implementation_->error = "could not create the OpenCL kernel program";
        return;
    }
    if (clBuildProgram(implementation_->program, 1U, &device, nullptr, nullptr, nullptr) != CL_SUCCESS) {
        const std::string log = build_log(implementation_->program, device);
        implementation_->error = "could not build OpenCL kernels";
        if (!log.empty()) {
            implementation_->error += ": " + log;
        }
        return;
    }
    implementation_->matmul_kernel = clCreateKernel(implementation_->program, "agentari_matmul", &error);
    if (error != CL_SUCCESS || implementation_->matmul_kernel == nullptr) {
        implementation_->error = "could not create OpenCL matmul kernel";
        return;
    }
    implementation_->elementwise_kernel =
        clCreateKernel(implementation_->program, "agentari_elementwise", &error);
    if (error != CL_SUCCESS || implementation_->elementwise_kernel == nullptr) {
        implementation_->error = "could not create OpenCL elementwise kernel";
        return;
    }
    std::size_t name_size = 0U;
    if (clGetDeviceInfo(device, CL_DEVICE_NAME, 0U, nullptr, &name_size) == CL_SUCCESS && name_size > 1U) {
        std::vector<char> name(name_size, '\0');
        if (clGetDeviceInfo(device, CL_DEVICE_NAME, name.size(), name.data(), nullptr) == CL_SUCCESS) {
            implementation_->device_name = name.data();
        }
    }
    cl_ulong memory_bytes = 0U;
    if (clGetDeviceInfo(device, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(memory_bytes), &memory_bytes, nullptr) ==
        CL_SUCCESS && memory_bytes <= std::numeric_limits<std::size_t>::max()) {
        implementation_->global_memory_bytes = static_cast<std::size_t>(memory_bytes);
    }
    implementation_->error.clear();
    implementation_->available = true;
#else
    (void)device_index;
#endif
}

OpenClComputeBackend::~OpenClComputeBackend() = default;

bool OpenClComputeBackend::available() const noexcept { return implementation_->available; }
const std::string& OpenClComputeBackend::device_name() const noexcept {
    return implementation_->device_name;
}
const std::string& OpenClComputeBackend::error() const noexcept { return implementation_->error; }
std::size_t OpenClComputeBackend::global_memory_bytes() const noexcept {
    return implementation_->global_memory_bytes;
}

bool OpenClComputeBackend::matmul(const float* left, const std::size_t rows,
                                  const std::size_t inner, const float* right,
                                  const std::size_t columns, float* output) const {
#if !defined(AGENTARI_HAS_OPENCL) || !AGENTARI_HAS_OPENCL
    (void)left; (void)rows; (void)inner; (void)right; (void)columns; (void)output;
    return false;
#else
    if (!available() || left == nullptr || right == nullptr || output == nullptr || rows == 0U ||
        inner == 0U || columns == 0U) {
        return false;
    }
    std::size_t left_count = 0U, right_count = 0U, output_count = 0U;
    std::size_t left_bytes = 0U, right_bytes = 0U, output_bytes = 0U;
    if (!checked_product(rows, inner, left_count) || !checked_product(inner, columns, right_count) ||
        !checked_product(rows, columns, output_count) || !checked_bytes(left_count, left_bytes) ||
        !checked_bytes(right_count, right_bytes) || !checked_bytes(output_count, output_bytes)) {
        return false;
    }
    if (rows > static_cast<std::size_t>(std::numeric_limits<cl_ulong>::max()) ||
        inner > static_cast<std::size_t>(std::numeric_limits<cl_ulong>::max()) ||
        columns > static_cast<std::size_t>(std::numeric_limits<cl_ulong>::max())) {
        return false;
    }
    std::lock_guard lock(implementation_->mutex);
    cl_mem left_buffer = make_buffer(implementation_->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                     left_bytes, const_cast<float*>(left));
    cl_mem right_buffer = make_buffer(implementation_->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                      right_bytes, const_cast<float*>(right));
    cl_mem output_buffer = make_buffer(implementation_->context, CL_MEM_WRITE_ONLY, output_bytes, nullptr);
    const cl_ulong cl_rows = static_cast<cl_ulong>(rows);
    const cl_ulong cl_inner = static_cast<cl_ulong>(inner);
    const cl_ulong cl_columns = static_cast<cl_ulong>(columns);
    const bool ready = left_buffer != nullptr && right_buffer != nullptr && output_buffer != nullptr &&
        set_argument(implementation_->matmul_kernel, 0U, sizeof(left_buffer), &left_buffer) &&
        set_argument(implementation_->matmul_kernel, 1U, sizeof(right_buffer), &right_buffer) &&
        set_argument(implementation_->matmul_kernel, 2U, sizeof(cl_rows), &cl_rows) &&
        set_argument(implementation_->matmul_kernel, 3U, sizeof(cl_inner), &cl_inner) &&
        set_argument(implementation_->matmul_kernel, 4U, sizeof(cl_columns), &cl_columns) &&
        set_argument(implementation_->matmul_kernel, 5U, sizeof(output_buffer), &output_buffer);
    const std::size_t global[2U]{rows, columns};
    const bool complete = ready &&
        clEnqueueNDRangeKernel(implementation_->queue, implementation_->matmul_kernel, 2U, nullptr, global,
                               nullptr, 0U, nullptr, nullptr) == CL_SUCCESS &&
        clEnqueueReadBuffer(implementation_->queue, output_buffer, CL_TRUE, 0U, output_bytes, output, 0U,
                            nullptr, nullptr) == CL_SUCCESS;
    if (left_buffer != nullptr) (void)clReleaseMemObject(left_buffer);
    if (right_buffer != nullptr) (void)clReleaseMemObject(right_buffer);
    if (output_buffer != nullptr) (void)clReleaseMemObject(output_buffer);
    return complete;
#endif
}

bool OpenClComputeBackend::elementwise(const ElementwiseOperation operation,
                                       const float* left, const float* right,
                                       const std::size_t count, float* output) const {
#if !defined(AGENTARI_HAS_OPENCL) || !AGENTARI_HAS_OPENCL
    (void)operation; (void)left; (void)right; (void)count; (void)output;
    return false;
#else
    const bool binary = operation == ElementwiseOperation::add ||
                        operation == ElementwiseOperation::subtract ||
                        operation == ElementwiseOperation::multiply;
    if (!available() || left == nullptr || output == nullptr || count == 0U || (binary && right == nullptr)) {
        return false;
    }
    std::size_t bytes = 0U;
    if (!checked_bytes(count, bytes)) {
        return false;
    }
    if (count > static_cast<std::size_t>(std::numeric_limits<cl_ulong>::max())) {
        return false;
    }
    std::lock_guard lock(implementation_->mutex);
    cl_mem left_buffer = make_buffer(implementation_->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                     bytes, const_cast<float*>(left));
    cl_mem right_buffer = binary
        ? make_buffer(implementation_->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes,
                      const_cast<float*>(right)) : nullptr;
    // Unary kernels do not read their right-hand operand, but OpenCL drivers
    // may still reject a null cl_mem argument. Reuse the left buffer so every
    // declared kernel argument remains a valid memory object.
    const cl_mem right_argument = binary ? right_buffer : left_buffer;
    cl_mem output_buffer = make_buffer(implementation_->context, CL_MEM_WRITE_ONLY, bytes, nullptr);
    const cl_int operation_code = static_cast<cl_int>(operation);
    const cl_ulong cl_count = static_cast<cl_ulong>(count);
    const bool ready = left_buffer != nullptr && output_buffer != nullptr &&
        (!binary || right_buffer != nullptr) &&
        set_argument(implementation_->elementwise_kernel, 0U, sizeof(operation_code), &operation_code) &&
        set_argument(implementation_->elementwise_kernel, 1U, sizeof(left_buffer), &left_buffer) &&
        set_argument(implementation_->elementwise_kernel, 2U, sizeof(right_argument), &right_argument) &&
        set_argument(implementation_->elementwise_kernel, 3U, sizeof(cl_count), &cl_count) &&
        set_argument(implementation_->elementwise_kernel, 4U, sizeof(output_buffer), &output_buffer);
    const std::size_t global[1U]{count};
    const bool complete = ready &&
        clEnqueueNDRangeKernel(implementation_->queue, implementation_->elementwise_kernel, 1U, nullptr, global,
                               nullptr, 0U, nullptr, nullptr) == CL_SUCCESS &&
        clEnqueueReadBuffer(implementation_->queue, output_buffer, CL_TRUE, 0U, bytes, output, 0U, nullptr,
                            nullptr) == CL_SUCCESS;
    if (left_buffer != nullptr) (void)clReleaseMemObject(left_buffer);
    if (right_buffer != nullptr) (void)clReleaseMemObject(right_buffer);
    if (output_buffer != nullptr) (void)clReleaseMemObject(output_buffer);
    return complete;
#endif
}

}  // namespace agentari::gpu
