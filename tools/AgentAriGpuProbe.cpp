#include "agentari/CudaBackend.hpp"
#include "agentari/OpenClBackend.hpp"
#include "agentari/VulkanBackend.hpp"
#include "agentari/HybridMemory.hpp"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

std::size_t parse_positive(const char* value, const char* name) {
    try {
        const unsigned long long parsed = std::stoull(value);
        if (parsed == 0U || parsed > std::numeric_limits<std::size_t>::max()) {
            throw std::out_of_range("range");
        }
        return static_cast<std::size_t>(parsed);
    } catch (const std::exception&) {
        throw std::invalid_argument(std::string(name) + " must be a positive integer");
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::size_t dimension = argc > 1 ? parse_positive(argv[1], "dimension") : 768U;
        const std::size_t iterations = argc > 2 ? parse_positive(argv[2], "iterations") : 4U;
        if (dimension > 4096U || dimension > std::numeric_limits<std::size_t>::max() / dimension ||
            dimension * dimension > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
            throw std::invalid_argument("dimension is too large");
        }
        agentari::gpu::VulkanComputeBackend backend;
        agentari::gpu::CudaComputeBackend cuda_backend;
        agentari::gpu::OpenClComputeBackend opencl_backend;
        std::cout << "AgentAri CUDA probe: available="
                  << (cuda_backend.available() ? "yes" : "no")
                  << " device=" << (cuda_backend.device_name().empty()
                                           ? cuda_backend.error()
                                           : cuda_backend.device_name())
                  << " global_memory_mib="
                  << cuda_backend.global_memory_bytes() / (1024U * 1024U) << '\n';
        std::cout << "AgentAri OpenCL probe: available="
                  << (opencl_backend.available() ? "yes" : "no")
                  << " device=" << (opencl_backend.device_name().empty()
                                             ? opencl_backend.error()
                                             : opencl_backend.device_name())
                  << " global_memory_mib="
                  << opencl_backend.global_memory_bytes() / (1024U * 1024U) << '\n';
        if (!backend.available()) {
            std::cerr << "Vulkan unavailable: " << backend.error() << '\n';
            return 2;
        }
        const std::size_t elements = dimension * dimension;
        std::vector<float> left(elements, 0.0F);
        std::vector<float> right(elements, 0.0F);
        std::vector<float> output(elements, 0.0F);
        for (std::size_t index = 0U; index < elements; ++index) {
            const auto left_value = static_cast<int>(index % 31U) - 15;
            const auto right_value = static_cast<int>(index % 19U) - 9;
            left[index] = static_cast<float>(left_value) * 0.03125F;
            right[index] = static_cast<float>(right_value) * 0.0625F;
        }
        std::cout << "AgentAri Vulkan probe: device=" << backend.device_name()
                  << " matrix=" << dimension << "x" << dimension
                  << " iterations=" << iterations << '\n';
        const agentari::memory::HybridResidencyPlan cache_plan =
            agentari::memory::plan_hybrid_residency(
                {.requested_bytes = 16ULL * 1024ULL * 1024ULL * 1024ULL,
                 .max_gpu_percent = 80U},
                agentari::system::host_memory_capabilities(),
                backend.device_local_memory_bytes());
        std::cout << "hybrid_plan device_local_mib="
                  << backend.device_local_memory_bytes() / (1024U * 1024U)
                  << " gpu_budget_mib=" << cache_plan.gpu_budget_bytes / (1024U * 1024U)
                  << " gpu_mib=" << cache_plan.gpu_bytes / (1024U * 1024U)
                  << " cpu_mib=" << cache_plan.cpu_bytes / (1024U * 1024U)
                  << " unavailable_mib=" << cache_plan.unavailable_bytes / (1024U * 1024U)
                  << '\n';
        const auto start = std::chrono::steady_clock::now();
        for (std::size_t iteration = 0U; iteration < iterations; ++iteration) {
            if (!backend.matmul(left.data(), dimension, dimension, right.data(), dimension,
                                output.data())) {
                std::cerr << "Vulkan matmul failed on iteration " << iteration << '\n';
                return 3;
            }
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        double checksum = 0.0;
        for (const float value : output) {
            checksum += static_cast<double>(value);
        }
        std::cout << "completed_s=" << seconds << " checksum=" << checksum << '\n';
        return std::isfinite(checksum) ? 0 : 4;
    } catch (const std::exception& error) {
        std::cerr << "Usage: agentari-gpu-probe [matrix_dimension<=4096] [iterations]\n"
                  << "Error: " << error.what() << '\n';
        return 1;
    }
}
