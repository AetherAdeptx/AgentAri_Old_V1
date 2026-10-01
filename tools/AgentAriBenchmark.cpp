#include "agentari/NeuralNetwork.hpp"
#include "agentari/Parallel.hpp"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string_view>

namespace {

struct Result {
    std::string_view name;
    double milliseconds;
    double work_per_second;
    float checksum;
};

Result measure(const std::string_view name,
               const std::size_t iterations,
               const double work_per_iteration,
               const std::function<float()>& operation) {
    float checksum = operation();
    const auto start = std::chrono::steady_clock::now();
    for (std::size_t iteration = 0U; iteration < iterations; ++iteration) {
        checksum += operation();
    }
    const auto elapsed = std::chrono::steady_clock::now() - start;
    const double seconds = std::chrono::duration<double>(elapsed).count();
    return Result{name,
                  seconds * 1000.0 / static_cast<double>(iterations),
                  work_per_iteration * static_cast<double>(iterations) / seconds,
                  checksum};
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::size_t iterations = 3U;
        std::size_t openblas_workers = 1U;
        if (argc == 2 && (std::string_view(argv[1]) == "--help" ||
                          std::string_view(argv[1]) == "-h")) {
            std::cout << "Usage: agentari-benchmark [--iterations N] [--openblas-workers N]\n";
            return EXIT_SUCCESS;
        }
        for (int index = 1; index < argc; index += 2) {
            if (index + 1 >= argc) {
                throw std::invalid_argument(
                    "usage: agentari-benchmark [--iterations N] [--openblas-workers N]");
            }
            const std::string_view option(argv[index]);
            const std::size_t value = static_cast<std::size_t>(std::stoull(argv[index + 1]));
            if (value == 0U) {
                throw std::invalid_argument("benchmark numeric options must be non-zero");
            }
            if (option == "--iterations") {
                iterations = value;
            } else if (option == "--openblas-workers") {
                openblas_workers = value;
            } else {
                throw std::invalid_argument(
                    "usage: agentari-benchmark [--iterations N] [--openblas-workers N]");
            }
        }
        if (iterations == 0U) {
            throw std::invalid_argument("benchmark iterations must be non-zero");
        }

        using namespace agentari::nn;
        set_cpu_blas_thread_count(openblas_workers);
        constexpr std::size_t rows = 128U;
        constexpr std::size_t inner = 256U;
        constexpr std::size_t columns = 256U;
        Tensor left = Tensor::random_normal({rows, inner}, 0.0F, 0.02F, 1U);
        Tensor right = Tensor::random_normal({inner, columns}, 0.0F, 0.02F, 2U);
        const Result gemm = measure("gemm_forward", iterations,
                                    2.0 * rows * inner * columns, [&]() {
            const Tensor output = matmul(left, right);
            return output.values().front();
        });

        constexpr std::size_t sequence = 128U;
        constexpr std::size_t heads = 4U;
        constexpr std::size_t dimensions = 32U;
        Tensor query = Tensor::random_normal({1U, heads, sequence, dimensions},
                                             0.0F, 0.05F, 3U);
        Tensor key = Tensor::random_normal({1U, heads, sequence, dimensions},
                                           0.0F, 0.05F, 4U);
        Tensor value = Tensor::random_normal({1U, heads, sequence, dimensions},
                                             0.0F, 0.05F, 5U);
        const Result attention = measure("attention_forward", iterations,
                                         2.0 * heads * sequence * sequence * dimensions,
                                         [&]() {
            const Tensor output = scaled_dot_product_attention(query, key, value, true);
            return output.values().front();
        });

        Tensor norm_input = Tensor::random_normal({sequence, columns}, 0.0F, 0.1F, 6U);
        Tensor norm_weight = Tensor::ones({columns});
        const Result rms = measure("rms_norm", iterations,
                                   static_cast<double>(sequence * columns), [&]() {
            const Tensor output = rms_norm(norm_input, norm_weight, 1.0e-5F);
            return output.values().front();
        });

        const auto rope_table = shared_rope_table(16384U, dimensions, 10000.0F);
        const Result rope = measure("rope", iterations,
                                    static_cast<double>(heads * sequence * dimensions), [&]() {
            const Tensor output = apply_rope(query, rope_table, 8192U);
            return output.values().front();
        });

        const Result results[]{gemm, attention, rms, rope};
        std::cout << std::fixed << std::setprecision(6)
                  << "{\n  \"iterations\": " << iterations
                  << ",\n  \"workers\": " << agentari::parallel::default_worker_count()
                  << ",\n  \"cpu_blas\": "
                  << (cpu_blas_available() ? "true" : "false")
                  << ",\n  \"benchmarks\": [\n";
        for (std::size_t index = 0U; index < std::size(results); ++index) {
            const Result& result = results[index];
            std::cout << "    {\"name\": \"" << result.name
                      << "\", \"mean_ms\": " << result.milliseconds
                      << ", \"work_per_second\": " << result.work_per_second
                      << ", \"checksum\": " << result.checksum << "}"
                      << (index + 1U == std::size(results) ? "\n" : ",\n");
        }
        std::cout << "  ]\n}\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& exception) {
        std::cerr << "agentari benchmark failed: " << exception.what() << '\n';
        return EXIT_FAILURE;
    }
}
