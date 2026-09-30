#pragma once

#include "agentari/System.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace agentari::memory {

// Plans paged KV caches, activation caches, or streamed blocks across
// device-local and host RAM. It reserves headroom and explicitly represents
// any bytes that cannot be placed, rather than silently overcommitting memory.
struct HybridResidencyConfig {
    std::size_t requested_bytes{0U};
    std::size_t page_bytes{2U * 1024U * 1024U};
    std::uint8_t max_gpu_percent{80U};
    std::size_t gpu_reserve_bytes{384U * 1024U * 1024U};
    std::size_t host_reserve_bytes{1024U * 1024U * 1024U};
    bool allow_cpu_fallback{true};
};

struct HybridResidencyPlan {
    std::size_t requested_bytes{0U};
    std::size_t page_bytes{0U};
    std::size_t gpu_bytes{0U};
    std::size_t cpu_bytes{0U};
    std::size_t unavailable_bytes{0U};
    std::size_t gpu_pages{0U};
    std::size_t cpu_pages{0U};
    std::size_t unavailable_pages{0U};
    std::size_t gpu_budget_bytes{0U};
    std::size_t host_budget_bytes{0U};

    [[nodiscard]] bool fully_resident() const noexcept { return unavailable_bytes == 0U; }
    [[nodiscard]] bool uses_cpu_fallback() const noexcept { return cpu_bytes != 0U; }
};

[[nodiscard]] constexpr std::size_t pages_for(const std::size_t bytes,
                                               const std::size_t page_bytes) noexcept {
    // Keep this low-level helper total even when called directly. The planner
    // below normalizes zero page sizes to one byte, but callers of pages_for
    // should never be able to trigger a division by zero.
    return bytes == 0U || page_bytes == 0U ? 0U : 1U + (bytes - 1U) / page_bytes;
}

[[nodiscard]] inline HybridResidencyPlan plan_hybrid_residency(
    HybridResidencyConfig config,
    const std::size_t device_total_bytes,
    const std::size_t host_available_bytes) noexcept {
    HybridResidencyPlan plan;
    plan.requested_bytes = config.requested_bytes;
    plan.page_bytes = std::max<std::size_t>(1U, config.page_bytes);
    config.max_gpu_percent = std::min<std::uint8_t>(100U, config.max_gpu_percent);
    const std::size_t percentage_budget = device_total_bytes / 100U * config.max_gpu_percent +
                                          device_total_bytes % 100U * config.max_gpu_percent / 100U;
    const std::size_t reserve_budget = device_total_bytes > config.gpu_reserve_bytes
                                           ? device_total_bytes - config.gpu_reserve_bytes
                                           : 0U;
    plan.gpu_budget_bytes = std::min(percentage_budget, reserve_budget);
    plan.host_budget_bytes = host_available_bytes > config.host_reserve_bytes
                                 ? host_available_bytes - config.host_reserve_bytes
                                 : 0U;
    std::size_t remaining = config.requested_bytes;
    plan.gpu_bytes = std::min(remaining, plan.gpu_budget_bytes);
    remaining -= plan.gpu_bytes;
    if (config.allow_cpu_fallback) {
        plan.cpu_bytes = std::min(remaining, plan.host_budget_bytes);
        remaining -= plan.cpu_bytes;
    }
    plan.unavailable_bytes = remaining;
    plan.gpu_pages = pages_for(plan.gpu_bytes, plan.page_bytes);
    plan.cpu_pages = pages_for(plan.cpu_bytes, plan.page_bytes);
    plan.unavailable_pages = pages_for(plan.unavailable_bytes, plan.page_bytes);
    return plan;
}

[[nodiscard]] inline HybridResidencyPlan plan_hybrid_residency(
    const HybridResidencyConfig config,
    const system::HostMemoryCapabilities host,
    const std::size_t device_total_bytes) noexcept {
    return plan_hybrid_residency(config, device_total_bytes, host.available_bytes);
}

}  // namespace agentari::memory
