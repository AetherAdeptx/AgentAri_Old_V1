#include "agentari/Profiler.hpp"

#include <atomic>
#include <limits>

namespace agentari::profile {
namespace {

struct AtomicCounter {
    std::atomic_uint64_t calls{0U};
    std::atomic_uint64_t nanoseconds{0U};
    std::atomic_uint64_t bytes{0U};
};

std::atomic_bool profiling_enabled{false};
std::array<AtomicCounter, event_count> counters{};
std::atomic_uint64_t training_tokens{0U};
std::atomic_uint64_t training_bytes{0U};
std::atomic_uint64_t optimizer_updates{0U};
std::atomic_uint64_t update_nanoseconds{0U};

void saturating_add(std::atomic_uint64_t& destination, const std::uint64_t value) noexcept {
    auto current = destination.load(std::memory_order_relaxed);
    while (true) {
        const auto maximum = std::numeric_limits<std::uint64_t>::max();
        const auto next = value > maximum - current ? maximum : current + value;
        if (destination.compare_exchange_weak(
                current, next, std::memory_order_relaxed, std::memory_order_relaxed)) {
            return;
        }
    }
}

}  // namespace

void set_enabled(const bool enabled_value) noexcept {
    profiling_enabled.store(enabled_value, std::memory_order_relaxed);
}

bool enabled() noexcept {
    return profiling_enabled.load(std::memory_order_relaxed);
}

void reset() noexcept {
    for (auto& counter : counters) {
        counter.calls.store(0U, std::memory_order_relaxed);
        counter.nanoseconds.store(0U, std::memory_order_relaxed);
        counter.bytes.store(0U, std::memory_order_relaxed);
    }
    training_tokens.store(0U, std::memory_order_relaxed);
    training_bytes.store(0U, std::memory_order_relaxed);
    optimizer_updates.store(0U, std::memory_order_relaxed);
    update_nanoseconds.store(0U, std::memory_order_relaxed);
}

void record(const Event event,
            const std::uint64_t nanoseconds_value,
            const std::uint64_t bytes_value) noexcept {
    if (!enabled()) {
        return;
    }
    const auto index = static_cast<std::size_t>(event);
    if (index >= counters.size()) {
        return;
    }
    saturating_add(counters[index].calls, 1U);
    saturating_add(counters[index].nanoseconds, nanoseconds_value);
    saturating_add(counters[index].bytes, bytes_value);
}

void record_training(const std::uint64_t tokens,
                     const std::uint64_t bytes,
                     const std::uint64_t elapsed_nanoseconds) noexcept {
    if (!enabled()) {
        return;
    }
    saturating_add(training_tokens, tokens);
    saturating_add(training_bytes, bytes);
    saturating_add(optimizer_updates, 1U);
    saturating_add(update_nanoseconds, elapsed_nanoseconds);
}

Snapshot snapshot() noexcept {
    Snapshot result;
    for (std::size_t index = 0U; index < counters.size(); ++index) {
        result.events[index] = Counter{
            counters[index].calls.load(std::memory_order_relaxed),
            counters[index].nanoseconds.load(std::memory_order_relaxed),
            counters[index].bytes.load(std::memory_order_relaxed),
        };
    }
    result.training_tokens = training_tokens.load(std::memory_order_relaxed);
    result.training_bytes = training_bytes.load(std::memory_order_relaxed);
    result.optimizer_updates = optimizer_updates.load(std::memory_order_relaxed);
    result.update_nanoseconds = update_nanoseconds.load(std::memory_order_relaxed);
    return result;
}

std::string_view event_name(const Event event) noexcept {
    constexpr std::array names{
        "forward", "backward", "optimizer", "optimizer_moment_read",
        "optimizer_moment_write", "gradient_norm", "gradient_clear",
        "matmul_forward", "matmul_backward_input", "matmul_backward_weight",
        "attention_forward", "attention_backward", "rms_norm_forward",
        "rms_norm_backward", "rope_forward", "rope_backward", "swiglu",
        "tensor_allocation", "corpus_read", "prefetch_wait", "rag_append",
        "checkpoint_save", "checkpoint_load", "capability_neurons",
    };
    const auto index = static_cast<std::size_t>(event);
    return index < names.size() ? names[index] : std::string_view{"unknown"};
}

Scope::Scope(const Event event, const std::uint64_t bytes) noexcept
    : event_(event), bytes_(bytes), active_(enabled()), start_() {
    if (active_) {
        start_ = std::chrono::steady_clock::now();
    }
}

Scope::~Scope() {
    if (!active_) {
        return;
    }
    const auto elapsed = std::chrono::steady_clock::now() - start_;
    const auto nanoseconds = std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
    record(event_, static_cast<std::uint64_t>(nanoseconds), bytes_);
}

}  // namespace agentari::profile
