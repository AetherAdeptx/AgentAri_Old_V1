#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace agentari::profile {

enum class Event : std::uint8_t {
    forward,
    backward,
    optimizer,
    optimizer_moment_read,
    optimizer_moment_write,
    gradient_norm,
    gradient_clear,
    matmul_forward,
    matmul_backward_input,
    matmul_backward_weight,
    attention_forward,
    attention_backward,
    rms_norm_forward,
    rms_norm_backward,
    rope_forward,
    rope_backward,
    swiglu,
    tensor_allocation,
    corpus_read,
    prefetch_wait,
    rag_append,
    checkpoint_save,
    checkpoint_load,
    capability_neurons,
    count,
};

constexpr std::size_t event_count = static_cast<std::size_t>(Event::count);

struct Counter {
    std::uint64_t calls{0U};
    std::uint64_t nanoseconds{0U};
    std::uint64_t bytes{0U};
};

struct Snapshot {
    std::array<Counter, event_count> events{};
    std::uint64_t training_tokens{0U};
    std::uint64_t training_bytes{0U};
    std::uint64_t optimizer_updates{0U};
    std::uint64_t update_nanoseconds{0U};
};

void set_enabled(bool enabled) noexcept;
[[nodiscard]] bool enabled() noexcept;
void reset() noexcept;
void record(Event event, std::uint64_t nanoseconds, std::uint64_t bytes = 0U) noexcept;
void record_training(std::uint64_t tokens,
                     std::uint64_t bytes,
                     std::uint64_t update_nanoseconds) noexcept;
[[nodiscard]] Snapshot snapshot() noexcept;
[[nodiscard]] std::string_view event_name(Event event) noexcept;

class Scope {
public:
    explicit Scope(Event event, std::uint64_t bytes = 0U) noexcept;
    ~Scope();

    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

private:
    Event event_;
    std::uint64_t bytes_;
    bool active_;
    std::chrono::steady_clock::time_point start_;
};

}  // namespace agentari::profile
