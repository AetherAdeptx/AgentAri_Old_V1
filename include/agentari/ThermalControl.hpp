#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>

namespace agentari::thermal {

// This is deliberately a process-local policy. It does not change firmware,
// fan curves, GPU power limits, or the model's arithmetic; it controls the
// amount of work AgentAri starts after each completed optimizer operation.
struct Policy final {
    std::size_t maximum_temperature_celsius{75U};
    std::size_t hysteresis_celsius{5U};
    std::chrono::milliseconds poll_interval{500};
    std::chrono::milliseconds maximum_warm_delay{500};
    bool enabled{true};
};

struct Reading final {
    double maximum_celsius{-1.0};
    std::size_t sensor_count{0U};

    [[nodiscard]] bool available() const noexcept {
        return sensor_count != 0U && maximum_celsius >= -40.0;
    }
};

enum class State {
    disabled,
    unavailable,
    normal,
    warm,
    cooling,
};

class Governor final {
public:
    explicit Governor(Policy policy = {}) noexcept;

    Governor(const Governor&) = delete;
    Governor& operator=(const Governor&) = delete;

    // Call immediately before an optimizer operation. Near the cap this
    // inserts a bounded delay; at/above the cap it waits for the temperature
    // to fall below the hysteresis threshold. Ctrl-C/stop requests interrupt
    // the wait in bounded polling intervals.
    void before_operation(std::atomic_bool& stop_requested) noexcept;

    [[nodiscard]] Reading reading() const noexcept;
    [[nodiscard]] State state() const noexcept;
    [[nodiscard]] const char* state_name() const noexcept;
    [[nodiscard]] std::size_t throttle_events() const noexcept;
    [[nodiscard]] std::size_t maximum_temperature_celsius() const noexcept;
    [[nodiscard]] std::size_t resume_temperature_celsius() const noexcept;

private:
    void refresh(bool force) noexcept;
    void sleep_interruptibly(std::chrono::milliseconds duration,
                             std::atomic_bool& stop_requested) const noexcept;

    Policy policy_{};
    Reading reading_{};
    State state_{State::unavailable};
    std::chrono::steady_clock::time_point last_poll_{};
    std::size_t throttle_events_{0U};
};

[[nodiscard]] Reading read_sensors() noexcept;

}  // namespace agentari::thermal
