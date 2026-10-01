#include "agentari/ThermalControl.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <thread>

namespace agentari::thermal {
namespace {

std::optional<double> read_temperature_file(const std::filesystem::path& path) noexcept {
    std::ifstream input(path);
    long long raw = 0;
    if (!(input >> raw)) {
        return std::nullopt;
    }

    // Linux thermal and hwmon interfaces normally expose millidegrees Celsius.
    // Accept degrees as well so the reader remains useful for simple test
    // adapters and future Unix backends.
    double celsius = static_cast<double>(raw);
    if (raw > 1000LL || raw < -1000LL) {
        celsius /= 1000.0;
    }
    if (!std::isfinite(celsius) || celsius < -40.0 || celsius > 150.0) {
        return std::nullopt;
    }
    return celsius;
}

void consider_temperature(const std::filesystem::path& path, Reading& result) noexcept {
    const std::optional<double> value = read_temperature_file(path);
    if (!value.has_value()) {
        return;
    }
    result.maximum_celsius = std::max(result.maximum_celsius, *value);
    if (result.sensor_count < std::numeric_limits<std::size_t>::max()) {
        ++result.sensor_count;
    }
}

}  // namespace

Reading read_sensors() noexcept {
    Reading result;
#if defined(__linux__)
    std::error_code error;
    const std::filesystem::path thermal_root("/sys/class/thermal");
    if (std::filesystem::is_directory(thermal_root, error)) {
        for (std::filesystem::directory_iterator iterator(thermal_root,
                                                            std::filesystem::directory_options::skip_permission_denied,
                                                            error),
             end;
             iterator != end; iterator.increment(error)) {
            if (error) {
                error.clear();
                continue;
            }
            const std::filesystem::path entry = iterator->path();
            if (entry.filename().string().starts_with("thermal_zone")) {
                consider_temperature(entry / "temp", result);
            }
        }
    }

    error.clear();
    const std::filesystem::path hwmon_root("/sys/class/hwmon");
    if (std::filesystem::is_directory(hwmon_root, error)) {
        for (std::filesystem::directory_iterator iterator(hwmon_root,
                                                            std::filesystem::directory_options::skip_permission_denied,
                                                            error),
             end;
             iterator != end; iterator.increment(error)) {
            if (error) {
                error.clear();
                continue;
            }
            const std::filesystem::path entry = iterator->path();
            for (std::size_t index = 1U; index < 256U; ++index) {
                const std::filesystem::path sensor =
                    entry / ("temp" + std::to_string(index) + "_input");
                std::error_code sensor_error;
                if (!std::filesystem::is_regular_file(sensor, sensor_error)) {
                    if (index > 1U) {
                        // hwmon files are conventionally contiguous. A small
                        // gap is tolerated by continuing the bounded scan.
                        continue;
                    }
                    continue;
                }
                consider_temperature(sensor, result);
            }
        }
    }
#else
    // Other platforms currently report unavailable rather than pretending the
    // policy is enforced. The trainer remains usable and future backends can
    // add their native sensor API here.
#endif
    return result;
}

Governor::Governor(Policy policy) noexcept : policy_(policy) {
    policy_.maximum_temperature_celsius =
        std::clamp(policy_.maximum_temperature_celsius, std::size_t{1U}, std::size_t{150U});
    policy_.hysteresis_celsius = std::min(
        policy_.hysteresis_celsius, policy_.maximum_temperature_celsius - 1U);
    if (policy_.poll_interval <= std::chrono::milliseconds::zero()) {
        policy_.poll_interval = std::chrono::milliseconds(500);
    }
    if (policy_.maximum_warm_delay < std::chrono::milliseconds::zero()) {
        policy_.maximum_warm_delay = std::chrono::milliseconds::zero();
    }
    state_ = policy_.enabled ? State::unavailable : State::disabled;
}

void Governor::refresh(const bool force) noexcept {
    if (!policy_.enabled) {
        state_ = State::disabled;
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    if (!force && last_poll_ != std::chrono::steady_clock::time_point{} &&
        now - last_poll_ < policy_.poll_interval) {
        return;
    }
    last_poll_ = now;
    reading_ = read_sensors();
    if (!reading_.available()) {
        state_ = State::unavailable;
    }
}

void Governor::sleep_interruptibly(const std::chrono::milliseconds duration,
                                   std::atomic_bool& stop_requested) const noexcept {
    constexpr auto slice = std::chrono::milliseconds(100);
    auto remaining = duration;
    while (remaining > std::chrono::milliseconds::zero() &&
           !stop_requested.load(std::memory_order_acquire)) {
        const auto current = std::min(remaining, slice);
        std::this_thread::sleep_for(current);
        remaining -= current;
    }
}

void Governor::before_operation(std::atomic_bool& stop_requested) noexcept {
    if (!policy_.enabled) {
        state_ = State::disabled;
        return;
    }

    refresh(false);
    if (!reading_.available()) {
        state_ = State::unavailable;
        return;
    }

    const double maximum = static_cast<double>(policy_.maximum_temperature_celsius);
    const double resume = static_cast<double>(resume_temperature_celsius());
    const double warm = maximum - static_cast<double>(policy_.hysteresis_celsius);

    while (!stop_requested.load(std::memory_order_acquire)) {
        if (!reading_.available()) {
            state_ = State::unavailable;
            return;
        }
        const double temperature = reading_.maximum_celsius;
        if (temperature >= maximum || (state_ == State::cooling && temperature > resume)) {
            if (state_ != State::cooling && throttle_events_ <
                    std::numeric_limits<std::size_t>::max()) {
                ++throttle_events_;
            }
            state_ = State::cooling;
            sleep_interruptibly(std::chrono::milliseconds(250), stop_requested);
            refresh(true);
            continue;
        }

        state_ = temperature >= warm ? State::warm : State::normal;
        if (temperature >= warm && policy_.maximum_warm_delay >
                                       std::chrono::milliseconds::zero()) {
            const double fraction = std::clamp(
                (temperature - warm) / std::max(0.1, maximum - warm), 0.0, 1.0);
            const auto delay = std::chrono::milliseconds(static_cast<long long>(
                std::ceil(static_cast<double>(policy_.maximum_warm_delay.count()) * fraction)));
            sleep_interruptibly(delay, stop_requested);
        }
        return;
    }
}

Reading Governor::reading() const noexcept {
    return reading_;
}

State Governor::state() const noexcept {
    return state_;
}

const char* Governor::state_name() const noexcept {
    switch (state_) {
    case State::disabled:
        return "disabled";
    case State::unavailable:
        return "sensor-unavailable";
    case State::normal:
        return "normal";
    case State::warm:
        return "rate-limited";
    case State::cooling:
        return "cooling";
    }
    return "unknown";
}

std::size_t Governor::throttle_events() const noexcept {
    return throttle_events_;
}

std::size_t Governor::maximum_temperature_celsius() const noexcept {
    return policy_.maximum_temperature_celsius;
}

std::size_t Governor::resume_temperature_celsius() const noexcept {
    return policy_.maximum_temperature_celsius - policy_.hysteresis_celsius;
}

}  // namespace agentari::thermal
