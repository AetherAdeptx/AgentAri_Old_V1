#pragma once

#include "agentari/Neuron.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <span>
#include <vector>

namespace agentari::neuron {

// Fixed capability neurons are deterministic, stateless adapters. Learning
// may route signals to them, but cannot alter their implementation or mode.
// A seed selects one versioned operation so a heterogeneous bank can scatter
// several exact primitives through the spatial network.
class CalculatorNeuron final : public Neuron {
public:
    enum class Operation : std::uint8_t { add, subtract, multiply, safe_divide };

    explicit CalculatorNeuron(const std::uint64_t seed) noexcept
        : operation_(static_cast<Operation>(seed % 4U)) {}

    [[nodiscard]] float calculate(const float left, const float right) const noexcept {
        float result = 0.0F;
        switch (operation_) {
        case Operation::add: result = left + right; break;
        case Operation::subtract: result = left - right; break;
        case Operation::multiply: result = left * right; break;
        case Operation::safe_divide:
            result = std::fabs(right) > 1.0e-12F ? left / right : 0.0F;
            break;
        }
        return std::isfinite(result) ? result : 0.0F;
    }

    float scalar_forward(const float input, const float feedback = 0.0F) override {
        return calculate(input, feedback);
    }
    float scalar_learn(const float input, const float, const float,
                       const float feedback = 0.0F) override {
        return calculate(input, feedback);
    }
    [[nodiscard]] float scalar_evaluate(const float input,
                                        const float feedback = 0.0F) const override {
        return calculate(input, feedback);
    }
    [[nodiscard]] float scalar_state() const override {
        return static_cast<float>(operation_);
    }
    [[nodiscard]] Operation operation() const noexcept { return operation_; }

private:
    const Operation operation_;
};

class LogicGateNeuron final : public Neuron {
public:
    enum class Gate : std::uint8_t { logical_and, logical_or, logical_xor, logical_nand };

    explicit LogicGateNeuron(const std::uint64_t seed) noexcept
        : gate_(static_cast<Gate>(seed % 4U)) {}

    [[nodiscard]] bool evaluate_gate(const bool left, const bool right) const noexcept {
        switch (gate_) {
        case Gate::logical_and: return left && right;
        case Gate::logical_or: return left || right;
        case Gate::logical_xor: return left != right;
        case Gate::logical_nand: return !(left && right);
        }
        return false;
    }

    float scalar_forward(const float input, const float feedback = 0.0F) override {
        return evaluate_gate(input > 0.0F, feedback > 0.0F) ? 1.0F : 0.0F;
    }
    float scalar_learn(const float input, const float, const float,
                       const float feedback = 0.0F) override {
        return scalar_forward(input, feedback);
    }
    [[nodiscard]] float scalar_evaluate(const float input,
                                        const float feedback = 0.0F) const override {
        return evaluate_gate(input > 0.0F, feedback > 0.0F) ? 1.0F : 0.0F;
    }
    [[nodiscard]] float scalar_state() const override {
        return static_cast<float>(gate_);
    }

private:
    const Gate gate_;
};

class ColorTransformNeuron final : public Neuron {
public:
    explicit ColorTransformNeuron(const std::uint64_t seed) noexcept
        : phase_(static_cast<float>(seed % 360U) *
                 (std::numbers::pi_v<float> / 180.0F)) {}

    [[nodiscard]] std::array<float, 3U> transform(
        const std::array<float, 3U>& rgb) const noexcept {
        const float cosine = std::cos(phase_);
        const float sine = std::sin(phase_);
        const float u = cosine;
        const float w = sine;
        const auto clamp_channel = [](const float value) {
            return std::clamp(value, 0.0F, 1.0F);
        };
        return {
            clamp_channel((0.299F + 0.701F * u + 0.168F * w) * rgb[0U] +
                          (0.587F - 0.587F * u + 0.330F * w) * rgb[1U] +
                          (0.114F - 0.114F * u - 0.497F * w) * rgb[2U]),
            clamp_channel((0.299F - 0.299F * u - 0.328F * w) * rgb[0U] +
                          (0.587F + 0.413F * u + 0.035F * w) * rgb[1U] +
                          (0.114F - 0.114F * u + 0.292F * w) * rgb[2U]),
            clamp_channel((0.299F - 0.300F * u + 1.250F * w) * rgb[0U] +
                          (0.587F - 0.588F * u - 1.050F * w) * rgb[1U] +
                          (0.114F + 0.886F * u - 0.203F * w) * rgb[2U]),
        };
    }

    float scalar_forward(const float input, const float feedback = 0.0F) override {
        return transform({input, feedback, 0.5F})[0U];
    }
    float scalar_learn(const float input, const float, const float,
                       const float feedback = 0.0F) override {
        return scalar_forward(input, feedback);
    }
    [[nodiscard]] float scalar_evaluate(const float input,
                                        const float feedback = 0.0F) const override {
        return transform({input, feedback, 0.5F})[0U];
    }
    [[nodiscard]] float scalar_state() const override { return phase_; }

private:
    const float phase_;
};

class GeometryTransformNeuron final : public Neuron {
public:
    explicit GeometryTransformNeuron(const std::uint64_t seed) noexcept
        : angle_(static_cast<float>(seed % 360U) *
                 (std::numbers::pi_v<float> / 180.0F)) {}

    [[nodiscard]] std::array<float, 3U> rotate_z(
        const std::array<float, 3U>& point) const noexcept {
        const float cosine = std::cos(angle_);
        const float sine = std::sin(angle_);
        return {point[0U] * cosine - point[1U] * sine,
                point[0U] * sine + point[1U] * cosine,
                point[2U]};
    }

    float scalar_forward(const float input, const float feedback = 0.0F) override {
        return rotate_z({input, feedback, 0.0F})[0U];
    }
    float scalar_learn(const float input, const float, const float,
                       const float feedback = 0.0F) override {
        return scalar_forward(input, feedback);
    }
    [[nodiscard]] float scalar_evaluate(const float input,
                                        const float feedback = 0.0F) const override {
        return rotate_z({input, feedback, 0.0F})[0U];
    }
    [[nodiscard]] float scalar_state() const override { return angle_; }

private:
    const float angle_;
};

class AudioProcessingNeuron final : public Neuron {
public:
    enum class Mode : std::uint8_t { soft_clip, high_pass, ring_modulate, mix };

    explicit AudioProcessingNeuron(const std::uint64_t seed) noexcept
        : mode_(static_cast<Mode>(seed % 4U)) {}

    [[nodiscard]] float process_sample(const float sample,
                                       const float auxiliary) const noexcept {
        float result = 0.0F;
        switch (mode_) {
        case Mode::soft_clip: result = std::tanh(sample); break;
        case Mode::high_pass: result = sample - auxiliary; break;
        case Mode::ring_modulate: result = sample * auxiliary; break;
        case Mode::mix: result = 0.5F * (sample + auxiliary); break;
        }
        return std::isfinite(result) ? std::clamp(result, -1.0F, 1.0F) : 0.0F;
    }

    float scalar_forward(const float input, const float feedback = 0.0F) override {
        return process_sample(input, feedback);
    }
    float scalar_learn(const float input, const float, const float,
                       const float feedback = 0.0F) override {
        return process_sample(input, feedback);
    }
    [[nodiscard]] float scalar_evaluate(const float input,
                                        const float feedback = 0.0F) const override {
        return process_sample(input, feedback);
    }
    [[nodiscard]] float scalar_state() const override {
        return static_cast<float>(mode_);
    }

private:
    const Mode mode_;
};

}  // namespace agentari::neuron
