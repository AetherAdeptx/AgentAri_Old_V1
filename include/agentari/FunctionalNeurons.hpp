#pragma once

#include "agentari/Neuron.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <numbers>
#include <span>
#include <string>
#include <string_view>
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
            return std::isfinite(value) ? std::clamp(value, 0.0F, 1.0F) : 0.0F;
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
        const auto finite_or_zero = [](const float value) noexcept {
            return std::isfinite(value) ? value : 0.0F;
        };
        return {finite_or_zero(point[0U] * cosine - point[1U] * sine),
                finite_or_zero(point[0U] * sine + point[1U] * cosine),
                finite_or_zero(point[2U])};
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

// The capability result is a fixed-size wire format between learned routing
// neurons and immutable specialists. It intentionally has no heap ownership:
// calls are bounded, cheap to copy, and safe to inspect or log.
enum class CapabilityStatus : std::uint8_t { ok, invalid_input, out_of_range, overflow, no_match };

struct CapabilityResult final {
    CapabilityStatus status{CapabilityStatus::ok};
    std::array<float, 16U> values{};
    std::size_t count{0U};
    std::array<std::uint64_t, 4U> integer_values{};
    std::size_t integer_count{0U};

    void push(const float value) noexcept {
        if (count < values.size()) {
            if (!std::isfinite(value)) {
                status = CapabilityStatus::out_of_range;
                values[count++] = 0.0F;
                return;
            }
            values[count++] = value;
        } else {
            status = CapabilityStatus::out_of_range;
        }
    }
    [[nodiscard]] float first_or(const float fallback = 0.0F) const noexcept {
        return count == 0U ? fallback : values[0U];
    }
    void push_integer(const std::uint64_t value) noexcept {
        if (integer_count < integer_values.size()) {
            integer_values[integer_count++] = value;
        } else {
            status = CapabilityStatus::out_of_range;
        }
    }
    [[nodiscard]] std::uint64_t first_integer_or(const std::uint64_t fallback = 0U) const noexcept {
        return integer_count == 0U ? fallback : integer_values[0U];
    }
};

[[nodiscard]] inline bool all_finite(const std::span<const float> values) noexcept {
    return std::all_of(values.begin(), values.end(),
                       [](const float value) { return std::isfinite(value); });
}

using CapabilityId = std::uint16_t;

// The router-facing representation is deliberately numeric and fixed width.
// A learned neuron needs only an integer capability id, a slot count, and up
// to sixteen FP32 values to form a call. Text is optional sideband input for
// explicit console/tool calls and is never consumed by the normal hot path.
struct CapabilityCall final {
    CapabilityId id{0U};
    std::uint8_t variant{0U};
    std::array<float, 16U> slots{};
    std::uint8_t slot_count{0U};
    std::array<std::uint64_t, 4U> integer_slots{};
    std::uint8_t integer_count{0U};

    [[nodiscard]] std::span<const float> values() const noexcept {
        return std::span<const float>(slots.data(), std::min<std::size_t>(slot_count, slots.size()));
    }
    [[nodiscard]] std::span<const std::uint64_t> integers() const noexcept {
        return std::span<const std::uint64_t>(
            integer_slots.data(), std::min<std::size_t>(integer_count, integer_slots.size()));
    }
};

// Immutable capability neurons implement a structured call in addition to
// Neuron's existing scalar interface. A learned router can eventually encode
// the capability id plus numeric slots; applications can call the same API
// directly without granting a normal forward pass file or clock access.
class CapabilityNeuron : public Neuron {
public:
    [[nodiscard]] static constexpr bool immutable() noexcept { return true; }
    [[nodiscard]] virtual CapabilityResult invoke(std::span<const float> values,
                                                  std::string_view text = {}) const = 0;

    float scalar_forward(const float input, const float = 0.0F) override {
        // Normal network passes must stay extremely cheap. A learned router
        // performs structured calls explicitly; merely visiting this node is
        // a pass-through and cannot cause a string search, trigonometry, I/O,
        // path search, or clock query.
        return input;
    }
    float scalar_learn(const float input, const float, const float,
                       const float feedback = 0.0F) override {
        return scalar_forward(input, feedback);
    }
    [[nodiscard]] float scalar_evaluate(const float input,
                                        const float feedback = 0.0F) const override {
        (void)feedback;
        return input;
    }
};

class StringManipulationNeuron final : public CapabilityNeuron {
public:
    enum class Operation : std::uint8_t { length, ascii_lower, ascii_upper, trim, stable_hash };
    explicit StringManipulationNeuron(const std::uint64_t seed) noexcept
        : operation_(static_cast<Operation>(seed % 5U)) {}

    [[nodiscard]] std::string transform(std::string_view text) const {
        if (operation_ == Operation::trim) {
            const std::size_t first = text.find_first_not_of(" \t\r\n");
            if (first == std::string_view::npos) { return {}; }
            const std::size_t last = text.find_last_not_of(" \t\r\n");
            return std::string(text.substr(first, last - first + 1U));
        }
        std::string output(text);
        for (char& character : output) {
            const auto byte = static_cast<unsigned char>(character);
            if (operation_ == Operation::ascii_lower && byte >= 'A' && byte <= 'Z') {
                character = static_cast<char>(byte - 'A' + 'a');
            } else if (operation_ == Operation::ascii_upper && byte >= 'a' && byte <= 'z') {
                character = static_cast<char>(byte - 'a' + 'A');
            }
        }
        return output;
    }

    [[nodiscard]] CapabilityResult invoke(std::span<const float>,
                                          const std::string_view text = {}) const override {
        CapabilityResult result{};
        if (operation_ == Operation::length) { result.push(static_cast<float>(text.size())); return result; }
        if (operation_ == Operation::stable_hash) {
            std::uint32_t hash = 2166136261U;
            for (const char character : text) { hash = (hash ^ static_cast<unsigned char>(character)) * 16777619U; }
            result.push_integer(hash);
            result.push(static_cast<float>(hash) / static_cast<float>(std::numeric_limits<std::uint32_t>::max()));
            return result;
        }
        result.push(static_cast<float>(transform(text).size()));
        return result;
    }
    [[nodiscard]] float scalar_state() const override { return static_cast<float>(operation_); }
private:
    const Operation operation_;
};

class MathFunctionNeuron final : public CapabilityNeuron {
public:
    enum class Operation : std::uint8_t { add, subtract, multiply, divide, minimum, maximum, power,
                                          square_root, sine, cosine, tangent, atan2_value, logarithm,
                                          exponential, floor_value, ceil_value };
    explicit MathFunctionNeuron(const std::uint64_t seed) noexcept
        : operation_(static_cast<Operation>(seed % 16U)) {}
    [[nodiscard]] CapabilityResult invoke(const std::span<const float> values,
                                          std::string_view = {}) const override {
        CapabilityResult result{};
        if (values.empty() || !all_finite(values)) { result.status = CapabilityStatus::invalid_input; return result; }
        const float left = values[0U];
        const float right = values.size() > 1U ? values[1U] : 0.0F;
        float value = 0.0F;
        switch (operation_) {
        case Operation::add: value = left + right; break;
        case Operation::subtract: value = left - right; break;
        case Operation::multiply: value = left * right; break;
        case Operation::divide: if (std::fabs(right) < 1.0e-12F) { result.status = CapabilityStatus::invalid_input; } else { value = left / right; } break;
        case Operation::minimum: value = std::min(left, right); break;
        case Operation::maximum: value = std::max(left, right); break;
        case Operation::power: value = std::pow(left, right); break;
        case Operation::square_root: if (left < 0.0F) { result.status = CapabilityStatus::invalid_input; } else { value = std::sqrt(left); } break;
        case Operation::sine: value = std::sin(left); break;
        case Operation::cosine: value = std::cos(left); break;
        case Operation::tangent: value = std::tan(left); break;
        case Operation::atan2_value: value = std::atan2(left, right); break;
        case Operation::logarithm: if (left <= 0.0F) { result.status = CapabilityStatus::invalid_input; } else { value = std::log(left); } break;
        case Operation::exponential: value = std::exp(std::clamp(left, -80.0F, 80.0F)); break;
        case Operation::floor_value: value = std::floor(left); break;
        case Operation::ceil_value: value = std::ceil(left); break;
        }
        if (!std::isfinite(value)) { result.status = CapabilityStatus::out_of_range; value = 0.0F; }
        result.push(value); return result;
    }
    [[nodiscard]] float scalar_state() const override { return static_cast<float>(operation_); }
private:
    const Operation operation_;
};

struct Vec3 final { float x{0.0F}; float y{0.0F}; float z{0.0F}; };
struct Ray3 final { Vec3 origin{}; Vec3 direction{}; };
struct Plane3 final { Vec3 normal{0.0F, 1.0F, 0.0F}; float distance{0.0F}; };

[[nodiscard]] inline float finite_or_zero(const float value) noexcept {
    return std::isfinite(value) ? value : 0.0F;
}

[[nodiscard]] inline float dot(const Vec3 left, const Vec3 right) noexcept {
    return finite_or_zero(left.x * right.x + left.y * right.y + left.z * right.z);
}
[[nodiscard]] inline Vec3 cross(const Vec3 left, const Vec3 right) noexcept {
    return {finite_or_zero(left.y * right.z - left.z * right.y),
            finite_or_zero(left.z * right.x - left.x * right.z),
            finite_or_zero(left.x * right.y - left.y * right.x)};
}
[[nodiscard]] inline float length(const Vec3 value) noexcept {
    return finite_or_zero(std::sqrt(std::max(0.0F, dot(value, value))));
}
[[nodiscard]] inline Vec3 normalize(const Vec3 value) noexcept {
    const float magnitude = length(value);
    return magnitude > 1.0e-12F ? Vec3{finite_or_zero(value.x / magnitude),
                                        finite_or_zero(value.y / magnitude),
                                        finite_or_zero(value.z / magnitude)} : Vec3{};
}

class SpatialTransformNeuron final : public CapabilityNeuron {
public:
    enum class Operation : std::uint8_t { dot_product, distance, triangle_area, tetrahedron_volume, rotate_z, perspective_project };
    explicit SpatialTransformNeuron(const std::uint64_t seed) noexcept
        : operation_(static_cast<Operation>(seed % 6U)) {}
    [[nodiscard]] static Vec3 rotate_z(const Vec3 point, const float radians) noexcept {
        const float cosine = std::cos(radians); const float sine = std::sin(radians);
        return {finite_or_zero(point.x * cosine - point.y * sine),
                finite_or_zero(point.x * sine + point.y * cosine),
                finite_or_zero(point.z)};
    }
    [[nodiscard]] static float triangle_area(const Vec3 a, const Vec3 b, const Vec3 c) noexcept {
        return 0.5F * length(cross({b.x-a.x,b.y-a.y,b.z-a.z}, {c.x-a.x,c.y-a.y,c.z-a.z}));
    }
    [[nodiscard]] static float tetrahedron_volume(const Vec3 a, const Vec3 b, const Vec3 c, const Vec3 d) noexcept {
        return std::fabs(dot({b.x-a.x,b.y-a.y,b.z-a.z}, cross({c.x-a.x,c.y-a.y,c.z-a.z}, {d.x-a.x,d.y-a.y,d.z-a.z}))) / 6.0F;
    }
    [[nodiscard]] CapabilityResult invoke(const std::span<const float> values,
                                          std::string_view = {}) const override {
        CapabilityResult result{};
        if (values.size() < 3U || !all_finite(values)) { result.status = CapabilityStatus::invalid_input; return result; }
        const Vec3 a{values[0U], values[1U], values[2U]};
        const Vec3 b{values.size()>3U?values[3U]:0.0F, values.size()>4U?values[4U]:0.0F, values.size()>5U?values[5U]:0.0F};
        switch (operation_) {
        case Operation::dot_product: result.push(dot(a,b)); break;
        case Operation::distance: result.push(length({a.x-b.x,a.y-b.y,a.z-b.z})); break;
        case Operation::triangle_area: if (values.size()<9U) { result.status=CapabilityStatus::invalid_input; } else { result.push(triangle_area(a,b,{values[6U],values[7U],values[8U]})); } break;
        case Operation::tetrahedron_volume: if (values.size()<12U) { result.status=CapabilityStatus::invalid_input; } else { result.push(tetrahedron_volume(a,b,{values[6U],values[7U],values[8U]},{values[9U],values[10U],values[11U]})); } break;
        case Operation::rotate_z: { const Vec3 rotated=rotate_z(a, values.size()>3U?values[3U]:0.0F); result.push(rotated.x); result.push(rotated.y); result.push(rotated.z); break; }
        case Operation::perspective_project:
            if (std::fabs(a.z) < 1.0e-5F) { result.status = CapabilityStatus::invalid_input; }
            else { result.push(a.x / a.z); result.push(a.y / a.z); }
            break;
        }
        return result;
    }
    [[nodiscard]] float scalar_state() const override { return static_cast<float>(operation_); }
private: const Operation operation_;
};

class RaycastNeuron final : public CapabilityNeuron {
public:
    enum class Operation : std::uint8_t { plane, sphere };
    explicit RaycastNeuron(const std::uint64_t seed) noexcept : operation_(static_cast<Operation>(seed % 2U)) {}
    [[nodiscard]] static std::optional<float> intersect_plane(const Ray3& ray, const Plane3& plane) noexcept {
        const float denominator = dot(plane.normal, ray.direction);
        if (std::fabs(denominator) < 1.0e-6F) return std::nullopt;
        const float distance = -(dot(plane.normal, ray.origin) + plane.distance) / denominator;
        return std::isfinite(distance) && distance >= 0.0F
                   ? std::optional<float>(distance)
                   : std::nullopt;
    }
    [[nodiscard]] static std::optional<float> intersect_sphere(const Ray3& ray, const Vec3 center, const float radius) noexcept {
        if (!(radius >= 0.0F) || !std::isfinite(radius)) return std::nullopt;
        const Vec3 offset{ray.origin.x-center.x,ray.origin.y-center.y,ray.origin.z-center.z};
        const float a=dot(ray.direction,ray.direction); if (a < 1.0e-12F) return std::nullopt;
        const float half_b=dot(offset,ray.direction); const float discriminant=half_b*half_b-a*(dot(offset,offset)-radius*radius);
        if (discriminant < 0.0F) return std::nullopt;
        float root=(-half_b-std::sqrt(discriminant))/a; if(root<0.0F) root=(-half_b+std::sqrt(discriminant))/a;
        return std::isfinite(root) && root>=0.0F ? std::optional<float>(root) : std::nullopt;
    }
    [[nodiscard]] CapabilityResult invoke(const std::span<const float> values, std::string_view = {}) const override {
        CapabilityResult result{};
        if (values.size() < 6U || !all_finite(values)) { result.status=CapabilityStatus::invalid_input; return result; }
        const Ray3 ray{{values[0U],values[1U],values[2U]}, {values[3U],values[4U],values[5U]}};
        const std::optional<float> hit = operation_ == Operation::plane
            ? (values.size() >= 10U ? intersect_plane(ray, {{values[6U],values[7U],values[8U]},values[9U]}) : std::nullopt)
            : (values.size() >= 10U ? intersect_sphere(ray, {values[6U],values[7U],values[8U]},values[9U]) : std::nullopt);
        if (!hit) result.status=CapabilityStatus::no_match; else result.push(*hit);
        return result;
    }
    [[nodiscard]] float scalar_state() const override { return static_cast<float>(operation_); }
private: const Operation operation_;
};

class CoordinateNeuron final : public CapabilityNeuron {
public:
    enum class Operation : std::uint8_t { cartesian_to_polar, polar_to_cartesian, cartesian_to_spherical };
    explicit CoordinateNeuron(const std::uint64_t seed) noexcept : operation_(static_cast<Operation>(seed % 3U)) {}
    [[nodiscard]] CapabilityResult invoke(const std::span<const float> values, std::string_view = {}) const override {
        CapabilityResult result{}; if (values.size()<2U || !all_finite(values)) { result.status=CapabilityStatus::invalid_input; return result; }
        const float x=values[0U], y=values[1U], z=values.size()>2U?values[2U]:0.0F;
        if (operation_==Operation::cartesian_to_polar) { result.push(std::hypot(x,y)); result.push(std::atan2(y,x)); }
        else if (operation_==Operation::polar_to_cartesian) { result.push(x*std::cos(y)); result.push(x*std::sin(y)); }
        else { const float radius=std::sqrt(x*x+y*y+z*z); result.push(radius); result.push(std::atan2(y,x)); result.push(radius>1.0e-12F?std::acos(std::clamp(z/radius,-1.0F,1.0F)):0.0F); }
        return result;
    }
    [[nodiscard]] float scalar_state() const override { return static_cast<float>(operation_); }
private: const Operation operation_;
};

class SignalAnalysisNeuron final : public CapabilityNeuron {
public:
    // All operations are O(n), allocation-free signal summaries. Spectral
    // transforms are intentionally not capability neurons: they belong in a
    // batched DSP job, not in a frequently reachable neural primitive.
    enum class Operation : std::uint8_t { peak, rms, mean, zero_crossings };
    explicit SignalAnalysisNeuron(const std::uint64_t seed) noexcept : operation_(static_cast<Operation>(seed % 4U)) {}
    [[nodiscard]] CapabilityResult invoke(const std::span<const float> values, std::string_view = {}) const override {
        CapabilityResult result{}; if (values.empty() || !all_finite(values)) { result.status=CapabilityStatus::invalid_input; return result; }
        if (operation_==Operation::peak) { float peak=0.0F; for(float v:values) peak=std::max(peak,std::fabs(v)); result.push(peak); }
        else if (operation_==Operation::rms) { double sum=0.0; for(float v:values) sum+=static_cast<double>(v)*v; result.push(static_cast<float>(std::sqrt(sum/static_cast<double>(values.size())))); }
        else if (operation_==Operation::mean) { double sum=0.0; for(float v:values) sum+=v; result.push(static_cast<float>(sum/static_cast<double>(values.size()))); }
        else { std::size_t crosses=0U; for(std::size_t i=1U;i<values.size();++i) if((values[i-1U]<0.0F)!=(values[i]<0.0F)) ++crosses; result.push(static_cast<float>(crosses)); }
        return result;
    }
    [[nodiscard]] float scalar_state() const override { return static_cast<float>(operation_); }
private: const Operation operation_;
};

class TimerNeuron final : public CapabilityNeuron {
public:
    explicit TimerNeuron(std::uint64_t) noexcept : started_(std::chrono::steady_clock::now()) {}
    [[nodiscard]] CapabilityResult invoke(std::span<const float>, std::string_view = {}) const override {
        CapabilityResult result{}; const auto elapsed=std::chrono::steady_clock::now()-started_;
        result.push(std::chrono::duration<float>(elapsed).count()); return result;
    }
    [[nodiscard]] float scalar_state() const override { return invoke({}).first_or(); }
private: const std::chrono::steady_clock::time_point started_;
};

class CounterNeuron final : public CapabilityNeuron {
public:
    explicit CounterNeuron(std::uint64_t) noexcept {}
    [[nodiscard]] static std::pair<std::uint64_t,bool> saturating_add(const std::uint64_t left, const std::uint64_t right) noexcept {
        if (std::numeric_limits<std::uint64_t>::max()-left<right) return {std::numeric_limits<std::uint64_t>::max(),true};
        return {left+right,false};
    }
    [[nodiscard]] CapabilityResult invoke_integers(const std::span<const std::uint64_t> values) const noexcept {
        CapabilityResult result{};
        if (values.size() < 2U) { result.status = CapabilityStatus::invalid_input; return result; }
        const auto [sum, overflow] = saturating_add(values[0U], values[1U]);
        result.status = overflow ? CapabilityStatus::overflow : CapabilityStatus::ok;
        result.push_integer(sum);
        // This normalized projection is useful to a float-only neural path;
        // the integer sideband remains the authoritative exact result.
        result.push(static_cast<long double>(sum) >=
                        static_cast<long double>(std::numeric_limits<float>::max())
                        ? std::numeric_limits<float>::max()
                        : static_cast<float>(sum));
        return result;
    }
    [[nodiscard]] CapabilityResult invoke(const std::span<const float> values, std::string_view = {}) const override {
        CapabilityResult result{}; if(values.size()<2U||!std::isfinite(values[0U])||!std::isfinite(values[1U])||values[0U]<0.0F||values[1U]<0.0F) {result.status=CapabilityStatus::invalid_input;return result;}
        const auto to_uint64 = [](const float value) noexcept {
            if (!std::isfinite(value) || value <= 0.0F) return std::uint64_t{0U};
            if (static_cast<long double>(value) >=
                static_cast<long double>(std::numeric_limits<std::uint64_t>::max())) {
                return std::numeric_limits<std::uint64_t>::max();
            }
            return static_cast<std::uint64_t>(value);
        };
        const auto [sum,overflow]=saturating_add(to_uint64(values[0U]),to_uint64(values[1U]));
        result.status=overflow?CapabilityStatus::overflow:CapabilityStatus::ok;
        result.push_integer(sum);
        result.push(static_cast<long double>(sum) >=
                        static_cast<long double>(std::numeric_limits<float>::max())
                        ? std::numeric_limits<float>::max()
                        : static_cast<float>(sum));
        return result;
    }
    [[nodiscard]] float scalar_state() const override { return 0.0F; }
};

class BitwiseNeuron final : public CapabilityNeuron {
public:
    enum class Operation : std::uint8_t { bit_and, bit_or, bit_xor, bit_not, shift_left, shift_right, population_count };
    explicit BitwiseNeuron(const std::uint64_t seed) noexcept
        : operation_(static_cast<Operation>(seed % 7U)) {}

    [[nodiscard]] CapabilityResult invoke_integers(const std::span<const std::uint64_t> values) const noexcept {
        CapabilityResult result{};
        if (values.empty() || values[0U] > std::numeric_limits<std::uint32_t>::max() ||
            (values.size() > 1U && values[1U] > std::numeric_limits<std::uint32_t>::max())) {
            result.status = CapabilityStatus::invalid_input;
            return result;
        }
        const auto left = static_cast<std::uint32_t>(values[0U]);
        const auto right = values.size() > 1U ? static_cast<std::uint32_t>(values[1U]) : 0U;
        std::uint32_t output = 0U;
        switch (operation_) {
        case Operation::bit_and: output = left & right; break;
        case Operation::bit_or: output = left | right; break;
        case Operation::bit_xor: output = left ^ right; break;
        case Operation::bit_not: output = ~left; break;
        case Operation::shift_left: output = left << std::min(right, 31U); break;
        case Operation::shift_right: output = left >> std::min(right, 31U); break;
        case Operation::population_count: output = static_cast<std::uint32_t>(std::popcount(left)); break;
        }
        result.push_integer(output);
        result.push(static_cast<float>(output));
        return result;
    }

    [[nodiscard]] CapabilityResult invoke(const std::span<const float> values,
                                          std::string_view = {}) const override {
        CapabilityResult result{};
        if (values.empty() || !std::isfinite(values[0U]) || values[0U] < 0.0F) {
            result.status = CapabilityStatus::invalid_input;
            return result;
        }
        if (values.size() > 1U && (!std::isfinite(values[1U]) || values[1U] < 0.0F)) {
            result.status = CapabilityStatus::invalid_input;
            return result;
        }
        const auto to_uint32 = [](const float value) noexcept {
            if (!std::isfinite(value) || value <= 0.0F) return std::uint32_t{0U};
            if (static_cast<long double>(value) >=
                static_cast<long double>(std::numeric_limits<std::uint32_t>::max())) {
                return std::numeric_limits<std::uint32_t>::max();
            }
            return static_cast<std::uint32_t>(value);
        };
        const auto left = to_uint32(values[0U]);
        const auto right = values.size() > 1U ? to_uint32(values[1U]) : 0U;
        std::uint32_t output = 0U;
        switch (operation_) {
        case Operation::bit_and: output = left & right; break;
        case Operation::bit_or: output = left | right; break;
        case Operation::bit_xor: output = left ^ right; break;
        case Operation::bit_not: output = ~left; break;
        case Operation::shift_left: output = left << std::min(right, 31U); break;
        case Operation::shift_right: output = left >> std::min(right, 31U); break;
        case Operation::population_count: output = static_cast<std::uint32_t>(std::popcount(left)); break;
        }
        result.push_integer(output);
        result.push(static_cast<float>(output));
        return result;
    }
    [[nodiscard]] float scalar_state() const override { return static_cast<float>(operation_); }
private:
    const Operation operation_;
};

class BinaryEncodingNeuron final : public CapabilityNeuron {
public:
    enum class Operation : std::uint8_t { byte_to_bits, bits_to_byte, character_to_byte, byte_to_character };
    explicit BinaryEncodingNeuron(const std::uint64_t seed) noexcept
        : operation_(static_cast<Operation>(seed % 4U)) {}

    [[nodiscard]] static std::string bits_to_string(const std::uint8_t value) {
        std::string output(8U, '0');
        for (std::size_t bit = 0U; bit < 8U; ++bit) {
            output[bit] = ((value >> (7U - bit)) & 1U) != 0U ? '1' : '0';
        }
        return output;
    }
    [[nodiscard]] static std::optional<std::uint8_t> string_to_bits(const std::string_view bits) noexcept {
        if (bits.empty() || bits.size() > 8U) return std::nullopt;
        std::uint8_t value = 0U;
        for (const char bit : bits) {
            if (bit != '0' && bit != '1') return std::nullopt;
            const std::uint8_t shifted = static_cast<std::uint8_t>(value << 1U);
            const std::uint8_t next_bit = static_cast<std::uint8_t>(bit == '1' ? 1U : 0U);
            value = static_cast<std::uint8_t>(shifted | next_bit);
        }
        return value;
    }
    [[nodiscard]] static std::array<float, 8U> byte_to_bits(const std::uint8_t value) noexcept {
        std::array<float, 8U> output{};
        for (std::size_t bit = 0U; bit < output.size(); ++bit) {
            output[bit] = ((value >> (7U - bit)) & 1U) != 0U ? 1.0F : 0.0F;
        }
        return output;
    }
    [[nodiscard]] static std::optional<std::uint8_t> bits_to_byte(const std::span<const float> bits) noexcept {
        if (bits.size() != 8U) return std::nullopt;
        std::uint8_t output = 0U;
        for (std::size_t bit = 0U; bit < bits.size(); ++bit) {
            if (!std::isfinite(bits[bit])) return std::nullopt;
            output = static_cast<std::uint8_t>(output << 1U);
            if (bits[bit] > 0.5F) output = static_cast<std::uint8_t>(output | 1U);
        }
        return output;
    }
    [[nodiscard]] static std::uint8_t character_to_byte(const char value) noexcept {
        return static_cast<std::uint8_t>(static_cast<unsigned char>(value));
    }
    [[nodiscard]] static char byte_to_character(const std::uint8_t value) noexcept {
        return static_cast<char>(value);
    }
    [[nodiscard]] CapabilityResult invoke(const std::span<const float> values,
                                          const std::string_view text = {}) const override {
        CapabilityResult result{};
        if (operation_ == Operation::bits_to_byte) {
            const auto decoded = bits_to_byte(values);
            if (!decoded) { result.status = CapabilityStatus::invalid_input; } else { result.push(static_cast<float>(*decoded)); }
        } else if (operation_ == Operation::byte_to_bits) {
            if (values.empty() || !std::isfinite(values[0U]) || values[0U] < 0.0F || values[0U] > 255.0F) { result.status = CapabilityStatus::invalid_input; }
            else { for (const float bit : byte_to_bits(static_cast<std::uint8_t>(values[0U]))) result.push(bit); }
        } else if (operation_ == Operation::character_to_byte) {
            if (text.empty()) { result.status = CapabilityStatus::invalid_input; } else { result.push(static_cast<float>(character_to_byte(text.front()))); }
        } else {
            if (values.empty() || !std::isfinite(values[0U]) || values[0U] < 0.0F || values[0U] > 255.0F) { result.status = CapabilityStatus::invalid_input; }
            else { result.push(static_cast<float>(static_cast<unsigned char>(static_cast<std::uint8_t>(values[0U])))); }
        }
        return result;
    }
    [[nodiscard]] float scalar_state() const override { return static_cast<float>(operation_); }
private:
    const Operation operation_;
};

class ComparisonNeuron final : public CapabilityNeuron {
public:
    enum class Operation : std::uint8_t { less_than, equal_with_epsilon, greater_than, select };
    explicit ComparisonNeuron(const std::uint64_t seed) noexcept
        : operation_(static_cast<Operation>(seed % 4U)) {}
    [[nodiscard]] CapabilityResult invoke(const std::span<const float> values,
                                          std::string_view = {}) const override {
        CapabilityResult result{};
        if (values.size() < 2U || !std::isfinite(values[0U]) || !std::isfinite(values[1U])) { result.status = CapabilityStatus::invalid_input; return result; }
        switch (operation_) {
        case Operation::less_than: result.push(values[0U] < values[1U] ? 1.0F : 0.0F); break;
        case Operation::equal_with_epsilon: result.push(std::fabs(values[0U] - values[1U]) <= 1.0e-6F ? 1.0F : 0.0F); break;
        case Operation::greater_than: result.push(values[0U] > values[1U] ? 1.0F : 0.0F); break;
        case Operation::select:
            if (values.size() < 3U) { result.status = CapabilityStatus::invalid_input; }
            else { result.push(values[0U] > 0.0F ? values[1U] : values[2U]); }
            break;
        }
        return result;
    }
    [[nodiscard]] float scalar_state() const override { return static_cast<float>(operation_); }
private:
    const Operation operation_;
};

struct StaticMemoryEntry final { std::string_view key; std::string_view category; std::string_view value; };
class StaticMemoryNeuron final : public CapabilityNeuron {
public:
    explicit StaticMemoryNeuron(std::uint64_t) noexcept {}
    [[nodiscard]] static std::span<const StaticMemoryEntry> entries() noexcept {
        static constexpr std::array<StaticMemoryEntry, 10U> library{{
            {"pi", "math", "Circle ratio; approximately 3.141592653589793."},
            {"e", "math", "Natural logarithm base; approximately 2.718281828459045."},
            {"vector dot", "geometry", "Dot product measures directional alignment."},
            {"raycast", "geometry", "Ray intersection returns the nearest non-negative distance."},
            {"rms", "signal", "Root mean square measures signal energy."},
            {"bfs", "algorithm", "Breadth-first search finds a shortest unweighted grid path."},
            {"sorting", "algorithm", "Stable sort preserves equal-element order."},
            {"overflow", "safety", "Saturating count clamps instead of wrapping."},
            {"memory", "agent", "Persistent memory access is opt-in and bounded."},
            {"timer", "system", "Monotonic elapsed time is unaffected by wall-clock changes."},
        }};
        return library;
    }
    [[nodiscard]] std::vector<StaticMemoryEntry> search(const std::string_view query, const std::size_t maximum_results=8U) const {
        std::vector<StaticMemoryEntry> matches; if(query.empty() || maximum_results == 0U) return matches;
        std::string needle(query); for(char& c:needle) if(c>='A'&&c<='Z') c=static_cast<char>(c-'A'+'a');
        for (const StaticMemoryEntry& entry : entries()) { std::string haystack(entry.key); haystack.push_back(' '); haystack.append(entry.category); for(char& c:haystack) if(c>='A'&&c<='Z') c=static_cast<char>(c-'A'+'a'); if(haystack.find(needle)!=std::string::npos) { matches.push_back(entry); if(matches.size()>=maximum_results) break; } }
        return matches;
    }
    [[nodiscard]] CapabilityResult invoke(std::span<const float>, const std::string_view text = {}) const override {
        CapabilityResult result{};
        const auto matches = search(text);
        if (matches.empty()) { result.status = CapabilityStatus::no_match; return result; }
        result.push(static_cast<float>(matches.size()));
        return result;
    }
    [[nodiscard]] float scalar_state() const override { return static_cast<float>(entries().size()); }
};

// Algorithms remain available, but outside the neuron bank. They allocate
// and can take O(n log n) or O(grid) time, so invoking them during every pass
// would be the wrong trade-off. An agent/tool layer may call this library.
class AlgorithmLibrary final {
public:
    [[nodiscard]] static std::vector<float> stable_sort(std::span<const float> values) { std::vector<float> result(values.begin(),values.end()); std::stable_sort(result.begin(),result.end()); return result; }
    [[nodiscard]] static std::optional<std::size_t> binary_search(std::span<const float> sorted, const float target) noexcept { const auto it=std::lower_bound(sorted.begin(),sorted.end(),target); return it!=sorted.end()&&*it==target?std::optional<std::size_t>(static_cast<std::size_t>(it-sorted.begin())):std::nullopt; }
    [[nodiscard]] static std::vector<std::array<std::size_t,2U>> grid_path(const std::size_t width, const std::size_t height, const std::span<const bool> blocked, const std::array<std::size_t,2U> start, const std::array<std::size_t,2U> goal) {
        if(width==0U||height==0U||width>64U||height>64U||blocked.size()!=width*height||start[0U]>=width||start[1U]>=height||goal[0U]>=width||goal[1U]>=height) return {};
        const auto index=[width](const std::size_t x,const std::size_t y){return y*width+x;}; if(blocked[index(start[0U],start[1U])]||blocked[index(goal[0U],goal[1U])]) return {};
        const std::size_t none=std::numeric_limits<std::size_t>::max(); std::vector<std::size_t> parent(width*height,none); std::deque<std::size_t> queue; queue.push_back(index(start[0U],start[1U])); parent[queue.front()]=queue.front();
        constexpr std::array<std::array<int,2U>,4U> directions{{{{1,0}},{{-1,0}},{{0,1}},{{0,-1}}}};
        while(!queue.empty()&&parent[index(goal[0U],goal[1U])]==none) { const std::size_t current=queue.front();queue.pop_front();const std::size_t x=current%width,y=current/width; for(const auto direction:directions){const int nx=static_cast<int>(x)+direction[0U],ny=static_cast<int>(y)+direction[1U];if(nx<0||ny<0||static_cast<std::size_t>(nx)>=width||static_cast<std::size_t>(ny)>=height)continue;const std::size_t next=index(static_cast<std::size_t>(nx),static_cast<std::size_t>(ny));if(!blocked[next]&&parent[next]==none){parent[next]=current;queue.push_back(next);}} }
        const std::size_t finish=index(goal[0U],goal[1U]); if(parent[finish]==none)return {}; std::vector<std::array<std::size_t,2U>> path; for(std::size_t at=finish;;at=parent[at]){path.push_back({at%width,at/width});if(at==parent[at])break;} std::reverse(path.begin(),path.end());return path;
    }
};

struct FunctionalNeuronDescriptor final {
    CapabilityId id{0U};
    std::string_view name;
    std::string_view category;
    std::string_view summary;
    bool hot_path{false};
};

[[nodiscard]] inline std::span<const FunctionalNeuronDescriptor> functional_neuron_catalog() noexcept {
    static constexpr std::array<FunctionalNeuronDescriptor, 17U> catalog{{
        {1U, "calculator", "math", "add, subtract, multiply, safe divide", true},
        {2U, "logic_gate", "logic", "AND, OR, XOR, NAND", true},
        {3U, "color_transform", "graphics", "bounded RGB transform", false},
        {4U, "geometry_transform", "geometry", "basic Z-axis rotation", false},
        {5U, "audio_processing", "audio", "clip, high-pass, ring modulation, mix", false},
        {6U, "string_manipulation", "text", "ASCII case, trim, length, stable hash", false},
        {7U, "math_function", "math", "safe arithmetic, trig, log, exp, rounding", false},
        {8U, "spatial_transform", "3d", "dot, distance, area, volume, projection", false},
        {9U, "raycast", "3d", "ray-plane and ray-sphere intersection", false},
        {10U, "coordinate", "3d", "polar and spherical coordinate conversion", true},
        {11U, "signal_analysis", "dsp", "linear peak, RMS, mean, zero-crossing analysis", false},
        {12U, "timer", "system", "monotonic elapsed-time query", false},
        {13U, "counter", "safety", "checked saturating unsigned counting", true},
        {14U, "static_memory", "memory", "read-only bounded fact-list search", false},
        {15U, "bitwise", "binary", "AND, OR, XOR, NOT, shifts, population count", true},
        {16U, "binary_encoding", "binary", "byte, bit-vector, ASCII character conversion", true},
        {17U, "comparison", "logic", "comparison, epsilon equality, conditional select", true},
    }};
    return catalog;
}

// This is the narrow ABI between a learned router and the immutable library.
// It creates only a lightweight stack adapter for the selected call. Thus no
// virtual scan, allocation, string parsing, or expensive work occurs until a
// router intentionally dispatches a nonzero capability id.
class CapabilityRegistry final {
public:
    [[nodiscard]] static CapabilityResult dispatch(const CapabilityCall& call,
                                                   const std::string_view text = {}) {
        const auto values = call.values();
        switch (call.id) {
        case 1U: {
            CalculatorNeuron neuron(call.variant);
            CapabilityResult result{};
            result.push(neuron.scalar_evaluate(values.empty() ? 0.0F : values[0U],
                                                values.size() > 1U ? values[1U] : 0.0F));
            return result;
        }
        case 2U: {
            LogicGateNeuron neuron(call.variant);
            CapabilityResult result{};
            result.push(neuron.scalar_evaluate(values.empty() ? 0.0F : values[0U],
                                                values.size() > 1U ? values[1U] : 0.0F));
            return result;
        }
        case 3U: {
            if (values.size() < 3U) return {.status = CapabilityStatus::invalid_input};
            const auto output = ColorTransformNeuron(call.variant).transform(
                {values[0U], values[1U], values[2U]});
            CapabilityResult result{};
            for (const float value : output) result.push(value);
            return result;
        }
        case 4U: {
            CapabilityResult result{};
            result.push(GeometryTransformNeuron(call.variant).scalar_evaluate(
                values.empty() ? 0.0F : values[0U], values.size() > 1U ? values[1U] : 0.0F));
            return result;
        }
        case 5U: {
            CapabilityResult result{};
            result.push(AudioProcessingNeuron(call.variant).scalar_evaluate(
                values.empty() ? 0.0F : values[0U], values.size() > 1U ? values[1U] : 0.0F));
            return result;
        }
        case 6U: return StringManipulationNeuron(call.variant).invoke(values, text);
        case 7U: return MathFunctionNeuron(call.variant).invoke(values, text);
        case 8U: return SpatialTransformNeuron(call.variant).invoke(values, text);
        case 9U: return RaycastNeuron(call.variant).invoke(values, text);
        case 10U: return CoordinateNeuron(call.variant).invoke(values, text);
        case 11U: return SignalAnalysisNeuron(call.variant).invoke(values, text);
        case 12U: {
            static const TimerNeuron timer(0U);
            return timer.invoke(values, text);
        }
        case 13U:
            return call.integer_count > 0U
                ? CounterNeuron(call.variant).invoke_integers(call.integers())
                : CounterNeuron(call.variant).invoke(values, text);
        case 14U: return StaticMemoryNeuron(call.variant).invoke(values, text);
        case 15U:
            return call.integer_count > 0U
                ? BitwiseNeuron(call.variant).invoke_integers(call.integers())
                : BitwiseNeuron(call.variant).invoke(values, text);
        case 16U: return BinaryEncodingNeuron(call.variant).invoke(values, text);
        case 17U: return ComparisonNeuron(call.variant).invoke(values, text);
        default: return {.status = CapabilityStatus::invalid_input};
        }
    }
};

}  // namespace agentari::neuron
