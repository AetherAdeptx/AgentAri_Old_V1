#include "agentari/NeuronGuidance.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace agentari::neuron {
namespace {

std::uint64_t mix_seed(std::uint64_t seed, std::uint64_t salt) {
    std::uint64_t value = seed + salt + 0x9E37'79B9'7F4A'7C15ULL;
    value = (value ^ (value >> 30U)) * 0xBF58'476D'1CE4'E5B9ULL;
    value = (value ^ (value >> 27U)) * 0x94D0'49BB'1331'11EBULL;
    return value ^ (value >> 31U);
}

float unit_random(std::uint64_t& state) {
    state = mix_seed(state, 0xD1CE'B00C'5EED'0001ULL);
    const std::uint32_t bits = static_cast<std::uint32_t>(state >> 32U);
    const float normalized = static_cast<float>(bits) /
                             static_cast<float>(std::numeric_limits<std::uint32_t>::max());
    return normalized * 2.0F - 1.0F;
}

std::unique_ptr<Neuron> make_neuron(const NeuronMixEntry& entry,
                                    std::uint64_t seed) {
    if (entry.factory) {
        return entry.factory(seed);
    }
    if (const NeuronFactory builtin = builtin_neuron_factory(entry.type)) {
        return builtin(seed);
    }
    // The base object is intentionally a valid transparent fallback for a
    // custom descriptor that has not supplied a factory yet.
    return std::make_unique<Neuron>();
}

}  // namespace

NeuronGuidance::NeuronGuidance(const std::size_t model_dimension,
                               NeuronGuidanceConfig config)
    : model_dimension_(model_dimension),
      scale_(config.scale),
      units_() {
    if (model_dimension_ == 0U) {
        throw std::invalid_argument("neuron guidance requires a non-zero model dimension");
    }
    if (!(scale_ >= 0.0F) || !std::isfinite(scale_)) {
        throw std::invalid_argument("neuron guidance scale must be finite and non-negative");
    }
    if (config.neuron_count == 0U) {
        return;
    }

    if (config.mix.entry_count == 0U) {
        config.mix.add_percentage(NeuronType::modern_gated, 100.0F);
    }
    config.mix.validate(true);
    const NeuronMixAllocation allocation = config.mix.allocate(config.neuron_count);
    if (allocation.assigned_neurons != config.neuron_count ||
        allocation.unassigned_neurons != 0U) {
        throw std::invalid_argument("neuron guidance mix did not allocate every requested neuron");
    }

    units_.reserve(config.neuron_count);
    const float inverse_root_dimension =
        1.0F / std::sqrt(static_cast<float>(model_dimension_));
    std::size_t created = 0U;
    for (std::size_t entry_index = 0U; entry_index < allocation.entry_count; ++entry_index) {
        const std::size_t count = allocation.entries[entry_index].neuron_count;
        const NeuronMixEntry& entry = config.mix.entries[entry_index];
        for (std::size_t local_index = 0U; local_index < count; ++local_index) {
            const std::uint64_t neuron_seed = mix_seed(
                config.seed,
                static_cast<std::uint64_t>(created + 1U) * 0x1000003DULL +
                    static_cast<std::uint64_t>(entry_index));
            Unit unit;
            unit.neuron = make_neuron(entry, neuron_seed);
            unit.input_projection.assign(model_dimension_, 0.0F);
            unit.output_projection.assign(model_dimension_, 0.0F);
            if (unit.neuron == nullptr) {
                throw std::invalid_argument("neuron factory returned a null neuron");
            }
            std::uint64_t random_state = neuron_seed;
            for (std::size_t dimension = 0U; dimension < model_dimension_; ++dimension) {
                unit.input_projection[dimension] = unit_random(random_state) *
                                                   inverse_root_dimension;
                unit.output_projection[dimension] = unit_random(random_state) *
                                                    inverse_root_dimension;
            }
            units_.push_back(std::move(unit));
            ++created;
        }
    }
}

agentari::nn::Tensor NeuronGuidance::forward(
    const agentari::nn::Tensor& hidden) const {
    if (hidden.ndim() != 2U || hidden.shape()[1] != model_dimension_) {
        throw std::invalid_argument("neuron guidance expects [sequence, model_dimension] hidden states");
    }
    std::vector<float> residual(hidden.numel(), 0.0F);
    if (units_.empty() || scale_ == 0.0F) {
        return agentari::nn::Tensor(hidden.shape(), std::move(residual), false);
    }

    const float unit_scale = scale_ /
                             std::sqrt(static_cast<float>(units_.size()));
    const auto& values = hidden.values();
    for (std::size_t row = 0U; row < hidden.shape()[0]; ++row) {
        for (const Unit& unit : units_) {
            float activation = 0.0F;
            for (std::size_t dimension = 0U; dimension < model_dimension_; ++dimension) {
                activation += values[row * model_dimension_ + dimension] *
                              unit.input_projection[dimension];
            }
            const float response = unit.neuron->scalar_evaluate(activation);
            for (std::size_t dimension = 0U; dimension < model_dimension_; ++dimension) {
                residual[row * model_dimension_ + dimension] +=
                    std::tanh(response) * unit.output_projection[dimension] * unit_scale;
            }
        }
    }
    return agentari::nn::Tensor(hidden.shape(), std::move(residual), false);
}

void NeuronGuidance::observe(const agentari::nn::Tensor& hidden,
                             const float learning_signal,
                             const float learning_rate) {
    if (hidden.ndim() != 2U || hidden.shape()[1] != model_dimension_) {
        throw std::invalid_argument("neuron guidance expects [sequence, model_dimension] hidden states");
    }
    if (!(learning_rate >= 0.0F) || !std::isfinite(learning_rate) ||
        !std::isfinite(learning_signal)) {
        throw std::invalid_argument("neuron guidance observation values must be finite");
    }
    if (units_.empty() || learning_rate == 0.0F) {
        return;
    }

    const auto& values = hidden.values();
    for (std::size_t row = 0U; row < hidden.shape()[0]; ++row) {
        for (Unit& unit : units_) {
            float activation = 0.0F;
            for (std::size_t dimension = 0U; dimension < model_dimension_; ++dimension) {
                activation += values[row * model_dimension_ + dimension] *
                              unit.input_projection[dimension];
            }
            const float target = std::clamp(learning_signal, -1.0F, 1.0F);
            (void)unit.neuron->scalar_learn(activation, target, learning_rate,
                                            learning_signal);
        }
    }
}

std::size_t NeuronGuidance::neuron_count() const noexcept {
    return units_.size();
}

std::size_t NeuronGuidance::model_dimension() const noexcept {
    return model_dimension_;
}

float NeuronGuidance::scale() const noexcept {
    return scale_;
}

}  // namespace agentari::neuron
