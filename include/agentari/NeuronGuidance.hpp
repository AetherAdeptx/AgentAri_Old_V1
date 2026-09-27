#pragma once

#include "agentari/NeuronMix.hpp"
#include "agentari/Tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace agentari::neuron {

// A deliberately small bridge between the heterogeneous scalar-neuron
// experiment and the differentiable Transformer. It is disabled by default.
// The bridge produces a detached residual, which makes its influence
// inspectable without pretending that arbitrary user-defined C++ neurons are
// automatically differentiable.
struct NeuronGuidanceConfig {
    std::size_t neuron_count{0U};
    float scale{0.01F};
    std::uint64_t seed{0xA17E'BEEF'ACE0'0001ULL};
    NeuronMixConfig mix{};
};

class NeuronGuidance {
public:
    NeuronGuidance(std::size_t model_dimension, NeuronGuidanceConfig config);

    [[nodiscard]] agentari::nn::Tensor forward(
        const agentari::nn::Tensor& hidden) const;

    // This is an explicit online-learning hook for later experiments. It is
    // not called by ordinary Transformer backpropagation because the generic
    // Neuron interface has no universal tensor-gradient contract.
    void observe(const agentari::nn::Tensor& hidden,
                 float learning_signal,
                 float learning_rate);

    [[nodiscard]] std::size_t neuron_count() const noexcept;
    [[nodiscard]] std::size_t model_dimension() const noexcept;
    [[nodiscard]] float scale() const noexcept;

private:
    struct Unit {
        std::unique_ptr<Neuron> neuron;
        std::vector<float> input_projection;
        std::vector<float> output_projection;
    };

    std::size_t model_dimension_;
    float scale_;
    std::vector<Unit> units_;
};

}  // namespace agentari::neuron
