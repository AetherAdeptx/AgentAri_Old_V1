#pragma once

#include "agentari/MemoryDatabase.hpp"
#include "agentari/Neuron.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace agentari::memory {

enum class MemoryNeuronStatus : std::uint8_t {
    success,
    empty,
    disabled,
    invalid,
    unavailable,
    error,
};

struct MemoryNeuronConfig final {
    bool enabled{false};
    std::size_t maximum_query_bytes{1024U};
    std::size_t maximum_results{8U};
    std::size_t maximum_write_bytes{1024U * 1024U};
};

struct MemoryReadResult final {
    MemoryNeuronStatus status{MemoryNeuronStatus::disabled};
    std::vector<MemoryRecord> records;
    std::string message;
};

struct MemoryWriteResult final {
    MemoryNeuronStatus status{MemoryNeuronStatus::disabled};
    std::optional<MemoryRecord> record;
    std::string message;
};

// Capability neurons are immutable adapters. Their memory operation is
// explicit and bounded; scalar_forward intentionally remains a transparent
// pass-through so placing one in a heterogeneous network cannot silently
// perform I/O during an ordinary neural forward pass.
class MemoryReadNeuron final : public agentari::neuron::Neuron {
public:
    MemoryReadNeuron(MemoryDatabase& database, MemoryNeuronConfig config = {});

    [[nodiscard]] static constexpr bool immutable() noexcept { return true; }

    [[nodiscard]] MemoryReadResult read(
        std::string_view query,
        std::optional<MemoryScope> scope = std::nullopt) const;

    float scalar_forward(float input, float feedback = 0.0F) override;
    float scalar_learn(float input, float target, float learning_rate,
                       float feedback = 0.0F) override;
    [[nodiscard]] float scalar_evaluate(float input,
                                        float feedback = 0.0F) const override;
    [[nodiscard]] float scalar_state() const override;

private:
    MemoryDatabase& database_;
    const MemoryNeuronConfig config_;
};

class MemoryWriteNeuron final : public agentari::neuron::Neuron {
public:
    MemoryWriteNeuron(MemoryDatabase& database, MemoryNeuronConfig config = {});

    [[nodiscard]] static constexpr bool immutable() noexcept { return true; }

    [[nodiscard]] MemoryWriteResult write(MemoryRecord record) const;

    float scalar_forward(float input, float feedback = 0.0F) override;
    float scalar_learn(float input, float target, float learning_rate,
                       float feedback = 0.0F) override;
    [[nodiscard]] float scalar_evaluate(float input,
                                        float feedback = 0.0F) const override;
    [[nodiscard]] float scalar_state() const override;

private:
    MemoryDatabase& database_;
    const MemoryNeuronConfig config_;
};

}  // namespace agentari::memory
