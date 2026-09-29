#include "agentari/MemoryNeurons.hpp"

#include <limits>

namespace agentari::memory {
namespace {

bool bounded_text_bytes(const MemoryRecord& record, const std::size_t maximum) noexcept {
    if (record.key.size() > maximum) {
        return false;
    }
    std::size_t remaining = maximum - record.key.size();
    if (record.value.size() > remaining) {
        return false;
    }
    remaining -= record.value.size();
    return record.source.size() <= remaining;
}

}  // namespace

MemoryReadNeuron::MemoryReadNeuron(MemoryDatabase& database, MemoryNeuronConfig config)
    : database_(database), config_(config) {}

MemoryReadResult MemoryReadNeuron::read(const std::string_view query,
                                        const std::optional<MemoryScope> scope) const {
    MemoryReadResult result;
    if (!config_.enabled || !database_.enabled()) {
        result.status = MemoryNeuronStatus::disabled;
        result.message = "memory neurons are disabled";
        return result;
    }
    if (query.size() > config_.maximum_query_bytes) {
        result.status = MemoryNeuronStatus::invalid;
        result.message = "memory query exceeds its configured byte bound";
        return result;
    }
    if (!database_.healthy()) {
        result.status = MemoryNeuronStatus::unavailable;
        result.message = database_.status_message();
        return result;
    }
    MemoryQuery memory_query;
    memory_query.text = std::string(query);
    memory_query.scope = scope;
    memory_query.max_results = config_.maximum_results;
    result.records = database_.query(memory_query);
    result.status = result.records.empty() ? MemoryNeuronStatus::empty
                                           : MemoryNeuronStatus::success;
    result.message = result.records.empty() ? "no matching memory records" : "memory read ok";
    return result;
}

float MemoryReadNeuron::scalar_forward(const float input, const float feedback) {
    (void)feedback;
    return input;
}

float MemoryReadNeuron::scalar_learn(const float input, const float target,
                                     const float learning_rate, const float feedback) {
    (void)target;
    (void)learning_rate;
    return scalar_forward(input, feedback);
}

float MemoryReadNeuron::scalar_evaluate(const float input, const float feedback) const {
    (void)feedback;
    return input;
}

float MemoryReadNeuron::scalar_state() const {
    return config_.enabled && database_.enabled() ? 1.0F : 0.0F;
}

MemoryWriteNeuron::MemoryWriteNeuron(MemoryDatabase& database, MemoryNeuronConfig config)
    : database_(database), config_(config) {}

MemoryWriteResult MemoryWriteNeuron::write(MemoryRecord record) const {
    MemoryWriteResult result;
    if (!config_.enabled || !database_.enabled()) {
        result.status = MemoryNeuronStatus::disabled;
        result.message = "memory neurons are disabled";
        return result;
    }
    if (!bounded_text_bytes(record, config_.maximum_write_bytes)) {
        result.status = MemoryNeuronStatus::invalid;
        result.message = "memory write exceeds its configured byte bound";
        return result;
    }
    if (!database_.healthy()) {
        result.status = MemoryNeuronStatus::unavailable;
        result.message = database_.status_message();
        return result;
    }
    std::string error;
    if (!database_.append(record, error)) {
        result.status = MemoryNeuronStatus::error;
        result.message = std::move(error);
        return result;
    }
    result.status = MemoryNeuronStatus::success;
    result.message = "memory write ok";
    result.record = std::move(record);
    return result;
}

float MemoryWriteNeuron::scalar_forward(const float input, const float feedback) {
    (void)feedback;
    return input;
}

float MemoryWriteNeuron::scalar_learn(const float input, const float target,
                                      const float learning_rate, const float feedback) {
    (void)target;
    (void)learning_rate;
    return scalar_forward(input, feedback);
}

float MemoryWriteNeuron::scalar_evaluate(const float input, const float feedback) const {
    (void)feedback;
    return input;
}

float MemoryWriteNeuron::scalar_state() const {
    return config_.enabled && database_.enabled() && database_.writable() ? 1.0F : 0.0F;
}

}  // namespace agentari::memory
