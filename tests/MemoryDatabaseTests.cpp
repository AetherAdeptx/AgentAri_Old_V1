#include "agentari/MemoryDatabase.hpp"
#include "agentari/MemoryNeurons.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace {

void require(const bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

std::filesystem::path test_path(const std::string& name) {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    return std::filesystem::temp_directory_path() /
           ("agentari-memory-" + name + "-" + std::to_string(stamp) + ".db");
}

agentari::memory::MemoryRecord sample_record() {
    return agentari::memory::MemoryRecord{
        .kind = agentari::memory::MemoryRecordKind::note,
        .scope = agentari::memory::MemoryScope::chat,
        .key = "exact\tkey",
        .value = "lossless value\nwith a second line and binary-ish: \x01",
        .source = "unit-test/source.txt",
    };
}

void disabled_memory_is_a_noop() {
    const std::filesystem::path path = test_path("disabled");
    std::error_code cleanup_error;
    std::filesystem::remove(path, cleanup_error);
    agentari::memory::MemoryDatabase database(path);
    std::string error;
    require(database.load(error), "disabled memory database failed to load");
    auto record = sample_record();
    require(!database.append(record, error), "disabled database accepted a write");
    require(database.query({.text = "lossless", .scope = std::nullopt,
                            .include_global = true, .max_results = 4U}).empty(),
            "disabled database returned records");
    require(!std::filesystem::exists(path), "disabled database touched its file");

    agentari::memory::MemoryReadNeuron reader(database);
    agentari::memory::MemoryWriteNeuron writer(database);
    require(agentari::memory::MemoryReadNeuron::immutable() &&
                agentari::memory::MemoryWriteNeuron::immutable(),
            "memory capability neurons are not marked immutable");
    require(reader.read("lossless").status == agentari::memory::MemoryNeuronStatus::disabled,
            "disabled read neuron was not denied");
    require(writer.write(sample_record()).status ==
                agentari::memory::MemoryNeuronStatus::disabled,
            "disabled write neuron was not denied");
}

void database_round_trips_exact_records_and_scopes() {
    const std::filesystem::path path = test_path("round-trip");
    std::error_code cleanup_error;
    std::filesystem::remove(path, cleanup_error);
    agentari::memory::MemoryDatabaseConfig config;
    config.enabled = true;
    config.maximum_records = 8U;
    agentari::memory::MemoryDatabase database(path, config);
    std::string error;
    require(database.load(error), "enabled database failed to load");
    auto first = sample_record();
    require(database.append(first, error), "first memory append failed: " + error);
    auto global = sample_record();
    global.scope = agentari::memory::MemoryScope::global;
    global.key = "global knowledge";
    require(database.append(global, error), "global memory append failed: " + error);
    require(first.id == 1U && first.timestamp_ms != 0U,
            "database did not assign stable metadata");

    agentari::memory::MemoryDatabase reopened(path, config);
    require(reopened.load(error), "reopened database failed to load: " + error);
    const auto exact = reopened.get(first.id);
    require(exact.has_value(), "round-tripped record could not be addressed");
    require(exact->key == first.key && exact->value == first.value &&
                exact->source == first.source && exact->scope == first.scope,
            "round-trip changed exact record bytes");
    const auto scoped = reopened.query({.text = "knowledge",
                                        .scope = agentari::memory::MemoryScope::chat,
                                        .include_global = true,
                                        .max_results = 4U});
    require(scoped.size() == 1U && scoped.front().scope == agentari::memory::MemoryScope::global,
            "scope query did not include global memory correctly");
    const auto hidden_global = reopened.query({.text = "knowledge",
                                               .scope = agentari::memory::MemoryScope::chat,
                                               .include_global = false,
                                               .max_results = 4U});
    require(hidden_global.empty(), "scope query leaked global memory when disabled");

    agentari::memory::MemoryReadNeuron reader(reopened,
                                               agentari::memory::MemoryNeuronConfig{
                                                   .enabled = true, .maximum_results = 4U});
    const auto read = reader.read("lossless", agentari::memory::MemoryScope::chat);
    require(read.status == agentari::memory::MemoryNeuronStatus::success && read.records.size() == 2U,
            "enabled read neuron did not query exact records: status=" +
                std::to_string(static_cast<unsigned int>(read.status)) +
                " records=" + std::to_string(read.records.size()) +
                " message=" + read.message);
    std::filesystem::remove(path, cleanup_error);
}

void bounds_and_recovery_are_safe() {
    const std::filesystem::path path = test_path("recovery");
    std::error_code cleanup_error;
    std::filesystem::remove(path, cleanup_error);
    agentari::memory::MemoryDatabaseConfig config;
    config.enabled = true;
    config.maximum_records = 4U;
    config.maximum_record_bytes = 64U;
    agentari::memory::MemoryDatabase database(path, config);
    std::string error;
    require(database.load(error), "bounded database failed to load");
    auto record = sample_record();
    require(!database.append(record, error), "oversized record bypassed database bound");

    config.maximum_record_bytes = 512U;
    agentari::memory::MemoryDatabase writable(path, config);
    require(writable.load(error), "recovery database failed to load");
    auto complete = sample_record();
    complete.value = "complete record";
    require(writable.append(complete, error), "complete append failed");
    {
        std::ofstream tail(path, std::ios::binary | std::ios::app);
        tail.put('\x03');
        tail.put('\x00');
    }
    agentari::memory::MemoryDatabase recovered(path, config);
    require(recovered.load(error), "truncated tail was treated as fatal corruption");
    require(recovered.size() == 1U && recovered.recovered_truncated_tail(),
            "database did not preserve complete records before truncated tail");

    agentari::memory::MemoryWriteNeuron writer(
        recovered, agentari::memory::MemoryNeuronConfig{.enabled = true});
    auto next = sample_record();
    next.value = "after recovery";
    const auto write = writer.write(next);
    require(write.status == agentari::memory::MemoryNeuronStatus::success &&
                write.record.has_value() && write.record->id == 2U,
            "write neuron could not append after tail recovery");
    agentari::memory::MemoryDatabase repaired(path, config);
    require(repaired.load(error) && repaired.size() == 2U && !repaired.recovered_truncated_tail(),
            "recovery append did not install a clean journal");
    std::filesystem::remove(path, cleanup_error);
}

}  // namespace

int main() {
    try {
        disabled_memory_is_a_noop();
        database_round_trips_exact_records_and_scopes();
        bounds_and_recovery_are_safe();
        return 0;
    } catch (const std::exception& exception) {
        std::fprintf(stderr, "memory database test failed: %s\n", exception.what());
        return 1;
    }
}
