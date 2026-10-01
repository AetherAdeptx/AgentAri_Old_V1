#pragma once

#include "agentari/PersistenceConfig.hpp"

#include <chrono>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <string>
#include <string_view>

namespace agentari::model {

inline std::string utc_timestamp() {
    const std::time_t now = std::chrono::system_clock::to_time_t(
        std::chrono::system_clock::now());
    std::tm calendar{};
#if defined(_WIN32)
    (void)::gmtime_s(&calendar, &now);
#else
    (void)::gmtime_r(&now, &calendar);
#endif
    std::ostringstream output;
    output << std::put_time(&calendar, "%Y-%m-%dT%H:%M:%SZ");
    return output.str();
}

inline std::string value_or(const config::Values& values,
                            const std::string_view key,
                            const std::string_view fallback = {}) {
    const auto found = values.find(std::string(key));
    return found == values.end() ? std::string(fallback) : found->second;
}

inline void initialize_metadata(config::Values& values,
                                const std::string_view model_name,
                                const std::string_view profile,
                                const std::filesystem::path& checkpoint) {
    const std::string now = utc_timestamp();
    values["metadata_version"] = "1";
    values["model_id"] = std::string(model_name);
    values["model_kind"] = "byte_transformer";
    values["description"] = "AgentAri byte Transformer profile " + std::string(profile);
    if (values.find("created_at") == values.end()) {
        values["created_at"] = now;
    }
    if (values.find("last_used_at") == values.end()) {
        values["last_used_at"] = "never";
    }
    values["last_modified_at"] = now;
    if (values.find("last_checkpoint_at") == values.end()) {
        values["last_checkpoint_at"] = "never";
    }
    if (values.find("training_passes") == values.end()) {
        values["training_passes"] = "0";
    }
    if (values.find("optimizer_updates") == values.end()) {
        values["optimizer_updates"] = "0";
    }
    if (values.find("training_tokens") == values.end()) {
        values["training_tokens"] = "0";
    }
    if (values.find("checkpoint_count") == values.end()) {
        values["checkpoint_count"] = "0";
    }
    if (!checkpoint.empty()) {
        values["checkpoint"] = checkpoint.string();
    }
    if (values.find("status") == values.end()) {
        values["status"] = "uninitialized";
    }
}

inline void mark_used(config::Values& values) {
    values["last_used_at"] = utc_timestamp();
}

inline void record_checkpoint(config::Values& values,
                              const std::uint64_t training_passes,
                              const std::uint64_t optimizer_updates,
                              const std::uint64_t training_tokens,
                              const std::uint64_t checkpoint_count) {
    values["training_passes"] = std::to_string(training_passes);
    values["optimizer_updates"] = std::to_string(optimizer_updates);
    values["training_tokens"] = std::to_string(training_tokens);
    values["checkpoint_count"] = std::to_string(checkpoint_count);
    values["last_checkpoint_at"] = utc_timestamp();
    values["last_modified_at"] = values["last_checkpoint_at"];
    values["status"] = "trained";
}

}  // namespace agentari::model
