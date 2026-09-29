#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace agentari::retrieval {

struct RagHit final {
    std::string source;
    std::uint64_t source_offset{0U};
    std::string text;
    std::size_t score{0U};
};

// Append-only local retrieval memory. Every indexed chunk is retained exactly
// with source and byte offset; token postings are only a replaceable steering
// index and never replace the raw bytes.
class LosslessRagStore final {
public:
    explicit LosslessRagStore(std::filesystem::path path,
                              std::size_t maximum_loaded_chunks = 250000U);

    [[nodiscard]] bool healthy() const noexcept;
    [[nodiscard]] const std::string& error() const noexcept;
    [[nodiscard]] std::size_t chunk_count() const noexcept;
    [[nodiscard]] const std::filesystem::path& path() const noexcept;

    bool append(std::string_view source,
                std::uint64_t source_offset,
                std::string_view exact_text);
    [[nodiscard]] std::vector<RagHit> query(std::string_view text,
                                            std::size_t maximum_hits = 4U) const;
    [[nodiscard]] std::string context(std::string_view text,
                                      std::size_t byte_budget,
                                      std::size_t maximum_hits = 4U) const;

private:
    struct Chunk final {
        std::string source;
        std::uint64_t source_offset{0U};
        std::uint64_t text_file_offset{0U};
        std::uint64_t text_size{0U};
    };

    std::filesystem::path path_;
    std::size_t maximum_loaded_chunks_{0U};
    bool healthy_{true};
    std::string error_;
    std::vector<Chunk> chunks_;
    std::unordered_map<std::string, std::vector<std::size_t>> postings_;
    std::unordered_set<std::string> identities_;

    bool load();
    void index_chunk(std::size_t index, std::string_view exact_text);
    [[nodiscard]] std::string read_chunk_text(const Chunk& chunk) const;
    [[nodiscard]] static std::vector<std::string> terms(std::string_view text);
    [[nodiscard]] static std::string identity(std::string_view source,
                                               std::uint64_t source_offset);
};

}  // namespace agentari::retrieval
