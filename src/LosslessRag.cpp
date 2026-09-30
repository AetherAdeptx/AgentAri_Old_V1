#include "agentari/LosslessRag.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace agentari::retrieval {
namespace {

constexpr std::string_view magic = "AGENTARI_RAG_V1\n";
constexpr std::uint64_t maximum_source_bytes = 16U * 1024U;
constexpr std::uint64_t maximum_chunk_bytes = 1024U * 1024U;

void write_u64(std::ostream& output, const std::uint64_t value) {
    std::array<char, 8U> bytes{};
    for (std::size_t index = 0U; index < bytes.size(); ++index) {
        bytes[index] = static_cast<char>((value >> (index * 8U)) & 0xFFU);
    }
    output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

bool read_u64(std::istream& input, std::uint64_t& value) {
    std::array<unsigned char, 8U> bytes{};
    input.read(reinterpret_cast<char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
    if (!input) {
        return false;
    }
    value = 0U;
    for (std::size_t index = 0U; index < bytes.size(); ++index) {
        value |= static_cast<std::uint64_t>(bytes[index]) << (index * 8U);
    }
    return true;
}

}  // namespace

LosslessRagStore::LosslessRagStore(std::filesystem::path path,
                                   const std::size_t maximum_loaded_chunks)
    : path_(std::move(path)), maximum_loaded_chunks_(maximum_loaded_chunks) {
    if (maximum_loaded_chunks_ == 0U) {
        healthy_ = false;
        error_ = "RAG loaded-chunk limit must be positive";
        return;
    }
    healthy_ = load();
}

bool LosslessRagStore::healthy() const noexcept { return healthy_; }
const std::string& LosslessRagStore::error() const noexcept { return error_; }
std::size_t LosslessRagStore::chunk_count() const noexcept { return chunks_.size(); }
const std::filesystem::path& LosslessRagStore::path() const noexcept { return path_; }

std::string LosslessRagStore::identity(const std::string_view source,
                                       const std::uint64_t source_offset) {
    return std::string(source) + '\n' + std::to_string(source_offset);
}

std::vector<std::string> LosslessRagStore::terms(const std::string_view text) {
    std::vector<std::string> result;
    std::string term;
    for (const char character : text) {
        const auto value = static_cast<unsigned char>(character);
        if (std::isalnum(value) != 0 || value == '_') {
            term.push_back(static_cast<char>(std::tolower(value)));
        } else {
            if (term.size() >= 2U) {
                result.push_back(std::move(term));
                term.clear();
            } else {
                term.clear();
            }
        }
    }
    if (term.size() >= 2U) {
        result.push_back(std::move(term));
    }
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

void LosslessRagStore::index_chunk(const std::size_t index,
                                   const std::string_view exact_text) {
    for (const std::string& term : terms(exact_text)) {
        postings_[term].push_back(index);
    }
}

std::string LosslessRagStore::read_chunk_text(const Chunk& chunk) const {
    if (chunk.text_size == 0U || chunk.text_size > maximum_chunk_bytes ||
        chunk.text_size > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        return {};
    }
    std::ifstream input(path_, std::ios::binary);
    if (!input) {
        return {};
    }
    input.seekg(static_cast<std::streamoff>(chunk.text_file_offset), std::ios::beg);
    if (!input) {
        return {};
    }
    std::string text(static_cast<std::size_t>(chunk.text_size), '\0');
    input.read(text.data(), static_cast<std::streamsize>(text.size()));
    if (!input) {
        return {};
    }
    return text;
}

bool LosslessRagStore::load() {
    std::error_code filesystem_error;
    if (!std::filesystem::exists(path_, filesystem_error)) {
        return !filesystem_error;
    }
    std::ifstream input(path_, std::ios::binary);
    if (!input) {
        error_ = "could not open RAG store";
        return false;
    }
    std::string header(magic.size(), '\0');
    input.read(header.data(), static_cast<std::streamsize>(header.size()));
    if (header != magic) {
        error_ = "RAG store header does not match";
        return false;
    }
    while (chunks_.size() < maximum_loaded_chunks_) {
        const std::streamoff record_offset = input.tellg();
        if (record_offset < 0) {
            error_ = "RAG store record offset is invalid";
            return false;
        }
        std::uint64_t source_size = 0U;
        if (!read_u64(input, source_size)) {
            if (input.eof()) {
                input.clear();
                break;
            }
            error_ = "RAG store record header is truncated";
            return false;
        }
        std::uint64_t source_offset = 0U;
        std::uint64_t text_size = 0U;
        if (!read_u64(input, source_offset) || !read_u64(input, text_size) ||
            source_size > maximum_source_bytes || text_size > maximum_chunk_bytes) {
            error_ = "RAG store record is invalid";
            return false;
        }
        std::string source(static_cast<std::size_t>(source_size), '\0');
        std::string text(static_cast<std::size_t>(text_size), '\0');
        input.read(source.data(), static_cast<std::streamsize>(source.size()));
        const std::streamoff text_file_offset = input.tellg();
        if (text_file_offset < 0) {
            error_ = "RAG store text offset is invalid";
            return false;
        }
        input.read(text.data(), static_cast<std::streamsize>(text.size()));
        if (!input) {
            error_ = "RAG store record body is truncated";
            return false;
        }
        const std::string key = identity(source, source_offset);
        if (!identities_.insert(key).second) {
            continue;
        }
        chunks_.push_back(Chunk{std::move(source), source_offset,
                                static_cast<std::uint64_t>(text_file_offset), text_size});
        index_chunk(chunks_.size() - 1U, text);
    }
    return true;
}

bool LosslessRagStore::append(const std::string_view source,
                              const std::uint64_t source_offset,
                              const std::string_view exact_text) {
    if (!healthy_ || source.empty() || source.size() > maximum_source_bytes ||
        exact_text.empty() || exact_text.size() > maximum_chunk_bytes) {
        return false;
    }
    const std::string key = identity(source, source_offset);
    if (identities_.contains(key)) {
        return true;
    }
    std::error_code filesystem_error;
    if (path_.has_parent_path()) {
        std::filesystem::create_directories(path_.parent_path(), filesystem_error);
    }
    if (filesystem_error) {
        error_ = "could not create RAG store directory";
        healthy_ = false;
        return false;
    }
    const bool create_header = !std::filesystem::exists(path_, filesystem_error) ||
                               std::filesystem::file_size(path_, filesystem_error) == 0U;
    const std::uint64_t record_file_offset = create_header
                                                 ? static_cast<std::uint64_t>(magic.size())
                                                 : static_cast<std::uint64_t>(
                                                       std::filesystem::file_size(path_, filesystem_error));
    if (filesystem_error) {
        error_ = "could not determine RAG store size";
        healthy_ = false;
        return false;
    }
    constexpr std::uint64_t record_header_bytes = sizeof(std::uint64_t) * 3U;
    const std::uint64_t source_size = static_cast<std::uint64_t>(source.size());
    if (record_file_offset > std::numeric_limits<std::uint64_t>::max() - record_header_bytes ||
        source_size > std::numeric_limits<std::uint64_t>::max() -
                          record_file_offset - record_header_bytes) {
        error_ = "RAG store offset space is exhausted";
        healthy_ = false;
        return false;
    }
    std::ofstream output(path_, std::ios::binary | std::ios::app);
    if (!output) {
        error_ = "could not append RAG store";
        healthy_ = false;
        return false;
    }
    if (create_header) {
        output.write(magic.data(), static_cast<std::streamsize>(magic.size()));
    }
    write_u64(output, source_size);
    write_u64(output, source_offset);
    write_u64(output, static_cast<std::uint64_t>(exact_text.size()));
    output.write(source.data(), static_cast<std::streamsize>(source.size()));
    output.write(exact_text.data(), static_cast<std::streamsize>(exact_text.size()));
    output.flush();
    if (!output) {
        error_ = "could not flush RAG record";
        healthy_ = false;
        return false;
    }
    identities_.insert(key);
    if (chunks_.size() < maximum_loaded_chunks_) {
        const std::uint64_t text_file_offset =
            record_file_offset + record_header_bytes + source_size;
        chunks_.push_back(Chunk{std::string(source), source_offset,
                                text_file_offset,
                                static_cast<std::uint64_t>(exact_text.size())});
        index_chunk(chunks_.size() - 1U, exact_text);
    }
    return true;
}

std::vector<RagHit> LosslessRagStore::query(const std::string_view text,
                                             const std::size_t maximum_hits) const {
    if (maximum_hits == 0U || chunks_.empty()) {
        return {};
    }
    std::unordered_map<std::size_t, std::size_t> scores;
    for (const std::string& term : terms(text)) {
        const auto posting = postings_.find(term);
        if (posting == postings_.end()) {
            continue;
        }
        for (const std::size_t chunk : posting->second) {
            ++scores[chunk];
        }
    }
    std::vector<std::pair<std::size_t, std::size_t>> ranked(scores.begin(), scores.end());
    std::sort(ranked.begin(), ranked.end(), [](const auto& left, const auto& right) {
        return left.second != right.second ? left.second > right.second
                                           : left.first < right.first;
    });
    if (ranked.size() > maximum_hits) {
        ranked.resize(maximum_hits);
    }
    std::vector<RagHit> result;
    result.reserve(ranked.size());
    for (const auto& [index, score] : ranked) {
        const Chunk& chunk = chunks_[index];
        std::string exact_text = read_chunk_text(chunk);
        if (exact_text.empty()) {
            continue;
        }
        result.push_back(RagHit{chunk.source, chunk.source_offset,
                                std::move(exact_text), score});
    }
    return result;
}

std::string LosslessRagStore::context(const std::string_view text,
                                      const std::size_t byte_budget,
                                      const std::size_t maximum_hits) const {
    std::string result;
    for (const RagHit& hit : query(text, maximum_hits)) {
        const std::string header = "[retrieved source=" + hit.source + " offset=" +
                                   std::to_string(hit.source_offset) + " score=" +
                                   std::to_string(hit.score) + "]\n";
        if (result.size() > byte_budget || header.size() >= byte_budget - result.size()) {
            break;
        }
        result.append(header);
        const std::size_t available = byte_budget - result.size();
        result.append(hit.text, 0U, std::min(available, hit.text.size()));
        if (result.size() < byte_budget) {
            result.push_back('\n');
        }
    }
    return result;
}

}  // namespace agentari::retrieval
