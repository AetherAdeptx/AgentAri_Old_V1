#include "agentari/MemoryDatabase.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <fstream>
#include <limits>
#include <mutex>
#include <ostream>
#include <system_error>
#include <utility>

namespace agentari::memory {
namespace {

constexpr std::uint32_t fnv_offset = 2166136261U;
constexpr std::uint32_t fnv_prime = 16777619U;

std::string lowercase(std::string_view text) {
    std::string result;
    result.reserve(text.size());
    for (const char value : text) {
        const auto character = static_cast<unsigned char>(value);
        result.push_back(static_cast<char>(std::tolower(character)));
    }
    return result;
}

bool read_frame_header(std::ifstream& input, std::uint32_t& payload_size,
                       std::uint32_t& stored_checksum, bool& at_end) {
    std::array<std::byte, 4U> size_bytes{};
    input.read(reinterpret_cast<char*>(size_bytes.data()),
               static_cast<std::streamsize>(size_bytes.size()));
    const std::streamsize size_read = input.gcount();
    if (size_read == 0) {
        at_end = true;
        return true;
    }
    if (size_read != static_cast<std::streamsize>(size_bytes.size())) {
        at_end = false;
        return false;
    }
    payload_size = static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(size_bytes[0U])) |
                   (static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(size_bytes[1U]))
                    << 8U) |
                   (static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(size_bytes[2U]))
                    << 16U) |
                   (static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(size_bytes[3U]))
                    << 24U);

    std::array<std::byte, 4U> checksum_bytes{};
    input.read(reinterpret_cast<char*>(checksum_bytes.data()),
               static_cast<std::streamsize>(checksum_bytes.size()));
    if (input.gcount() != static_cast<std::streamsize>(checksum_bytes.size())) {
        at_end = false;
        return false;
    }
    stored_checksum =
        static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(checksum_bytes[0U])) |
        (static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(checksum_bytes[1U])) << 8U) |
        (static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(checksum_bytes[2U])) << 16U) |
        (static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(checksum_bytes[3U])) << 24U);
    at_end = false;
    return true;
}

}  // namespace

MemoryDatabase::MemoryDatabase(std::filesystem::path path, MemoryDatabaseConfig config)
    : path_(std::move(path)), config_(config) {}

bool MemoryDatabase::valid_kind(const MemoryRecordKind kind) noexcept {
    const auto value = static_cast<std::uint8_t>(kind);
    return value >= static_cast<std::uint8_t>(MemoryRecordKind::event) &&
           value <= static_cast<std::uint8_t>(MemoryRecordKind::tombstone);
}

bool MemoryDatabase::valid_scope(const MemoryScope scope) noexcept {
    const auto value = static_cast<std::uint8_t>(scope);
    return value >= static_cast<std::uint8_t>(MemoryScope::global) &&
           value <= static_cast<std::uint8_t>(MemoryScope::chat);
}

std::uint64_t MemoryDatabase::now_ms() noexcept {
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    const auto milliseconds =
        std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
    return milliseconds < 0 ? 0U : static_cast<std::uint64_t>(milliseconds);
}

std::uint32_t MemoryDatabase::checksum(const std::span<const std::byte> bytes) noexcept {
    std::uint32_t result = fnv_offset;
    for (const std::byte value : bytes) {
        result ^= static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(value));
        result *= fnv_prime;
    }
    return result;
}

std::vector<std::string> MemoryDatabase::search_terms(const std::string_view text) {
    std::vector<std::string> result;
    std::string term;
    for (const char value : text) {
        const auto character = static_cast<unsigned char>(value);
        if (std::isalnum(character) != 0 || character == '_') {
            term.push_back(static_cast<char>(std::tolower(character)));
        } else if (!term.empty()) {
            result.push_back(std::move(term));
            term.clear();
        }
    }
    if (!term.empty()) {
        result.push_back(std::move(term));
    }
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

bool MemoryDatabase::contains_term(const std::string_view haystack,
                                   const std::string_view needle) {
    return haystack.find(needle) != std::string_view::npos;
}

bool MemoryDatabase::validate_record(const MemoryRecord& record, std::string& error) const {
    if (!valid_kind(record.kind)) {
        error = "memory record kind is invalid";
        return false;
    }
    if (!valid_scope(record.scope)) {
        error = "memory record scope is invalid";
        return false;
    }
    if (config_.maximum_record_bytes < fixed_payload_bytes) {
        error = "memory database maximum_record_bytes is too small";
        return false;
    }

    std::size_t payload_size = fixed_payload_bytes;
    const auto add_size = [&payload_size, &error, this](const std::size_t size) {
        if (size > std::numeric_limits<std::uint32_t>::max() ||
            size > config_.maximum_record_bytes - payload_size) {
            error = "memory record exceeds its configured byte bound";
            return false;
        }
        payload_size += size;
        return true;
    };
    if (!add_size(record.key.size()) || !add_size(record.value.size()) ||
        !add_size(record.source.size())) {
        return false;
    }
    if (payload_size > std::numeric_limits<std::uint32_t>::max()) {
        error = "memory record is too large for the on-disk frame";
        return false;
    }
    return true;
}

void MemoryDatabase::append_u16(std::vector<std::byte>& output, const std::uint16_t value) {
    output.push_back(std::byte{static_cast<unsigned char>(value & 0xFFU)});
    output.push_back(std::byte{static_cast<unsigned char>((value >> 8U) & 0xFFU)});
}

void MemoryDatabase::append_u32(std::vector<std::byte>& output, const std::uint32_t value) {
    for (unsigned int shift = 0U; shift < 32U; shift += 8U) {
        output.push_back(std::byte{static_cast<unsigned char>((value >> shift) & 0xFFU)});
    }
}

void MemoryDatabase::append_u64(std::vector<std::byte>& output, const std::uint64_t value) {
    for (unsigned int shift = 0U; shift < 64U; shift += 8U) {
        output.push_back(std::byte{static_cast<unsigned char>((value >> shift) & 0xFFU)});
    }
}

bool MemoryDatabase::read_u8(const std::span<const std::byte> bytes, std::size_t& cursor,
                             std::uint8_t& value) noexcept {
    if (cursor >= bytes.size()) {
        return false;
    }
    value = std::to_integer<std::uint8_t>(bytes[cursor]);
    ++cursor;
    return true;
}

bool MemoryDatabase::read_u16(const std::span<const std::byte> bytes, std::size_t& cursor,
                              std::uint16_t& value) noexcept {
    if (cursor > bytes.size() || bytes.size() - cursor < 2U) {
        return false;
    }
    value = static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(bytes[cursor])) |
            static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(bytes[cursor + 1U]) << 8U);
    cursor += 2U;
    return true;
}

bool MemoryDatabase::read_u32(const std::span<const std::byte> bytes, std::size_t& cursor,
                              std::uint32_t& value) noexcept {
    if (cursor > bytes.size() || bytes.size() - cursor < 4U) {
        return false;
    }
    value = 0U;
    for (unsigned int shift = 0U; shift < 32U; shift += 8U) {
        value |= static_cast<std::uint32_t>(
            std::to_integer<std::uint8_t>(bytes[cursor++])) << shift;
    }
    return true;
}

bool MemoryDatabase::read_u64(const std::span<const std::byte> bytes, std::size_t& cursor,
                              std::uint64_t& value) noexcept {
    if (cursor > bytes.size() || bytes.size() - cursor < 8U) {
        return false;
    }
    value = 0U;
    for (unsigned int shift = 0U; shift < 64U; shift += 8U) {
        value |= static_cast<std::uint64_t>(
            std::to_integer<std::uint8_t>(bytes[cursor++])) << shift;
    }
    return true;
}

std::vector<std::byte> MemoryDatabase::encode_payload(const MemoryRecord& record) {
    const auto key_size = static_cast<std::uint32_t>(record.key.size());
    const auto value_size = static_cast<std::uint32_t>(record.value.size());
    const auto source_size = static_cast<std::uint32_t>(record.source.size());
    std::vector<std::byte> output;
    output.reserve(fixed_payload_bytes + record.key.size() + record.value.size() +
                   record.source.size());
    append_u64(output, record.id);
    append_u64(output, record.timestamp_ms);
    output.push_back(std::byte{static_cast<unsigned char>(record.kind)});
    output.push_back(std::byte{static_cast<unsigned char>(record.scope)});
    append_u16(output, 0U);
    append_u32(output, key_size);
    append_u32(output, value_size);
    append_u32(output, source_size);
    const auto append_string = [&output](const std::string& text) {
        for (const char character : text) {
            output.push_back(std::byte{static_cast<unsigned char>(character)});
        }
    };
    append_string(record.key);
    append_string(record.value);
    append_string(record.source);
    return output;
}

bool MemoryDatabase::decode_payload(const std::span<const std::byte> payload,
                                    MemoryRecord& record, std::string& error) {
    if (payload.size() < fixed_payload_bytes) {
        error = "memory record payload is shorter than its header";
        return false;
    }
    std::size_t cursor = 0U;
    std::uint8_t kind = 0U;
    std::uint8_t scope = 0U;
    std::uint16_t reserved = 0U;
    std::uint32_t key_size = 0U;
    std::uint32_t value_size = 0U;
    std::uint32_t source_size = 0U;
    if (!read_u64(payload, cursor, record.id) ||
        !read_u64(payload, cursor, record.timestamp_ms) ||
        !read_u8(payload, cursor, kind) || !read_u8(payload, cursor, scope) ||
        !read_u16(payload, cursor, reserved) || !read_u32(payload, cursor, key_size) ||
        !read_u32(payload, cursor, value_size) || !read_u32(payload, cursor, source_size)) {
        error = "memory record payload header is invalid";
        return false;
    }
    (void)reserved;
    record.kind = static_cast<MemoryRecordKind>(kind);
    record.scope = static_cast<MemoryScope>(scope);
    if (!valid_kind(record.kind) || !valid_scope(record.scope) || record.id == 0U) {
        error = "memory record metadata is invalid";
        return false;
    }
    std::size_t remaining = payload.size() - cursor;
    if (static_cast<std::size_t>(key_size) > remaining) {
        error = "memory record string lengths are invalid";
        return false;
    }
    remaining -= static_cast<std::size_t>(key_size);
    if (static_cast<std::size_t>(value_size) > remaining) {
        error = "memory record string lengths are invalid";
        return false;
    }
    remaining -= static_cast<std::size_t>(value_size);
    if (static_cast<std::size_t>(source_size) != remaining) {
        error = "memory record string lengths are invalid";
        return false;
    }
    const auto read_string = [&payload, &cursor](const std::uint32_t length) {
        const char* begin = reinterpret_cast<const char*>(payload.data() + cursor);
        std::string result(begin, begin + length);
        cursor += length;
        return result;
    };
    record.key = read_string(key_size);
    record.value = read_string(value_size);
    record.source = read_string(source_size);
    return true;
}

bool MemoryDatabase::load(std::string& error) {
    std::unique_lock lock(mutex_);
    records_.clear();
    id_index_.clear();
    next_id_ = 1U;
    recovered_truncated_tail_ = false;
    loaded_ = true;

    if (!config_.enabled) {
        healthy_ = true;
        status_message_ = "disabled";
        return true;
    }
    if (config_.maximum_records == 0U || config_.maximum_record_bytes < fixed_payload_bytes) {
        healthy_ = false;
        status_message_ = "invalid database bounds";
        error = status_message_;
        return false;
    }
    if (!path_.parent_path().empty()) {
        std::error_code filesystem_error;
        std::filesystem::create_directories(path_.parent_path(), filesystem_error);
        if (filesystem_error) {
            healthy_ = false;
            status_message_ = "could not create memory database directory";
            error = status_message_ + ": " + filesystem_error.message();
            return false;
        }
    }

    std::ifstream input(path_, std::ios::binary);
    if (!input) {
        std::error_code filesystem_error;
        if (!std::filesystem::exists(path_, filesystem_error) && !filesystem_error) {
            healthy_ = true;
            status_message_ = "ready (empty)";
            return true;
        }
        healthy_ = false;
        status_message_ = "could not open database";
        error = status_message_ + ": " + path_.string();
        return false;
    }

    std::array<char, file_magic.size()> magic{};
    input.read(magic.data(), static_cast<std::streamsize>(magic.size()));
    if (input.gcount() != static_cast<std::streamsize>(magic.size()) ||
        !std::equal(magic.begin(), magic.end(), file_magic.begin(), file_magic.end())) {
        healthy_ = false;
        status_message_ = "invalid database header";
        error = status_message_ + ": " + path_.string();
        return false;
    }

    while (true) {
        std::uint32_t payload_size = 0U;
        std::uint32_t stored_checksum = 0U;
        bool at_end = false;
        if (!read_frame_header(input, payload_size, stored_checksum, at_end)) {
            recovered_truncated_tail_ = true;
            break;
        }
        if (at_end) {
            break;
        }
        if (payload_size < fixed_payload_bytes ||
            static_cast<std::size_t>(payload_size) > config_.maximum_record_bytes ||
            records_.size() >= config_.maximum_records) {
            recovered_truncated_tail_ = true;
            break;
        }
        std::vector<std::byte> payload(payload_size);
        input.read(reinterpret_cast<char*>(payload.data()),
                   static_cast<std::streamsize>(payload.size()));
        if (input.gcount() != static_cast<std::streamsize>(payload.size())) {
            recovered_truncated_tail_ = true;
            break;
        }
        if (checksum(payload) != stored_checksum) {
            recovered_truncated_tail_ = true;
            break;
        }
        MemoryRecord record;
        std::string decode_error;
        if (!decode_payload(payload, record, decode_error) ||
            id_index_.find(record.id) != id_index_.end()) {
            recovered_truncated_tail_ = true;
            break;
        }
        if (!validate_record(record, decode_error)) {
            recovered_truncated_tail_ = true;
            break;
        }
        id_index_.emplace(record.id, records_.size());
        records_.push_back(std::move(record));
        if (records_.back().id == std::numeric_limits<std::uint64_t>::max()) {
            next_id_ = std::numeric_limits<std::uint64_t>::max();
        } else if (records_.back().id >= next_id_) {
            next_id_ = records_.back().id + 1U;
        }
    }

    healthy_ = true;
    status_message_ = recovered_truncated_tail_ ? "ready (recovered complete records)" :
                                                 "ready";
    return true;
}

bool MemoryDatabase::append(MemoryRecord& record, std::string& error) {
    std::unique_lock lock(mutex_);
    if (!config_.enabled) {
        error = "memory database is disabled";
        return false;
    }
    if (!config_.writable) {
        error = "memory database is read-only";
        return false;
    }
    if (!loaded_) {
        error = "memory database must be loaded before writing";
        return false;
    }
    if (!healthy_) {
        error = "memory database is not healthy";
        return false;
    }
    if (records_.size() >= config_.maximum_records) {
        error = "memory database record limit reached";
        return false;
    }
    if (next_id_ == std::numeric_limits<std::uint64_t>::max()) {
        error = "memory database ID space is exhausted";
        return false;
    }
    if (!validate_record(record, error)) {
        return false;
    }
    record.id = next_id_++;
    if (record.timestamp_ms == 0U) {
        record.timestamp_ms = now_ms();
    }
    const std::vector<std::byte> payload = encode_payload(record);
    if (payload.size() > std::numeric_limits<std::uint32_t>::max()) {
        error = "memory record is too large for the on-disk frame";
        return false;
    }

    if (!path_.parent_path().empty()) {
        std::error_code filesystem_error;
        std::filesystem::create_directories(path_.parent_path(), filesystem_error);
        if (filesystem_error) {
            error = "could not create memory database directory: " +
                    filesystem_error.message();
            return false;
        }
    }
    const auto write_frame = [](std::ostream& stream, const MemoryRecord& frame_record) {
        const std::vector<std::byte> frame_payload = encode_payload(frame_record);
        if (frame_payload.size() > std::numeric_limits<std::uint32_t>::max()) {
            return false;
        }
        std::vector<std::byte> frame;
        frame.reserve(8U + frame_payload.size());
        append_u32(frame, static_cast<std::uint32_t>(frame_payload.size()));
        append_u32(frame, checksum(frame_payload));
        frame.insert(frame.end(), frame_payload.begin(), frame_payload.end());
        stream.write(reinterpret_cast<const char*>(frame.data()),
                     static_cast<std::streamsize>(frame.size()));
        return static_cast<bool>(stream);
    };

    std::error_code filesystem_error;
    const bool file_exists = std::filesystem::exists(path_, filesystem_error);
    if (filesystem_error) {
        error = "could not inspect memory database: " + filesystem_error.message();
        return false;
    }
    const std::uintmax_t existing_size = file_exists ?
        std::filesystem::file_size(path_, filesystem_error) : std::uintmax_t{0U};
    if (filesystem_error) {
        error = "could not inspect memory database size: " + filesystem_error.message();
        return false;
    }
    const bool needs_header = !file_exists || existing_size == 0U;
    const bool rebuild_after_recovery = recovered_truncated_tail_;
    const std::filesystem::path temporary_path = path_.string() + ".rebuild.tmp";

    if (rebuild_after_recovery) {
        std::ofstream rebuild(temporary_path, std::ios::binary | std::ios::trunc);
        if (!rebuild) {
            error = "could not create memory database recovery file: " + temporary_path.string();
            return false;
        }
        rebuild.write(file_magic.data(), static_cast<std::streamsize>(file_magic.size()));
        for (const MemoryRecord& existing_record : records_) {
            if (!write_frame(rebuild, existing_record)) {
                error = "could not rewrite complete memory records after recovery";
                rebuild.close();
                std::filesystem::remove(temporary_path, filesystem_error);
                return false;
            }
        }
        if (!write_frame(rebuild, record)) {
            error = "could not append memory record after recovery";
            rebuild.close();
            std::filesystem::remove(temporary_path, filesystem_error);
            return false;
        }
        rebuild.flush();
        rebuild.close();
        if (!rebuild) {
            error = "could not flush memory database recovery file";
            std::filesystem::remove(temporary_path, filesystem_error);
            return false;
        }
        std::filesystem::rename(temporary_path, path_, filesystem_error);
        if (filesystem_error) {
            error = "could not install memory database recovery file: " +
                    filesystem_error.message();
            std::filesystem::remove(temporary_path, filesystem_error);
            return false;
        }
    } else {
        std::ofstream output(path_, std::ios::binary | std::ios::app);
        if (!output) {
            error = "could not open memory database for append: " + path_.string();
            return false;
        }
        if (needs_header) {
            output.write(file_magic.data(), static_cast<std::streamsize>(file_magic.size()));
        }
        if (!write_frame(output, record)) {
            error = "memory database append failed: " + path_.string();
            return false;
        }
        output.flush();
        if (!output) {
            error = "memory database append failed: " + path_.string();
            return false;
        }
    }
    id_index_.emplace(record.id, records_.size());
    records_.push_back(record);
    recovered_truncated_tail_ = false;
    status_message_ = "ready";
    return true;
}

std::vector<MemoryRecord> MemoryDatabase::query(const MemoryQuery& query) const {
    std::shared_lock lock(mutex_);
    std::vector<MemoryRecord> result;
    if (!config_.enabled || !loaded_ || !healthy_ || query.max_results == 0U) {
        return result;
    }
    const std::vector<std::string> terms = search_terms(query.text);
    struct ScoredRecord final {
        std::size_t index;
        std::size_t score;
    };
    std::vector<ScoredRecord> scored;
    scored.reserve(records_.size());
    for (std::size_t index = 0U; index < records_.size(); ++index) {
        const MemoryRecord& record = records_[index];
        if (query.scope.has_value() && record.scope != *query.scope &&
            !(query.include_global && record.scope == MemoryScope::global)) {
            continue;
        }
        const std::string searchable = lowercase(record.key) + " " + lowercase(record.value) +
                                       " " + lowercase(record.source);
        std::size_t score = 0U;
        for (const std::string& term : terms) {
            if (contains_term(searchable, term)) {
                ++score;
            }
        }
        if (terms.empty() || score > 0U) {
            scored.push_back(ScoredRecord{index, score});
        }
    }
    std::sort(scored.begin(), scored.end(), [&records = records_](const ScoredRecord left,
                                                                   const ScoredRecord right) {
        if (left.score != right.score) {
            return left.score > right.score;
        }
        return records[left.index].id > records[right.index].id;
    });
    const std::size_t count = std::min(query.max_results, scored.size());
    result.reserve(count);
    for (std::size_t index = 0U; index < count; ++index) {
        result.push_back(records_[scored[index].index]);
    }
    return result;
}

std::optional<MemoryRecord> MemoryDatabase::get(const std::uint64_t id) const {
    std::shared_lock lock(mutex_);
    if (!config_.enabled || !loaded_ || !healthy_) {
        return std::nullopt;
    }
    const auto found = id_index_.find(id);
    if (found == id_index_.end()) {
        return std::nullopt;
    }
    return records_[found->second];
}

bool MemoryDatabase::enabled() const noexcept { return config_.enabled; }

bool MemoryDatabase::writable() const noexcept { return config_.writable; }

bool MemoryDatabase::healthy() const noexcept {
    std::shared_lock lock(mutex_);
    return healthy_;
}

bool MemoryDatabase::recovered_truncated_tail() const noexcept {
    std::shared_lock lock(mutex_);
    return recovered_truncated_tail_;
}

std::size_t MemoryDatabase::size() const noexcept {
    std::shared_lock lock(mutex_);
    return records_.size();
}

const std::filesystem::path& MemoryDatabase::path() const noexcept { return path_; }

std::string MemoryDatabase::status_message() const {
    std::shared_lock lock(mutex_);
    return status_message_;
}

}  // namespace agentari::memory
