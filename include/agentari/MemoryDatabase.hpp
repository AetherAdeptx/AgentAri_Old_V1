#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace agentari::memory {

// These records deliberately retain the exact bytes supplied by the caller.
// Search/ranking is only an index over the records; it never replaces the
// original value with a lossy summary.
enum class MemoryRecordKind : std::uint8_t {
    event = 1U,
    note = 2U,
    tombstone = 3U,
};

enum class MemoryScope : std::uint8_t {
    global = 1U,
    workspace = 2U,
    chat = 3U,
};

struct MemoryRecord final {
    std::uint64_t id{0U};
    std::uint64_t timestamp_ms{0U};
    MemoryRecordKind kind{MemoryRecordKind::note};
    MemoryScope scope{MemoryScope::workspace};
    std::string key;
    std::string value;
    std::string source;
};

struct MemoryQuery final {
    std::string text;
    std::optional<MemoryScope> scope;
    bool include_global{true};
    std::size_t max_results{8U};
};

struct MemoryDatabaseConfig final {
    // The database is intentionally opt-in. A disabled database does not
    // open, read, create, or write its path.
    bool enabled{false};
    bool writable{true};
    std::size_t maximum_record_bytes{1024U * 1024U};
    std::size_t maximum_records{100000U};
};

class MemoryDatabase final {
public:
    MemoryDatabase(std::filesystem::path path, MemoryDatabaseConfig config = {});

    // Missing files are a valid empty database. A truncated final append is
    // recovered by retaining all complete earlier records and reporting the
    // recovery through recovered_truncated_tail()/status_message().
    bool load(std::string& error);

    // The database assigns monotonically increasing IDs. The caller's id and
    // zero timestamp are replaced with generated metadata; all string bytes
    // are preserved exactly.
    bool append(MemoryRecord& record, std::string& error);

    [[nodiscard]] std::vector<MemoryRecord> query(const MemoryQuery& query) const;
    [[nodiscard]] std::optional<MemoryRecord> get(std::uint64_t id) const;

    [[nodiscard]] bool enabled() const noexcept;
    [[nodiscard]] bool writable() const noexcept;
    [[nodiscard]] bool healthy() const noexcept;
    [[nodiscard]] bool recovered_truncated_tail() const noexcept;
    [[nodiscard]] std::size_t size() const noexcept;
    [[nodiscard]] const std::filesystem::path& path() const noexcept;
    [[nodiscard]] std::string status_message() const;

private:
    static constexpr std::size_t fixed_payload_bytes = 32U;
    static constexpr std::string_view file_magic = "AGENTARI_MEMORY_DB_V1\n";

    static bool valid_kind(MemoryRecordKind kind) noexcept;
    static bool valid_scope(MemoryScope scope) noexcept;
    static std::uint64_t now_ms() noexcept;
    static std::uint32_t checksum(std::span<const std::byte> bytes) noexcept;
    static std::vector<std::string> search_terms(std::string_view text);
    static bool contains_term(std::string_view haystack, std::string_view needle);

    bool validate_record(const MemoryRecord& record, std::string& error) const;
    static void append_u16(std::vector<std::byte>& output, std::uint16_t value);
    static void append_u32(std::vector<std::byte>& output, std::uint32_t value);
    static void append_u64(std::vector<std::byte>& output, std::uint64_t value);
    static bool read_u8(std::span<const std::byte> bytes, std::size_t& cursor,
                        std::uint8_t& value) noexcept;
    static bool read_u16(std::span<const std::byte> bytes, std::size_t& cursor,
                         std::uint16_t& value) noexcept;
    static bool read_u32(std::span<const std::byte> bytes, std::size_t& cursor,
                         std::uint32_t& value) noexcept;
    static bool read_u64(std::span<const std::byte> bytes, std::size_t& cursor,
                         std::uint64_t& value) noexcept;
    static std::vector<std::byte> encode_payload(const MemoryRecord& record);
    static bool decode_payload(std::span<const std::byte> payload,
                               MemoryRecord& record, std::string& error);

    std::filesystem::path path_;
    MemoryDatabaseConfig config_;
    mutable std::shared_mutex mutex_;
    std::vector<MemoryRecord> records_;
    std::unordered_map<std::uint64_t, std::size_t> id_index_;
    std::uint64_t next_id_{1U};
    bool loaded_{false};
    bool healthy_{false};
    bool recovered_truncated_tail_{false};
    std::string status_message_{"not loaded"};
};

}  // namespace agentari::memory
