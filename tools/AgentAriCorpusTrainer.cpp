#include "agentari/ByteLanguageModel.hpp"
#include "agentari/LosslessRag.hpp"
#include "agentari/Parallel.hpp"
#include "agentari/Profiler.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cctype>
#include <csignal>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace {

volatile std::sig_atomic_t stop_signal = 0;

void handle_stop_signal(const int) noexcept {
    stop_signal = 1;
}

std::filesystem::path project_root() {
#ifdef AGENTARI_PROJECT_SOURCE_DIR
    return std::filesystem::path(AGENTARI_PROJECT_SOURCE_DIR);
#else
    std::error_code error;
    return std::filesystem::current_path(error);
#endif
}

std::filesystem::path environment_path(const char* name) {
    const char* value = std::getenv(name);
    return value == nullptr || *value == '\0' ? std::filesystem::path{} :
                                                std::filesystem::path(value);
}

std::filesystem::path default_storage_root() {
    if (const std::filesystem::path configured = environment_path("AGENTARI_STORAGE_ROOT");
        !configured.empty()) {
        return configured;
    }
    const std::filesystem::path external{ "/var/mnt/Storage/AI-Data/AgentAri" };
    std::error_code error;
    if (std::filesystem::is_directory(external, error)) {
        return external;
    }
    return project_root() / "data" / "offline-storage";
}

std::filesystem::path default_corpus_root() {
    if (const std::filesystem::path configured = environment_path("AGENTARI_TRAIN_CORPUS_ROOT");
        !configured.empty()) {
        return configured;
    }
    const std::filesystem::path storage = default_storage_root();
    std::error_code error;
    if (std::filesystem::is_directory(storage / "TrainingData", error)) {
        return storage / "TrainingData";
    }
    const std::filesystem::path local_training = project_root() / "data" / "training";
    if (std::filesystem::is_directory(local_training, error)) {
        return local_training;
    }
    return project_root() / "examples";
}

std::filesystem::path default_run_root() {
    if (const std::filesystem::path configured = environment_path("AGENTARI_TRAIN_RUN_ROOT");
        !configured.empty()) {
        return configured;
    }
    return default_storage_root() / "TrainingRuns" / "automated";
}

struct TrainerOptions final {
    std::filesystem::path corpus_root{default_corpus_root()};
    std::vector<std::filesystem::path> extra_corpus_roots{};
    std::vector<std::filesystem::path> extra_source_files{};
    std::filesystem::path run_directory{default_run_root()};
    std::filesystem::path checkpoint_path{};
    std::filesystem::path status_path{};
    std::filesystem::path log_path{};
    std::filesystem::path formats_path{"agentari-training-formats.txt"};
    std::size_t sample_bytes{65536U};
    std::size_t windows_per_sample{64U};
    std::size_t updates_per_cycle{10U};
    std::size_t cycle_delay_milliseconds{100U};
    std::size_t checkpoint_every_cycles{100U};
    std::size_t evaluation_every_cycles{100U};
    std::size_t validation_file_count{4U};
    std::size_t validation_bytes{65536U};
    std::size_t validation_windows_per_file{16U};
    std::size_t training_sequence_length{0U};
    std::size_t training_batch_size{0U};
    std::size_t training_window_stride{0U};
    std::size_t workers{0U};
    std::size_t max_cpu_usage_percent{agentari::parallel::hard_max_cpu_usage_percent};
    std::uint64_t random_seed{0U};
    std::string model_profile{"legacy"};
    bool include_compressed{true};
    bool checkpoint_enabled{true};
    bool prefetch_enabled{true};
    bool profiling_enabled{false};
    bool persist_samples{false};
    bool stream_optimizer_state{false};
    std::filesystem::path optimizer_state_directory{};
};

struct TrainerStatus final {
    std::string state{"starting"};
    std::uint64_t process_id{0U};
    std::size_t cycle{0U};
    std::size_t total_updates{0U};
    std::uint64_t total_training_tokens{0U};
    std::size_t cycle_updates{0U};
    std::size_t sample_bytes{0U};
    std::size_t source_offset{0U};
    float loss{0.0F};
    float validation_loss{-1.0F};
    double tokens_per_second{0.0};
    double bytes_per_second{0.0};
    double updates_per_hour{0.0};
    double mean_update_milliseconds{0.0};
    std::uint64_t peak_rss_bytes{0U};
    std::filesystem::path source{};
    std::filesystem::path checkpoint{};
    std::string message{};
};

std::uint64_t current_process_id() noexcept {
#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
    return static_cast<std::uint64_t>(::getpid());
#else
    return 0U;
#endif
}

bool parse_size(const std::string_view value, std::size_t& result) {
    if (value.empty()) {
        return false;
    }
    try {
        std::size_t consumed = 0U;
        const unsigned long long parsed = std::stoull(std::string(value), &consumed);
        if (consumed != value.size() ||
            parsed > static_cast<unsigned long long>(std::numeric_limits<std::size_t>::max())) {
            return false;
        }
        result = static_cast<std::size_t>(parsed);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

std::filesystem::path absolute_path(std::filesystem::path value) {
    std::error_code error;
    if (value.is_relative()) {
        value = std::filesystem::current_path(error) / value;
    }
    return std::filesystem::absolute(value, error);
}

std::string lower_extension(const std::filesystem::path& path) {
    std::string extension = path.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](const char character) {
                       return static_cast<char>(std::tolower(
                           static_cast<unsigned char>(character)));
                   });
    return extension;
}

bool is_compressed(const std::filesystem::path& path) {
    const std::string extension = lower_extension(path);
    return extension == ".bz2" || extension == ".gz" || extension == ".xz";
}

bool is_wikipedia_source(const std::filesystem::path& path) {
    std::string normalized = path.generic_string();
    std::transform(normalized.begin(), normalized.end(), normalized.begin(),
                   [](const char character) {
                       return static_cast<char>(std::tolower(
                           static_cast<unsigned char>(character)));
                   });
    return normalized.find("wikipedia") != std::string::npos ||
           normalized.find("enwiki") != std::string::npos;
}

std::string exact_bytes(const std::vector<std::uint8_t>& bytes) {
    std::string result;
    result.reserve(bytes.size());
    for (const std::uint8_t value : bytes) {
        result.push_back(static_cast<char>(static_cast<unsigned char>(value)));
    }
    return result;
}

std::vector<std::string> custom_extensions(const std::filesystem::path& path) {
    std::vector<std::string> extensions;
    std::ifstream input(path);
    if (!input) {
        return extensions;
    }
    std::string line;
    while (std::getline(input, line)) {
        const std::size_t first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos || line[first] == '#') {
            continue;
        }
        const std::size_t last = line.find_last_not_of(" \t\r\n");
        std::string extension = line.substr(first, last - first + 1U);
        if (extension.empty()) {
            continue;
        }
        if (extension.front() != '.') {
            extension.insert(extension.begin(), '.');
        }
        std::transform(extension.begin(), extension.end(), extension.begin(),
                       [](const char character) {
                           return static_cast<char>(std::tolower(
                               static_cast<unsigned char>(character)));
                       });
        extensions.push_back(std::move(extension));
    }
    return extensions;
}

bool is_supported_text(const std::filesystem::path& path,
                       const bool include_compressed,
                       const std::vector<std::string>& custom) {
    const std::string filename = path.filename().string();
    if (filename == "manifest.jsonl" || filename == "summary.json" ||
        filename == "labels.jsonl") {
        return false;
    }
    const std::string extension = lower_extension(path);
    if (include_compressed && is_compressed(path)) {
        return true;
    }
    static constexpr std::string_view supported[] = {
        ".txt",  ".text", ".md",   ".markdown", ".html", ".htm", ".xml",
        ".json", ".jsonl", ".csv", ".tsv",      ".log",  ".cha",  ".yaml",
        ".yml",  ".c",    ".h",    ".cc",       ".hh",   ".cpp",  ".hpp",
        ".cxx",  ".hxx",  ".py",   ".pyw",      ".rs",   ".go",   ".java",
        ".kt",   ".kts",  ".swift", ".m",        ".mm",   ".cs",   ".php",
        ".js",   ".jsx",  ".ts",   ".tsx",      ".sh",   ".bash", ".zsh",
        ".fish", ".lua",  ".rb",   ".pl",       ".pm",   ".r",    ".sql",
        ".asm",  ".s",    ".inc",  ".cmake",    ".mk",   ".make", ".gradle",
        ".toml", ".ini",  ".conf", ".config",   ".glsl", ".vert", ".frag",
        ".wgsl",
    };
    return std::find(std::begin(supported), std::end(supported), extension) !=
               std::end(supported) ||
           std::find(custom.begin(), custom.end(), extension) != custom.end();
}

bool is_held_out_path(const std::filesystem::path& path) {
    std::string normalized = path.generic_string();
    std::transform(normalized.begin(), normalized.end(), normalized.begin(),
                   [](const char character) {
                       return static_cast<char>(std::tolower(
                           static_cast<unsigned char>(character)));
                   });
    static constexpr std::string_view held_out_segments[] = {
        "/validation/", "/valid/", "/test/", "/eval/", "/evaluation/",
    };
    return std::any_of(std::begin(held_out_segments), std::end(held_out_segments),
                       [&normalized](const std::string_view segment) {
                           return normalized.find(segment) != std::string::npos;
                       });
}

std::vector<std::filesystem::path> discover_sources(const TrainerOptions& options,
                                                     const bool held_out) {
    std::vector<std::filesystem::path> sources;
    const std::vector<std::string> custom = custom_extensions(options.formats_path);
    const auto iterator_options = std::filesystem::directory_options::skip_permission_denied |
                                  std::filesystem::directory_options::follow_directory_symlink;
    const auto discover_root = [&](const std::filesystem::path& root) {
        std::error_code error;
        if (!std::filesystem::is_directory(root, error)) {
            return;
        }
        for (std::filesystem::recursive_directory_iterator iterator(root,
                                                                     iterator_options,
                                                                     error),
             end;
             iterator != end; iterator.increment(error)) {
            if (error) {
                error.clear();
                continue;
            }
            const auto& entry = *iterator;
            if (!entry.is_regular_file(error)) {
                error.clear();
                continue;
            }
            if (is_supported_text(entry.path(), options.include_compressed, custom) &&
                is_held_out_path(entry.path()) == held_out) {
                sources.push_back(entry.path());
            }
        }
    };
    discover_root(options.corpus_root);
    for (const auto& root : options.extra_corpus_roots) {
        discover_root(root);
    }
    if (!held_out) {
        for (const auto& source : options.extra_source_files) {
            std::error_code error;
            if (std::filesystem::is_regular_file(source, error) &&
                is_supported_text(source, options.include_compressed, custom)) {
                sources.push_back(source);
            }
        }
    }
    std::sort(sources.begin(), sources.end());
    sources.erase(std::unique(sources.begin(), sources.end()), sources.end());
    return sources;
}

bool write_source_manifest(const std::filesystem::path& path,
                           const std::vector<std::filesystem::path>& sources) {
    std::ofstream output(path, std::ios::out | std::ios::trunc);
    if (!output) {
        return false;
    }
    for (const auto& source : sources) {
        output << source.string() << '\n';
    }
    return output.good();
}

bool write_run_manifest(const std::filesystem::path& path,
                        const TrainerOptions& options,
                        const std::uint64_t seed,
                        const std::size_t training_source_count,
                        const std::size_t validation_source_count,
                        const agentari::nn::ByteLanguageModel& model) {
    std::ofstream output(path, std::ios::out | std::ios::trunc);
    if (!output) {
        return false;
    }
    const auto& model_config = model.model_config();
    const auto& trainer_config = model.trainer_config();
    output << "AGENTARI_RUN_MANIFEST_V1\n"
           << "profile=" << options.model_profile << '\n'
           << "seed=" << seed << '\n'
           << "corpus=" << options.corpus_root.string() << '\n'
           << "extra_corpus_count=" << options.extra_corpus_roots.size() << '\n'
           << "extra_source_count=" << options.extra_source_files.size() << '\n'
           << "checkpoint=" << options.checkpoint_path.string() << '\n'
           << "training_source_count=" << training_source_count << '\n'
           << "validation_source_count=" << validation_source_count << '\n'
           << "sample_bytes=" << options.sample_bytes << '\n'
           << "windows_per_sample=" << options.windows_per_sample << '\n'
           << "updates_per_cycle=" << options.updates_per_cycle << '\n'
           << "checkpoint_every_cycles=" << options.checkpoint_every_cycles << '\n'
           << "prefetch=" << (options.prefetch_enabled ? "enabled" : "disabled") << '\n'
           << "evaluation_every_cycles=" << options.evaluation_every_cycles << '\n'
           << "validation_file_count=" << options.validation_file_count << '\n'
           << "validation_bytes=" << options.validation_bytes << '\n'
           << "validation_windows_per_file=" << options.validation_windows_per_file << '\n'
           << "source_mix=agentic:8,conversation:10,compressed:4,code:2,prose:2\n"
           << "compressed_sampling=sequential-resumable\n"
           << "wikipedia_rag_store="
           << (options.run_directory / "wikipedia-rag.bin").string() << '\n'
           << "vocabulary_size=" << model_config.vocabulary_size << '\n'
           << "maximum_sequence_length=" << model_config.maximum_sequence_length << '\n'
           << "model_dimension=" << model_config.model_dimension << '\n'
           << "layer_count=" << model_config.layer_count << '\n'
           << "attention_head_count=" << model_config.attention_head_count << '\n'
           << "key_value_head_count=" << model_config.key_value_head_count << '\n'
           << "feed_forward_dimension=" << model_config.feed_forward_dimension << '\n'
           << "qk_normalization=" << (model_config.qk_normalization ? "enabled" : "disabled") << '\n'
           << "activation_checkpointing="
           << (model_config.activation_checkpointing ? "enabled" : "disabled") << '\n'
           << "optimizer_state_storage="
           << (trainer_config.optimizer_state_storage ==
                       agentari::nn::AdamW::StateStorage::streamed_fp32
                   ? "streamed_fp32"
                   : "in_memory") << '\n'
           << "optimizer_state_directory="
           << trainer_config.optimizer_state_directory.string() << '\n'
           << "batch_size=" << trainer_config.batch_size << '\n'
           << "learning_rate=" << trainer_config.learning_rate << '\n'
           << "parameter_count=" << model.parameter_count() << '\n';
    return output.good();
}

enum class SourceKind : std::size_t {
    code = 0U,
    prose = 1U,
    conversation = 2U,
    compressed = 3U,
    agentic = 4U,
};

SourceKind source_kind(const std::filesystem::path& path) {
    if (is_compressed(path)) {
        return SourceKind::compressed;
    }
    std::string normalized = path.generic_string();
    std::transform(normalized.begin(), normalized.end(), normalized.begin(),
                   [](const char character) {
                       return static_cast<char>(std::tolower(
                           static_cast<unsigned char>(character)));
                   });
    if (normalized.find("/agenticdata/") != std::string::npos ||
        path.filename() == "agentic-train.txt") {
        return SourceKind::agentic;
    }
    if (normalized.find("/code/") != std::string::npos ||
        normalized.find("/the-vault/") != std::string::npos) {
        return SourceKind::code;
    }
    if (lower_extension(path) == ".cha" ||
        normalized.find("/chat/") != std::string::npos ||
        normalized.find("/conversation/") != std::string::npos) {
        return SourceKind::conversation;
    }
    static constexpr std::string_view code_extensions[] = {
        ".c",    ".h",    ".cc",   ".hh",   ".cpp",  ".hpp",  ".cxx",  ".hxx",
        ".py",   ".pyw",  ".rs",   ".go",   ".java", ".kt",   ".kts",  ".swift",
        ".m",    ".mm",   ".cs",   ".php",  ".js",   ".jsx",  ".ts",   ".tsx",
        ".sh",   ".bash", ".zsh",  ".fish", ".lua",  ".rb",   ".pl",   ".pm",
        ".r",    ".sql",  ".asm",  ".s",    ".inc",  ".cmake", ".mk",  ".make",
        ".gradle", ".glsl", ".vert", ".frag", ".wgsl",
    };
    if (std::find(std::begin(code_extensions), std::end(code_extensions),
                  lower_extension(path)) != std::end(code_extensions)) {
        return SourceKind::code;
    }
    return SourceKind::prose;
}

std::filesystem::path choose_source(const std::vector<std::filesystem::path>& sources,
                                    std::mt19937_64& random) {
    std::array<std::vector<std::size_t>, 5U> buckets;
    for (std::size_t index = 0U; index < sources.size(); ++index) {
        buckets[static_cast<std::size_t>(source_kind(sources[index]))].push_back(index);
    }
    // Conversation is deliberately dominant so a conversational interface is
    // trained mostly on turn-like text. Compressed sources (notably English
    // Wikipedia) retain a meaningful share and are traversed sequentially.
    static constexpr std::array<std::size_t, 5U> weights{2U, 2U, 10U, 4U, 8U};
    std::size_t total_weight = 0U;
    for (std::size_t bucket = 0U; bucket < buckets.size(); ++bucket) {
        if (!buckets[bucket].empty()) {
            total_weight += weights[bucket];
        }
    }
    std::uniform_int_distribution<std::size_t> bucket_distribution(0U, total_weight - 1U);
    std::size_t selected_weight = bucket_distribution(random);
    for (std::size_t bucket = 0U; bucket < buckets.size(); ++bucket) {
        if (buckets[bucket].empty()) {
            continue;
        }
        if (selected_weight < weights[bucket]) {
            const auto& candidates = buckets[bucket];
            std::uniform_int_distribution<std::size_t> source_distribution(
                0U, candidates.size() - 1U);
            return sources[candidates[source_distribution(random)]];
        }
        selected_weight -= weights[bucket];
    }
    throw std::runtime_error("could not choose a source from the discovered corpus");
}

std::string shell_quote(const std::filesystem::path& path) {
    std::string result{"'"};
    for (const char value : path.string()) {
        if (value == '\'') {
            result.append("'\\''");
        } else {
            result.push_back(value);
        }
    }
    result.push_back('\'');
    return result;
}

std::string decompressor_command(const std::filesystem::path& path) {
    const std::string extension = lower_extension(path);
    const char* program = extension == ".bz2" ? "bzip2 -dc" :
                          extension == ".gz" ? "gzip -dc" : "xz -dc";
    return std::string(program) + " -- " + shell_quote(path);
}

class SequentialCompressedSampler final {
public:
    SequentialCompressedSampler() = default;
    ~SequentialCompressedSampler() { close(); }

    SequentialCompressedSampler(const SequentialCompressedSampler&) = delete;
    SequentialCompressedSampler& operator=(const SequentialCompressedSampler&) = delete;

    std::vector<std::uint8_t> sample(const std::filesystem::path& path,
                                    const std::size_t maximum_bytes,
                                    const std::uint64_t resume_offset,
                                    std::size_t& offset) {
        if (stream_ == nullptr || path != path_) {
            open(path, resume_offset);
        }
        offset = static_cast<std::size_t>(offset_);
        std::vector<std::uint8_t> result = read(maximum_bytes);
        if (result.empty()) {
            // The final partial block has already been delivered. Wrap only
            // after the complete compressed source has been traversed.
            open(path, 0U);
            offset = 0U;
            result = read(maximum_bytes);
        }
        if (offset_ > std::numeric_limits<std::uint64_t>::max() - result.size()) {
            throw std::overflow_error("compressed source offset overflow");
        }
        offset_ += static_cast<std::uint64_t>(result.size());
        return result;
    }

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }
    [[nodiscard]] std::uint64_t next_offset() const noexcept { return offset_; }

private:
    FILE* stream_{nullptr};
    std::filesystem::path path_{};
    std::uint64_t offset_{0U};

    void close() noexcept {
        if (stream_ != nullptr) {
            (void)::pclose(stream_);
            stream_ = nullptr;
        }
        path_.clear();
        offset_ = 0U;
    }

    void open(const std::filesystem::path& path, const std::uint64_t resume_offset) {
        close();
        const std::string command = decompressor_command(path);
        stream_ = ::popen(command.c_str(), "r");
        if (stream_ == nullptr) {
            throw std::runtime_error("could not start decompressor for " + path.string());
        }
        path_ = path;
        discard(resume_offset);
    }

    void discard(const std::uint64_t bytes) {
        std::array<unsigned char, 8192U> buffer{};
        std::uint64_t remaining = bytes;
        while (remaining > 0U) {
            const std::size_t requested = static_cast<std::size_t>(std::min<std::uint64_t>(
                remaining, static_cast<std::uint64_t>(buffer.size())));
            const std::size_t count = std::fread(buffer.data(), sizeof(unsigned char), requested,
                                                  stream_);
            if (count == 0U) {
                if (std::ferror(stream_) != 0) {
                    throw std::runtime_error("could not resume compressed source " +
                                             path_.string());
                }
                // The file changed or a stale cursor exceeded its end.
                offset_ = 0U;
                return;
            }
            remaining -= static_cast<std::uint64_t>(count);
        }
        offset_ = bytes;
    }

    std::vector<std::uint8_t> read(const std::size_t maximum_bytes) {
        std::vector<std::uint8_t> result;
        result.reserve(maximum_bytes);
        std::array<unsigned char, 8192U> buffer{};
        while (result.size() < maximum_bytes) {
            const std::size_t requested = std::min(buffer.size(), maximum_bytes - result.size());
            const std::size_t count = std::fread(buffer.data(), sizeof(unsigned char), requested,
                                                  stream_);
            for (std::size_t index = 0U; index < count; ++index) {
                result.push_back(buffer[index]);
            }
            if (count < requested) {
                break;
            }
        }
        return result;
    }
};

struct CompressedCursorState final {
    std::filesystem::path path{};
    std::uint64_t next_offset{0U};
};

CompressedCursorState read_compressed_cursor_state(const std::filesystem::path& path) {
    std::ifstream input(path);
    CompressedCursorState state;
    std::string source;
    if (!(input >> std::quoted(source) >> state.next_offset)) {
        return {};
    }
    state.path = source;
    return state;
}

bool write_compressed_cursor_state(const std::filesystem::path& path,
                                   const CompressedCursorState& state) {
    const std::filesystem::path temporary = path.string() + ".tmp";
    std::ofstream output(temporary, std::ios::out | std::ios::trunc);
    if (!output) {
        return false;
    }
    output << std::quoted(state.path.string()) << ' ' << state.next_offset << '\n';
    output.flush();
    if (!output.good()) {
        return false;
    }
    std::error_code error;
    std::filesystem::rename(temporary, path, error);
    if (error) {
        std::filesystem::remove(temporary, error);
        return false;
    }
    return true;
}

std::vector<std::uint8_t> read_plain_sample(const std::filesystem::path& path,
                                           const std::size_t offset,
                                           const std::size_t maximum_bytes) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("could not open corpus source: " + path.string());
    }
    input.seekg(static_cast<std::streamoff>(offset));
    if (!input) {
        throw std::runtime_error("could not seek corpus source: " + path.string());
    }
    std::vector<std::uint8_t> result;
    result.reserve(maximum_bytes);
    char value = '\0';
    while (result.size() < maximum_bytes && input.get(value)) {
        result.push_back(static_cast<std::uint8_t>(static_cast<unsigned char>(value)));
    }
    return result;
}

std::size_t align_plain_sample_offset(const std::filesystem::path& path,
                                      const SourceKind kind,
                                      const std::size_t proposed_offset,
                                      const std::uintmax_t file_size) {
    if (proposed_offset == 0U || proposed_offset >= file_size) {
        return 0U;
    }
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        return proposed_offset;
    }
    input.seekg(static_cast<std::streamoff>(proposed_offset));
    if (!input) {
        return proposed_offset;
    }
    constexpr std::size_t maximum_alignment_scan = 64U * 1024U;
    const std::size_t available = static_cast<std::size_t>(
        std::min<std::uintmax_t>(file_size - proposed_offset,
                                 maximum_alignment_scan));
    std::string scan(available, '\0');
    input.read(scan.data(), static_cast<std::streamsize>(scan.size()));
    scan.resize(static_cast<std::size_t>(input.gcount()));
    if (kind == SourceKind::agentic) {
        static constexpr std::string_view marker = "<|im_start|>";
        const std::size_t marker_offset = scan.find(marker);
        if (marker_offset != std::string::npos) {
            return proposed_offset + marker_offset;
        }
    } else {
        const std::size_t newline = scan.find('\n');
        if (newline != std::string::npos && newline + 1U < scan.size()) {
            return proposed_offset + newline + 1U;
        }
    }
    // A random point in the final unterminated record is less useful than the
    // beginning of a complete document or trajectory.
    return 0U;
}

std::vector<std::uint8_t> sample_source(const std::filesystem::path& path,
                                       const TrainerOptions& options,
                                       std::mt19937_64& random,
                                       SequentialCompressedSampler& compressed_sampler,
                                       const std::uint64_t compressed_resume_offset,
                                       std::size_t& offset) {
    agentari::profile::Scope profile_scope(agentari::profile::Event::corpus_read);
    if (is_compressed(path)) {
        return compressed_sampler.sample(path, options.sample_bytes,
                                         compressed_resume_offset, offset);
    }
    std::error_code error;
    const std::uintmax_t file_size = std::filesystem::file_size(path, error);
    if (error) {
        throw std::runtime_error("could not stat corpus source: " + path.string());
    }
    const std::size_t maximum_offset = file_size > options.sample_bytes
                                           ? static_cast<std::size_t>(file_size -
                                                                      options.sample_bytes)
                                           : 0U;
    std::uniform_int_distribution<std::size_t> offset_distribution(0U, maximum_offset);
    offset = align_plain_sample_offset(path, source_kind(path),
                                       offset_distribution(random), file_size);
    return read_plain_sample(path, offset, options.sample_bytes);
}

struct PrefetchedSample final {
    std::filesystem::path source;
    std::vector<std::uint8_t> bytes;
    std::size_t source_offset{0U};
    CompressedCursorState compressed_cursor{};
    bool advances_compressed_cursor{false};
};

PrefetchedSample prepare_sample(
    const std::vector<std::filesystem::path>& training_sources,
    const TrainerOptions& options,
    std::mt19937_64& random,
    SequentialCompressedSampler& compressed_sampler,
    const CompressedCursorState& compressed_cursor) {
    PrefetchedSample prepared;
    prepared.source = choose_source(training_sources, random);
    const std::uint64_t resume_offset =
        is_compressed(prepared.source) && compressed_cursor.path == prepared.source
            ? compressed_cursor.next_offset
            : 0U;
    prepared.bytes = sample_source(prepared.source, options, random,
                                   compressed_sampler, resume_offset,
                                   prepared.source_offset);
    if (is_compressed(prepared.source)) {
        prepared.advances_compressed_cursor = true;
        prepared.compressed_cursor.path = compressed_sampler.path();
        prepared.compressed_cursor.next_offset = compressed_sampler.next_offset();
    }
    return prepared;
}

bool write_sample(const std::filesystem::path& path,
                  const std::vector<std::uint8_t>& sample) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        return false;
    }
    for (const std::uint8_t value : sample) {
        output.put(static_cast<char>(static_cast<unsigned char>(value)));
    }
    return output.good();
}

bool write_status(const std::filesystem::path& path, const TrainerStatus& status) {
    std::error_code error;
    std::filesystem::create_directories(path.parent_path(), error);
    if (error) {
        return false;
    }
    const std::filesystem::path temporary = path.string() + ".tmp";
    std::ofstream output(temporary, std::ios::out | std::ios::trunc);
    if (!output) {
        return false;
    }
    output << "AGENTARI_TRAINER_STATUS_V1\n"
           << "state=" << status.state << '\n'
           << "pid=" << status.process_id << '\n'
           << "cycle=" << status.cycle << '\n'
           << "total_updates=" << status.total_updates << '\n'
           << "total_training_tokens=" << status.total_training_tokens << '\n'
           << "cycle_updates=" << status.cycle_updates << '\n'
           << "sample_bytes=" << status.sample_bytes << '\n'
           << "source_offset=" << status.source_offset << '\n'
           << "loss=" << std::setprecision(8) << status.loss << '\n'
           << "tokens_per_second=" << status.tokens_per_second << '\n'
           << "bytes_per_second=" << status.bytes_per_second << '\n'
           << "updates_per_hour=" << status.updates_per_hour << '\n'
           << "mean_update_ms=" << status.mean_update_milliseconds << '\n'
           << "peak_rss_bytes=" << status.peak_rss_bytes << '\n'
           << "validation_loss=" << std::setprecision(8) << status.validation_loss << '\n'
           << "source=" << status.source.string() << '\n'
           << "checkpoint=" << status.checkpoint.string() << '\n'
           << "message=" << status.message << '\n';
    output.flush();
    if (!output.good()) {
        return false;
    }
    std::filesystem::rename(temporary, path, error);
    if (error) {
        std::filesystem::remove(temporary, error);
        return false;
    }
    return true;
}

std::uint64_t peak_resident_bytes() noexcept {
#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
    rusage usage{};
    if (::getrusage(RUSAGE_SELF, &usage) != 0 || usage.ru_maxrss < 0) {
        return 0U;
    }
#if defined(__APPLE__)
    return static_cast<std::uint64_t>(usage.ru_maxrss);
#else
    return static_cast<std::uint64_t>(usage.ru_maxrss) * 1024U;
#endif
#else
    return 0U;
#endif
}

bool write_profile_report(const std::filesystem::path& path,
                          const agentari::profile::Snapshot& snapshot) {
    const std::filesystem::path temporary = path.string() + ".tmp";
    std::ofstream output(temporary, std::ios::out | std::ios::trunc);
    if (!output) {
        return false;
    }
    output << "AGENTARI_PROFILE_V1\n"
           << "training_tokens=" << snapshot.training_tokens << '\n'
           << "training_bytes=" << snapshot.training_bytes << '\n'
           << "optimizer_updates=" << snapshot.optimizer_updates << '\n'
           << "update_nanoseconds=" << snapshot.update_nanoseconds << '\n'
           << "peak_rss_bytes=" << peak_resident_bytes() << '\n'
           << "event\tcalls\tnanoseconds\tbytes\n";
    for (std::size_t index = 0U; index < agentari::profile::event_count; ++index) {
        const auto event = static_cast<agentari::profile::Event>(index);
        const agentari::profile::Counter& counter = snapshot.events[index];
        output << agentari::profile::event_name(event) << '\t'
               << counter.calls << '\t' << counter.nanoseconds << '\t'
               << counter.bytes << '\n';
    }
    output.flush();
    if (!output.good()) {
        return false;
    }
    std::error_code error;
    std::filesystem::rename(temporary, path, error);
    if (error) {
        std::filesystem::remove(path, error);
        error.clear();
        std::filesystem::rename(temporary, path, error);
    }
    return !error;
}

void append_log(const std::filesystem::path& path, const std::string_view message) {
    std::error_code error;
    std::filesystem::create_directories(path.parent_path(), error);
    std::ofstream output(path, std::ios::out | std::ios::app);
    if (output) {
        const auto now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
        output << std::put_time(std::localtime(&now), "%Y-%m-%d %H:%M:%S") << ' ' << message
               << '\n';
    }
}

void print_usage(const char* program) {
    std::cout << "Usage: " << program << " [options]\n"
              << "  --corpus PATH                 One recursive corpus root\n"
              << "  --extra-corpus PATH           Additional recursive corpus root; repeatable\n"
              << "  --extra-source PATH           Additional prepared source file; repeatable\n"
              << "  --run-directory PATH          Checkpoint, status, and temporary files\n"
              << "  --checkpoint PATH             Model checkpoint to load/save\n"
              << "  --no-checkpoint               Probe without loading or saving model state\n"
              << "  --status PATH                 Status file\n"
              << "  --log PATH                    Training log\n"
              << "  --formats PATH               Extra file extensions, one per line\n"
              << "  --sample-bytes N              Bytes per selected source block (default 65536)\n"
              << "  --windows-per-sample N       Windows per sampled file\n"
              << "  --updates-per-cycle N         Optimizer updates per cycle\n"
              << "  --checkpoint-every-cycles N   Save periodically and on graceful stop\n"
              << "  --cycle-delay-ms N            Pause between cycles\n"
              << "  --no-prefetch                 Disable one-sample asynchronous read-ahead\n"
              << "  --profile                     Enable low-overhead hot-path counters\n"
              << "  --persist-samples             Keep the latest exact sample.bin for reproduction\n"
              << "  --stream-optimizer-state     Keep exact FP32 AdamW moments on disk to reduce RAM\n"
              << "  --optimizer-state-directory PATH  Directory for streamed optimizer moments\n"
              << "  --in-memory-optimizer        Keep AdamW moments in RAM (default)\n"
              << "  Compressed sources are streamed sequentially and resume from a cursor.\n"
              << "  --evaluation-every-cycles N   Held-out evaluation frequency (0 disables)\n"
              << "  --validation-file-count N     Held-out files per evaluation\n"
              << "  --validation-bytes N          Prefix bytes per held-out file\n"
              << "  --validation-windows N        Windows per held-out file\n"
              << "  --training-sequence-length N  Override profile training window\n"
              << "  --batch-size N                Override sequential gradient micro-batch count\n"
              << "  --window-stride N             Override training-window stride\n"
              << "  --seed N                      Deterministic source-selection seed\n"
              << "  --workers N                  Worker threads (0 = logical CPUs minus two)\n"
              << "  --max-cpu-usage PCT          Cap the worker-thread budget\n"
              << "  --model-profile NAME         legacy, context-512, long-context, ambitious, dense-500m-12k, dense-500m-16k, dense-700m-12k, dense-700m-24k, dense-750m-16k, or dense-1b-24k\n"
              << "  --no-compressed               Ignore .bz2/.gz/.xz sources\n"
              << "  --help                        Show this help\n";
}

bool parse_arguments(const int argc, char** argv, TrainerOptions& options) {
    auto next_value = [argc, argv](int& index, std::string_view option) {
        if (index + 1 >= argc) {
            throw std::invalid_argument("missing value for " + std::string(option));
        }
        ++index;
        return std::string_view(argv[index]);
    };
    try {
        for (int index = 1; index < argc; ++index) {
            const std::string_view argument(argv[index]);
            if (argument == "--help") {
                print_usage(argv[0]);
                return false;
            }
            if (argument == "--no-compressed") {
                options.include_compressed = false;
                continue;
            }
            if (argument == "--no-prefetch") {
                options.prefetch_enabled = false;
                continue;
            }
            if (argument == "--profile") {
                options.profiling_enabled = true;
                continue;
            }
            if (argument == "--persist-samples") {
                options.persist_samples = true;
                continue;
            }
            if (argument == "--no-checkpoint") {
                options.checkpoint_enabled = false;
                options.checkpoint_path.clear();
                continue;
            }
            if (argument == "--stream-optimizer-state") {
                options.stream_optimizer_state = true;
                continue;
            }
            if (argument == "--in-memory-optimizer") {
                options.stream_optimizer_state = false;
                options.optimizer_state_directory.clear();
                continue;
            }
            if (argument == "--model-profile") {
                options.model_profile = std::string(next_value(index, argument));
                continue;
            }
            if (argument == "--extra-corpus") {
                options.extra_corpus_roots.push_back(
                    absolute_path(next_value(index, argument)));
                continue;
            }
            if (argument == "--extra-source") {
                options.extra_source_files.push_back(
                    absolute_path(next_value(index, argument)));
                continue;
            }
            if (argument == "--corpus") {
                options.corpus_root = absolute_path(next_value(index, argument));
            } else if (argument == "--run-directory") {
                options.run_directory = absolute_path(next_value(index, argument));
            } else if (argument == "--checkpoint") {
                options.checkpoint_path = absolute_path(next_value(index, argument));
            } else if (argument == "--status") {
                options.status_path = absolute_path(next_value(index, argument));
            } else if (argument == "--log") {
                options.log_path = absolute_path(next_value(index, argument));
            } else if (argument == "--formats") {
                options.formats_path = absolute_path(next_value(index, argument));
            } else if (argument == "--optimizer-state-directory") {
                options.optimizer_state_directory =
                    absolute_path(next_value(index, argument));
                options.stream_optimizer_state = true;
            } else {
                std::size_t value = 0U;
                const std::string_view text = next_value(index, argument);
                if (!parse_size(text, value)) {
                    throw std::invalid_argument("invalid value for " + std::string(argument));
                }
                if (argument == "--sample-bytes") {
                    options.sample_bytes = value;
                } else if (argument == "--windows-per-sample") {
                    options.windows_per_sample = value;
                } else if (argument == "--updates-per-cycle") {
                    options.updates_per_cycle = value;
                } else if (argument == "--checkpoint-every-cycles") {
                    options.checkpoint_every_cycles = value;
                } else if (argument == "--cycle-delay-ms") {
                    options.cycle_delay_milliseconds = value;
                } else if (argument == "--evaluation-every-cycles") {
                    options.evaluation_every_cycles = value;
                } else if (argument == "--validation-file-count") {
                    options.validation_file_count = value;
                } else if (argument == "--validation-bytes") {
                    options.validation_bytes = value;
                } else if (argument == "--validation-windows") {
                    options.validation_windows_per_file = value;
                } else if (argument == "--training-sequence-length") {
                    options.training_sequence_length = value;
                } else if (argument == "--batch-size") {
                    options.training_batch_size = value;
                } else if (argument == "--window-stride") {
                    options.training_window_stride = value;
                } else if (argument == "--seed") {
                    options.random_seed = static_cast<std::uint64_t>(value);
                } else if (argument == "--workers") {
                    options.workers = value;
                } else if (argument == "--max-cpu-usage") {
                    options.max_cpu_usage_percent = value;
                } else {
                    throw std::invalid_argument("unknown option: " + std::string(argument));
                }
            }
        }
    } catch (const std::exception& exception) {
        std::cerr << "trainer option error: " << exception.what() << '\n';
        return false;
    }
    if (options.sample_bytes < 2U || options.windows_per_sample == 0U ||
        options.updates_per_cycle == 0U || options.validation_file_count == 0U ||
        options.validation_bytes < 2U || options.validation_windows_per_file == 0U) {
        std::cerr << "sample-bytes and validation-bytes must be at least 2; window, file, and update limits must be positive\n";
        return false;
    }
    if (options.max_cpu_usage_percent == 0U ||
        options.max_cpu_usage_percent > agentari::parallel::hard_max_cpu_usage_percent) {
        std::cerr << "max-cpu-usage must be between 1 and "
                  << agentari::parallel::hard_max_cpu_usage_percent << '\n';
        return false;
    }
    if (options.checkpoint_enabled && options.checkpoint_path.empty()) {
        options.checkpoint_path = options.run_directory / "byte-transformer-automated.checkpoint";
    }
    if (options.status_path.empty()) {
        options.status_path = options.run_directory / "trainer.status";
    }
    if (options.log_path.empty()) {
        options.log_path = options.run_directory / "trainer.log";
    }
    if (options.stream_optimizer_state && options.optimizer_state_directory.empty()) {
        options.optimizer_state_directory = options.run_directory / "optimizer-state";
    }
    options.formats_path = absolute_path(options.formats_path);
    return true;
}

class SignalBridge final {
public:
    explicit SignalBridge(std::atomic_bool& stop_requested) : stop_requested_(stop_requested) {
        watcher_ = std::thread([this] {
            while (!finished_.load(std::memory_order_acquire)) {
                if (stop_signal != 0) {
                    stop_requested_.store(true, std::memory_order_release);
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
        });
    }

    ~SignalBridge() {
        finished_.store(true, std::memory_order_release);
        if (watcher_.joinable()) {
            watcher_.join();
        }
    }

    SignalBridge(const SignalBridge&) = delete;
    SignalBridge& operator=(const SignalBridge&) = delete;

private:
    std::atomic_bool& stop_requested_;
    std::atomic_bool finished_{false};
    std::thread watcher_{};
};

}  // namespace

int main(int argc, char** argv) {
    TrainerOptions options;
    try {
        if (!parse_arguments(argc, argv, options)) {
            return argc > 1 && std::string_view(argv[1]) == "--help" ? EXIT_SUCCESS : EXIT_FAILURE;
        }
    } catch (const std::exception& exception) {
        std::cerr << "trainer startup error: " << exception.what() << '\n';
        return EXIT_FAILURE;
    }

    std::error_code error;
    std::filesystem::create_directories(options.run_directory, error);
    if (error) {
        std::cerr << "could not create trainer run directory: " << error.message() << '\n';
        return EXIT_FAILURE;
    }
    std::signal(SIGINT, handle_stop_signal);
    std::signal(SIGTERM, handle_stop_signal);
    agentari::parallel::set_default_worker_count(options.workers);
    agentari::parallel::set_max_cpu_usage_percent(options.max_cpu_usage_percent);
    agentari::profile::reset();
    agentari::profile::set_enabled(options.profiling_enabled);

    TrainerStatus status;
    status.process_id = current_process_id();
    status.checkpoint = options.checkpoint_path;
    status.state = "running";
    status.message = "discovering corpus";
    (void)write_status(options.status_path, status);
    append_log(options.log_path,
               "trainer started corpus=" + options.corpus_root.string() +
                   " profile=" + options.model_profile +
                   " workers=" + std::to_string(agentari::parallel::default_worker_count()) +
                   " max_cpu_usage=" + std::to_string(options.max_cpu_usage_percent));

    try {
        agentari::nn::TransformerConfig model_config =
            agentari::nn::ByteLanguageModel::model_config_for_profile(options.model_profile);
        agentari::nn::TrainerConfig trainer_config =
            agentari::nn::ByteLanguageModel::trainer_config_for_profile(options.model_profile);
        if (options.training_sequence_length > 0U) {
            trainer_config.maximum_sequence_length = options.training_sequence_length;
        }
        if (options.training_batch_size > 0U) {
            trainer_config.batch_size = options.training_batch_size;
        }
        if (options.training_window_stride > 0U) {
            trainer_config.window_stride = options.training_window_stride;
        }
        if (options.stream_optimizer_state) {
            trainer_config.optimizer_state_storage =
                agentari::nn::AdamW::StateStorage::streamed_fp32;
            trainer_config.optimizer_state_directory = options.optimizer_state_directory;
        }
        agentari::nn::ByteLanguageModel model(std::move(model_config),
                                               std::move(trainer_config));
        if (options.checkpoint_enabled &&
            std::filesystem::is_regular_file(options.checkpoint_path, error)) {
            model.load_checkpoint(options.checkpoint_path.string());
            status.total_updates = model.optimizer_update_count();
            status.message = "checkpoint loaded";
        }

        const std::vector<std::filesystem::path> training_sources = discover_sources(options, false);
        const std::vector<std::filesystem::path> validation_sources = discover_sources(options, true);
        if (training_sources.empty()) {
            throw std::runtime_error("no supported training text sources found under " +
                                     options.corpus_root.string());
        }
        const std::uint64_t effective_seed = options.random_seed != 0U
                                                 ? options.random_seed
                                                 : static_cast<std::uint64_t>(
                                                       std::chrono::steady_clock::now()
                                                           .time_since_epoch()
                                                           .count()) ^
                                                       status.process_id;
        if (!write_source_manifest(options.run_directory / "training-sources.txt",
                                   training_sources) ||
            !write_source_manifest(options.run_directory / "validation-sources.txt",
                                   validation_sources) ||
            !write_run_manifest(options.run_directory / "run-manifest.txt", options,
                                effective_seed, training_sources.size(),
                                validation_sources.size(), model)) {
            throw std::runtime_error("could not write trainer provenance manifest");
        }
        append_log(options.log_path,
                   "corpus discovered training_sources=" +
                       std::to_string(training_sources.size()) +
                       " validation_sources=" + std::to_string(validation_sources.size()) +
                       " seed=" + std::to_string(effective_seed));

        std::atomic_bool stop_requested{false};
        SignalBridge signal_bridge(stop_requested);
        std::mt19937_64 random(effective_seed);
        const std::filesystem::path sample_path = options.run_directory / "sample.bin";
        const std::filesystem::path compressed_cursor_path =
            options.run_directory / "compressed-cursor.state";
        CompressedCursorState compressed_cursor =
            read_compressed_cursor_state(compressed_cursor_path);
        SequentialCompressedSampler compressed_sampler;
        agentari::retrieval::LosslessRagStore wikipedia_rag(
            options.run_directory / "wikipedia-rag.bin");
        if (!wikipedia_rag.healthy()) {
            append_log(options.log_path,
                       "wikipedia RAG disabled: " + wikipedia_rag.error());
        }
        bool checkpoint_dirty = false;

        std::future<PrefetchedSample> prefetched_sample;
        const auto launch_prefetch = [&]() {
            const CompressedCursorState cursor_snapshot = compressed_cursor;
            return std::async(std::launch::async,
                              [&training_sources, &options, &random,
                               &compressed_sampler, cursor_snapshot]() {
                return prepare_sample(training_sources, options, random,
                                      compressed_sampler, cursor_snapshot);
            });
        };
        if (options.prefetch_enabled) {
            prefetched_sample = launch_prefetch();
        }

        while (!stop_requested.load(std::memory_order_acquire)) {
            PrefetchedSample prepared;
            if (options.prefetch_enabled) {
                agentari::profile::Scope wait_profile(
                    agentari::profile::Event::prefetch_wait);
                prepared = prefetched_sample.get();
            } else {
                prepared = prepare_sample(training_sources, options, random,
                                          compressed_sampler, compressed_cursor);
            }
            if (prepared.advances_compressed_cursor) {
                compressed_cursor = prepared.compressed_cursor;
                if (!write_compressed_cursor_state(compressed_cursor_path, compressed_cursor)) {
                    throw std::runtime_error("could not save compressed source cursor");
                }
            }
            if (options.prefetch_enabled &&
                !stop_requested.load(std::memory_order_acquire)) {
                // Read/decompress the next bounded sample while this one is
                // using CPU for forward/backward computation.
                prefetched_sample = launch_prefetch();
            }
            if (prepared.bytes.size() < 2U) {
                append_log(options.log_path,
                           "sample failed source=" + prepared.source.string());
                continue;
            }
            if (options.persist_samples && !write_sample(sample_path, prepared.bytes)) {
                append_log(options.log_path,
                           "sample persistence failed source=" + prepared.source.string());
                continue;
            }
            if (wikipedia_rag.healthy() && is_wikipedia_source(prepared.source) &&
                !prepared.bytes.empty()) {
                agentari::profile::Scope rag_profile(agentari::profile::Event::rag_append,
                                                      prepared.bytes.size());
                if (!wikipedia_rag.append(prepared.source.string(),
                                          static_cast<std::uint64_t>(prepared.source_offset),
                                          exact_bytes(prepared.bytes))) {
                    append_log(options.log_path,
                               "wikipedia RAG append failed: " + wikipedia_rag.error());
                }
            }

            status.cycle += 1U;
            status.source = prepared.source;
            status.source_offset = prepared.source_offset;
            status.sample_bytes = prepared.bytes.size();
            status.cycle_updates = 0U;
            status.loss = 0.0F;
            status.message = "training sampled source";
            (void)write_status(options.status_path, status);

            agentari::nn::ByteTrainingConfig training;
            training.maximum_bytes_per_file = prepared.bytes.size();
            training.maximum_windows_per_file = options.windows_per_sample;
            training.maximum_updates = options.updates_per_cycle;
            training.epochs = options.updates_per_cycle + 1U;
            // The outer loop owns checkpoint cadence. This prevents large
            // models from rewriting multi-gigabyte state after every sample.
            training.checkpoint_every_updates = 0U;
            training.checkpoint_path.clear();
            // The outer sampler already chooses the corpus position. Keeping
            // this false makes the recorded source offset faithful and lets a
            // sequential Wikipedia cursor eventually expose every block.
            training.randomize_source_offsets = false;
            const agentari::nn::ByteTrainingReport report =
                model.train_bytes(prepared.bytes, training, stop_requested);
            status.cycle_updates = report.optimizer_updates;
            status.total_updates = model.optimizer_update_count();
            if (report.token_count >
                std::numeric_limits<std::uint64_t>::max() - status.total_training_tokens) {
                throw std::overflow_error("trainer total token count overflow");
            }
            status.total_training_tokens += report.token_count;
            checkpoint_dirty = checkpoint_dirty || report.optimizer_updates > 0U;
            status.loss = report.mean_loss;
            const agentari::profile::Snapshot profile = agentari::profile::snapshot();
            status.peak_rss_bytes = peak_resident_bytes();
            if (profile.update_nanoseconds > 0U) {
                const double elapsed_seconds =
                    static_cast<double>(profile.update_nanoseconds) / 1.0e9;
                status.tokens_per_second =
                    static_cast<double>(profile.training_tokens) / elapsed_seconds;
                status.bytes_per_second =
                    static_cast<double>(profile.training_bytes) / elapsed_seconds;
                status.updates_per_hour =
                    static_cast<double>(profile.optimizer_updates) * 3600.0 /
                    elapsed_seconds;
                status.mean_update_milliseconds =
                    static_cast<double>(profile.update_nanoseconds) /
                    static_cast<double>(profile.optimizer_updates) / 1.0e6;
            }
            if (options.profiling_enabled &&
                !write_profile_report(options.run_directory / "profile.status", profile)) {
                append_log(options.log_path, "could not write profiling status");
            }
            status.validation_loss = -1.0F;
            if (!report.stopped && !validation_sources.empty() &&
                options.evaluation_every_cycles > 0U &&
                status.cycle % options.evaluation_every_cycles == 0U) {
                const std::size_t evaluation_count = std::min(
                    options.validation_file_count, validation_sources.size());
                agentari::nn::ByteEvaluationConfig evaluation;
                evaluation.source_files.assign(validation_sources.begin(),
                                               validation_sources.begin() +
                                                   static_cast<std::ptrdiff_t>(evaluation_count));
                evaluation.maximum_bytes_per_file = options.validation_bytes;
                evaluation.maximum_windows_per_file = options.validation_windows_per_file;
                const agentari::nn::ByteEvaluationReport validation = model.evaluate(evaluation);
                status.validation_loss = validation.mean_loss;
            }
            if (options.checkpoint_enabled && checkpoint_dirty &&
                options.checkpoint_every_cycles > 0U &&
                status.cycle % options.checkpoint_every_cycles == 0U) {
                status.message = "saving periodic checkpoint";
                (void)write_status(options.status_path, status);
                model.save_checkpoint(options.checkpoint_path.string());
                checkpoint_dirty = false;
                append_log(options.log_path,
                           "checkpoint saved cycle=" + std::to_string(status.cycle));
            }
            status.message = report.stopped ? "stop requested at update boundary" : "cycle complete";
            (void)write_status(options.status_path, status);
            std::ostringstream log_line;
            log_line << "cycle=" << status.cycle << " updates=" << report.optimizer_updates
                     << " total_updates=" << status.total_updates << " loss=" << std::fixed
                     << std::setprecision(6) << report.mean_loss << " source="
                     << prepared.source.string() << " offset=" << prepared.source_offset;
            if (status.validation_loss >= 0.0F) {
                log_line << " validation_loss=" << std::setprecision(6)
                         << status.validation_loss;
            }
            append_log(options.log_path, log_line.str());

            for (std::size_t delay = 0U;
                 delay < options.cycle_delay_milliseconds &&
                 !stop_requested.load(std::memory_order_acquire);
                 delay += 25U) {
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
        }
        if (options.checkpoint_enabled && checkpoint_dirty) {
            status.message = "saving final checkpoint";
            (void)write_status(options.status_path, status);
            model.save_checkpoint(options.checkpoint_path.string());
            checkpoint_dirty = false;
            append_log(options.log_path, "final checkpoint saved");
        }
        status.state = "stopped";
        status.message = options.checkpoint_enabled
                             ? "stop requested; checkpoint is safe to resume"
                             : "stop requested; checkpointing was disabled";
        (void)write_status(options.status_path, status);
        append_log(options.log_path, "trainer stopped total_updates=" +
                                      std::to_string(status.total_updates));
        std::filesystem::remove(sample_path, error);
        return EXIT_SUCCESS;
    } catch (const std::exception& exception) {
        status.state = "failed";
        status.message = exception.what();
        (void)write_status(options.status_path, status);
        append_log(options.log_path, std::string("trainer failed: ") + exception.what());
        std::cerr << "agentari trainer failed: " << exception.what() << '\n';
        return EXIT_FAILURE;
    }
}
