#include "agentari/ByteLanguageModel.hpp"
#include "agentari/Parallel.hpp"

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
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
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
    std::filesystem::path run_directory{default_run_root()};
    std::filesystem::path checkpoint_path{};
    std::filesystem::path status_path{};
    std::filesystem::path log_path{};
    std::filesystem::path formats_path{"agentari-training-formats.txt"};
    std::size_t sample_bytes{65536U};
    std::size_t windows_per_sample{64U};
    std::size_t updates_per_cycle{10U};
    std::size_t cycle_delay_milliseconds{100U};
    std::size_t compressed_skip_bytes{16U * 1024U * 1024U};
    std::size_t evaluation_every_cycles{100U};
    std::size_t validation_file_count{4U};
    std::size_t validation_bytes{65536U};
    std::size_t validation_windows_per_file{16U};
    std::size_t workers{0U};
    std::size_t max_cpu_usage_percent{100U};
    std::uint64_t random_seed{0U};
    std::string model_profile{"legacy"};
    bool include_compressed{true};
};

struct TrainerStatus final {
    std::string state{"starting"};
    std::uint64_t process_id{0U};
    std::size_t cycle{0U};
    std::size_t total_updates{0U};
    std::size_t cycle_updates{0U};
    std::size_t sample_bytes{0U};
    std::size_t source_offset{0U};
    float loss{0.0F};
    float validation_loss{-1.0F};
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
                   [](const unsigned char value) {
                       return static_cast<char>(std::tolower(value));
                   });
    return extension;
}

bool is_compressed(const std::filesystem::path& path) {
    const std::string extension = lower_extension(path);
    return extension == ".bz2" || extension == ".gz" || extension == ".xz";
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
                       [](const unsigned char value) {
                           return static_cast<char>(std::tolower(value));
                       });
        extensions.push_back(std::move(extension));
    }
    return extensions;
}

bool is_supported_text(const std::filesystem::path& path,
                       const bool include_compressed,
                       const std::vector<std::string>& custom) {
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
                   [](const unsigned char value) {
                       return static_cast<char>(std::tolower(value));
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
    std::error_code error;
    if (!std::filesystem::is_directory(options.corpus_root, error)) {
        return sources;
    }
    const std::vector<std::string> custom = custom_extensions(options.formats_path);
    const auto iterator_options = std::filesystem::directory_options::skip_permission_denied |
                                  std::filesystem::directory_options::follow_directory_symlink;
    for (std::filesystem::recursive_directory_iterator iterator(options.corpus_root,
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
    std::sort(sources.begin(), sources.end());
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
           << "checkpoint=" << options.checkpoint_path.string() << '\n'
           << "training_source_count=" << training_source_count << '\n'
           << "validation_source_count=" << validation_source_count << '\n'
           << "sample_bytes=" << options.sample_bytes << '\n'
           << "windows_per_sample=" << options.windows_per_sample << '\n'
           << "updates_per_cycle=" << options.updates_per_cycle << '\n'
           << "evaluation_every_cycles=" << options.evaluation_every_cycles << '\n'
           << "validation_file_count=" << options.validation_file_count << '\n'
           << "validation_bytes=" << options.validation_bytes << '\n'
           << "validation_windows_per_file=" << options.validation_windows_per_file << '\n'
           << "vocabulary_size=" << model_config.vocabulary_size << '\n'
           << "maximum_sequence_length=" << model_config.maximum_sequence_length << '\n'
           << "model_dimension=" << model_config.model_dimension << '\n'
           << "layer_count=" << model_config.layer_count << '\n'
           << "attention_head_count=" << model_config.attention_head_count << '\n'
           << "key_value_head_count=" << model_config.key_value_head_count << '\n'
           << "feed_forward_dimension=" << model_config.feed_forward_dimension << '\n'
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
};

SourceKind source_kind(const std::filesystem::path& path) {
    if (is_compressed(path)) {
        return SourceKind::compressed;
    }
    const std::string normalized = path.generic_string();
    if (normalized.find("/code/") != std::string::npos ||
        normalized.find("/the-vault/") != std::string::npos) {
        return SourceKind::code;
    }
    if (lower_extension(path) == ".cha") {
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
    std::array<std::vector<std::size_t>, 4U> buckets;
    for (std::size_t index = 0U; index < sources.size(); ++index) {
        buckets[static_cast<std::size_t>(source_kind(sources[index]))].push_back(index);
    }
    // Code gets a strong share without starving prose or conversation. The
    // compressed dump is intentionally sampled less often because each window
    // requires a decompressor pass.
    static constexpr std::array<std::size_t, 4U> weights{4U, 3U, 2U, 1U};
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

std::string decompressor_command(const std::filesystem::path& path,
                                 const std::size_t offset,
                                 const std::size_t maximum_bytes) {
    const std::string extension = lower_extension(path);
    const char* program = extension == ".bz2" ? "bzip2 -dc" :
                          extension == ".gz" ? "gzip -dc" : "xz -dc";
    return std::string(program) + " -- " + shell_quote(path) + " | tail -c +" +
           std::to_string(offset + 1U) + " | head -c " + std::to_string(maximum_bytes);
}

std::vector<std::size_t> read_compressed_sample(const std::filesystem::path& path,
                                                const std::size_t offset,
                                                const std::size_t maximum_bytes) {
    const std::string command = decompressor_command(path, offset, maximum_bytes);
    FILE* stream = ::popen(command.c_str(), "r");
    if (stream == nullptr) {
        throw std::runtime_error("could not start decompressor for " + path.string());
    }
    std::vector<std::size_t> result;
    result.reserve(maximum_bytes);
    std::array<unsigned char, 8192U> buffer{};
    while (result.size() < maximum_bytes) {
        const std::size_t requested = std::min(buffer.size(), maximum_bytes - result.size());
        const std::size_t count = std::fread(buffer.data(), sizeof(unsigned char), requested,
                                              stream);
        for (std::size_t index = 0U; index < count; ++index) {
            result.push_back(static_cast<std::size_t>(buffer[index]));
        }
        if (count < requested) {
            break;
        }
    }
    (void)::pclose(stream);
    return result;
}

std::vector<std::size_t> read_plain_sample(const std::filesystem::path& path,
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
    std::vector<std::size_t> result;
    result.reserve(maximum_bytes);
    char value = '\0';
    while (result.size() < maximum_bytes && input.get(value)) {
        result.push_back(static_cast<std::size_t>(static_cast<unsigned char>(value)));
    }
    return result;
}

std::vector<std::size_t> sample_source(const std::filesystem::path& path,
                                       const TrainerOptions& options,
                                       std::mt19937_64& random,
                                       std::size_t& offset) {
    std::error_code error;
    const std::uintmax_t file_size = std::filesystem::file_size(path, error);
    if (error) {
        throw std::runtime_error("could not stat corpus source: " + path.string());
    }
    const std::size_t maximum_offset = is_compressed(path)
                                           ? options.compressed_skip_bytes
                                           : file_size > options.sample_bytes
                                                 ? static_cast<std::size_t>(file_size -
                                                                            options.sample_bytes)
                                                 : 0U;
    std::uniform_int_distribution<std::size_t> offset_distribution(0U, maximum_offset);
    offset = offset_distribution(random);
    if (is_compressed(path)) {
        return read_compressed_sample(path, offset, options.sample_bytes);
    }
    return read_plain_sample(path, offset, options.sample_bytes);
}

bool write_sample(const std::filesystem::path& path,
                  const std::vector<std::size_t>& sample) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        return false;
    }
    for (const std::size_t value : sample) {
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
           << "cycle_updates=" << status.cycle_updates << '\n'
           << "sample_bytes=" << status.sample_bytes << '\n'
           << "source_offset=" << status.source_offset << '\n'
           << "loss=" << std::setprecision(8) << status.loss << '\n'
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
              << "  --run-directory PATH          Checkpoint, status, and temporary files\n"
              << "  --checkpoint PATH             Model checkpoint to load/save\n"
              << "  --status PATH                 Status file\n"
              << "  --log PATH                    Training log\n"
              << "  --formats PATH               Extra file extensions, one per line\n"
              << "  --sample-bytes N              Random bytes per cycle (default 65536)\n"
              << "  --windows-per-sample N       Windows per sampled file\n"
              << "  --updates-per-cycle N         Optimizer updates per cycle\n"
              << "  --cycle-delay-ms N            Pause between cycles\n"
              << "  --compressed-skip-bytes N     Random decompressed skip bound\n"
              << "  --evaluation-every-cycles N   Held-out evaluation frequency (0 disables)\n"
              << "  --validation-file-count N     Held-out files per evaluation\n"
              << "  --validation-bytes N          Prefix bytes per held-out file\n"
              << "  --validation-windows N        Windows per held-out file\n"
              << "  --seed N                      Deterministic source-selection seed\n"
              << "  --workers N                  Worker threads (0 = logical CPUs minus two)\n"
              << "  --max-cpu-usage PCT          Cap the worker-thread budget\n"
              << "  --model-profile NAME         legacy, context-512, long-context, or ambitious\n"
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
            if (argument == "--model-profile") {
                options.model_profile = std::string(next_value(index, argument));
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
                } else if (argument == "--cycle-delay-ms") {
                    options.cycle_delay_milliseconds = value;
                } else if (argument == "--compressed-skip-bytes") {
                    options.compressed_skip_bytes = value;
                } else if (argument == "--evaluation-every-cycles") {
                    options.evaluation_every_cycles = value;
                } else if (argument == "--validation-file-count") {
                    options.validation_file_count = value;
                } else if (argument == "--validation-bytes") {
                    options.validation_bytes = value;
                } else if (argument == "--validation-windows") {
                    options.validation_windows_per_file = value;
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
    if (options.max_cpu_usage_percent == 0U || options.max_cpu_usage_percent > 100U) {
        std::cerr << "max-cpu-usage must be between 1 and 100\n";
        return false;
    }
    if (options.checkpoint_path.empty()) {
        options.checkpoint_path = options.run_directory / "byte-transformer-automated.checkpoint";
    }
    if (options.status_path.empty()) {
        options.status_path = options.run_directory / "trainer.status";
    }
    if (options.log_path.empty()) {
        options.log_path = options.run_directory / "trainer.log";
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
        agentari::nn::ByteLanguageModel model(
            agentari::nn::ByteLanguageModel::model_config_for_profile(options.model_profile),
            agentari::nn::ByteLanguageModel::trainer_config_for_profile(options.model_profile));
        if (std::filesystem::is_regular_file(options.checkpoint_path, error)) {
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

        while (!stop_requested.load(std::memory_order_acquire)) {
            const std::filesystem::path source = choose_source(training_sources, random);
            std::size_t source_offset = 0U;
            const std::vector<std::size_t> sample =
                sample_source(source, options, random, source_offset);
            if (sample.size() < 2U || !write_sample(sample_path, sample)) {
                append_log(options.log_path, "sample failed source=" + source.string());
                continue;
            }

            status.cycle += 1U;
            status.source = source;
            status.source_offset = source_offset;
            status.sample_bytes = sample.size();
            status.cycle_updates = 0U;
            status.loss = 0.0F;
            status.message = "training sampled source";
            (void)write_status(options.status_path, status);

            agentari::nn::ByteTrainingConfig training;
            training.source_files = {sample_path};
            training.maximum_bytes_per_file = sample.size();
            training.maximum_windows_per_file = options.windows_per_sample;
            training.maximum_updates = options.updates_per_cycle;
            training.epochs = options.updates_per_cycle + 1U;
            training.checkpoint_every_updates = options.updates_per_cycle;
            training.checkpoint_path = options.checkpoint_path.string();
            const agentari::nn::ByteTrainingReport report = model.train(training, stop_requested);
            status.cycle_updates = report.optimizer_updates;
            status.total_updates = model.optimizer_update_count();
            status.loss = report.mean_loss;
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
            status.message = report.stopped ? "stop requested at update boundary" : "cycle complete";
            (void)write_status(options.status_path, status);
            std::ostringstream log_line;
            log_line << "cycle=" << status.cycle << " updates=" << report.optimizer_updates
                     << " total_updates=" << status.total_updates << " loss=" << std::fixed
                     << std::setprecision(6) << report.mean_loss << " source=" << source.string()
                     << " offset=" << source_offset;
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
        status.state = "stopped";
        status.message = "stop requested; checkpoint is safe to resume";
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
