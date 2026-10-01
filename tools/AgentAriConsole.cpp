#include "agentari/Hardware.hpp"
#include "agentari/ByteLanguageModel.hpp"
#include "agentari/HierarchicalPrediction.hpp"
#include "agentari/LosslessRag.hpp"
#include "agentari/MemoryDatabase.hpp"
#include "agentari/MemoryNeurons.hpp"
#include "agentari/ModelMetadata.hpp"
#include "agentari/PersistenceConfig.hpp"
#include "agentari/Parallel.hpp"
#include "agentari/RunLog.hpp"
#include "agentari/System.hpp"
#include "agentari/ThermalControl.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <csignal>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <deque>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
#include <sys/ioctl.h>
#include <poll.h>
#include <signal.h>
#include <termios.h>
#include <unistd.h>
#endif

namespace {

using agentari::diagnostics::RunLog;
using agentari::hardware::preferred_simd_backend;
using agentari::text::hierarchical::ContextSnapshot;
using agentari::text::hierarchical::HierarchicalPredictionNetwork;
using agentari::text::hierarchical::HierarchicalTokenTrace;
using agentari::text::hierarchical::HierarchicalTokenizer;
using agentari::text::hierarchical::HierarchicalTokenizerConfig;
using agentari::text::hierarchical::PartSpan;
using agentari::text::hierarchical::PredictionCandidate;
using agentari::text::hierarchical::PredictionNetworkConfig;
using agentari::text::hierarchical::WordId;
using agentari::text::hierarchical::WordTrace;
using agentari::text::hierarchical::WordVocabulary;
using agentari::text::hierarchical::sequence_begin_id;

struct ConsoleOptions {
    std::size_t neurons{56000U};
    std::size_t tokenizer_neurons{8000U};
    std::size_t workers{0U};
    std::size_t openblas_workers{1U};
    std::size_t max_cpu_usage_percent{agentari::parallel::hard_max_cpu_usage_percent};
    std::size_t max_gpu_usage_percent{100U};
    std::size_t max_temperature_celsius{75U};
    std::string log_path{"agentari-console.log"};
    std::string state_path{"agentari-console-state.txt"};
    std::string output_file{};
    std::filesystem::path program_directory{};
    std::filesystem::path data_directory{};
    std::filesystem::path config_path{};
    std::filesystem::path persistence_config_path{};
    std::filesystem::path transformer_data_directory{};
    std::filesystem::path transformer_checkpoint_path{};
    std::filesystem::path preferred_drive{};
    std::string transformer_profile{"legacy"};
    std::string workspace{"default"};
    std::string chat_name{};
    std::size_t reasoning_level{1U};
    std::size_t learning_level{1U};
    std::size_t memory_compression_level{0U};
    std::size_t logging_level{1U};
    std::size_t color_scheme{1U};
    std::size_t transformer_bytes_per_file{65536U};
    std::size_t transformer_windows_per_file{64U};
    std::size_t transformer_updates{100U};
    // Zero means "use the selected profile". Non-zero values are explicit
    // creator overrides and are applied to both interactive inference and the
    // model shape used by this console.
    std::size_t transformer_parameter_count{0U};
    std::size_t transformer_context_window{0U};
    std::size_t transformer_attention_heads{0U};
    std::size_t transformer_layer_count{0U};
    std::size_t transformer_model_width{0U};
    std::size_t transformer_feed_forward_dimension{0U};
    float custom_neuron_ratio_percent{0.25F};
    bool resume_state{false};
    bool prompt{true};
    bool color{true};
    bool debug{false};
    bool verbose_thinking{false};
    bool dump_output{false};
    bool persistence{false};
    bool isolation{false};
    bool memory_neurons{false};
    bool thermal_control_enabled{true};
    bool state_path_explicit{false};
    bool log_path_explicit{false};
    bool output_file_explicit{false};
    bool program_directory_explicit{false};
    bool data_directory_explicit{false};
    bool config_path_explicit{false};
    bool persistence_config_explicit{false};
    bool transformer_data_directory_explicit{false};
    bool transformer_checkpoint_explicit{false};
    bool workspace_explicit{false};
    bool chat_name_explicit{false};
};

volatile std::sig_atomic_t console_save_requested = 0;
volatile std::sig_atomic_t console_exit_requested = 0;

void handle_console_sigint(const int) noexcept {
    // The signal handler only records intent. Stream flushing and logging are
    // performed by the normal console thread, where those operations are safe.
    console_save_requested = 1;
    console_exit_requested = 1;
}

class ConsoleSignalGuard final {
public:
    ConsoleSignalGuard() noexcept {
#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
        struct sigaction action{};
        action.sa_handler = handle_console_sigint;
        (void)::sigemptyset(&action.sa_mask);
        // Do not request SA_RESTART. This lets the main input read wake up and
        // service Ctrl-C immediately instead of waiting for another Enter.
        action.sa_flags = 0;
        installed_ = ::sigaction(SIGINT, &action, &previous_) == 0;
#else
        previous_ = std::signal(SIGINT, handle_console_sigint);
        installed_ = previous_ != SIG_ERR;
#endif
    }

    ~ConsoleSignalGuard() {
#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
        if (installed_) {
            (void)::sigaction(SIGINT, &previous_, nullptr);
        }
#else
        if (installed_) {
            (void)std::signal(SIGINT, previous_);
        }
#endif
    }

    ConsoleSignalGuard(const ConsoleSignalGuard&) = delete;
    ConsoleSignalGuard& operator=(const ConsoleSignalGuard&) = delete;

private:
#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
    struct sigaction previous_{};
#else
    using SignalHandler = void (*)(int);
    SignalHandler previous_{SIG_DFL};
#endif
    bool installed_{false};
};

enum class ConsoleColor : std::uint8_t {
    cyan,
    magenta,
    yellow,
    green,
    red,
    blue,
    white,
};

class ConsoleTheme final {
public:
    ConsoleTheme(const bool enabled, const std::size_t scheme) noexcept
        : enabled_(enabled), scheme_(std::clamp<std::size_t>(scheme, 1U, 8U)) {}

    [[nodiscard]] bool enabled() const noexcept { return enabled_; }
    [[nodiscard]] std::size_t scheme() const noexcept { return scheme_; }
    void set_scheme(const std::size_t scheme) noexcept {
        scheme_ = std::clamp<std::size_t>(scheme, 1U, 8U);
    }

    [[nodiscard]] std::string_view code(const ConsoleColor color) const noexcept {
        if (!enabled_) {
            return {};
        }
        static constexpr std::array<std::array<std::string_view, 7U>, 8U> palettes{{
            {"\033[96m", "\033[95m", "\033[93m", "\033[92m", "\033[91m",
             "\033[94m", "\033[97m"},
            {"\033[95m", "\033[93m", "\033[96m", "\033[92m", "\033[97m",
             "\033[91m", "\033[94m"},
            {"\033[96m", "\033[94m", "\033[97m", "\033[92m", "\033[95m",
             "\033[93m", "\033[91m"},
            {"\033[93m", "\033[91m", "\033[95m", "\033[97m", "\033[96m",
             "\033[92m", "\033[94m"},
            {"\033[92m", "\033[96m", "\033[93m", "\033[97m", "\033[95m",
             "\033[91m", "\033[94m"},
            {"\033[94m", "\033[95m", "\033[96m", "\033[93m", "\033[92m",
             "\033[91m", "\033[97m"},
            {"\033[97m", "\033[96m", "\033[93m", "\033[95m", "\033[92m",
             "\033[94m", "\033[91m"},
            {"\033[97m", "\033[97m", "\033[96m", "\033[97m", "\033[93m",
             "\033[97m", "\033[97m"},
        }};
        return palettes[scheme_ - 1U][static_cast<std::size_t>(color)];
    }

    [[nodiscard]] std::string paint(const std::string_view text,
                                     const ConsoleColor color) const {
        if (!enabled_) {
            return std::string(text);
        }
        std::string result;
        const std::string_view prefix = code(color);
        result.reserve(prefix.size() + text.size() + 4U);
        result.append(prefix);
        result.append(text);
        result.append("\033[0m");
        return result;
    }

private:
    bool enabled_{false};
    std::size_t scheme_{1U};
};

bool stdout_is_terminal() noexcept {
#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
    return ::isatty(STDOUT_FILENO) != 0;
#else
    return false;
#endif
}

bool stdin_is_terminal() noexcept {
#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
    return ::isatty(STDIN_FILENO) != 0;
#else
    return false;
#endif
}

std::string lowercase_extension(const std::filesystem::path& path) {
    std::string extension = path.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](const char character) {
                       return static_cast<char>(std::tolower(
                           static_cast<unsigned char>(character)));
                   });
    return extension;
}

std::vector<std::string> custom_training_extensions(
    const std::filesystem::path& path) {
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
        if (!extension.empty() && extension.front() != '.') {
            extension.insert(extension.begin(), '.');
        }
        std::transform(extension.begin(), extension.end(), extension.begin(),
                       [](const char character) {
                           return static_cast<char>(std::tolower(
                               static_cast<unsigned char>(character)));
                       });
        if (!extension.empty()) {
            extensions.push_back(std::move(extension));
        }
    }
    return extensions;
}

bool is_byte_training_source(const std::filesystem::path& path,
                             const std::vector<std::string>& custom) {
    static constexpr std::array<std::string_view, 64U> extensions{
        ".txt", ".text", ".md", ".markdown", ".html", ".htm", ".xml",
        ".json", ".jsonl", ".csv", ".tsv", ".log", ".cha", ".yaml", ".yml",
        ".c", ".h", ".cc", ".hh", ".cpp", ".hpp", ".cxx", ".hxx", ".py",
        ".pyw", ".rs", ".go", ".java", ".kt", ".kts", ".swift", ".m", ".mm",
        ".cs", ".php", ".js", ".jsx", ".ts", ".tsx", ".sh", ".bash", ".zsh",
        ".fish", ".lua", ".rb", ".pl", ".pm", ".r", ".sql", ".asm", ".s",
        ".inc", ".cmake", ".mk", ".make", ".gradle", ".toml", ".ini", ".conf",
        ".config", ".glsl", ".vert", ".frag", ".wgsl",
    };
    const std::string extension = lowercase_extension(path);
    return std::find(extensions.begin(), extensions.end(), extension) != extensions.end() ||
           std::find(custom.begin(), custom.end(), extension) != custom.end();
}

void print_usage(const char* program) {
    std::cout << "Usage: " << program
              << " [options]\n\n"
              << "The default is a fresh 56,000-neuron network: 8,000 tokenizer neurons\n"
              << "plus 48,000 general-layer neurons across 24 outer layers.\n"
              << "Every session has a workspace/chat directory under Data_Directory.\n"
              << "Persistence is off by default; --persistence resumes the named chat.\n\n"
              << "Paths and runtime options:\n"
              << "  --config PATH                  Configuration file (default: agentari.conf)\n"
              << "  --program-directory PATH       Active program directory\n"
              << "  --data-directory PATH          Workspace/state root\n"
              << "  --persistence-config PATH      Saved runtime switches (default: data/persistence.cfg)\n"
              << "  --transformer-data-directory PATH  Byte-model source directory\n"
              << "  --transformer-checkpoint PATH      Byte-model checkpoint\n"
              << "  --transformer-profile NAME         legacy, context-512, long-context, ambitious, dense-500m-12k, dense-500m-16k, dense-700m-12k, dense-700m-24k, dense-750m-16k, or dense-1b-24k\n"
              << "  --parameter-count N                 Model-size metadata from creator\n"
              << "  --context-window N                  Override Transformer context capacity\n"
              << "  --attention-heads N                 Override attention head count\n"
              << "  --layers N                          Override Transformer layer count\n"
              << "  --model-width N                     Override model width\n"
              << "  --feed-forward-dimension N          Override feed-forward width\n"
              << "  --custom-neuron-ratio PCT           Immutable capability-neuron ratio\n"
              << "  --preferred-drive PATH               Preferred model/data storage root\n"
              << "  --transformer-updates N             Default bounded updates\n"
              << "  --transformer-bytes-per-file N     Source bytes per file\n"
              << "  --transformer-windows-per-file N   Windows sampled per file\n"
              << "  --workspace NAME               Workspace name\n"
              << "  --chat NAME                    Chat name (fresh timestamp if omitted)\n"
              << "  --persistence | --no-persistence\n"
              << "  --isolation | --no-isolation   Keep chat state scoped to this chat\n"
              << "  --memory-neurons | --no-memory-neurons  Enable opt-in memory capabilities (off)\n"
              << "  --output-file PATH             Output dump destination\n"
              << "  --dump-output                 Enable lossless output dump\n"
              << "  --logging-level 1..3           Output, benchmarks, or verbose diagnostics\n"
              << "  --reasoning-level 0..3         Operational reasoning/benchmark detail\n"
              << "  --debug                       Show diagnostic console details (off by default)\n"
              << "  --verbose-thinking             Show verbose operational diagnostics\n"
              << "  --learning-level 0..3          Learning intensity (0 disables updates)\n"
              << "  --memory-compression-level 0..3 Bound in-memory output history\n"
              << "  --color-scheme 1..8            Bright ANSI palette\n"
              << "  --no-prompt                    Read commands from stdin without a prompt\n"
              << "  --no-color                     Disable ANSI colors\n"
              << "  --list-neuron-types            List compiled immutable capability types\n"
              << "  --resume-state                 Compatibility alias for --persistence\n"
              << "\nNetwork options:\n"
              << "  --total-neurons N              General network budget\n"
              << "  --tokenizer-neurons N          Fixed tokenizer budget\n"
              << "  --workers N                    Worker threads (0 = automatic)\n"
              << "  --openblas-workers N           OpenBLAS threads (default 1)\n"
              << "  --max-cpu-usage PCT            CPU worker budget (1..90 hard cap)\n"
              << "  --max-gpu-usage PCT            GPU budget (recorded until backend use)\n"
              << "  --max-temperature C            Thermal pacing cap (default 75 C; 1..120)\n"
              << "  --no-thermal-limit             Disable sensor-based training pacing\n"
              << "  --log PATH                     Transient diagnostic log\n"
              << "  --state PATH                   Override the chat state journal\n\n"
              << "Commands:\n"
              << "  /help                         Show this help\n"
              << "  /learn TEXT                   Learn one text record immediately\n"
              << "  /predict TEXT                 Inspect next char/part/word/context predictions\n"
              << "  /generate TEXT                Deterministically generate a short character continuation\n"
              << "  /generate-words TEXT          Generate a context-conditioned word continuation\n"
              << "  /inspect TEXT                 Show lossless token and learned-part decomposition\n"
              << "  /feedback QUALITY CONF TEXT   Apply bounded teacher feedback to existing state\n"
              << "  /train [UPDATES] [BYTES]      Train the small byte Transformer; Ctrl-X checkpoints/stops\n"
              << "  /train-timed SECONDS [BYTES] Train until a graceful wall-clock limit\n"
              << "  /train-resume [UPDATES] [BYTES] Load its checkpoint, then continue training\n"
              << "  /train-status                 Show byte-model/checkpoint status\n"
              << "  /models                       List models with numeric selection indexes\n"
              << "  /model-use INDEX|NAME         Select a model, save it, and restart cleanly\n"
              << "  /ingest-file PATH             Store source and index lossless program chunks\n"
              << "  /program-memory [QUERY]       Inspect source-memory retrieval\n"
              << "  /rag [QUERY]                  Inspect persistent offline Wikipedia retrieval\n"
              << "  /agent GOAL                   Run a bounded plan-act-observe agent turn\n"
              << "  /agent-reflect NOTE           Attach outcome feedback to the latest agent task\n"
              << "  /agent-status                 Show the current agent-task state\n"
              << "  /chat TEXT                    Chat using the trained byte-model continuation\n"
              << "  /chat-branches TEXT           Rank four independently sampled continuations\n"
              << "  /state                        Show network, tokenizer, and layer state\n"
              << "  /context                      Show the current recent-word context\n"
              << "  /memory-db                   Show the opt-in memory database status\n"
              << "  /neurons                     List compiled immutable capability types\n"
              << "  /cpu [PCT]                   Show or set this console's CPU budget (1..90)\n"
              << "  /temperature [C]             Show or set the thermal pacing cap (default 75)\n"
              << "  /save                         Flush the readable state journal\n"
              << "  /quit                         End the session\n\n"
              << "Plain text is treated as /chat TEXT. Use /learn TEXT for explicit tokenizer learning.\n"
              << "Training creates a model when no checkpoint exists and resumes one when available.\n"
              << "In a terminal, a/z or Up/Down scroll output, Ctrl-P cycles palettes, Ctrl-R cycles\n"
              << "reasoning levels, and /search TEXT filters it. Ctrl-X cancels a task;\n"
              << "Ctrl-C saves, closes the application, and returns to the shell.\n";
}

void print_functional_neuron_catalog() {
    std::cout << "Immutable capability catalog (numeric id -> fixed 16-float call slots)\n";
    std::cout << "Normal passes are pass-through; non-hot calls require an explicit router/tool.\n";
    for (const auto& descriptor : agentari::neuron::functional_neuron_catalog()) {
        std::cout << "  [" << descriptor.id << "] " << descriptor.name
                  << " | " << descriptor.category
                  << " | " << (descriptor.hot_path ? "hot numeric" : "explicit only")
                  << " | " << descriptor.summary << '\n';
    }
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

bool parse_real(const std::string_view value, float& result) noexcept {
    try {
        std::size_t consumed = 0U;
        const float parsed = std::stof(std::string(value), &consumed);
        if (consumed != value.size() || !std::isfinite(parsed)) {
            return false;
        }
        result = parsed;
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

std::string_view trim(std::string_view value) noexcept {
    while (!value.empty() && (value.front() == ' ' || value.front() == '\t')) {
        value.remove_prefix(1U);
    }
    while (!value.empty() &&
           (value.back() == ' ' || value.back() == '\t' || value.back() == '\r')) {
        value.remove_suffix(1U);
    }
    return value;
}

bool parse_bool(const std::string_view value, bool& result) noexcept {
    if (value == "1" || value == "true" || value == "yes" || value == "on") {
        result = true;
        return true;
    }
    if (value == "0" || value == "false" || value == "no" || value == "off") {
        result = false;
        return true;
    }
    return false;
}

std::filesystem::path resolve_path(const std::string_view value,
                                    const std::filesystem::path& base) {
    std::filesystem::path path{std::string(value)};
    if (path.is_relative()) {
        path = base / path;
    }
    std::error_code filesystem_error;
    const std::filesystem::path absolute = std::filesystem::absolute(path, filesystem_error);
    return filesystem_error ? path : absolute;
}

std::string sanitize_component(std::string value, const std::string_view fallback) {
    std::string result;
    result.reserve(std::min<std::size_t>(value.size(), 64U));
    for (const char byte : value) {
        const auto character = static_cast<unsigned char>(byte);
        if (std::isalnum(character) != 0 || character == '_' || character == '-' ||
            character == '.') {
            result.push_back(static_cast<char>(character));
        } else {
            result.push_back('_');
        }
        if (result.size() == 64U) {
            break;
        }
    }
    return result.empty() ? std::string(fallback) : result;
}

std::vector<std::filesystem::path> model_manifests(const ConsoleOptions& options) {
    std::vector<std::filesystem::path> roots{
        options.data_directory / "models",
        options.program_directory / "data" / "models",
    };
    std::sort(roots.begin(), roots.end());
    roots.erase(std::unique(roots.begin(), roots.end()), roots.end());

    std::vector<std::filesystem::path> manifests;
    std::error_code filesystem_error;
    for (const auto& root : roots) {
        if (!std::filesystem::is_directory(root, filesystem_error)) {
            filesystem_error.clear();
            continue;
        }
        for (std::filesystem::recursive_directory_iterator iterator(
                 root, std::filesystem::directory_options::skip_permission_denied),
             end;
             iterator != end && manifests.size() < 10000U;
             iterator.increment(filesystem_error)) {
            if (filesystem_error) {
                filesystem_error.clear();
                continue;
            }
            if (iterator->is_regular_file(filesystem_error) &&
                iterator->path().filename() == "model.cfg") {
                manifests.push_back(iterator->path());
            }
            filesystem_error.clear();
        }
    }
    std::sort(manifests.begin(), manifests.end());
    manifests.erase(std::unique(manifests.begin(), manifests.end()), manifests.end());
    return manifests;
}

struct ModelRecord final {
    std::filesystem::path manifest;
    agentari::config::Values values;
    std::filesystem::path checkpoint;
};

std::filesystem::path model_checkpoint_path(const std::filesystem::path& manifest,
                                             const agentari::config::Values& values) {
    const std::string checkpoint = agentari::model::value_or(values, "checkpoint");
    if (checkpoint.empty()) {
        return {};
    }
    const std::filesystem::path value(checkpoint);
    return value.is_relative() ? manifest.parent_path() / value : value;
}

std::vector<ModelRecord> load_model_records(const ConsoleOptions& options) {
    std::vector<ModelRecord> records;
    for (const auto& manifest : model_manifests(options)) {
        agentari::config::Values values;
        std::string error;
        if (!agentari::config::load(manifest, values, error) || values.empty()) {
            continue;
        }
        ModelRecord record{manifest, std::move(values), {}};
        record.checkpoint = model_checkpoint_path(record.manifest, record.values);
        records.push_back(std::move(record));
    }
    return records;
}

bool paths_match(const std::filesystem::path& left, const std::filesystem::path& right) {
    std::error_code filesystem_error;
    const auto left_canonical = std::filesystem::weakly_canonical(left, filesystem_error);
    if (filesystem_error) {
        filesystem_error.clear();
    }
    const auto right_canonical = std::filesystem::weakly_canonical(right, filesystem_error);
    if (!filesystem_error) {
        return left_canonical == right_canonical;
    }
    filesystem_error.clear();
    return std::filesystem::absolute(left, filesystem_error) ==
           std::filesystem::absolute(right, filesystem_error);
}

std::vector<std::filesystem::path> model_checkpoint_files(const ConsoleOptions& options) {
    std::vector<std::filesystem::path> roots{
        options.data_directory / "models",
        options.data_directory / "TrainingRuns",
        options.data_directory / "workspaces",
        options.program_directory / "data" / "models",
    };
    std::sort(roots.begin(), roots.end());
    roots.erase(std::unique(roots.begin(), roots.end()), roots.end());

    std::vector<std::filesystem::path> checkpoints;
    std::error_code filesystem_error;
    for (const auto& root : roots) {
        if (!std::filesystem::is_directory(root, filesystem_error)) {
            filesystem_error.clear();
            continue;
        }
        for (std::filesystem::recursive_directory_iterator iterator(
                 root, std::filesystem::directory_options::skip_permission_denied),
             end;
             iterator != end && checkpoints.size() < 10000U;
             iterator.increment(filesystem_error)) {
            if (filesystem_error) {
                filesystem_error.clear();
                continue;
            }
            if (!iterator->is_regular_file(filesystem_error)) {
                filesystem_error.clear();
                continue;
            }
            const std::string extension = iterator->path().extension().string();
            if (extension == ".checkpoint" || extension == ".model" ||
                extension == ".weights") {
                checkpoints.push_back(iterator->path());
            }
            filesystem_error.clear();
        }
    }
    std::sort(checkpoints.begin(), checkpoints.end());
    checkpoints.erase(std::unique(checkpoints.begin(), checkpoints.end()), checkpoints.end());
    return checkpoints;
}

std::optional<std::filesystem::path> active_model_manifest(const ConsoleOptions& options) {
    for (const auto& manifest : model_manifests(options)) {
        agentari::config::Values values;
        std::string error;
        if (!agentari::config::load(manifest, values, error)) {
            continue;
        }
        const std::string model_id = agentari::model::value_or(
            values, "model_id", manifest.parent_path().filename().string());
        const std::string checkpoint = agentari::model::value_or(values, "checkpoint");
        const std::filesystem::path checkpoint_path = checkpoint.empty()
            ? std::filesystem::path{}
            : (std::filesystem::path(checkpoint).is_relative()
                   ? manifest.parent_path() / checkpoint
                   : std::filesystem::path(checkpoint));
        if ((!options.workspace.empty() && options.workspace != "default" &&
             (model_id == options.workspace ||
              manifest.parent_path().filename().string() == options.workspace)) ||
            (!checkpoint.empty() &&
             paths_match(checkpoint_path, options.transformer_checkpoint_path))) {
            return manifest;
        }
    }
    return std::nullopt;
}

std::uint64_t metadata_counter(const agentari::config::Values& values,
                               const std::string_view key) noexcept {
    const std::string value = agentari::model::value_or(values, key, "0");
    if (value.empty() || !std::all_of(value.begin(), value.end(), [](const char character) {
            return std::isdigit(static_cast<unsigned char>(character)) != 0;
        })) {
        return 0U;
    }
    try {
        std::size_t consumed = 0U;
        const unsigned long long parsed = std::stoull(value, &consumed);
        if (consumed != value.size()) {
            return 0U;
        }
        return static_cast<std::uint64_t>(parsed);
    } catch (...) {
        return 0U;
    }
}

void print_model_inventory(const ConsoleOptions& options) {
    const std::vector<ModelRecord> records = load_model_records(options);
    const std::vector<std::filesystem::path> checkpoints = model_checkpoint_files(options);
    std::cout << "models: roots=" << options.data_directory / "models";
    if (options.program_directory / "data" / "models" != options.data_directory / "models") {
        std::cout << ", " << options.program_directory / "data" / "models";
    }
    std::cout << "\n  Select with /model-use INDEX or /model-use NAME.\n";
    for (std::size_t index = 0U; index < records.size(); ++index) {
        const ModelRecord& record = records[index];
        const auto& manifest = record.manifest;
        const auto& values = record.values;
        const std::string checkpoint = agentari::model::value_or(values, "checkpoint");
        std::error_code checkpoint_error;
        const bool checkpoint_exists = !record.checkpoint.empty() &&
            std::filesystem::is_regular_file(record.checkpoint, checkpoint_error);
        std::cout << "  [" << index + 1U << "] " << agentari::model::value_or(
                              values, "model_name", manifest.parent_path().filename().string())
                  << " | id=" << agentari::model::value_or(
                              values, "model_id", manifest.parent_path().filename().string())
                  << " | kind=" << agentari::model::value_or(values, "model_kind", "unknown")
                  << "\n    info=" << agentari::model::value_or(
                              values, "description",
                              agentari::model::value_or(values, "transformer_profile", "unknown"))
                  << "\n    profile=" << agentari::model::value_or(values, "transformer_profile", "unknown")
                  << " parameters=" << agentari::model::value_or(values, "parameter_count", "0")
                  << " context=" << agentari::model::value_or(values, "context_window", "0")
                  << " layers=" << agentari::model::value_or(values, "layers", "0")
                  << " width=" << agentari::model::value_or(values, "model_width", "0")
                  << "\n    passes=" << agentari::model::value_or(values, "training_passes", "0")
                  << " updates=" << agentari::model::value_or(values, "optimizer_updates", "0")
                  << " tokens=" << agentari::model::value_or(values, "training_tokens", "0")
                  << " checkpoints=" << agentari::model::value_or(values, "checkpoint_count", "0")
                  << " status=" << agentari::model::value_or(values, "status", "unknown")
                  << "\n    created=" << agentari::model::value_or(values, "created_at", "unknown")
                  << " last_used=" << agentari::model::value_or(values, "last_used_at", "never")
                  << " modified=" << agentari::model::value_or(values, "last_modified_at", "unknown")
                  << " last_checkpoint=" << agentari::model::value_or(
                              values, "last_checkpoint_at", "never")
                  << "\n    manifest=" << manifest
                  << "\n    checkpoint=" << (checkpoint.empty() ? "(none)" : checkpoint)
                  << " exists=" << (checkpoint_exists ? "yes" : "no")
                  << "\n    resolved_checkpoint="
                  << (record.checkpoint.empty() ? "(none)" : record.checkpoint.string()) << '\n';
    }
    std::size_t unmanaged_count = 0U;
    for (const auto& checkpoint : checkpoints) {
        const bool managed = std::any_of(records.begin(), records.end(),
                                         [&](const ModelRecord& record) {
                                             return !record.checkpoint.empty() &&
                                                    paths_match(record.checkpoint, checkpoint);
                                         });
        if (!managed) {
            ++unmanaged_count;
            std::error_code size_error;
            const std::uintmax_t bytes = std::filesystem::file_size(checkpoint, size_error);
            std::cout << "  [unmanaged] checkpoint-only " << checkpoint
                      << " size=" << (size_error ? "unknown" : std::to_string(bytes)) << '\n';
        }
    }
    if (records.empty() && unmanaged_count == 0U) {
        std::cout << "  <no model manifests or checkpoint files found>\n";
    } else if (unmanaged_count != 0U) {
        std::cout << "  checkpoint-only files are visible but need a model.cfg/profile before they can be selected safely.\n";
    }
}

std::optional<ModelRecord> find_model_record(const ConsoleOptions& options,
                                              const std::string_view selector,
                                              std::string& error) {
    const std::vector<ModelRecord> records = load_model_records(options);
    if (records.empty()) {
        error = "no model manifests were found under " +
                (options.data_directory / "models").string();
        return std::nullopt;
    }

    std::size_t selected_index = 0U;
    bool numeric_selector = !selector.empty() &&
        std::all_of(selector.begin(), selector.end(), [](const char character) {
            return std::isdigit(static_cast<unsigned char>(character)) != 0;
        });
    if (numeric_selector) {
        if (!parse_size(selector, selected_index) || selected_index == 0U ||
            selected_index > records.size()) {
            error = "model index must be between 1 and " + std::to_string(records.size());
            return std::nullopt;
        }
        return records[selected_index - 1U];
    }

    const std::string requested = sanitize_component(std::string(selector), "");
    for (const ModelRecord& record : records) {
        const std::string name = agentari::model::value_or(
            record.values, "model_name", record.manifest.parent_path().filename().string());
        const std::string id = agentari::model::value_or(
            record.values, "model_id", record.manifest.parent_path().filename().string());
        if (selector == name || selector == id ||
            selector == record.manifest.parent_path().filename().string() ||
            requested == sanitize_component(name, "") || requested == sanitize_component(id, "")) {
            return record;
        }
    }
    error = "model not found: " + std::string(selector);
    return std::nullopt;
}

bool save_model_selection(const ConsoleOptions& options,
                          const ModelRecord& record,
                          std::string& error) {
    const std::string profile = agentari::model::value_or(record.values, "transformer_profile");
    if (profile.empty()) {
        error = "selected model has no transformer_profile";
        return false;
    }
    if (record.checkpoint.empty()) {
        error = "selected model has no checkpoint path";
        return false;
    }

    agentari::config::Values persistence;
    if (!agentari::config::load(options.persistence_config_path, persistence, error)) {
        return false;
    }
    const std::string model_name = agentari::model::value_or(
        record.values, "model_name", record.manifest.parent_path().filename().string());
    persistence["program_directory"] = options.program_directory.string();
    persistence["data_directory"] = options.data_directory.string();
    persistence["workspace"] = sanitize_component(model_name, "default");
    persistence["persistence"] = "true";
    persistence["transformer_profile"] = profile;
    persistence["transformer_checkpoint"] =
        std::filesystem::absolute(record.checkpoint).string();
    for (const std::string_view key : {
             "parameter_count", "model_parameter_count", "context_window",
             "transformer_context_window", "attention_heads", "transformer_attention_heads",
             "layers", "layer_count", "model_width", "transformer_model_width",
             "feed_forward_dimension", "transformer_feed_forward_dimension",
             "custom_neuron_ratio_percent", "preferred_drive", "max_cpu_usage",
             "max_gpu_usage", "max_temperature", "total_neurons", "tokenizer_neurons",
             "transformer_data_directory", "transformer_updates",
             "transformer_bytes_per_file", "transformer_windows_per_file"}) {
        const auto found = record.values.find(std::string(key));
        if (found != record.values.end()) {
            persistence[std::string(key)] = found->second;
        }
    }
    return agentari::config::write(options.persistence_config_path, persistence, error);
}

void mark_active_model_used(const ConsoleOptions& options) {
    const auto manifest = active_model_manifest(options);
    if (!manifest.has_value()) {
        return;
    }
    agentari::config::Values values;
    std::string error;
    if (!agentari::config::load(*manifest, values, error) || values.empty()) {
        return;
    }
    agentari::model::initialize_metadata(
        values,
        agentari::model::value_or(values, "model_id", manifest->parent_path().filename().string()),
        agentari::model::value_or(values, "transformer_profile", "unknown"),
        std::filesystem::path(agentari::model::value_or(values, "checkpoint")));
    agentari::model::mark_used(values);
    (void)agentari::config::write(*manifest, values, error);
}

void record_active_model_training(const ConsoleOptions& options,
                                  const std::uint64_t optimizer_updates,
                                  const std::uint64_t training_tokens) {
    const auto manifest = active_model_manifest(options);
    if (!manifest.has_value()) {
        return;
    }
    agentari::config::Values values;
    std::string error;
    if (!agentari::config::load(*manifest, values, error) || values.empty()) {
        return;
    }
    agentari::model::initialize_metadata(
        values,
        agentari::model::value_or(values, "model_id", manifest->parent_path().filename().string()),
        agentari::model::value_or(values, "transformer_profile", "unknown"),
        std::filesystem::path(agentari::model::value_or(values, "checkpoint")));
    const std::uint64_t prior_checkpoints = metadata_counter(values, "checkpoint_count");
    const std::uint64_t prior_passes = metadata_counter(values, "training_passes");
    agentari::model::record_checkpoint(
        values,
        prior_passes == std::numeric_limits<std::uint64_t>::max() ? prior_passes
                                                                  : prior_passes + 1U,
        optimizer_updates,
        training_tokens,
        prior_checkpoints == std::numeric_limits<std::uint64_t>::max()
            ? prior_checkpoints
            : prior_checkpoints + 1U);
    (void)agentari::config::write(*manifest, values, error);
}

std::string new_chat_name() {
    const auto timestamp = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::system_clock::now().time_since_epoch())
                               .count();
    return "chat-" + std::to_string(timestamp);
}

bool apply_config_setting(ConsoleOptions& options,
                          const std::string_view key,
                          const std::string_view value,
                          const std::filesystem::path& config_directory,
                          std::string& error) {
    if (key == "program_directory") {
        options.program_directory = resolve_path(value, config_directory);
        options.program_directory_explicit = true;
        return true;
    }
    if (key == "data_directory") {
        options.data_directory = resolve_path(value, config_directory);
        options.data_directory_explicit = true;
        return true;
    }
    if (key == "persistence_config" || key == "persistence_config_path") {
        options.persistence_config_path = resolve_path(value, config_directory);
        options.persistence_config_explicit = true;
        return true;
    }
    if (key == "workspace") {
        options.workspace = std::string(value);
        return true;
    }
    if (key == "chat" || key == "chat_name") {
        options.chat_name = std::string(value);
        options.chat_name_explicit = true;
        return true;
    }
    if (key == "log" || key == "log_path") {
        options.log_path = resolve_path(value, config_directory).string();
        options.log_path_explicit = true;
        return true;
    }
    if (key == "state" || key == "state_path") {
        options.state_path = resolve_path(value, config_directory).string();
        options.state_path_explicit = true;
        return true;
    }
    if (key == "output_file") {
        options.output_file = resolve_path(value, config_directory).string();
        options.output_file_explicit = true;
        return true;
    }
    if (key == "transformer_data_directory" || key == "training_data_directory") {
        options.transformer_data_directory = resolve_path(value, config_directory);
        options.transformer_data_directory_explicit = true;
        return true;
    }
    if (key == "transformer_checkpoint" || key == "transformer_checkpoint_path") {
        options.transformer_checkpoint_path = resolve_path(value, config_directory);
        options.transformer_checkpoint_explicit = true;
        return true;
    }
    if (key == "preferred_drive" || key == "preferred_drive_path") {
        options.preferred_drive = value.empty() ? std::filesystem::path{}
                                                : resolve_path(value, config_directory);
        return true;
    }
    if (key == "transformer_profile") {
        if (value != "legacy" && value != "context-512" &&
            value != "long-context" && value != "ambitious" &&
            value != "dense-500m-12k" && value != "dense-500m-16k" &&
            value != "dense-700m-12k" &&
            value != "dense-700m-24k" &&
            value != "dense-750m-16k" &&
            value != "dense-1b-24k") {
            error = "transformer_profile must be legacy, context-512, long-context, ambitious, dense-500m-12k, dense-500m-16k, dense-700m-12k, dense-700m-24k, dense-750m-16k, or dense-1b-24k";
            return false;
        }
        options.transformer_profile = std::string(value);
        return true;
    }

    std::size_t parsed = 0U;
    if (key == "parameter_count" || key == "model_parameter_count") {
        if (!parse_size(value, parsed)) {
            error = std::string(key) + " must be a non-negative integer";
            return false;
        }
        options.transformer_parameter_count = parsed;
        return true;
    }
    if (key == "context_window" || key == "transformer_context_window") {
        if (!parse_size(value, parsed)) {
            error = "context_window must be a non-negative integer";
            return false;
        }
        options.transformer_context_window = parsed;
        return true;
    }
    if (key == "attention_heads" || key == "transformer_attention_heads") {
        if (!parse_size(value, parsed)) {
            error = "attention_heads must be a non-negative integer";
            return false;
        }
        options.transformer_attention_heads = parsed;
        return true;
    }
    if (key == "layers" || key == "layer_count" || key == "transformer_layer_count") {
        if (!parse_size(value, parsed)) {
            error = "layers must be a non-negative integer";
            return false;
        }
        options.transformer_layer_count = parsed;
        return true;
    }
    if (key == "model_width" || key == "width" || key == "transformer_model_width") {
        if (!parse_size(value, parsed)) {
            error = "model_width must be a non-negative integer";
            return false;
        }
        options.transformer_model_width = parsed;
        return true;
    }
    if (key == "feed_forward_dimension" || key == "feed_forward" ||
        key == "transformer_feed_forward_dimension") {
        if (!parse_size(value, parsed)) {
            error = "feed_forward_dimension must be a non-negative integer";
            return false;
        }
        options.transformer_feed_forward_dimension = parsed;
        return true;
    }
    if (key == "custom_neuron_ratio" || key == "custom_neuron_ratio_percent") {
        float ratio = 0.0F;
        if (!parse_real(value, ratio) || ratio < 0.0F || ratio >= 100.0F) {
            error = "custom_neuron_ratio must be finite and in the range [0, 100) percent";
            return false;
        }
        options.custom_neuron_ratio_percent = ratio;
        return true;
    }
    if (key == "total_neurons" || key == "neurons") {
        if (!parse_size(value, parsed) || parsed == 0U) {
            error = "total_neurons must be a positive integer";
            return false;
        }
        options.neurons = parsed;
        return true;
    }
    if (key == "tokenizer_neurons" || key == "tokenizer_neuron_count") {
        if (!parse_size(value, parsed) || parsed == 0U) {
            error = "tokenizer_neurons must be a positive integer";
            return false;
        }
        options.tokenizer_neurons = parsed;
        return true;
    }
    if (key == "workers" || key == "openblas_workers" ||
        key == "max_cpu_usage" || key == "max_cpu_usage_percent" ||
        key == "max_gpu_usage" || key == "max_gpu_usage_percent" ||
        key == "max_temperature" || key == "max_temperature_celsius" ||
        key == "reasoning_level" || key == "learning_level" ||
        key == "memory_compression_level" || key == "logging_level" ||
        key == "color_scheme" || key == "transformer_bytes_per_file" ||
        key == "transformer_windows_per_file" || key == "transformer_updates") {
        if (!parse_size(value, parsed)) {
            error = std::string(key) + " must be a non-negative integer";
            return false;
        }
        if ((key == "openblas_workers" || key == "max_cpu_usage" ||
             key == "max_cpu_usage_percent") &&
            parsed == 0U) {
            error = key == "openblas_workers"
                ? "openblas_workers must be positive"
                : "max_cpu_usage must be between 1 and " +
                  std::to_string(agentari::parallel::hard_max_cpu_usage_percent);
            return false;
        }
        if ((key == "max_cpu_usage" || key == "max_cpu_usage_percent") &&
            (parsed == 0U || parsed > agentari::parallel::hard_max_cpu_usage_percent)) {
            error = "max_cpu_usage must be between 1 and " +
                    std::to_string(agentari::parallel::hard_max_cpu_usage_percent);
            return false;
        }
        if ((key == "max_gpu_usage" || key == "max_gpu_usage_percent") &&
            (parsed == 0U || parsed > 100U)) {
            error = "max_gpu_usage must be between 1 and 100";
            return false;
        }
        if ((key == "max_temperature" || key == "max_temperature_celsius") &&
            (parsed < 1U || parsed > 120U)) {
            error = "max_temperature must be between 1 and 120 Celsius";
            return false;
        }
        if (key == "reasoning_level" && parsed > 3U) {
            error = "reasoning_level must be between 0 and 3";
            return false;
        }
        if (key == "learning_level" && parsed > 3U) {
            error = "learning_level must be between 0 and 3";
            return false;
        }
        if (key == "memory_compression_level" && parsed > 3U) {
            error = "memory_compression_level must be between 0 and 3";
            return false;
        }
        if (key == "logging_level" && (parsed == 0U || parsed > 3U)) {
            error = "logging_level must be between 1 and 3";
            return false;
        }
        if (key == "color_scheme" && (parsed == 0U || parsed > 8U)) {
            error = "color_scheme must be between 1 and 8";
            return false;
        }
        if ((key == "transformer_bytes_per_file" ||
             key == "transformer_windows_per_file" ||
             key == "transformer_updates") && parsed == 0U) {
            error = std::string(key) + " must be positive";
            return false;
        }
        if (key == "workers") {
            options.workers = parsed;
        } else if (key == "openblas_workers") {
            options.openblas_workers = parsed;
        } else if (key == "max_cpu_usage" || key == "max_cpu_usage_percent") {
            options.max_cpu_usage_percent = parsed;
        } else if (key == "max_gpu_usage" || key == "max_gpu_usage_percent") {
            options.max_gpu_usage_percent = parsed;
        } else if (key == "max_temperature" || key == "max_temperature_celsius") {
            options.max_temperature_celsius = parsed;
        } else if (key == "reasoning_level") {
            options.reasoning_level = parsed;
        } else if (key == "learning_level") {
            options.learning_level = parsed;
        } else if (key == "memory_compression_level") {
            options.memory_compression_level = parsed;
        } else if (key == "logging_level") {
            options.logging_level = parsed;
        } else if (key == "transformer_bytes_per_file") {
            options.transformer_bytes_per_file = parsed;
        } else if (key == "transformer_windows_per_file") {
            options.transformer_windows_per_file = parsed;
        } else if (key == "transformer_updates") {
            options.transformer_updates = parsed;
        } else {
            options.color_scheme = parsed;
        }
        return true;
    }

    bool boolean = false;
    if (key == "color" || key == "no_color" || key == "prompt" || key == "no_prompt" ||
        key == "debug" || key == "verbose_thinking" || key == "dump_output" ||
        key == "persistence" || key == "isolation" || key == "memory_neurons" ||
        key == "memory_database" || key == "thermal_control") {
        if (!parse_bool(value, boolean)) {
            error = std::string(key) + " must be true/false";
            return false;
        }
        if (key == "color") {
            options.color = boolean;
        } else if (key == "no_color") {
            options.color = !boolean;
        } else if (key == "prompt") {
            options.prompt = boolean;
        } else if (key == "no_prompt") {
            options.prompt = !boolean;
        } else if (key == "debug") {
            options.debug = boolean;
        } else if (key == "verbose_thinking") {
            options.verbose_thinking = boolean;
        } else if (key == "dump_output") {
            options.dump_output = boolean;
        } else if (key == "persistence") {
            options.persistence = boolean;
        } else if (key == "memory_neurons" || key == "memory_database") {
            options.memory_neurons = boolean;
        } else if (key == "thermal_control") {
            options.thermal_control_enabled = boolean;
        } else {
            options.isolation = boolean;
        }
        return true;
    }

    error = "unknown configuration key: " + std::string(key);
    return false;
}

bool load_config_file(ConsoleOptions& options, std::string& error) {
    if (options.config_path.empty()) {
        return true;
    }
    std::ifstream input(options.config_path);
    if (!input) {
        return true;
    }
    const std::filesystem::path config_directory = options.config_path.parent_path();
    std::string line;
    std::size_t line_number = 0U;
    while (std::getline(input, line)) {
        ++line_number;
        const std::size_t comment = line.find('#');
        if (comment != std::string::npos) {
            line.erase(comment);
        }
        const std::string_view setting = trim(line);
        if (setting.empty()) {
            continue;
        }
        const std::size_t equals = setting.find('=');
        if (equals == std::string_view::npos) {
            error = "config line " + std::to_string(line_number) + " needs key=value";
            return false;
        }
        const std::string_view key = trim(setting.substr(0U, equals));
        const std::string_view value = trim(setting.substr(equals + 1U));
        if (!apply_config_setting(options, key, value, config_directory, error)) {
            error = "config line " + std::to_string(line_number) + ": " + error;
            return false;
        }
    }
    return true;
}

bool load_persistence_config(ConsoleOptions& options, std::string& error) {
    if (options.persistence_config_path.empty()) {
        return true;
    }
    agentari::config::Values values;
    if (!agentari::config::load(options.persistence_config_path, values, error)) {
        return false;
    }
    const std::filesystem::path config_directory =
        options.persistence_config_path.parent_path();
    for (const auto& [key, value] : values) {
        if (!apply_config_setting(options, key, value, config_directory, error)) {
            error = options.persistence_config_path.string() + ": " + error;
            return false;
        }
    }
    return true;
}

std::filesystem::path infer_program_directory(const char* program) {
    std::error_code filesystem_error;
    std::filesystem::path executable = std::filesystem::absolute(
        std::filesystem::path(program == nullptr ? "agentari-console" : program),
        filesystem_error);
    if (filesystem_error) {
        executable = std::filesystem::current_path(filesystem_error);
    }
    const std::filesystem::path parent = executable.parent_path();
    const std::string directory_name = parent.filename().string();
    if (directory_name.starts_with("build") && !parent.parent_path().empty()) {
        return parent.parent_path();
    }
    return parent.empty() ? std::filesystem::current_path(filesystem_error) : parent;
}

void finalize_options(ConsoleOptions& options) {
    if (options.program_directory.empty()) {
        options.program_directory = std::filesystem::current_path();
    } else {
        options.program_directory = resolve_path(options.program_directory.string(),
                                                 std::filesystem::current_path());
    }
    if (!options.data_directory_explicit) {
        options.data_directory = options.program_directory / "data";
    } else {
        options.data_directory = resolve_path(options.data_directory.string(),
                                              options.program_directory);
    }
    if (options.persistence_config_path.empty()) {
        options.persistence_config_path = options.data_directory / "persistence.cfg";
    } else {
        options.persistence_config_path = resolve_path(
            options.persistence_config_path.string(), options.program_directory);
    }

    if (!options.transformer_data_directory_explicit) {
        const std::filesystem::path stored_training_data =
            "/var/mnt/Storage/AI-Data/AgentAri/TrainingData";
        const std::filesystem::path stored_book_sources =
            "/var/mnt/Storage/AI-Data/AgentAri/TrainingRuns/book-mix-20260914/sources";
        std::error_code source_error;
        if (std::filesystem::is_directory(stored_training_data, source_error)) {
            options.transformer_data_directory = stored_training_data;
        } else if (std::filesystem::is_directory(stored_book_sources, source_error)) {
            options.transformer_data_directory = stored_book_sources;
        } else if (std::filesystem::is_directory(options.program_directory / "data" / "training",
                                                 source_error)) {
            options.transformer_data_directory = options.program_directory / "data" / "training";
        } else if (std::filesystem::is_directory(options.program_directory / "examples",
                                                 source_error)) {
            // A fresh disconnected checkout still has a small, usable corpus
            // for smoke training and console validation.
            options.transformer_data_directory = options.program_directory / "examples";
        } else {
            options.transformer_data_directory = options.data_directory / "training";
        }
    } else {
        options.transformer_data_directory = resolve_path(
            options.transformer_data_directory.string(), options.program_directory);
    }

    options.workspace = sanitize_component(std::move(options.workspace), "default");
    if (options.chat_name.empty()) {
        options.chat_name = options.persistence ? "default" : new_chat_name();
    } else {
        options.chat_name = sanitize_component(std::move(options.chat_name), "default");
    }

    const std::filesystem::path chat_directory =
        options.data_directory / "workspaces" / options.workspace / "chats" / options.chat_name;
    if (!options.state_path_explicit) {
        options.state_path = (chat_directory / "state.journal").string();
    }
    if (!options.log_path_explicit) {
        options.log_path = (chat_directory / "run.log").string();
    } else {
        options.log_path = resolve_path(options.log_path, options.program_directory).string();
    }
    if (options.dump_output && !options.output_file_explicit) {
        options.output_file = (chat_directory / "console-output.log").string();
    } else if (options.output_file_explicit) {
        options.output_file = resolve_path(options.output_file, options.program_directory).string();
    }
    if (!options.transformer_checkpoint_explicit) {
        options.transformer_checkpoint_path =
            options.data_directory / "workspaces" / options.workspace / "models" /
            "byte-transformer.checkpoint";
    } else {
        options.transformer_checkpoint_path = resolve_path(
            options.transformer_checkpoint_path.string(), options.program_directory);
    }

    // Persistence is an explicit opt-in. A named persistent workspace resumes
    // its journal automatically; --no-persistence clears both behaviors.
    if (options.persistence) {
        options.resume_state = true;
    }
}

bool command_is(std::string_view line, const std::string_view command) noexcept {
    return line == command ||
           (line.size() > command.size() && line.starts_with(command) &&
            (line[command.size()] == ' ' || line[command.size()] == '\t'));
}

std::string_view command_argument(std::string_view line, const std::string_view command) noexcept {
    if (line.size() <= command.size()) {
        return {};
    }
    return trim(line.substr(command.size()));
}

bool remove_exact_state_file(const std::string& path, std::string& error) {
    const std::filesystem::path state_path(path);
    std::error_code filesystem_error;
    if (!std::filesystem::exists(state_path, filesystem_error)) {
        if (filesystem_error) {
            error = "could not inspect state path: " + filesystem_error.message();
            return false;
        }
        return true;
    }
    if (!std::filesystem::is_regular_file(state_path, filesystem_error)) {
        error = filesystem_error
                    ? "could not inspect state path: " + filesystem_error.message()
                    : "state path is not a regular file: " + path;
        return false;
    }
    if (!std::filesystem::remove(state_path, filesystem_error) && filesystem_error) {
        error = "could not remove state file: " + filesystem_error.message();
        return false;
    }
    return true;
}

HierarchicalTokenizer make_tokenizer() {
    return HierarchicalTokenizer(HierarchicalTokenizerConfig{
        .parts = agentari::text::hierarchical::SemanticPartLearnerConfig{
            .capacity = 1024U,
            .minimum_part_length = 2U,
            .maximum_part_length = 16U,
            .minimum_distinct_words = 2U,
            .context_radius = 2U,
        },
        .vocabulary_capacity = 100000U,
        .context = agentari::text::hierarchical::ContextTokenizerConfig{
            .recent_word_limit = 256U,
        },
    });
}

agentari::neuron::NeuronMixConfig neuron_mix_for_ratio(const float requested_percent) {
    if (!std::isfinite(requested_percent) || requested_percent < 0.0F ||
        requested_percent >= 100.0F) {
        throw std::invalid_argument("custom_neuron_ratio must be in [0, 100) percent");
    }
    agentari::neuron::NeuronMixConfig mix = agentari::neuron::default_neuron_mix();
    const float default_custom_percent = 0.25F;
    const float default_learned_percent = 100.0F - default_custom_percent;
    const float learned_percent = 100.0F - requested_percent;
    std::size_t output = 0U;
    for (std::size_t index = 0U; index < mix.entry_count; ++index) {
        auto entry = std::move(mix.entries[index]);
        if (entry.type == agentari::neuron::NeuronType::custom) {
            if (requested_percent == 0.0F) {
                continue;
            }
            entry.fill_percent *= requested_percent / default_custom_percent;
        } else {
            entry.fill_percent *= learned_percent / default_learned_percent;
        }
        mix.entries[output++] = std::move(entry);
    }
    mix.entry_count = output;
    return mix;
}

agentari::nn::TransformerConfig transformer_model_config(const ConsoleOptions& options) {
    agentari::nn::TransformerConfig config =
        agentari::nn::ByteLanguageModel::model_config_for_profile(options.transformer_profile);
    if (options.transformer_context_window != 0U) {
        config.maximum_sequence_length = options.transformer_context_window;
    }
    if (options.transformer_layer_count != 0U) {
        config.layer_count = options.transformer_layer_count;
    }
    if (options.transformer_model_width != 0U) {
        config.model_dimension = options.transformer_model_width;
    }
    if (options.transformer_feed_forward_dimension != 0U) {
        config.feed_forward_dimension = options.transformer_feed_forward_dimension;
    }
    if (options.transformer_attention_heads != 0U) {
        config.attention_head_count = options.transformer_attention_heads;
        // Keep grouped-query attention valid when the user changes the query
        // head count but does not explicitly expose a KV-head setting yet.
        config.key_value_head_count =
            std::min(config.key_value_head_count, config.attention_head_count);
        while (config.key_value_head_count > 1U &&
               config.attention_head_count % config.key_value_head_count != 0U) {
            --config.key_value_head_count;
        }
    }
    if (config.model_dimension == 0U || config.layer_count == 0U ||
        config.attention_head_count == 0U || config.feed_forward_dimension == 0U ||
        config.model_dimension % config.attention_head_count != 0U) {
        throw std::invalid_argument(
            "manual Transformer settings require non-zero dimensions and width divisible by heads");
    }
    return config;
}

agentari::nn::TrainerConfig transformer_trainer_config(const ConsoleOptions& options) {
    agentari::nn::TrainerConfig config =
        agentari::nn::ByteLanguageModel::trainer_config_for_profile(options.transformer_profile);
    if (options.transformer_context_window != 0U) {
        config.maximum_sequence_length = options.transformer_context_window;
    }
    return config;
}

HierarchicalPredictionNetwork make_network(const std::size_t neurons,
                                            const std::size_t tokenizer_neurons,
                                            const float custom_neuron_ratio_percent) {
    PredictionNetworkConfig config;
    config.total_neuron_count = neurons;
    config.tokenizer_neuron_count = tokenizer_neurons;
    config.neurons_per_layer = 2000U;
    config.additional_layer_count = 24U;
    config.min_neurons_per_layer =
        agentari::text::hierarchical::Min_Neurons_Per_Layer;
    config.neuron_mix = neuron_mix_for_ratio(custom_neuron_ratio_percent);
    return HierarchicalPredictionNetwork(config);
}

std::string character_label(const PredictionCandidate& candidate) {
    if (candidate.sequence_end) {
        return "<EOS>";
    }
    if (candidate.id <= 255U) {
        const char value = static_cast<char>(candidate.id);
        if (value == ' ') {
            return "<space>";
        }
        if (value == '\n') {
            return "<newline>";
        }
        if (value == '\t') {
            return "<tab>";
        }
        return std::string{"'"} + value + "'";
    }
    return "<id:" + std::to_string(candidate.id) + ">";
}

std::string part_label(const PredictionCandidate& candidate,
                       const HierarchicalTokenizer& tokenizer) {
    if (candidate.sequence_end) {
        return "<EOS>";
    }
    if (candidate.atomic_fallback) {
        return "atomic(" + character_label(candidate) + ")";
    }
    const auto* part = tokenizer.parts().part(candidate.id);
    return part == nullptr ? "<unknown-part>" : part->text;
}

std::string word_label(const PredictionCandidate& candidate,
                       const HierarchicalTokenizer& tokenizer) {
    if (candidate.sequence_end) {
        return "<EOS>";
    }
    const std::string_view word = tokenizer.words().text(candidate.id);
    return word.empty() ? "<unknown-word>" : std::string(word);
}

template <typename Label>
void print_candidates(const ConsoleTheme& theme,
                      const std::string_view title,
                      const std::vector<PredictionCandidate>& candidates,
                      Label&& label) {
    std::cout << theme.paint(title, ConsoleColor::cyan);
    if (candidates.empty()) {
        std::cout << " <no learned association>\n";
        return;
    }
    for (const PredictionCandidate& candidate : candidates) {
        std::cout << ' ' << theme.paint(label(candidate), ConsoleColor::yellow)
                  << "[count=" << candidate.count
                  << ", p=" << std::fixed << std::setprecision(3) << candidate.probability
                  << ']';
    }
    std::cout << '\n';
}

void print_word_candidates(const ConsoleTheme& theme,
                           const std::vector<PredictionCandidate>& candidates,
                           const HierarchicalTokenizer& tokenizer) {
    std::cout << theme.paint("  next word candidates (up to 64):", ConsoleColor::magenta)
              << '\n';
    if (candidates.empty()) {
        std::cout << "    <no learned association>\n";
        return;
    }
    for (std::size_t index = 0U; index < candidates.size(); ++index) {
        const PredictionCandidate& candidate = candidates[index];
        std::cout << "    [" << std::setw(2) << index << "] "
                  << theme.paint(word_label(candidate, tokenizer), ConsoleColor::yellow)
                  << " [count=" << candidate.count
                  << ", p=" << std::fixed << std::setprecision(3)
                  << candidate.probability << "]\n";
    }
}

const char* layer_name(const std::size_t index) noexcept {
    switch (index) {
    case 0U:
        return "character";
    case 1U:
        return "part";
    case 2U:
        return "word";
    case 3U:
        return "context-left";
    default:
        return "outer";
    }
}

WordId last_known_word(const HierarchicalTokenTrace& trace) noexcept {
    for (auto iterator = trace.words.rbegin(); iterator != trace.words.rend(); ++iterator) {
        if (iterator->word != WordVocabulary::unknown_id) {
            return iterator->word;
        }
    }
    return WordVocabulary::unknown_id;
}

const PartSpan* last_learned_part(const HierarchicalTokenTrace& trace) noexcept {
    for (auto word = trace.words.rbegin(); word != trace.words.rend(); ++word) {
        for (auto part = word->parts.spans.rbegin(); part != word->parts.spans.rend(); ++part) {
            if (part->learned) {
                return &*part;
            }
        }
    }
    return nullptr;
}

#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
class RawTerminal final {
public:
    RawTerminal() = default;
    ~RawTerminal() {
        restore();
    }

    RawTerminal(const RawTerminal&) = delete;
    RawTerminal& operator=(const RawTerminal&) = delete;

    bool activate() noexcept {
        if (::isatty(STDIN_FILENO) == 0 || ::tcgetattr(STDIN_FILENO, &original_) != 0) {
            return false;
        }
        termios raw = original_;
        raw.c_lflag &= static_cast<tcflag_t>(~(ICANON | ECHO));
        raw.c_iflag &= static_cast<tcflag_t>(~(IXON | ICRNL));
        // Keep output post-processing enabled.  In particular, SSH terminals
        // need newline-to-CRLF handling so each picker row starts at column zero.
        raw.c_cc[VMIN] = 1U;
        raw.c_cc[VTIME] = 0U;
        if (::tcsetattr(STDIN_FILENO, TCSANOW, &raw) != 0) {
            return false;
        }
        active_ = true;
        return true;
    }

    void restore() noexcept {
        if (active_) {
            (void)::tcsetattr(STDIN_FILENO, TCSANOW, &original_);
            active_ = false;
        }
    }

private:
    termios original_{};
    bool active_{false};
};

class AlternateScreen final {
public:
    AlternateScreen() {
        std::cout << "\033[?1049h\033[2J\033[H" << std::flush;
    }
    ~AlternateScreen() {
        std::cout << "\033[?1049l" << std::flush;
    }

    AlternateScreen(const AlternateScreen&) = delete;
    AlternateScreen& operator=(const AlternateScreen&) = delete;
};

enum class PickerKey : std::uint8_t {
    up,
    down,
    next,
    accept,
    cancel,
};

bool read_terminal_byte(char& value, const int timeout_ms) noexcept {
    pollfd descriptor{};
    descriptor.fd = STDIN_FILENO;
    descriptor.events = POLLIN;
    const int ready = ::poll(&descriptor, 1U, timeout_ms);
    if (ready <= 0 || (descriptor.revents & POLLIN) == 0) {
        return false;
    }
    return ::read(STDIN_FILENO, &value, 1U) == 1;
}

PickerKey read_picker_key() noexcept {
    char first = '\0';
    if (!read_terminal_byte(first, -1)) {
        return PickerKey::cancel;
    }
    if (first == '\t') {
        return PickerKey::next;
    }
    if (first == '\r' || first == '\n') {
        return PickerKey::accept;
    }
    if (first == 'q' || first == 'Q' || first == 27) {
        if (first != 27) {
            return PickerKey::cancel;
        }
        char bracket = '\0';
        char direction = '\0';
        if (read_terminal_byte(bracket, 100) && bracket == '[' &&
            read_terminal_byte(direction, 100)) {
            if (direction == 'A') {
                return PickerKey::up;
            }
            if (direction == 'B') {
                return PickerKey::down;
            }
        }
        return PickerKey::cancel;
    }
    if (first == 'w' || first == 'W') {
        return PickerKey::up;
    }
    if (first == 's' || first == 'S') {
        return PickerKey::down;
    }
    return PickerKey::next;
}

class TaskControlMonitor final {
public:
    explicit TaskControlMonitor(std::atomic_bool& cancellation) noexcept
        : cancellation_(cancellation) {}

    ~TaskControlMonitor() {
        stop();
    }

    TaskControlMonitor(const TaskControlMonitor&) = delete;
    TaskControlMonitor& operator=(const TaskControlMonitor&) = delete;

    bool start() noexcept {
#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
        input_watch_enabled_ = false;
        if (::isatty(STDIN_FILENO) != 0 && ::tcgetattr(STDIN_FILENO, &original_) == 0) {
            termios raw = original_;
            raw.c_lflag &= static_cast<tcflag_t>(~(ICANON | ECHO));
            raw.c_iflag &= static_cast<tcflag_t>(~(IXON | ICRNL));
            raw.c_cc[VMIN] = 0U;
            raw.c_cc[VTIME] = 0U;
            if (::tcsetattr(STDIN_FILENO, TCSANOW, &raw) != 0) {
                return false;
            }
            input_watch_enabled_ = true;
        }
        stopping_.store(false, std::memory_order_release);
        try {
            watcher_ = std::thread(&TaskControlMonitor::watch, this);
        } catch (...) {
            if (input_watch_enabled_) {
                (void)::tcsetattr(STDIN_FILENO, TCSANOW, &original_);
            }
            return false;
        }
        active_ = true;
        return true;
#else
        return false;
#endif
    }

    void stop() noexcept {
#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
        if (!active_) {
            return;
        }
        stopping_.store(true, std::memory_order_release);
        if (watcher_.joinable()) {
            watcher_.join();
        }
        if (input_watch_enabled_) {
            (void)::tcsetattr(STDIN_FILENO, TCSANOW, &original_);
        }
        active_ = false;
#endif
    }

private:
#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
    void watch() noexcept {
        while (!stopping_.load(std::memory_order_acquire)) {
            if (console_exit_requested != 0) {
                cancellation_.store(true, std::memory_order_release);
            }
            if (!input_watch_enabled_) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                continue;
            }
            pollfd descriptor{};
            descriptor.fd = STDIN_FILENO;
            descriptor.events = POLLIN;
            const int ready = ::poll(&descriptor, 1U, 50);
            if (ready <= 0 || (descriptor.revents & POLLIN) == 0) {
                continue;
            }
            char value = '\0';
            if (::read(STDIN_FILENO, &value, 1U) != 1) {
                continue;
            }
            if (value == '\x18') {
                cancellation_.store(true, std::memory_order_release);
            }
            // Other bytes typed while a task is running are intentionally
            // consumed so they cannot become accidental training input.
        }
    }

    termios original_{};
    std::thread watcher_{};
    std::atomic_bool stopping_{false};
    bool input_watch_enabled_{false};
#endif
    std::atomic_bool& cancellation_;
    bool active_{false};
};
#endif

#if !defined(__linux__) && !defined(__APPLE__) && !defined(__unix__)
class TaskControlMonitor final {
public:
    explicit TaskControlMonitor(std::atomic_bool&) noexcept {}
    bool start() noexcept { return false; }
    void stop() noexcept {}
};
#endif

struct TerminalSize final {
    std::size_t width{80U};
    std::size_t height{24U};
};

TerminalSize detect_terminal_size() noexcept {
#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
    winsize window{};
    if (::ioctl(STDOUT_FILENO, TIOCGWINSZ, &window) == 0 && window.ws_col != 0U &&
        window.ws_row != 0U) {
        return TerminalSize{window.ws_col, window.ws_row};
    }
#endif
    return {};
}

std::string strip_ansi(std::string_view value) {
    std::string result;
    result.reserve(value.size());
    static constexpr char hex_digits[] = "0123456789abcdef";
    bool escape = false;
    bool csi = false;
    for (const char character : value) {
        if (!escape && character == '\033') {
            escape = true;
            continue;
        }
        if (escape) {
            if (!csi && character == '[') {
                csi = true;
                continue;
            }
            if ((!csi && character >= '@' && character <= '~') ||
                (csi && character >= '@' && character <= '~')) {
                escape = false;
                csi = false;
            }
            continue;
        }
        const auto byte = static_cast<unsigned char>(character);
        if (byte == static_cast<unsigned char>('\r')) {
            continue;
        }
        if (byte == static_cast<unsigned char>('\n') ||
            byte == static_cast<unsigned char>('\t') || (byte >= 32U && byte <= 126U)) {
            result.push_back(character);
        } else {
            // Model output is byte-oriented and can contain arbitrary control
            // bytes before it has learned a useful text distribution. Keep
            // the raw response in the journal, but never send those bytes to
            // an interactive terminal or a human-readable output dump.
            result.append("\\x");
            result.push_back(hex_digits[(byte >> 4U) & 0x0FU]);
            result.push_back(hex_digits[byte & 0x0FU]);
        }
    }
    return result;
}

bool contains_case_insensitive(const std::string_view text,
                               const std::string_view query) noexcept {
    if (query.empty()) {
        return true;
    }
    if (query.size() > text.size()) {
        return false;
    }
    for (std::size_t begin = 0U; begin + query.size() <= text.size(); ++begin) {
        bool match = true;
        for (std::size_t index = 0U; index < query.size(); ++index) {
            const auto left = static_cast<unsigned char>(text[begin + index]);
            const auto right = static_cast<unsigned char>(query[index]);
            if (std::tolower(left) != std::tolower(right)) {
                match = false;
                break;
            }
        }
        if (match) {
            return true;
        }
    }
    return false;
}

class CoutCapture final {
public:
    CoutCapture() : previous_(std::cout.rdbuf(buffer_.rdbuf())) {}

    ~CoutCapture() {
        std::cout.rdbuf(previous_);
    }

    CoutCapture(const CoutCapture&) = delete;
    CoutCapture& operator=(const CoutCapture&) = delete;

    [[nodiscard]] std::string take() {
        std::cout.flush();
        return buffer_.str();
    }

private:
    std::ostringstream buffer_;
    std::streambuf* previous_{nullptr};
};

// Keeps an exact local copy of ingested source while exposing only a bounded,
// query-selected slice to the byte model. It is deliberately lexical for now:
// no lossy summary replaces the original program text.
class ProgramMemory final {
public:
    explicit ProgramMemory(std::filesystem::path storage_root)
        : storage_root_(std::move(storage_root)) {}

    bool ingest(const std::filesystem::path& path, std::string& error) {
        std::error_code filesystem_error;
        if (!std::filesystem::is_regular_file(path, filesystem_error) || filesystem_error) {
            error = "source file is not readable";
            return false;
        }
        const std::uintmax_t size = std::filesystem::file_size(path, filesystem_error);
        if (filesystem_error || size > maximum_source_bytes) {
            error = "source file must be at most " + std::to_string(maximum_source_bytes) + " bytes";
            return false;
        }
        std::ifstream input(path, std::ios::binary);
        std::string source((std::istreambuf_iterator<char>(input)), {});
        if (!input.good() && !input.eof()) {
            error = "could not read source file";
            return false;
        }
        std::filesystem::create_directories(storage_root_, filesystem_error);
        if (filesystem_error) {
            error = "could not create program-memory directory";
            return false;
        }
        const std::filesystem::path stored = storage_root_ /
            ("source-" + std::to_string(++source_serial_) + ".txt");
        std::ofstream output(stored, std::ios::binary | std::ios::trunc);
        output.write(source.data(), static_cast<std::streamsize>(source.size()));
        output.close();
        if (!output) {
            error = "could not persist source copy";
            return false;
        }

        chunks_.erase(std::remove_if(chunks_.begin(), chunks_.end(),
                                     [&path](const Chunk& chunk) { return chunk.path == path; }),
                      chunks_.end());
        const std::size_t order = ++ingest_order_;
        for (std::size_t begin = 0U; begin < source.size(); begin += chunk_stride) {
            const std::size_t count = std::min(chunk_bytes, source.size() - begin);
            chunks_.push_back(Chunk{path, stored, begin, order});
            if (count == source.size() - begin) {
                break;
            }
        }
        latest_source_ = path;
        return true;
    }

    [[nodiscard]] std::string retrieve(const std::string_view query,
                                       const std::size_t byte_budget) const {
        if (chunks_.empty() || byte_budget == 0U) {
            return {};
        }
        const std::vector<std::string> terms = words(query);
        struct Candidate { std::size_t index; std::size_t score; };
        std::vector<Candidate> candidates;
        candidates.reserve(chunks_.size());
        for (std::size_t index = 0U; index < chunks_.size(); ++index) {
            const Chunk& chunk = chunks_[index];
            const std::string normalized = lowercase(read_chunk(chunk));
            std::size_t score = 0U;
            for (const std::string& term : terms) {
                std::size_t position = normalized.find(term);
                while (position != std::string::npos) {
                    ++score;
                    position = normalized.find(term, position + term.size());
                }
            }
            candidates.push_back(Candidate{index, score});
        }
        const bool has_match = std::any_of(candidates.begin(), candidates.end(),
                                           [](const Candidate value) { return value.score > 0U; });
        std::sort(candidates.begin(), candidates.end(), [this, has_match](const Candidate left,
                                                                            const Candidate right) {
            if (left.score != right.score) {
                return left.score > right.score;
            }
            const Chunk& a = chunks_[left.index];
            const Chunk& b = chunks_[right.index];
            if (!has_match && a.path == latest_source_ && b.path != latest_source_) {
                return true;
            }
            if (!has_match && b.path == latest_source_ && a.path != latest_source_) {
                return false;
            }
            return a.offset < b.offset;
        });

        std::string result;
        for (const Candidate candidate : candidates) {
            if (candidate.score == 0U && has_match) {
                break;
            }
            const Chunk& chunk = chunks_[candidate.index];
            const std::string header = "[source " + chunk.path.filename().string() +
                                       " offset=" + std::to_string(chunk.offset) + "]\n";
            if (result.size() + header.size() >= byte_budget) {
                break;
            }
            const std::size_t available = byte_budget - result.size() - header.size();
            result.append(header);
            const std::string text = read_chunk(chunk);
            result.append(text, 0U, std::min(available, text.size()));
            result.push_back('\n');
            if (result.size() >= byte_budget || result.size() > byte_budget / 2U) {
                break;
            }
        }
        return result;
    }

    [[nodiscard]] std::size_t source_count() const noexcept { return source_serial_; }
    [[nodiscard]] std::size_t chunk_count() const noexcept { return chunks_.size(); }

private:
    struct Chunk final {
        std::filesystem::path path;
        std::filesystem::path stored_path;
        std::size_t offset{};
        std::size_t order{};
    };

    static constexpr std::size_t maximum_source_bytes = 8U * 1024U * 1024U;
    static constexpr std::size_t chunk_bytes = 1024U;
    static constexpr std::size_t chunk_stride = 768U;

    static std::string lowercase(const std::string_view text) {
        std::string result(text);
        std::transform(result.begin(), result.end(), result.begin(), [](const char character) {
            return static_cast<char>(std::tolower(static_cast<unsigned char>(character)));
        });
        return result;
    }

    static std::vector<std::string> words(const std::string_view text) {
        std::vector<std::string> result;
        std::string word;
        for (const char character : text) {
            const auto value = static_cast<unsigned char>(character);
            if (std::isalnum(value) || value == '_') {
                word.push_back(static_cast<char>(std::tolower(value)));
            } else if (word.size() >= 2U) {
                result.push_back(std::move(word));
                word.clear();
            } else {
                word.clear();
            }
        }
        if (word.size() >= 2U) {
            result.push_back(std::move(word));
        }
        std::sort(result.begin(), result.end());
        result.erase(std::unique(result.begin(), result.end()), result.end());
        return result;
    }

    [[nodiscard]] static std::string read_chunk(const Chunk& chunk) {
        std::ifstream input(chunk.stored_path, std::ios::binary);
        if (!input) {
            return {};
        }
        input.seekg(static_cast<std::streamoff>(chunk.offset), std::ios::beg);
        if (!input) {
            return {};
        }
        std::string text(chunk_bytes, '\0');
        input.read(text.data(), static_cast<std::streamsize>(text.size()));
        text.resize(static_cast<std::size_t>(input.gcount()));
        return text;
    }

    std::filesystem::path storage_root_;
    std::filesystem::path latest_source_;
    std::vector<Chunk> chunks_;
    std::size_t source_serial_{0U};
    std::size_t ingest_order_{0U};
};

class ConsoleSession final {
    enum class InputReadResult : std::uint8_t {
        line,
        redraw,
        end_of_input,
    };

public:
    explicit ConsoleSession(ConsoleOptions options)
        : options_(std::move(options)),
          theme_(options_.color && options_.prompt && stdout_is_terminal(),
                 options_.color_scheme),
          tokenizer_(make_tokenizer()),
          network_(make_network(options_.neurons,
                                options_.tokenizer_neurons,
                                options_.custom_neuron_ratio_percent)),
          byte_model_(transformer_model_config(options_),
                      transformer_trainer_config(options_),
                      true),
          program_memory_(options_.data_directory / "workspaces" / options_.workspace /
                          "program-memory"),
          wikipedia_rag_(options_.data_directory / "wikipedia-rag.bin"),
          memory_database_(
              options_.data_directory / "workspaces" / options_.workspace / "memory.db",
              agentari::memory::MemoryDatabaseConfig{.enabled = options_.memory_neurons}),
          memory_read_neuron_(
              memory_database_,
              agentari::memory::MemoryNeuronConfig{.enabled = options_.memory_neurons}),
          memory_write_neuron_(
              memory_database_,
              agentari::memory::MemoryNeuronConfig{.enabled = options_.memory_neurons}),
          log_(options_.log_path),
          interactive_(options_.prompt && stdout_is_terminal() && stdin_is_terminal()) {}

    int run() {
        if (options_.resume_state) {
            restored_event_count_ = restore_state();
        }
        if (!open_state_file()) {
            std::cerr << "Could not open state file: " << options_.state_path << '\n';
            return 1;
        }
        if (!open_workspace_file()) {
            std::cerr << "Could not open workspace persistence file under: "
                      << options_.data_directory << '\n';
            return 1;
        }
        chat_name_ = options_.chat_name;
        if (!open_output_dump()) {
            std::cerr << "Could not open output file: " << options_.output_file << '\n';
            return 1;
        }
        if (options_.memory_neurons) {
            std::string memory_error;
            if (!memory_database_.load(memory_error)) {
                std::cerr << "Memory database unavailable: " << memory_error << '\n';
                log_.error("record=" + std::to_string(record_number_) +
                           " memory_database_load_failed=" + memory_error);
            } else {
                log_.info("record=" + std::to_string(record_number_) +
                          " memory_database=" + memory_database_.status_message());
            }
        }
        terminal_size_ = detect_terminal_size();
        if (interactive_) {
            render_screen();
        } else {
            print_noninteractive_intro();
        }
        log_.info("record=" + std::to_string(record_number_) +
                  " session_start restored=" + std::to_string(restored_event_count_) +
                  " workspace=" + options_.workspace + " chat=" + chat_name_ +
                  " workers=" + std::to_string(agentari::parallel::default_worker_count()));

        std::string line;
        while (true) {
            service_pending_controls();
            const InputReadResult input_result = read_input_line(line);
            if (input_result == InputReadResult::end_of_input) {
                service_pending_controls();
                break;
            }
            if (input_result == InputReadResult::redraw) {
                service_pending_controls();
                if (interactive_) {
                    render_screen();
                }
                continue;
            }
            const std::string_view input = trim(line);
            if (interactive_ && handle_viewport_command(input)) {
                render_screen();
                continue;
            }
            if (interactive_ && !input.empty()) {
                append_output("agentari> " + std::string(input) + "\n");
            }
            if (!dispatch_line(input)) {
                break;
            }
            service_pending_controls();
            if (interactive_) {
                render_screen();
            }
        }
        log_.info("record=" + std::to_string(record_number_) + " session_end");
        flush_state();
        const std::string ended = "Session ended. Learned state is stored in " +
                                  options_.state_path + ".\n";
        if (interactive_) {
            append_output(ended);
            render_screen();
        } else {
            std::cout << theme_.paint("Session ended.", ConsoleColor::cyan) << " Learned state is stored in "
                      << options_.state_path << ".\n";
        }
        std::string persistence_error;
        if (!save_persistence_config(persistence_error)) {
            log_.error("record=" + std::to_string(record_number_) +
                       " persistence_config_save_failed=" + persistence_error);
        }
        return 0;
    }

private:
    ConsoleOptions options_;
    ConsoleTheme theme_;
    HierarchicalTokenizer tokenizer_;
    HierarchicalPredictionNetwork network_;
    agentari::nn::ByteLanguageModel byte_model_;
    ProgramMemory program_memory_;
    agentari::retrieval::LosslessRagStore wikipedia_rag_;
    agentari::memory::MemoryDatabase memory_database_;
    agentari::memory::MemoryReadNeuron memory_read_neuron_;
    agentari::memory::MemoryWriteNeuron memory_write_neuron_;
    RunLog log_;
    std::ofstream state_stream_;
    std::ofstream output_dump_stream_;
    bool state_healthy_{false};
    std::size_t restored_event_count_{0U};
    std::size_t record_number_{0U};
    mutable std::atomic_bool cancel_requested_{false};
    bool interactive_{false};
    TerminalSize terminal_size_{};
    std::deque<std::string> output_history_{};
    std::size_t output_scroll_offset_{0U};
    std::string search_query_{};
    std::string chat_name_{};
    std::deque<std::pair<std::string, std::string>> chat_history_{};
    std::size_t command_count_{0U};
    bool byte_checkpoint_loaded_{false};

    struct AgentTask final {
        std::size_t id{0U};
        std::string goal;
        std::string plan;
        std::string observation;
        std::string reflection;
        bool completed{false};
    };
    std::optional<AgentTask> latest_agent_task_{};
    std::size_t next_agent_task_id_{1U};

    static constexpr std::size_t maximum_chat_history_turns = 8U;

    static constexpr std::string_view state_header = "AGENTARI_CONSOLE_STATE_V1";

    void cycle_palette() {
        options_.color_scheme = options_.color_scheme >= 8U
                                    ? 1U
                                    : options_.color_scheme + 1U;
        theme_.set_scheme(options_.color_scheme);
        append_output("  palette switched to " + std::to_string(options_.color_scheme) +
                      "\n");
    }

    void cycle_reasoning_level() {
        options_.reasoning_level = (options_.reasoning_level + 1U) % 4U;
        append_output("  reasoning level switched to " +
                      std::to_string(options_.reasoning_level) + "\n");
    }

    InputReadResult read_input_line(std::string& line) {
#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
        if (!interactive_) {
            return std::getline(std::cin, line) ? InputReadResult::line
                                                : InputReadResult::end_of_input;
        }

        RawTerminal terminal;
        if (!terminal.activate()) {
            return std::getline(std::cin, line) ? InputReadResult::line
                                                : InputReadResult::end_of_input;
        }
        line.clear();
        for (;;) {
            char value = '\0';
            const ssize_t count = ::read(STDIN_FILENO, &value, 1U);
            if (count == 0) {
                return InputReadResult::end_of_input;
            }
            if (count < 0) {
                if (errno == EINTR && console_exit_requested != 0) {
                    terminal.restore();
                    return InputReadResult::end_of_input;
                }
                if (errno == EINTR) {
                    continue;
                }
                return InputReadResult::end_of_input;
            }

            if (value == '\x10' || value == '\x12') {
                terminal.restore();
                if (value == '\x10') {
                    cycle_palette();
                } else {
                    cycle_reasoning_level();
                }
                render_screen();
                if (!terminal.activate()) {
                    return InputReadResult::redraw;
                }
                if (!line.empty()) {
                    std::cout << line << std::flush;
                }
                continue;
            }

            if (value == '\033') {
                char bracket = '\0';
                char direction = '\0';
                if (read_terminal_byte(bracket, 100) && bracket == '[' &&
                    read_terminal_byte(direction, 100) &&
                    (direction == 'A' || direction == 'B')) {
                    terminal.restore();
                    scroll_output(direction == 'A');
                    render_screen();
                    if (!terminal.activate()) {
                        return InputReadResult::redraw;
                    }
                    if (!line.empty()) {
                        std::cout << line << std::flush;
                    }
                }
                continue;
            }

            if (value == '\r' || value == '\n') {
                std::cout << "\r\n" << std::flush;
                return InputReadResult::line;
            }
            if (value == '\b' || static_cast<unsigned char>(value) == 127U) {
                if (!line.empty()) {
                    line.pop_back();
                    std::cout << "\b \b" << std::flush;
                }
                continue;
            }
            if (value == '\x04' && line.empty()) {
                return InputReadResult::end_of_input;
            }
            if (value == '\x18') {
                cancel_requested_.store(true, std::memory_order_release);
                terminal.restore();
                return InputReadResult::redraw;
            }
            if (value == '\x15') {
                line.clear();
                std::cout << "\r\033[K" << theme_.paint("agentari> ", ConsoleColor::magenta)
                          << std::flush;
                continue;
            }
            if (static_cast<unsigned char>(value) >= 32U || value == '\t') {
                line.push_back(value);
                std::cout.put(value).flush();
            }
        }
#else
        return std::getline(std::cin, line) ? InputReadResult::line
                                            : InputReadResult::end_of_input;
#endif
    }

    bool open_output_dump() {
        if (!options_.dump_output) {
            return true;
        }
        const std::filesystem::path output_path(options_.output_file);
        std::error_code filesystem_error;
        if (const std::filesystem::path parent = output_path.parent_path(); !parent.empty()) {
            std::filesystem::create_directories(parent, filesystem_error);
            if (filesystem_error) {
                return false;
            }
        }
        output_dump_stream_.open(output_path, std::ios::out | std::ios::app);
        if (!output_dump_stream_.good()) {
            return false;
        }
        output_dump_stream_ << "\n=== AgentAri session workspace=" << options_.workspace
                            << " chat=" << chat_name_ << " ===\n";
        output_dump_stream_.flush();
        return output_dump_stream_.good();
    }

    bool open_workspace_file() const {
        const std::filesystem::path workspace_directory =
            options_.data_directory / "workspaces" / options_.workspace;
        if (workspace_directory.empty()) {
            return true;
        }
        std::error_code filesystem_error;
        std::filesystem::create_directories(workspace_directory, filesystem_error);
        if (filesystem_error) {
            return false;
        }
        const std::filesystem::path workspace_path = workspace_directory / "workspace.state";
        std::ofstream workspace_stream(workspace_path, std::ios::out | std::ios::app);
        if (!workspace_stream.good()) {
            return false;
        }
        const auto size = std::filesystem::file_size(workspace_path, filesystem_error);
        if (filesystem_error) {
            return false;
        }
        if (size == 0U) {
            workspace_stream << "AGENTARI_WORKSPACE_STATE_V1\n"
                             << "workspace=" << options_.workspace << '\n'
                             << "isolation=" << (options_.isolation ? "true" : "false") << '\n';
            workspace_stream.flush();
        }
        return workspace_stream.good();
    }

    void write_dump(const std::string_view text) {
        if (!output_dump_stream_.is_open()) {
            return;
        }
        output_dump_stream_ << strip_ansi(text);
        if (text.empty() || text.back() != '\n') {
            output_dump_stream_ << '\n';
        }
        output_dump_stream_.flush();
    }

    [[nodiscard]] std::size_t output_history_limit() const noexcept {
        switch (options_.memory_compression_level) {
        case 1U:
            return 2048U;
        case 2U:
            return 1024U;
        case 3U:
            return 512U;
        default:
            return 4096U;
        }
    }

    void append_output(const std::string_view text) {
        if (text.empty()) {
            return;
        }
        const std::string clean = strip_ansi(text);
        write_dump(clean);
        std::size_t begin = 0U;
        while (begin < clean.size()) {
            const std::size_t end = clean.find('\n', begin);
            const std::size_t length = end == std::string::npos ? clean.size() - begin
                                                                 : end - begin;
            output_history_.emplace_back(clean.substr(begin, length));
            if (!output_history_.empty() && !output_history_.back().empty() &&
                output_history_.back().back() == '\r') {
                output_history_.back().pop_back();
            }
            begin = end == std::string::npos ? clean.size() : end + 1U;
        }
        while (output_history_.size() > output_history_limit()) {
            output_history_.pop_front();
        }
        output_scroll_offset_ = 0U;
    }

    [[nodiscard]] std::vector<std::size_t> matching_output_lines() const {
        std::vector<std::size_t> matches;
        matches.reserve(output_history_.size());
        for (std::size_t index = 0U; index < output_history_.size(); ++index) {
            if (contains_case_insensitive(output_history_[index], search_query_)) {
                matches.push_back(index);
            }
        }
        return matches;
    }

    [[nodiscard]] std::size_t output_rows() const noexcept {
        constexpr std::size_t reserved_rows = 16U;
        return terminal_size_.height > reserved_rows ? terminal_size_.height - reserved_rows : 1U;
    }

    void scroll_output(const bool older) {
        const std::vector<std::size_t> matches = matching_output_lines();
        const std::size_t rows = output_rows();
        const std::size_t maximum_offset = matches.size() > rows ? matches.size() - rows : 0U;
        const std::size_t step = std::max<std::size_t>(rows / 2U, 1U);
        if (older) {
            output_scroll_offset_ = std::min(maximum_offset, output_scroll_offset_ + step);
        } else {
            output_scroll_offset_ = output_scroll_offset_ > step
                                         ? output_scroll_offset_ - step
                                         : 0U;
        }
    }

    void set_search(const std::string_view query) {
        search_query_ = std::string(trim(query));
        output_scroll_offset_ = 0U;
    }

    void print_status() const {
        const auto state = network_.state();
        std::error_code checkpoint_error;
        const bool checkpoint_available =
            byte_checkpoint_loaded_ || byte_model_.optimizer_update_count() > 0U ||
            std::filesystem::is_regular_file(options_.transformer_checkpoint_path,
                                              checkpoint_error);
        const char* model_state =
            byte_checkpoint_loaded_ || byte_model_.optimizer_update_count() > 0U
                ? "loaded"
                : (checkpoint_available ? "checkpoint" : "untrained");
        std::cout << "  " << theme_.paint("[READY]", ConsoleColor::green)
                  << " workspace=" << options_.workspace << " chat=" << chat_name_
                  << " | step=" << state.step
                  << " | byte_updates=" << byte_model_.optimizer_update_count()
                  << " | model="
                  << model_state
                  << " | output=" << output_history_.size()
                  << " | cpu=" << agentari::parallel::max_cpu_usage_percent() << "%"
                  << " workers=" << agentari::parallel::default_worker_count()
                  << " | Ctrl-X stop, Ctrl-C exit";
        if (!search_query_.empty()) {
            std::cout << " | search=\"" << search_query_ << '"';
        }
        std::cout << '\n';

        const bool diagnostics = options_.debug || options_.logging_level >= 2U ||
                                 options_.reasoning_level >= 2U ||
                                 options_.verbose_thinking;
        if (!diagnostics) {
            return;
        }
        const auto& cpu = agentari::system::cpu_capabilities();
        const auto& gpu = agentari::system::gpu_capabilities();
        const std::vector<std::size_t> matches = matching_output_lines();
        std::cout << "  " << theme_.paint("network", ConsoleColor::cyan)
                  << " neurons=" << state.total_neuron_count
                  << " vocabulary=" << tokenizer_.words().size()
                  << " context=" << tokenizer_.context().snapshot().recent_words.size()
                  << " | " << theme_.paint("modes", ConsoleColor::cyan)
                  << " reasoning=" << options_.reasoning_level
                  << " verbose=" << (options_.verbose_thinking ? "on" : "off")
                  << " learning=" << options_.learning_level
                  << " compression=" << options_.memory_compression_level
                  << " logging=" << options_.logging_level
                  << " colors=" << theme_.scheme()
                  << " memory_neurons=" << (options_.memory_neurons ? "on" : "off") << '\n'
                  << "  " << theme_.paint("terminal", ConsoleColor::cyan)
                  << " " << terminal_size_.width << 'x' << terminal_size_.height
                  << " matches=" << matches.size()
                  << " scroll=" << output_scroll_offset_ << '\n'
                  << "  " << theme_.paint("hardware", ConsoleColor::cyan)
                  << " logical/usable=" << cpu.topology.logical_processors << '/'
                  << cpu.topology.usable_processors << " workers="
                  << agentari::parallel::default_worker_count() << " simd="
                  << preferred_simd_backend() << " gpu_candidate="
                  << (gpu.vulkan_candidate ? "yes" : "no")
                  << " gpu_budget=" << options_.max_gpu_usage_percent << "%\n"
                  << "  " << theme_.paint("temperature", ConsoleColor::cyan)
                  << " max=" << options_.max_temperature_celsius << " C\n"
                  << "  " << theme_.paint("paths", ConsoleColor::cyan)
                  << " program=" << options_.program_directory
                  << " data=" << options_.data_directory << '\n'
                  << "  " << theme_.paint("byte-model", ConsoleColor::cyan)
                  << " updates=" << byte_model_.optimizer_update_count()
                  << " loaded=" << (byte_checkpoint_loaded_ ? "yes" : "no")
                  << " sources=" << options_.transformer_data_directory
                  << " checkpoint=" << options_.transformer_checkpoint_path << '\n';
    }

    void print_operational_diagnostics(
        const std::string_view operation,
        const std::chrono::steady_clock::time_point started,
        const std::string_view detail) const {
        const bool benchmark = options_.debug || options_.logging_level >= 2U ||
                               options_.reasoning_level >= 2U ||
                               options_.verbose_thinking;
        if (!benchmark) {
            return;
        }
        const auto elapsed = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - started)
                                 .count();
        std::cout << "  " << theme_.paint("reasoning benchmark:", ConsoleColor::cyan)
                  << " operation=" << operation << " elapsed_ms=" << std::fixed
                  << std::setprecision(3) << elapsed;
        if (!detail.empty()) {
            std::cout << ' ' << detail;
        }
        std::cout << '\n';
        if (options_.logging_level >= 3U || options_.reasoning_level >= 3U ||
            options_.verbose_thinking) {
            const auto state = network_.state();
            std::cout << "    diagnostics: record=" << record_number_
                      << " network_step=" << state.step
                      << " output_lines=" << output_history_.size()
                      << " tokenizer_words=" << tokenizer_.words().size()
                      << " tokenizer_parts=" << tokenizer_.parts().size()
                      << " worker_count=" << agentari::parallel::default_worker_count()
                      << "\n";
        }
    }

    void render_screen() {
        if (!interactive_) {
            return;
        }
        terminal_size_ = detect_terminal_size();
        const std::vector<std::size_t> matches = matching_output_lines();
        const std::size_t rows = output_rows();
        const std::size_t maximum_offset = matches.size() > rows ? matches.size() - rows : 0U;
        output_scroll_offset_ = std::min(output_scroll_offset_, maximum_offset);
        std::cout << "\033[2J\033[H";
        print_banner();
        print_status();
        std::cout << theme_.paint("  output", ConsoleColor::magenta)
                  << " (a/Up=older, z/Down=newer, Ctrl-F=search)\n";
        const std::size_t start = matches.size() > rows
                                      ? matches.size() - rows - output_scroll_offset_
                                      : 0U;
        const std::size_t end = std::min(matches.size(), start + rows);
        if (matches.empty()) {
            std::cout << "  <no output yet>\n";
        } else {
            for (std::size_t position = start; position < end; ++position) {
                std::string line = output_history_[matches[position]];
                const std::size_t maximum_width = terminal_size_.width > 4U
                                                       ? terminal_size_.width - 4U
                                                       : terminal_size_.width;
                if (line.size() > maximum_width) {
                    line.resize(maximum_width > 3U ? maximum_width - 3U : maximum_width);
                    if (maximum_width > 3U) {
                        line.append("...");
                    }
                }
                std::cout << "  " << line << '\n';
            }
        }
        std::cout << theme_.paint("  navigation", ConsoleColor::cyan)
                  << " a/Up older, z/Down newer | /search TEXT | /clear-search\n"
                  << theme_.paint("agentari> ", ConsoleColor::magenta) << std::flush;
    }

    bool handle_viewport_command(const std::string_view input) {
        if (input == "a" || input == "\033[A") {
            scroll_output(true);
            return true;
        }
        if (input == "z" || input == "\033[B") {
            scroll_output(false);
            return true;
        }
        if (command_is(input, "/search")) {
            set_search(command_argument(input, "/search"));
            return true;
        }
        if (input == "/clear-search") {
            set_search({});
            return true;
        }
        const std::size_t search_key = input.find('\x06');
        if (search_key != std::string_view::npos) {
            set_search(input.substr(search_key + 1U));
            return true;
        }
        return false;
    }

    bool dispatch_line(const std::string_view input) {
        const bool direct_picker = interactive_ && command_is(input, "/predict") &&
                                   picker_available();
        if (direct_picker) {
            const bool keep_running = handle_line(input);
            return console_exit_requested == 0 ? keep_running : false;
        }
        bool keep_running = true;
        std::string output;
        {
            CoutCapture capture;
            keep_running = handle_line(input);
            output = capture.take();
        }
        if (console_exit_requested != 0) {
            keep_running = false;
        }
        if (!output.empty()) {
            const std::string safe_output = strip_ansi(output);
            if (!interactive_) {
                std::cout << safe_output;
            }
            append_output(safe_output);
        }
        ++command_count_;
        return keep_running;
    }

    void print_banner() const {
        std::cout << theme_.paint("  +----------------------------------------------------------+",
                                  ConsoleColor::cyan)
                  << '\n'
                  << theme_.paint("  |", ConsoleColor::cyan) << "  "
                  << theme_.paint("AGENTARI", ConsoleColor::magenta) << "  "
                  << theme_.paint("· o + * O #", ConsoleColor::yellow) << "  "
                  << theme_.paint("SSH CONSOLE", ConsoleColor::white)
                  << "                         " << theme_.paint("|", ConsoleColor::cyan)
                  << '\n'
                  << theme_.paint("  |", ConsoleColor::cyan) << "  "
                  << theme_.paint("keys", ConsoleColor::cyan) << ": "
                  << theme_.paint("Ctrl-X", ConsoleColor::yellow) << " stop  "
                  << theme_.paint("Ctrl-C", ConsoleColor::red) << " save+exit "
                  << theme_.paint("|", ConsoleColor::cyan) << '\n'
                  << theme_.paint("  |", ConsoleColor::cyan) << "  "
                  << theme_.paint("keys", ConsoleColor::cyan) << ": "
                  << theme_.paint("Ctrl-P", ConsoleColor::green) << " palette  "
                  << theme_.paint("Ctrl-R", ConsoleColor::blue) << " reasoning "
                  << theme_.paint("|", ConsoleColor::cyan)
                  << '\n'
                  << theme_.paint("  +----------------------------------------------------------+",
                                  ConsoleColor::cyan)
                  << '\n';
    }

    void print_noninteractive_intro() {
        std::string intro;
        {
            CoutCapture capture;
            print_banner();
            print_status();
            std::cout << "Type a message to chat. Use /help for commands.\n";
            intro = capture.take();
        }
        std::cout << intro;
        write_dump(intro);
    }

    void flush_state() {
        if (!state_stream_.is_open()) {
            return;
        }
        state_stream_.flush();
        state_healthy_ = state_stream_.good();
    }

    void save_state_now() {
        flush_state();
        log_.info("record=" + std::to_string(record_number_) + " manual_save");
        std::cout << "  " << theme_.paint("[SAVED]", ConsoleColor::green)
                  << " state journal flushed";
        if (!state_healthy_) {
            std::cout << " " << theme_.paint("write failed", ConsoleColor::red);
        }
        std::cout << '\n';
    }

    [[nodiscard]] bool save_persistence_config(std::string& error) const {
        agentari::config::Values values{
            {"program_directory", options_.program_directory.string()},
            {"data_directory", options_.data_directory.string()},
            {"workspace", options_.workspace},
            {"persistence", options_.persistence ? "true" : "false"},
            {"isolation", options_.isolation ? "true" : "false"},
            {"memory_neurons", options_.memory_neurons ? "true" : "false"},
            {"reasoning_level", std::to_string(options_.reasoning_level)},
            {"debug", options_.debug ? "true" : "false"},
            {"verbose_thinking", options_.verbose_thinking ? "true" : "false"},
            {"learning_level", std::to_string(options_.learning_level)},
            {"memory_compression_level", std::to_string(options_.memory_compression_level)},
            {"logging_level", std::to_string(options_.logging_level)},
            {"color_scheme", std::to_string(options_.color_scheme)},
            {"dump_output", options_.dump_output ? "true" : "false"},
            {"prompt", options_.prompt ? "true" : "false"},
            {"color", options_.color ? "true" : "false"},
            {"workers", std::to_string(options_.workers)},
            {"max_cpu_usage", std::to_string(options_.max_cpu_usage_percent)},
            {"max_gpu_usage", std::to_string(options_.max_gpu_usage_percent)},
            {"max_temperature", std::to_string(options_.max_temperature_celsius)},
            {"thermal_control", options_.thermal_control_enabled ? "true" : "false"},
            {"total_neurons", std::to_string(options_.neurons)},
            {"tokenizer_neurons", std::to_string(options_.tokenizer_neurons)},
            {"transformer_profile", options_.transformer_profile},
            {"parameter_count", std::to_string(options_.transformer_parameter_count)},
            {"context_window", std::to_string(options_.transformer_context_window)},
            {"attention_heads", std::to_string(options_.transformer_attention_heads)},
            {"layers", std::to_string(options_.transformer_layer_count)},
            {"model_width", std::to_string(options_.transformer_model_width)},
            {"feed_forward_dimension",
             std::to_string(options_.transformer_feed_forward_dimension)},
            {"custom_neuron_ratio_percent",
             std::to_string(options_.custom_neuron_ratio_percent)},
            {"preferred_drive", options_.preferred_drive.string()},
            {"transformer_data_directory", options_.transformer_data_directory.string()},
            {"transformer_checkpoint", options_.transformer_checkpoint_path.string()},
            {"transformer_updates", std::to_string(options_.transformer_updates)},
            {"transformer_bytes_per_file", std::to_string(options_.transformer_bytes_per_file)},
            {"transformer_windows_per_file", std::to_string(options_.transformer_windows_per_file)},
        };
        return agentari::config::write(options_.persistence_config_path, values, error);
    }

    void service_pending_controls() {
        if (console_save_requested == 0) {
            return;
        }
        console_save_requested = 0;
        if (!interactive_) {
            save_state_now();
            return;
        }
        flush_state();
        log_.info("record=" + std::to_string(record_number_) + " signal_save");
        std::string message = "  [SAVED] state journal flushed";
        if (!state_healthy_) {
            message.append(" (write failed)");
        }
        message.push_back('\n');
        append_output(message);
    }

    [[nodiscard]] bool consume_cancel_request() const noexcept {
        return cancel_requested_.exchange(false, std::memory_order_acq_rel);
    }

    void announce_cancelled(const std::string_view task) const {
        std::cout << "  " << theme_.paint("[CANCELLED]", ConsoleColor::yellow) << ' ' << task
                  << " did not continue.\n";
    }

    std::size_t restore_state() {
        std::ifstream input(options_.state_path);
        if (!input) {
            return 0U;
        }
        std::string line;
        if (!std::getline(input, line)) {
            return 0U;
        }
        if (line != state_header) {
            throw std::runtime_error("unsupported console state header");
        }

        std::size_t restored = 0U;
        while (std::getline(input, line)) {
            if (line.empty()) {
                continue;
            }
            std::istringstream event{line};
            char kind = '\0';
            event >> kind;
            if (kind == 'L') {
                std::string text;
                if (!(event >> std::quoted(text))) {
                    throw std::runtime_error("invalid learned record in state file");
                }
                (void)network_.train_step(tokenizer_, text);
            } else if (kind == 'F') {
                float quality = 0.0F;
                float confidence = 1.0F;
                std::string text;
                if (!(event >> quality >> confidence >> std::quoted(text)) ||
                    !std::isfinite(quality) || !std::isfinite(confidence)) {
                    throw std::runtime_error("invalid feedback record in state file");
                }
                const HierarchicalTokenTrace trace = tokenizer_.encode(text);
                tokenizer_.apply_teacher_feedback(trace, quality);
                network_.apply_teacher_feedback(trace, quality, confidence);
            } else if (kind == 'C') {
                std::string user_text;
                std::string response;
                if (!(event >> std::quoted(user_text) >> std::quoted(response))) {
                    throw std::runtime_error("invalid chat record in state file");
                }
                remember_chat_turn(user_text, response);
            } else {
                throw std::runtime_error("unknown record in state file");
            }
            std::string extra;
            if (event >> extra) {
                throw std::runtime_error("trailing data in state record");
            }
            ++record_number_;
            ++restored;
        }
        return restored;
    }

    bool open_state_file() {
        const std::filesystem::path state_path(options_.state_path);
        std::error_code filesystem_error;
        if (const std::filesystem::path parent = state_path.parent_path(); !parent.empty()) {
            std::filesystem::create_directories(parent, filesystem_error);
            if (filesystem_error) {
                return false;
            }
        }
        state_stream_.open(state_path, std::ios::out | std::ios::app);
        if (!state_stream_.good()) {
            return false;
        }
        const auto size = std::filesystem::file_size(state_path, filesystem_error);
        if (filesystem_error) {
            return false;
        }
        if (size == 0U) {
            state_stream_ << state_header << '\n';
            state_stream_.flush();
        }
        state_healthy_ = state_stream_.good();
        return state_healthy_;
    }

    bool append_learn_event(const std::string_view text) {
        if (!state_healthy_) {
            return false;
        }
        state_stream_ << "L " << std::quoted(std::string(text)) << '\n';
        state_stream_.flush();
        state_healthy_ = state_stream_.good();
        return state_healthy_;
    }

    bool append_feedback_event(const float quality,
                               const float confidence,
                               const std::string_view text) {
        if (!state_healthy_) {
            return false;
        }
        state_stream_ << "F " << std::setprecision(9) << quality << ' ' << confidence << ' '
                      << std::quoted(std::string(text)) << '\n';
        state_stream_.flush();
        state_healthy_ = state_stream_.good();
        return state_healthy_;
    }

    bool append_chat_event(const std::string_view user_text,
                           const std::string_view response) {
        if (!state_healthy_) {
            return false;
        }
        state_stream_ << "C " << std::quoted(std::string(user_text)) << ' '
                      << std::quoted(std::string(response)) << '\n';
        state_stream_.flush();
        state_healthy_ = state_stream_.good();
        return state_healthy_;
    }

    bool write_agent_trace(const AgentTask& task) const {
        const std::filesystem::path trace_directory = options_.data_directory / "workspaces" /
                                                      options_.workspace / "agent-traces";
        std::error_code error;
        std::filesystem::create_directories(trace_directory, error);
        if (error) {
            return false;
        }
        const std::filesystem::path trace_path =
            trace_directory / ("task-" + std::to_string(task.id) + ".txt");
        std::ofstream output(trace_path, std::ios::out | std::ios::trunc);
        if (!output) {
            return false;
        }
        output << "AGENTARI_AGENT_TRACE_V1\n"
               << "task=" << task.id << "\nstatus=" << (task.completed ? "completed" : "active")
               << "\ngoal=" << task.goal << "\n\nPLAN\n" << task.plan
               << "\n\nOBSERVATION\n" << task.observation
               << "\n\nREFLECTION\n" << task.reflection << '\n';
        return output.good();
    }

    bool run_agent_task(const std::string_view goal) {
        if (goal.empty()) {
            std::cout << "Usage: /agent GOAL\n";
            return true;
        }
        AgentTask task;
        task.id = next_agent_task_id_++;
        task.goal = std::string(goal);
        const std::string evidence = program_memory_.retrieve(goal, 1024U);
        task.plan = "1. Retrieve bounded, lossless source evidence.\n"
                    "2. Form a tentative answer using the current model.\n"
                    "3. Record the observation and wait for explicit reflection.\n"
                    "Allowed tools: source.retrieve, source.inspect.\n"
                    "Denied tools: shell execution, network access, file writes.";
        task.observation = evidence.empty() ? "No indexed source evidence matched this goal."
                                            : evidence;
        latest_agent_task_ = task;
        std::cout << theme_.paint("agent plan:", ConsoleColor::cyan) << " task=" << task.id
                  << "\n" << task.plan << "\n"
                  << theme_.paint("agent observation:", ConsoleColor::cyan) << "\n"
                  << task.observation << '\n';
        if (!write_agent_trace(*latest_agent_task_)) {
            std::cout << theme_.paint("warning:", ConsoleColor::yellow)
                      << " could not persist the agent trace\n";
        }
        return chat_with_byte_model("[AGENT TASK]\nGoal: " + task.goal +
                                    "\nUse only the provided source evidence. State uncertainty.\n"
                                    "Answer:");
    }

    bool reflect_on_agent_task(const std::string_view reflection) {
        if (!latest_agent_task_.has_value()) {
            std::cout << "agent reflection unavailable: run /agent first\n";
            return true;
        }
        if (reflection.empty()) {
            std::cout << "Usage: /agent-reflect NOTE\n";
            return true;
        }
        latest_agent_task_->reflection = std::string(reflection);
        latest_agent_task_->completed = true;
        if (!write_agent_trace(*latest_agent_task_)) {
            std::cout << theme_.paint("warning:", ConsoleColor::yellow)
                      << " could not persist the agent reflection\n";
            return true;
        }
        std::cout << theme_.paint("agent reflection recorded", ConsoleColor::green)
                  << " task=" << latest_agent_task_->id << '\n';
        return true;
    }

    void print_agent_status() const {
        if (!latest_agent_task_.has_value()) {
            std::cout << "agent status: no task has run in this session\n";
            return;
        }
        const AgentTask& task = *latest_agent_task_;
        std::cout << "agent status: task=" << task.id
                  << " state=" << (task.completed ? "completed" : "awaiting reflection")
                  << " evidence=" << (task.observation.empty() ? "none" : "captured") << '\n';
    }

    void remember_chat_turn(const std::string_view user_text,
                            const std::string_view response) {
        chat_history_.emplace_back(user_text, response);
        while (chat_history_.size() > maximum_chat_history_turns) {
            chat_history_.pop_front();
        }
    }

    bool ingest_program_file(const std::string_view text) {
        if (text.empty()) {
            std::cout << "Usage: /ingest-file PATH\n";
            return true;
        }
        const std::filesystem::path path = resolve_path(text, options_.program_directory);
        std::string error;
        if (!program_memory_.ingest(path, error)) {
            std::cout << theme_.paint("source ingest failed:", ConsoleColor::red)
                      << ' ' << error << '\n';
            return true;
        }
        std::cout << theme_.paint("source ingested", ConsoleColor::green)
                  << " files=" << program_memory_.source_count()
                  << " chunks=" << program_memory_.chunk_count()
                  << " path=" << path << '\n';
        return true;
    }

    void print_program_memory(const std::string_view query) const {
        if (program_memory_.chunk_count() == 0U) {
            std::cout << "program memory: no source files ingested\n";
            return;
        }
        std::cout << theme_.paint("program memory:", ConsoleColor::cyan)
                  << " files=" << program_memory_.source_count()
                  << " chunks=" << program_memory_.chunk_count() << '\n';
        if (!query.empty()) {
            const std::string result = program_memory_.retrieve(query, 768U);
            std::cout << (result.empty() ? "  no matching source chunk\n" : result);
        }
    }

    void print_wikipedia_rag(const std::string_view query) const {
        std::cout << theme_.paint("offline RAG:", ConsoleColor::cyan)
                  << " state=" << (wikipedia_rag_.healthy() ? "ready" : "unavailable")
                  << " chunks=" << wikipedia_rag_.chunk_count()
                  << " store=" << wikipedia_rag_.path() << '\n';
        if (!wikipedia_rag_.healthy()) {
            std::cout << "  " << wikipedia_rag_.error() << '\n';
        } else if (!query.empty()) {
            const std::string result = wikipedia_rag_.context(query, 2048U, 4U);
            std::cout << (result.empty() ? "  no matching Wikipedia chunk\n" : result);
        }
    }

    void print_memory_database() const {
        std::cout << theme_.paint("memory database:", ConsoleColor::cyan)
                  << " enabled=" << (options_.memory_neurons ? "yes" : "no")
                  << " records=" << memory_database_.size()
                  << " state=" << memory_database_.status_message()
                  << " path=" << memory_database_.path() << '\n';
        if (memory_database_.recovered_truncated_tail()) {
            std::cout << "  recovered complete records and ignored an incomplete or corrupt "
                         "final append\n";
        }
        if (options_.memory_neurons) {
            std::cout << "  read_neuron=" << (memory_read_neuron_.scalar_state() > 0.0F ? "ready" : "off")
                      << " write_neuron="
                      << (memory_write_neuron_.scalar_state() > 0.0F ? "ready" : "off") << '\n';
        }
    }

    [[nodiscard]] std::string chat_prompt_with_history(
        const std::string_view current_prompt) const {
        const std::size_t maximum_context =
            byte_model_.model_config().maximum_sequence_length;
        constexpr std::size_t continuation_reserve = 128U;
        const std::size_t prompt_budget = maximum_context > continuation_reserve
                                              ? maximum_context - continuation_reserve
                                              : maximum_context;
        std::string current = "<|im_start|>user\n" + std::string(current_prompt) +
                              "<|im_end|>\n<|im_start|>assistant\n";
        if (current.size() > prompt_budget) {
            current.erase(0U, current.size() - prompt_budget);
            return current;
        }

        const std::size_t retrieval_budget = std::min<std::size_t>(
            2048U, prompt_budget > current.size() ? (prompt_budget - current.size()) / 3U : 0U);
        std::string evidence;
        if (retrieval_budget > 0U) {
            const std::size_t local_budget = retrieval_budget / 2U;
            const std::string local = program_memory_.retrieve(current_prompt, local_budget);
            const std::string wikipedia = wikipedia_rag_.context(
                current_prompt, retrieval_budget - local_budget, 3U);
            if (!local.empty() || !wikipedia.empty()) {
                evidence = "<|im_start|>system\nYou are AgentAri. Use relevant "
                           "source context when it helps; do not invent missing evidence.\n" +
                           local + wikipedia + "<|im_end|>\n";
            }
        }

        std::size_t history_budget = prompt_budget - current.size();
        history_budget = history_budget > evidence.size() ? history_budget - evidence.size() : 0U;
        static constexpr std::array<std::size_t, 4U> budget_numerator{4U, 3U, 2U, 1U};
        history_budget = history_budget *
                         budget_numerator[std::min<std::size_t>(
                             options_.memory_compression_level, 3U)] / 4U;

        std::vector<std::string> retained_reversed;
        std::size_t retained_bytes = 0U;
        for (auto turn = chat_history_.rbegin(); turn != chat_history_.rend(); ++turn) {
            std::string encoded = "<|im_start|>user\n" + turn->first +
                                  "<|im_end|>\n<|im_start|>assistant\n" +
                                  turn->second + "<|im_end|>\n";
            if (encoded.size() > history_budget -
                                     std::min(history_budget, retained_bytes)) {
                break;
            }
            retained_bytes += encoded.size();
            retained_reversed.push_back(std::move(encoded));
        }

        const std::size_t omitted_turns =
            chat_history_.size() - retained_reversed.size();
        std::string prompt = evidence;
        if (omitted_turns > 0U) {
            prompt.append("<|im_start|>system\n[context window omitted ");
            prompt.append(std::to_string(omitted_turns));
            prompt.append(" older turn(s); exact turns remain in the chat journal]"
                          "<|im_end|>\n");
        }
        for (auto turn = retained_reversed.rbegin(); turn != retained_reversed.rend(); ++turn) {
            prompt.append(*turn);
        }
        prompt.append(current);
        if (prompt.size() > prompt_budget) {
            prompt.erase(0U, prompt.size() - prompt_budget);
        }
        return prompt;
    }

    void report_state_write_failure() const {
        std::cout << "  " << theme_.paint("warning:", ConsoleColor::red)
                  << " learned state could not be written to "
                  << options_.state_path << '\n';
    }

    bool configure_cpu_budget(const std::string_view argument) {
        const std::string_view value = trim(argument);
        const auto& topology = agentari::system::cpu_capabilities().topology;
        if (value.empty()) {
            append_output("  cpu budget=" +
                          std::to_string(agentari::parallel::max_cpu_usage_percent()) +
                          "% hard_cap=" +
                          std::to_string(agentari::parallel::hard_max_cpu_usage_percent) +
                          "% logical/usable=" +
                          std::to_string(topology.logical_processors) + "/" +
                          std::to_string(topology.usable_processors) + " workers=" +
                          std::to_string(agentari::parallel::default_worker_count()) + "\n");
            return true;
        }
        std::size_t percent = 0U;
        if (!parse_size(value, percent) || percent == 0U ||
            percent > agentari::parallel::hard_max_cpu_usage_percent) {
            append_output("  cpu budget must be an integer from 1 to " +
                          std::to_string(agentari::parallel::hard_max_cpu_usage_percent) + "%\n");
            return true;
        }
        options_.max_cpu_usage_percent = percent;
        agentari::parallel::set_max_cpu_usage_percent(percent);
        append_output("  cpu budget set to " + std::to_string(percent) + "% -> " +
                      std::to_string(agentari::parallel::default_worker_count()) +
                      " automatic worker(s)\n");
        log_.info("cpu_budget=" + std::to_string(percent) +
                  " effective_workers=" +
                  std::to_string(agentari::parallel::default_worker_count()));
        return true;
    }

    bool configure_temperature(const std::string_view argument) {
        const std::string_view value = trim(argument);
        if (value.empty()) {
            const agentari::thermal::Reading reading = agentari::thermal::read_sensors();
            std::ostringstream output;
            output << "  thermal cap=" << options_.max_temperature_celsius
                   << "C control=" << (options_.thermal_control_enabled ? "on" : "off")
                   << " resume=" << (options_.max_temperature_celsius > 5U
                                          ? options_.max_temperature_celsius - 5U
                                          : 1U)
                   << "C current=";
            if (reading.available()) {
                output << std::fixed << std::setprecision(1) << reading.maximum_celsius << "C"
                       << " sensors=" << reading.sensor_count;
            } else {
                output << "unavailable";
            }
            output << "\n";
            append_output(output.str());
            return true;
        }
        std::size_t cap = 0U;
        if (!parse_size(value, cap) || cap == 0U || cap > 120U) {
            append_output("  temperature cap must be an integer from 1 to 120 C\n");
            return true;
        }
        options_.max_temperature_celsius = cap;
        options_.thermal_control_enabled = true;
        std::string error;
        if (!save_persistence_config(error)) {
            append_output("  warning: could not save thermal setting: " + error + "\n");
        }
        append_output("  thermal pacing cap set to " + std::to_string(cap) +
                      "C; resume threshold=" +
                      std::to_string(cap > 5U ? cap - 5U : 1U) + "C\n");
        log_.info("thermal_cap=" + std::to_string(cap));
        return true;
    }

    bool select_model_for_restart(const std::string_view selector) {
        if (selector.empty()) {
            std::cout << "Usage: /model-use INDEX|NAME\n";
            print_model_inventory(options_);
            return true;
        }
        std::string error;
        const auto record = find_model_record(options_, selector, error);
        if (!record.has_value()) {
            std::cout << theme_.paint("model selection failed:", ConsoleColor::red)
                      << ' ' << error << '\n';
            return true;
        }
        if (!save_model_selection(options_, *record, error)) {
            std::cout << theme_.paint("model selection could not be saved:", ConsoleColor::red)
                      << ' ' << error << '\n';
            return true;
        }

        const auto value_or_size = [&](const std::string_view key,
                                       std::size_t& destination) {
            const std::string value = agentari::model::value_or(record->values, key);
            std::size_t parsed = 0U;
            if (!value.empty() && parse_size(value, parsed)) {
                destination = parsed;
            }
        };
        options_.transformer_profile =
            agentari::model::value_or(record->values, "transformer_profile");
        options_.transformer_checkpoint_path = std::filesystem::absolute(record->checkpoint);
        options_.transformer_checkpoint_explicit = true;
        options_.workspace = sanitize_component(
            agentari::model::value_or(record->values, "model_name",
                                      record->manifest.parent_path().filename().string()),
            "default");
        options_.persistence = true;
        value_or_size("parameter_count", options_.transformer_parameter_count);
        value_or_size("context_window", options_.transformer_context_window);
        value_or_size("attention_heads", options_.transformer_attention_heads);
        value_or_size("layers", options_.transformer_layer_count);
        value_or_size("model_width", options_.transformer_model_width);
        value_or_size("feed_forward_dimension", options_.transformer_feed_forward_dimension);
        if (const std::string value = agentari::model::value_or(
                record->values, "transformer_data_directory"); !value.empty()) {
            options_.transformer_data_directory = value;
        }
        std::cout << theme_.paint("[MODEL SELECTED] ", ConsoleColor::green)
                  << agentari::model::value_or(
                         record->values, "model_name",
                         record->manifest.parent_path().filename().string())
                  << "\n  checkpoint=" << options_.transformer_checkpoint_path
                  << "\n  AgentAri will close now so the selected model can be constructed with its own shape.\n"
                  << "  Run `agentari` again to load it.\n";
        return false;
    }

    bool handle_line(const std::string_view line) {
        if (line.find('\x18') != std::string_view::npos) {
            cancel_requested_.store(false, std::memory_order_release);
            announce_cancelled("the pending input");
            return true;
        }
        if (consume_cancel_request()) {
            announce_cancelled("the pending task");
            return true;
        }
        if (line.empty()) {
            return true;
        }
        if (line == "/quit" || line == "/exit") {
            return false;
        }
        if (line == "/help") {
            print_usage("agentari-console");
            return true;
        }
        if (line == "/state") {
            print_state();
            return true;
        }
        if (line == "/context") {
            print_context();
            return true;
        }
        if (line == "/memory-db") {
            print_memory_database();
            return true;
        }
        if (line == "/neurons") {
            print_functional_neuron_catalog();
            return true;
        }
        if (command_is(line, "/cpu")) {
            return configure_cpu_budget(command_argument(line, "/cpu"));
        }
        if (command_is(line, "/temperature") || command_is(line, "/temp")) {
            const std::string_view command = command_is(line, "/temperature")
                                                 ? "/temperature"
                                                 : "/temp";
            return configure_temperature(command_argument(line, command));
        }
        if (line == "/save") {
            save_state_now();
            return true;
        }
        if (command_is(line, "/learn")) {
            return learn(command_argument(line, "/learn"));
        }
        if (command_is(line, "/predict")) {
            return predict(command_argument(line, "/predict"));
        }
        if (command_is(line, "/generate")) {
            return generate(command_argument(line, "/generate"));
        }
        if (command_is(line, "/generate-words")) {
            return generate_words(command_argument(line, "/generate-words"));
        }
        if (command_is(line, "/inspect")) {
            return inspect(command_argument(line, "/inspect"));
        }
        if (command_is(line, "/feedback")) {
            return feedback(command_argument(line, "/feedback"));
        }
        if (command_is(line, "/train")) {
            return train_byte_model(false, command_argument(line, "/train"), false);
        }
        if (command_is(line, "/train-timed")) {
            return train_byte_model(false, command_argument(line, "/train-timed"), true);
        }
        if (command_is(line, "/train-resume")) {
            return train_byte_model(true, command_argument(line, "/train-resume"), false);
        }
        if (line == "/train-status") {
            print_byte_model_status();
            return true;
        }
        if (line == "/model-list" || command_is(line, "/models")) {
            const std::string_view selector = command_argument(line, "/models");
            if (selector.empty()) {
                print_model_inventory(options_);
                return true;
            }
            return select_model_for_restart(selector);
        }
        if (command_is(line, "/model-use") || command_is(line, "/select-model")) {
            const std::string_view command = command_is(line, "/model-use")
                                                 ? "/model-use"
                                                 : "/select-model";
            return select_model_for_restart(command_argument(line, command));
        }
        if (command_is(line, "/model")) {
            const std::string_view argument = command_argument(line, "/model");
            if (argument == "list") {
                print_model_inventory(options_);
                return true;
            }
            if (command_is(argument, "use")) {
                return select_model_for_restart(command_argument(argument, "use"));
            }
            std::cout << "Usage: /model list | /model use INDEX|NAME\n";
            return true;
        }
        if (command_is(line, "/ingest-file")) {
            return ingest_program_file(command_argument(line, "/ingest-file"));
        }
        if (command_is(line, "/program-memory")) {
            print_program_memory(command_argument(line, "/program-memory"));
            return true;
        }
        if (command_is(line, "/rag")) {
            print_wikipedia_rag(command_argument(line, "/rag"));
            return true;
        }
        if (command_is(line, "/agent-reflect")) {
            return reflect_on_agent_task(command_argument(line, "/agent-reflect"));
        }
        if (line == "/agent-status") {
            print_agent_status();
            return true;
        }
        if (command_is(line, "/agent")) {
            return run_agent_task(command_argument(line, "/agent"));
        }
        if (command_is(line, "/chat-branches")) {
            return chat_with_byte_model_branches(
                command_argument(line, "/chat-branches"));
        }
        if (command_is(line, "/chat")) {
            return chat_with_byte_model(command_argument(line, "/chat"));
        }
        if (line.front() == '/') {
            std::cout << theme_.paint("Unknown command.", ConsoleColor::red)
                      << " Type /help.\n";
            log_.error("record=" + std::to_string(record_number_) + " unknown_command");
            return true;
        }
        return chat_with_byte_model(line);
    }

    bool learn(const std::string_view text) {
        if (text.empty()) {
            std::cout << "Usage: /learn TEXT\n";
            return true;
        }
        if (consume_cancel_request()) {
            announce_cancelled("learning");
            return true;
        }
        if (options_.learning_level == 0U) {
            std::cout << "  learning is disabled (learning_level=0); input was not stored.\n";
            return true;
        }
        try {
            const auto started = std::chrono::steady_clock::now();
            TaskControlMonitor control(cancel_requested_);
            (void)control.start();
            const HierarchicalTokenTrace trace = network_.train_step(tokenizer_, text);
            control.stop();
            const bool cancelled = consume_cancel_request();
            ++record_number_;
            if (!append_learn_event(text)) {
                report_state_write_failure();
            }
            if (cancelled) {
                std::cout << "  " << theme_.paint("[CANCELLED]", ConsoleColor::yellow)
                          << " the atomic learning update completed and was saved.\n";
                return true;
            }
            const auto elapsed = std::chrono::duration<double>(
                                      std::chrono::steady_clock::now() - started)
                                      .count();
            const auto state = network_.state();
            std::cout << theme_.paint("learned", ConsoleColor::green)
                      << " record=" << record_number_ << " step=" << state.step
                      << " bytes=" << text.size() << " atomic=" << trace.atomic_tokens.size()
                      << " words=" << trace.words.size() << " parts=" << tokenizer_.parts().size()
                      << " vocabulary=" << tokenizer_.words().size() << " elapsed_s="
                      << std::fixed << std::setprecision(4) << elapsed << '\n';
            log_.info("record=" + std::to_string(record_number_) +
                      " learned bytes=" + std::to_string(text.size()) +
                      " atomic=" + std::to_string(trace.atomic_tokens.size()) +
                      " words=" + std::to_string(trace.words.size()) +
                      " step=" + std::to_string(state.step));
            print_predictions(trace, false);
            print_operational_diagnostics(
                "learn", started,
                "atomic=" + std::to_string(trace.atomic_tokens.size()) +
                    " words=" + std::to_string(trace.words.size()));
        } catch (const std::exception& exception) {
            std::cout << theme_.paint("learn failed:", ConsoleColor::red) << ' '
                      << exception.what() << '\n';
            log_.error("record=" + std::to_string(record_number_) +
                       " learn_failed=" + exception.what());
        }
        return true;
    }

    bool predict(const std::string_view text) const {
        if (text.empty()) {
            std::cout << "Usage: /predict TEXT\n";
            return true;
        }
        const auto started = std::chrono::steady_clock::now();
        const HierarchicalTokenTrace trace = tokenizer_.encode(text);
        std::cout << "read-only prediction trace: bytes=" << text.size()
                  << " atomic=" << trace.atomic_tokens.size()
                  << " words=" << trace.words.size() << '\n';
        print_predictions(trace, true);
        print_operational_diagnostics(
            "predict", started,
            "atomic=" + std::to_string(trace.atomic_tokens.size()) +
                " words=" + std::to_string(trace.words.size()));
        return true;
    }

    bool generate(const std::string_view text) {
        if (text.empty()) {
            std::cout << "Usage: /generate TEXT\n";
            return true;
        }
        if (consume_cancel_request()) {
            announce_cancelled("character generation");
            return true;
        }
        const auto started = std::chrono::steady_clock::now();
        const HierarchicalTokenTrace trace = tokenizer_.encode(text);
        const std::uint32_t current = trace.atomic_tokens.empty()
                                           ? sequence_begin_id
                                           : trace.atomic_tokens.back().id;
        TaskControlMonitor control(cancel_requested_);
        (void)control.start();
        const auto generated = network_.generate_characters(current, 64U);
        control.stop();
        if (consume_cancel_request()) {
            announce_cancelled("character generation");
            return true;
        }
        std::cout << theme_.paint("generated", ConsoleColor::green)
                  << " continuation steps=" << generated.steps
                  << " stopped=" << (generated.stopped_on_sequence_end ? "yes" : "no")
                  << " text=\"" << generated.text << "\"\n";
        print_operational_diagnostics("generate", started,
                                     "steps=" + std::to_string(generated.steps));
        return true;
    }

    bool generate_words(const std::string_view text) {
        if (text.empty()) {
            std::cout << "Usage: /generate-words TEXT\n";
            return true;
        }
        if (consume_cancel_request()) {
            announce_cancelled("word generation");
            return true;
        }
        const auto started = std::chrono::steady_clock::now();
        TaskControlMonitor control(cancel_requested_);
        (void)control.start();
        const auto generated = network_.generate_words(tokenizer_, text, 16U, 1U);
        control.stop();
        if (consume_cancel_request()) {
            announce_cancelled("word generation");
            return true;
        }
        std::cout << theme_.paint("generated", ConsoleColor::green)
                  << " word continuation steps=" << generated.steps
                  << " stopped=" << (generated.stopped_on_sequence_end ? "yes" : "no")
                  << " text=\"" << generated.text << "\"\n";
        print_operational_diagnostics("generate-words", started,
                                     "steps=" + std::to_string(generated.steps));
        return true;
    }

    bool inspect(const std::string_view text) const {
        if (text.empty()) {
            std::cout << "Usage: /inspect TEXT\n";
            return true;
        }
        const HierarchicalTokenTrace trace = tokenizer_.encode(text);
        std::cout << "inspection: atomic_tokens=" << trace.atomic_tokens.size()
                  << " words=" << trace.words.size() << '\n';
        const std::size_t word_limit = std::min<std::size_t>(trace.words.size(), 32U);
        for (std::size_t index = 0U; index < word_limit; ++index) {
            const WordTrace& word = trace.words[index];
            std::cout << "  word[" << index << "] span=" << word.span.begin << ':'
                      << word.span.end << " text=\"" << word.span.text << "\" id=";
            if (word.word == WordVocabulary::unknown_id) {
                std::cout << "<unknown>";
            } else {
                std::cout << word.word;
            }
            std::cout << " parts=" << word.parts.spans.size()
                      << " coverage=" << std::fixed << std::setprecision(3)
                      << word.parts.learned_coverage << " [";
            const std::size_t part_limit = std::min<std::size_t>(word.parts.spans.size(), 16U);
            for (std::size_t part_index = 0U; part_index < part_limit; ++part_index) {
                if (part_index != 0U) {
                    std::cout << ", ";
                }
                const PartSpan& part = word.parts.spans[part_index];
                const std::size_t begin = std::min(part.begin, word.span.text.size());
                const std::size_t end = std::min(part.end, word.span.text.size());
                std::cout << (part.learned ? "learned:" : "atomic:")
                          << word.span.text.substr(begin, end - begin);
            }
            if (word.parts.spans.size() > part_limit) {
                std::cout << ", ...";
            }
            std::cout << "]\n";
        }
        if (trace.words.size() > word_limit) {
            std::cout << "  ... " << trace.words.size() - word_limit
                      << " additional words omitted\n";
        }
        return true;
    }

    bool feedback(const std::string_view arguments) {
        if (consume_cancel_request()) {
            announce_cancelled("feedback");
            return true;
        }
        std::istringstream input{std::string(arguments)};
        float quality = 0.0F;
        float confidence = 1.0F;
        if (!(input >> quality >> confidence)) {
            std::cout << "Usage: /feedback QUALITY CONF TEXT\n";
            return true;
        }
        std::string text;
        std::getline(input, text);
        const std::string_view trimmed_text = trim(text);
        if (trimmed_text.empty() || !std::isfinite(quality) || !std::isfinite(confidence)) {
            std::cout << "Feedback requires finite QUALITY, CONF, and non-empty TEXT.\n";
            return true;
        }
        if (options_.learning_level == 0U) {
            std::cout << "  learning is disabled (learning_level=0); feedback was not applied.\n";
            return true;
        }
        const auto started = std::chrono::steady_clock::now();
        TaskControlMonitor control(cancel_requested_);
        (void)control.start();
        const HierarchicalTokenTrace trace = tokenizer_.encode(trimmed_text);
        tokenizer_.apply_teacher_feedback(trace, quality);
        network_.apply_teacher_feedback(trace, quality, confidence);
        control.stop();
        const bool cancelled = consume_cancel_request();
        ++record_number_;
        if (!append_feedback_event(quality, confidence, trimmed_text)) {
            report_state_write_failure();
        }
        std::cout << theme_.paint("feedback applied", ConsoleColor::green)
                  << " record=" << record_number_ << " quality="
                  << std::fixed << std::setprecision(3) << quality << " confidence="
                  << confidence << " (existing associations only)\n";
        if (cancelled) {
            std::cout << "  " << theme_.paint("[CANCELLED]", ConsoleColor::yellow)
                      << " request arrived after the feedback update; update was saved.\n";
        }
        log_.info("record=" + std::to_string(record_number_) + " feedback quality=" +
                  std::to_string(quality) + " confidence=" + std::to_string(confidence));
        print_operational_diagnostics("feedback", started,
                                     "quality=" + std::to_string(quality) +
                                         " confidence=" + std::to_string(confidence));
        return true;
    }

    std::vector<std::filesystem::path> byte_training_sources() const {
        std::vector<std::filesystem::path> sources;
        const std::filesystem::path source_path = options_.transformer_data_directory;
        std::error_code filesystem_error;
        if (std::filesystem::is_regular_file(source_path, filesystem_error)) {
            sources.push_back(source_path);
        } else if (std::filesystem::is_directory(source_path, filesystem_error)) {
            const std::vector<std::string> custom = custom_training_extensions(
                options_.program_directory / "agentari-training-formats.txt");
            const auto iterator_options =
                std::filesystem::directory_options::skip_permission_denied |
                std::filesystem::directory_options::follow_directory_symlink;
            for (std::filesystem::recursive_directory_iterator iterator(
                     source_path, iterator_options, filesystem_error), end;
                 iterator != end; iterator.increment(filesystem_error)) {
                if (filesystem_error) {
                    filesystem_error.clear();
                    continue;
                }
                const auto& entry = *iterator;
                if (!entry.is_regular_file(filesystem_error)) {
                    filesystem_error.clear();
                    continue;
                }
                if (is_byte_training_source(entry.path(), custom)) {
                    sources.push_back(entry.path());
                }
            }
        }
        std::sort(sources.begin(), sources.end());
        return sources;
    }

    void print_byte_model_status() const {
        const auto& model_config = byte_model_.model_config();
        const auto& trainer_config = byte_model_.trainer_config();
        std::cout << theme_.paint("byte model:", ConsoleColor::cyan)
                  << " updates=" << byte_model_.optimizer_update_count()
                  << " parameters=" << byte_model_.parameter_count()
                  << " model_dim=" << model_config.model_dimension
                  << " layers=" << model_config.layer_count
                  << " heads=" << model_config.attention_head_count
                  << " ff=" << model_config.feed_forward_dimension
                  << " context=" << model_config.maximum_sequence_length
                  << " vocab=" << model_config.vocabulary_size
                  << " batch=" << trainer_config.batch_size
                  << " checkpoint=" << options_.transformer_checkpoint_path << '\n'
                  << "  profile=" << options_.transformer_profile << '\n'
                  << "  requested_parameters=" << options_.transformer_parameter_count
                  << " custom_neuron_ratio=" << options_.custom_neuron_ratio_percent << '%'
                  << " preferred_drive="
                  << (options_.preferred_drive.empty() ? "(automatic)"
                                                        : options_.preferred_drive.string())
                  << " cpu_cap=" << options_.max_cpu_usage_percent << '%'
                  << " temperature_cap=" << options_.max_temperature_celsius << "C\n"
                  << "  sources=" << options_.transformer_data_directory
                  << " bytes_per_file=" << options_.transformer_bytes_per_file
                  << " windows_per_file=" << options_.transformer_windows_per_file
                  << " default_updates=" << options_.transformer_updates << '\n';
    }

    bool train_byte_model(const bool resume,
                          const std::string_view arguments,
                          const bool timed) {
        if (options_.learning_level == 0U) {
            std::cout << "  learning is disabled (learning_level=0); byte training was not started.\n";
            return true;
        }
        std::istringstream input{std::string(arguments)};
        std::size_t maximum_updates = options_.transformer_updates;
        std::size_t maximum_bytes = options_.transformer_bytes_per_file;
        std::size_t maximum_duration_seconds = 0U;
        if (timed) {
            if (!(input >> maximum_duration_seconds) || maximum_duration_seconds == 0U) {
                std::cout << "Usage: /train-timed SECONDS [BYTES_PER_FILE]\n";
                return true;
            }
            maximum_updates = 1000000U;
            if (input >> maximum_bytes && maximum_bytes < 2U) {
                std::cout << "BYTES_PER_FILE must be at least 2.\n";
                return true;
            }
        } else {
            if (input >> maximum_updates && maximum_updates == 0U) {
                std::cout << "Usage: /train [UPDATES] [BYTES_PER_FILE]\n";
                return true;
            }
            if (input >> maximum_bytes && maximum_bytes < 2U) {
                std::cout << "BYTES_PER_FILE must be at least 2.\n";
                return true;
            }
        }
        std::string extra;
        if (input >> extra) {
            std::cout << (timed ? "Usage: /train-timed SECONDS [BYTES_PER_FILE]\n"
                                : "Usage: /train [UPDATES] [BYTES_PER_FILE]\n");
            return true;
        }

        const std::vector<std::filesystem::path> sources = byte_training_sources();
        if (sources.empty()) {
            std::cout << theme_.paint("byte training failed:", ConsoleColor::red)
                      << " no .txt/.text/.md files found at "
                      << options_.transformer_data_directory << '\n';
            return true;
        }
        bool loaded_existing_checkpoint = false;
        if (resume || (!byte_checkpoint_loaded_ && byte_model_.optimizer_update_count() == 0U)) {
            std::error_code filesystem_error;
            const bool checkpoint_available = std::filesystem::is_regular_file(
                options_.transformer_checkpoint_path, filesystem_error);
            if (!checkpoint_available && resume) {
                std::cout << theme_.paint("resume unavailable:", ConsoleColor::red)
                          << " no checkpoint at " << options_.transformer_checkpoint_path << '\n';
                return true;
            }
            if (checkpoint_available) {
                try {
                    announce_checkpoint_load();
                    byte_model_.load_checkpoint(options_.transformer_checkpoint_path.string());
                    byte_checkpoint_loaded_ = true;
                    loaded_existing_checkpoint = true;
                } catch (const std::exception& exception) {
                    std::cout << theme_.paint(resume ? "resume failed:" : "checkpoint load failed:",
                                              ConsoleColor::red)
                              << ' ' << exception.what() << '\n';
                    return true;
                }
            }
        }

        agentari::nn::ByteTrainingConfig training;
        training.source_files = sources;
        training.maximum_bytes_per_file = maximum_bytes;
        training.maximum_windows_per_file = options_.transformer_windows_per_file;
        training.maximum_updates = maximum_updates;
        training.epochs = maximum_updates + 1U;
        training.checkpoint_every_updates = timed ? 50U : 10U;
        training.maximum_duration_seconds = maximum_duration_seconds;
        training.checkpoint_path = options_.transformer_checkpoint_path.string();
        agentari::thermal::Governor thermal_governor(
            agentari::thermal::Policy{
                .maximum_temperature_celsius = options_.max_temperature_celsius,
                .hysteresis_celsius = 5U,
                .poll_interval = std::chrono::milliseconds(500),
                .maximum_warm_delay = std::chrono::milliseconds(500),
                .enabled = options_.thermal_control_enabled,
            });
        training.before_optimizer_update =
            [&thermal_governor](std::atomic_bool& stop_requested) {
                thermal_governor.before_operation(stop_requested);
            };

        std::cout << theme_.paint(resume || loaded_existing_checkpoint ? "resuming byte training"
                                         : (timed ? "starting timed byte training"
                                                  : "starting byte training"),
                                  ConsoleColor::green)
                  << " files=" << sources.size()
                  << (timed ? " seconds=" + std::to_string(maximum_duration_seconds)
                            : " updates=" + std::to_string(maximum_updates))
                  << " bytes_per_file=" << maximum_bytes
                  << " (Ctrl-X stops after the current update and saves)\n";
        const auto started = std::chrono::steady_clock::now();
        TaskControlMonitor control(cancel_requested_);
        (void)control.start();
        agentari::nn::ByteTrainingReport report;
        try {
            report = byte_model_.train(training, cancel_requested_);
        } catch (const std::exception& exception) {
            control.stop();
            std::cout << theme_.paint("byte training failed:", ConsoleColor::red)
                      << ' ' << exception.what() << '\n';
            log_.error("record=" + std::to_string(record_number_) +
                       " byte_training_failed=" + exception.what());
            return true;
        }
        control.stop();
        const bool cancelled = consume_cancel_request();
        byte_checkpoint_loaded_ = report.optimizer_updates > 0U || byte_checkpoint_loaded_;
        const auto elapsed = std::chrono::duration<double>(
                                  std::chrono::steady_clock::now() - started)
                                  .count();
        std::cout << theme_.paint(report.timed_out ? "byte training timer finished"
                                                   : (report.stopped || cancelled
                                                          ? "byte training stopped"
                                                          : "byte training finished"),
                                  report.stopped || cancelled ? ConsoleColor::yellow
                                                               : ConsoleColor::green)
                  << " updates=" << report.optimizer_updates
                  << " total_updates=" << byte_model_.optimizer_update_count()
                  << " examples=" << report.example_count
                  << " bytes=" << report.source_bytes
                  << " loss=" << std::fixed << std::setprecision(5) << report.mean_loss
                  << " elapsed_s=" << std::setprecision(3) << elapsed
                  << " thermal=" << thermal_governor.state_name()
                  << " temp=";
        const agentari::thermal::Reading thermal_reading = thermal_governor.reading();
        if (thermal_reading.available()) {
            std::cout << std::fixed << std::setprecision(1)
                      << thermal_reading.maximum_celsius << "C";
        } else {
            std::cout << "unavailable";
        }
        std::cout
                  << " checkpoint=" << options_.transformer_checkpoint_path << '\n';
        log_.info("record=" + std::to_string(record_number_) +
                  " byte_training updates=" + std::to_string(report.optimizer_updates) +
                  " loss=" + std::to_string(report.mean_loss));
        if (report.optimizer_updates > 0U) {
            record_active_model_training(
                options_, byte_model_.optimizer_update_count(),
                byte_model_.lifetime_training_token_count());
        }
        return true;
    }

    void announce_checkpoint_load() {
        constexpr std::string_view message =
            "  loading model weights; optimizer state is skipped for chat...\n";
        if (interactive_) {
            append_output(message);
            render_screen();
        } else {
            std::cout << message << std::flush;
        }
    }

    bool chat_with_byte_model(const std::string_view prompt) {
        if (prompt.empty()) {
            std::cout << "Usage: /chat TEXT\n";
            return true;
        }
        if (!byte_checkpoint_loaded_ && byte_model_.optimizer_update_count() == 0U) {
            std::error_code filesystem_error;
            if (std::filesystem::is_regular_file(options_.transformer_checkpoint_path,
                                                 filesystem_error)) {
                try {
                    announce_checkpoint_load();
                    byte_model_.load_checkpoint(options_.transformer_checkpoint_path.string());
                    byte_checkpoint_loaded_ = true;
                    if (options_.debug) {
                        std::cout << "  loaded byte-model checkpoint at "
                                  << options_.transformer_checkpoint_path << '\n';
                    }
                } catch (const std::exception& exception) {
                    std::cout << theme_.paint("chat load failed:", ConsoleColor::red)
                              << ' ' << exception.what() << '\n';
                    return true;
                }
            }
        }
        if (byte_model_.optimizer_update_count() == 0U) {
            std::cout << theme_.paint("byte model is untrained:", ConsoleColor::yellow)
                      << " run /train first.\n";
            return true;
        }
        try {
            const std::string response = byte_model_.chat(
                chat_prompt_with_history(prompt), 96U, 0.75F, 50U,
                                                           command_count_ + 1U);
            remember_chat_turn(prompt, response);
            if (!append_chat_event(prompt, response)) {
                report_state_write_failure();
            }
            std::cout << theme_.paint("agentari model:", ConsoleColor::magenta)
                      << ' ' << response << '\n';
        } catch (const std::exception& exception) {
            std::cout << theme_.paint("chat failed:", ConsoleColor::red)
                      << ' ' << exception.what() << '\n';
        }
        return true;
    }

    bool chat_with_byte_model_branches(const std::string_view prompt) {
        if (prompt.empty()) {
            std::cout << "Usage: /chat-branches TEXT\n";
            return true;
        }
        if (!byte_checkpoint_loaded_ && byte_model_.optimizer_update_count() == 0U) {
            std::error_code error;
            if (std::filesystem::is_regular_file(options_.transformer_checkpoint_path, error)) {
                try {
                    announce_checkpoint_load();
                    byte_model_.load_checkpoint(options_.transformer_checkpoint_path.string());
                    byte_checkpoint_loaded_ = true;
                } catch (const std::exception& exception) {
                    std::cout << theme_.paint("branch load failed:", ConsoleColor::red)
                              << ' ' << exception.what() << '\n';
                    return true;
                }
            }
        }
        if (byte_model_.optimizer_update_count() == 0U) {
            std::cout << theme_.paint("byte model is untrained:", ConsoleColor::yellow)
                      << " run /train first.\n";
            return true;
        }
        try {
            const auto branches = byte_model_.chat_branches(
                chat_prompt_with_history(prompt), 4U, 96U, 0.8F, 50U,
                command_count_ + 1U);
            for (std::size_t index = 0U; index < branches.size(); ++index) {
                std::cout << theme_.paint(index == 0U ? "best branch:" : "alternate:",
                                          index == 0U ? ConsoleColor::magenta
                                                      : ConsoleColor::cyan)
                          << " [" << index + 1U << "] " << branches[index] << '\n';
            }
        } catch (const std::exception& exception) {
            std::cout << theme_.paint("branch generation failed:", ConsoleColor::red)
                      << ' ' << exception.what() << '\n';
        }
        return true;
    }

    void print_predictions(const HierarchicalTokenTrace& trace,
                           const bool allow_picker) const {
        const std::uint32_t current_character = trace.atomic_tokens.empty()
                                                    ? sequence_begin_id
                                                    : trace.atomic_tokens.back().id;
        print_candidates(theme_, "  next character:",
                         network_.predict_next_character(current_character, 5U),
                         [](const PredictionCandidate& candidate) {
                             return character_label(candidate);
                         });

        const PartSpan* part = last_learned_part(trace);
        if (part != nullptr) {
            print_candidates(theme_, "  next part:", network_.predict_next_part(part->id, 5U),
                             [this](const PredictionCandidate& candidate) {
                                 return part_label(candidate, tokenizer_);
                             });
        } else {
            std::cout << "  next part: <no learned part in trace>\n";
        }

        const WordId word = last_known_word(trace);
        const auto word_candidates = network_.predict_next_word(
            word == WordVocabulary::unknown_id ? sequence_begin_id : word,
            allow_picker ? 64U : 5U);
        if (allow_picker) {
            print_word_candidates(theme_, word_candidates, tokenizer_);
            if (picker_available() && !word_candidates.empty()) {
                const std::optional<std::size_t> selected = pick_word(word_candidates);
                if (selected.has_value()) {
                    const PredictionCandidate& candidate = word_candidates[*selected];
                    std::cout << "  selected word: " << word_label(candidate, tokenizer_)
                              << " (index " << *selected << ")\n";
                } else {
                    std::cout << "  word selection cancelled\n";
                }
            }
        } else {
            print_candidates(theme_, "  next word:", word_candidates,
                             [this](const PredictionCandidate& candidate) {
                                 return word_label(candidate, tokenizer_);
                             });
        }
        if (word == WordVocabulary::unknown_id) {
            std::cout << "  left context: <no known current word>\n";
        } else {
            print_candidates(theme_, "  left context:", network_.predict_left_context(word, 5U),
                             [this](const PredictionCandidate& candidate) {
                                 return word_label(candidate, tokenizer_);
                             });
        }
    }

    bool picker_available() const noexcept {
#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
        return options_.prompt && ::isatty(STDIN_FILENO) != 0 && ::isatty(STDOUT_FILENO) != 0;
#else
        return false;
#endif
    }

    std::optional<std::size_t> pick_word(
        const std::vector<PredictionCandidate>& candidates) const {
#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
        RawTerminal terminal;
        if (!terminal.activate()) {
            return std::nullopt;
        }
        AlternateScreen screen;
        std::size_t selected = 0U;
        for (;;) {
            std::cout << "\033[2J\033[H"
                      << theme_.paint("AgentAri word picker", ConsoleColor::magenta) << " ("
                      << candidates.size() << " candidates)\n"
                      << theme_.paint("  Up/Down: move   Tab: next   Enter: select   Esc/Q: cancel",
                                      ConsoleColor::cyan)
                      << "\n\n";
            for (std::size_t index = 0U; index < candidates.size(); ++index) {
                const PredictionCandidate& candidate = candidates[index];
                std::cout << (index == selected
                                  ? theme_.paint("  > ", ConsoleColor::green)
                                  : "    ")
                          << '[' << std::setw(2) << index << "] "
                          << theme_.paint(word_label(candidate, tokenizer_), ConsoleColor::yellow)
                          << "  count=" << candidate.count << " p=" << std::fixed
                          << std::setprecision(3) << candidate.probability << '\n';
            }
            std::cout << std::flush;

            switch (read_picker_key()) {
            case PickerKey::up:
                selected = selected == 0U ? candidates.size() - 1U : selected - 1U;
                break;
            case PickerKey::down:
            case PickerKey::next:
                selected = (selected + 1U) % candidates.size();
                break;
            case PickerKey::accept:
                return selected;
            case PickerKey::cancel:
                return std::nullopt;
            }
        }
#else
        (void)candidates;
        return std::nullopt;
#endif
    }

    void print_state() const {
        const auto state = network_.state();
        std::uint64_t total_observations = 0U;
        std::uint64_t total_transitions = 0U;
        for (const auto& layer : state.layers) {
            total_observations += layer.observations;
            total_transitions += layer.transition_neurons;
        }
        std::cout << theme_.paint("state:", ConsoleColor::cyan) << " step=" << state.step
                  << " neurons=" << state.total_neuron_count
                  << " tokenizer_neurons=" << state.tokenizer_neuron_count
                  << " layer_neurons=" << state.layer_neuron_count
                  << " objects=" << network_.instantiated_neuron_count()
                  << " layers=" << state.layers.size()
                  << " observations=" << total_observations
                  << " transition_neurons=" << total_transitions
                  << " learned_parts=" << tokenizer_.parts().size()
                  << " vocabulary=" << tokenizer_.words().size() << '\n';
        const auto& mix = network_.neuron_mix_allocation();
        std::cout << "  neuron mix:";
        for (std::size_t index = 0U; index < mix.entry_count; ++index) {
            const auto& entry = mix.entries[index];
            const std::string_view type_name = entry.type_name.empty()
                                                   ? agentari::neuron::neuron_type_name(entry.type)
                                                   : std::string_view(entry.type_name);
            std::cout << ' ' << type_name << '='
                      << entry.neuron_count;
            if (entry.mode == agentari::neuron::NeuronAllocationMode::fixed_count) {
                std::cout << "[fixed]";
            } else {
                std::cout << '(' << entry.fill_percent << "%)";
            }
            if (entry.layer_id != agentari::neuron::neuron_any_layer) {
                std::cout << "@L" << entry.layer_id;
            }
        }
        std::cout << " assigned=" << mix.assigned_neurons
                  << " unassigned=" << mix.unassigned_neurons << '\n';
        const auto metrics = network_.spatial_map().distribution_metrics();
        std::cout << "  spatial: occupied_cells="
                  << network_.spatial_map().occupied_cell_count()
                  << " ideal_spacing=" << metrics.ideal_isometric_spacing
                  << " average_nearest_neighbor="
                  << metrics.average_nearest_neighbor_distance << '\n';
        const std::size_t tokenizer_layer_limit =
            std::min<std::size_t>(state.layers.size(), 4U);
        for (std::size_t tokenizer_layer = 0U;
             tokenizer_layer < tokenizer_layer_limit; ++tokenizer_layer) {
            std::size_t tokenizer_neurons = 0U;
            std::size_t touched_tokenizer_neurons = 0U;
            std::uint64_t tokenizer_neuron_updates = 0U;
            for (const auto& spatial_neuron : network_.spatial_map().neurons()) {
                if (spatial_neuron.layer_id != tokenizer_layer) {
                    continue;
                }
                const auto snapshot = network_.inspect_tokenizer_neuron(spatial_neuron.id);
                if (!snapshot.has_value()) {
                    continue;
                }
                ++tokenizer_neurons;
                tokenizer_neuron_updates += snapshot->scalar_updates;
                touched_tokenizer_neurons += snapshot->scalar_updates > 0U ? 1U : 0U;
            }
            std::cout << "  " << std::setw(11) << std::left << layer_name(tokenizer_layer)
                      << " tokenizer_neurons=" << std::setw(6) << std::right
                      << tokenizer_neurons << " touched=" << std::setw(6)
                      << touched_tokenizer_neurons
                      << " scalar_updates=" << tokenizer_neuron_updates << '\n';
        }
        for (std::size_t index = 0U; index < state.layers.size(); ++index) {
            const auto& layer = state.layers[index];
            std::cout << "  " << std::setw(11) << std::left << layer_name(index)
                      << " neurons=" << std::setw(6) << std::right << layer.neuron_count
                      << " local=" << std::setw(6) << layer.local_input_neurons
                      << " outer=" << std::setw(6) << layer.network_reference_neurons
                      << " cross=" << std::setw(6) << layer.cross_layer_input_neurons
                      << " obs=" << layer.observations
                      << " transitions=" << layer.transition_neurons << '\n';
        }
    }

    void print_context() const {
        const ContextSnapshot context = tokenizer_.context().snapshot();
        std::cout << theme_.paint("context:", ConsoleColor::cyan)
                  << " observed_words=" << context.observed_words
                  << " retained_words=" << context.recent_words.size() << "\n";
        const std::size_t begin = context.recent_words.size() > 16U
                                      ? context.recent_words.size() - 16U
                                      : 0U;
        std::cout << "  recent:";
        for (std::size_t index = begin; index < context.recent_words.size(); ++index) {
            const std::string_view word = tokenizer_.words().text(context.recent_words[index]);
            std::cout << ' ' << (word.empty() ? "<unknown>" : word);
        }
        std::cout << '\n';
    }
};

}  // namespace

int main(int argc, char* argv[]) {
    ConsoleOptions options;
    options.program_directory = infer_program_directory(argc > 0 ? argv[0] : nullptr);
    options.data_directory = options.program_directory / "data";
    options.config_path = options.program_directory / "agentari.conf";
    options.persistence_config_path = options.data_directory / "persistence.cfg";

    // Locate the configuration file and any early program-directory override
    // before loading settings. The second pass below gives CLI values the
    // expected final precedence over the file.
    for (int index = 1; index < argc; ++index) {
        const std::string_view argument(argv[index]);
        if (argument == "--config" || argument == "--program-directory" ||
            argument == "--data-directory" || argument == "--persistence-config") {
            if (index + 1 >= argc) {
                std::cerr << "Missing value for " << argument << '\n';
                return 2;
            }
            const std::string_view value(argv[++index]);
            if (value.empty()) {
                std::cerr << argument << " requires a path\n";
                return 2;
            }
            if (argument == "--config") {
                options.config_path = resolve_path(value, std::filesystem::current_path());
                options.config_path_explicit = true;
            } else if (argument == "--program-directory") {
                options.program_directory = resolve_path(value, std::filesystem::current_path());
                options.program_directory_explicit = true;
            } else if (argument == "--data-directory") {
                options.data_directory = resolve_path(value, std::filesystem::current_path());
                options.data_directory_explicit = true;
                options.persistence_config_path = options.data_directory / "persistence.cfg";
                options.persistence_config_explicit = true;
            } else {
                options.persistence_config_path =
                    resolve_path(value, std::filesystem::current_path());
                options.persistence_config_explicit = true;
            }
        }
    }
    if (!options.config_path_explicit) {
        options.config_path = options.program_directory / "agentari.conf";
    }
    if (!options.persistence_config_explicit) {
        options.persistence_config_path = options.data_directory / "persistence.cfg";
    }
    std::string config_error;
    if (!load_config_file(options, config_error)) {
        std::cerr << "Could not load AgentAri config: " << config_error << '\n';
        return 2;
    }
    if (!options.persistence_config_explicit) {
        options.persistence_config_path = options.data_directory / "persistence.cfg";
    }
    if (!load_persistence_config(options, config_error)) {
        std::cerr << "Could not load AgentAri persistence config: " << config_error << '\n';
        return 2;
    }

    auto require_value = [&](const int& index, const std::string_view argument,
                             std::string_view& value) -> bool {
        if (index + 1 >= argc) {
            std::cerr << "Missing value for " << argument << '\n';
            return false;
        }
        value = std::string_view(argv[index + 1]);
        if (value.empty()) {
            std::cerr << argument << " requires a non-empty value\n";
            return false;
        }
        return true;
    };

    for (int index = 1; index < argc; ++index) {
        const std::string_view argument(argv[index]);
        if (argument == "--help") {
            print_usage(argv[0]);
            return 0;
        }
        if (argument == "--list-neuron-types") {
            print_functional_neuron_catalog();
            return 0;
        }
        if (argument == "--no-prompt") {
            options.prompt = false;
            continue;
        }
        if (argument == "--no-gui") {
            options.prompt = false;
            continue;
        }
        if (argument == "--no-color") {
            options.color = false;
            continue;
        }
        if (argument == "--color") {
            options.color = true;
            continue;
        }
        if (argument == "--resume-state") {
            options.resume_state = true;
            options.persistence = true;
            continue;
        }
        if (argument == "--persistence") {
            options.persistence = true;
            continue;
        }
        if (argument == "--no-persistence") {
            options.persistence = false;
            options.resume_state = false;
            continue;
        }
        if (argument == "--isolation") {
            options.isolation = true;
            continue;
        }
        if (argument == "--no-isolation") {
            options.isolation = false;
            continue;
        }
        if (argument == "--memory-neurons" || argument == "--enable-memory-neurons" ||
            argument == "--memory-database") {
            options.memory_neurons = true;
            continue;
        }
        if (argument == "--no-memory-neurons" || argument == "--no-memory-database") {
            options.memory_neurons = false;
            continue;
        }
        if (argument == "--verbose-thinking") {
            options.verbose_thinking = true;
            continue;
        }
        if (argument == "--no-verbose-thinking") {
            options.verbose_thinking = false;
            continue;
        }
        if (argument == "--debug") {
            options.debug = true;
            continue;
        }
        if (argument == "--no-debug") {
            options.debug = false;
            continue;
        }
        if (argument == "--thermal-limit") {
            options.thermal_control_enabled = true;
            continue;
        }
        if (argument == "--no-thermal-limit") {
            options.thermal_control_enabled = false;
            continue;
        }
        if (argument == "--dump-output") {
            options.dump_output = true;
            continue;
        }
        if (argument == "--no-dump-output") {
            options.dump_output = false;
            continue;
        }
        const bool takes_value =
            argument == "--config" || argument == "--program-directory" ||
            argument == "--data-directory" || argument == "--workspace" ||
            argument == "--persistence-config" ||
            argument == "--chat" || argument == "--chat-name" ||
            argument == "--transformer-data-directory" ||
            argument == "--transformer-checkpoint" ||
            argument == "--transformer-profile" ||
            argument == "--parameter-count" || argument == "--context-window" ||
            argument == "--attention-heads" || argument == "--layers" ||
            argument == "--model-width" || argument == "--feed-forward-dimension" ||
            argument == "--custom-neuron-ratio" || argument == "--preferred-drive" ||
            argument == "--transformer-updates" ||
            argument == "--transformer-bytes-per-file" ||
            argument == "--transformer-windows-per-file" ||
            argument == "--output-file" || argument == "--neurons" ||
            argument == "--total-neurons" || argument == "--tokenizer-neurons" ||
            argument == "--tokenizer-neuron-count" || argument == "--workers" ||
            argument == "--openblas-workers" ||
            argument == "--max-cpu-usage" || argument == "--max-gpu-usage" ||
            argument == "--max-temperature" ||
            argument == "--log" ||
            argument == "--state" || argument == "--reasoning-level" ||
            argument == "--learning-level" ||
            argument == "--memory-compression-level" ||
            argument == "--logging-level" || argument == "--color-scheme";
        if (!takes_value) {
            if (argument == "--config" || argument == "--program-directory" ||
                argument == "--data-directory" || argument == "--persistence-config") {
                // These were consumed by the preliminary pass. This branch is
                // unreachable because both arguments take values, but keeping
                // it explicit makes future additions less error-prone.
                continue;
            }
            std::cerr << "Unknown option: " << argument << '\n';
            print_usage(argv[0]);
            return 2;
        }

        std::string_view value;
        if (!require_value(index, argument, value)) {
            return 2;
        }
        ++index;

        std::string config_key;
        if (argument == "--config") {
            options.config_path = resolve_path(value, std::filesystem::current_path());
            options.config_path_explicit = true;
            continue;
        }
        if (argument == "--program-directory") {
            options.program_directory = resolve_path(value, std::filesystem::current_path());
            options.program_directory_explicit = true;
            continue;
        }
        if (argument == "--persistence-config") {
            options.persistence_config_path = resolve_path(value, std::filesystem::current_path());
            options.persistence_config_explicit = true;
            continue;
        }
        if (argument == "--data-directory") {
            options.data_directory = resolve_path(value, std::filesystem::current_path());
            options.data_directory_explicit = true;
            continue;
        }
        if (argument == "--workspace") {
            options.workspace = std::string(value);
            options.workspace_explicit = true;
            continue;
        }
        if (argument == "--chat" || argument == "--chat-name") {
            options.chat_name = std::string(value);
            options.chat_name_explicit = true;
            continue;
        }
        if (argument == "--transformer-data-directory") {
            config_key = "transformer_data_directory";
        } else if (argument == "--transformer-checkpoint") {
            config_key = "transformer_checkpoint";
        } else if (argument == "--transformer-profile") {
            config_key = "transformer_profile";
        } else if (argument == "--parameter-count") {
            config_key = "parameter_count";
        } else if (argument == "--context-window") {
            config_key = "context_window";
        } else if (argument == "--attention-heads") {
            config_key = "attention_heads";
        } else if (argument == "--layers") {
            config_key = "layers";
        } else if (argument == "--model-width") {
            config_key = "model_width";
        } else if (argument == "--feed-forward-dimension") {
            config_key = "feed_forward_dimension";
        } else if (argument == "--custom-neuron-ratio") {
            config_key = "custom_neuron_ratio_percent";
        } else if (argument == "--preferred-drive") {
            config_key = "preferred_drive";
        } else if (argument == "--transformer-updates") {
            config_key = "transformer_updates";
        } else if (argument == "--transformer-bytes-per-file") {
            config_key = "transformer_bytes_per_file";
        } else if (argument == "--transformer-windows-per-file") {
            config_key = "transformer_windows_per_file";
        }

        if (config_key.empty() && (argument == "--neurons" || argument == "--total-neurons")) {
            config_key = "total_neurons";
        } else if (config_key.empty() && (argument == "--tokenizer-neurons" ||
                   argument == "--tokenizer-neuron-count")) {
            config_key = "tokenizer_neurons";
        } else if (config_key.empty() && argument == "--max-cpu-usage") {
            config_key = "max_cpu_usage";
        } else if (config_key.empty() && argument == "--max-gpu-usage") {
            config_key = "max_gpu_usage";
        } else if (config_key.empty() && argument == "--max-temperature") {
            config_key = "max_temperature";
        } else if (config_key.empty() && argument == "--log") {
            config_key = "log_path";
        } else if (config_key.empty() && argument == "--state") {
            config_key = "state_path";
        } else if (config_key.empty() && argument == "--output-file") {
            config_key = "output_file";
        } else if (config_key.empty() && argument == "--reasoning-level") {
            config_key = "reasoning_level";
        } else if (config_key.empty() && argument == "--learning-level") {
            config_key = "learning_level";
        } else if (config_key.empty() && argument == "--memory-compression-level") {
            config_key = "memory_compression_level";
        } else if (config_key.empty() && argument == "--logging-level") {
            config_key = "logging_level";
        } else if (config_key.empty() && argument == "--color-scheme") {
            config_key = "color_scheme";
        } else if (config_key.empty() && argument == "--workers") {
            config_key = "workers";
        } else if (config_key.empty() && argument == "--openblas-workers") {
            config_key = "openblas_workers";
        } else if (config_key.empty()) {
            std::cerr << "Unknown option: " << argument << '\n';
            return 2;
        }

        std::string option_error;
        if (!apply_config_setting(options, config_key, value,
                                  std::filesystem::current_path(), option_error)) {
            std::cerr << "Invalid value for " << argument << ": " << option_error << '\n';
            return 2;
        }
    }

    finalize_options(options);
    mark_active_model_used(options);

    if (!options.resume_state) {
        std::string state_error;
        if (!remove_exact_state_file(options.state_path, state_error)) {
            std::cerr << "Could not clear prior state: " << state_error << '\n';
            return 2;
        }
    }
    agentari::parallel::set_max_cpu_usage_percent(options.max_cpu_usage_percent);
    agentari::parallel::set_default_worker_count(options.workers);
    agentari::nn::set_cpu_blas_thread_count(options.openblas_workers);
    console_save_requested = 0;
    console_exit_requested = 0;
    ConsoleSignalGuard signal_guard;
    try {
        return ConsoleSession(options).run();
    } catch (const std::exception& exception) {
        std::cerr << "AgentAri console failed: " << exception.what() << '\n';
        return 1;
    }
}
