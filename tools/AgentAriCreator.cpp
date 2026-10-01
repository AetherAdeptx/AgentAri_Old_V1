#include "agentari/PersistenceConfig.hpp"
#include "agentari/ModelMetadata.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#if defined(_WIN32)
#include <io.h>
#else
#include <termios.h>
#include <unistd.h>
#endif

namespace {

struct Profile final {
    std::string_view name;
    std::size_t context;
    std::uint64_t parameters;
    std::size_t layers;
    std::size_t heads;
    std::size_t width;
    std::size_t feed_forward;
};

constexpr std::array<Profile, 10U> profiles{{
    {"legacy", 128U, 0U, 2U, 4U, 64U, 256U},
    {"context-512", 512U, 0U, 4U, 4U, 128U, 512U},
    {"long-context", 1024U, 0U, 2U, 4U, 128U, 384U},
    {"ambitious", 2048U, 0U, 6U, 8U, 256U, 1024U},
    {"dense-500m-12k", 12U * 1024U, 500'000'000U, 25U, 24U, 1536U, 3072U},
    {"dense-500m-16k", 16U * 1024U, 500'000'000U, 25U, 24U, 1536U, 3072U},
    {"dense-700m-12k", 12U * 1024U, 700'000'000U, 26U, 28U, 1792U, 3584U},
    {"dense-700m-24k", 24U * 1024U, 700'000'000U, 26U, 28U, 1792U, 3584U},
    {"dense-750m-16k", 16U * 1024U, 750'000'000U, 27U, 28U, 1792U, 3648U},
    {"dense-1b-24k", 24U * 1024U, 1'000'000'000U, 28U, 32U, 2048U, 4096U},
}};

struct CreatorState final {
    std::filesystem::path root;
    agentari::config::Values persistence;
};

class CreatorStyle final {
public:
    bool enabled{true};
    bool interactive{false};

    [[nodiscard]] std::string paint(const std::string_view value,
                                     const std::string_view code) const {
        if (!enabled) {
            return std::string(value);
        }
        return "\033[" + std::string(code) + "m" + std::string(value) + "\033[0m";
    }

    void clear() const {
        if (interactive && enabled) {
            std::cout << "\033[2J\033[H";
        }
    }
};

CreatorStyle style;

bool stdout_is_terminal() noexcept {
#if defined(_WIN32)
    return _isatty(_fileno(stdout)) != 0;
#else
    return ::isatty(STDOUT_FILENO) != 0;
#endif
}

bool stdin_is_terminal() noexcept {
#if defined(_WIN32)
    return _isatty(_fileno(stdin)) != 0;
#else
    return ::isatty(STDIN_FILENO) != 0;
#endif
}

std::string trim_copy(std::string_view value) {
    while (!value.empty() && (value.front() == ' ' || value.front() == '\t')) {
        value.remove_prefix(1U);
    }
    while (!value.empty() &&
           (value.back() == ' ' || value.back() == '\t' || value.back() == '\r')) {
        value.remove_suffix(1U);
    }
    return std::string(value);
}

bool parse_size(std::string_view value, std::size_t& result) {
    try {
        const std::string text = trim_copy(value);
        if (text.empty() || !std::all_of(text.begin(), text.end(), [](const char character) {
                return std::isdigit(static_cast<unsigned char>(character)) != 0;
            })) {
            return false;
        }
        std::size_t consumed = 0U;
        const unsigned long long parsed = std::stoull(text, &consumed);
        if (consumed != text.size() ||
            parsed > static_cast<unsigned long long>(std::numeric_limits<std::size_t>::max())) {
            return false;
        }
        result = static_cast<std::size_t>(parsed);
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_real(std::string_view value, double& result) {
    try {
        const std::string text = trim_copy(value);
        if (text.empty()) {
            return false;
        }
        std::size_t consumed = 0U;
        result = std::stod(text, &consumed);
        return consumed == text.size() && std::isfinite(result);
    } catch (...) {
        return false;
    }
}

enum class PromptResult {
    submitted,
    back,
    escape,
    end_of_input,
};

PromptResult read_prompt_line(std::string& result) {
    result.clear();

#if !defined(_WIN32)
    if (style.interactive) {
        termios original{};
        if (tcgetattr(STDIN_FILENO, &original) == 0) {
            termios raw = original;
            raw.c_lflag &= static_cast<tcflag_t>(~(ICANON | ECHO));
            raw.c_cc[VMIN] = 1;
            raw.c_cc[VTIME] = 0;
            if (tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0) {
                while (true) {
                    char character = '\0';
                    const ssize_t count = ::read(STDIN_FILENO, &character, 1U);
                    if (count <= 0) {
                        tcsetattr(STDIN_FILENO, TCSANOW, &original);
                        std::cout << '\n' << std::flush;
                        return PromptResult::end_of_input;
                    }
                    const unsigned char byte = static_cast<unsigned char>(character);
                    if (byte == 0x1BU) {
                        tcsetattr(STDIN_FILENO, TCSANOW, &original);
                        std::cout << "\n" << std::flush;
                        return PromptResult::escape;
                    }
                    if (byte == '\n' || byte == '\r') {
                        tcsetattr(STDIN_FILENO, TCSANOW, &original);
                        std::cout << '\n' << std::flush;
                        break;
                    }
                    if (byte == 0x04U) {  // Ctrl-D
                        tcsetattr(STDIN_FILENO, TCSANOW, &original);
                        std::cout << '\n' << std::flush;
                        return PromptResult::end_of_input;
                    }
                    if (byte == 0x08U || byte == 0x7FU) {
                        if (!result.empty()) {
                            result.pop_back();
                            std::cout << "\b \b" << std::flush;
                        }
                        continue;
                    }
                    if (byte >= 0x20U || byte == '\t') {
                        result.push_back(character);
                        std::cout.put(character).flush();
                    }
                }
                result = trim_copy(result);
                if (result == "b" || result == "B") {
                    return PromptResult::back;
                }
                return PromptResult::submitted;
            }
        }
    }
#endif

    if (!std::getline(std::cin, result)) {
        return PromptResult::end_of_input;
    }
    if (!result.empty() && static_cast<unsigned char>(result.front()) == 0x1BU) {
        return PromptResult::escape;
    }
    result = trim_copy(result);
    if (result == "b" || result == "B") {
        return PromptResult::back;
    }
    return PromptResult::submitted;
}

PromptResult prompt_default(const std::string_view label,
                            const std::string& default_value,
                            std::string& result) {
    std::cout << style.paint("  ", "93;1") << label << " [" << default_value << "]> "
              << std::flush;
    const PromptResult prompt_result = read_prompt_line(result);
    if (prompt_result != PromptResult::submitted) {
        return prompt_result;
    }
    result = trim_copy(result);
    if (result.empty()) {
        result = default_value;
    }
    return PromptResult::submitted;
}

std::string sanitize(std::string value) {
    std::string result;
    result.reserve(std::min<std::size_t>(value.size(), 64U));
    for (const char character : value) {
        const auto byte = static_cast<unsigned char>(character);
        if ((byte >= static_cast<unsigned char>('a') &&
             byte <= static_cast<unsigned char>('z')) ||
            (byte >= static_cast<unsigned char>('A') &&
             byte <= static_cast<unsigned char>('Z')) ||
            (byte >= static_cast<unsigned char>('0') &&
             byte <= static_cast<unsigned char>('9')) ||
            character == '_' || character == '-') {
            result.push_back(character);
        } else {
            result.push_back('_');
        }
        if (result.size() == 64U) {
            break;
        }
    }
    return result.empty() ? "model" : result;
}

std::string default_model_name() {
    return sanitize("model-" + agentari::model::utc_timestamp());
}

const Profile* find_profile(const std::string_view name) {
    const auto found = std::find_if(profiles.begin(), profiles.end(),
                                    [name](const Profile& profile) {
                                        return profile.name == name;
                                    });
    return found == profiles.end() ? nullptr : &*found;
}

const Profile* profile_for_context(const std::size_t context) {
    const auto found = std::find_if(profiles.begin(), profiles.end(),
                                    [context](const Profile& profile) {
                                        return profile.context == context;
                                    });
    return found == profiles.end() ? nullptr : &*found;
}

std::filesystem::path absolute_path(const std::filesystem::path& path) {
    std::error_code filesystem_error;
    const std::filesystem::path absolute = std::filesystem::absolute(path, filesystem_error);
    return filesystem_error ? path : absolute;
}

std::filesystem::path default_data_root(const char* program) {
    std::error_code filesystem_error;
    std::filesystem::path executable = std::filesystem::absolute(
        std::filesystem::path(program == nullptr ? "agentari-creator" : program),
        filesystem_error);
    if (filesystem_error) {
        return absolute_path("data");
    }
    const std::filesystem::path parent = executable.parent_path();
    if (parent.filename().string().starts_with("build") && !parent.parent_path().empty()) {
        return parent.parent_path() / "data";
    }
    return parent / "data";
}

std::string format_bytes(const std::uintmax_t bytes) {
    constexpr std::array<std::string_view, 4U> units{"B", "KiB", "MiB", "GiB"};
    double value = static_cast<double>(bytes);
    std::size_t unit = 0U;
    while (value >= 1024.0 && unit + 1U < units.size()) {
        value /= 1024.0;
        ++unit;
    }
    std::ostringstream output;
    output << std::fixed << std::setprecision(unit == 0U ? 0 : 1) << value << ' '
           << units[unit];
    return output.str();
}

struct MemoryEstimateSettings final {
    std::uint64_t parameters{750'000'000U};
    std::size_t context{16U * 1024U};
    std::size_t layers{27U};
    std::size_t heads{28U};
    std::size_t width{1792U};
};

std::uintmax_t saturated_multiply(const std::uintmax_t left,
                                  const std::uintmax_t right) noexcept {
    if (left != 0U && right > std::numeric_limits<std::uintmax_t>::max() / left) {
        return std::numeric_limits<std::uintmax_t>::max();
    }
    return left * right;
}

std::uintmax_t saturated_add(const std::uintmax_t left,
                             const std::uintmax_t right) noexcept {
    if (right > std::numeric_limits<std::uintmax_t>::max() - left) {
        return std::numeric_limits<std::uintmax_t>::max();
    }
    return left + right;
}

MemoryEstimateSettings memory_settings(const CreatorState& state) {
    MemoryEstimateSettings settings;
    const auto selected_profile = state.persistence.find("transformer_profile");
    if (selected_profile != state.persistence.end()) {
        if (const Profile* profile = find_profile(selected_profile->second);
            profile != nullptr) {
            settings.parameters = profile->parameters;
            settings.context = profile->context;
            settings.layers = profile->layers;
            settings.heads = profile->heads;
            settings.width = profile->width;
        }
    }
    const auto apply_size = [&state](const std::string_view key, std::size_t& destination) {
        const auto found = state.persistence.find(std::string(key));
        std::size_t parsed = 0U;
        if (found != state.persistence.end() && parse_size(found->second, parsed) &&
            parsed != 0U) {
            destination = parsed;
        }
    };
    const auto apply_parameter_count = [&state, &settings](const std::string_view key) {
        const auto found = state.persistence.find(std::string(key));
        std::size_t parsed = 0U;
        if (found != state.persistence.end() && parse_size(found->second, parsed)) {
            settings.parameters = static_cast<std::uint64_t>(parsed);
        }
    };
    apply_parameter_count("parameter_count");
    apply_parameter_count("model_parameter_count");
    apply_size("context_window", settings.context);
    apply_size("layers", settings.layers);
    apply_size("attention_heads", settings.heads);
    apply_size("model_width", settings.width);
    return settings;
}

std::string memory_estimate_line(const MemoryEstimateSettings& settings) {
    if (settings.parameters == 0U) {
        return "| estimate: model parameter count not set; enter thousands (saved value = input x 1000)";
    }
    const std::uintmax_t parameters = static_cast<std::uintmax_t>(settings.parameters);
    const std::uintmax_t weights = saturated_multiply(parameters, sizeof(float));
    // FP32 weights + gradients + two FP32 Adam moments. This is a conservative
    // unstreamed-training estimate; streamed optimizer state can be lower.
    const std::uintmax_t training_core = saturated_multiply(parameters, 16U);
    const std::size_t head_width = settings.heads == 0U
                                       ? settings.width
                                       : std::max<std::size_t>(1U, settings.width / settings.heads);
    const std::uintmax_t kv_cache = saturated_multiply(
        saturated_multiply(saturated_multiply(settings.context, head_width), 2U),
        sizeof(float));
    const std::uintmax_t activation = saturated_multiply(
        saturated_multiply(saturated_multiply(settings.context, settings.width),
                           std::min<std::size_t>(settings.layers, 4U)),
        sizeof(float));
    const std::uintmax_t estimated_training =
        saturated_add(saturated_add(training_core, kv_cache), activation);
    std::ostringstream output;
    output << "| estimate: train~" << format_bytes(estimated_training)
           << "  weights~" << format_bytes(weights)
           << "  context=" << settings.context << "  layers=" << settings.layers
           << "  width=" << settings.width;
    return output.str();
}

void update_memory_line(const MemoryEstimateSettings& settings) {
    if (!style.interactive || !style.enabled) {
        return;
    }
    // The memory line is the seventh row of the stable header. Save and restore
    // the prompt cursor so only one row changes; the terminal does not flash.
    std::cout << "\033[s\033[7;1H\033[2K"
              << style.paint(memory_estimate_line(settings), "96;1")
              << "\033[u" << std::flush;
}

bool ensure_layout(const std::filesystem::path& root, std::string& error) {
    std::error_code filesystem_error;
    for (const std::string_view name : {"models", "training", "backups", "logs",
                                        "corpus", "workspaces"}) {
        std::filesystem::create_directories(root / name, filesystem_error);
        if (filesystem_error) {
            error = "could not create " + (root / name).string() + ": " +
                    filesystem_error.message();
            return false;
        }
    }
    return true;
}

std::filesystem::path persistence_path(const CreatorState& state) {
    return state.root / "persistence.cfg";
}

bool save_state(CreatorState& state, std::string& error) {
    state.persistence["data_directory"] = state.root.string();
    return agentari::config::write(persistence_path(state), state.persistence, error);
}

bool load_state(CreatorState& state, std::string& error) {
    state.persistence.clear();
    if (!agentari::config::load(persistence_path(state), state.persistence, error)) {
        return false;
    }
    state.persistence["data_directory"] = state.root.string();
    return true;
}

void print_banner(const CreatorState& state) {
    std::cout << style.paint("+------------------------------------------------------------+\n", "96;1")
              << style.paint("| ", "96;1")
              << style.paint("AGENTARI CREATOR", "95;1")
              << style.paint("  o + * O #  MODEL LAB", "93;1")
              << style.paint("                         |\n", "96;1")
              << style.paint("+------------------------------------------------------------+\n", "96;1")
              << style.paint("| root: ", "96;1") << state.root << '\n'
              << style.paint("| config: ", "96;1") << persistence_path(state) << '\n'
              << style.paint("| hotkeys: ", "96;1")
              << style.paint("h", "92;1") << " help  "
              << style.paint("m", "95;1") << " models  "
              << style.paint("n", "93;1") << " new  "
              << style.paint("b", "94;1") << " backup  "
              << style.paint("s", "92;1") << " save  "
              << style.paint("q", "91;1") << " quit"
              << style.paint("                 |\n", "96;1")
              << style.paint(memory_estimate_line(memory_settings(state)), "96;1") << '\n'
              << style.paint("+------------------------------------------------------------+\n", "96;1");
}

void print_help() {
    std::cout << style.paint("AgentAri Creator command deck\n", "95;1")
              << style.paint("  root PATH", "96") << "                         Set root and create its layout\n"
              << style.paint("  discover PATH", "96") << "                     Find roots and common model files\n"
              << style.paint("  dirs", "96") << "                              Show managed directories\n"
              << style.paint("  profiles", "96") << "                          Show supported model shapes\n"
              << style.paint("  model list", "96") << "                        List model manifests/checkpoints\n"
              << style.paint("  model new NAME PROFILE", "96") << "             Create a manifest\n"
              << "       options: --context N --parameters N(raw) --heads N --layers N\n"
              << "                --width N --feed-forward N --custom-neuron-ratio PCT\n"
              << "                --preferred-drive PATH --cpu-cap PCT --temp-cap C\n"
              << "                --gpu-cap PCT --total-neurons N --tokenizer-neurons N\n"
              << "       With no NAME, `new` opens a guided editor with every setting.\n"
              << "       Guided parameter counts are entered in thousands and saved as input x 1000.\n"
              << style.paint("  model use NAME", "96") << "                    Load a model into persistence.cfg\n"
              << style.paint("  model backup NAME [DEST]", "96") << "          Copy model files only\n"
              << style.paint("  model delete NAME", "91;1") << "                Delete after typed confirmation\n"
              << style.paint("  context N", "96") << "                         Select a context profile\n"
              << style.paint("  set KEY VALUE", "96") << "                     Set a runtime switch\n"
              << style.paint("  show", "96") << "                              Show saved switches\n"
              << style.paint("  save", "96") << "                              Write persistence.cfg\n"
              << style.paint("  help", "96") << "                              Show this help\n"
              << style.paint("  quit", "96") << "                              Exit\n\n"
              << "Shortcuts: h/? help, m models, p profiles, n/new create, b NAME backup, u use, "
              << "x delete, d dirs, s save, q quit.\n"
              << "In the guided editor, b backs up one field and Esc returns to this menu.\n"
              << "CLI switches override persistence.cfg. New models are manifests; weights\n"
              << "are created by the trainer when a checkpoint is first written.\n";
}

void print_profiles() {
    std::cout << style.paint("Built-in model profiles:\n", "95;1");
    for (const Profile& profile : profiles) {
        std::cout << "  " << style.paint(profile.name, "93;1")
                  << " context=" << style.paint(std::to_string(profile.context), "96");
        if (profile.parameters != 0U) {
            std::cout << " parameters~=" << profile.parameters;
        }
        std::cout << " layers=" << profile.layers << " heads=" << profile.heads
                  << " width=" << profile.width << " ff=" << profile.feed_forward << '\n';
    }
}

void print_dirs(const CreatorState& state) {
    std::cout << style.paint("Storage map\n", "95;1")
              << style.paint("  root      ", "96") << state.root << '\n'
              << style.paint("  models    ", "93") << state.root / "models" << '\n'
              << style.paint("  training  ", "93") << state.root / "training" << '\n'
              << style.paint("  backups   ", "93") << state.root / "backups" << '\n'
              << style.paint("  logs      ", "93") << state.root / "logs" << '\n'
              << style.paint("  corpus    ", "93") << state.root / "corpus" << '\n'
              << style.paint("  workspaces", "93") << state.root / "workspaces" << '\n'
              << style.paint("  config    ", "96") << persistence_path(state) << '\n';
}

void print_saved(const CreatorState& state) {
    std::cout << style.paint("Saved switches in ", "95;1") << persistence_path(state) << ":\n";
    for (const auto& [key, value] : state.persistence) {
        std::cout << "  " << style.paint(key, "96") << '=' << style.paint(value, "93") << '\n';
    }
}

bool is_model_file(const std::filesystem::path& path) {
    const std::string extension = path.extension().string();
    return extension == ".checkpoint" || extension == ".model" || extension == ".weights" ||
           extension == ".cfg" || extension == ".manifest" || extension == ".json";
}

bool is_non_model_directory(const std::filesystem::path& path) {
    const std::string name = path.filename().string();
    return name == "optimizer-state" || name == "logs" || name == "corpus" ||
           name == "training" || name == "TrainingData" || name == "workspaces";
}

bool is_same_or_descendant(const std::filesystem::path& child,
                           const std::filesystem::path& parent) {
    std::error_code filesystem_error;
    const std::filesystem::path relative =
        std::filesystem::relative(absolute_path(child), absolute_path(parent), filesystem_error);
    if (filesystem_error) {
        return false;
    }
    for (const auto& component : relative) {
        if (component == "..") {
            return false;
        }
    }
    return true;
}

bool copy_model_files(const std::filesystem::path& source,
                      const std::filesystem::path& destination,
                      std::string& error) {
    std::error_code filesystem_error;
    if (std::filesystem::is_regular_file(source, filesystem_error)) {
        std::filesystem::create_directories(destination, filesystem_error);
        if (filesystem_error) {
            error = filesystem_error.message();
            return false;
        }
        const std::filesystem::path target = destination / source.filename();
        if (absolute_path(target) == absolute_path(source)) {
            error = "source and destination are the same file";
            return false;
        }
        std::filesystem::copy_file(source, target,
                                   std::filesystem::copy_options::overwrite_existing,
                                   filesystem_error);
        if (filesystem_error) {
            error = "could not copy " + source.string() + ": " + filesystem_error.message();
            return false;
        }
        std::cout << "  copied " << source << " -> " << target << '\n';
        return true;
    }
    if (!std::filesystem::is_directory(source, filesystem_error) || filesystem_error) {
        error = "model source is not a file or directory";
        return false;
    }
    if (is_same_or_descendant(destination, source)) {
        error = "destination must not be the source directory or one of its children";
        return false;
    }
    std::filesystem::create_directories(destination, filesystem_error);
    if (filesystem_error) {
        error = filesystem_error.message();
        return false;
    }
    for (std::filesystem::recursive_directory_iterator iterator(source), end;
         iterator != end; iterator.increment(filesystem_error)) {
        if (filesystem_error) {
            error = "could not scan model source: " + filesystem_error.message();
            return false;
        }
        if (iterator->is_directory(filesystem_error)) {
            if (is_non_model_directory(iterator->path())) {
                iterator.disable_recursion_pending();
            }
            filesystem_error.clear();
            continue;
        }
        if (!iterator->is_regular_file(filesystem_error) || filesystem_error) {
            filesystem_error.clear();
            continue;
        }
        if (!is_model_file(iterator->path())) {
            continue;
        }
        const std::filesystem::path relative = std::filesystem::relative(iterator->path(), source,
                                                                          filesystem_error);
        if (filesystem_error) {
            error = filesystem_error.message();
            return false;
        }
        const std::filesystem::path target = destination / relative;
        std::filesystem::create_directories(target.parent_path(), filesystem_error);
        std::filesystem::copy_file(iterator->path(), target,
                                   std::filesystem::copy_options::overwrite_existing,
                                   filesystem_error);
        if (filesystem_error) {
            error = "could not copy " + iterator->path().string() + ": " +
                    filesystem_error.message();
            return false;
        }
        std::cout << "  copied " << iterator->path() << '\n';
    }
    return true;
}

void list_models(const CreatorState& state) {
    const std::filesystem::path model_root = state.root / "models";
    std::error_code filesystem_error;
    if (!std::filesystem::is_directory(model_root, filesystem_error)) {
        std::cout << style.paint("No model directory yet.\n", "93");
        return;
    }
    bool found = false;
    for (std::filesystem::recursive_directory_iterator iterator(model_root), end;
         iterator != end; iterator.increment(filesystem_error)) {
        if (filesystem_error) {
            break;
        }
        if (!iterator->is_regular_file(filesystem_error) || filesystem_error) {
            filesystem_error.clear();
            continue;
        }
        if (!is_model_file(iterator->path())) {
            continue;
        }
        found = true;
        agentari::config::Values values;
        std::string metadata_error;
        if (iterator->path().filename() == "model.cfg" &&
            agentari::config::load(iterator->path(), values, metadata_error) &&
            !values.empty()) {
            const auto checkpoint = values.find("checkpoint");
            std::cout << "  " << style.paint(
                agentari::model::value_or(values, "model_name",
                                          iterator->path().parent_path().filename().string()),
                "93;1")
                      << " | profile=" << agentari::model::value_or(values, "transformer_profile", "unknown")
                      << " | parameters=" << agentari::model::value_or(values, "parameter_count", "0")
                      << " | context=" << agentari::model::value_or(values, "context_window", "0")
                      << " | passes=" << agentari::model::value_or(values, "training_passes", "0")
                      << " | updates=" << agentari::model::value_or(values, "optimizer_updates", "0")
                      << " | created=" << agentari::model::value_or(values, "created_at", "unknown")
                      << " | last_used=" << agentari::model::value_or(values, "last_used_at", "never")
                      << " | modified=" << agentari::model::value_or(values, "last_modified_at", "unknown")
                      << "\n    manifest=" << iterator->path();
            if (checkpoint != values.end()) {
                std::cout << "\n    checkpoint=" << checkpoint->second;
            }
            std::cout << '\n';
        } else {
            const std::uintmax_t size = iterator->file_size(filesystem_error);
            std::cout << "  " << style.paint(iterator->path().string(), "93") << " ("
                      << (filesystem_error ? "unknown size" : format_bytes(size)) << ")\n";
        }
        filesystem_error.clear();
    }
    if (!found) {
        std::cout << style.paint("No model manifests or checkpoints under ", "93")
                  << model_root << "\n";
    }
}

void discover(const std::filesystem::path& start) {
    std::error_code filesystem_error;
    if (!std::filesystem::is_directory(start, filesystem_error)) {
        std::cout << "Discovery path is not a directory: " << start << '\n';
        return;
    }
    std::vector<std::filesystem::path> candidates;
    std::size_t inspected = 0U;
    for (std::filesystem::recursive_directory_iterator iterator(
             start, std::filesystem::directory_options::skip_permission_denied), end;
         iterator != end && inspected < 100'000U; iterator.increment(filesystem_error)) {
        if (filesystem_error) {
            filesystem_error.clear();
            continue;
        }
        ++inspected;
        const std::filesystem::path path = iterator->path();
        const std::string name = path.filename().string();
        if (name == "persistence.cfg" || name == "agentari.conf" ||
            name == "agentari-training-formats.txt" || name == "trainer.status" ||
            path.extension() == ".checkpoint" || name == "models" ||
            name == "TrainingData" || name == "workspaces") {
            candidates.push_back(path);
        }
    }
    std::sort(candidates.begin(), candidates.end());
    candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
    std::cout << style.paint("Inspected ", "96") << inspected << " entries. "
              << style.paint("Found ", "96") << candidates.size()
              << " common AgentAri markers:\n";
    for (const auto& path : candidates) {
        std::cout << "  " << style.paint(path.string(), "93") << '\n';
    }
    if (!candidates.empty()) {
        std::cout << style.paint(
            "A likely root is the parent directory of persistence.cfg, models, or a checkpoint.\n",
            "92");
    }
}

bool confirm_phrase(const std::string_view action, const std::string_view subject) {
    const std::string expected = std::string(action) + " " + std::string(subject);
    std::cout << style.paint("[CONFIRM] ", "91;1")
              << "This action cannot be undone. Type "
              << style.paint(expected, "91;1") << " exactly, or anything else to cancel:\n"
              << style.paint("  confirm> ", "93;1") << std::flush;
    std::string answer;
    return read_prompt_line(answer) == PromptResult::submitted && trim_copy(answer) == expected;
}

bool delete_model(CreatorState& state, const std::string& name) {
    const std::string safe_name = sanitize(name);
    const std::filesystem::path model_root = state.root / "models";
    const std::filesystem::path model_directory = model_root / safe_name;
    std::error_code filesystem_error;
    if (!std::filesystem::exists(model_directory, filesystem_error)) {
        std::cout << style.paint("Model not found: ", "93") << model_directory << '\n';
        return true;
    }
    if (!confirm_phrase("DELETE", safe_name)) {
        std::cout << style.paint("[CANCELLED] Nothing was deleted.\n", "92;1");
        return true;
    }
    const std::uintmax_t removed =
        std::filesystem::remove_all(model_directory, filesystem_error);
    if (filesystem_error) {
        std::cout << style.paint("[ERROR] Delete failed: ", "91;1")
                  << filesystem_error.message() << '\n';
        return true;
    }
    if (state.persistence["workspace"] == safe_name) {
        state.persistence["workspace"] = "default";
        for (const std::string_view key : {
                 "transformer_checkpoint", "transformer_profile", "context_window",
                 "transformer_context_window", "parameter_count", "model_parameter_count",
                 "layers", "layer_count", "attention_heads", "transformer_attention_heads",
                 "model_width", "transformer_model_width", "feed_forward_dimension",
                 "transformer_feed_forward_dimension", "custom_neuron_ratio_percent",
                 "preferred_drive", "max_cpu_usage", "max_gpu_usage", "max_temperature",
                 "total_neurons", "tokenizer_neurons"}) {
            state.persistence.erase(std::string(key));
        }
    }
    std::string save_error;
    if (!save_state(state, save_error)) {
        std::cout << style.paint("[WARNING] Model deleted, but persistence was not saved: ", "93;1")
                  << save_error << '\n';
    }
    std::cout << style.paint("[DELETED] ", "92;1") << safe_name << " ("
              << removed << " filesystem entries)\n";
    return true;
}

bool create_model(CreatorState& state, std::istringstream& input) {
    std::string name;
    std::string profile_name;
    bool guided = false;
    if (!(input >> name)) {
        guided = true;
        std::cout << style.paint("[NEW MODEL] ", "95;1")
                  << "Enter a short model name; blank accepts the generated default, "
                     "b backs out, and Esc cancels:\n";
        const PromptResult name_result =
            prompt_default("model name", default_model_name(), name);
        if (name_result == PromptResult::end_of_input ||
            name_result == PromptResult::escape || name_result == PromptResult::back) {
            return true;
        }
        name = trim_copy(name);
        if (name.empty()) {
            name = default_model_name();
        }
    }
    if (!(input >> profile_name)) {
        // Guided creation is fully manual. Keep a profile only as an internal
        // source of sensible defaults and do not ask the user to choose one.
        // Explicit `model new NAME PROFILE` commands remain supported.
        if (profile_name.empty()) {
            profile_name = "dense-750m-16k";
        }
    }
    const Profile* profile = find_profile(profile_name);
    if (profile == nullptr) {
        std::cout << "Unknown profile: " << profile_name << '\n';
        print_profiles();
        return true;
    }
    std::size_t context = profile->context;
    std::uint64_t parameters = profile->parameters;
    std::size_t layers = profile->layers;
    std::size_t heads = profile->heads;
    std::size_t width = profile->width;
    std::size_t feed_forward = profile->feed_forward;
    double custom_neuron_ratio = 0.25;
    std::size_t cpu_cap = 90U;
    std::size_t gpu_cap = 100U;
    std::size_t temperature_cap = 75U;
    std::size_t total_neurons = 56000U;
    std::size_t tokenizer_neurons = 8000U;
    std::string preferred_drive;
    std::size_t parsed_parameter_count = 0U;
    std::string option;
    while (input >> option) {
        std::size_t parsed = 0U;
        if (option == "--context" && input >> option && parse_size(option, parsed)) {
            context = parsed;
        } else if (option == "--parameters" && input >> option && parse_size(option, parsed)) {
            parameters = static_cast<std::uint64_t>(parsed);
        } else if (option == "--heads" && input >> option && parse_size(option, parsed)) {
            heads = parsed;
        } else if (option == "--layers" && input >> option && parse_size(option, parsed)) {
            layers = parsed;
        } else if (option == "--width" && input >> option && parse_size(option, parsed)) {
            width = parsed;
        } else if (option == "--feed-forward" && input >> option && parse_size(option, parsed)) {
            feed_forward = parsed;
        } else if (option == "--custom-neuron-ratio" && input >> option) {
            if (!parse_real(option, custom_neuron_ratio)) {
                std::cout << "Invalid custom neuron ratio: " << option << '\n';
                return true;
            }
        } else if (option == "--preferred-drive" && input >> preferred_drive) {
            preferred_drive = absolute_path(preferred_drive).string();
        } else if (option == "--cpu-cap" && input >> option && parse_size(option, parsed)) {
            cpu_cap = parsed;
        } else if (option == "--gpu-cap" && input >> option && parse_size(option, parsed)) {
            gpu_cap = parsed;
        } else if (option == "--temp-cap" && input >> option && parse_size(option, parsed)) {
            temperature_cap = parsed;
        } else if (option == "--total-neurons" && input >> option && parse_size(option, parsed)) {
            total_neurons = parsed;
        } else if (option == "--tokenizer-neurons" && input >> option && parse_size(option, parsed)) {
            tokenizer_neurons = parsed;
        } else {
            std::cout << "Unknown model option: " << option << '\n';
            return true;
        }
    }

    if (guided) {
        std::string value;
        const auto refresh_memory = [&]() {
            update_memory_line(MemoryEstimateSettings{
                .parameters = parameters,
                .context = context,
                .layers = layers,
                .heads = heads,
                .width = width,
            });
        };
        refresh_memory();
        const auto cancel_guided = [] {
            std::cout << style.paint("[CANCELLED] Returning to the main menu.\n", "92;1");
        };
        const auto ask_size = [&](const std::string_view label,
                                  const std::size_t current,
                                  std::size_t& destination,
                                  const std::size_t minimum = 1U,
                                  const std::size_t maximum =
                                      std::numeric_limits<std::size_t>::max()) {
            while (true) {
                const PromptResult result = prompt_default(label, std::to_string(current), value);
                if (result != PromptResult::submitted) {
                    return result;
                }
                if (parse_size(value, destination) && destination >= minimum &&
                    destination <= maximum) {
                    return PromptResult::submitted;
                }
                std::cout << style.paint(
                    minimum == 0U ? "[INVALID] Expected a non-negative integer; try again.\n"
                                  : "[INVALID] Integer is outside the allowed range; try again.\n",
                    "91;1");
            }
        };

        const auto ask_parameters = [&]() {
            const std::uint64_t parameter_default_thousands =
                parameters > std::numeric_limits<std::uint64_t>::max() - 999U
                    ? parameters / 1000U
                    : (parameters + 999U) / 1000U;
            while (true) {
                const PromptResult result = prompt_default(
                    "parameter count (thousands; saved value = input x 1000)",
                    std::to_string(parameter_default_thousands), value);
                if (result != PromptResult::submitted) {
                    return result;
                }
                if (parse_size(value, parsed_parameter_count) &&
                    static_cast<std::uint64_t>(parsed_parameter_count) <=
                        std::numeric_limits<std::uint64_t>::max() / 1000U) {
                    parameters = static_cast<std::uint64_t>(parsed_parameter_count) * 1000U;
                    return PromptResult::submitted;
                }
                std::cout << style.paint(
                    "[INVALID] Enter a non-negative parameter count in thousands that fits in uint64; try again.\n",
                    "91;1");
            }
        };

        const auto ask_ratio = [&]() {
            while (true) {
                const PromptResult result = prompt_default(
                    "custom immutable neuron ratio (%)", std::to_string(custom_neuron_ratio), value);
                if (result != PromptResult::submitted) {
                    return result;
                }
                if (parse_real(value, custom_neuron_ratio) && custom_neuron_ratio >= 0.0 &&
                    custom_neuron_ratio < 100.0) {
                    return PromptResult::submitted;
                }
                std::cout << style.paint(
                    "[INVALID] Ratio must be finite, >= 0, and < 100 percent; try again.\n",
                    "91;1");
            }
        };

        const auto ask_drive = [&]() {
            const PromptResult result = prompt_default(
                "preferred drive/directory (blank keeps current)", preferred_drive, value);
            if (result == PromptResult::submitted) {
                preferred_drive = value.empty() ? std::string{} : absolute_path(value).string();
            }
            return result;
        };

        // A guided creation is a small state machine rather than a chain of
        // one-shot prompts. This makes Back deterministic and keeps malformed
        // values on the field that needs correction.
        std::size_t step = 0U;
        while (step < 13U) {
            PromptResult result = PromptResult::end_of_input;
            switch (step) {
            case 0U:
                result = ask_size("context window", context, context);
                break;
            case 1U:
                result = ask_parameters();
                break;
            case 2U:
                result = ask_size("attention heads", heads, heads);
                break;
            case 3U:
                result = ask_size("Transformer layers", layers, layers);
                break;
            case 4U:
                result = ask_size("model width", width, width);
                break;
            case 5U:
                result = ask_size("feed-forward width", feed_forward, feed_forward);
                break;
            case 6U:
                result = ask_size("total neurons", total_neurons, total_neurons);
                break;
            case 7U:
                result = ask_size("tokenizer neurons", tokenizer_neurons, tokenizer_neurons);
                break;
            case 8U:
                result = ask_ratio();
                break;
            case 9U:
                result = ask_drive();
                break;
            case 10U:
                result = ask_size("CPU cap (%)", cpu_cap, cpu_cap, 1U, 90U);
                break;
            case 11U:
                result = ask_size("GPU cap (%)", gpu_cap, gpu_cap, 1U, 100U);
                break;
            case 12U:
                result = ask_size("temperature cap (C)", temperature_cap, temperature_cap, 1U,
                                  120U);
                break;
            default:
                return true;
            }

            if (result == PromptResult::submitted) {
                ++step;
                refresh_memory();
            } else if (result == PromptResult::back) {
                if (step == 0U) {
                    cancel_guided();
                    return true;
                }
                --step;
                refresh_memory();
            } else {
                cancel_guided();
                return true;
            }
        }
    }

    if (context == 0U || layers == 0U || heads == 0U || width == 0U || feed_forward == 0U ||
        total_neurons == 0U || tokenizer_neurons == 0U || tokenizer_neurons > total_neurons ||
        width % heads != 0U || custom_neuron_ratio < 0.0 || custom_neuron_ratio >= 100.0 ||
        cpu_cap == 0U || cpu_cap > 90U || gpu_cap == 0U || gpu_cap > 100U ||
        temperature_cap == 0U || temperature_cap > 120U) {
        std::cout << style.paint(
            "Invalid settings: heads must divide width; neuron pools and caps must be in range.\n",
            "91;1");
        return true;
    }
    const std::string safe_name = sanitize(name);
    const std::filesystem::path model_directory = state.root / "models" / safe_name;
    std::error_code filesystem_error;
    const std::filesystem::path manifest_path = model_directory / "model.cfg";
    agentari::config::Values previous_manifest;
    bool replacing_manifest = false;
    if (std::filesystem::is_regular_file(manifest_path, filesystem_error)) {
        filesystem_error.clear();
        replacing_manifest = true;
        std::string previous_error;
        if (!agentari::config::load(manifest_path, previous_manifest, previous_error)) {
            std::cout << style.paint("[WARNING] Existing manifest could not be read: ", "93;1")
                      << previous_error << '\n';
        }
        if (!confirm_phrase("OVERWRITE", safe_name)) {
            std::cout << style.paint("[CANCELLED] Existing model manifest was preserved.\n",
                                     "92;1");
            return true;
        }
    }
    filesystem_error.clear();
    std::filesystem::create_directories(model_directory, filesystem_error);
    if (filesystem_error) {
        std::cout << "Could not create model directory: " << filesystem_error.message() << '\n';
        return true;
    }
    agentari::config::Values manifest{
        {"model_name", safe_name},
        {"transformer_profile", std::string(profile->name)},
        {"context_window", std::to_string(context)},
        {"transformer_context_window", std::to_string(context)},
        {"parameter_count", std::to_string(parameters)},
        {"model_parameter_count", std::to_string(parameters)},
        {"layers", std::to_string(layers)},
        {"layer_count", std::to_string(layers)},
        {"attention_heads", std::to_string(heads)},
        {"transformer_attention_heads", std::to_string(heads)},
        {"model_width", std::to_string(width)},
        {"transformer_model_width", std::to_string(width)},
        {"feed_forward_dimension", std::to_string(feed_forward)},
        {"transformer_feed_forward_dimension", std::to_string(feed_forward)},
        {"custom_neuron_ratio_percent", std::to_string(custom_neuron_ratio)},
        {"total_neurons", std::to_string(total_neurons)},
        {"tokenizer_neurons", std::to_string(tokenizer_neurons)},
        {"preferred_drive", preferred_drive},
        {"max_cpu_usage", std::to_string(cpu_cap)},
        {"max_gpu_usage", std::to_string(gpu_cap)},
        {"max_temperature", std::to_string(temperature_cap)},
        {"checkpoint", (model_directory / "model.checkpoint").string()},
        {"status", "uninitialized"},
    };
    agentari::model::initialize_metadata(manifest, safe_name, profile->name,
                                          model_directory / "model.checkpoint");
    if (replacing_manifest) {
        for (const std::string_view key : {"created_at", "last_used_at"}) {
            const auto previous = previous_manifest.find(std::string(key));
            if (previous != previous_manifest.end()) {
                manifest[std::string(key)] = previous->second;
            }
        }
    }
    std::string error;
    if (!agentari::config::write(manifest_path, manifest, error)) {
        std::cout << "Could not create model manifest: " << error << '\n';
        return true;
    }
    std::cout << style.paint("[CREATED] ", "92;1") << model_directory / "model.cfg"
              << style.paint("; no weight allocation was performed.\n", "96");
    return true;
}

bool use_model(CreatorState& state, const std::string& name) {
    const std::filesystem::path manifest = state.root / "models" / sanitize(name) / "model.cfg";
    agentari::config::Values values;
    std::string error;
    if (!agentari::config::load(manifest, values, error) || values.empty()) {
        std::cout << "Could not load model manifest: " <<
            (error.empty() ? manifest.string() : error) << '\n';
        return true;
    }
    const auto profile = values.find("transformer_profile");
    const auto checkpoint = values.find("checkpoint");
    if (profile == values.end() || checkpoint == values.end()) {
        std::cout << "Model manifest lacks transformer_profile or checkpoint.\n";
        return true;
    }
    const std::filesystem::path checkpoint_path =
        std::filesystem::path(checkpoint->second).is_relative()
            ? manifest.parent_path() / checkpoint->second
            : std::filesystem::path(checkpoint->second);
    agentari::model::initialize_metadata(values, sanitize(name), profile->second,
                                          checkpoint_path);
    agentari::model::mark_used(values);
    if (!agentari::config::write(manifest, values, error)) {
        std::cout << style.paint("[WARNING] Model selected, but metadata could not be updated: ",
                                 "93;1")
                  << error << '\n';
    }
    state.persistence["transformer_profile"] = profile->second;
    state.persistence["transformer_checkpoint"] = absolute_path(checkpoint_path).string();
    state.persistence["workspace"] = sanitize(name);
    state.persistence["persistence"] = "true";
    for (const std::string_view key : {
             "context_window", "transformer_context_window", "parameter_count",
             "model_parameter_count", "layers", "layer_count", "attention_heads",
             "transformer_attention_heads", "model_width", "transformer_model_width",
             "feed_forward_dimension", "transformer_feed_forward_dimension",
             "custom_neuron_ratio_percent", "preferred_drive", "max_cpu_usage",
             "max_gpu_usage", "max_temperature", "total_neurons", "tokenizer_neurons"}) {
        const auto found = values.find(std::string(key));
        if (found != values.end()) {
            state.persistence[std::string(key)] = found->second;
        }
    }
    if (!save_state(state, error)) {
        std::cout << "Could not save model selection: " << error << '\n';
        return true;
    }
    std::cout << style.paint("[ACTIVE] ", "92;1") << name
              << ". Launch with: " << style.paint("agentari --data-directory ", "96")
              << state.root << '\n';
    return true;
}

bool set_value(CreatorState& state, const std::string& key, const std::string& value) {
    static constexpr std::array<std::string_view, 42U> allowed{
        "workspace", "persistence", "isolation", "memory_neurons", "reasoning_level",
        "debug", "verbose_thinking", "learning_level", "memory_compression_level",
        "logging_level", "color_scheme", "dump_output", "prompt", "color", "workers",
        "max_cpu_usage", "max_gpu_usage", "max_temperature", "total_neurons",
        "tokenizer_neurons", "transformer_profile", "transformer_data_directory",
        "transformer_checkpoint", "transformer_updates", "transformer_bytes_per_file",
        "transformer_windows_per_file", "output_file", "log_path",
        "parameter_count", "model_parameter_count", "context_window",
        "transformer_context_window", "attention_heads", "transformer_attention_heads",
        "layers", "layer_count", "model_width", "transformer_model_width",
        "feed_forward_dimension", "transformer_feed_forward_dimension",
        "custom_neuron_ratio_percent", "preferred_drive",
    };
    if (std::find(allowed.begin(), allowed.end(), key) == allowed.end()) {
        std::cout << "Unknown or unsafe switch: " << key << '\n';
        return true;
    }
    if (key == "transformer_profile" && find_profile(value) == nullptr) {
        std::cout << "Unknown transformer profile.\n";
        return true;
    }
    state.persistence[key] = value;
    std::cout << key << "=" << value << "\n";
    return true;
}

bool dispatch(CreatorState& state, const std::string& line) {
    std::istringstream input(line);
    std::string command;
    input >> command;
    if (command.empty()) {
        return true;
    }
    const std::string remainder = trim_copy(line.substr(command.size()));
    if (command == "h" || command == "?") {
        return dispatch(state, "help");
    }
    if (command == "m") {
        return dispatch(state, remainder.empty() ? "model list" : "model " + remainder);
    }
    if (command == "p") {
        return dispatch(state, "profiles");
    }
    if (command == "n") {
        return dispatch(state, "model new" + (remainder.empty() ? "" : " " + remainder));
    }
    if (command == "new" || command == "create") {
        return dispatch(state, "model new" + (remainder.empty() ? "" : " " + remainder));
    }
    if (command == "b") {
        if (remainder.empty()) {
            std::cout << style.paint("[BACK] Already at the main menu.\n", "94;1");
            return true;
        }
        return dispatch(state, "model backup" + (remainder.empty() ? "" : " " + remainder));
    }
    if (command == "u") {
        return dispatch(state, "model use" + (remainder.empty() ? "" : " " + remainder));
    }
    if (command == "x") {
        return dispatch(state, "model delete" + (remainder.empty() ? "" : " " + remainder));
    }
    if (command == "d") {
        return dispatch(state, "dirs");
    }
    if (command == "s") {
        return dispatch(state, "save");
    }
    if (command == "q") {
        return false;
    }
    if (command == "quit" || command == "exit") {
        return false;
    }
    if (command == "help") {
        print_help();
        return true;
    }
    if (command == "profiles") {
        print_profiles();
        return true;
    }
    if (command == "dirs") {
        print_dirs(state);
        return true;
    }
    if (command == "show") {
        print_saved(state);
        return true;
    }
    if (command == "save") {
        std::string error;
        std::cout << (save_state(state, error) ? "Saved " + persistence_path(state).string() + "\n"
                                               : "Save failed: " + error + "\n");
        return true;
    }
    if (command == "root") {
        std::string path;
        input >> path;
        if (path.empty()) {
            std::cout << "Usage: root PATH\n";
            return true;
        }
        state.root = absolute_path(path);
        std::string error;
        if (!ensure_layout(state.root, error) || !load_state(state, error)) {
            std::cout << "Could not use root: " << error << '\n';
            return true;
        }
        std::cout << "Root set to " << state.root << '\n';
        return true;
    }
    if (command == "discover") {
        std::string path;
        input >> path;
        discover(absolute_path(path.empty() ? "." : path));
        return true;
    }
    if (command == "context") {
        std::string text;
        input >> text;
        std::size_t context = 0U;
        if (!parse_size(text, context)) {
            std::cout << "Usage: context N\n";
            return true;
        }
        const Profile* profile = profile_for_context(context);
        if (profile == nullptr) {
            std::cout << "No built-in profile has context " << context << ".\n";
            print_profiles();
            return true;
        }
        state.persistence["transformer_profile"] = std::string(profile->name);
        std::cout << "Context " << context << " selects " << profile->name << '\n';
        return true;
    }
    if (command == "model") {
        std::string action;
        input >> action;
        if (action == "list") {
            list_models(state);
        } else if (action == "new") {
            create_model(state, input);
        } else if (action == "use") {
            std::string name;
            input >> name;
            use_model(state, name);
        } else if (action == "delete") {
            std::string name;
            input >> name;
            if (name.empty()) {
                std::cout << "Usage: model delete NAME\n";
            } else {
                delete_model(state, name);
            }
        } else if (action == "backup") {
            std::string source;
            std::string destination;
            input >> source >> destination;
            if (source.empty()) {
                std::cout << "Usage: model backup NAME_OR_PATH [DEST]\n";
                return true;
            }
            const std::filesystem::path source_path =
                std::filesystem::exists(source) ? absolute_path(source)
                                                : state.root / "models" / sanitize(source);
            const std::filesystem::path target = destination.empty()
                                                     ? state.root / "backups" / source_path.filename()
                                                     : absolute_path(destination);
            std::error_code target_error;
            if (std::filesystem::exists(target, target_error) &&
                !confirm_phrase("OVERWRITE", target.filename().string())) {
                std::cout << style.paint("[CANCELLED] Existing backup was preserved.\n", "92;1");
                return true;
            }
            std::string error;
            std::cout << (copy_model_files(source_path, target, error)
                              ? "Model backup complete in " + target.string() + "\n"
                              : "Model backup failed: " + error + "\n");
        } else {
            std::cout << "Usage: model list | model new | model use | model backup | model delete\n";
        }
        return true;
    }
    if (command == "set") {
        std::string key;
        std::string value;
        input >> key >> value;
        if (key.empty() || value.empty()) {
            std::cout << "Usage: set KEY VALUE\n";
            return true;
        }
        return set_value(state, key, value);
    }
    std::cout << style.paint("Unknown command. Type h or help.\n", "93");
    return true;
}

void usage(const char* program) {
    std::cout << "Usage: " << program
              << " [--root PATH] [--discover PATH] [--non-interactive] [--no-color]\n";
}

}  // namespace

int main(int argc, char* argv[]) {
    CreatorState state;
    state.root = default_data_root(argc > 0 ? argv[0] : nullptr);
    bool non_interactive = false;
    bool color_explicit = false;
    bool color_enabled = true;
    std::string discover_path;
    for (int index = 1; index < argc; ++index) {
        const std::string_view argument(argv[index]);
        if (argument == "--help" || argument == "-h") {
            usage(argv[0]);
            print_help();
            return 0;
        }
        if (argument == "--non-interactive") {
            non_interactive = true;
            continue;
        }
        if (argument == "--no-color") {
            color_explicit = true;
            color_enabled = false;
            continue;
        }
        if (argument == "--color") {
            color_explicit = true;
            color_enabled = true;
            continue;
        }
        if ((argument == "--root" || argument == "--discover") && index + 1 < argc) {
            const std::filesystem::path value(argv[++index]);
            if (argument == "--root") {
                state.root = absolute_path(value);
            } else {
                discover_path = value.string();
                non_interactive = true;
            }
            continue;
        }
        usage(argv[0]);
        return 2;
    }

    style.interactive = stdout_is_terminal() && stdin_is_terminal();
    style.enabled = color_explicit
                        ? color_enabled
                        : (style.interactive && std::getenv("NO_COLOR") == nullptr);

    std::string error;
    if (!ensure_layout(state.root, error) || !load_state(state, error)) {
        std::cerr << "AgentAri Creator could not initialize: " << error << '\n';
        return 1;
    }
    if (!discover_path.empty()) {
        discover(absolute_path(discover_path));
    }
    if (non_interactive) {
        print_dirs(state);
        return 0;
    }

    std::string line;
    while (true) {
        style.clear();
        print_banner(state);
        std::cout << style.paint("  creator> ", "96;1") << std::flush;
        if (!std::getline(std::cin, line)) {
            break;
        }
        if (line.find('\x1b') != std::string::npos) {
            std::cout << style.paint("[BACK] Already at the main menu.\n", "94;1");
            continue;
        }
        style.clear();
        print_banner(state);
        if (!dispatch(state, line)) {
            break;
        }
    }
    if (!save_state(state, error)) {
        std::cerr << "Could not save persistence.cfg: " << error << '\n';
        return 1;
    }
    return 0;
}
