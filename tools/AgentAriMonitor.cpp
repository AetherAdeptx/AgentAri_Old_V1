#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <cctype>
#include <cstdint>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
#include <poll.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>
#endif

namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

std::atomic_bool stop_requested{false};

struct Options final {
    fs::path run_directory{};
    fs::path status_path{};
    fs::path log_path{};
    std::uint64_t pid{0U};
    std::uint64_t interval_ms{1000U};
    bool color{true};
    bool terminal_control{false};
    bool once{false};
};

class TerminalInput final {
public:
    TerminalInput() {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
        if (::isatty(STDIN_FILENO) == 0) {
            return;
        }
        if (::tcgetattr(STDIN_FILENO, &original_) != 0) {
            return;
        }
        termios raw = original_;
        raw.c_lflag &= static_cast<tcflag_t>(~(ICANON | ECHO));
        raw.c_cc[VMIN] = 0;
        raw.c_cc[VTIME] = 0;
        if (::tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0) {
            active_ = true;
        }
#endif
    }

    TerminalInput(const TerminalInput&) = delete;
    TerminalInput& operator=(const TerminalInput&) = delete;

    ~TerminalInput() {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
        if (active_) {
            (void)::tcsetattr(STDIN_FILENO, TCSANOW, &original_);
        }
#endif
    }

    [[nodiscard]] std::optional<char> read_key(const int timeout_ms) const {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
        if (!active_) {
            return std::nullopt;
        }
        pollfd descriptor{.fd = STDIN_FILENO, .events = POLLIN, .revents = 0};
        if (::poll(&descriptor, 1U, timeout_ms) <= 0 ||
            (descriptor.revents & POLLIN) == 0) {
            return std::nullopt;
        }
        char key = '\0';
        return ::read(STDIN_FILENO, &key, 1U) == 1 ? std::optional(key) : std::nullopt;
#else
        static_cast<void>(timeout_ms);
        return std::nullopt;
#endif
    }

private:
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    termios original_{};
    bool active_{false};
#endif
};

class TerminalDisplay final {
public:
    explicit TerminalDisplay(const bool enabled) : active_(enabled) {
        if (active_) {
            // Use a private screen buffer so redraws never tear over the
            // user's shell and do not require repeatedly clearing the whole
            // physical terminal window.
            std::cout << "\033[?1049h\033[?25l\033[H" << std::flush;
        }
    }

    TerminalDisplay(const TerminalDisplay&) = delete;
    TerminalDisplay& operator=(const TerminalDisplay&) = delete;

    ~TerminalDisplay() {
        if (active_) {
            std::cout << "\033[0m\033[?25h\033[?1049l" << std::flush;
        }
    }

private:
    bool active_{false};
};

struct Status final {
    std::unordered_map<std::string, std::string> values{};
};

struct CycleRecord final {
    std::time_t timestamp{0};
    std::uint64_t cycle{0U};
    std::uint64_t cycle_updates{1U};
    std::uint64_t total_updates{0U};
    double loss{0.0};
};

struct ProcessSample final {
    std::uint64_t process_ticks{0U};
    std::uint64_t system_ticks{0U};
};

struct Sensor final {
    std::string name;
    double value{0.0};
    std::string unit;
};

struct EnergyState final {
    std::uint64_t previous_uj{0U};
    Clock::time_point previous_time{};
    bool initialized{false};
};

struct ProcessIoSample final {
    std::uint64_t read_bytes{0U};
    std::uint64_t write_bytes{0U};
};

struct HistorySample final {
    Clock::time_point observed_at{};
    std::uint64_t total_updates{0U};
    std::uint64_t total_tokens{0U};
};

struct MonitorState final {
    ProcessSample previous_process{};
    bool have_previous_process{false};
    ProcessIoSample previous_io{};
    bool have_previous_io{false};
    Clock::time_point previous_io_time{};
    std::unordered_map<std::string, EnergyState> energy_state{};
    std::deque<HistorySample> rolling_history{};
};

std::string trim(std::string value) {
    while (!value.empty() && std::isspace(static_cast<unsigned char>(value.back())) != 0) {
        value.pop_back();
    }
    std::size_t begin = 0U;
    while (begin < value.size() && std::isspace(static_cast<unsigned char>(value[begin])) != 0) {
        ++begin;
    }
    return value.substr(begin);
}

std::optional<std::uint64_t> parse_u64(const std::string_view value) {
    if (value.empty()) {
        return std::nullopt;
    }
    try {
        std::size_t consumed = 0U;
        const std::uint64_t parsed = std::stoull(std::string(value), &consumed);
        return consumed == value.size() ? std::optional(parsed) : std::nullopt;
    } catch (...) {
        return std::nullopt;
    }
}

std::optional<double> parse_double(const std::string_view value) {
    if (value.empty()) {
        return std::nullopt;
    }
    try {
        std::size_t consumed = 0U;
        const double parsed = std::stod(std::string(value), &consumed);
        return consumed == value.size() && std::isfinite(parsed) ? std::optional(parsed)
                                                                  : std::nullopt;
    } catch (...) {
        return std::nullopt;
    }
}

std::string env_value(const char* name) {
    const char* value = std::getenv(name);
    return value == nullptr ? std::string{} : std::string(value);
}

std::string shell_quote(const std::string_view value) {
    std::string quoted{"'"};
    for (const char character : value) {
        if (character == '\'') {
            quoted += "'\\\"'\\\"'";
        } else {
            quoted += character;
        }
    }
    quoted += '\'';
    return quoted;
}

int invoke_control_command(const char* environment_name, const char* fallback_name) {
    std::string command = env_value(environment_name);
    if (command.empty()) {
#ifdef AGENTARI_PROJECT_SOURCE_DIR
        command = (fs::path(AGENTARI_PROJECT_SOURCE_DIR) / "tools" / fallback_name).string();
#else
        command = fallback_name;
#endif
    }
    // The command comes from the project launcher (or an explicit user
    // override). Quote it as one executable path; no input is interpolated.
    return std::system((shell_quote(command) + " >/dev/null 2>&1").c_str());
}

std::optional<std::string> value_after(const std::string_view line,
                                       const std::string_view key) {
    const std::size_t begin = line.find(key);
    if (begin == std::string_view::npos) {
        return std::nullopt;
    }
    const std::size_t value_begin = begin + key.size();
    const std::size_t value_end = line.find_first_of(" \t\r\n", value_begin);
    return std::string(line.substr(value_begin,
                                   value_end == std::string_view::npos
                                       ? std::string_view::npos
                                       : value_end - value_begin));
}

std::optional<std::time_t> parse_timestamp(const std::string_view line) {
    if (line.size() < 19U) {
        return std::nullopt;
    }
    std::tm calendar{};
    std::istringstream input(std::string(line.substr(0U, 19U)));
    input >> std::get_time(&calendar, "%Y-%m-%d %H:%M:%S");
    if (input.fail()) {
        return std::nullopt;
    }
    const std::time_t timestamp = std::mktime(&calendar);
    return timestamp == static_cast<std::time_t>(-1) ? std::nullopt
                                                     : std::optional(timestamp);
}

Status read_status(const fs::path& path) {
    Status status;
    std::ifstream input(path);
    std::string line;
    while (std::getline(input, line)) {
        const std::size_t separator = line.find('=');
        if (separator != std::string::npos) {
            status.values.emplace(line.substr(0U, separator),
                                  trim(line.substr(separator + 1U)));
        }
    }
    return status;
}

std::string status_value(const Status& status, const std::string_view key,
                         const std::string_view fallback = "-") {
    const auto found = status.values.find(std::string(key));
    return found == status.values.end() || found->second.empty() ? std::string(fallback)
                                                                   : found->second;
}

std::uint64_t status_u64(const Status& status, const std::string_view key) {
    return parse_u64(status_value(status, key, "0")).value_or(0U);
}

double status_double(const Status& status, const std::string_view key) {
    return parse_double(status_value(status, key, "0")).value_or(0.0);
}

std::optional<double> status_optional_double(const Status& status,
                                             const std::string_view key) {
    const auto found = status.values.find(std::string(key));
    return found == status.values.end() ? std::nullopt : parse_double(found->second);
}

std::vector<CycleRecord> read_recent_cycles(const fs::path& path) {
    std::ifstream input(path);
    std::vector<CycleRecord> records;
    std::string line;
    while (std::getline(input, line)) {
        if (line.find(" trainer started ") != std::string::npos) {
            // The log is append-only across restarts. Keep the rolling
            // statistics local to the currently running trainer.
            records.clear();
            continue;
        }
        if (line.find(" cycle=") == std::string::npos) {
            continue;
        }
        const auto timestamp = parse_timestamp(line);
        const auto cycle = value_after(line, "cycle=");
        const auto cycle_updates = value_after(line, " updates=");
        const auto total_updates = value_after(line, "total_updates=");
        const auto loss = value_after(line, "loss=");
        if (!timestamp.has_value() || !cycle.has_value() || !total_updates.has_value() ||
            !loss.has_value()) {
            continue;
        }
        const auto cycle_number = parse_u64(*cycle);
        const auto cycle_update_number = cycle_updates.has_value()
                                             ? parse_u64(*cycle_updates)
                                             : std::optional<std::uint64_t>(1U);
        const auto update_number = parse_u64(*total_updates);
        const auto loss_value = parse_double(*loss);
        if (!cycle_number.has_value() || !cycle_update_number.has_value() ||
            !update_number.has_value() || !loss_value.has_value()) {
            continue;
        }
        records.push_back(CycleRecord{*timestamp, *cycle_number, *cycle_update_number,
                                      *update_number, *loss_value});
    }
    // A one-hour view needs more than the old 100-record display cap when
    // the trainer is making fast progress. The log is still bounded in
    // memory, and the current trainer start marker keeps old runs out.
    constexpr std::size_t maximum_records = 4096U;
    if (records.size() > maximum_records) {
        records.erase(records.begin(), records.end() - maximum_records);
    }
    return records;
}

std::string format_duration(const double seconds) {
    if (!std::isfinite(seconds) || seconds < 0.0) {
        return "-";
    }
    std::ostringstream output;
    output << std::fixed << std::setprecision(seconds < 10.0 ? 2 : 1) << seconds << " s";
    return output.str();
}

std::string format_rate(const double rate, const std::string_view unit) {
    if (!std::isfinite(rate) || rate < 0.0) {
        return "-";
    }
    std::ostringstream output;
    output << std::fixed << std::setprecision(rate < 10.0 ? 2 : 0) << rate;
    if (!unit.empty()) {
        output << ' ' << unit;
    }
    return output.str();
}

std::string format_bytes(const std::uint64_t bytes) {
    constexpr double mib = 1024.0 * 1024.0;
    std::ostringstream output;
    output << std::fixed << std::setprecision(1) << static_cast<double>(bytes) / mib << " MiB";
    return output.str();
}

std::string color(const Options& options, const std::string_view code,
                  const std::string_view text) {
    if (!options.color) {
        return std::string(text);
    }
    return std::string("\033[") + std::string(code) + 'm' + std::string(text) + "\033[0m";
}

std::optional<std::uint64_t> read_integer_file(const fs::path& path) {
    std::ifstream input(path);
    std::uint64_t value = 0U;
    input >> value;
    return input.fail() ? std::nullopt : std::optional(value);
}

std::string read_text_file(const fs::path& path, const std::string& fallback = {}) {
    std::ifstream input(path);
    std::string value;
    std::getline(input, value);
    return input.fail() ? fallback : trim(value);
}

std::vector<Sensor> read_sensors() {
    std::vector<Sensor> sensors;
    std::error_code error;
    const fs::path thermal_root("/sys/class/thermal");
    if (fs::is_directory(thermal_root, error)) {
        for (const fs::directory_entry& entry : fs::directory_iterator(thermal_root, error)) {
            if (error || !entry.is_directory(error) || entry.path().filename().string().find("thermal_zone") != 0U) {
                continue;
            }
            const auto millidegrees = read_integer_file(entry.path() / "temp");
            if (!millidegrees.has_value()) {
                continue;
            }
            const std::string type = read_text_file(entry.path() / "type", entry.path().filename().string());
            sensors.push_back(Sensor{"thermal:" + type, static_cast<double>(*millidegrees) / 1000.0, "C"});
        }
    }

    const fs::path hwmon_root("/sys/class/hwmon");
    if (fs::is_directory(hwmon_root, error)) {
        for (const fs::directory_entry& entry : fs::directory_iterator(hwmon_root, error)) {
            if (error || !entry.is_directory(error)) {
                continue;
            }
            const std::string chip = read_text_file(entry.path() / "name", entry.path().filename().string());
            for (unsigned int index = 1U; index <= 32U; ++index) {
                const std::string number = std::to_string(index);
                const auto temperature = read_integer_file(entry.path() / ("temp" + number + "_input"));
                if (temperature.has_value()) {
                    const std::string label = read_text_file(
                        entry.path() / ("temp" + number + "_label"), "temp" + number);
                    sensors.push_back(Sensor{"temp:" + chip + "/" + label,
                                             static_cast<double>(*temperature) / 1000.0, "C"});
                }
                const auto power = read_integer_file(entry.path() / ("power" + number + "_input"));
                if (power.has_value()) {
                    sensors.push_back(Sensor{"power:" + chip + "/power" + number,
                                             static_cast<double>(*power) / 1'000'000.0, "W"});
                }
            }
        }
    }
    return sensors;
}

std::vector<Sensor> read_rapl_power(std::unordered_map<std::string, EnergyState>& energy_state) {
    std::vector<Sensor> sensors;
    std::error_code error;
    const fs::path root("/sys/class/powercap");
    if (!fs::is_directory(root, error)) {
        return sensors;
    }
    const auto now = Clock::now();
    for (const fs::directory_entry& entry : fs::recursive_directory_iterator(root, error)) {
        if (error || !entry.is_regular_file(error) || entry.path().filename() != "energy_uj") {
            continue;
        }
        const auto energy = read_integer_file(entry.path());
        if (!energy.has_value()) {
            continue;
        }
        EnergyState& state = energy_state[entry.path().string()];
        double watts = 0.0;
        if (state.initialized && *energy >= state.previous_uj) {
            const double seconds = std::chrono::duration<double>(now - state.previous_time).count();
            if (seconds > 0.0) {
                watts = static_cast<double>(*energy - state.previous_uj) / 1'000'000.0 / seconds;
            }
        }
        state.previous_uj = *energy;
        state.previous_time = now;
        state.initialized = true;
        const fs::path zone = entry.path().parent_path();
        const std::string name = read_text_file(zone / "name", zone.filename().string());
        sensors.push_back(Sensor{"rapl:" + name, watts, "W"});
    }
    return sensors;
}

std::optional<ProcessSample> read_process_sample(const std::uint64_t pid) {
    std::ifstream input("/proc/" + std::to_string(pid) + "/stat");
    std::string line;
    std::getline(input, line);
    const std::size_t command_end = line.rfind(')');
    if (command_end == std::string::npos) {
        return std::nullopt;
    }
    std::istringstream fields(line.substr(command_end + 2U));
    std::vector<std::uint64_t> values;
    std::string field;
    while (fields >> field) {
        values.push_back(parse_u64(field).value_or(0U));
    }
    // The substring begins at field 3; utime/ stime are fields 14/15.
    if (values.size() <= 12U) {
        return std::nullopt;
    }
    std::ifstream proc_stat("/proc/stat");
    std::string cpu_line;
    std::getline(proc_stat, cpu_line);
    std::istringstream cpu_fields(cpu_line);
    std::string cpu_label;
    cpu_fields >> cpu_label;
    std::uint64_t system_ticks = 0U;
    std::uint64_t tick = 0U;
    while (cpu_fields >> tick) {
        if (system_ticks > std::numeric_limits<std::uint64_t>::max() - tick) {
            system_ticks = std::numeric_limits<std::uint64_t>::max();
            break;
        }
        system_ticks += tick;
    }
    if (system_ticks == 0U) {
        return std::nullopt;
    }
    return ProcessSample{values[11U] + values[12U], system_ticks};
}

std::optional<ProcessIoSample> read_process_io(const std::uint64_t pid) {
    std::ifstream input("/proc/" + std::to_string(pid) + "/io");
    if (!input) {
        return std::nullopt;
    }
    ProcessIoSample sample;
    std::string key;
    std::uint64_t value = 0U;
    bool have_read = false;
    bool have_write = false;
    while (input >> key >> value) {
        if (key == "read_bytes:") {
            sample.read_bytes = value;
            have_read = true;
        } else if (key == "write_bytes:") {
            sample.write_bytes = value;
            have_write = true;
        }
    }
    return have_read && have_write ? std::optional(sample) : std::nullopt;
}

void update_rolling_history(std::deque<HistorySample>& history,
                            const Clock::time_point now,
                            const std::uint64_t updates,
                            const std::uint64_t tokens) {
    if (!history.empty() &&
        (updates < history.back().total_updates || tokens < history.back().total_tokens)) {
        // A new trainer or a reset checkpoint can move counters backwards.
        // Do not combine two runs into one misleading average.
        history.clear();
    }
    history.push_back(HistorySample{now, updates, tokens});
    constexpr auto rolling_window = std::chrono::hours(1);
    while (!history.empty() && now - history.front().observed_at > rolling_window) {
        history.pop_front();
    }
}

struct RollingMetrics final {
    double observed_seconds{0.0};
    std::uint64_t updates{0U};
    std::uint64_t tokens{0U};
    double tokens_per_update{0.0};
    double tokens_per_second{0.0};
};

RollingMetrics rolling_metrics(const std::deque<HistorySample>& history) {
    RollingMetrics metrics;
    if (history.empty()) {
        return metrics;
    }
    const HistorySample& first = history.front();
    const HistorySample& last = history.back();
    metrics.observed_seconds = std::chrono::duration<double>(last.observed_at - first.observed_at).count();
    if (last.total_updates >= first.total_updates) {
        metrics.updates = last.total_updates - first.total_updates;
    }
    if (last.total_tokens >= first.total_tokens) {
        metrics.tokens = last.total_tokens - first.total_tokens;
    }
    if (metrics.updates > 0U) {
        metrics.tokens_per_update = static_cast<double>(metrics.tokens) /
                                    static_cast<double>(metrics.updates);
    }
    if (metrics.observed_seconds > 0.0) {
        metrics.tokens_per_second = static_cast<double>(metrics.tokens) /
                                    metrics.observed_seconds;
    }
    return metrics;
}

struct CycleMetrics final {
    double observed_seconds{0.0};
    double average_cycle_seconds{0.0};
    double average_pass_seconds{0.0};
    double average_loss{0.0};
    std::uint64_t updates{0U};
    std::size_t samples{0U};
    std::size_t timing_samples{0U};
};

CycleMetrics cycle_metrics_for_window(const std::vector<CycleRecord>& records,
                                      const std::time_t now) {
    CycleMetrics metrics;
    if (records.empty()) {
        return metrics;
    }
    constexpr std::time_t window_seconds = 60 * 60;
    // Use the newer of the wall clock and the newest log timestamp. This
    // keeps the dashboard useful when a mounted drive's log clock is a few
    // seconds ahead of the local clock.
    const std::time_t effective_now = std::max(now, records.back().timestamp);
    const std::time_t cutoff = effective_now > window_seconds ? effective_now - window_seconds : 0;
    std::vector<const CycleRecord*> window;
    for (const CycleRecord& record : records) {
        if (record.timestamp >= cutoff && record.timestamp <= effective_now) {
            window.push_back(&record);
        }
    }
    metrics.samples = window.size();
    if (window.size() < 2U) {
        if (window.size() == 1U) {
            metrics.average_loss = window.front()->loss;
        }
        return metrics;
    }
    metrics.observed_seconds = static_cast<double>(window.back()->timestamp - window.front()->timestamp);
    if (window.back()->total_updates >= window.front()->total_updates) {
        metrics.updates = window.back()->total_updates - window.front()->total_updates;
    }
    double cycle_total = 0.0;
    double pass_total = 0.0;
    std::size_t loss_count = 0U;
    for (std::size_t index = 0U; index < window.size(); ++index) {
        metrics.average_loss += window[index]->loss;
        ++loss_count;
        if (index == 0U || window[index]->timestamp < window[index - 1U]->timestamp) {
            continue;
        }
        const double elapsed = static_cast<double>(window[index]->timestamp -
                                                   window[index - 1U]->timestamp);
        cycle_total += elapsed;
        ++metrics.timing_samples;
        pass_total += elapsed / static_cast<double>(
            std::max<std::uint64_t>(1U, window[index]->cycle_updates));
    }
    if (loss_count > 0U) {
        metrics.average_loss /= static_cast<double>(loss_count);
    }
    if (metrics.timing_samples > 0U) {
        metrics.average_cycle_seconds = cycle_total /
                                        static_cast<double>(metrics.timing_samples);
        metrics.average_pass_seconds = pass_total /
                                       static_cast<double>(metrics.timing_samples);
    }
    return metrics;
}

std::string bounded_name(const std::string& name, const std::size_t width) {
    if (name.size() <= width) {
        return name;
    }
    if (width < 4U) {
        return name.substr(0U, width);
    }
    return name.substr(0U, width - 3U) + "...";
}

std::size_t terminal_columns() {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    winsize window_size{};
    if (::isatty(STDOUT_FILENO) != 0 &&
        ::ioctl(STDOUT_FILENO, TIOCGWINSZ, &window_size) == 0 &&
        window_size.ws_col > 0U) {
        return static_cast<std::size_t>(window_size.ws_col);
    }
#endif
    return 80U;
}

std::string bounded_field(const std::string_view label, const std::string_view value,
                          const std::size_t width) {
    // Both components are clipped before padding. A long path or status text
    // therefore cannot bleed into the neighbour column.
    if (width == 0U) {
        return {};
    }
    constexpr std::size_t kMinimumValueWidth = 4U;
    const std::size_t label_budget = width > kMinimumValueWidth + 3U
                                         ? std::min<std::size_t>(15U, width - kMinimumValueWidth - 3U)
                                         : 0U;
    const std::string short_label = bounded_name(std::string(label), label_budget);
    std::string field = short_label.empty() ? std::string{} : short_label + ": ";
    const std::size_t value_width = width > field.size() ? width - field.size() : 0U;
    field += bounded_name(std::string(value), value_width);
    if (field.size() < width) {
        field.append(width - field.size(), ' ');
    }
    return bounded_name(field, width);
}

std::string two_column_row(const std::string_view left_label, const std::string_view left_value,
                           const std::string_view right_label, const std::string_view right_value,
                           const std::size_t frame_width) {
    constexpr std::size_t kIndent = 4U;
    constexpr std::size_t kSeparatorWidth = 3U;  // " | "
    const std::size_t usable = frame_width > kIndent + kSeparatorWidth
                                   ? frame_width - kIndent - kSeparatorWidth
                                   : 0U;
    const std::size_t left_width = usable / 2U;
    const std::size_t right_width = usable - left_width;
    return std::string(kIndent, ' ') +
           bounded_field(left_label, left_value, left_width) + " | " +
           bounded_field(right_label, right_value, right_width);
}

std::string monitor_rule(const std::size_t frame_width) {
    return "  +" + std::string(frame_width, '-') + "+";
}

std::string sensor_table_row(const std::string& name, const std::string& value,
                             const std::string& unit, const std::size_t frame_width) {
    // Reserve the numeric and unit cells first.  The sensor name is the only
    // flexible column, so it is clipped rather than allowing a narrow SSH
    // terminal to wrap the table into an unreadable shape.
    const std::size_t name_width = frame_width > 20U ? frame_width - 20U : 8U;
    std::ostringstream row;
    row << "  " << std::left << std::setw(static_cast<int>(name_width))
        << bounded_name(name, name_width)
        << std::right << std::setw(12) << value << "  " << std::setw(4) << unit;
    return row.str();
}

std::uint64_t process_memory_kib(const std::uint64_t pid, const std::string_view key) {
    std::ifstream input("/proc/" + std::to_string(pid) + "/status");
    std::string line;
    const std::string wanted = std::string(key) + ":";
    while (std::getline(input, line)) {
        if (line.rfind(wanted, 0U) == 0U) {
            std::istringstream fields(line.substr(wanted.size()));
            std::uint64_t value = 0U;
            fields >> value;
            return value;
        }
    }
    return 0U;
}

std::uint64_t available_memory_kib() {
    std::ifstream input("/proc/meminfo");
    std::string key;
    std::uint64_t value = 0U;
    std::string unit;
    while (input >> key >> value >> unit) {
        if (key == "MemAvailable:") {
            return value;
        }
    }
    return 0U;
}

fs::path active_run_directory() {
    const std::string explicit_root = env_value("AGENTARI_MONITOR_RUN_DIRECTORY");
    if (!explicit_root.empty()) {
        return explicit_root;
    }
    const std::string training_root = env_value("AGENTARI_TRAIN_RUN_ROOT");
    if (!training_root.empty()) {
        return training_root;
    }
    fs::path project_root = env_value("AGENTARI_PROJECT_ROOT");
#ifdef AGENTARI_PROJECT_SOURCE_DIR
    if (project_root.empty()) {
        project_root = AGENTARI_PROJECT_SOURCE_DIR;
    }
#endif
    if (!project_root.empty()) {
        std::ifstream active(project_root / "data/training-control/active-run.env");
        std::string line;
        std::string run_root;
        std::uint64_t pid = 0U;
        while (std::getline(active, line)) {
            if (line.rfind("run_root=", 0U) == 0U) {
                run_root = line.substr(9U);
            } else if (line.rfind("pid=", 0U) == 0U) {
                pid = parse_u64(line.substr(4U)).value_or(0U);
            }
        }
        if (!run_root.empty() && pid != 0U) {
            std::ifstream command_line("/proc/" + std::to_string(pid) + "/cmdline",
                                       std::ios::binary);
            const std::string command((std::istreambuf_iterator<char>(command_line)),
                                      std::istreambuf_iterator<char>());
            if (command.find("agentari-trainer") != std::string::npos) {
                return run_root;
            }
        }
    }
    const char* user_id = std::getenv("UID");
    return std::filesystem::path("/dev/shm") /
           (std::string("agentari-") + (user_id == nullptr ? "0" : user_id)) /
           "dense-750m-16k-512";
}

void print_usage(const char* program) {
    std::cout << "Usage: " << program << " [options]\n"
              << "  --run-directory PATH  Trainer run directory to inspect\n"
              << "  --status PATH         Explicit trainer.status path\n"
              << "  --log PATH            Explicit trainer.log path\n"
              << "  --pid PID             Trainer PID (default: status pid)\n"
              << "  --interval-ms N       Refresh interval (default: 1000)\n"
              << "  --no-color            Disable ANSI colors\n"
              << "  --once                Print one frame and exit\n"
              << "\nInteractive controls (TTY): S=start, X=stop, Q=quit monitor, Ctrl-C=quit monitor.\n";
}

bool parse_arguments(const int argc, char** argv, Options& options) {
    options.color = true;
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    options.color = ::isatty(STDOUT_FILENO) != 0;
    options.terminal_control = ::isatty(STDOUT_FILENO) != 0;
#endif
    options.run_directory = active_run_directory();
    for (int index = 1; index < argc; ++index) {
        const std::string_view argument(argv[index]);
        const auto next = [&](const std::string_view name) -> std::string {
            if (index + 1 >= argc) {
                throw std::invalid_argument(std::string(name) + " requires a value");
            }
            ++index;
            return argv[index];
        };
        if (argument == "--help" || argument == "-h") {
            print_usage(argv[0]);
            return false;
        }
        if (argument == "--no-color") {
            options.color = false;
        } else if (argument == "--once") {
            options.once = true;
        } else if (argument == "--run-directory") {
            options.run_directory = next(argument);
        } else if (argument == "--status") {
            options.status_path = next(argument);
        } else if (argument == "--log") {
            options.log_path = next(argument);
        } else if (argument == "--pid") {
            options.pid = parse_u64(next(argument)).value_or(0U);
        } else if (argument == "--interval-ms") {
            options.interval_ms = parse_u64(next(argument)).value_or(0U);
        } else {
            throw std::invalid_argument("unknown option: " + std::string(argument));
        }
    }
    if (options.status_path.empty()) {
        options.status_path = options.run_directory / "trainer.status";
    }
    if (options.log_path.empty()) {
        options.log_path = options.run_directory / "trainer.log";
    }
    if (options.interval_ms == 0U) {
        throw std::invalid_argument("--interval-ms must be positive");
    }
    return true;
}

void print_frame(const Options& options, MonitorState& monitor,
                 const std::string_view command_message) {
    const Status status = read_status(options.status_path);
    const std::uint64_t pid = options.pid != 0U ? options.pid : status_u64(status, "pid");
    const std::uint64_t updates = status_u64(status, "total_updates");
    const std::uint64_t tokens = status_u64(status, "total_training_tokens");
    const auto observed_now = Clock::now();
    update_rolling_history(monitor.rolling_history, observed_now, updates, tokens);
    const auto process = pid == 0U ? std::nullopt : read_process_sample(pid);
    double cpu_percent = 0.0;
    if (process.has_value() && monitor.have_previous_process) {
        const std::uint64_t process_delta = process->process_ticks >= monitor.previous_process.process_ticks
                                                 ? process->process_ticks - monitor.previous_process.process_ticks
                                                 : 0U;
        const std::uint64_t system_delta = process->system_ticks >= monitor.previous_process.system_ticks
                                               ? process->system_ticks - monitor.previous_process.system_ticks
                                               : 0U;
        const unsigned int cpu_count = std::max(1U, std::thread::hardware_concurrency());
        if (system_delta > 0U) {
            cpu_percent = static_cast<double>(process_delta) / static_cast<double>(system_delta) *
                          static_cast<double>(cpu_count) * 100.0;
        }
    }
    if (process.has_value()) {
        monitor.previous_process = *process;
        monitor.have_previous_process = true;
    }

    double read_bandwidth = -1.0;
    double write_bandwidth = -1.0;
    const auto process_io = pid == 0U ? std::nullopt : read_process_io(pid);
    if (process_io.has_value()) {
        const auto now = Clock::now();
        if (monitor.have_previous_io && now > monitor.previous_io_time) {
            const double seconds = std::chrono::duration<double>(now - monitor.previous_io_time).count();
            if (seconds > 0.0) {
                if (process_io->read_bytes >= monitor.previous_io.read_bytes) {
                    read_bandwidth = static_cast<double>(process_io->read_bytes -
                                                         monitor.previous_io.read_bytes) /
                                     seconds;
                }
                if (process_io->write_bytes >= monitor.previous_io.write_bytes) {
                    write_bandwidth = static_cast<double>(process_io->write_bytes -
                                                          monitor.previous_io.write_bytes) /
                                      seconds;
                }
            }
        }
        monitor.previous_io = *process_io;
        monitor.previous_io_time = now;
        monitor.have_previous_io = true;
    } else {
        monitor.have_previous_io = false;
    }

    const std::vector<CycleRecord> records = read_recent_cycles(options.log_path);
    const CycleMetrics cycle_metrics = cycle_metrics_for_window(records, std::time(nullptr));
    const RollingMetrics rolling = rolling_metrics(monitor.rolling_history);
    double log_updates_per_second = 0.0;
    if (cycle_metrics.observed_seconds > 0.0) {
        log_updates_per_second = static_cast<double>(cycle_metrics.updates) /
                                 cycle_metrics.observed_seconds;
    }
    const double last_loss = records.empty() ? status_double(status, "loss")
                                             : records.back().loss;
    const std::string profile = status_value(
        status, "profile", options.run_directory.filename().string());
    const double reported_update_rate = status_double(status, "updates_per_hour") / 3600.0;
    const double rolling_update_rate = rolling.observed_seconds > 0.0
                                           ? static_cast<double>(rolling.updates) /
                                             rolling.observed_seconds
                                           : 0.0;
    const double update_rate = reported_update_rate > 0.0
                                   ? reported_update_rate
                                   : (rolling_update_rate > 0.0 ? rolling_update_rate
                                                                : log_updates_per_second);
    const double token_rate = status_double(status, "tokens_per_second") > 0.0
                                  ? status_double(status, "tokens_per_second")
                                  : rolling.tokens_per_second;
    std::string state = status_value(status, "state", "stopped");
    if (state == "running" && !process.has_value()) {
        state = "stopped (stale status)";
    }
    const auto validation_loss = status_optional_double(status, "validation_loss");
    const auto gradient_norm = status_optional_double(status, "gradient_norm");
    const auto learning_rate = status_optional_double(status, "learning_rate");
    const auto mean_update_ms = status_optional_double(status, "mean_update_ms");
    const auto optimizer_io_per_token =
        status_optional_double(status, "optimizer_io_bytes_per_token");

    // Move to the top and erase only the old frame. The alternate buffer and
    // one frame-sized flush avoid the visible clear/redraw flicker.
    if (options.terminal_control) {
        std::cout << "\033[H\033[J";
    }
    const std::size_t columns = terminal_columns();
    // Leave the final terminal cell unused. Several terminal emulators wrap
    // immediately after writing their last column, which would make an
    // otherwise bounded frame appear to flicker or overflow.
    const std::size_t usable_columns = columns > 5U ? columns - 5U : 36U;
    const std::size_t frame_width = std::clamp<std::size_t>(usable_columns, 36U, 116U);
    std::ostringstream frame;
    frame << color(options, "95;1", "   .  +  .     o  .  +     .  *  .") << '\n'
          << color(options, "96;1", " .  A G E N T A R I   M O N I T O R  .") << '\n'
          << color(options, "93;1", "   *  .  o     +  .  *     o  .  +") << '\n'
          << color(options, "90", monitor_rule(frame_width)) << '\n';

    const auto paired = [&](const std::string_view left_label, const std::string& left_value,
                            const std::string_view right_label, const std::string& right_value) {
        frame << two_column_row(left_label, left_value, right_label, right_value, frame_width) << '\n';
    };

    frame << color(options, "95;1", "  TRAINING") << '\n';
    paired("state", state, "pid", std::to_string(pid));
    paired("profile", profile, "cycle", status_value(status, "cycle"));
    paired("updates", std::to_string(updates), "update rate", format_rate(update_rate, "updates/s"));
    paired("tokens", std::to_string(tokens), "process tokens", status_value(status, "process_training_tokens", "-"));
    paired("token rate", format_rate(token_rate, "tokens/s"), "last loss", format_rate(last_loss, ""));
    paired("validation", validation_loss.has_value() && *validation_loss >= 0.0 ? format_rate(*validation_loss, "") : "-",
           "gradient norm", gradient_norm.has_value() ? format_rate(*gradient_norm, "") : "-");
    paired("learning rate", learning_rate.has_value() ? format_rate(*learning_rate, "") : "-",
           "mean update", mean_update_ms.has_value() && *mean_update_ms >= 0.0 ? format_duration(*mean_update_ms / 1000.0) : "-");
    paired("optimizer I/O", optimizer_io_per_token.has_value() && *optimizer_io_per_token >= 0.0
                                ? format_rate(*optimizer_io_per_token, "bytes/token") : "-",
           "source", status_value(status, "source", "-"));

    frame << color(options, "96;1", "  ROLLING WINDOW (PAST HOUR)") << '\n';
    paired("status view", monitor.rolling_history.empty() ? "-" : format_duration(rolling.observed_seconds),
           "updates seen", std::to_string(rolling.updates));
    paired("tokens seen", std::to_string(rolling.tokens),
           "avg tokens/update", rolling.updates == 0U ? "-" : format_rate(rolling.tokens_per_update, "tokens"));
    paired("avg tokens/sec", rolling.observed_seconds <= 0.0 ? "-" : format_rate(rolling.tokens_per_second, "tokens/s"),
           "avg cycle time", cycle_metrics.timing_samples == 0U ? "-" : format_duration(cycle_metrics.average_cycle_seconds));
    paired("avg pass time", cycle_metrics.timing_samples == 0U ? "-" : format_duration(cycle_metrics.average_pass_seconds),
           "log updates", std::to_string(cycle_metrics.updates));
    paired("log samples", std::to_string(cycle_metrics.samples), "", "");

    const std::uint64_t rss = process_memory_kib(pid, "VmRSS");
    const std::uint64_t hwm = process_memory_kib(pid, "VmHWM");
    const std::uint64_t available = available_memory_kib();
    std::ostringstream cpu_text;
    cpu_text << std::fixed << std::setprecision(1) << cpu_percent << '%';
    frame << color(options, "92;1", "  RESOURCES / BANDWIDTH") << '\n';
    paired("cpu", cpu_text.str(), "rss", format_bytes(rss * 1024U));
    paired("peak rss", format_bytes(hwm * 1024U), "available", format_bytes(available * 1024U));
    paired("disk read", read_bandwidth < 0.0 ? "-" : format_rate(read_bandwidth / (1024.0 * 1024.0), "MiB/s"),
           "disk write", write_bandwidth < 0.0 ? "-" : format_rate(write_bandwidth / (1024.0 * 1024.0), "MiB/s"));

    const std::vector<Sensor> sensors = read_sensors();
    const std::vector<Sensor> rapl = read_rapl_power(monitor.energy_state);
    double maximum_temperature = -std::numeric_limits<double>::infinity();
    for (const Sensor& sensor : sensors) {
        if (sensor.unit == "C" && std::isfinite(sensor.value)) {
            maximum_temperature = std::max(maximum_temperature, sensor.value);
        }
    }
    std::string maximum_temperature_text = "not exposed";
    if (std::isfinite(maximum_temperature)) {
        std::ostringstream value;
        value << std::fixed << std::setprecision(1) << maximum_temperature;
        maximum_temperature_text = value.str();
    }
    frame << color(options, "93;1", "  THERMAL / POWER SENSORS") << '\n'
          << color(options, "93;1", sensor_table_row("MAX SENSOR TEMP",
                                                       maximum_temperature_text,
                                                       std::isfinite(maximum_temperature) ? "C" : "",
                                                       frame_width))
          << '\n'
          << color(options, "93", sensor_table_row("SENSOR", "VALUE", "UNIT", frame_width)) << '\n'
          << color(options, "93", "  " + std::string(frame_width, '-')) << '\n';
    bool power_sensor_found = false;
    for (const Sensor& sensor : sensors) {
        std::ostringstream value;
        value << std::fixed << std::setprecision(1) << sensor.value;
        frame << color(options, "93", sensor_table_row(sensor.name, value.str(), sensor.unit, frame_width)) << '\n';
        power_sensor_found = power_sensor_found || sensor.unit == "W";
    }
    for (const Sensor& sensor : rapl) {
        std::ostringstream value;
        value << std::fixed << std::setprecision(1) << sensor.value;
        frame << color(options, "93", sensor_table_row(sensor.name, value.str(), sensor.unit, frame_width)) << '\n';
        power_sensor_found = true;
    }
    if (sensors.empty() && rapl.empty()) {
        frame << color(options, "93", sensor_table_row("no sensors exposed", "-", "", frame_width)) << '\n';
    } else if (!power_sensor_found) {
        frame << color(options, "93", sensor_table_row("power sensors", "not exposed", "", frame_width)) << '\n';
    }

    frame << color(options, "94;1", "  RECENT / COMMANDS") << '\n';
    paired("log samples", std::to_string(records.size()), "log path", options.log_path.string());
    paired("status", status_value(status, "message", "waiting"), "command", std::string(command_message));
    frame << color(options, "90", "  S=start  X=stop  Q=quit  Ctrl-C=quit") << '\n'
          << color(options, "90", monitor_rule(frame_width));
    std::cout << frame.str() << std::flush;
}

void signal_handler(int) { stop_requested.store(true, std::memory_order_release); }

}  // namespace

int main(const int argc, char** argv) {
    Options options;
    try {
        if (!parse_arguments(argc, argv, options)) {
            return 0;
        }
        std::signal(SIGINT, signal_handler);
        std::signal(SIGTERM, signal_handler);
        MonitorState monitor;
        TerminalInput terminal_input;
        TerminalDisplay terminal_display(options.terminal_control);
        std::string command_message = "training continues; monitor is read-only until a key is pressed";
        do {
            print_frame(options, monitor, command_message);
            if (options.once || stop_requested.load(std::memory_order_acquire)) {
                break;
            }
            const auto deadline = Clock::now() + std::chrono::milliseconds(options.interval_ms);
            while (!stop_requested.load(std::memory_order_acquire) && Clock::now() < deadline) {
                const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
                    deadline - Clock::now()).count();
                const auto key = terminal_input.read_key(
                    static_cast<int>(std::clamp<std::int64_t>(remaining, 1, 100)));
                if (!key.has_value()) {
                    continue;
                }
                const char command = static_cast<char>(std::tolower(
                    static_cast<unsigned char>(*key)));
                if (command == 'q') {
                    stop_requested.store(true, std::memory_order_release);
                    command_message = "monitor exiting; training continues";
                } else if (command == 's') {
                    const int result = invoke_control_command("AGENTARI_MONITOR_START_COMMAND",
                                                              "agentari-train-start");
                    command_message = result == 0 ? "start command sent"
                                                  : "start command returned an error";
                } else if (command == 'x') {
                    const int result = invoke_control_command("AGENTARI_MONITOR_STOP_COMMAND",
                                                              "agentari-train-stop");
                    command_message = result == 0 ? "cooperative stop command sent"
                                                  : "stop command returned an error";
                }
                if (stop_requested.load(std::memory_order_acquire)) {
                    break;
                }
            }
        } while (!stop_requested.load(std::memory_order_acquire));
        if (options.color) {
            std::cout << '\n';
        }
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "agentari-monitor: " << exception.what() << '\n';
        return 2;
    }
}
