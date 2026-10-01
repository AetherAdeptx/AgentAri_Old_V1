#pragma once

#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <string_view>

namespace agentari::config {

using Values = std::map<std::string, std::string>;

inline std::string_view trim(std::string_view value) noexcept {
    while (!value.empty() && (value.front() == ' ' || value.front() == '\t')) {
        value.remove_prefix(1U);
    }
    while (!value.empty() &&
           (value.back() == ' ' || value.back() == '\t' || value.back() == '\r')) {
        value.remove_suffix(1U);
    }
    return value;
}

inline bool load(const std::filesystem::path& path, Values& values, std::string& error) {
    std::ifstream input(path);
    if (!input) {
        if (!std::filesystem::exists(path)) {
            return true;
        }
        error = "could not open " + path.string();
        return false;
    }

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
            error = path.string() + ": line " + std::to_string(line_number) +
                    " needs key=value";
            return false;
        }
        const std::string key(trim(setting.substr(0U, equals)));
        const std::string value(trim(setting.substr(equals + 1U)));
        if (key.empty()) {
            error = path.string() + ": line " + std::to_string(line_number) +
                    " has an empty key";
            return false;
        }
        values[key] = value;
    }
    if (!input.eof() && input.fail()) {
        error = "could not read " + path.string();
        return false;
    }
    return true;
}

inline bool write(const std::filesystem::path& path,
                  const Values& values,
                  std::string& error) {
    std::error_code filesystem_error;
    std::filesystem::create_directories(path.parent_path(), filesystem_error);
    if (filesystem_error) {
        error = "could not create " + path.parent_path().string() + ": " +
                filesystem_error.message();
        return false;
    }

    const std::filesystem::path temporary = path.string() + ".tmp";
    {
        std::ofstream output(temporary, std::ios::trunc);
        if (!output) {
            error = "could not write " + temporary.string();
            return false;
        }
        output << "# AgentAri runtime persistence. CLI switches override these values.\n";
        for (const auto& [key, value] : values) {
            output << key << '=' << value << '\n';
        }
        output.flush();
        if (!output) {
            error = "could not flush " + temporary.string();
            return false;
        }
    }

    std::filesystem::rename(temporary, path, filesystem_error);
    if (filesystem_error) {
        filesystem_error.clear();
        std::filesystem::remove(path, filesystem_error);
        if (filesystem_error) {
            std::filesystem::remove(temporary);
            error = "could not replace " + path.string() + ": " +
                    filesystem_error.message();
            return false;
        }
        std::filesystem::rename(temporary, path, filesystem_error);
    }
    if (filesystem_error) {
        std::filesystem::remove(temporary);
        error = "could not install " + path.string() + ": " + filesystem_error.message();
        return false;
    }
    return true;
}

}  // namespace agentari::config
