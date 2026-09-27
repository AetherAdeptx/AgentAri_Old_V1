#include "agentari/ByteLanguageModel.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

namespace agentari::nn {

namespace {

bool is_utf8_continuation(const unsigned char value) noexcept {
    return (value & 0xC0U) == 0x80U;
}

std::size_t valid_utf8_length(const std::string& value, const std::size_t index) noexcept {
    const unsigned char first = static_cast<unsigned char>(value[index]);
    if (first < 0x80U) {
        return 1U;
    }
    std::size_t length = 0U;
    unsigned char minimum_second = 0x80U;
    unsigned char maximum_second = 0xBFU;
    if (first >= 0xC2U && first <= 0xDFU) {
        length = 2U;
    } else if (first == 0xE0U) {
        length = 3U;
        minimum_second = 0xA0U;
    } else if (first >= 0xE1U && first <= 0xECU) {
        length = 3U;
    } else if (first == 0xEDU) {
        length = 3U;
        maximum_second = 0x9FU;
    } else if (first >= 0xEEU && first <= 0xEFU) {
        length = 3U;
    } else if (first == 0xF0U) {
        length = 4U;
        minimum_second = 0x90U;
    } else if (first >= 0xF1U && first <= 0xF3U) {
        length = 4U;
    } else if (first == 0xF4U) {
        length = 4U;
        maximum_second = 0x8FU;
    } else {
        return 0U;
    }
    if (index + length > value.size()) {
        return 0U;
    }
    const unsigned char second = static_cast<unsigned char>(value[index + 1U]);
    if (second < minimum_second || second > maximum_second) {
        return 0U;
    }
    for (std::size_t offset = 2U; offset < length; ++offset) {
        if (!is_utf8_continuation(static_cast<unsigned char>(value[index + offset]))) {
            return 0U;
        }
    }
    return length;
}

void append_byte_escape(std::string& output, const unsigned char value) {
    constexpr char hex[] = "0123456789abcdef";
    output.append("\\x");
    output.push_back(hex[value >> 4U]);
    output.push_back(hex[value & 0x0FU]);
}

std::string display_safe_bytes(const std::vector<std::size_t>& tokens,
                               const std::size_t begin) {
    if (begin >= tokens.size()) {
        return {};
    }
    std::string raw;
    raw.reserve(tokens.size() - begin);
    for (std::size_t index = begin; index < tokens.size(); ++index) {
        raw.push_back(static_cast<char>(static_cast<unsigned char>(tokens[index])));
    }

    std::string display;
    display.reserve(raw.size());
    for (std::size_t index = 0U; index < raw.size();) {
        const unsigned char value = static_cast<unsigned char>(raw[index]);
        if (value >= 32U && value < 127U) {
            display.push_back(static_cast<char>(value));
            ++index;
        } else if (value == '\n' || value == '\r' || value == '\t') {
            display.push_back(static_cast<char>(value));
            ++index;
        } else if (value >= 128U) {
            const std::size_t length = valid_utf8_length(raw, index);
            if (length == 0U) {
                append_byte_escape(display, value);
                ++index;
            } else {
                display.append(raw, index, length);
                index += length;
            }
        } else {
            append_byte_escape(display, value);
            ++index;
        }
    }
    return display;
}

}  // namespace

ByteLanguageModel::ByteLanguageModel()
    : ByteLanguageModel(default_model_config(), default_trainer_config()) {}

ByteLanguageModel::ByteLanguageModel(TransformerConfig model_config,
                                     TrainerConfig trainer_config)
    : model_(std::move(model_config)),
      trainer_(model_, std::move(trainer_config)) {}

TransformerConfig ByteLanguageModel::default_model_config() {
    TransformerConfig config;
    config.vocabulary_size = 256U;
    config.maximum_sequence_length = 128U;
    config.model_dimension = 64U;
    config.layer_count = 2U;
    config.attention_head_count = 4U;
    config.key_value_head_count = 2U;
    config.feed_forward_dimension = 256U;
    config.seed = 0xB17E'B17E'0000'0001ULL;
    return config;
}

TrainerConfig ByteLanguageModel::default_trainer_config() {
    TrainerConfig config;
    config.batch_size = 4U;
    config.maximum_sequence_length = 128U;
    config.window_stride = 64U;
    config.learning_rate = 5.0e-4F;
    config.minimum_learning_rate = 1.0e-5F;
    config.warmup_updates = 10U;
    config.decay_updates = 0U;
    config.gradient_clip_norm = 1.0F;
    config.weight_decay = 0.01F;
    return config;
}

std::vector<std::size_t> ByteLanguageModel::read_bytes(
    const std::filesystem::path& path,
    const std::size_t maximum_bytes,
    std::size_t& bytes_read,
    std::mt19937_64* random) {
    if (maximum_bytes < 2U) {
        throw std::invalid_argument("maximum training bytes per file must be at least two");
    }
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("could not open training source: " + path.string());
    }
    input.seekg(0, std::ios::end);
    const std::streamoff file_size = input.tellg();
    if (file_size < 0) {
        throw std::runtime_error("could not determine training source size: " + path.string());
    }
    std::streamoff offset = 0;
    const auto maximum_bytes_offset = static_cast<std::uintmax_t>(maximum_bytes);
    const auto source_size = static_cast<std::uintmax_t>(file_size);
    if (random != nullptr && source_size > maximum_bytes_offset) {
        std::uniform_int_distribution<std::uintmax_t> distribution(
            0U, source_size - maximum_bytes_offset);
        offset = static_cast<std::streamoff>(distribution(*random));
    }
    input.seekg(offset, std::ios::beg);
    if (!input) {
        throw std::runtime_error("could not seek training source: " + path.string());
    }
    std::vector<std::size_t> tokens;
    tokens.reserve(maximum_bytes);
    char value = '\0';
    while (tokens.size() < maximum_bytes && input.get(value)) {
        tokens.push_back(static_cast<std::size_t>(
            static_cast<unsigned char>(value)));
    }
    bytes_read = tokens.size();
    return tokens;
}

ByteTrainingReport ByteLanguageModel::train(const ByteTrainingConfig& config,
                                            std::atomic_bool& stop_requested) {
    if (config.source_files.empty()) {
        throw std::invalid_argument("byte training requires at least one source file");
    }
    if (config.maximum_updates == 0U || config.epochs == 0U) {
        throw std::invalid_argument("byte training updates and epochs must be non-zero");
    }
    if (config.checkpoint_path.empty()) {
        throw std::invalid_argument("byte training requires a checkpoint path");
    }
    const auto started = std::chrono::steady_clock::now();
    const auto time_limit_reached = [&config, started]() {
        if (config.maximum_duration_seconds == 0U) {
            return false;
        }
        return std::chrono::duration_cast<std::chrono::seconds>(
                   std::chrono::steady_clock::now() - started)
                   .count() >= static_cast<std::int64_t>(config.maximum_duration_seconds);
    };

    TokenDataset dataset;
    ByteTrainingReport report;
    const std::uint64_t seed = config.random_seed == 0U
                                   ? static_cast<std::uint64_t>(
                                         std::chrono::steady_clock::now()
                                             .time_since_epoch()
                                             .count()) ^
                                         static_cast<std::uint64_t>(
                                             trainer_.optimizer_update_count() + 1U)
                                   : config.random_seed;
    std::mt19937_64 random(seed);
    std::mt19937_64* random_source = config.randomize_source_offsets ? &random : nullptr;
    for (const std::filesystem::path& path : config.source_files) {
        std::size_t bytes_read = 0U;
        std::vector<std::size_t> tokens = read_bytes(
            path, config.maximum_bytes_per_file, bytes_read, random_source);
        if (report.source_bytes > std::numeric_limits<std::size_t>::max() - bytes_read) {
            throw std::overflow_error("byte training source byte count overflow");
        }
        report.source_bytes += bytes_read;
        if (tokens.size() >= 2U) {
            dataset.add_record(std::move(tokens));
        }
    }
    if (dataset.record_count() == 0U) {
        throw std::runtime_error("training sources did not contain enough bytes");
    }

    std::vector<TrainingExample> examples = dataset.make_windows(
        trainer_.config().maximum_sequence_length,
        trainer_.config().window_stride,
        config.maximum_windows_per_file);
    if (examples.empty()) {
        throw std::runtime_error("training sources did not produce any byte windows");
    }

    double loss_total = 0.0;
    std::size_t completed_epochs = 0U;
    for (std::size_t epoch = 0U; epoch < config.epochs &&
                                  report.optimizer_updates < config.maximum_updates;
         ++epoch) {
        if (config.shuffle_training_windows) {
            std::shuffle(examples.begin(), examples.end(), random);
        }
        for (std::size_t begin = 0U;
             begin < examples.size() && report.optimizer_updates < config.maximum_updates;) {
            if (stop_requested.load(std::memory_order_acquire)) {
                report.stopped = true;
                break;
            }
            if (time_limit_reached()) {
                report.stopped = true;
                report.timed_out = true;
                break;
            }
            const std::size_t batch_count = std::min(
                examples.size() - begin, trainer_.config().batch_size);
            const std::size_t end = begin + batch_count;
            const TrainingMetrics metrics = trainer_.train_batch(
                std::span<const TrainingExample>(
                    examples.data() + static_cast<std::ptrdiff_t>(begin), end - begin));
            ++report.optimizer_updates;
            if (report.example_count > std::numeric_limits<std::size_t>::max() -
                                           metrics.example_count ||
                report.token_count > std::numeric_limits<std::size_t>::max() -
                                          metrics.token_count) {
                throw std::overflow_error("byte training metric count overflow");
            }
            report.example_count += metrics.example_count;
            report.token_count += metrics.token_count;
            report.last_learning_rate = metrics.learning_rate;
            loss_total += static_cast<double>(metrics.mean_loss) *
                          static_cast<double>(metrics.example_count);
            if (!std::isfinite(loss_total)) {
                throw std::runtime_error("byte training loss became non-finite");
            }

            if (!config.checkpoint_path.empty() &&
                (config.checkpoint_every_updates > 0U &&
                 report.optimizer_updates % config.checkpoint_every_updates == 0U)) {
                trainer_.save_checkpoint(config.checkpoint_path);
            }
            if (stop_requested.load(std::memory_order_acquire)) {
                report.stopped = true;
                break;
            }
            if (time_limit_reached()) {
                report.stopped = true;
                report.timed_out = true;
                break;
            }
            begin = end;
        }
        if (report.stopped) {
            break;
        }
        ++completed_epochs;
    }

    if (!config.checkpoint_path.empty() && report.optimizer_updates > 0U) {
        trainer_.save_checkpoint(config.checkpoint_path);
    }
    if (report.example_count > 0U) {
        report.mean_loss = static_cast<float>(
            loss_total / static_cast<double>(report.example_count));
    }
    if (completed_epochs < config.epochs && !report.stopped &&
        report.optimizer_updates < config.maximum_updates) {
        report.stopped = true;
    }
    return report;
}

void ByteLanguageModel::save_checkpoint(const std::string& path) const {
    trainer_.save_checkpoint(path);
}

void ByteLanguageModel::load_checkpoint(const std::string& path) {
    trainer_.load_checkpoint(path);
}

std::string ByteLanguageModel::chat(const std::string_view prompt,
                                    const std::size_t maximum_new_tokens,
                                    const float temperature,
                                    const std::size_t top_k,
                                    const std::uint64_t seed,
                                    const float top_p,
                                    const float repetition_penalty) const {
    if (prompt.empty()) {
        throw std::invalid_argument("byte chat prompt must not be empty");
    }
    const std::size_t maximum_context = model_.config().maximum_sequence_length;
    const std::size_t prompt_limit = maximum_context > 1U ? maximum_context - 1U : 1U;
    const std::size_t begin = prompt.size() > prompt_limit
                                  ? prompt.size() - prompt_limit
                                  : 0U;
    std::vector<std::size_t> prompt_tokens;
    prompt_tokens.reserve(prompt.size() - begin);
    for (std::size_t index = begin; index < prompt.size(); ++index) {
        prompt_tokens.push_back(static_cast<std::size_t>(
            static_cast<unsigned char>(prompt[index])));
    }
    const GenerationConfig generation{
        .maximum_new_tokens = std::min(maximum_new_tokens,
                                       maximum_context - prompt_tokens.size()),
        .temperature = temperature,
        .top_k = top_k,
        .top_p = top_p,
        .repetition_penalty = repetition_penalty,
        .seed = seed,
    };
    const std::vector<std::size_t> result = model_.generate(prompt_tokens, generation);
    return display_safe_bytes(result, prompt_tokens.size());
}

std::size_t ByteLanguageModel::optimizer_update_count() const noexcept {
    return trainer_.optimizer_update_count();
}

std::size_t ByteLanguageModel::parameter_count() const noexcept {
    return model_.parameter_count();
}

const TransformerConfig& ByteLanguageModel::model_config() const noexcept {
    return model_.config();
}

const TrainerConfig& ByteLanguageModel::trainer_config() const noexcept {
    return trainer_.config();
}

}  // namespace agentari::nn
