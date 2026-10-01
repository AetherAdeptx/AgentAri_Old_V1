#include "agentari/ByteLanguageModel.hpp"
#include "agentari/Profiler.hpp"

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

std::string trim_chat_markers(std::string value) {
    static constexpr std::string_view stop_markers[] = {
        "<|im_end|>", "<|im_start|>", "<|trajectory_end|>",
    };
    std::size_t first = std::string::npos;
    for (const std::string_view marker : stop_markers) {
        first = std::min(first, value.find(marker));
    }
    if (first != std::string::npos) {
        value.resize(first);
    }
    return value;
}

TransformerConfig model_config_for_storage_mode(TransformerConfig config,
                                                const bool lazy_training) {
    if (lazy_training) {
        config.trainable_parameters = false;
    }
    return config;
}

}  // namespace

ByteLanguageModel::ByteLanguageModel()
    : ByteLanguageModel(default_model_config(), default_trainer_config()) {}

ByteLanguageModel::ByteLanguageModel(TransformerConfig model_config,
                                     TrainerConfig trainer_config,
                                     const bool lazy_training)
    : model_(model_config_for_storage_mode(std::move(model_config), lazy_training)),
      trainer_config_(std::move(trainer_config)),
      trainer_(),
      lazy_training_(lazy_training) {
    if (trainer_config_.maximum_sequence_length == 0U) {
        trainer_config_.maximum_sequence_length = model_.config().maximum_sequence_length;
    }
    if (lazy_training_) {
        for (Tensor* parameter : model_.parameters()) {
            if (parameter != nullptr) {
                parameter->set_requires_grad(false);
            }
        }
    }
    if (!lazy_training_) {
        trainer_ = std::make_unique<TransformerTrainer>(model_, trainer_config_);
    }
}

TransformerTrainer& ByteLanguageModel::ensure_trainer() {
    if (trainer_ == nullptr) {
        for (Tensor* parameter : model_.parameters()) {
            if (parameter != nullptr) {
                parameter->set_requires_grad(true);
            }
        }
        trainer_ = std::make_unique<TransformerTrainer>(model_, trainer_config_);
        if (!loaded_checkpoint_path_.empty()) {
            trainer_->load_checkpoint(loaded_checkpoint_path_);
        }
    }
    return *trainer_;
}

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

TransformerConfig ByteLanguageModel::model_config_for_profile(const std::string_view profile) {
    if (profile == "legacy") {
        return default_model_config();
    }
    if (profile == "context-512") {
        TransformerConfig config = default_model_config();
        config.maximum_sequence_length = 512U;
        config.model_dimension = 128U;
        config.layer_count = 4U;
        config.attention_head_count = 4U;
        config.key_value_head_count = 2U;
        config.feed_forward_dimension = 512U;
        config.seed = 0xA17E'2026'0000'0201ULL;
        return config;
    }
    if (profile == "long-context") {
        TransformerConfig config = default_model_config();
        config.maximum_sequence_length = 1024U;
        config.model_dimension = 128U;
        config.layer_count = 2U;
        config.attention_head_count = 4U;
        config.key_value_head_count = 2U;
        config.feed_forward_dimension = 384U;
        config.seed = 0xA17E'2026'0000'0401ULL;
        return config;
    }
    if (profile == "ambitious") {
        TransformerConfig config = default_model_config();
        config.maximum_sequence_length = 2048U;
        config.model_dimension = 256U;
        config.layer_count = 6U;
        config.attention_head_count = 8U;
        config.key_value_head_count = 2U;
        config.feed_forward_dimension = 1024U;
        config.seed = 0xA17E'2026'0000'0801ULL;
        return config;
    }
    if (profile == "dense-500m-12k") {
        TransformerConfig config = default_model_config();
        config.maximum_sequence_length = 12U * 1024U;
        config.model_dimension = 1536U;
        config.layer_count = 25U;
        config.attention_head_count = 24U;
        config.key_value_head_count = 6U;
        config.feed_forward_dimension = 3072U;
        config.rope_theta = 500'000.0F;
        config.qk_normalization = true;
        config.activation_checkpointing = true;
        config.seed = 0xA17E'2026'0000'5120ULL;
        return config;
    }
    if (profile == "dense-500m-16k") {
        TransformerConfig config = default_model_config();
        config.maximum_sequence_length = 16U * 1024U;
        config.model_dimension = 1536U;
        config.layer_count = 25U;
        config.attention_head_count = 24U;
        config.key_value_head_count = 6U;
        config.feed_forward_dimension = 3072U;
        config.rope_theta = 500'000.0F;
        config.qk_normalization = true;
        config.activation_checkpointing = true;
        config.seed = 0xA17E'2026'0000'5160ULL;
        return config;
    }
    if (profile == "dense-700m-12k") {
        TransformerConfig config = default_model_config();
        // Same approximately 700M-parameter body as dense-700m-24k, with a
        // 12K context ceiling to keep exact FP32 training within this host's
        // practical memory envelope.
        config.maximum_sequence_length = 12U * 1024U;
        config.model_dimension = 1792U;
        config.layer_count = 26U;
        config.attention_head_count = 28U;
        config.key_value_head_count = 7U;
        config.feed_forward_dimension = 3584U;
        config.rope_theta = 500'000.0F;
        config.qk_normalization = true;
        config.activation_checkpointing = true;
        config.seed = 0xA17E'2026'0000'7120ULL;
        return config;
    }
    if (profile == "dense-700m-24k") {
        TransformerConfig config = default_model_config();
        config.maximum_sequence_length = 24U * 1024U;
        config.model_dimension = 1792U;
        config.layer_count = 26U;
        config.attention_head_count = 28U;
        config.key_value_head_count = 7U;
        config.feed_forward_dimension = 3584U;
        config.rope_theta = 1'000'000.0F;
        config.qk_normalization = true;
        config.activation_checkpointing = true;
        config.seed = 0xA17E'2026'0000'7240ULL;
        return config;
    }
    if (profile == "dense-750m-16k") {
        TransformerConfig config = default_model_config();
        // Approximately 750M parameters: 27 layers at width 1792 with a
        // 3648-wide SwiGLU feed-forward path. This is a distinct checkpoint
        // shape from both the 500M/16K and 700M/24K experiments.
        config.maximum_sequence_length = 16U * 1024U;
        config.model_dimension = 1792U;
        config.layer_count = 27U;
        config.attention_head_count = 28U;
        config.key_value_head_count = 7U;
        config.feed_forward_dimension = 3648U;
        config.rope_theta = 1'000'000.0F;
        config.qk_normalization = true;
        config.activation_checkpointing = true;
        config.seed = 0xA17E'2026'0000'7516ULL;
        return config;
    }
    if (profile == "dense-1b-24k") {
        TransformerConfig config = default_model_config();
        config.maximum_sequence_length = 24U * 1024U;
        config.model_dimension = 2048U;
        config.layer_count = 28U;
        config.attention_head_count = 32U;
        config.key_value_head_count = 8U;
        config.feed_forward_dimension = 4096U;
        config.rope_theta = 1'000'000.0F;
        config.qk_normalization = true;
        config.activation_checkpointing = true;
        config.seed = 0xA17E'2026'0001'2400ULL;
        return config;
    }
    throw std::invalid_argument("unknown byte-model profile: " + std::string(profile));
}

TrainerConfig ByteLanguageModel::trainer_config_for_profile(const std::string_view profile) {
    if (profile == "legacy") {
        return default_trainer_config();
    }
    if (profile == "context-512") {
        TrainerConfig config = default_trainer_config();
        config.batch_size = 1U;
        config.maximum_sequence_length = 512U;
        config.window_stride = 256U;
        config.learning_rate = 3.5e-4F;
        config.minimum_learning_rate = 1.0e-5F;
        config.warmup_updates = 25U;
        config.gradient_clip_norm = 0.9F;
        return config;
    }
    if (profile == "long-context") {
        TrainerConfig config = default_trainer_config();
        config.batch_size = 1U;
        config.maximum_sequence_length = 1024U;
        config.window_stride = 512U;
        config.learning_rate = 3.0e-4F;
        config.minimum_learning_rate = 1.0e-5F;
        config.warmup_updates = 25U;
        return config;
    }
    if (profile == "ambitious") {
        TrainerConfig config = default_trainer_config();
        config.batch_size = 1U;
        config.maximum_sequence_length = 2048U;
        config.window_stride = 1024U;
        config.learning_rate = 2.0e-4F;
        config.minimum_learning_rate = 5.0e-6F;
        config.warmup_updates = 100U;
        config.gradient_clip_norm = 0.75F;
        return config;
    }
    if (profile == "dense-500m-12k") {
        TrainerConfig config = default_trainer_config();
        // The model can address 12K tokens, but this from-scratch CPU trainer
        // accumulates four 256-token micro-sequences per optimizer update.
        // Examples are backpropagated one at a time, so this improves gradient
        // quality and amortizes the 0.5B-parameter AdamW pass without holding
        // four activation graphs in memory simultaneously.
        config.batch_size = 4U;
        config.maximum_sequence_length = 256U;
        config.window_stride = 256U;
        config.learning_rate = 1.0e-4F;
        config.minimum_learning_rate = 2.0e-6F;
        config.warmup_updates = 100U;
        config.gradient_clip_norm = 0.6F;
        return config;
    }
    if (profile == "dense-500m-16k") {
        TrainerConfig config = default_trainer_config();
        config.batch_size = 1U;
        config.maximum_sequence_length = 16U * 1024U;
        config.window_stride = 8U * 1024U;
        config.learning_rate = 5.0e-5F;
        config.minimum_learning_rate = 1.0e-6F;
        config.warmup_updates = 1'500U;
        config.gradient_clip_norm = 0.6F;
        return config;
    }
    if (profile == "dense-700m-12k") {
        TrainerConfig config = default_trainer_config();
        config.batch_size = 1U;
        config.maximum_sequence_length = 12U * 1024U;
        config.window_stride = 6U * 1024U;
        config.learning_rate = 4.0e-5F;
        config.minimum_learning_rate = 1.0e-6F;
        config.warmup_updates = 1'500U;
        config.gradient_clip_norm = 0.5F;
        return config;
    }
    if (profile == "dense-700m-24k") {
        TrainerConfig config = default_trainer_config();
        config.batch_size = 1U;
        config.maximum_sequence_length = 24U * 1024U;
        config.window_stride = 12U * 1024U;
        config.learning_rate = 4.0e-5F;
        config.minimum_learning_rate = 1.0e-6F;
        config.warmup_updates = 2'000U;
        config.gradient_clip_norm = 0.5F;
        return config;
    }
    if (profile == "dense-750m-16k") {
        TrainerConfig config = default_trainer_config();
        config.batch_size = 1U;
        config.maximum_sequence_length = 16U * 1024U;
        config.window_stride = 8U * 1024U;
        config.learning_rate = 4.0e-5F;
        config.minimum_learning_rate = 1.0e-6F;
        config.warmup_updates = 1'500U;
        config.gradient_clip_norm = 0.5F;
        return config;
    }
    if (profile == "dense-1b-24k") {
        TrainerConfig config = default_trainer_config();
        config.batch_size = 1U;
        config.maximum_sequence_length = 24U * 1024U;
        config.window_stride = 12U * 1024U;
        config.learning_rate = 3.0e-5F;
        config.minimum_learning_rate = 1.0e-6F;
        config.warmup_updates = 2'000U;
        config.gradient_clip_norm = 0.5F;
        return config;
    }
    throw std::invalid_argument("unknown byte-model profile: " + std::string(profile));
}

std::vector<std::uint8_t> ByteLanguageModel::read_bytes(
    const std::filesystem::path& path,
    const std::size_t maximum_bytes,
    std::size_t& bytes_read,
    std::mt19937_64* random) {
    profile::Scope profile_scope(profile::Event::corpus_read);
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
    if (maximum_bytes > static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max())) {
        throw std::overflow_error("training byte sample exceeds stream read range");
    }
    std::vector<std::uint8_t> tokens(maximum_bytes);
    input.read(reinterpret_cast<char*>(tokens.data()),
               static_cast<std::streamsize>(maximum_bytes));
    const std::streamsize received = input.gcount();
    if (received < 0 || (!input && !input.eof())) {
        throw std::runtime_error("could not read training source: " + path.string());
    }
    tokens.resize(static_cast<std::size_t>(received));
    bytes_read = tokens.size();
    return tokens;
}

ByteTrainingReport ByteLanguageModel::train(const ByteTrainingConfig& config,
                                            std::atomic_bool& stop_requested) {
    return train_impl(config, stop_requested, {});
}

ByteTrainingReport ByteLanguageModel::train_bytes(
    const std::span<const std::uint8_t> bytes,
    const ByteTrainingConfig& config,
    std::atomic_bool& stop_requested) {
    if (bytes.size() < 2U) {
        throw std::invalid_argument("in-memory byte training requires at least two bytes");
    }
    return train_impl(config, stop_requested, bytes);
}

ByteTrainingReport ByteLanguageModel::train_impl(
    const ByteTrainingConfig& config,
    std::atomic_bool& stop_requested,
    const std::span<const std::uint8_t> source_bytes) {
    TransformerTrainer& trainer = ensure_trainer();
    if (config.source_files.empty() && source_bytes.empty()) {
        throw std::invalid_argument("byte training requires at least one source file");
    }
    if (!config.source_files.empty() && !source_bytes.empty()) {
        throw std::invalid_argument("byte training accepts files or in-memory bytes, not both");
    }
    if (config.maximum_updates == 0U || config.epochs == 0U) {
        throw std::invalid_argument("byte training updates and epochs must be non-zero");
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

    ByteTrainingReport report;
    const std::uint64_t seed = config.random_seed == 0U
                                   ? static_cast<std::uint64_t>(
                                         std::chrono::steady_clock::now()
                                             .time_since_epoch()
                                             .count()) ^
                                         static_cast<std::uint64_t>(
                                             trainer.optimizer_update_count() + 1U)
                                   : config.random_seed;
    std::mt19937_64 random(seed);
    double loss_total = 0.0;
    std::size_t completed_epochs = 0U;
    const std::size_t sequence_length = trainer.config().maximum_sequence_length;
    const std::size_t stride = trainer.config().window_stride == 0U
                                   ? sequence_length
                                   : trainer.config().window_stride;
    const auto window_starts = [&](const std::size_t record_size) {
        std::vector<std::size_t> starts;
        if (record_size < 2U) {
            return starts;
        }
        const std::size_t width = sequence_length + 1U;
        std::size_t start = 0U;
        std::size_t windows = 0U;
        std::size_t last_end = 0U;
        while (start + 1U < record_size &&
               (config.maximum_windows_per_file == 0U ||
                windows < config.maximum_windows_per_file)) {
            const std::size_t available = record_size - start;
            const std::size_t end = start + std::min(available, width);
            if (end <= start + 1U) {
                break;
            }
            starts.push_back(start);
            ++windows;
            last_end = end;
            if (end == record_size) {
                break;
            }
            if (stride > std::numeric_limits<std::size_t>::max() - start) {
                throw std::overflow_error("byte training window stride overflow");
            }
            const std::size_t next_start = start + stride;
            if (next_start <= start) {
                throw std::overflow_error("byte training window stride overflow");
            }
            start = next_start;
        }
        if (last_end != record_size &&
            (config.maximum_windows_per_file == 0U ||
             windows < config.maximum_windows_per_file)) {
            const std::size_t final_start = record_size > width ? record_size - width : 0U;
            if (final_start != start || last_end == 0U) {
                starts.push_back(final_start);
            }
        }
        return starts;
    };

    const auto process_batch = [&](std::vector<TrainingExample>& batch) {
        if (batch.empty()) {
            return;
        }
        if (config.before_optimizer_update) {
            config.before_optimizer_update(stop_requested);
            if (stop_requested.load(std::memory_order_acquire)) {
                report.stopped = true;
                return;
            }
        }
        const TrainingMetrics metrics = trainer.train_batch(
            std::span<const TrainingExample>(batch.data(), batch.size()));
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
        report.last_gradient_norm = metrics.gradient_norm;
        loss_total += static_cast<double>(metrics.mean_loss) *
                      static_cast<double>(metrics.token_count);
        if (!std::isfinite(loss_total)) {
            throw std::runtime_error("byte training loss became non-finite");
        }
        if (!config.checkpoint_path.empty() &&
            config.checkpoint_every_updates > 0U &&
            report.optimizer_updates % config.checkpoint_every_updates == 0U) {
            trainer.save_checkpoint(config.checkpoint_path);
        }
        batch.clear();
    };

    for (std::size_t epoch = 0U; epoch < config.epochs &&
                                  report.optimizer_updates < config.maximum_updates;
         ++epoch) {
        const std::size_t source_count = source_bytes.empty() ? config.source_files.size() : 1U;
        for (std::size_t source_index = 0U; source_index < source_count; ++source_index) {
            if (stop_requested.load(std::memory_order_acquire) ||
                time_limit_reached() ||
                report.optimizer_updates >= config.maximum_updates) {
                report.timed_out = time_limit_reached();
                report.stopped = stop_requested.load(std::memory_order_acquire) ||
                                 report.timed_out;
                break;
            }
            std::size_t bytes_read = 0U;
            std::vector<std::uint8_t> owned_bytes;
            std::span<const std::uint8_t> bytes;
            if (source_bytes.empty()) {
                std::mt19937_64* random_source =
                    config.randomize_source_offsets ? &random : nullptr;
                owned_bytes = read_bytes(config.source_files[source_index],
                                         config.maximum_bytes_per_file,
                                         bytes_read, random_source);
                bytes = owned_bytes;
            } else {
                bytes = source_bytes;
                bytes_read = bytes.size();
            }
            if (epoch == 0U) {
                if (report.source_bytes > std::numeric_limits<std::size_t>::max() - bytes_read) {
                    throw std::overflow_error("byte training source byte count overflow");
                }
                report.source_bytes += bytes_read;
            }
            std::vector<std::size_t> starts = window_starts(bytes.size());
            if (config.shuffle_training_windows) {
                std::shuffle(starts.begin(), starts.end(), random);
            }
            std::vector<TrainingExample> batch;
            batch.reserve(trainer.config().batch_size);
            for (const std::size_t start : starts) {
                if (stop_requested.load(std::memory_order_acquire) ||
                    time_limit_reached() ||
                    report.optimizer_updates >= config.maximum_updates) {
                    report.timed_out = time_limit_reached();
                    report.stopped = stop_requested.load(std::memory_order_acquire) ||
                                     report.timed_out;
                    break;
                }
                const std::size_t end = start +
                    std::min(bytes.size() - start, sequence_length + 1U);
                if (end <= start + 1U) {
                    continue;
                }
                TrainingExample example;
                example.input_ids.reserve(end - start - 1U);
                example.target_ids.reserve(end - start - 1U);
                for (std::size_t index = start; index + 1U < end; ++index) {
                    example.input_ids.push_back(static_cast<std::size_t>(bytes[index]));
                    example.target_ids.push_back(static_cast<std::size_t>(bytes[index + 1U]));
                }
                batch.push_back(std::move(example));
                if (batch.size() == trainer.config().batch_size) {
                    process_batch(batch);
                }
            }
            if (!batch.empty() && report.optimizer_updates < config.maximum_updates &&
                !report.stopped) {
                process_batch(batch);
            }
            if (report.stopped) {
                break;
            }
        }
        if (report.stopped) {
            break;
        }
        ++completed_epochs;
    }

    if (report.example_count == 0U) {
        if (report.stopped) {
            return report;
        }
        throw std::runtime_error("training sources did not produce any byte windows");
    }
    if (!config.checkpoint_path.empty() && report.optimizer_updates > 0U) {
        trainer.save_checkpoint(config.checkpoint_path);
    }
    if (report.example_count > 0U) {
        report.mean_loss = static_cast<float>(
            loss_total / static_cast<double>(report.token_count));
    }
    if (completed_epochs < config.epochs && !report.stopped &&
        report.optimizer_updates < config.maximum_updates) {
        report.stopped = true;
    }
    return report;
}

ByteEvaluationReport ByteLanguageModel::evaluate(const ByteEvaluationConfig& config) const {
    if (config.source_files.empty()) {
        throw std::invalid_argument("byte evaluation requires at least one source file");
    }
    if (config.maximum_bytes_per_file < 2U || config.maximum_windows_per_file == 0U) {
        throw std::invalid_argument("byte evaluation limits must be positive and at least two bytes");
    }

    ByteEvaluationReport report;
    NoGradGuard no_grad;
    double loss_total = 0.0;
    std::size_t token_total = 0U;
    for (const std::filesystem::path& path : config.source_files) {
        std::size_t bytes_read = 0U;
        const std::vector<std::uint8_t> bytes = read_bytes(
            path, config.maximum_bytes_per_file, bytes_read, nullptr);
        if (report.source_bytes > std::numeric_limits<std::size_t>::max() - bytes_read) {
            throw std::overflow_error("byte evaluation source byte count overflow");
        }
        report.source_bytes += bytes_read;
        if (bytes.size() >= 2U) {
            std::vector<std::size_t> tokens;
            tokens.reserve(bytes.size());
            for (const std::uint8_t byte : bytes) {
                tokens.push_back(static_cast<std::size_t>(byte));
            }
            TokenDataset dataset;
            dataset.add_record(std::move(tokens));
            const std::vector<TrainingExample> examples = dataset.make_windows(
                trainer_config_.maximum_sequence_length,
                trainer_config_.window_stride,
                config.maximum_windows_per_file);
            report.example_count += examples.size();
            for (const TrainingExample& example : examples) {
                if (report.token_count >
                    std::numeric_limits<std::size_t>::max() - example.input_ids.size()) {
                    throw std::overflow_error("byte evaluation token count overflow");
                }
                report.token_count += example.input_ids.size();
                if (example.input_ids.empty() ||
                    example.input_ids.size() != example.target_ids.size() ||
                    example.input_ids.size() > trainer_config_.maximum_sequence_length) {
                    throw std::invalid_argument(
                        "evaluation example does not match trainer sequence limits");
                }
                const Tensor loss = model_.loss(example.input_ids, example.target_ids);
                const float scalar_loss = loss.values().at(0U);
                if (!std::isfinite(scalar_loss)) {
                    throw std::runtime_error("byte evaluation loss became non-finite");
                }
                token_total += example.input_ids.size();
                loss_total += static_cast<double>(scalar_loss) *
                              static_cast<double>(example.input_ids.size());
            }
        }
    }
    if (report.example_count == 0U) {
        throw std::runtime_error("evaluation sources did not produce any byte windows");
    }
    if (token_total == 0U) {
        throw std::runtime_error("evaluation produced no tokens");
    }
    report.mean_loss = static_cast<float>(loss_total / static_cast<double>(token_total));
    return report;
}

void ByteLanguageModel::save_checkpoint(const std::string& path) const {
    if (trainer_ == nullptr) {
        throw std::runtime_error("training state is not allocated; train before saving");
    }
    trainer_->save_checkpoint(path);
}

void ByteLanguageModel::load_checkpoint(const std::string& path) {
    if (path.empty()) {
        throw std::invalid_argument("checkpoint path must not be empty");
    }
    if (lazy_training_ && trainer_ == nullptr) {
        loaded_checkpoint_updates_ = TransformerTrainer::load_model_weights(model_, path);
        loaded_checkpoint_path_ = path;
        return;
    }
    TransformerTrainer& trainer = ensure_trainer();
    trainer.load_checkpoint(path);
    loaded_checkpoint_updates_ = trainer.optimizer_update_count();
    loaded_checkpoint_path_ = path;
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
    // A conversation prompt includes prior turns.  Do not let that history
    // consume the entire model context: doing so leaves generation with only
    // one byte (which looked like a one-letter reply in the console).  Reserve
    // up to half of the context for the continuation while retaining the most
    // recent prompt/history bytes. This keeps legacy short-context checkpoints
    // usable and makes the policy scale naturally for larger contexts.
    const std::size_t continuation_reserve = std::min(
        maximum_new_tokens, maximum_context > 1U ? maximum_context / 2U : 1U);
    const std::size_t prompt_limit = maximum_context > continuation_reserve
                                         ? maximum_context - continuation_reserve
                                         : 1U;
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
    return trim_chat_markers(display_safe_bytes(result, prompt_tokens.size()));
}

std::vector<std::string> ByteLanguageModel::chat_branches(
    const std::string_view prompt,
    const std::size_t branch_count,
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
    const std::size_t continuation_reserve = std::min(
        maximum_new_tokens, maximum_context > 1U ? maximum_context / 2U : 1U);
    const std::size_t prompt_limit = maximum_context > continuation_reserve
                                         ? maximum_context - continuation_reserve
                                         : 1U;
    const std::size_t begin = prompt.size() > prompt_limit
                                  ? prompt.size() - prompt_limit
                                  : 0U;
    std::vector<std::size_t> prompt_tokens;
    prompt_tokens.reserve(prompt.size() - begin);
    for (std::size_t index = begin; index < prompt.size(); ++index) {
        prompt_tokens.push_back(static_cast<std::size_t>(
            static_cast<unsigned char>(prompt[index])));
    }
    const auto candidates = model_.generate_branches(
        prompt_tokens,
        MultiBranchGenerationConfig{
            .generation = GenerationConfig{
                .maximum_new_tokens = std::min(maximum_new_tokens,
                                               maximum_context - prompt_tokens.size()),
                .temperature = temperature,
                .top_k = top_k,
                .top_p = top_p,
                .repetition_penalty = repetition_penalty,
                .seed = seed,
            },
            .branch_count = branch_count,
        });
    std::vector<std::string> result;
    result.reserve(candidates.size());
    for (const GenerationBranch& candidate : candidates) {
        result.push_back(trim_chat_markers(
            display_safe_bytes(candidate.tokens, prompt_tokens.size())));
    }
    return result;
}

std::size_t ByteLanguageModel::optimizer_update_count() const noexcept {
    return trainer_ != nullptr ? trainer_->optimizer_update_count()
                               : loaded_checkpoint_updates_;
}

std::uint64_t ByteLanguageModel::lifetime_training_token_count() const noexcept {
    return trainer_ != nullptr ? trainer_->lifetime_training_token_count() : 0U;
}

std::size_t ByteLanguageModel::parameter_count() const noexcept {
    return model_.parameter_count();
}

const TransformerConfig& ByteLanguageModel::model_config() const noexcept {
    return model_.config();
}

const TrainerConfig& ByteLanguageModel::trainer_config() const noexcept {
    return trainer_config_;
}

}  // namespace agentari::nn
