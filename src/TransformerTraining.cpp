#include "agentari/TransformerTraining.hpp"
#include "agentari/Profiler.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string_view>
#include <utility>

#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace agentari::nn {
namespace {

constexpr std::string_view checkpoint_magic_v1 = "AGENTARI_TRAINER_V1";
constexpr std::string_view checkpoint_magic_v2 = "AGENTARI_TRAINER_V2";
constexpr std::string_view checkpoint_magic_v3 = "AGENTARI_TRAINER_V3";
constexpr std::uint64_t maximum_checkpoint_elements = 1ULL << 34U;
constexpr std::size_t checkpoint_sync_interval = 64U * 1024U * 1024U;

// Large FP32 checkpoints can otherwise occupy several gigabytes of Linux's
// dirty page cache at once. That evicts or swaps live model state and can make
// an external SSD appear hung in balance_dirty_pages(). Commit bounded chunks
// before advising the kernel that the clean cache pages are no longer needed.
class CheckpointWriter final {
public:
    explicit CheckpointWriter(const std::filesystem::path& path)
        : output_(open_binary_write(path)) {
        if (output_ == nullptr) {
            throw std::runtime_error("could not open temporary trainer checkpoint: " +
                                     std::string(std::strerror(errno)));
        }
    }

    CheckpointWriter(const CheckpointWriter&) = delete;
    CheckpointWriter& operator=(const CheckpointWriter&) = delete;

    ~CheckpointWriter() noexcept {
        if (output_ != nullptr) {
            std::fclose(output_);
        }
    }

    void write(const char* data, std::size_t count) {
        while (count > 0U) {
            const std::size_t written = std::fwrite(data, 1U, count, output_);
            if (written == 0U) {
                throw std::runtime_error("failed to write checkpoint: " +
                                         std::string(std::strerror(errno)));
            }
            data += written;
            count -= written;
            bytes_written_ += written;
            if (bytes_written_ - bytes_released_ >= checkpoint_sync_interval) {
                sync_and_release();
            }
        }
    }

    void finish() {
        sync_and_release();
        if (std::fclose(output_) != 0) {
            output_ = nullptr;
            throw std::runtime_error("failed to close trainer checkpoint: " +
                                     std::string(std::strerror(errno)));
        }
        output_ = nullptr;
    }

private:
    std::FILE* output_{nullptr};
    std::size_t bytes_written_{0U};
    std::size_t bytes_released_{0U};

    static std::FILE* open_binary_write(const std::filesystem::path& path) noexcept {
#if defined(_WIN32)
        return ::_wfopen(path.c_str(), L"wb");
#else
        return std::fopen(path.c_str(), "wb");
#endif
    }

    void sync_and_release() {
        if (output_ == nullptr || bytes_released_ == bytes_written_) {
            return;
        }
        if (std::fflush(output_) != 0) {
            throw std::runtime_error("failed to flush trainer checkpoint: " +
                                     std::string(std::strerror(errno)));
        }
#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
        const int descriptor = ::fileno(output_);
        if (descriptor < 0 || ::fsync(descriptor) != 0) {
            throw std::runtime_error("failed to sync trainer checkpoint: " +
                                     std::string(std::strerror(errno)));
        }
#if defined(POSIX_FADV_DONTNEED)
        const auto release_begin = static_cast<off_t>(bytes_released_);
        const auto release_length = static_cast<off_t>(bytes_written_ - bytes_released_);
        // This is a cache-pressure hint. A filesystem may legally decline it;
        // durability was already established by fsync(), so ignore hint errors.
        (void)::posix_fadvise(descriptor, release_begin, release_length,
                             POSIX_FADV_DONTNEED);
#endif
#endif
        bytes_released_ = bytes_written_;
    }
};

void require_finite(const float value, const char* name) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) + " must be finite");
    }
}

std::uint64_t to_u64(const std::size_t value, const char* name) {
    if (value > static_cast<std::size_t>(std::numeric_limits<std::uint64_t>::max())) {
        throw std::overflow_error(std::string(name) + " exceeds checkpoint integer range");
    }
    return static_cast<std::uint64_t>(value);
}

std::size_t from_u64(const std::uint64_t value, const char* name) {
    if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::runtime_error(std::string(name) + " exceeds host size range");
    }
    return static_cast<std::size_t>(value);
}

std::uint64_t mix_hash(std::uint64_t hash, const std::uint64_t value) {
    hash ^= value + 0x9E37'79B9'7F4A'7C15ULL + (hash << 6U) + (hash >> 2U);
    return hash;
}

std::uint64_t float_bits(const float value) {
    return static_cast<std::uint64_t>(std::bit_cast<std::uint32_t>(value));
}

std::uint64_t model_fingerprint(const TransformerConfig& config) {
    std::uint64_t hash = 0xA17E'F1A5'5EED'0001ULL;
    hash = mix_hash(hash, to_u64(config.vocabulary_size, "vocabulary size"));
    hash = mix_hash(hash, to_u64(config.maximum_sequence_length, "sequence length"));
    hash = mix_hash(hash, to_u64(config.model_dimension, "model dimension"));
    hash = mix_hash(hash, to_u64(config.layer_count, "layer count"));
    hash = mix_hash(hash, to_u64(config.attention_head_count, "attention heads"));
    hash = mix_hash(hash, to_u64(config.key_value_head_count, "key/value heads"));
    hash = mix_hash(hash, to_u64(config.feed_forward_dimension, "feed-forward dimension"));
    hash = mix_hash(hash, to_u64(config.rotary_dimension, "rotary dimension"));
    hash = mix_hash(hash, float_bits(config.rope_theta));
    hash = mix_hash(hash, float_bits(config.rms_epsilon));
    if (config.qk_normalization) {
        hash = mix_hash(hash, 0x514B'4E4F'524D'0001ULL);
    }
    hash = mix_hash(hash, config.seed);
    return hash;
}

std::uint64_t optimizer_fingerprint(const TrainerConfig& config) {
    std::uint64_t hash = 0xA17E'0F71'F1A6'E700ULL;
    hash = mix_hash(hash, float_bits(config.learning_rate));
    hash = mix_hash(hash, float_bits(config.minimum_learning_rate));
    hash = mix_hash(hash, float_bits(config.gradient_clip_norm));
    hash = mix_hash(hash, float_bits(config.beta1));
    hash = mix_hash(hash, float_bits(config.beta2));
    hash = mix_hash(hash, float_bits(config.optimizer_epsilon));
    hash = mix_hash(hash, float_bits(config.weight_decay));
    hash = mix_hash(hash, to_u64(config.warmup_updates, "warmup updates"));
    hash = mix_hash(hash, to_u64(config.decay_updates, "decay updates"));
    if (config.warmup_tokens != 0U || config.decay_tokens != 0U) {
        hash = mix_hash(hash, 0x544F'4B45'4E53'0001ULL);
        hash = mix_hash(hash, config.warmup_tokens);
        hash = mix_hash(hash, config.decay_tokens);
    }
    return hash;
}

void write_bytes(CheckpointWriter& output, const char* data, const std::size_t count) {
    output.write(data, count);
}

void read_bytes(std::istream& input, char* data, const std::size_t count) {
    input.read(data, static_cast<std::streamsize>(count));
    if (!input) {
        throw std::runtime_error("checkpoint ended unexpectedly");
    }
}

void write_u64(CheckpointWriter& output, const std::uint64_t value) {
    std::array<char, sizeof(value)> bytes{};
    for (std::size_t index = 0U; index < bytes.size(); ++index) {
        bytes[index] = static_cast<char>((value >> (index * 8U)) & 0xFFU);
    }
    write_bytes(output, bytes.data(), bytes.size());
}

std::uint64_t read_u64(std::istream& input) {
    std::array<unsigned char, sizeof(std::uint64_t)> bytes{};
    input.read(reinterpret_cast<char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
    if (!input) {
        throw std::runtime_error("checkpoint ended unexpectedly");
    }
    std::uint64_t value = 0U;
    for (std::size_t index = 0U; index < bytes.size(); ++index) {
        value |= static_cast<std::uint64_t>(bytes[index]) << (index * 8U);
    }
    return value;
}

float read_float_v1(std::istream& input) {
    const std::uint64_t bits = read_u64(input);
    if (bits > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
        throw std::runtime_error("checkpoint contains an invalid float representation");
    }
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits));
}

void write_float_vector_v2(CheckpointWriter& output, const std::vector<float>& values) {
    write_u64(output, to_u64(values.size(), "checkpoint vector size"));
    for (const float value : values) {
        if (!std::isfinite(value)) {
            throw std::runtime_error("cannot checkpoint a non-finite float");
        }
    }
    if constexpr (std::endian::native == std::endian::little) {
        if (!values.empty()) {
            write_bytes(output, reinterpret_cast<const char*>(values.data()),
                        values.size() * sizeof(float));
        }
    } else {
        for (const float value : values) {
            const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
            std::array<char, sizeof(bits)> bytes{};
            for (std::size_t index = 0U; index < bytes.size(); ++index) {
                bytes[index] = static_cast<char>((bits >> (index * 8U)) & 0xFFU);
            }
            write_bytes(output, bytes.data(), bytes.size());
        }
    }
}

std::vector<float> read_float_vector(std::istream& input,
                                     const std::optional<std::size_t> expected_size,
                                     const bool legacy_v1) {
    const std::uint64_t encoded_size = read_u64(input);
    if (encoded_size > maximum_checkpoint_elements) {
        throw std::runtime_error("checkpoint vector is unreasonably large");
    }
    const std::size_t size = from_u64(encoded_size, "checkpoint vector size");
    if (expected_size.has_value() && size != *expected_size) {
        throw std::runtime_error("checkpoint vector shape does not match model");
    }
    std::vector<float> values(size, 0.0F);
    if (legacy_v1) {
        for (float& value : values) {
            value = read_float_v1(input);
        }
    } else if constexpr (std::endian::native == std::endian::little) {
        if (!values.empty()) {
            read_bytes(input, reinterpret_cast<char*>(values.data()),
                       values.size() * sizeof(float));
        }
    } else {
        for (float& value : values) {
            std::array<unsigned char, sizeof(std::uint32_t)> bytes{};
            read_bytes(input, reinterpret_cast<char*>(bytes.data()), bytes.size());
            std::uint32_t bits = 0U;
            for (std::size_t index = 0U; index < bytes.size(); ++index) {
                bits |= static_cast<std::uint32_t>(bytes[index]) << (index * 8U);
            }
            value = std::bit_cast<float>(bits);
        }
    }
    for (const float value : values) {
        if (!std::isfinite(value)) {
            throw std::runtime_error("checkpoint contains a non-finite parameter");
        }
    }
    return values;
}

void validate_optimizer_hyperparameters(const TrainerConfig& config) {
    if (!(config.learning_rate > 0.0F) ||
        !(config.minimum_learning_rate > 0.0F) ||
        config.minimum_learning_rate > config.learning_rate ||
        !(config.gradient_clip_norm > 0.0F) ||
        !(config.beta1 >= 0.0F && config.beta1 < 1.0F) ||
        !(config.beta2 >= 0.0F && config.beta2 < 1.0F) ||
        !(config.optimizer_epsilon > 0.0F) || config.weight_decay < 0.0F) {
        throw std::invalid_argument("Transformer trainer optimizer settings are invalid");
    }
    require_finite(config.learning_rate, "learning rate");
    require_finite(config.minimum_learning_rate, "minimum learning rate");
    require_finite(config.gradient_clip_norm, "gradient clip norm");
    require_finite(config.beta1, "AdamW beta1");
    require_finite(config.beta2, "AdamW beta2");
    require_finite(config.optimizer_epsilon, "AdamW epsilon");
    require_finite(config.weight_decay, "AdamW weight decay");
}

struct TemporaryCheckpointCleanup {
    std::filesystem::path path;

    ~TemporaryCheckpointCleanup() noexcept {
        std::error_code error;
        std::filesystem::remove(path, error);
    }
};

}  // namespace

void TokenDataset::add_record(std::span<const std::size_t> token_ids) {
    if (token_ids.empty()) {
        throw std::invalid_argument("token dataset records must not be empty");
    }
    if (token_count_ > std::numeric_limits<std::size_t>::max() - token_ids.size()) {
        throw std::overflow_error("token dataset size overflow");
    }
    records_.emplace_back(token_ids.begin(), token_ids.end());
    token_count_ += token_ids.size();
}

void TokenDataset::add_record(std::vector<std::size_t> token_ids) {
    if (token_ids.empty()) {
        throw std::invalid_argument("token dataset records must not be empty");
    }
    if (token_count_ > std::numeric_limits<std::size_t>::max() - token_ids.size()) {
        throw std::overflow_error("token dataset size overflow");
    }
    token_count_ += token_ids.size();
    records_.push_back(std::move(token_ids));
}

std::size_t TokenDataset::record_count() const noexcept {
    return records_.size();
}

std::size_t TokenDataset::token_count() const noexcept {
    return token_count_;
}

std::vector<TrainingExample> TokenDataset::make_windows(
    const std::size_t maximum_sequence_length,
    const std::size_t stride,
    const std::size_t maximum_windows_per_record) const {
    if (maximum_sequence_length < 2U) {
        throw std::invalid_argument("training sequence length must be at least two");
    }
    if (maximum_sequence_length == std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument("training sequence length is too large");
    }
    const std::size_t effective_stride = stride == 0U ? maximum_sequence_length : stride;
    if (effective_stride == 0U) {
        throw std::invalid_argument("training window stride must be non-zero");
    }

    std::vector<TrainingExample> examples;
    for (const std::vector<std::size_t>& record : records_) {
        if (record.size() < 2U) {
            continue;
        }
        std::size_t start = 0U;
        std::size_t windows_for_record = 0U;
        std::size_t last_end = 0U;
        while (start + 1U < record.size() &&
               (maximum_windows_per_record == 0U ||
                windows_for_record < maximum_windows_per_record)) {
            const std::size_t available = record.size() - start;
            const std::size_t window_width = maximum_sequence_length + 1U;
            const std::size_t end = start + std::min(available, window_width);
            if (end <= start + 1U) {
                break;
            }
            TrainingExample example;
            example.input_ids.assign(record.begin() + static_cast<std::ptrdiff_t>(start),
                                     record.begin() + static_cast<std::ptrdiff_t>(end - 1U));
            example.target_ids.assign(record.begin() +
                                          static_cast<std::ptrdiff_t>(start + 1U),
                                      record.begin() + static_cast<std::ptrdiff_t>(end));
            examples.push_back(std::move(example));
            ++windows_for_record;
            last_end = end;
            if (end == record.size()) {
                break;
            }
            if (effective_stride > std::numeric_limits<std::size_t>::max() - start) {
                throw std::overflow_error("training window stride overflow");
            }
            const std::size_t next_start = start + effective_stride;
            if (next_start <= start) {
                throw std::overflow_error("training window stride overflow");
            }
            start = next_start;
        }

        // A stride that does not land on the final region still receives one
        // deterministic tail window, unless the caller explicitly capped the
        // number of windows for this record.
        if (last_end != record.size() &&
            (maximum_windows_per_record == 0U ||
             windows_for_record < maximum_windows_per_record)) {
            const std::size_t window_width = maximum_sequence_length + 1U;
            const std::size_t final_start = record.size() > window_width
                                                ? record.size() - window_width
                                                : 0U;
            if (final_start != start || last_end == 0U) {
                TrainingExample example;
                example.input_ids.assign(
                    record.begin() + static_cast<std::ptrdiff_t>(final_start),
                    record.end() - 1);
                example.target_ids.assign(
                    record.begin() + static_cast<std::ptrdiff_t>(final_start + 1U),
                    record.end());
                examples.push_back(std::move(example));
            }
        }
    }
    return examples;
}

TransformerTrainer::TransformerTrainer(TransformerModel& model, TrainerConfig config)
    : model_(&model),
      config_(std::move(config)),
      optimizer_(model.parameters(),
                 config_.learning_rate,
                 config_.beta1,
                 config_.beta2,
                 config_.optimizer_epsilon,
                 config_.weight_decay,
                 config_.optimizer_state_storage,
                 config_.optimizer_state_directory),
      neuron_guidance_() {
    if (config_.batch_size == 0U) {
        throw std::invalid_argument("Transformer trainer batch size must be non-zero");
    }
    if (config_.maximum_sequence_length == 0U) {
        config_.maximum_sequence_length = model_->config().maximum_sequence_length;
    }
    if (config_.maximum_sequence_length < 2U ||
        config_.maximum_sequence_length > model_->config().maximum_sequence_length) {
        throw std::invalid_argument("trainer sequence length exceeds model context");
    }
    validate_optimizer_hyperparameters(config_);
    if (config_.neuron_guidance.has_value() &&
        config_.neuron_guidance->neuron_count > 0U) {
        neuron_guidance_ = std::make_unique<agentari::neuron::NeuronGuidance>(
            model_->config().model_dimension, *config_.neuron_guidance);
    }
}

void TransformerTrainer::validate_example(const TrainingExample& example) const {
    if (example.input_ids.empty() || example.input_ids.size() != example.target_ids.size()) {
        throw std::invalid_argument("training examples need equally sized non-empty input and target IDs");
    }
    if (example.input_ids.size() > config_.maximum_sequence_length) {
        throw std::invalid_argument("training example exceeds trainer sequence length");
    }
    for (const std::size_t token : example.input_ids) {
        if (token >= model_->config().vocabulary_size) {
            throw std::out_of_range("training input token exceeds model vocabulary");
        }
    }
    for (const std::size_t token : example.target_ids) {
        if (token >= model_->config().vocabulary_size) {
            throw std::out_of_range("training target token exceeds model vocabulary");
        }
    }
}

Tensor TransformerTrainer::example_loss(const TrainingExample& example) const {
    if (neuron_guidance_ != nullptr) {
        return model_->loss_with_guidance(example.input_ids,
                                          example.target_ids,
                                          *neuron_guidance_);
    }
    return model_->loss(example.input_ids, example.target_ids);
}

float TransformerTrainer::learning_rate_for_update(const std::size_t next_update) const noexcept {
    if (next_update == 0U) {
        return config_.learning_rate;
    }
    if (config_.warmup_updates > 0U && next_update <= config_.warmup_updates) {
        return config_.learning_rate *
               static_cast<float>(next_update) /
               static_cast<float>(config_.warmup_updates);
    }
    if (config_.decay_updates == 0U) {
        return config_.learning_rate;
    }
    if (next_update >= config_.decay_updates) {
        return config_.minimum_learning_rate;
    }
    const std::size_t decay_start = config_.warmup_updates;
    if (config_.decay_updates <= decay_start) {
        return config_.minimum_learning_rate;
    }
    const float progress = static_cast<float>(next_update - decay_start) /
                           static_cast<float>(config_.decay_updates - decay_start);
    constexpr float pi = 3.14159265358979323846F;
    const float cosine = 0.5F * (1.0F + std::cos(pi * std::clamp(progress, 0.0F, 1.0F)));
    return config_.minimum_learning_rate +
           (config_.learning_rate - config_.minimum_learning_rate) * cosine;
}

float TransformerTrainer::learning_rate_for_position(
    const std::size_t next_update,
    const std::uint64_t next_training_tokens) const noexcept {
    if (config_.warmup_tokens == 0U && config_.decay_tokens == 0U) {
        return learning_rate_for_update(next_update);
    }
    if (config_.warmup_tokens > 0U && next_training_tokens <= config_.warmup_tokens) {
        return config_.learning_rate *
               static_cast<float>(static_cast<long double>(next_training_tokens) /
                                  static_cast<long double>(config_.warmup_tokens));
    }
    if (config_.decay_tokens == 0U) {
        return config_.learning_rate;
    }
    if (next_training_tokens >= config_.decay_tokens) {
        return config_.minimum_learning_rate;
    }
    const std::uint64_t decay_start = config_.warmup_tokens;
    if (config_.decay_tokens <= decay_start) {
        return config_.minimum_learning_rate;
    }
    const float progress = static_cast<float>(
        static_cast<long double>(next_training_tokens - decay_start) /
        static_cast<long double>(config_.decay_tokens - decay_start));
    constexpr float pi = 3.14159265358979323846F;
    const float cosine = 0.5F * (1.0F + std::cos(pi * std::clamp(progress, 0.0F, 1.0F)));
    return config_.minimum_learning_rate +
           (config_.learning_rate - config_.minimum_learning_rate) * cosine;
}

TrainingMetrics TransformerTrainer::train_batch(
    const std::span<const TrainingExample> examples) {
    const auto update_start = std::chrono::steady_clock::now();
    if (examples.empty()) {
        throw std::invalid_argument("cannot train an empty batch");
    }
    if (optimizer_.requires_reload()) {
        throw std::logic_error(
            "trainer is blocked after a failed optimizer update; reload a known-good checkpoint");
    }
    // Successful updates always clear gradients below. Retaining that invariant
    // avoids an otherwise redundant full write over every FP32 parameter
    // gradient at the beginning of the next batch. The catch restores the
    // invariant for every failure path as well.
    try {
        double loss_total = 0.0;
        std::size_t token_total = 0U;
        for (const TrainingExample& example : examples) {
            validate_example(example);
            if (token_total > std::numeric_limits<std::size_t>::max() - example.input_ids.size()) {
                throw std::overflow_error("training token count overflow");
            }
            token_total += example.input_ids.size();
        }
        if (static_cast<std::uint64_t>(token_total) >
            std::numeric_limits<std::uint64_t>::max() - lifetime_training_tokens_) {
            throw std::overflow_error("lifetime training token count overflow");
        }
        for (const TrainingExample& example : examples) {
            const Tensor loss = example_loss(example);
            const float scalar_loss = loss.values().at(0U);
            if (!std::isfinite(scalar_loss)) {
                throw std::runtime_error("training produced a non-finite loss");
            }
            const float token_weight = static_cast<float>(example.input_ids.size()) /
                                       static_cast<float>(token_total);
            loss_total += static_cast<double>(scalar_loss) *
                          static_cast<double>(example.input_ids.size());
            (loss * token_weight).backward();
        }

        const auto parameters = model_->parameters();
        float unclipped_gradient_norm = 0.0F;
        {
            profile::Scope gradient_profile(profile::Event::gradient_norm);
            unclipped_gradient_norm = l2_norm(parameters);
        }
        if (!std::isfinite(unclipped_gradient_norm)) {
            throw std::runtime_error("training produced a non-finite gradient");
        }
        const float gradient_scale = unclipped_gradient_norm > config_.gradient_clip_norm
                                         ? config_.gradient_clip_norm / unclipped_gradient_norm
                                         : 1.0F;
        const std::uint64_t next_training_tokens =
            lifetime_training_tokens_ + static_cast<std::uint64_t>(token_total);
        const float next_learning_rate = learning_rate_for_position(
            optimizer_.update_count() + 1U, next_training_tokens);
        optimizer_.set_learning_rate(next_learning_rate);
        // Do not rewrite gradients in clip_grad_norm(): AdamW consumes the
        // exact same scaled values directly, saving one complete bandwidth
        // pass over the parameter-gradient bank.
        optimizer_.step(gradient_scale);
        lifetime_training_tokens_ += static_cast<std::uint64_t>(token_total);
        optimizer_.zero_grad();
        const auto elapsed = std::chrono::steady_clock::now() - update_start;
        const std::uint64_t token_count = static_cast<std::uint64_t>(token_total);
        const std::uint64_t profiled_bytes =
            token_count > std::numeric_limits<std::uint64_t>::max() / sizeof(std::size_t)
                ? std::numeric_limits<std::uint64_t>::max()
                : token_count * sizeof(std::size_t);
        profile::record_training(
            token_count,
            profiled_bytes,
            static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count()));
        return TrainingMetrics{
            .optimizer_update = optimizer_.update_count(),
            .example_count = examples.size(),
            .token_count = token_total,
            .mean_loss = static_cast<float>(loss_total / static_cast<double>(token_total)),
            .gradient_norm = std::min(unclipped_gradient_norm, config_.gradient_clip_norm),
            .learning_rate = next_learning_rate,
        };
    } catch (...) {
        optimizer_.zero_grad();
        throw;
    }
}

TrainingSummary TransformerTrainer::train_dataset(const TokenDataset& dataset,
                                                   const std::size_t epochs) {
    if (epochs == 0U) {
        throw std::invalid_argument("training epochs must be non-zero");
    }
    const std::vector<TrainingExample> examples = dataset.make_windows(
        config_.maximum_sequence_length,
        config_.window_stride,
        config_.maximum_windows_per_record);
    if (examples.empty()) {
        throw std::invalid_argument("token dataset did not produce any training windows");
    }

    TrainingSummary summary;
    double loss_total = 0.0;
    for (std::size_t epoch = 0U; epoch < epochs; ++epoch) {
        for (std::size_t begin = 0U; begin < examples.size();) {
            const std::size_t end = std::min(examples.size(), begin + config_.batch_size);
            const TrainingMetrics metrics = train_batch(
                std::span<const TrainingExample>(examples.data() +
                                                     static_cast<std::ptrdiff_t>(begin),
                                                 end - begin));
            ++summary.optimizer_updates;
            summary.example_count += metrics.example_count;
            summary.token_count += metrics.token_count;
            loss_total += static_cast<double>(metrics.mean_loss) *
                          static_cast<double>(metrics.token_count);
            summary.last_learning_rate = metrics.learning_rate;
            begin = end;
        }
    }
    summary.mean_loss = static_cast<float>(loss_total /
                                           static_cast<double>(summary.token_count));
    return summary;
}

float TransformerTrainer::evaluate(const std::span<const TrainingExample> examples) const {
    if (examples.empty()) {
        throw std::invalid_argument("cannot evaluate an empty batch");
    }
    NoGradGuard no_grad;
    double loss_total = 0.0;
    std::size_t token_total = 0U;
    for (const TrainingExample& example : examples) {
        validate_example(example);
        const Tensor loss = example_loss(example);
        const float scalar_loss = loss.values().at(0U);
        if (!std::isfinite(scalar_loss)) {
            throw std::runtime_error("evaluation produced a non-finite loss");
        }
        if (token_total > std::numeric_limits<std::size_t>::max() -
                              example.input_ids.size()) {
            throw std::overflow_error("evaluation token count overflow");
        }
        token_total += example.input_ids.size();
        loss_total += static_cast<double>(scalar_loss) *
                      static_cast<double>(example.input_ids.size());
    }
    return static_cast<float>(loss_total / static_cast<double>(token_total));
}

float TransformerTrainer::evaluate_dataset(const TokenDataset& dataset) const {
    const std::vector<TrainingExample> examples = dataset.make_windows(
        config_.maximum_sequence_length,
        config_.window_stride,
        config_.maximum_windows_per_record);
    if (examples.empty()) {
        throw std::invalid_argument("token dataset did not produce any evaluation windows");
    }
    return evaluate(examples);
}

std::size_t TransformerTrainer::optimizer_update_count() const noexcept {
    return optimizer_.update_count();
}

std::uint64_t TransformerTrainer::lifetime_training_token_count() const noexcept {
    return lifetime_training_tokens_;
}

const TrainerConfig& TransformerTrainer::config() const noexcept {
    return config_;
}

const AdamW& TransformerTrainer::optimizer() const noexcept {
    return optimizer_;
}

void TransformerTrainer::save_checkpoint(const std::string& path) const {
    profile::Scope profile_scope(profile::Event::checkpoint_save);
    if (path.empty()) {
        throw std::invalid_argument("checkpoint path must not be empty");
    }
    if (neuron_guidance_ != nullptr) {
        throw std::runtime_error(
            "lossless trainer checkpoints are not available while neuron guidance is enabled");
    }
    if (optimizer_.requires_reload()) {
        throw std::logic_error(
            "cannot checkpoint after a failed optimizer update; reload a known-good checkpoint first");
    }

    const std::filesystem::path destination(path);
    if (destination.has_parent_path()) {
        std::filesystem::create_directories(destination.parent_path());
    }
    const std::filesystem::path temporary = destination.string() + ".tmp";
    const TemporaryCheckpointCleanup cleanup{temporary};
    CheckpointWriter output(temporary);
    write_bytes(output, checkpoint_magic_v3.data(), checkpoint_magic_v3.size());
    write_u64(output, model_fingerprint(model_->config()));
    write_u64(output, optimizer_fingerprint(config_));
    write_u64(output, lifetime_training_tokens_);
    const auto parameters = model_->parameters();
    write_u64(output, to_u64(parameters.size(), "parameter tensor count"));
    for (const Tensor* parameter : parameters) {
        if (parameter == nullptr) {
            throw std::runtime_error("model exposed a null parameter");
        }
        write_float_vector_v2(output, parameter->values());
    }
    write_u64(output, to_u64(optimizer_.update_count(), "optimizer update count"));
    write_u64(output, to_u64(parameters.size(), "optimizer moment count"));
    for (std::size_t index = 0U; index < parameters.size(); ++index) {
        // Copy only one parameter's pair at a time. Streamed FP32 optimizer
        // state remains memory-bounded during checkpoint writes as well.
        write_float_vector_v2(output, optimizer_.first_moment_copy(index));
        write_float_vector_v2(output, optimizer_.second_moment_copy(index));
    }
    output.finish();
    std::error_code error;
    std::filesystem::rename(temporary, destination, error);
    if (error) {
        std::filesystem::remove(destination, error);
        error.clear();
        std::filesystem::rename(temporary, destination, error);
    }
    if (error) {
        std::filesystem::remove(temporary, error);
        throw std::runtime_error("could not atomically install trainer checkpoint");
    }
}

void TransformerTrainer::load_checkpoint(const std::string& path) {
    profile::Scope profile_scope(profile::Event::checkpoint_load);
    if (path.empty()) {
        throw std::invalid_argument("checkpoint path must not be empty");
    }
    if (neuron_guidance_ != nullptr) {
        throw std::runtime_error(
            "lossless trainer checkpoints are not available while neuron guidance is enabled");
    }

    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("could not open trainer checkpoint");
    }
    std::string magic(checkpoint_magic_v2.size(), '\0');
    read_bytes(input, magic.data(), magic.size());
    const bool legacy_v1 = magic == checkpoint_magic_v1;
    const bool legacy_v2 = magic == checkpoint_magic_v2;
    const bool current_v3 = magic == checkpoint_magic_v3;
    if (!legacy_v1 && !legacy_v2 && !current_v3) {
        throw std::runtime_error("trainer checkpoint magic does not match");
    }
    if (read_u64(input) != model_fingerprint(model_->config())) {
        throw std::runtime_error("trainer checkpoint model configuration does not match");
    }
    std::uint64_t checkpoint_lifetime_training_tokens = 0U;
    if (current_v3) {
        if (read_u64(input) != optimizer_fingerprint(config_)) {
            throw std::runtime_error(
                "trainer checkpoint optimizer/schedule configuration does not match");
        }
        checkpoint_lifetime_training_tokens = read_u64(input);
    }
    // Loading writes model parameters and, for streamed state, moment files.
    // If any later read fails, this guard prevents accidental continued use of
    // a partially restored live object. A complete load clears the guard.
    optimizer_.mark_reload_required();
    const auto parameters = model_->parameters();
    const std::size_t parameter_count = from_u64(read_u64(input), "parameter tensor count");
    if (parameter_count != parameters.size()) {
        throw std::runtime_error("trainer checkpoint parameter count does not match model");
    }
    for (Tensor* parameter : parameters) {
        if (parameter == nullptr) {
            throw std::runtime_error("model exposed a null parameter");
        }
        release_tensor_data(parameter->values().data());
        parameter->mutable_values() =
            read_float_vector(input, parameter->numel(), legacy_v1);
        notify_tensor_data_modified(parameter->values().data());
        parameter->zero_grad();
    }

    const std::size_t update_count =
        from_u64(read_u64(input), "optimizer update count");
    if (legacy_v1) {
        AdamW::State state;
        state.update_count = update_count;
        const std::size_t first_count = from_u64(read_u64(input), "first moment count");
        if (first_count != parameters.size()) {
            throw std::runtime_error("trainer checkpoint first moment count does not match model");
        }
        state.first_moment.reserve(first_count);
        for (const Tensor* parameter : parameters) {
            state.first_moment.push_back(
                read_float_vector(input, parameter->numel(), true));
        }
        const std::size_t second_count = from_u64(read_u64(input), "second moment count");
        if (second_count != parameters.size()) {
            throw std::runtime_error("trainer checkpoint second moment count does not match model");
        }
        state.second_moment.reserve(second_count);
        for (const Tensor* parameter : parameters) {
            state.second_moment.push_back(
                read_float_vector(input, parameter->numel(), true));
        }
        optimizer_.load_state(std::move(state));
    } else {
        const std::size_t moment_count =
            from_u64(read_u64(input), "optimizer moment count");
        if (moment_count != parameters.size()) {
            throw std::runtime_error("trainer checkpoint moment count does not match model");
        }
        for (std::size_t index = 0U; index < parameters.size(); ++index) {
            std::vector<float> first =
                read_float_vector(input, parameters[index]->numel(), false);
            std::vector<float> second =
                read_float_vector(input, parameters[index]->numel(), false);
            optimizer_.load_moment_pair(index, std::move(first), std::move(second));
        }
        optimizer_.set_update_count(update_count);
    }
    lifetime_training_tokens_ = checkpoint_lifetime_training_tokens;
    optimizer_.mark_reload_complete();
}

std::size_t TransformerTrainer::load_model_weights(TransformerModel& model,
                                                   const std::string& path) {
    if (path.empty()) {
        throw std::invalid_argument("checkpoint path must not be empty");
    }
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("could not open trainer checkpoint");
    }
    std::string magic(checkpoint_magic_v2.size(), '\0');
    read_bytes(input, magic.data(), magic.size());
    const bool legacy_v1 = magic == checkpoint_magic_v1;
    const bool current_v3 = magic == checkpoint_magic_v3;
    if (!legacy_v1 && magic != checkpoint_magic_v2 && !current_v3) {
        throw std::runtime_error("trainer checkpoint magic does not match");
    }
    if (read_u64(input) != model_fingerprint(model.config())) {
        throw std::runtime_error("trainer checkpoint model configuration does not match model");
    }
    if (current_v3) {
        // Inference-only loading deliberately ignores optimizer semantics, but
        // must consume their metadata before the shared weight payload.
        (void)read_u64(input);
        (void)read_u64(input);
    }
    const auto parameters = model.parameters();
    const std::size_t parameter_count = from_u64(read_u64(input), "parameter tensor count");
    if (parameter_count != parameters.size()) {
        throw std::runtime_error("trainer checkpoint parameter count does not match model");
    }
    for (Tensor* parameter : parameters) {
        if (parameter == nullptr) {
            throw std::runtime_error("model exposed a null parameter");
        }
        release_tensor_data(parameter->values().data());
        parameter->mutable_values() = read_float_vector(input, parameter->numel(), legacy_v1);
        notify_tensor_data_modified(parameter->values().data());
        parameter->zero_grad();
    }

    const std::size_t update_count =
        from_u64(read_u64(input), "optimizer update count");
    const std::size_t moment_count =
        from_u64(read_u64(input), legacy_v1 ? "first moment count" : "optimizer moment count");
    if (moment_count != parameters.size()) {
        throw std::runtime_error("trainer checkpoint optimizer moment count does not match model");
    }

    // Inference-only loading needs only the model weights and update count.
    // The optimizer moments can be several times larger than the weights
    // (the current 750M checkpoint is multi-gigabyte), and reading/discarding
    // them made the first console prompt appear hung while competing with a
    // live trainer for storage bandwidth and page cache. The full trainer
    // loader above continues through these vectors and restores them.
    return update_count;
}

}  // namespace agentari::nn
