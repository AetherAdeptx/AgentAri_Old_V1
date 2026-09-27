#include "agentari/TransformerTraining.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace agentari::nn {
namespace {

constexpr std::string_view checkpoint_magic = "AGENTARI_TRAINER_V1";
constexpr std::uint64_t maximum_checkpoint_elements = 1ULL << 34U;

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
    hash = mix_hash(hash, config.seed);
    return hash;
}

void write_bytes(std::ostream& output, const char* data, const std::size_t count) {
    output.write(data, static_cast<std::streamsize>(count));
    if (!output) {
        throw std::runtime_error("failed to write checkpoint");
    }
}

void read_bytes(std::istream& input, char* data, const std::size_t count) {
    input.read(data, static_cast<std::streamsize>(count));
    if (!input) {
        throw std::runtime_error("checkpoint ended unexpectedly");
    }
}

void write_u64(std::ostream& output, const std::uint64_t value) {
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

void write_float(std::ostream& output, const float value) {
    if (!std::isfinite(value)) {
        throw std::runtime_error("cannot checkpoint a non-finite float");
    }
    write_u64(output, float_bits(value));
}

float read_float(std::istream& input) {
    const std::uint64_t bits = read_u64(input);
    if (bits > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
        throw std::runtime_error("checkpoint contains an invalid float representation");
    }
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits));
}

void write_float_vector(std::ostream& output, const std::vector<float>& values) {
    write_u64(output, to_u64(values.size(), "checkpoint vector size"));
    for (const float value : values) {
        write_float(output, value);
    }
}

std::vector<float> read_float_vector(std::istream& input,
                                     const std::optional<std::size_t> expected_size = {}) {
    const std::uint64_t encoded_size = read_u64(input);
    if (encoded_size > maximum_checkpoint_elements) {
        throw std::runtime_error("checkpoint vector is unreasonably large");
    }
    const std::size_t size = from_u64(encoded_size, "checkpoint vector size");
    if (expected_size.has_value() && size != *expected_size) {
        throw std::runtime_error("checkpoint vector shape does not match model");
    }
    std::vector<float> values(size, 0.0F);
    for (float& value : values) {
        value = read_float(input);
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
                 config_.weight_decay),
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

TrainingMetrics TransformerTrainer::train_batch(
    const std::span<const TrainingExample> examples) {
    if (examples.empty()) {
        throw std::invalid_argument("cannot train an empty batch");
    }
    optimizer_.zero_grad();
    double loss_total = 0.0;
    std::size_t token_total = 0U;
    for (const TrainingExample& example : examples) {
        validate_example(example);
        const Tensor loss = example_loss(example);
        const float scalar_loss = loss.values().at(0U);
        if (!std::isfinite(scalar_loss)) {
            optimizer_.zero_grad();
            throw std::runtime_error("training produced a non-finite loss");
        }
        loss_total += static_cast<double>(scalar_loss);
        if (token_total > std::numeric_limits<std::size_t>::max() - example.input_ids.size()) {
            optimizer_.zero_grad();
            throw std::overflow_error("training token count overflow");
        }
        token_total += example.input_ids.size();
        (loss / static_cast<float>(examples.size())).backward();
    }

    const auto parameters = model_->parameters();
    const float unclipped_gradient_norm = l2_norm(parameters);
    if (!std::isfinite(unclipped_gradient_norm)) {
        optimizer_.zero_grad();
        throw std::runtime_error("training produced a non-finite gradient");
    }
    clip_grad_norm(parameters, config_.gradient_clip_norm);
    const float next_learning_rate =
        learning_rate_for_update(optimizer_.update_count() + 1U);
    optimizer_.set_learning_rate(next_learning_rate);
    optimizer_.step();
    optimizer_.zero_grad();
    return TrainingMetrics{
        .optimizer_update = optimizer_.update_count(),
        .example_count = examples.size(),
        .token_count = token_total,
        .mean_loss = static_cast<float>(loss_total / static_cast<double>(examples.size())),
        .gradient_norm = std::min(unclipped_gradient_norm, config_.gradient_clip_norm),
        .learning_rate = next_learning_rate,
    };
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
                          static_cast<double>(metrics.example_count);
            summary.last_learning_rate = metrics.learning_rate;
            begin = end;
        }
    }
    summary.mean_loss = static_cast<float>(loss_total /
                                           static_cast<double>(summary.example_count));
    return summary;
}

float TransformerTrainer::evaluate(const std::span<const TrainingExample> examples) const {
    if (examples.empty()) {
        throw std::invalid_argument("cannot evaluate an empty batch");
    }
    NoGradGuard no_grad;
    double loss_total = 0.0;
    for (const TrainingExample& example : examples) {
        validate_example(example);
        const Tensor loss = example_loss(example);
        const float scalar_loss = loss.values().at(0U);
        if (!std::isfinite(scalar_loss)) {
            throw std::runtime_error("evaluation produced a non-finite loss");
        }
        loss_total += static_cast<double>(scalar_loss);
    }
    return static_cast<float>(loss_total / static_cast<double>(examples.size()));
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

const TrainerConfig& TransformerTrainer::config() const noexcept {
    return config_;
}

const AdamW& TransformerTrainer::optimizer() const noexcept {
    return optimizer_;
}

void TransformerTrainer::save_checkpoint(const std::string& path) const {
    if (path.empty()) {
        throw std::invalid_argument("checkpoint path must not be empty");
    }
    if (neuron_guidance_ != nullptr) {
        throw std::runtime_error(
            "lossless trainer checkpoints are not available while neuron guidance is enabled");
    }

    const std::filesystem::path destination(path);
    if (destination.has_parent_path()) {
        std::filesystem::create_directories(destination.parent_path());
    }
    const std::filesystem::path temporary = destination.string() + ".tmp";
    const TemporaryCheckpointCleanup cleanup{temporary};
    std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
    if (!output) {
        throw std::runtime_error("could not open temporary trainer checkpoint");
    }
    write_bytes(output, checkpoint_magic.data(), checkpoint_magic.size());
    write_u64(output, model_fingerprint(model_->config()));
    const auto parameters = model_->parameters();
    write_u64(output, to_u64(parameters.size(), "parameter tensor count"));
    for (const Tensor* parameter : parameters) {
        if (parameter == nullptr) {
            throw std::runtime_error("model exposed a null parameter");
        }
        write_float_vector(output, parameter->values());
    }
    const AdamW::State state = optimizer_.state();
    write_u64(output, to_u64(state.update_count, "optimizer update count"));
    write_u64(output, to_u64(state.first_moment.size(), "first moment count"));
    for (const auto& values : state.first_moment) {
        write_float_vector(output, values);
    }
    write_u64(output, to_u64(state.second_moment.size(), "second moment count"));
    for (const auto& values : state.second_moment) {
        write_float_vector(output, values);
    }
    output.flush();
    if (!output) {
        throw std::runtime_error("failed to flush trainer checkpoint");
    }
    output.close();
    if (!output) {
        throw std::runtime_error("failed to close trainer checkpoint");
    }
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
    std::string magic(checkpoint_magic.size(), '\0');
    read_bytes(input, magic.data(), magic.size());
    if (magic != checkpoint_magic) {
        throw std::runtime_error("trainer checkpoint magic does not match");
    }
    if (read_u64(input) != model_fingerprint(model_->config())) {
        throw std::runtime_error("trainer checkpoint model configuration does not match");
    }
    const auto parameters = model_->parameters();
    const std::size_t parameter_count = from_u64(read_u64(input), "parameter tensor count");
    if (parameter_count != parameters.size()) {
        throw std::runtime_error("trainer checkpoint parameter count does not match model");
    }
    std::vector<std::vector<float>> parameter_values;
    parameter_values.reserve(parameter_count);
    for (const Tensor* parameter : parameters) {
        if (parameter == nullptr) {
            throw std::runtime_error("model exposed a null parameter");
        }
        parameter_values.push_back(read_float_vector(input, parameter->numel()));
    }

    AdamW::State state;
    state.update_count = from_u64(read_u64(input), "optimizer update count");
    const std::size_t first_count = from_u64(read_u64(input), "first moment count");
    if (first_count != parameters.size()) {
        throw std::runtime_error("trainer checkpoint first moment count does not match model");
    }
    state.first_moment.reserve(first_count);
    for (const Tensor* parameter : parameters) {
        if (parameter == nullptr) {
            throw std::runtime_error("model exposed a null parameter");
        }
        state.first_moment.push_back(read_float_vector(input, parameter->numel()));
    }
    const std::size_t second_count = from_u64(read_u64(input), "second moment count");
    if (second_count != parameters.size()) {
        throw std::runtime_error("trainer checkpoint second moment count does not match model");
    }
    state.second_moment.reserve(second_count);
    for (const Tensor* parameter : parameters) {
        if (parameter == nullptr) {
            throw std::runtime_error("model exposed a null parameter");
        }
        state.second_moment.push_back(read_float_vector(input, parameter->numel()));
    }

    optimizer_.load_state(std::move(state));
    for (std::size_t index = 0U; index < parameters.size(); ++index) {
        parameters[index]->mutable_values() = std::move(parameter_values[index]);
        parameters[index]->zero_grad();
    }
}

}  // namespace agentari::nn
