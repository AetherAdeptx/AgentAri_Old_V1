#include "agentari/NeuralNetwork.hpp"
#include "agentari/NeuronGuidance.hpp"
#include "agentari/Parallel.hpp"
#include "agentari/Profiler.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <fstream>
#include <filesystem>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

namespace agentari::nn {
namespace {

std::uint16_t float_to_bf16(const float value) noexcept {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    // Round-to-nearest-even before retaining the IEEE-754 BF16 high word.
    const std::uint32_t round_bias = 0x7FFFU + ((bits >> 16U) & 1U);
    return static_cast<std::uint16_t>((bits + round_bias) >> 16U);
}

float bf16_to_float(const std::uint16_t value) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(value) << 16U);
}

std::uint64_t mix_seed(std::uint64_t seed, std::uint64_t salt) {
    std::uint64_t value = seed + salt + 0x9E37'79B9'7F4A'7C15ULL;
    value = (value ^ (value >> 30U)) * 0xBF58'476D'1CE4'E5B9ULL;
    value = (value ^ (value >> 27U)) * 0x94D0'49BB'1331'11EBULL;
    return value ^ (value >> 31U);
}

std::size_t checked_size_product(const std::size_t left,
                                 const std::size_t right,
                                 const char* message) {
    if (left != 0U && right > std::numeric_limits<std::size_t>::max() / left) {
        throw std::overflow_error(message);
    }
    return left * right;
}

std::size_t checked_size_sum(const std::size_t left,
                             const std::size_t right,
                             const char* message) {
    if (left > std::numeric_limits<std::size_t>::max() - right) {
        throw std::overflow_error(message);
    }
    return left + right;
}

std::size_t saturating_size_product(const std::size_t left, const std::size_t right) noexcept {
    if (left != 0U && right > std::numeric_limits<std::size_t>::max() / left) {
        return std::numeric_limits<std::size_t>::max();
    }
    return left * right;
}

std::size_t saturating_size_sum(const std::size_t left, const std::size_t right) noexcept {
    if (left > std::numeric_limits<std::size_t>::max() - right) {
        return std::numeric_limits<std::size_t>::max();
    }
    return left + right;
}

std::size_t nonzero_dimension(const std::size_t value, const char* name) {
    if (value == 0U) {
        throw std::invalid_argument(std::string(name) + " must be non-zero");
    }
    return value;
}

float linear_initialization_scale(const std::size_t input_features) {
    const double root = std::sqrt(static_cast<double>(input_features));
    const float scale = static_cast<float>(1.0 / root);
    if (!(scale > 0.0F) || !std::isfinite(scale)) {
        throw std::invalid_argument("Linear input dimension is too large for FP32 initialization");
    }
    return scale;
}

TransformerConfig validate_config(TransformerConfig config) {
    if (config.vocabulary_size == 0U || config.maximum_sequence_length == 0U ||
        config.model_dimension == 0U || config.layer_count == 0U ||
        config.attention_head_count == 0U || config.key_value_head_count == 0U ||
        config.feed_forward_dimension == 0U) {
        throw std::invalid_argument("Transformer dimensions must be non-zero");
    }
    if (config.model_dimension % config.attention_head_count != 0U) {
        throw std::invalid_argument("model dimension must be divisible by attention head count");
    }
    if (config.attention_head_count % config.key_value_head_count != 0U) {
        throw std::invalid_argument("attention head count must be divisible by key/value head count");
    }
    const std::size_t head_dimension = config.model_dimension / config.attention_head_count;
    if (head_dimension % 2U != 0U) {
        throw std::invalid_argument("attention head dimension must be even for rotary embeddings");
    }
    if (config.rotary_dimension == 0U) {
        config.rotary_dimension = head_dimension;
    }
    if (config.rotary_dimension > head_dimension || config.rotary_dimension % 2U != 0U) {
        throw std::invalid_argument("rotary dimension must be even and no larger than head dimension");
    }
    if (!(config.rope_theta > 1.0F) || !std::isfinite(config.rope_theta) ||
        !(config.rms_epsilon > 0.0F) || !std::isfinite(config.rms_epsilon)) {
        throw std::invalid_argument("Transformer numerical constants are invalid");
    }
    (void)checked_size_product(config.vocabulary_size, config.model_dimension,
                               "Transformer embedding shape is too large");
    (void)checked_size_product(config.model_dimension, config.feed_forward_dimension,
                               "Transformer feed-forward shape is too large");
    (void)checked_size_product(config.key_value_head_count, head_dimension,
                               "Transformer key/value projection shape is too large");
    const std::size_t attention_parameters = checked_size_sum(
        checked_size_product(config.model_dimension,
                             checked_size_product(config.attention_head_count, head_dimension,
                                                  "Transformer attention shape is too large"),
                             "Transformer attention shape is too large"),
        config.model_dimension, "Transformer attention shape is too large");
    const std::size_t feed_forward_parameters = checked_size_sum(
        checked_size_product(config.model_dimension, config.feed_forward_dimension,
                             "Transformer feed-forward shape is too large"),
        config.model_dimension, "Transformer feed-forward shape is too large");
    const std::size_t per_layer = checked_size_sum(
        checked_size_sum(attention_parameters, feed_forward_parameters,
                         "Transformer parameter count is too large"),
        checked_size_product(config.model_dimension, 2U,
                             "Transformer parameter count is too large"),
        "Transformer parameter count is too large");
    (void)checked_size_product(config.layer_count, per_layer,
                               "Transformer parameter count is too large");
    return config;
}

struct SampledToken final {
    std::size_t token{0U};
    double log_probability{0.0};
};

SampledToken sample_logits(const Tensor& logits,
                           const GenerationConfig& generation,
                           const std::vector<std::size_t>& previous_tokens,
                           std::mt19937_64& generator) {
    if (logits.ndim() != 2U || logits.shape()[0] == 0U || logits.shape()[1] == 0U) {
        throw std::invalid_argument("sampling requires non-empty rank-2 logits");
    }
    if (!(generation.top_p > 0.0F && generation.top_p <= 1.0F) ||
        !(generation.repetition_penalty >= 1.0F) ||
        !std::isfinite(generation.top_p) ||
        !std::isfinite(generation.repetition_penalty)) {
        throw std::invalid_argument("sampling probability and repetition settings are invalid");
    }
    const std::size_t vocabulary = logits.shape()[1];
    const std::size_t start = (logits.shape()[0] - 1U) * vocabulary;

    std::vector<float> adjusted(vocabulary, 0.0F);
    for (std::size_t index = 0U; index < vocabulary; ++index) {
        const float value = logits.values()[start + index];
        if (!std::isfinite(value)) {
            throw std::runtime_error("generation produced a non-finite logit");
        }
        adjusted[index] = value;
    }
    if (generation.repetition_penalty > 1.0F) {
        std::vector<bool> seen(vocabulary, false);
        for (const std::size_t token : previous_tokens) {
            if (token >= vocabulary || seen[token]) {
                continue;
            }
            seen[token] = true;
            adjusted[token] = adjusted[token] < 0.0F
                                  ? adjusted[token] * generation.repetition_penalty
                                  : adjusted[token] / generation.repetition_penalty;
        }
    }

    std::vector<std::size_t> candidates(vocabulary, 0U);
    for (std::size_t index = 0U; index < vocabulary; ++index) {
        candidates[index] = index;
    }
    const auto comparator = [&adjusted](const std::size_t left, const std::size_t right) {
        return adjusted[left] > adjusted[right];
    };
    if (generation.top_k > 0U && generation.top_k < vocabulary) {
        std::partial_sort(candidates.begin(),
                          candidates.begin() + static_cast<std::ptrdiff_t>(generation.top_k),
                          candidates.end(),
                          comparator);
        candidates.resize(generation.top_k);
    } else {
        std::sort(candidates.begin(), candidates.end(), comparator);
    }

    if (generation.temperature <= 0.0F) {
        return SampledToken{.token = candidates.front(), .log_probability = 0.0};
    }

    float maximum = -std::numeric_limits<float>::infinity();
    for (const std::size_t index : candidates) {
        maximum = std::max(maximum, adjusted[index]);
    }
    std::vector<double> probabilities;
    probabilities.reserve(candidates.size());
    for (const std::size_t index : candidates) {
        const float scaled = (adjusted[index] - maximum) / generation.temperature;
        probabilities.push_back(static_cast<double>(std::exp(scaled)));
    }

    if (generation.top_p < 1.0F) {
        double total_probability = 0.0;
        for (const double probability : probabilities) {
            total_probability += probability;
        }
        if (!(total_probability > 0.0) || !std::isfinite(total_probability)) {
            throw std::runtime_error("generation probability mass is invalid");
        }
        const double cutoff = static_cast<double>(generation.top_p) * total_probability;
        double cumulative = 0.0;
        std::size_t retained = 0U;
        for (; retained < probabilities.size(); ++retained) {
            cumulative += probabilities[retained];
            if (cumulative >= cutoff) {
                ++retained;
                break;
            }
        }
        retained = std::max<std::size_t>(1U, std::min(retained, probabilities.size()));
        candidates.resize(retained);
        probabilities.resize(retained);
    }
    double retained_total = 0.0;
    for (const double probability : probabilities) {
        retained_total += probability;
    }
    if (!(retained_total > 0.0) || !std::isfinite(retained_total)) {
        throw std::runtime_error("generation retained probability mass is invalid");
    }
    std::discrete_distribution<std::size_t> distribution(probabilities.begin(), probabilities.end());
    const std::size_t selected = distribution(generator);
    return SampledToken{
        .token = candidates[selected],
        .log_probability = std::log(probabilities[selected] / retained_total),
    };
}

std::size_t validated_head_dimension(const TransformerConfig& config) {
    const TransformerConfig validated = validate_config(config);
    return validated.model_dimension / validated.attention_head_count;
}

std::size_t validated_rotary_dimension(const TransformerConfig& config) {
    const TransformerConfig validated = validate_config(config);
    return validated.rotary_dimension;
}

void append_parameters(std::vector<Tensor*>& destination, std::vector<Tensor*> source) {
    destination.insert(destination.end(), source.begin(), source.end());
}

Tensor normalize_attention_heads(const Tensor& value, const RMSNorm& norm) {
    if (value.ndim() != 4U || value.shape()[3] == 0U) {
        throw std::invalid_argument("QK normalization requires rank-4 attention heads");
    }
    return norm.forward(value);
}

}  // namespace

Linear::Linear(std::size_t input_features,
               std::size_t output_features,
               std::uint64_t seed,
               bool with_bias,
               bool trainable)
    : input_features_(nonzero_dimension(input_features, "Linear input features")),
      output_features_(nonzero_dimension(output_features, "Linear output features")),
      weight_(Tensor::random_normal({input_features_, output_features_},
                                    0.0F,
                                    linear_initialization_scale(input_features_),
                                    mix_seed(seed, 0x11ULL),
                                    trainable)),
      bias_(with_bias ? Tensor::zeros({output_features_}, trainable) : Tensor{}),
      with_bias_(with_bias) {}

Tensor Linear::forward(const Tensor& input) const {
    if (input.ndim() != 2U || input.shape()[1] != input_features_) {
        throw std::invalid_argument("Linear input must have shape [rows, input_features]");
    }
    return with_bias_ ? linear_with_bias(input, weight_, bias_) : matmul(input, weight_);
}

std::vector<Tensor*> Linear::parameters() noexcept {
    if (with_bias_) {
        return {&weight_, &bias_};
    }
    return {&weight_};
}

const Tensor& Linear::weight() const noexcept {
    return weight_;
}

const Tensor& Linear::bias() const noexcept {
    return bias_;
}

Embedding::Embedding(std::size_t vocabulary_size,
                     std::size_t embedding_dimension,
                     std::uint64_t seed,
                     bool trainable)
    : weight_(Tensor::random_normal({nonzero_dimension(vocabulary_size, "Embedding vocabulary"),
                                     nonzero_dimension(embedding_dimension, "Embedding dimension")},
                                    0.0F,
                                    0.02F,
                                    mix_seed(seed, 0x21ULL),
                                    trainable)) {}

Tensor Embedding::forward(const std::vector<std::size_t>& token_ids) const {
    if (token_ids.empty()) {
        throw std::invalid_argument("Embedding cannot process an empty token sequence");
    }
    return embedding(weight_, token_ids);
}

std::vector<Tensor*> Embedding::parameters() noexcept {
    return {&weight_};
}

const Tensor& Embedding::weight() const noexcept {
    return weight_;
}

RMSNorm::RMSNorm(std::size_t features, float epsilon, const bool trainable)
    : weight_(Tensor::ones({nonzero_dimension(features, "RMSNorm features")}, trainable)),
      epsilon_(epsilon) {
    if (!(epsilon > 0.0F) || !std::isfinite(epsilon)) {
        throw std::invalid_argument("RMSNorm configuration is invalid");
    }
}

Tensor RMSNorm::forward(const Tensor& input) const {
    return rms_norm(input, weight_, epsilon_);
}

std::vector<Tensor*> RMSNorm::parameters() noexcept {
    return {&weight_};
}

SwiGLU::SwiGLU(std::size_t model_dimension,
               std::size_t hidden_dimension,
               std::uint64_t seed,
               const bool trainable)
    : gate_(model_dimension, hidden_dimension, mix_seed(seed, 0x31ULL), true, trainable),
      value_(model_dimension, hidden_dimension, mix_seed(seed, 0x32ULL), true, trainable),
      output_(hidden_dimension, model_dimension, mix_seed(seed, 0x33ULL), true, trainable) {}

Tensor SwiGLU::forward(const Tensor& input) const {
    profile::Scope profile_scope(profile::Event::swiglu);
    const Tensor gate = gate_.forward(input);
    const Tensor value = value_.forward(input);
    return output_.forward(swiglu_product(gate, value));
}

std::vector<Tensor*> SwiGLU::parameters() noexcept {
    std::vector<Tensor*> result;
    append_parameters(result, gate_.parameters());
    append_parameters(result, value_.parameters());
    append_parameters(result, output_.parameters());
    return result;
}

void KeyValueCache::clear() noexcept {
    key = Tensor{};
    value = Tensor{};
    length_ = 0U;
}

void KeyValueCache::append(const Tensor& next_key,
                           const Tensor& next_value,
                           const std::size_t maximum_sequence_length) {
    if (maximum_sequence_length == 0U || !next_key.defined() || !next_value.defined() ||
        next_key.ndim() != 4U || next_value.ndim() != 4U ||
        next_key.shape()[0] != 1U || next_value.shape()[0] != 1U ||
        next_key.shape()[2] != 1U || next_value.shape()[2] != 1U ||
        next_key.shape()[1] != next_value.shape()[1] ||
        next_key.shape()[3] != next_value.shape()[3]) {
        throw std::invalid_argument("invalid key/value cache append tensors");
    }
    if (length_ >= maximum_sequence_length) {
        throw std::out_of_range("key/value cache exceeds model context");
    }

    const std::size_t heads = next_key.shape()[1];
    const std::size_t features = next_key.shape()[3];
    const std::size_t current_capacity = key.defined() ? key.shape()[2] : 0U;
    if (key.defined() != value.defined() ||
        (key.defined() && (key.ndim() != 4U || value.ndim() != 4U ||
                           key.shape()[0] != 1U || value.shape()[0] != 1U ||
                           key.shape()[1] != heads || value.shape()[1] != heads ||
                           key.shape()[3] != features || value.shape()[3] != features))) {
        throw std::invalid_argument("key/value cache storage is incompatible");
    }

    if (current_capacity <= length_) {
        std::size_t next_capacity = current_capacity == 0U ? 1U : current_capacity;
        while (next_capacity <= length_) {
            if (next_capacity > maximum_sequence_length / 2U) {
                next_capacity = maximum_sequence_length;
                break;
            }
            next_capacity *= 2U;
        }
        Tensor new_key(Shape{1U, heads, next_capacity, features}, 0.0F, false);
        Tensor new_value(Shape{1U, heads, next_capacity, features}, 0.0F, false);
        if (key.defined() && length_ > 0U) {
            for (std::size_t head = 0U; head < heads; ++head) {
                for (std::size_t position = 0U; position < length_; ++position) {
                    const std::size_t old_offset =
                        (head * current_capacity + position) * features;
                    const std::size_t new_offset =
                        (head * next_capacity + position) * features;
                    std::copy_n(key.values().data() + old_offset, features,
                                new_key.mutable_values().data() + new_offset);
                    std::copy_n(value.values().data() + old_offset, features,
                                new_value.mutable_values().data() + new_offset);
                }
            }
        }
        key = std::move(new_key);
        value = std::move(new_value);
    }

    for (std::size_t head = 0U; head < heads; ++head) {
        const std::size_t source_offset = head * features;
        const std::size_t destination_offset =
            (head * key.shape()[2] + length_) * features;
        std::copy_n(next_key.values().data() + source_offset, features,
                    key.mutable_values().data() + destination_offset);
        std::copy_n(next_value.values().data() + source_offset, features,
                    value.mutable_values().data() + destination_offset);
    }
    ++length_;
}

std::size_t KeyValueCache::length() const noexcept {
    return length_;
}

MultiHeadSelfAttention::MultiHeadSelfAttention(const TransformerConfig& config,
                                               std::uint64_t seed)
    : maximum_sequence_length_(validate_config(config).maximum_sequence_length),
      model_dimension_(config.model_dimension),
      query_head_count_(config.attention_head_count),
      key_value_head_count_(config.key_value_head_count),
      head_dimension_(validated_head_dimension(config)),
      rotary_dimension_(validated_rotary_dimension(config)),
      rope_theta_(config.rope_theta),
      rope_table_(shared_rope_table(maximum_sequence_length_, rotary_dimension_, rope_theta_)),
      query_(config.model_dimension,
             config.attention_head_count * validated_head_dimension(config),
             mix_seed(seed, 0x41ULL), true, config.trainable_parameters),
      key_(config.model_dimension,
           config.key_value_head_count * validated_head_dimension(config),
           mix_seed(seed, 0x42ULL), true, config.trainable_parameters),
      value_(config.model_dimension,
             config.key_value_head_count * validated_head_dimension(config),
             mix_seed(seed, 0x43ULL), true, config.trainable_parameters),
      output_(config.attention_head_count * validated_head_dimension(config),
              config.model_dimension,
              mix_seed(seed, 0x44ULL), true, config.trainable_parameters),
      query_norm_(std::nullopt),
      key_norm_(std::nullopt) {
    (void)validate_config(config);
    if (config.qk_normalization) {
        query_norm_.emplace(head_dimension_, config.rms_epsilon, config.trainable_parameters);
        key_norm_.emplace(head_dimension_, config.rms_epsilon, config.trainable_parameters);
    }
}

Tensor MultiHeadSelfAttention::forward(const Tensor& input) const {
    if (input.ndim() != 2U || input.shape()[1] != model_dimension_ || input.shape()[0] == 0U) {
        throw std::invalid_argument("self-attention input must have shape [sequence, model_dimension]");
    }
    Tensor query = split_attention_heads(query_.forward(input), query_head_count_);
    Tensor key = split_attention_heads(key_.forward(input), key_value_head_count_);
    Tensor value = split_attention_heads(value_.forward(input), key_value_head_count_);
    if (query_norm_.has_value()) {
        query = normalize_attention_heads(query, *query_norm_);
        key = normalize_attention_heads(key, *key_norm_);
    }
    query = apply_rope(query, rope_table_);
    key = apply_rope(key, rope_table_);
    const Tensor attended = scaled_dot_product_attention(query, key, value, true);
    return output_.forward(merge_attention_heads(attended));
}

Tensor MultiHeadSelfAttention::forward_step(const Tensor& input,
                                            KeyValueCache& cache,
                                            std::size_t position) const {
    if (position >= maximum_sequence_length_ || input.ndim() != 2U ||
        input.shape()[0] != 1U || input.shape()[1] != model_dimension_) {
        throw std::invalid_argument("attention step input must have shape [1, model_dimension]");
    }
    if (cache.length() != position) {
        throw std::invalid_argument("attention cache position does not match the decode position");
    }
    Tensor query = split_attention_heads(query_.forward(input), query_head_count_);
    Tensor key = split_attention_heads(key_.forward(input), key_value_head_count_);
    Tensor value = split_attention_heads(value_.forward(input), key_value_head_count_);
    if (query_norm_.has_value()) {
        query = normalize_attention_heads(query, *query_norm_);
        key = normalize_attention_heads(key, *key_norm_);
    }
    query = apply_rope(query, rope_table_, position);
    key = apply_rope(key, rope_table_, position);

    cache.append(key, value, maximum_sequence_length_);
    const Tensor attended = scaled_dot_product_attention(
        query, cache.key, cache.value, true, position, cache.length());
    return output_.forward(merge_attention_heads(attended));
}

std::vector<Tensor*> MultiHeadSelfAttention::parameters() noexcept {
    std::vector<Tensor*> result;
    append_parameters(result, query_.parameters());
    append_parameters(result, key_.parameters());
    append_parameters(result, value_.parameters());
    append_parameters(result, output_.parameters());
    if (query_norm_.has_value()) {
        append_parameters(result, query_norm_->parameters());
        append_parameters(result, key_norm_->parameters());
    }
    return result;
}

TransformerBlock::TransformerBlock(const TransformerConfig& config, std::uint64_t seed)
    : activation_checkpointing_(config.activation_checkpointing),
      attention_norm_(config.model_dimension, config.rms_epsilon, config.trainable_parameters),
      attention_(config, mix_seed(seed, 0x51ULL)),
      feed_forward_norm_(config.model_dimension, config.rms_epsilon, config.trainable_parameters),
      feed_forward_(config.model_dimension,
                    config.feed_forward_dimension,
                    mix_seed(seed, 0x52ULL),
                    config.trainable_parameters) {}

Tensor TransformerBlock::forward_uncheckpointed(const Tensor& input) const {
    const Tensor attention_output = attention_.forward(attention_norm_.forward(input));
    const Tensor attention_residual = input + attention_output;
    const Tensor feed_forward_output = feed_forward_.forward(feed_forward_norm_.forward(attention_residual));
    return attention_residual + feed_forward_output;
}

Tensor TransformerBlock::forward(const Tensor& input) const {
    if (activation_checkpointing_ && gradients_enabled() && input.requires_grad()) {
        return activation_checkpoint(input, [this](const Tensor& replay_input) {
            return forward_uncheckpointed(replay_input);
        });
    }
    return forward_uncheckpointed(input);
}

Tensor TransformerBlock::forward_step(const Tensor& input,
                                      KeyValueCache& cache,
                                      std::size_t position) const {
    const Tensor attention_output =
        attention_.forward_step(attention_norm_.forward(input), cache, position);
    const Tensor attention_residual = input + attention_output;
    const Tensor feed_forward_output = feed_forward_.forward(feed_forward_norm_.forward(attention_residual));
    return attention_residual + feed_forward_output;
}

std::vector<Tensor*> TransformerBlock::parameters() noexcept {
    std::vector<Tensor*> result;
    append_parameters(result, attention_norm_.parameters());
    append_parameters(result, attention_.parameters());
    append_parameters(result, feed_forward_norm_.parameters());
    append_parameters(result, feed_forward_.parameters());
    return result;
}

TransformerModel::TransformerModel(TransformerConfig config)
    : config_(validate_config(std::move(config))),
      token_embedding_(config_.vocabulary_size, config_.model_dimension,
                       mix_seed(config_.seed, 0x61ULL), config_.trainable_parameters),
      blocks_(),
      final_norm_(config_.model_dimension, config_.rms_epsilon,
                  config_.trainable_parameters) {
    blocks_.reserve(config_.layer_count);
    for (std::size_t layer = 0U; layer < config_.layer_count; ++layer) {
        blocks_.emplace_back(config_, mix_seed(config_.seed, 0x100ULL + layer));
    }
}

Tensor TransformerModel::project_to_vocabulary(const Tensor& hidden) const {
    // Weight tying shares the token embedding matrix with the output head.
    // Keep this on the general matrix-multiply path: it dispatches to the
    // configured BLAS backend on CPU.  A bespoke dot-product loop here was
    // substantially slower for the large vocabulary projection.
    return matmul(hidden, token_embedding_.weight().transpose());
}

Tensor TransformerModel::forward(const std::vector<std::size_t>& token_ids) const {
    profile::Scope profile_scope(profile::Event::forward);
    if (token_ids.empty() || token_ids.size() > config_.maximum_sequence_length) {
        throw std::invalid_argument("input sequence is empty or exceeds the model context length");
    }
    Tensor hidden = token_embedding_.forward(token_ids);
    for (const TransformerBlock& block : blocks_) {
        hidden = block.forward(hidden);
    }
    return project_to_vocabulary(final_norm_.forward(hidden));
}

Tensor TransformerModel::forward_with_guidance(
    const std::vector<std::size_t>& token_ids,
    const agentari::neuron::NeuronGuidance& guidance) const {
    if (token_ids.empty() || token_ids.size() > config_.maximum_sequence_length) {
        throw std::invalid_argument("input sequence is empty or exceeds the model context length");
    }
    Tensor hidden = token_embedding_.forward(token_ids);
    for (const TransformerBlock& block : blocks_) {
        hidden = block.forward(hidden);
        // NeuronGuidance returns a detached residual by design. This preserves
        // a transparent, lossless gradient path through the Transformer while
        // still allowing custom scalar neuron families to steer activations.
        hidden = hidden + guidance.forward(hidden);
    }
    return project_to_vocabulary(final_norm_.forward(hidden));
}

Tensor TransformerModel::loss(const std::vector<std::size_t>& input_ids,
                              const std::vector<std::size_t>& target_ids) const {
    if (input_ids.size() != target_ids.size() || input_ids.empty()) {
        throw std::invalid_argument("input and target sequences must be non-empty and equally sized");
    }
    return cross_entropy(forward(input_ids), target_ids);
}

Tensor TransformerModel::loss_with_guidance(
    const std::vector<std::size_t>& input_ids,
    const std::vector<std::size_t>& target_ids,
    const agentari::neuron::NeuronGuidance& guidance) const {
    if (input_ids.size() != target_ids.size() || input_ids.empty()) {
        throw std::invalid_argument("input and target sequences must be non-empty and equally sized");
    }
    return cross_entropy(forward_with_guidance(input_ids, guidance), target_ids);
}

Tensor TransformerModel::step(std::size_t token_id,
                              std::vector<KeyValueCache>& cache,
                              std::size_t position) const {
    if (token_id >= config_.vocabulary_size || position >= config_.maximum_sequence_length ||
        cache.size() != blocks_.size()) {
        throw std::invalid_argument("invalid Transformer decoding step");
    }
    Tensor hidden = token_embedding_.forward({token_id});
    for (std::size_t layer = 0U; layer < blocks_.size(); ++layer) {
        hidden = blocks_[layer].forward_step(hidden, cache[layer], position);
    }
    return project_to_vocabulary(final_norm_.forward(hidden));
}

std::vector<std::size_t> TransformerModel::generate(const std::vector<std::size_t>& prompt,
                                                    const GenerationConfig& generation) const {
    if (prompt.empty() || prompt.size() > config_.maximum_sequence_length ||
        generation.maximum_new_tokens > config_.maximum_sequence_length - prompt.size()) {
        throw std::invalid_argument("generation request exceeds the model context length");
    }
    if (generation.temperature < 0.0F || !std::isfinite(generation.temperature) ||
        generation.top_p <= 0.0F || generation.top_p > 1.0F ||
        generation.repetition_penalty < 1.0F ||
        !std::isfinite(generation.top_p) ||
        !std::isfinite(generation.repetition_penalty)) {
        throw std::invalid_argument("generation sampling settings are invalid");
    }

    NoGradGuard no_grad;
    std::mt19937_64 generator(generation.seed);
    std::vector<KeyValueCache> cache(blocks_.size());
    std::vector<std::size_t> result = prompt;
    Tensor logits;
    std::size_t position = 0U;
    for (const std::size_t token : prompt) {
        logits = step(token, cache, position);
        ++position;
    }
    for (std::size_t generated = 0U; generated < generation.maximum_new_tokens; ++generated) {
        const std::size_t token = sample_logits(logits, generation, result, generator).token;
        result.push_back(token);
        logits = step(token, cache, position);
        ++position;
    }
    return result;
}

std::vector<GenerationBranch> TransformerModel::generate_branches(
    const std::vector<std::size_t>& prompt,
    const MultiBranchGenerationConfig& branches) const {
    if (branches.branch_count == 0U || branches.branch_count > 64U) {
        throw std::invalid_argument("generation branch count must be between one and 64");
    }
    const GenerationConfig& generation = branches.generation;
    if (prompt.empty() || prompt.size() > config_.maximum_sequence_length ||
        generation.maximum_new_tokens > config_.maximum_sequence_length - prompt.size()) {
        throw std::invalid_argument("multi-branch generation exceeds model context length");
    }
    if (generation.temperature < 0.0F || !std::isfinite(generation.temperature) ||
        generation.top_p <= 0.0F || generation.top_p > 1.0F ||
        generation.repetition_penalty < 1.0F || !std::isfinite(generation.top_p) ||
        !std::isfinite(generation.repetition_penalty)) {
        throw std::invalid_argument("multi-branch sampling settings are invalid");
    }

    NoGradGuard no_grad;
    std::vector<GenerationBranch> result;
    result.reserve(branches.branch_count);
    for (std::size_t branch_index = 0U; branch_index < branches.branch_count;
         ++branch_index) {
        const std::uint64_t branch_seed =
            mix_seed(generation.seed, 0xB12A'0000ULL + branch_index);
        std::mt19937_64 random(branch_seed);
        std::vector<KeyValueCache> cache(blocks_.size());
        std::vector<std::size_t> tokens = prompt;
        Tensor logits;
        std::size_t position = 0U;
        for (const std::size_t token : prompt) {
            logits = step(token, cache, position++);
        }
        double score = 0.0;
        for (std::size_t generated = 0U;
             generated < generation.maximum_new_tokens; ++generated) {
            const SampledToken sampled = sample_logits(logits, generation, tokens, random);
            tokens.push_back(sampled.token);
            score += sampled.log_probability;
            logits = step(sampled.token, cache, position++);
        }
        result.push_back(GenerationBranch{
            .tokens = std::move(tokens),
            .log_probability = score,
            .seed = branch_seed,
        });
    }
    std::stable_sort(result.begin(), result.end(),
                     [](const GenerationBranch& left, const GenerationBranch& right) {
        return left.log_probability > right.log_probability;
    });
    return result;
}

std::vector<Tensor*> TransformerModel::parameters() noexcept {
    std::vector<Tensor*> result;
    append_parameters(result, token_embedding_.parameters());
    for (TransformerBlock& block : blocks_) {
        append_parameters(result, block.parameters());
    }
    append_parameters(result, final_norm_.parameters());
    return result;
}

std::size_t TransformerModel::parameter_count() const noexcept {
    std::size_t count = token_embedding_.weight().numel();
    const std::size_t head_dimension = config_.model_dimension / config_.attention_head_count;
    const std::size_t query_width = saturating_size_product(config_.attention_head_count,
                                                            head_dimension);
    const std::size_t key_value_width = saturating_size_product(config_.key_value_head_count,
                                                                 head_dimension);
    const std::size_t attention_parameters = saturating_size_sum(
        saturating_size_sum(saturating_size_product(config_.model_dimension, query_width),
                            query_width),
        saturating_size_product(
            2U,
            saturating_size_sum(saturating_size_product(config_.model_dimension, key_value_width),
                                key_value_width)));
    const std::size_t attention_with_output = saturating_size_sum(
        attention_parameters,
        saturating_size_sum(saturating_size_product(query_width, config_.model_dimension),
                            config_.model_dimension));
    const std::size_t feed_forward_parameters = saturating_size_sum(
        saturating_size_product(
            2U,
            saturating_size_sum(saturating_size_product(config_.model_dimension,
                                                         config_.feed_forward_dimension),
                                config_.feed_forward_dimension)),
        saturating_size_sum(saturating_size_product(config_.feed_forward_dimension,
                                                     config_.model_dimension),
                            config_.model_dimension));
    const std::size_t normalization_parameters =
        saturating_size_sum(
            saturating_size_product(config_.model_dimension, 2U),
            config_.qk_normalization
                ? saturating_size_product(head_dimension, 2U)
                : 0U);
    const std::size_t per_layer = saturating_size_sum(
        saturating_size_sum(attention_with_output, feed_forward_parameters),
        normalization_parameters);
    count = saturating_size_sum(count, saturating_size_product(config_.layer_count, per_layer));
    return saturating_size_sum(count, config_.model_dimension);
}

const TransformerConfig& TransformerModel::config() const noexcept {
    return config_;
}

AdamW::AdamW(std::vector<Tensor*> parameters,
             float learning_rate,
             float beta1,
             float beta2,
             float epsilon,
             float weight_decay,
             const StateStorage state_storage,
             std::filesystem::path state_directory)
    : parameters_(std::move(parameters)),
      first_moment_(),
      second_moment_(),
      state_storage_(state_storage),
      state_directory_(std::move(state_directory)),
      learning_rate_(learning_rate),
      beta1_(beta1),
      beta2_(beta2),
      epsilon_(epsilon),
      weight_decay_(weight_decay) {
    if (parameters_.empty() || !std::isfinite(learning_rate_) || !std::isfinite(beta1_) ||
        !std::isfinite(beta2_) || !std::isfinite(epsilon_) || !std::isfinite(weight_decay_) ||
        !(learning_rate_ > 0.0F) || !(beta1_ >= 0.0F && beta1_ < 1.0F) ||
        !(beta2_ >= 0.0F && beta2_ < 1.0F) || !(epsilon_ > 0.0F) || weight_decay_ < 0.0F) {
        throw std::invalid_argument("AdamW hyperparameters are invalid");
    }
    first_moment_.reserve(parameters_.size());
    second_moment_.reserve(parameters_.size());
    for (const Tensor* parameter : parameters_) {
        if (parameter == nullptr || !parameter->requires_grad()) {
            throw std::invalid_argument("AdamW requires non-null trainable parameters");
        }
    }
    if (uses_streamed_state()) {
        initialize_streamed_state();
    } else {
        for (const Tensor* parameter : parameters_) {
            first_moment_.emplace_back(parameter->numel(), 0.0F);
            second_moment_.emplace_back(parameter->numel(), 0.0F);
        }
    }
}

void AdamW::initialize_streamed_state() {
    if (state_directory_.empty()) {
        throw std::invalid_argument("streamed AdamW state requires a directory");
    }
    std::error_code error;
    std::filesystem::create_directories(state_directory_, error);
    if (error) {
        throw std::runtime_error("could not create streamed AdamW state directory: " +
                                 error.message());
    }
    streamed_moment_offsets_.clear();
    streamed_moment_offsets_.reserve(parameters_.size());
    std::uint64_t total_bytes = 0U;
    for (const Tensor* parameter : parameters_) {
        const std::size_t element_count = parameter->numel();
        const std::size_t element_bytes = streamed_moment_element_bytes();
        if (element_count > std::numeric_limits<std::uint64_t>::max() / element_bytes) {
            throw std::overflow_error("streamed AdamW state size overflow");
        }
        const std::uint64_t byte_count =
            static_cast<std::uint64_t>(element_count) * element_bytes;
        if (byte_count > std::numeric_limits<std::uint64_t>::max() - total_bytes) {
            throw std::overflow_error("streamed AdamW state size overflow");
        }
        streamed_moment_offsets_.push_back(total_bytes);
        total_bytes += byte_count;
    }
    if (total_bytes >
        static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max())) {
        throw std::overflow_error("streamed AdamW state file is too large");
    }

    const auto initialize_file = [total_bytes](const std::filesystem::path& path) {
        std::ofstream output(path, std::ios::binary | std::ios::trunc);
        if (!output) {
            throw std::runtime_error("could not create streamed AdamW state file: " +
                                     path.string());
        }
        if (total_bytes > 0U) {
            output.seekp(static_cast<std::streamoff>(total_bytes - 1U));
            output.put('\0');
        }
        output.flush();
        if (!output) {
            throw std::runtime_error("could not initialize streamed AdamW state file: " +
                                     path.string());
        }
    };
    initialize_file(streamed_moment_path(false));
    initialize_file(streamed_moment_path(true));

    constexpr std::size_t io_buffer_bytes = 1024U * 1024U;
    first_moment_io_buffer_.assign(io_buffer_bytes, '\0');
    second_moment_io_buffer_.assign(io_buffer_bytes, '\0');
    // pubsetbuf must be called before open. It is a bounded staging buffer,
    // not an additional copy of the optimizer state.
    (void)first_moment_stream_.rdbuf()->pubsetbuf(first_moment_io_buffer_.data(),
                                                   static_cast<std::streamsize>(io_buffer_bytes));
    (void)second_moment_stream_.rdbuf()->pubsetbuf(second_moment_io_buffer_.data(),
                                                    static_cast<std::streamsize>(io_buffer_bytes));
    first_moment_stream_.open(streamed_moment_path(false),
                              std::ios::binary | std::ios::in | std::ios::out);
    second_moment_stream_.open(streamed_moment_path(true),
                               std::ios::binary | std::ios::in | std::ios::out);
    if (!first_moment_stream_ || !second_moment_stream_) {
        throw std::runtime_error("could not open streamed AdamW moment files");
    }
}

std::filesystem::path AdamW::streamed_moment_path(const bool second) const {
    const char* extension = uses_bf16_streamed_state() ? "bf16" : "fp32";
    return state_directory_ /
           (std::string(second ? "second-moments." : "first-moments.") + extension);
}

std::uint64_t AdamW::streamed_moment_offset(const std::size_t parameter_index) const {
    if (parameter_index >= streamed_moment_offsets_.size()) {
        throw std::out_of_range("streamed AdamW parameter index is outside the optimizer");
    }
    return streamed_moment_offsets_[parameter_index];
}

std::fstream& AdamW::streamed_moment_stream(const bool second) const {
    std::fstream& stream = second ? second_moment_stream_ : first_moment_stream_;
    if (!stream.is_open()) {
        throw std::runtime_error("streamed AdamW moment file is not open");
    }
    return stream;
}

bool AdamW::uses_bf16_streamed_state() const noexcept {
    return state_storage_ == StateStorage::streamed_bf16;
}

std::size_t AdamW::streamed_moment_element_bytes() const noexcept {
    return uses_bf16_streamed_state() ? sizeof(std::uint16_t) : sizeof(float);
}

std::vector<float> AdamW::read_streamed_moment(const std::size_t parameter_index,
                                               const bool second) const {
    std::vector<float> values;
    read_streamed_moment_into(parameter_index, second, values);
    return values;
}

void AdamW::read_streamed_moment_into(const std::size_t parameter_index,
                                      const bool second,
                                      std::vector<float>& values) const {
    if (parameter_index >= parameters_.size()) {
        throw std::out_of_range("streamed AdamW parameter index is outside the optimizer");
    }
    // The following read overwrites every element. resize() retains an
    // existing shard without redundantly clearing it between optimizer steps.
    values.resize(parameters_[parameter_index]->numel());
    const std::size_t byte_count = values.size() * streamed_moment_element_bytes();
    profile::Scope profile_scope(profile::Event::optimizer_moment_read, byte_count);
    if (!values.empty()) {
        std::fstream& input = streamed_moment_stream(second);
        input.clear();
        input.seekg(static_cast<std::streamoff>(streamed_moment_offset(parameter_index)),
                    std::ios::beg);
        if (uses_bf16_streamed_state()) {
            streamed_bf16_scratch_.resize(values.size());
            input.read(reinterpret_cast<char*>(streamed_bf16_scratch_.data()),
                       static_cast<std::streamsize>(byte_count));
            parallel::Config conversion_config;
            conversion_config.grain_size = 32768U;
            conversion_config.minimum_parallel_work = 262144U;
            parallel::parallel_for(0U, values.size(), [&](const std::size_t index) {
                values[index] = bf16_to_float(streamed_bf16_scratch_[index]);
            }, conversion_config);
        } else {
            input.read(reinterpret_cast<char*>(values.data()),
                       static_cast<std::streamsize>(byte_count));
        }
        if (input.gcount() != static_cast<std::streamsize>(byte_count) || !input) {
            throw std::runtime_error("streamed AdamW state file is truncated: " +
                                     streamed_moment_path(second).string());
        }
    }
}

void AdamW::write_streamed_moment(const std::size_t parameter_index,
                                  const bool second,
                                  const std::vector<float>& values) const {
    if (parameter_index >= parameters_.size() ||
        values.size() != parameters_[parameter_index]->numel()) {
        throw std::invalid_argument("streamed AdamW state shape does not match parameter");
    }
    const std::size_t byte_count = values.size() * streamed_moment_element_bytes();
    profile::Scope profile_scope(profile::Event::optimizer_moment_write, byte_count);
    if (!values.empty()) {
        std::fstream& output = streamed_moment_stream(second);
        output.clear();
        output.seekp(static_cast<std::streamoff>(streamed_moment_offset(parameter_index)),
                     std::ios::beg);
        if (uses_bf16_streamed_state()) {
            streamed_bf16_scratch_.resize(values.size());
            parallel::Config conversion_config;
            conversion_config.grain_size = 32768U;
            conversion_config.minimum_parallel_work = 262144U;
            parallel::parallel_for(0U, values.size(), [&](const std::size_t index) {
                streamed_bf16_scratch_[index] = float_to_bf16(values[index]);
            }, conversion_config);
            output.write(reinterpret_cast<const char*>(streamed_bf16_scratch_.data()),
                         static_cast<std::streamsize>(byte_count));
        } else {
            output.write(reinterpret_cast<const char*>(values.data()),
                         static_cast<std::streamsize>(byte_count));
        }
        if (!output) {
            throw std::runtime_error("could not write streamed AdamW state file: " +
                                     streamed_moment_path(second).string());
        }
    }
}

void AdamW::step(const float gradient_scale) {
    profile::Scope profile_scope(profile::Event::optimizer);
    if (requires_reload_) {
        throw std::logic_error(
            "AdamW is poisoned by a failed update; reload a known-good checkpoint first");
    }
    if (!(gradient_scale >= 0.0F) || !std::isfinite(gradient_scale)) {
        throw std::invalid_argument("AdamW gradient scale must be finite and non-negative");
    }
    if (uses_streamed_state()) {
        step_streamed(gradient_scale);
        return;
    }
    if (update_count_ == std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error("AdamW update count overflow");
    }
    const std::size_t next_update_count = update_count_ + 1U;
    const float first_correction = 1.0F - std::pow(beta1_, static_cast<float>(next_update_count));
    const float second_correction = 1.0F - std::pow(beta2_, static_cast<float>(next_update_count));
    if (!(first_correction > 0.0F) || !(second_correction > 0.0F) ||
        !std::isfinite(first_correction) || !std::isfinite(second_correction)) {
        throw std::runtime_error("AdamW bias correction became non-finite");
    }

    // Preflight the entire update before mutating any parameter. This keeps a
    // bad gradient or checkpoint from leaving half an optimizer step applied.
    const float decay_factor = 1.0F - learning_rate_ * weight_decay_;
    if (!std::isfinite(decay_factor)) {
        throw std::runtime_error("AdamW decay factor became non-finite");
    }
    for (std::size_t parameter_index = 0U; parameter_index < parameters_.size(); ++parameter_index) {
        const Tensor& parameter = *parameters_[parameter_index];
        const auto& gradient = parameter.grad_values();
        const auto& first = first_moment_[parameter_index];
        const auto& second = second_moment_[parameter_index];
        if (gradient.size() != parameter.numel() || first.size() != parameter.numel() ||
            second.size() != parameter.numel()) {
            throw std::runtime_error("AdamW parameter, gradient, or moment sizes disagree");
        }
        for (std::size_t value_index = 0U; value_index < parameter.numel(); ++value_index) {
            const float current = parameter.values()[value_index];
            const float gradient_value = gradient[value_index] * gradient_scale;
            const float previous_first = first[value_index];
            const float previous_second = second[value_index];
            if (!std::isfinite(current) || !std::isfinite(gradient_value) ||
                !std::isfinite(previous_first) || !std::isfinite(previous_second)) {
                throw std::runtime_error("AdamW encountered a non-finite parameter, gradient, or moment");
            }
            const float next_first = beta1_ * previous_first +
                                     (1.0F - beta1_) * gradient_value;
            const float next_second = beta2_ * previous_second +
                                      (1.0F - beta2_) * gradient_value * gradient_value;
            const float first_hat = next_first / first_correction;
            const float second_hat = next_second / second_correction;
            const float adaptive_update = first_hat / (std::sqrt(second_hat) + epsilon_);
            const float next_value = current * decay_factor - learning_rate_ * adaptive_update;
            if (!std::isfinite(next_first) || !std::isfinite(next_second) ||
                !std::isfinite(first_hat) || !std::isfinite(second_hat) ||
                !std::isfinite(adaptive_update) || !std::isfinite(next_value)) {
                throw std::runtime_error("AdamW update became non-finite");
            }
        }
    }

    parallel::Config parallel_config;
    parallel_config.minimum_parallel_work = 1U;
    bool mutation_started = false;
    try {
        mutation_started = true;
        parallel::parallel_for(0U, parameters_.size(), [&](std::size_t parameter_index) {
            Tensor& parameter = *parameters_[parameter_index];
            const auto& gradient = parameter.grad_values();
            auto& first = first_moment_[parameter_index];
            auto& second = second_moment_[parameter_index];
            std::vector<float>& values = parameter.mutable_values();
            for (std::size_t value_index = 0U; value_index < parameter.numel(); ++value_index) {
                const float gradient_value = gradient[value_index] * gradient_scale;
                first[value_index] = beta1_ * first[value_index] +
                                     (1.0F - beta1_) * gradient_value;
                second[value_index] = beta2_ * second[value_index] +
                                      (1.0F - beta2_) * gradient_value * gradient_value;
                const float first_hat = first[value_index] / first_correction;
                const float second_hat = second[value_index] / second_correction;
                const float adaptive_update = first_hat / (std::sqrt(second_hat) + epsilon_);
                values[value_index] *= decay_factor;
                values[value_index] -= learning_rate_ * adaptive_update;
            }
            notify_tensor_data_modified(values.data());
        }, parallel_config);
        update_count_ = next_update_count;
    } catch (...) {
        if (mutation_started) {
            requires_reload_ = true;
        }
        throw;
    }
}

void AdamW::step_streamed(const float gradient_scale) {
    if (update_count_ == std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error("AdamW update count overflow");
    }
    const std::size_t next_update_count = update_count_ + 1U;
    const float first_correction = 1.0F - std::pow(beta1_, static_cast<float>(next_update_count));
    const float second_correction = 1.0F - std::pow(beta2_, static_cast<float>(next_update_count));
    if (!(first_correction > 0.0F) || !(second_correction > 0.0F) ||
        !std::isfinite(first_correction) || !std::isfinite(second_correction)) {
        throw std::runtime_error("AdamW bias correction became non-finite");
    }
    const float decay_factor = 1.0F - learning_rate_ * weight_decay_;
    if (!std::isfinite(decay_factor)) {
        throw std::runtime_error("AdamW decay factor became non-finite");
    }

    // Stream one tensor's moments at a time to bound resident memory, while
    // splitting large, element-independent scans across the persistent worker
    // pool. A coarse grain avoids an atomic scheduling operation per scalar.
    parallel::Config value_parallel_config;
    // One pool rendezvous per small/medium parameter tensor costs more than
    // the scalar AdamW arithmetic. Reserve parallel workers for genuinely
    // large contiguous shards; this does not alter the independent update
    // formula or its storage format.
    value_parallel_config.grain_size = 32768U;
    value_parallel_config.minimum_parallel_work = 262144U;

    // The trainer already rejects non-finite aggregate gradients before this
    // point.  Re-reading every 5+ GiB moment bank solely for a redundant
    // preflight made each update storage-bound.  Validate each shard while it
    // is loaded for the update; if an unexpected I/O or numeric failure occurs
    // after mutation begins, the fail-stop guard below requires a checkpoint
    // reload rather than allowing mixed optimizer state to continue.
    bool mutation_started = false;
    try {
        for (std::size_t parameter_index = 0U; parameter_index < parameters_.size();
             ++parameter_index) {
            Tensor& parameter = *parameters_[parameter_index];
            const auto& gradient = parameter.grad_values();
            maybe_inject_failure(FailureInjectionPoint::streamed_update_read);
            read_streamed_moment_into(parameter_index, false, streamed_first_scratch_);
            maybe_inject_failure(FailureInjectionPoint::streamed_update_read);
            read_streamed_moment_into(parameter_index, true, streamed_second_scratch_);
            std::vector<float>& first = streamed_first_scratch_;
            std::vector<float>& second = streamed_second_scratch_;
            if (gradient.size() != parameter.numel() || first.size() != parameter.numel() ||
                second.size() != parameter.numel()) {
                throw std::runtime_error("AdamW parameter, gradient, or moment sizes disagree");
            }
            mutation_started = true;
            std::vector<float>& values = parameter.mutable_values();
            parallel::parallel_for(0U, parameter.numel(), [&](const std::size_t value_index) {
                const float gradient_value = gradient[value_index] * gradient_scale;
                const float current = parameter.values()[value_index];
                if (!std::isfinite(current) || !std::isfinite(gradient_value) ||
                    !std::isfinite(first[value_index]) || !std::isfinite(second[value_index])) {
                    throw std::runtime_error("AdamW encountered a non-finite parameter, gradient, or moment");
                }
                first[value_index] = beta1_ * first[value_index] +
                                     (1.0F - beta1_) * gradient_value;
                second[value_index] = beta2_ * second[value_index] +
                                  (1.0F - beta2_) * gradient_value * gradient_value;
                const float first_hat = first[value_index] / first_correction;
                const float second_hat = second[value_index] / second_correction;
                const float adaptive_update = first_hat / (std::sqrt(second_hat) + epsilon_);
                const float next_value = current * decay_factor - learning_rate_ * adaptive_update;
                if (!std::isfinite(first[value_index]) || !std::isfinite(second[value_index]) ||
                    !std::isfinite(first_hat) || !std::isfinite(second_hat) ||
                    !std::isfinite(adaptive_update) || !std::isfinite(next_value)) {
                    throw std::runtime_error("AdamW update became non-finite");
                }
                values[value_index] = next_value;
            }, value_parallel_config);
            notify_tensor_data_modified(values.data());
            maybe_inject_failure(FailureInjectionPoint::streamed_update_write);
            write_streamed_moment(parameter_index, false, first);
            maybe_inject_failure(FailureInjectionPoint::streamed_update_write);
            write_streamed_moment(parameter_index, true, second);
        }
        update_count_ = next_update_count;
    } catch (...) {
        if (mutation_started) {
            requires_reload_ = true;
        }
        throw;
    }
}

void AdamW::zero_grad() {
    profile::Scope profile_scope(profile::Event::gradient_clear);
    parallel::Config parallel_config;
    parallel_config.minimum_parallel_work = 1U;
    parallel::parallel_for(0U, parameters_.size(), [&](std::size_t parameter_index) {
        parameters_[parameter_index]->zero_grad();
    }, parallel_config);
}

float AdamW::learning_rate() const noexcept {
    return learning_rate_;
}

void AdamW::set_learning_rate(const float learning_rate) {
    if (!(learning_rate > 0.0F) || !std::isfinite(learning_rate)) {
        throw std::invalid_argument("AdamW learning rate must be finite and positive");
    }
    learning_rate_ = learning_rate;
}

std::size_t AdamW::update_count() const noexcept {
    return update_count_;
}

bool AdamW::requires_reload() const noexcept {
    return requires_reload_;
}

void AdamW::mark_reload_required() noexcept {
    requires_reload_ = true;
}

void AdamW::mark_reload_complete() noexcept {
    requires_reload_ = false;
}

void AdamW::set_failure_injection_for_tests(
    const std::optional<FailureInjection> injection) noexcept {
    failure_injection_ = injection;
    failure_injection_count_ = 0U;
}

void AdamW::maybe_inject_failure(const FailureInjectionPoint point) {
    if (!failure_injection_.has_value() || failure_injection_->point != point) {
        return;
    }
    if (failure_injection_count_ == std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error("AdamW failure injection counter overflow");
    }
    ++failure_injection_count_;
    if (failure_injection_->occurrence != 0U &&
        failure_injection_count_ == failure_injection_->occurrence) {
        throw std::runtime_error("injected streamed AdamW I/O failure");
    }
}

AdamW::State AdamW::state() const {
    if (uses_streamed_state()) {
        throw std::logic_error(
            "whole AdamW state snapshots are unavailable for streamed_fp32; "
            "serialize moment pairs incrementally");
    }
    State result;
    result.update_count = update_count_;
    result.first_moment.reserve(parameters_.size());
    result.second_moment.reserve(parameters_.size());
    for (std::size_t index = 0U; index < parameters_.size(); ++index) {
        result.first_moment.push_back(first_moment_copy(index));
        result.second_moment.push_back(second_moment_copy(index));
    }
    return result;
}

const std::vector<std::vector<float>>& AdamW::first_moments() const {
    if (uses_streamed_state()) {
        throw std::logic_error(
            "whole AdamW moment snapshots are unavailable for streamed_fp32; "
            "use first_moment_copy(index)");
    }
    return first_moment_;
}

const std::vector<std::vector<float>>& AdamW::second_moments() const {
    if (uses_streamed_state()) {
        throw std::logic_error(
            "whole AdamW moment snapshots are unavailable for streamed_fp32; "
            "use second_moment_copy(index)");
    }
    return second_moment_;
}

std::vector<float> AdamW::first_moment_copy(const std::size_t parameter_index) const {
    if (parameter_index >= parameters_.size()) {
        throw std::out_of_range("AdamW first moment index is outside the optimizer");
    }
    return uses_streamed_state() ? read_streamed_moment(parameter_index, false)
                                 : first_moment_[parameter_index];
}

std::vector<float> AdamW::second_moment_copy(const std::size_t parameter_index) const {
    if (parameter_index >= parameters_.size()) {
        throw std::out_of_range("AdamW second moment index is outside the optimizer");
    }
    return uses_streamed_state() ? read_streamed_moment(parameter_index, true)
                                 : second_moment_[parameter_index];
}

bool AdamW::uses_streamed_state() const noexcept {
    return state_storage_ == StateStorage::streamed_fp32 ||
           state_storage_ == StateStorage::streamed_bf16;
}

void AdamW::load_moment_pair(const std::size_t parameter_index,
                             std::vector<float> first,
                             std::vector<float> second) {
    if (parameter_index >= parameters_.size() ||
        first.size() != parameters_[parameter_index]->numel() ||
        second.size() != parameters_[parameter_index]->numel()) {
        throw std::invalid_argument("AdamW streamed moment shape does not match optimizer");
    }
    for (const float value : first) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("AdamW first moment contains a non-finite value");
        }
    }
    for (const float value : second) {
        if (!std::isfinite(value) || value < 0.0F) {
            throw std::invalid_argument("AdamW second moment contains an invalid value");
        }
    }
    if (uses_streamed_state()) {
        write_streamed_moment(parameter_index, false, first);
        write_streamed_moment(parameter_index, true, second);
    } else {
        first_moment_[parameter_index] = std::move(first);
        second_moment_[parameter_index] = std::move(second);
    }
}

void AdamW::set_update_count(const std::size_t update_count) noexcept {
    update_count_ = update_count;
}

void AdamW::load_state(State state) {
    if (state.first_moment.size() != parameters_.size() ||
        state.second_moment.size() != parameters_.size()) {
        throw std::invalid_argument("AdamW state parameter count does not match optimizer");
    }
    for (std::size_t index = 0U; index < parameters_.size(); ++index) {
        if (state.first_moment[index].size() != parameters_[index]->numel() ||
            state.second_moment[index].size() != parameters_[index]->numel()) {
            throw std::invalid_argument("AdamW state tensor size does not match optimizer");
        }
        for (const float value : state.first_moment[index]) {
            if (!std::isfinite(value)) {
                throw std::invalid_argument("AdamW first moment contains a non-finite value");
            }
        }
        for (const float value : state.second_moment[index]) {
            if (!std::isfinite(value) || value < 0.0F) {
                throw std::invalid_argument("AdamW second moment contains an invalid value");
            }
        }
    }
    update_count_ = state.update_count;
    if (uses_streamed_state()) {
        for (std::size_t index = 0U; index < parameters_.size(); ++index) {
            load_moment_pair(index,
                             std::move(state.first_moment[index]),
                             std::move(state.second_moment[index]));
        }
    } else {
        first_moment_ = std::move(state.first_moment);
        second_moment_ = std::move(state.second_moment);
    }
    mark_reload_complete();
}

}  // namespace agentari::nn
