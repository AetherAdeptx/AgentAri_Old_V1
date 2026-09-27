#include "agentari/NeuralNetwork.hpp"
#include "agentari/NeuronGuidance.hpp"
#include "agentari/Parallel.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

namespace agentari::nn {
namespace {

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

std::size_t sample_logits(const Tensor& logits,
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
        return candidates.front();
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
    std::discrete_distribution<std::size_t> distribution(probabilities.begin(), probabilities.end());
    return candidates[distribution(generator)];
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

}  // namespace

Linear::Linear(std::size_t input_features,
               std::size_t output_features,
               std::uint64_t seed,
               bool with_bias)
    : input_features_(nonzero_dimension(input_features, "Linear input features")),
      output_features_(nonzero_dimension(output_features, "Linear output features")),
      weight_(Tensor::random_normal({input_features_, output_features_},
                                    0.0F,
                                    linear_initialization_scale(input_features_),
                                    mix_seed(seed, 0x11ULL),
                                    true)),
      bias_(with_bias ? Tensor::zeros({output_features_}, true) : Tensor{}),
      with_bias_(with_bias) {}

Tensor Linear::forward(const Tensor& input) const {
    if (input.ndim() != 2U || input.shape()[1] != input_features_) {
        throw std::invalid_argument("Linear input must have shape [rows, input_features]");
    }
    Tensor result = matmul(input, weight_);
    if (with_bias_) {
        result = result + bias_;
    }
    return result;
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
                     std::uint64_t seed)
    : weight_(Tensor::random_normal({nonzero_dimension(vocabulary_size, "Embedding vocabulary"),
                                     nonzero_dimension(embedding_dimension, "Embedding dimension")},
                                    0.0F,
                                    0.02F,
                                    mix_seed(seed, 0x21ULL),
                                    true)) {}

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

RMSNorm::RMSNorm(std::size_t features, float epsilon)
    : weight_(Tensor::ones({nonzero_dimension(features, "RMSNorm features")}, true)),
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
               std::uint64_t seed)
    : gate_(model_dimension, hidden_dimension, mix_seed(seed, 0x31ULL)),
      value_(model_dimension, hidden_dimension, mix_seed(seed, 0x32ULL)),
      output_(hidden_dimension, model_dimension, mix_seed(seed, 0x33ULL)) {}

Tensor SwiGLU::forward(const Tensor& input) const {
    const Tensor gated = silu(gate_.forward(input));
    const Tensor value = value_.forward(input);
    return output_.forward(gated * value);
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
}

std::size_t KeyValueCache::length() const noexcept {
    if (!key.defined() || key.ndim() != 4U) {
        return 0U;
    }
    return key.shape()[2];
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
      query_(config.model_dimension,
             config.attention_head_count * validated_head_dimension(config),
             mix_seed(seed, 0x41ULL)),
      key_(config.model_dimension,
           config.key_value_head_count * validated_head_dimension(config),
           mix_seed(seed, 0x42ULL)),
      value_(config.model_dimension,
             config.key_value_head_count * validated_head_dimension(config),
             mix_seed(seed, 0x43ULL)),
      output_(config.attention_head_count * validated_head_dimension(config),
              config.model_dimension,
              mix_seed(seed, 0x44ULL)) {
    (void)validate_config(config);
}

Tensor MultiHeadSelfAttention::forward(const Tensor& input) const {
    if (input.ndim() != 2U || input.shape()[1] != model_dimension_ || input.shape()[0] == 0U) {
        throw std::invalid_argument("self-attention input must have shape [sequence, model_dimension]");
    }
    Tensor query = split_attention_heads(query_.forward(input), query_head_count_);
    Tensor key = split_attention_heads(key_.forward(input), key_value_head_count_);
    Tensor value = split_attention_heads(value_.forward(input), key_value_head_count_);
    query = apply_rope(query, rotary_dimension_, rope_theta_);
    key = apply_rope(key, rotary_dimension_, rope_theta_);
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
    if (cache.key.defined() != cache.value.defined()) {
        throw std::invalid_argument("attention key/value cache must be initialized together");
    }
    if (cache.key.defined() &&
        (cache.key.ndim() != 4U || cache.value.ndim() != 4U ||
         cache.key.shape()[2] != position || cache.value.shape()[2] != position)) {
        throw std::invalid_argument("attention cache position does not match the decode position");
    }
    Tensor query = split_attention_heads(query_.forward(input), query_head_count_);
    Tensor key = split_attention_heads(key_.forward(input), key_value_head_count_);
    Tensor value = split_attention_heads(value_.forward(input), key_value_head_count_);
    query = apply_rope(query, rotary_dimension_, rope_theta_, position);
    key = apply_rope(key, rotary_dimension_, rope_theta_, position);

    cache.key = concatenate_sequence(cache.key, key);
    cache.value = concatenate_sequence(cache.value, value);
    const Tensor attended = scaled_dot_product_attention(query, cache.key, cache.value, true, position);
    return output_.forward(merge_attention_heads(attended));
}

std::vector<Tensor*> MultiHeadSelfAttention::parameters() noexcept {
    std::vector<Tensor*> result;
    append_parameters(result, query_.parameters());
    append_parameters(result, key_.parameters());
    append_parameters(result, value_.parameters());
    append_parameters(result, output_.parameters());
    return result;
}

TransformerBlock::TransformerBlock(const TransformerConfig& config, std::uint64_t seed)
    : attention_norm_(config.model_dimension, config.rms_epsilon),
      attention_(config, mix_seed(seed, 0x51ULL)),
      feed_forward_norm_(config.model_dimension, config.rms_epsilon),
      feed_forward_(config.model_dimension,
                    config.feed_forward_dimension,
                    mix_seed(seed, 0x52ULL)) {}

Tensor TransformerBlock::forward(const Tensor& input) const {
    const Tensor attention_output = attention_.forward(attention_norm_.forward(input));
    const Tensor attention_residual = input + attention_output;
    const Tensor feed_forward_output = feed_forward_.forward(feed_forward_norm_.forward(attention_residual));
    return attention_residual + feed_forward_output;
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
      token_embedding_(config_.vocabulary_size, config_.model_dimension, mix_seed(config_.seed, 0x61ULL)),
      blocks_(),
      final_norm_(config_.model_dimension, config_.rms_epsilon) {
    blocks_.reserve(config_.layer_count);
    for (std::size_t layer = 0U; layer < config_.layer_count; ++layer) {
        blocks_.emplace_back(config_, mix_seed(config_.seed, 0x100ULL + layer));
    }
}

Tensor TransformerModel::project_to_vocabulary(const Tensor& hidden) const {
    // Weight tying shares the token embedding matrix with the output head.
    return matmul(hidden, token_embedding_.weight().transpose());
}

Tensor TransformerModel::forward(const std::vector<std::size_t>& token_ids) const {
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
        const std::size_t token = sample_logits(logits, generation, result, generator);
        result.push_back(token);
        logits = step(token, cache, position);
        ++position;
    }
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
        saturating_size_product(config_.model_dimension, 2U);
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
             float weight_decay)
    : parameters_(std::move(parameters)),
      first_moment_(),
      second_moment_(),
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
        first_moment_.emplace_back(parameter->numel(), 0.0F);
        second_moment_.emplace_back(parameter->numel(), 0.0F);
    }
}

void AdamW::step() {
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
            const float gradient_value = gradient[value_index];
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

    update_count_ = next_update_count;
    parallel::Config parallel_config;
    parallel_config.minimum_parallel_work = 1U;
    parallel::parallel_for(0U, parameters_.size(), [&](std::size_t parameter_index) {
        Tensor& parameter = *parameters_[parameter_index];
        const auto& gradient = parameter.grad_values();
        auto& first = first_moment_[parameter_index];
        auto& second = second_moment_[parameter_index];
        for (std::size_t value_index = 0U; value_index < parameter.numel(); ++value_index) {
            first[value_index] = beta1_ * first[value_index] +
                                 (1.0F - beta1_) * gradient[value_index];
            second[value_index] = beta2_ * second[value_index] +
                                  (1.0F - beta2_) * gradient[value_index] * gradient[value_index];
            const float first_hat = first[value_index] / first_correction;
            const float second_hat = second[value_index] / second_correction;
            const float adaptive_update = first_hat / (std::sqrt(second_hat) + epsilon_);
            parameter.mutable_values()[value_index] *= decay_factor;
            parameter.mutable_values()[value_index] -= learning_rate_ * adaptive_update;
        }
    }, parallel_config);
}

void AdamW::zero_grad() {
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

AdamW::State AdamW::state() const {
    return State{
        .update_count = update_count_,
        .first_moment = first_moment_,
        .second_moment = second_moment_,
    };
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
    first_moment_ = std::move(state.first_moment);
    second_moment_ = std::move(state.second_moment);
}

}  // namespace agentari::nn
