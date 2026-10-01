#pragma once

#include "agentari/Tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <vector>

namespace agentari::neuron {
class NeuronGuidance;
}

namespace agentari::nn {

class Linear {
public:
    Linear(std::size_t input_features,
           std::size_t output_features,
           std::uint64_t seed,
           bool with_bias = true,
           bool trainable = true);

    [[nodiscard]] Tensor forward(const Tensor& input) const;
    [[nodiscard]] std::vector<Tensor*> parameters() noexcept;
    [[nodiscard]] const Tensor& weight() const noexcept;
    [[nodiscard]] const Tensor& bias() const noexcept;

private:
    std::size_t input_features_;
    std::size_t output_features_;
    Tensor weight_;
    Tensor bias_;
    bool with_bias_;
};

class Embedding {
public:
    Embedding(std::size_t vocabulary_size,
              std::size_t embedding_dimension,
              std::uint64_t seed,
              bool trainable = true);

    [[nodiscard]] Tensor forward(const std::vector<std::size_t>& token_ids) const;
    [[nodiscard]] std::vector<Tensor*> parameters() noexcept;
    [[nodiscard]] const Tensor& weight() const noexcept;

private:
    Tensor weight_;
};

class RMSNorm {
public:
    RMSNorm(std::size_t features, float epsilon, bool trainable = true);

    [[nodiscard]] Tensor forward(const Tensor& input) const;
    [[nodiscard]] std::vector<Tensor*> parameters() noexcept;

private:
    Tensor weight_;
    float epsilon_;
};

class SwiGLU {
public:
    SwiGLU(std::size_t model_dimension,
           std::size_t hidden_dimension,
           std::uint64_t seed,
           bool trainable = true);

    [[nodiscard]] Tensor forward(const Tensor& input) const;
    [[nodiscard]] std::vector<Tensor*> parameters() noexcept;

private:
    Linear gate_;
    Linear value_;
    Linear output_;
};

struct TransformerConfig {
    std::size_t vocabulary_size{256U};
    std::size_t maximum_sequence_length{256U};
    std::size_t model_dimension{128U};
    std::size_t layer_count{2U};
    std::size_t attention_head_count{4U};
    std::size_t key_value_head_count{2U};
    std::size_t feed_forward_dimension{512U};
    std::size_t rotary_dimension{0U};
    float rope_theta{10000.0F};
    float rms_epsilon{1.0e-5F};
    // Per-head RMS normalization of queries and keys improves attention-logit
    // stability in deep and long-context profiles. It is optional so legacy
    // checkpoint fingerprints and parameter layouts remain unchanged.
    bool qk_normalization{false};
    // Recompute block internals during backward instead of retaining every
    // activation. This is exact but slower and is intended for memory-bound
    // from-scratch training.
    bool activation_checkpointing{false};
    // Inference-only models skip gradient allocation at construction. This is
    // a storage/runtime mode and is intentionally excluded from fingerprints.
    bool trainable_parameters{true};
    std::uint64_t seed{0xF1A5'7EED'1234'5678ULL};
};

struct KeyValueCache {
    Tensor key;
    Tensor value;
    std::size_t length_{0U};

    void clear() noexcept;
    void append(const Tensor& next_key,
                const Tensor& next_value,
                std::size_t maximum_sequence_length);
    [[nodiscard]] std::size_t length() const noexcept;
};

class MultiHeadSelfAttention {
public:
    MultiHeadSelfAttention(const TransformerConfig& config, std::uint64_t seed);

    [[nodiscard]] Tensor forward(const Tensor& input) const;
    [[nodiscard]] Tensor forward_step(const Tensor& input,
                                      KeyValueCache& cache,
                                      std::size_t position) const;
    [[nodiscard]] std::vector<Tensor*> parameters() noexcept;

private:
    std::size_t maximum_sequence_length_;
    std::size_t model_dimension_;
    std::size_t query_head_count_;
    std::size_t key_value_head_count_;
    std::size_t head_dimension_;
    std::size_t rotary_dimension_;
    float rope_theta_;
    std::shared_ptr<const RopeTable> rope_table_;
    Linear query_;
    Linear key_;
    Linear value_;
    Linear output_;
    std::optional<RMSNorm> query_norm_;
    std::optional<RMSNorm> key_norm_;
};

class TransformerBlock {
public:
    TransformerBlock(const TransformerConfig& config, std::uint64_t seed);

    [[nodiscard]] Tensor forward(const Tensor& input) const;
    [[nodiscard]] Tensor forward_step(const Tensor& input,
                                      KeyValueCache& cache,
                                      std::size_t position) const;
    [[nodiscard]] std::vector<Tensor*> parameters() noexcept;

private:
    bool activation_checkpointing_;
    RMSNorm attention_norm_;
    MultiHeadSelfAttention attention_;
    RMSNorm feed_forward_norm_;
    SwiGLU feed_forward_;

    [[nodiscard]] Tensor forward_uncheckpointed(const Tensor& input) const;
};

struct GenerationConfig {
    std::size_t maximum_new_tokens{32U};
    float temperature{0.8F};
    std::size_t top_k{40U};
    // Nucleus sampling retains the smallest probability mass whose cumulative
    // probability reaches this value. 1.0 disables the cutoff.
    float top_p{1.0F};
    // Penalizes tokens already present in the prompt/continuation. 1.0 is
    // neutral; values above 1.0 reduce short repetitive loops.
    float repetition_penalty{1.0F};
    std::uint64_t seed{0xC0FFEEULL};
};

struct GenerationBranch {
    std::vector<std::size_t> tokens;
    double log_probability{0.0};
    std::uint64_t seed{0U};
};

struct MultiBranchGenerationConfig {
    GenerationConfig generation{};
    std::size_t branch_count{4U};
};

class TransformerModel {
public:
    explicit TransformerModel(TransformerConfig config);

    [[nodiscard]] Tensor forward(const std::vector<std::size_t>& token_ids) const;
    // The guidance path is an optional research hook for heterogeneous custom
    // neurons. Its residual is intentionally detached, so ordinary tensor
    // backpropagation remains exact and the scalar neuron bank cannot create a
    // hidden, untestable gradient path.
    [[nodiscard]] Tensor forward_with_guidance(
        const std::vector<std::size_t>& token_ids,
        const agentari::neuron::NeuronGuidance& guidance) const;
    [[nodiscard]] Tensor loss(const std::vector<std::size_t>& input_ids,
                              const std::vector<std::size_t>& target_ids) const;
    [[nodiscard]] Tensor loss_with_guidance(
        const std::vector<std::size_t>& input_ids,
        const std::vector<std::size_t>& target_ids,
        const agentari::neuron::NeuronGuidance& guidance) const;
    [[nodiscard]] Tensor step(std::size_t token_id,
                              std::vector<KeyValueCache>& cache,
                              std::size_t position) const;
    [[nodiscard]] std::vector<std::size_t> generate(const std::vector<std::size_t>& prompt,
                                                    const GenerationConfig& generation) const;
    // Produces independently sampled continuations and ranks them by the sum
    // of their selected-token log probabilities. It is a bounded candidate
    // search foundation for future draft-model speculative decoding; it does
    // not claim the latency savings of target-verified speculation yet.
    [[nodiscard]] std::vector<GenerationBranch> generate_branches(
        const std::vector<std::size_t>& prompt,
        const MultiBranchGenerationConfig& generation) const;

    [[nodiscard]] std::vector<Tensor*> parameters() noexcept;
    [[nodiscard]] std::size_t parameter_count() const noexcept;
    [[nodiscard]] const TransformerConfig& config() const noexcept;

private:
    TransformerConfig config_;
    Embedding token_embedding_;
    std::vector<TransformerBlock> blocks_;
    RMSNorm final_norm_;

    [[nodiscard]] Tensor project_to_vocabulary(const Tensor& hidden) const;
};

class AdamW {
public:
    enum class StateStorage : std::uint8_t {
        in_memory,
        streamed_fp32,
        // BF16 moment banks halve optimizer storage while weights and
        // gradients stay FP32. This is a deliberate training approximation.
        streamed_bf16,
    };

    struct State {
        std::size_t update_count{0U};
        std::vector<std::vector<float>> first_moment;
        std::vector<std::vector<float>> second_moment;
    };

    // A deterministic test hook for proving that streamed-state failures
    // cannot leave a caller training on a partially applied update. It is
    // inert unless a unit test explicitly enables it.
    enum class FailureInjectionPoint : std::uint8_t {
        none,
        streamed_preflight_read,
        streamed_update_read,
        streamed_update_write,
    };

    struct FailureInjection {
        FailureInjectionPoint point{FailureInjectionPoint::none};
        std::size_t occurrence{0U}; // one-based I/O operation occurrence.
    };
    AdamW(std::vector<Tensor*> parameters,
          float learning_rate = 3.0e-4F,
          float beta1 = 0.9F,
          float beta2 = 0.999F,
          float epsilon = 1.0e-8F,
          float weight_decay = 0.01F,
          StateStorage state_storage = StateStorage::in_memory,
          std::filesystem::path state_directory = {});

    // Applies AdamW using an optional finite non-negative scale on every
    // gradient. TransformerTrainer uses this to fuse norm clipping into the
    // optimizer pass instead of rewriting every parameter gradient first.
    void step(float gradient_scale = 1.0F);
    void zero_grad();
    [[nodiscard]] float learning_rate() const noexcept;
    void set_learning_rate(float learning_rate);
    [[nodiscard]] std::size_t update_count() const noexcept;
    // A streamed update that fails after its first mutation must be recovered
    // by loading a known-good checkpoint. Saving or training in that state is
    // blocked so a caller cannot silently continue from mixed live state.
    [[nodiscard]] bool requires_reload() const noexcept;
    void mark_reload_required() noexcept;
    void mark_reload_complete() noexcept;
    void set_failure_injection_for_tests(std::optional<FailureInjection> injection) noexcept;
    // Snapshot APIs are available only for in-memory state. Streamed FP32
    // intentionally refuses a whole-state materialization; callers must use
    // the bounded per-parameter copy methods below when serializing.
    [[nodiscard]] State state() const;
    [[nodiscard]] const std::vector<std::vector<float>>& first_moments() const;
    [[nodiscard]] const std::vector<std::vector<float>>& second_moments() const;
    [[nodiscard]] std::vector<float> first_moment_copy(std::size_t parameter_index) const;
    [[nodiscard]] std::vector<float> second_moment_copy(std::size_t parameter_index) const;
    [[nodiscard]] bool uses_streamed_state() const noexcept;
    void load_moment_pair(std::size_t parameter_index,
                          std::vector<float> first,
                          std::vector<float> second);
    void set_update_count(std::size_t update_count) noexcept;
    void load_state(State state);

private:
    std::vector<Tensor*> parameters_;
    std::vector<std::vector<float>> first_moment_;
    std::vector<std::vector<float>> second_moment_;
    StateStorage state_storage_{StateStorage::in_memory};
    std::filesystem::path state_directory_{};
    // Streamed FP32 moments live in two contiguous files rather than one file
    // per parameter.  It preserves the exact values while avoiding nearly a
    // thousand open/flush cycles for large transformer updates.
    std::vector<std::uint64_t> streamed_moment_offsets_;
    // Explicit per-file buffering turns many parameter-shard reads/writes
    // into larger sequential I/O operations. This costs only 2 MiB and keeps
    // streamed optimizer state off the main model-memory budget.
    // These buffers must be declared before the streams: pubsetbuf() makes
    // each stream reference the vector storage, and C++ destroys members in
    // reverse declaration order.
    std::vector<char> first_moment_io_buffer_;
    std::vector<char> second_moment_io_buffer_;
    mutable std::fstream first_moment_stream_;
    mutable std::fstream second_moment_stream_;
    // Reused one-parameter shards prevent allocator churn on every streamed
    // AdamW update. Their capacity is bounded by the largest parameter tensor.
    mutable std::vector<float> streamed_first_scratch_;
    mutable std::vector<float> streamed_second_scratch_;
    mutable std::vector<std::uint16_t> streamed_bf16_scratch_;
    float learning_rate_;
    float beta1_;
    float beta2_;
    float epsilon_;
    float weight_decay_;
    std::size_t update_count_{0U};
    bool requires_reload_{false};
    std::optional<FailureInjection> failure_injection_{};
    std::size_t failure_injection_count_{0U};

    void initialize_streamed_state();
    [[nodiscard]] std::filesystem::path streamed_moment_path(bool second) const;
    [[nodiscard]] std::uint64_t streamed_moment_offset(std::size_t parameter_index) const;
    [[nodiscard]] std::fstream& streamed_moment_stream(bool second) const;
    [[nodiscard]] bool uses_bf16_streamed_state() const noexcept;
    [[nodiscard]] std::size_t streamed_moment_element_bytes() const noexcept;
    void read_streamed_moment_into(std::size_t parameter_index,
                                  bool second,
                                  std::vector<float>& values) const;
    [[nodiscard]] std::vector<float> read_streamed_moment(std::size_t parameter_index,
                                                          bool second) const;
    void write_streamed_moment(std::size_t parameter_index,
                               bool second,
                               const std::vector<float>& values) const;
    void step_streamed(float gradient_scale);
    void maybe_inject_failure(FailureInjectionPoint point);
};

}  // namespace agentari::nn
