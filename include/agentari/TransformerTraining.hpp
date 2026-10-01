#pragma once

#include "agentari/NeuralNetwork.hpp"
#include "agentari/NeuronGuidance.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace agentari::nn {

// Token IDs are kept as owned integer records. No lossy text summary is made
// here; the tokenizer or caller remains responsible for retaining the source
// text alongside this reversible training representation.
struct TrainingExample {
    std::vector<std::size_t> input_ids;
    std::vector<std::size_t> target_ids;
};

class TokenDataset {
public:
    void add_record(std::span<const std::size_t> token_ids);
    void add_record(std::vector<std::size_t> token_ids);

    [[nodiscard]] std::size_t record_count() const noexcept;
    [[nodiscard]] std::size_t token_count() const noexcept;

    // Creates next-token examples without padding. For a record of N tokens,
    // each example contains at most maximum_sequence_length inputs and its
    // shifted targets. The final short window is retained deterministically.
    [[nodiscard]] std::vector<TrainingExample> make_windows(
        std::size_t maximum_sequence_length,
        std::size_t stride = 0U,
        std::size_t maximum_windows_per_record = 0U) const;

private:
    std::vector<std::vector<std::size_t>> records_;
    std::size_t token_count_{0U};
};

struct TrainerConfig {
    std::size_t batch_size{1U};
    std::size_t maximum_sequence_length{0U}; // zero derives from the model.
    std::size_t window_stride{0U};           // zero means non-overlapping windows.
    std::size_t maximum_windows_per_record{0U};
    float learning_rate{3.0e-4F};
    float minimum_learning_rate{3.0e-5F};
    std::size_t warmup_updates{0U};
    std::size_t decay_updates{0U}; // zero disables cosine decay.
    // When either token field is non-zero, it takes precedence over the
    // update-count schedule so gradient accumulation does not change the
    // learning-rate timeline.
    std::uint64_t warmup_tokens{0U};
    std::uint64_t decay_tokens{0U}; // zero disables cosine decay.
    float gradient_clip_norm{1.0F};
    float beta1{0.9F};
    float beta2{0.999F};
    float optimizer_epsilon{1.0e-8F};
    float weight_decay{0.01F};
    // Stream FP32 or BF16 AdamW moments to a run-local directory instead of
    // retaining both multi-gigabyte banks in RAM. BF16 reduces optimizer
    // storage but quantizes moment history; weights and gradients remain FP32.
    AdamW::StateStorage optimizer_state_storage{AdamW::StateStorage::in_memory};
    std::filesystem::path optimizer_state_directory{};
    std::optional<agentari::neuron::NeuronGuidanceConfig> neuron_guidance{};
};

struct TrainingMetrics {
    std::size_t optimizer_update{0U};
    std::size_t example_count{0U};
    std::size_t token_count{0U};
    float mean_loss{0.0F};
    float gradient_norm{0.0F};
    float learning_rate{0.0F};
};

struct TrainingSummary {
    std::size_t optimizer_updates{0U};
    std::size_t example_count{0U};
    std::size_t token_count{0U};
    float mean_loss{0.0F};
    float last_learning_rate{0.0F};
};

class TransformerTrainer {
public:
    TransformerTrainer(TransformerModel& model, TrainerConfig config = {});

    [[nodiscard]] TrainingMetrics train_batch(
        std::span<const TrainingExample> examples);
    [[nodiscard]] TrainingSummary train_dataset(const TokenDataset& dataset,
                                                std::size_t epochs = 1U);

    [[nodiscard]] float evaluate(std::span<const TrainingExample> examples) const;
    [[nodiscard]] float evaluate_dataset(const TokenDataset& dataset) const;

    [[nodiscard]] float learning_rate_for_update(
        std::size_t next_update) const noexcept;
    [[nodiscard]] float learning_rate_for_position(
        std::size_t next_update, std::uint64_t next_training_tokens) const noexcept;
    [[nodiscard]] std::size_t optimizer_update_count() const noexcept;
    [[nodiscard]] std::uint64_t lifetime_training_token_count() const noexcept;
    [[nodiscard]] const TrainerConfig& config() const noexcept;
    [[nodiscard]] const AdamW& optimizer() const noexcept;

    // Checkpoints contain model weights, AdamW moments, and the update count
    // in an explicit little-endian format. If an experimental neuron bridge
    // is enabled, saving is rejected until its custom state can be serialized
    // losslessly rather than silently dropping it.
    void save_checkpoint(const std::string& path) const;
    void load_checkpoint(const std::string& path);

    // Loads exact model weights without allocating AdamW state. Optimizer
    // vectors are validated and discarded one tensor at a time.
    [[nodiscard]] static std::size_t load_model_weights(TransformerModel& model,
                                                        const std::string& path);

private:
    TransformerModel* model_;
    TrainerConfig config_;
    AdamW optimizer_;
    std::unique_ptr<agentari::neuron::NeuronGuidance> neuron_guidance_;
    std::uint64_t lifetime_training_tokens_{0U};

    void validate_example(const TrainingExample& example) const;
    [[nodiscard]] Tensor example_loss(const TrainingExample& example) const;
};

}  // namespace agentari::nn
