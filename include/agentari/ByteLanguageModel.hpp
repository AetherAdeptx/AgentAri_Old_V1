#pragma once

#include "agentari/TransformerTraining.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace agentari::nn {

// A byte-level model is intentionally the first end-to-end chat path. It
// preserves every input byte, avoids a second untested vocabulary mapping, and
// leaves the hierarchical semantic tokenizer available as a parallel system.
struct ByteTrainingConfig {
    std::vector<std::filesystem::path> source_files;
    std::size_t maximum_bytes_per_file{65536U};
    std::size_t maximum_windows_per_file{64U};
    std::size_t maximum_updates{100U};
    std::size_t epochs{1U};
    std::size_t checkpoint_every_updates{100U};
    std::size_t maximum_duration_seconds{0U}; // zero means no wall-clock limit.
    std::string checkpoint_path{};
    // Randomized byte windows expose the trainer to the middle and end of
    // large files instead of repeatedly learning only their prefixes.
    bool randomize_source_offsets{true};
    // Shuffle windows before each epoch so batches do not always contain the
    // same neighboring records. A fixed random_seed keeps this reproducible.
    bool shuffle_training_windows{true};
    std::uint64_t random_seed{0U}; // zero derives a fresh seed for each call.
    // Optional process-local governor. It is called immediately before each
    // optimizer update so thermal pacing never alters model values or loss.
    std::function<void(std::atomic_bool&)> before_optimizer_update{};
};

struct ByteTrainingReport {
    std::size_t optimizer_updates{0U};
    std::size_t example_count{0U};
    std::size_t token_count{0U};
    std::size_t source_bytes{0U};
    float mean_loss{0.0F};
    float last_learning_rate{0.0F};
    float last_gradient_norm{0.0F};
    bool stopped{false};
    bool timed_out{false};
};

// Evaluation intentionally shares the loss function and window construction
// with training, while never updating weights, optimizer state, or checkpoints.
struct ByteEvaluationConfig {
    std::vector<std::filesystem::path> source_files;
    std::size_t maximum_bytes_per_file{65536U};
    std::size_t maximum_windows_per_file{16U};
};

struct ByteEvaluationReport {
    std::size_t example_count{0U};
    std::size_t token_count{0U};
    std::size_t source_bytes{0U};
    float mean_loss{0.0F};
};

class ByteLanguageModel {
public:
    ByteLanguageModel();
    ByteLanguageModel(TransformerConfig model_config,
                      TrainerConfig trainer_config,
                      bool lazy_training = false);

    [[nodiscard]] static TransformerConfig default_model_config();
    [[nodiscard]] static TrainerConfig default_trainer_config();
    // "legacy" preserves the original 128-token checkpoint configuration.
    // "context-512", "long-context", "ambitious", "dense-500m-12k",
    // "dense-500m-16k", "dense-700m-12k", "dense-700m-24k", "dense-750m-16k", and
    // "dense-1b-24k" are isolated
    // larger experiments with incompatible checkpoint shapes.
    [[nodiscard]] static TransformerConfig model_config_for_profile(std::string_view profile);
    [[nodiscard]] static TrainerConfig trainer_config_for_profile(std::string_view profile);

    [[nodiscard]] ByteTrainingReport train(const ByteTrainingConfig& config,
                                           std::atomic_bool& stop_requested);
    [[nodiscard]] ByteTrainingReport train_bytes(
        std::span<const std::uint8_t> bytes,
        const ByteTrainingConfig& config,
        std::atomic_bool& stop_requested);
    [[nodiscard]] ByteEvaluationReport evaluate(const ByteEvaluationConfig& config) const;
    void save_checkpoint(const std::string& path) const;
    void load_checkpoint(const std::string& path);

    // Returns only the generated continuation. This is a byte-level causal
    // continuation, not instruction tuning yet; the console labels it clearly.
    [[nodiscard]] std::string chat(std::string_view prompt,
                                   std::size_t maximum_new_tokens = 96U,
                                   float temperature = 0.8F,
                                   std::size_t top_k = 40U,
                                   std::uint64_t seed = 0xC0FFEEULL,
                                   float top_p = 0.92F,
                                   float repetition_penalty = 1.08F) const;
    [[nodiscard]] std::vector<std::string> chat_branches(
        std::string_view prompt,
        std::size_t branch_count = 4U,
        std::size_t maximum_new_tokens = 96U,
        float temperature = 0.8F,
        std::size_t top_k = 40U,
        std::uint64_t seed = 0xC0FFEEULL,
        float top_p = 0.92F,
        float repetition_penalty = 1.08F) const;

    [[nodiscard]] std::size_t optimizer_update_count() const noexcept;
    [[nodiscard]] std::uint64_t lifetime_training_token_count() const noexcept;
    [[nodiscard]] std::size_t parameter_count() const noexcept;
    [[nodiscard]] const TransformerConfig& model_config() const noexcept;
    [[nodiscard]] const TrainerConfig& trainer_config() const noexcept;

private:
    TransformerModel model_;
    TrainerConfig trainer_config_;
    std::unique_ptr<TransformerTrainer> trainer_;
    bool lazy_training_{false};
    std::size_t loaded_checkpoint_updates_{0U};
    std::string loaded_checkpoint_path_;

    TransformerTrainer& ensure_trainer();
    [[nodiscard]] ByteTrainingReport train_impl(
        const ByteTrainingConfig& config,
        std::atomic_bool& stop_requested,
        std::span<const std::uint8_t> source_bytes);

    [[nodiscard]] static std::vector<std::uint8_t> read_bytes(
        const std::filesystem::path& path,
        std::size_t maximum_bytes,
        std::size_t& bytes_read,
        std::mt19937_64* random);
};

}  // namespace agentari::nn
