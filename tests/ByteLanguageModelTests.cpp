#include "agentari/ByteLanguageModel.hpp"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

agentari::nn::TransformerConfig tiny_model_config() {
    agentari::nn::TransformerConfig config;
    config.vocabulary_size = 256U;
    config.maximum_sequence_length = 32U;
    config.model_dimension = 16U;
    config.layer_count = 1U;
    config.attention_head_count = 2U;
    config.key_value_head_count = 1U;
    config.feed_forward_dimension = 32U;
    config.seed = 0x42U;
    return config;
}

agentari::nn::TrainerConfig tiny_trainer_config() {
    agentari::nn::TrainerConfig config;
    config.batch_size = 2U;
    config.maximum_sequence_length = 32U;
    config.window_stride = 16U;
    config.learning_rate = 1.0e-3F;
    config.minimum_learning_rate = 1.0e-4F;
    config.warmup_updates = 1U;
    config.gradient_clip_norm = 1.0F;
    return config;
}

void byte_model_trains_stops_and_resumes() {
    using namespace agentari::nn;
    const std::filesystem::path source =
        std::filesystem::temp_directory_path() / "agentari-byte-training-source.txt";
    const std::filesystem::path checkpoint =
        std::filesystem::temp_directory_path() / "agentari-byte-training-checkpoint.bin";
    {
        std::ofstream output(source, std::ios::binary | std::ios::trunc);
        require(output.good(), "could not create byte-model test source");
        for (std::size_t repeat = 0U; repeat < 40U; ++repeat) {
            output << "hello agentari, this is a tiny resumable training sample.\n";
        }
    }
    std::error_code error;
    std::filesystem::remove(checkpoint, error);

    ByteLanguageModel model(tiny_model_config(), tiny_trainer_config());
    ByteTrainingConfig training;
    training.source_files = {source};
    training.maximum_bytes_per_file = 256U;
    training.maximum_windows_per_file = 4U;
    training.maximum_updates = 2U;
    training.epochs = 1U;
    training.checkpoint_every_updates = 1U;
    training.checkpoint_path = checkpoint.string();
    std::atomic_bool stop_requested{false};
    const ByteTrainingReport report = model.train(training, stop_requested);
    require(!report.stopped, "bounded byte-model training stopped unexpectedly");
    require(report.optimizer_updates == 2U, "byte-model update count mismatch");
    require(report.example_count > 0U && report.source_bytes == 256U,
            "byte-model data accounting mismatch");
    require(std::isfinite(report.mean_loss), "byte-model loss is not finite");
    require(std::filesystem::exists(checkpoint), "byte-model checkpoint was not written");

    ByteLanguageModel restored(tiny_model_config(), tiny_trainer_config());
    restored.load_checkpoint(checkpoint.string());
    require(restored.optimizer_update_count() == report.optimizer_updates,
            "byte-model checkpoint did not resume optimizer state");
    require(!restored.chat("hello", 8U, 0.0F, 0U).empty(),
            "byte-model chat returned no continuation");

    std::filesystem::remove(source, error);
    std::filesystem::remove(checkpoint, error);
}

void byte_model_honors_pre_requested_stop() {
    using namespace agentari::nn;
    const std::filesystem::path source =
        std::filesystem::temp_directory_path() / "agentari-byte-stop-source.txt";
    const std::filesystem::path checkpoint =
        std::filesystem::temp_directory_path() / "agentari-byte-stop-checkpoint.bin";
    {
        std::ofstream output(source, std::ios::binary | std::ios::trunc);
        output << "stop me after loading enough text for one possible window";
    }
    ByteLanguageModel model(tiny_model_config(), tiny_trainer_config());
    ByteTrainingConfig training;
    training.source_files = {source};
    training.maximum_bytes_per_file = 128U;
    training.maximum_windows_per_file = 2U;
    training.maximum_updates = 4U;
    training.checkpoint_path = checkpoint.string();
    std::atomic_bool stop_requested{true};
    const ByteTrainingReport report = model.train(training, stop_requested);
    require(report.stopped && report.optimizer_updates == 0U,
            "byte-model did not honor a pre-requested stop");
    std::error_code error;
    std::filesystem::remove(source, error);
    std::filesystem::remove(checkpoint, error);
}

}  // namespace

int main() {
    try {
        byte_model_trains_stops_and_resumes();
        byte_model_honors_pre_requested_stop();
        std::cout << "agentari byte language model tests passed\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& exception) {
        std::cerr << "agentari byte language model tests failed: " << exception.what() << '\n';
        return EXIT_FAILURE;
    }
}
