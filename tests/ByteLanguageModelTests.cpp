#include "agentari/ByteLanguageModel.hpp"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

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

void high_intelligence_profile_is_memory_bounded() {
    using namespace agentari::nn;
    const TransformerConfig model =
        ByteLanguageModel::model_config_for_profile("dense-500m-12k");
    const TrainerConfig trainer =
        ByteLanguageModel::trainer_config_for_profile("dense-500m-12k");
    require(model.maximum_sequence_length == 12U * 1024U,
            "12K profile model context mismatch");
    require(model.model_dimension == 1536U && model.layer_count == 25U &&
                model.attention_head_count == 24U && model.key_value_head_count == 6U,
            "12K profile architecture mismatch");
    require(model.qk_normalization,
            "12K profile did not enable QK normalization");
    require(model.activation_checkpointing,
            "12K profile did not enable activation checkpointing");
    require(trainer.maximum_sequence_length == 256U &&
                trainer.window_stride == 256U && trainer.batch_size == 4U,
            "12K profile micro-batch training policy mismatch");
    require(trainer.warmup_updates == 100U &&
                std::fabs(trainer.learning_rate - 1.0e-4F) < 1.0e-9F,
            "12K profile learning schedule mismatch");

    for (const std::string_view profile : {"dense-500m-16k", "dense-700m-24k",
                                           "dense-750m-16k", "dense-1b-24k"}) {
        const TransformerConfig long_context =
            ByteLanguageModel::model_config_for_profile(profile);
        require(long_context.qk_normalization,
                "long-context profile did not enable QK normalization");
        require(long_context.activation_checkpointing,
                "long-context profile did not enable activation checkpointing");
    }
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
    training.randomize_source_offsets = false;
    training.shuffle_training_windows = false;
    std::atomic_bool stop_requested{false};
    const ByteTrainingReport report = model.train(training, stop_requested);
    require(!report.stopped, "bounded byte-model training stopped unexpectedly");
    require(report.optimizer_updates == 2U, "byte-model update count mismatch");
    require(report.example_count > 0U && report.source_bytes == 256U,
            "byte-model data accounting mismatch");
    require(std::isfinite(report.mean_loss), "byte-model loss is not finite");
    require(std::filesystem::exists(checkpoint), "byte-model checkpoint was not written");

    const std::size_t updates_before_evaluation = model.optimizer_update_count();
    ByteEvaluationConfig evaluation;
    evaluation.source_files = {source};
    evaluation.maximum_bytes_per_file = 256U;
    evaluation.maximum_windows_per_file = 2U;
    const ByteEvaluationReport evaluation_report = model.evaluate(evaluation);
    require(evaluation_report.example_count > 0U && evaluation_report.token_count > 0U,
            "byte-model evaluation did not produce examples");
    require(std::isfinite(evaluation_report.mean_loss),
            "byte-model evaluation loss is not finite");
    require(model.optimizer_update_count() == updates_before_evaluation,
            "byte-model evaluation unexpectedly changed optimizer state");

    ByteLanguageModel restored(tiny_model_config(), tiny_trainer_config());
    restored.load_checkpoint(checkpoint.string());
    require(restored.optimizer_update_count() == report.optimizer_updates,
            "byte-model checkpoint did not resume optimizer state");
    const std::string response = restored.chat("hello", 8U, 0.0F, 0U);
    require(!response.empty(), "byte-model chat returned no continuation");
    for (const char character : response) {
        const auto byte = static_cast<unsigned char>(character);
        require(byte == '\n' || byte == '\r' || byte == '\t' || byte >= 32U,
                "byte-model chat returned a raw terminal control byte");
    }

    ByteLanguageModel inference_only(tiny_model_config(), tiny_trainer_config(), true);
    inference_only.load_checkpoint(checkpoint.string());
    require(inference_only.optimizer_update_count() == report.optimizer_updates,
            "inference-only checkpoint did not retain the update count");
    require(inference_only.chat("hello", 8U, 0.0F, 0U) == response,
            "inference-only weights-only load changed deterministic output");

    std::filesystem::remove(source, error);
    std::filesystem::remove(checkpoint, error);
}

void randomized_source_windows_are_seeded() {
    using namespace agentari::nn;
    const std::filesystem::path source =
        std::filesystem::temp_directory_path() / "agentari-byte-random-source.txt";
    const std::filesystem::path first_checkpoint =
        std::filesystem::temp_directory_path() / "agentari-byte-random-first.bin";
    const std::filesystem::path second_checkpoint =
        std::filesystem::temp_directory_path() / "agentari-byte-random-second.bin";
    {
        std::ofstream output(source, std::ios::binary | std::ios::trunc);
        require(output.good(), "could not create randomized-source test file");
        for (std::size_t repeat = 0U; repeat < 128U; ++repeat) {
            output << "prefix-" << repeat << "-alpha beta gamma delta epsilon\n";
        }
    }
    std::error_code error;
    std::filesystem::remove(first_checkpoint, error);
    std::filesystem::remove(second_checkpoint, error);

    ByteTrainingConfig training;
    training.source_files = {source};
    training.maximum_bytes_per_file = 128U;
    training.maximum_windows_per_file = 2U;
    training.maximum_updates = 1U;
    training.epochs = 1U;
    training.checkpoint_every_updates = 1U;
    training.randomize_source_offsets = true;
    training.random_seed = 0x12345678U;

    ByteLanguageModel first(tiny_model_config(), tiny_trainer_config());
    training.checkpoint_path = first_checkpoint.string();
    std::atomic_bool stop_requested{false};
    (void)first.train(training, stop_requested);

    ByteLanguageModel second(tiny_model_config(), tiny_trainer_config());
    training.checkpoint_path = second_checkpoint.string();
    stop_requested.store(false);
    (void)second.train(training, stop_requested);

    std::ifstream first_input(first_checkpoint, std::ios::binary);
    std::ifstream second_input(second_checkpoint, std::ios::binary);
    const std::vector<char> first_bytes((std::istreambuf_iterator<char>(first_input)), {});
    const std::vector<char> second_bytes((std::istreambuf_iterator<char>(second_input)), {});
    require(!first_bytes.empty() && first_bytes == second_bytes,
            "randomized source windows were not reproducible with a fixed seed");

    std::filesystem::remove(source, error);
    std::filesystem::remove(first_checkpoint, error);
    std::filesystem::remove(second_checkpoint, error);
}

void in_memory_training_matches_file_training() {
    using namespace agentari::nn;
    const std::filesystem::path source =
        std::filesystem::temp_directory_path() / "agentari-byte-memory-source.bin";
    const std::filesystem::path file_checkpoint =
        std::filesystem::temp_directory_path() / "agentari-byte-file-path.bin";
    const std::filesystem::path memory_checkpoint =
        std::filesystem::temp_directory_path() / "agentari-byte-memory-path.bin";
    std::vector<std::uint8_t> bytes(128U);
    for (std::size_t index = 0U; index < bytes.size(); ++index) {
        bytes[index] = static_cast<std::uint8_t>((index * 29U + 7U) & 0xFFU);
    }
    {
        std::ofstream output(source, std::ios::binary | std::ios::trunc);
        output.write(reinterpret_cast<const char*>(bytes.data()),
                     static_cast<std::streamsize>(bytes.size()));
        require(output.good(), "could not create in-memory parity source");
    }

    ByteTrainingConfig config;
    config.maximum_bytes_per_file = bytes.size();
    config.maximum_windows_per_file = 2U;
    config.maximum_updates = 1U;
    config.epochs = 1U;
    config.checkpoint_every_updates = 1U;
    config.randomize_source_offsets = false;
    config.shuffle_training_windows = false;
    config.random_seed = 123U;
    std::atomic_bool stop_requested{false};

    ByteLanguageModel file_model(tiny_model_config(), tiny_trainer_config());
    config.source_files = {source};
    config.checkpoint_path = file_checkpoint.string();
    const ByteTrainingReport file_report = file_model.train(config, stop_requested);

    ByteLanguageModel memory_model(tiny_model_config(), tiny_trainer_config());
    config.source_files.clear();
    config.checkpoint_path = memory_checkpoint.string();
    const ByteTrainingReport memory_report =
        memory_model.train_bytes(bytes, config, stop_requested);
    require(file_report.optimizer_updates == memory_report.optimizer_updates &&
                file_report.example_count == memory_report.example_count &&
                file_report.token_count == memory_report.token_count &&
                file_report.source_bytes == memory_report.source_bytes &&
                file_report.mean_loss == memory_report.mean_loss,
            "in-memory training report differs from file training");

    std::ifstream file_input(file_checkpoint, std::ios::binary);
    std::ifstream memory_input(memory_checkpoint, std::ios::binary);
    const std::vector<char> file_state((std::istreambuf_iterator<char>(file_input)), {});
    const std::vector<char> memory_state((std::istreambuf_iterator<char>(memory_input)), {});
    require(!file_state.empty() && file_state == memory_state,
            "in-memory training changed model or optimizer arithmetic");

    std::error_code error;
    std::filesystem::remove(source, error);
    std::filesystem::remove(file_checkpoint, error);
    std::filesystem::remove(memory_checkpoint, error);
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
        high_intelligence_profile_is_memory_bounded();
        byte_model_trains_stops_and_resumes();
        randomized_source_windows_are_seeded();
        in_memory_training_matches_file_training();
        byte_model_honors_pre_requested_stop();
        std::cout << "agentari byte language model tests passed\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& exception) {
        std::cerr << "agentari byte language model tests failed: " << exception.what() << '\n';
        return EXIT_FAILURE;
    }
}
