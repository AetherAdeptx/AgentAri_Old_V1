#include "agentari/TransformerTraining.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void require_near(float actual,
                  float expected,
                  float tolerance,
                  const std::string& message) {
    if (std::fabs(actual - expected) > tolerance) {
        throw std::runtime_error(message + " actual=" + std::to_string(actual) +
                                 " expected=" + std::to_string(expected));
    }
}

class TestGuidanceNeuron final : public agentari::neuron::Neuron {
public:
    explicit TestGuidanceNeuron(const std::uint64_t seed)
        : bias_(static_cast<float>(seed & 0xFFU) / 255.0F - 0.5F) {}

    [[nodiscard]] float scalar_evaluate(const float input,
                                        const float feedback = 0.0F) const override {
        return std::tanh(input + bias_ + feedback * 0.01F);
    }

    float scalar_learn(const float input,
                       const float target,
                       const float learning_rate,
                       const float feedback = 0.0F) override {
        bias_ += learning_rate * (target - scalar_evaluate(input, feedback));
        return scalar_evaluate(input, feedback);
    }

private:
    float bias_;
};

agentari::nn::TransformerConfig tiny_config() {
    agentari::nn::TransformerConfig config;
    config.vocabulary_size = 8U;
    config.maximum_sequence_length = 4U;
    config.model_dimension = 8U;
    config.layer_count = 1U;
    config.attention_head_count = 2U;
    config.key_value_head_count = 1U;
    config.feed_forward_dimension = 16U;
    config.seed = 0x1234U;
    return config;
}

void dataset_windowing_is_lossless_and_deterministic() {
    using namespace agentari::nn;
    TokenDataset dataset;
    dataset.add_record(std::vector<std::size_t>{0U, 1U, 2U, 3U, 4U});
    const auto examples = dataset.make_windows(3U, 2U);
    require(dataset.record_count() == 1U, "dataset record count mismatch");
    require(dataset.token_count() == 5U, "dataset token count mismatch");
    require(examples.size() == 2U, "dataset window count mismatch");
    require(examples[0U].input_ids == std::vector<std::size_t>{0U, 1U, 2U},
            "first input window mismatch");
    require(examples[0U].target_ids == std::vector<std::size_t>{1U, 2U, 3U},
            "first target window mismatch");
    require(examples[1U].input_ids == std::vector<std::size_t>{2U, 3U},
            "final input window mismatch");
    require(examples[1U].target_ids == std::vector<std::size_t>{3U, 4U},
            "final target window mismatch");

    TokenDataset strided_dataset;
    strided_dataset.add_record(std::vector<std::size_t>{0U, 1U, 2U, 3U, 4U,
                                                         5U, 6U, 7U, 8U, 9U});
    const auto strided_examples = strided_dataset.make_windows(3U, 5U);
    require(strided_examples.size() == 3U, "strided dataset tail window was lost");
    require(strided_examples.back().input_ids == std::vector<std::size_t>{6U, 7U, 8U},
            "strided dataset did not retain the final tail input");
    require(strided_examples.back().target_ids == std::vector<std::size_t>{7U, 8U, 9U},
            "strided dataset did not retain the final tail target");
}

void trainer_updates_and_round_trips_losslessly() {
    using namespace agentari::nn;
    TransformerModel model(tiny_config());
    TrainerConfig trainer_config;
    trainer_config.batch_size = 2U;
    trainer_config.maximum_sequence_length = 4U;
    trainer_config.learning_rate = 1.0e-3F;
    trainer_config.minimum_learning_rate = 1.0e-4F;
    trainer_config.warmup_updates = 2U;
    trainer_config.decay_updates = 6U;
    trainer_config.gradient_clip_norm = 0.5F;
    TransformerTrainer trainer(model, trainer_config);

    const std::vector<TrainingExample> examples{
        TrainingExample{.input_ids = {0U, 1U, 2U}, .target_ids = {1U, 2U, 3U}},
        TrainingExample{.input_ids = {2U, 3U, 4U}, .target_ids = {3U, 4U, 5U}},
    };
    const float before = trainer.evaluate(examples);
    const TrainingMetrics metrics = trainer.train_batch(examples);
    require(std::isfinite(before) && std::isfinite(metrics.mean_loss),
            "trainer produced a non-finite loss");
    require(metrics.optimizer_update == 1U, "trainer update count mismatch");
    require(metrics.example_count == 2U && metrics.token_count == 6U,
            "trainer batch accounting mismatch");
    require(trainer.lifetime_training_token_count() == 6U,
            "trainer lifetime token accounting mismatch");
    require(metrics.learning_rate > 0.0F && metrics.learning_rate < trainer_config.learning_rate,
            "warmup learning rate was not applied");
    require(std::isfinite(metrics.gradient_norm), "trainer gradient norm is not finite");

    const std::filesystem::path checkpoint =
        std::filesystem::temp_directory_path() / "agentari-transformer-training-test.bin";
    std::error_code error;
    std::filesystem::remove(checkpoint, error);
    trainer.save_checkpoint(checkpoint.string());

    TransformerModel restored_model(tiny_config());
    TransformerTrainer restored_trainer(restored_model, trainer_config);
    restored_trainer.load_checkpoint(checkpoint.string());
    const auto original_logits = model.forward(examples[0U].input_ids);
    const auto restored_logits = restored_model.forward(examples[0U].input_ids);
    require(original_logits.values().size() == restored_logits.values().size(),
            "restored logits size mismatch");
    for (std::size_t index = 0U; index < original_logits.values().size(); ++index) {
        require_near(restored_logits.values()[index], original_logits.values()[index],
                     1.0e-7F, "checkpoint did not restore model weights exactly");
    }
    require(restored_trainer.optimizer_update_count() == 1U,
            "checkpoint did not restore optimizer update count");
    require(restored_trainer.lifetime_training_token_count() == 6U,
            "checkpoint did not restore lifetime training tokens");

    TrainerConfig mismatched_config = trainer_config;
    mismatched_config.beta1 = 0.8F;
    TransformerModel mismatched_model(tiny_config());
    TransformerTrainer mismatched_trainer(mismatched_model, mismatched_config);
    bool rejected_optimizer_mismatch = false;
    try {
        mismatched_trainer.load_checkpoint(checkpoint.string());
    } catch (const std::runtime_error&) {
        rejected_optimizer_mismatch = true;
    }
    require(rejected_optimizer_mismatch,
            "checkpoint accepted incompatible AdamW/schedule hyperparameters");
    std::filesystem::remove(checkpoint, error);
}

void variable_windows_are_weighted_by_tokens() {
    using namespace agentari::nn;
    TransformerModel model(tiny_config());
    TrainerConfig config;
    config.maximum_sequence_length = 4U;
    TransformerTrainer trainer(model, config);
    const TrainingExample short_example{
        .input_ids = {0U},
        .target_ids = {1U},
    };
    const TrainingExample long_example{
        .input_ids = {0U, 1U, 2U},
        .target_ids = {1U, 2U, 3U},
    };
    const float short_loss = trainer.evaluate(std::span<const TrainingExample>(&short_example, 1U));
    const float long_loss = trainer.evaluate(std::span<const TrainingExample>(&long_example, 1U));
    const std::array<TrainingExample, 2U> combined{short_example, long_example};
    const float combined_loss = trainer.evaluate(combined);
    const float expected = (short_loss + 3.0F * long_loss) / 4.0F;
    require_near(combined_loss, expected, 1.0e-6F,
                 "variable-length evaluation was not token weighted");
}

void activation_checkpointing_preserves_exact_gradients() {
    using namespace agentari::nn;
    TransformerConfig ordinary_config = tiny_config();
    ordinary_config.layer_count = 2U;
    TransformerConfig checkpointed_config = ordinary_config;
    checkpointed_config.activation_checkpointing = true;
    TransformerModel ordinary(ordinary_config);
    TransformerModel checkpointed(checkpointed_config);
    const std::vector<std::size_t> input{0U, 1U, 2U, 3U};
    const std::vector<std::size_t> target{1U, 2U, 3U, 4U};
    const Tensor ordinary_loss = ordinary.loss(input, target);
    const Tensor checkpointed_loss = checkpointed.loss(input, target);
    require_near(checkpointed_loss.values()[0U], ordinary_loss.values()[0U],
                 1.0e-6F, "activation checkpoint changed forward loss");
    ordinary_loss.backward();
    checkpointed_loss.backward();
    const auto ordinary_parameters = ordinary.parameters();
    const auto checkpointed_parameters = checkpointed.parameters();
    require(ordinary_parameters.size() == checkpointed_parameters.size(),
            "activation checkpoint changed the parameter layout");
    for (std::size_t parameter = 0U; parameter < ordinary_parameters.size(); ++parameter) {
        const auto& expected = ordinary_parameters[parameter]->grad_values();
        const auto& actual = checkpointed_parameters[parameter]->grad_values();
        require(expected.size() == actual.size(),
                "activation checkpoint changed a gradient shape");
        for (std::size_t index = 0U; index < expected.size(); ++index) {
            require_near(actual[index], expected[index], 2.0e-5F,
                         "activation checkpoint changed a parameter gradient");
        }
    }
}

void custom_neurons_can_guide_without_stealing_gradients() {
    using namespace agentari::nn;
    agentari::neuron::NeuronGuidanceConfig guidance_config;
    guidance_config.neuron_count = 4U;
    guidance_config.scale = 0.02F;
    guidance_config.mix.add_custom_percentage<TestGuidanceNeuron>("test_guidance", 100.0F);
    agentari::neuron::NeuronGuidance guidance(8U, guidance_config);

    TransformerModel model(tiny_config());
    const std::vector<std::size_t> input{0U, 1U, 2U};
    const std::vector<std::size_t> target{1U, 2U, 3U};
    const Tensor hidden({3U, 8U}, 0.25F, true);
    const Tensor residual = guidance.forward(hidden);
    require(residual.shape() == hidden.shape(), "guidance residual shape mismatch");
    require(!residual.requires_grad(), "guidance residual must be detached");
    const Tensor loss = model.loss_with_guidance(input, target, guidance);
    require(std::isfinite(loss.values()[0U]), "guided Transformer loss is not finite");
    loss.backward();
    require(l2_norm(model.parameters()) > 0.0F,
            "detached guidance path removed the Transformer gradient");
    guidance.observe(hidden, 0.25F, 0.01F);
}

}  // namespace

int main() {
    try {
        dataset_windowing_is_lossless_and_deterministic();
        trainer_updates_and_round_trips_losslessly();
        variable_windows_are_weighted_by_tokens();
        activation_checkpointing_preserves_exact_gradients();
        custom_neurons_can_guide_without_stealing_gradients();
        std::cout << "agentari transformer training tests passed\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& exception) {
        std::cerr << "agentari transformer training tests failed: " << exception.what() << '\n';
        return EXIT_FAILURE;
    }
}
