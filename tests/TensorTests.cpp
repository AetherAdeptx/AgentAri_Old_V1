#include "agentari/CudaBackend.hpp"
#include "agentari/NeuralNetwork.hpp"
#include "agentari/CheckedMath.hpp"
#include "agentari/Kernel.hpp"
#include "agentari/Profiler.hpp"
#include "agentari/VulkanBackend.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void require_near(float actual, float expected, float tolerance, const std::string& message) {
    if (std::fabs(actual - expected) > tolerance) {
        throw std::runtime_error(message + " actual=" + std::to_string(actual) +
                                 " expected=" + std::to_string(expected));
    }
}

void tensor_math_and_autograd() {
    using namespace agentari::nn;
    Tensor left({2U, 2U}, std::vector<float>{1.0F, 2.0F, 3.0F, 4.0F}, true);
    Tensor right({2U, 2U}, std::vector<float>{2.0F, 0.0F, 1.0F, 2.0F}, true);
    const Tensor product = matmul(left, right);
    require_near(product.at({0U, 0U}), 4.0F, 1.0e-6F, "matmul value mismatch");
    require_near(product.at({1U, 1U}), 8.0F, 1.0e-6F, "matmul value mismatch");

    const Tensor loss = sum(product);
    loss.backward();
    require_near(left.grad_values()[0U], 2.0F, 1.0e-6F, "matmul left gradient mismatch");
    require_near(left.grad_values()[1U], 3.0F, 1.0e-6F, "matmul left gradient mismatch");
    require_near(right.grad_values()[0U], 4.0F, 1.0e-6F, "matmul right gradient mismatch");
    require_near(right.grad_values()[3U], 6.0F, 1.0e-6F, "matmul right gradient mismatch");

    Tensor bias({2U}, std::vector<float>{1.0F, 2.0F}, true);
    const Tensor biased = product + bias;
    require_near(biased.at({1U, 0U}), 11.0F, 1.0e-6F, "final-dimension broadcast mismatch");
    require_near(biased.at({1U, 1U}), 10.0F, 1.0e-6F, "final-dimension broadcast mismatch");
}

void intermediate_gradients_are_lazy_and_released() {
    using namespace agentari::nn;
    Tensor input({2U}, std::vector<float>{2.0F, 3.0F}, true);
    const Tensor intermediate = input * input;
    require(intermediate.grad_values().empty(),
            "intermediate tensor retained a forward-pass gradient buffer");

    const Tensor loss = sum(intermediate);
    loss.backward();
    require_near(input.grad_values()[0U], 4.0F, 1.0e-6F,
                 "lazy gradient changed the first derivative");
    require_near(input.grad_values()[1U], 6.0F, 1.0e-6F,
                 "lazy gradient changed the second derivative");
    require(intermediate.grad_values().empty(),
            "intermediate gradient was not released after backward");
}

void tiled_matmul_preserves_forward_and_backward_values() {
    using namespace agentari::nn;
    constexpr std::size_t rows = 17U;
    constexpr std::size_t inner = 19U;
    constexpr std::size_t columns = 23U;
    std::vector<float> left_values(rows * inner);
    std::vector<float> right_values(inner * columns);
    for (std::size_t index = 0U; index < left_values.size(); ++index) {
        left_values[index] = static_cast<float>(static_cast<int>(index % 11U) - 5) * 0.125F;
    }
    for (std::size_t index = 0U; index < right_values.size(); ++index) {
        right_values[index] = static_cast<float>(static_cast<int>(index % 13U) - 6) * 0.0625F;
    }
    Tensor left({rows, inner}, left_values, true);
    Tensor right({inner, columns}, right_values, true);
    const Tensor product = matmul(left, right);
    for (std::size_t row = 0U; row < rows; ++row) {
        for (std::size_t column = 0U; column < columns; ++column) {
            float expected = 0.0F;
            for (std::size_t index = 0U; index < inner; ++index) {
                expected += left_values[row * inner + index] *
                            right_values[index * columns + column];
            }
            require_near(product.values()[row * columns + column], expected, 1.0e-5F,
                         "tiled matmul forward value mismatch");
        }
    }
    sum(product).backward();
    for (std::size_t row = 0U; row < rows; ++row) {
        for (std::size_t index = 0U; index < inner; ++index) {
            float expected = 0.0F;
            for (std::size_t column = 0U; column < columns; ++column) {
                expected += right_values[index * columns + column];
            }
            require_near(left.grad_values()[row * inner + index], expected, 1.0e-5F,
                         "tiled matmul left gradient mismatch");
        }
    }
    for (std::size_t index = 0U; index < inner; ++index) {
        for (std::size_t column = 0U; column < columns; ++column) {
            float expected = 0.0F;
            for (std::size_t row = 0U; row < rows; ++row) {
                expected += left_values[row * inner + index];
            }
            require_near(right.grad_values()[index * columns + column], expected, 1.0e-5F,
                         "tiled matmul right gradient mismatch");
        }
    }
}

void policy_matrix_components() {
    using namespace agentari::nn::kernel;
    F32CpuMatrix left(2U, 3U);
    left(0U, 0U) = 1.0F;
    left(0U, 1U) = 2.0F;
    left(0U, 2U) = 3.0F;
    left(1U, 0U) = 4.0F;
    left(1U, 1U) = 5.0F;
    left(1U, 2U) = 6.0F;
    Matrix<float, CpuBackend, ColumnMajor> right(3U, 2U);
    right(0U, 0U) = 7.0F;
    right(0U, 1U) = 8.0F;
    right(1U, 0U) = 9.0F;
    right(1U, 1U) = 10.0F;
    right(2U, 0U) = 11.0F;
    right(2U, 1U) = 12.0F;
    const F32CpuMatrix result = left.matmul(right);
    require_near(result(0U, 0U), 58.0F, 1.0e-6F, "policy matrix product mismatch");
    require_near(result(1U, 1U), 154.0F, 1.0e-6F, "policy matrix product mismatch");
}

void normalization_and_attention() {
    using namespace agentari::nn;
    Tensor input({1U, 2U, 3U, 4U},
                 std::vector<float>{1.0F, 0.0F, 0.0F, 0.0F,
                                    0.0F, 1.0F, 0.0F, 0.0F,
                                    0.0F, 0.0F, 1.0F, 0.0F,
                                    0.0F, 0.0F, 0.0F, 1.0F,
                                    1.0F, 1.0F, 0.0F, 0.0F,
                                    0.0F, 1.0F, 1.0F, 0.0F},
                 true);
    Tensor query = apply_rope(input, 4U, 10000.0F);
    Tensor key = apply_rope(input, 4U, 10000.0F);
    Tensor value = input;
    const Tensor attended = scaled_dot_product_attention(query, key, value, true);
    require(attended.shape() == Shape{1U, 2U, 3U, 4U}, "attention shape mismatch");
    const Tensor normalized = rms_norm(input.reshape({6U, 4U}), Tensor::ones({4U}, true), 1.0e-5F);
    require(normalized.shape() == Shape{6U, 4U}, "RMSNorm shape mismatch");
    const Tensor loss = mean(attended) + mean(normalized);
    loss.backward();
    require(input.has_grad(), "attention and normalization did not produce gradients");
}

void rank_generic_rms_norm_matches_flattened_reference() {
    using namespace agentari::nn;
    std::vector<float> values(2U * 3U * 5U * 7U);
    for (std::size_t index = 0U; index < values.size(); ++index) {
        values[index] = static_cast<float>(static_cast<int>(index % 17U) - 8) * 0.125F;
    }
    const std::vector<float> weights{0.75F, 1.0F, 1.25F, 0.5F, 1.5F, 0.9F, 1.1F};
    Tensor rank_four({2U, 3U, 5U, 7U}, values, true);
    Tensor flattened({30U, 7U}, values, true);
    Tensor rank_four_weight({7U}, weights, true);
    Tensor flattened_weight({7U}, weights, true);

    const Tensor direct = rms_norm(rank_four, rank_four_weight, 1.0e-5F);
    const Tensor reference = rms_norm(flattened, flattened_weight, 1.0e-5F);
    require(direct.shape() == Shape{2U, 3U, 5U, 7U},
            "rank-generic RMSNorm changed the input shape");
    for (std::size_t index = 0U; index < values.size(); ++index) {
        require_near(direct.values()[index], reference.values()[index], 1.0e-6F,
                     "rank-generic RMSNorm forward differs from flattened reference");
    }
    sum(direct).backward();
    sum(reference).backward();
    for (std::size_t index = 0U; index < values.size(); ++index) {
        require_near(rank_four.grad_values()[index], flattened.grad_values()[index], 1.0e-5F,
                     "rank-generic RMSNorm input gradient differs from reference");
    }
    for (std::size_t index = 0U; index < weights.size(); ++index) {
        require_near(rank_four_weight.grad_values()[index],
                     flattened_weight.grad_values()[index], 1.0e-5F,
                     "rank-generic RMSNorm weight gradient differs from reference");
    }
}

void precomputed_rope_matches_formula_and_reuses_tables() {
    using namespace agentari::nn;
    constexpr std::size_t maximum_positions = 16384U;
    constexpr std::size_t rotary_dimension = 6U;
    constexpr float theta = 10000.0F;
    const auto table = shared_rope_table(maximum_positions, rotary_dimension, theta);
    require(table == shared_rope_table(maximum_positions, rotary_dimension, theta),
            "identical RoPE configurations did not share one table");

    const std::vector<float> values{
        0.25F, -0.5F, 0.75F, 1.0F, -1.25F, 1.5F, 7.0F,
        -0.1F, 0.2F, -0.3F, 0.4F, -0.5F, 0.6F, -9.0F,
    };
    Tensor input({1U, 1U, 2U, 7U}, values, true);
    const std::size_t offset = maximum_positions - 2U;
    const Tensor rotated = apply_rope(input, table, offset);
    for (std::size_t position = 0U; position < 2U; ++position) {
        const std::size_t base = position * 7U;
        for (std::size_t dimension = 0U; dimension < rotary_dimension; dimension += 2U) {
            const float exponent = static_cast<float>(dimension) /
                                   static_cast<float>(rotary_dimension);
            const float angle = static_cast<float>(offset + position) /
                                std::pow(theta, exponent);
            const float cosine = std::cos(angle);
            const float sine = std::sin(angle);
            require_near(rotated.values()[base + dimension],
                         values[base + dimension] * cosine -
                             values[base + dimension + 1U] * sine,
                         1.0e-4F, "precomputed RoPE first component differs from formula");
            require_near(rotated.values()[base + dimension + 1U],
                         values[base + dimension] * sine +
                             values[base + dimension + 1U] * cosine,
                         1.0e-4F, "precomputed RoPE second component differs from formula");
        }
        require(rotated.values()[base + 6U] == values[base + 6U],
                "RoPE changed a non-rotary feature");
    }
    sum(rotated).backward();
    for (std::size_t position = 0U; position < 2U; ++position) {
        const std::size_t base = position * 7U;
        for (std::size_t dimension = 0U; dimension < rotary_dimension; dimension += 2U) {
            const float exponent = static_cast<float>(dimension) /
                                   static_cast<float>(rotary_dimension);
            const float angle = static_cast<float>(offset + position) /
                                std::pow(theta, exponent);
            const float cosine = std::cos(angle);
            const float sine = std::sin(angle);
            require_near(input.grad_values()[base + dimension], cosine + sine, 1.0e-4F,
                         "precomputed RoPE first gradient differs from formula");
            require_near(input.grad_values()[base + dimension + 1U], cosine - sine, 1.0e-4F,
                         "precomputed RoPE second gradient differs from formula");
        }
        require_near(input.grad_values()[base + 6U], 1.0F, 1.0e-7F,
                     "RoPE passthrough gradient changed");
    }
}

void checked_size_helpers_reject_overflow() {
    require(agentari::checked_add_size(7U, 9U) == 16U,
            "checked addition changed a valid value");
    require(agentari::checked_offset(3U, 11U, 4U) == 37U,
            "checked offset changed a valid value");
    bool rejected = false;
    try {
        (void)agentari::checked_mul_size(std::numeric_limits<std::size_t>::max(), 2U);
    } catch (const std::overflow_error&) {
        rejected = true;
    }
    require(rejected, "checked multiplication accepted an overflowing value");
}

void profiler_is_switchable_and_records_hot_paths() {
    using namespace agentari;
    using namespace agentari::nn;
    profile::reset();
    profile::set_enabled(true);
    Tensor left({3U, 5U}, 0.25F, true);
    Tensor right({5U, 7U}, -0.5F, true);
    sum(matmul(left, right)).backward();
    const profile::Snapshot enabled = profile::snapshot();
    require(enabled.events[static_cast<std::size_t>(profile::Event::matmul_forward)].calls == 1U,
            "profiler did not record matmul forward");
    require(enabled.events[static_cast<std::size_t>(profile::Event::matmul_backward_input)].calls == 1U &&
                enabled.events[static_cast<std::size_t>(profile::Event::matmul_backward_weight)].calls == 1U,
            "profiler did not record matmul backward kernels");
    profile::set_enabled(false);
    (void)matmul(Tensor({1U, 1U}, 1.0F), Tensor({1U, 1U}, 1.0F));
    const profile::Snapshot disabled = profile::snapshot();
    require(disabled.events[static_cast<std::size_t>(profile::Event::matmul_forward)].calls ==
                enabled.events[static_cast<std::size_t>(profile::Event::matmul_forward)].calls,
            "disabled profiler continued recording events");
    profile::reset();
}

void fused_linear_and_swiglu_match_reference_graphs() {
    using namespace agentari::nn;
    const std::vector<float> input_values{
        0.25F, -0.5F, 0.75F, 1.0F, -1.25F, 1.5F,
    };
    const std::vector<float> weight_values{
        0.1F, -0.2F, 0.3F, 0.4F,
        -0.5F, 0.6F, -0.7F, 0.8F,
        0.9F, -1.0F, 1.1F, -1.2F,
    };
    const std::vector<float> bias_values{0.05F, -0.1F, 0.15F, -0.2F};
    Tensor fused_input({2U, 3U}, input_values, true);
    Tensor reference_input({2U, 3U}, input_values, true);
    Tensor fused_weight({3U, 4U}, weight_values, true);
    Tensor reference_weight({3U, 4U}, weight_values, true);
    Tensor fused_bias({4U}, bias_values, true);
    Tensor reference_bias({4U}, bias_values, true);
    const Tensor fused_linear = linear_with_bias(fused_input, fused_weight, fused_bias);
    const Tensor reference_linear = matmul(reference_input, reference_weight) + reference_bias;
    for (std::size_t index = 0U; index < fused_linear.numel(); ++index) {
        require_near(fused_linear.values()[index], reference_linear.values()[index], 1.0e-7F,
                     "fused linear forward differs from reference");
    }
    sum(fused_linear).backward();
    sum(reference_linear).backward();
    for (std::size_t index = 0U; index < fused_input.numel(); ++index) {
        require_near(fused_input.grad_values()[index], reference_input.grad_values()[index],
                     1.0e-6F, "fused linear input gradient differs from reference");
    }
    for (std::size_t index = 0U; index < fused_weight.numel(); ++index) {
        require_near(fused_weight.grad_values()[index], reference_weight.grad_values()[index],
                     1.0e-6F, "fused linear weight gradient differs from reference");
    }
    for (std::size_t index = 0U; index < fused_bias.numel(); ++index) {
        require_near(fused_bias.grad_values()[index], reference_bias.grad_values()[index],
                     1.0e-6F, "fused linear bias gradient differs from reference");
    }

    const std::vector<float> gate_values{-4.0F, -1.0F, 0.0F, 0.5F, 2.0F, 5.0F};
    const std::vector<float> value_values{1.5F, -2.0F, 0.25F, 3.0F, -0.75F, 0.1F};
    Tensor fused_gate({2U, 3U}, gate_values, true);
    Tensor reference_gate({2U, 3U}, gate_values, true);
    Tensor fused_value({2U, 3U}, value_values, true);
    Tensor reference_value({2U, 3U}, value_values, true);
    const Tensor fused_product = swiglu_product(fused_gate, fused_value);
    const Tensor reference_product = silu(reference_gate) * reference_value;
    for (std::size_t index = 0U; index < fused_product.numel(); ++index) {
        require_near(fused_product.values()[index], reference_product.values()[index], 1.0e-7F,
                     "fused SwiGLU forward differs from reference");
    }
    sum(fused_product).backward();
    sum(reference_product).backward();
    for (std::size_t index = 0U; index < fused_gate.numel(); ++index) {
        require_near(fused_gate.grad_values()[index], reference_gate.grad_values()[index],
                     1.0e-6F, "fused SwiGLU gate gradient differs from reference");
        require_near(fused_value.grad_values()[index], reference_value.grad_values()[index],
                     1.0e-6F, "fused SwiGLU value gradient differs from reference");
    }
}

void memory_efficient_attention_is_exact() {
    using namespace agentari::nn;
    Tensor query({1U, 1U, 3U, 2U}, 0.0F, true);
    Tensor key({1U, 1U, 3U, 2U}, 0.0F, true);
    Tensor value({1U, 1U, 3U, 1U}, std::vector<float>{1.0F, 3.0F, 5.0F}, true);
    const Tensor attended = scaled_dot_product_attention(query, key, value, true);
    require_near(attended.values()[0U], 1.0F, 1.0e-6F,
                 "causal attention first row mismatch");
    require_near(attended.values()[1U], 2.0F, 1.0e-6F,
                 "causal attention second row mismatch");
    require_near(attended.values()[2U], 3.0F, 1.0e-6F,
                 "causal attention third row mismatch");
    sum(attended).backward();
    require_near(value.grad_values()[0U], 1.0F + 0.5F + 1.0F / 3.0F, 1.0e-5F,
                 "recomputed attention first value gradient mismatch");
    require_near(value.grad_values()[1U], 0.5F + 1.0F / 3.0F, 1.0e-5F,
                 "recomputed attention second value gradient mismatch");
    require_near(value.grad_values()[2U], 1.0F / 3.0F, 1.0e-5F,
                 "recomputed attention third value gradient mismatch");
}

void transformer_forward_backward_and_generation() {
    using namespace agentari::nn;
    TransformerConfig config;
    config.vocabulary_size = 16U;
    config.maximum_sequence_length = 16U;
    config.model_dimension = 16U;
    config.layer_count = 1U;
    config.attention_head_count = 4U;
    config.key_value_head_count = 2U;
    config.feed_forward_dimension = 32U;
    config.qk_normalization = true;
    config.seed = 123U;

    TransformerModel model(config);
    const std::vector<std::size_t> input{1U, 2U, 3U, 4U};
    const std::vector<std::size_t> target{2U, 3U, 4U, 5U};
    const Tensor logits = model.forward(input);
    require(logits.shape() == Shape{4U, 16U}, "Transformer logits shape mismatch");
    {
        NoGradGuard no_grad;
        std::vector<KeyValueCache> cache(config.layer_count);
        for (std::size_t position = 0U; position < input.size(); ++position) {
            const Tensor step_logits = model.step(input[position], cache, position);
            for (std::size_t token = 0U; token < config.vocabulary_size; ++token) {
                require_near(step_logits.values()[token],
                             logits.values()[position * config.vocabulary_size + token],
                             1.0e-5F,
                             "cached decoding differs from full-sequence attention");
            }
        }
    }
    const Tensor loss = model.loss(input, target);
    require(std::isfinite(loss.values()[0U]), "Transformer loss is not finite");
    loss.backward();

    auto parameters = model.parameters();
    require(!parameters.empty(), "Transformer did not expose parameters");
    require(l2_norm(parameters) > 0.0F, "Transformer gradients are empty");
    clip_grad_norm(parameters, 1.0F);
    AdamW optimizer(parameters, 1.0e-3F);
    optimizer.step();
    optimizer.zero_grad();
    require(optimizer.update_count() == 1U, "AdamW update count mismatch");

    const auto generated = model.generate(input, GenerationConfig{
        .maximum_new_tokens = 3U,
        .temperature = 0.0F,
        .top_k = 0U,
        .seed = 9U,
    });
    require(generated.size() == 7U, "generation length mismatch");
    const auto branches = model.generate_branches(input, MultiBranchGenerationConfig{
        .generation = GenerationConfig{
            .maximum_new_tokens = 2U,
            .temperature = 0.8F,
            .top_k = 4U,
            .seed = 19U,
        },
        .branch_count = 3U,
    });
    require(branches.size() == 3U && branches[0U].tokens.size() == 6U &&
                branches[0U].log_probability >= branches[1U].log_probability,
            "multi-branch generation did not return ranked candidates");
    require(model.parameter_count() == 2744U, "QK-normalized parameter count mismatch");
}

void rejects_non_finite_cross_entropy_input() {
    using namespace agentari::nn;
    Tensor logits({1U, 2U}, std::vector<float>{
                                        std::numeric_limits<float>::infinity(), 0.0F},
                  false);
    bool rejected = false;
    try {
        (void)cross_entropy(logits, {0U});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "cross_entropy accepted non-finite logits");
}

void rejects_invalid_generation_sampling_settings() {
    using namespace agentari::nn;
    TransformerConfig config;
    config.vocabulary_size = 8U;
    config.maximum_sequence_length = 8U;
    config.model_dimension = 8U;
    config.layer_count = 1U;
    config.attention_head_count = 2U;
    config.key_value_head_count = 1U;
    config.feed_forward_dimension = 16U;
    TransformerModel model(config);

    GenerationConfig invalid_top_p;
    invalid_top_p.maximum_new_tokens = 1U;
    invalid_top_p.top_p = 0.0F;
    bool rejected_top_p = false;
    try {
        (void)model.generate({1U, 2U}, invalid_top_p);
    } catch (const std::invalid_argument&) {
        rejected_top_p = true;
    }
    require(rejected_top_p, "generation accepted an invalid top-p value");

    GenerationConfig invalid_penalty;
    invalid_penalty.maximum_new_tokens = 1U;
    invalid_penalty.repetition_penalty = 0.5F;
    bool rejected_penalty = false;
    try {
        (void)model.generate({1U, 2U}, invalid_penalty);
    } catch (const std::invalid_argument&) {
        rejected_penalty = true;
    }
    require(rejected_penalty, "generation accepted a sub-neutral repetition penalty");
}

void rejects_invalid_tensor_and_optimizer_edges() {
    using namespace agentari::nn;

    bool rejected_empty_mean = false;
    try {
        (void)mean(Tensor({0U, 2U}, 0.0F));
    } catch (const std::invalid_argument&) {
        rejected_empty_mean = true;
    }
    require(rejected_empty_mean, "mean accepted an empty tensor");

    bool rejected_non_finite_softmax = false;
    try {
        (void)softmax(Tensor({1U}, std::vector<float>{std::numeric_limits<float>::infinity()}));
    } catch (const std::invalid_argument&) {
        rejected_non_finite_softmax = true;
    }
    require(rejected_non_finite_softmax, "softmax accepted a non-finite scalar");

    bool rejected_non_finite_gradient = false;
    try {
        Tensor value({1U}, std::vector<float>{1.0F}, true);
        value.backward(Tensor({1U},
                              std::vector<float>{std::numeric_limits<float>::quiet_NaN()}));
    } catch (const std::invalid_argument&) {
        rejected_non_finite_gradient = true;
    }
    require(rejected_non_finite_gradient, "autograd accepted a non-finite gradient");

    bool rejected_non_finite_optimizer_state = false;
    try {
        Tensor parameter({1U}, std::vector<float>{1.0F}, true);
        AdamW optimizer({&parameter});
        AdamW::State state = optimizer.state();
        state.first_moment[0U][0U] = std::numeric_limits<float>::quiet_NaN();
        optimizer.load_state(std::move(state));
    } catch (const std::invalid_argument&) {
        rejected_non_finite_optimizer_state = true;
    }
    require(rejected_non_finite_optimizer_state,
            "AdamW accepted a non-finite optimizer state");
}

void streamed_adamw_matches_in_memory() {
    using namespace agentari::nn;
    const std::filesystem::path state_directory =
        std::filesystem::temp_directory_path() / "agentari-streamed-adamw-test";
    std::error_code cleanup_error;
    std::filesystem::remove_all(state_directory, cleanup_error);

    Tensor memory_parameter({3U}, std::vector<float>{1.0F, -2.0F, 3.0F}, true);
    Tensor streamed_parameter({3U}, std::vector<float>{1.0F, -2.0F, 3.0F}, true);
    AdamW memory_optimizer({&memory_parameter}, 1.0e-3F, 0.9F, 0.999F,
                           1.0e-8F, 0.01F);
    AdamW streamed_optimizer({&streamed_parameter}, 1.0e-3F, 0.9F, 0.999F,
                             1.0e-8F, 0.01F,
                             AdamW::StateStorage::streamed_fp32,
                             state_directory);
    require(std::filesystem::is_regular_file(state_directory / "first-moments.fp32") &&
                std::filesystem::is_regular_file(state_directory / "second-moments.fp32"),
            "streamed AdamW did not create its contiguous moment files");
    require(!std::filesystem::exists(state_directory / "first-moment-0.fp32"),
            "streamed AdamW unexpectedly created per-parameter moment files");

    const std::vector<float> gradient{0.1F, -0.2F, 0.3F};
    for (std::size_t index = 0U; index < gradient.size(); ++index) {
        memory_parameter.internal()->grad[index] = gradient[index];
        streamed_parameter.internal()->grad[index] = gradient[index];
    }
    memory_optimizer.step();
    streamed_optimizer.step();
    for (std::size_t index = 0U; index < gradient.size(); ++index) {
        require(memory_parameter.values()[index] == streamed_parameter.values()[index],
                "streamed AdamW first update changed parameter arithmetic");
    }
    require(memory_optimizer.first_moment_copy(0U) == streamed_optimizer.first_moment_copy(0U),
            "streamed AdamW first moment changed arithmetic");
    require(memory_optimizer.second_moment_copy(0U) == streamed_optimizer.second_moment_copy(0U),
            "streamed AdamW second moment changed arithmetic");

    bool rejected_full_snapshot = false;
    try {
        (void)streamed_optimizer.state();
    } catch (const std::logic_error&) {
        rejected_full_snapshot = true;
    }
    require(rejected_full_snapshot,
            "streamed AdamW unexpectedly materialized a full optimizer snapshot");

    memory_parameter.zero_grad();
    streamed_parameter.zero_grad();
    for (std::size_t index = 0U; index < gradient.size(); ++index) {
        memory_parameter.internal()->grad[index] = gradient[index] * 0.5F;
        streamed_parameter.internal()->grad[index] = gradient[index] * 0.5F;
    }
    memory_optimizer.step();
    streamed_optimizer.step();
    require(memory_optimizer.update_count() == streamed_optimizer.update_count(),
            "streamed AdamW update count diverged");
    for (std::size_t index = 0U; index < gradient.size(); ++index) {
        require(memory_parameter.values()[index] == streamed_parameter.values()[index],
                "streamed AdamW second update changed parameter arithmetic");
    }
    std::filesystem::remove_all(state_directory, cleanup_error);
    require(!cleanup_error, "could not clean streamed AdamW test state");
}

void streamed_bf16_adamw_uses_half_size_moment_banks() {
    using namespace agentari::nn;
    const std::filesystem::path state_directory =
        std::filesystem::temp_directory_path() / "agentari-streamed-bf16-adamw-test";
    std::error_code cleanup_error;
    std::filesystem::remove_all(state_directory, cleanup_error);
    Tensor parameter({3U}, std::vector<float>{1.0F, -2.0F, 3.0F}, true);
    AdamW optimizer({&parameter}, 1.0e-3F, 0.9F, 0.999F, 1.0e-8F, 0.01F,
                    AdamW::StateStorage::streamed_bf16, state_directory);
    require(std::filesystem::file_size(state_directory / "first-moments.bf16") ==
                3U * sizeof(std::uint16_t),
            "BF16 AdamW first moment bank was not half precision");
    parameter.internal()->grad[0U] = 0.1F;
    parameter.internal()->grad[1U] = -0.2F;
    parameter.internal()->grad[2U] = 0.3F;
    optimizer.step();
    const std::vector<float> first = optimizer.first_moment_copy(0U);
    const std::vector<float> second = optimizer.second_moment_copy(0U);
    require(optimizer.update_count() == 1U && std::isfinite(parameter.values()[0U]) &&
                std::isfinite(first[0U]) && std::isfinite(second[0U]) && second[0U] >= 0.0F,
            "BF16 AdamW produced an invalid update");
    std::filesystem::remove_all(state_directory, cleanup_error);
    require(!cleanup_error, "could not clean streamed BF16 AdamW test state");
}

void streamed_adamw_failure_requires_checkpoint_reload() {
    using namespace agentari::nn;
    const auto run_case = [](const AdamW::FailureInjection injection,
                             const bool expect_reload,
                             const std::string& suffix) {
        const std::filesystem::path state_directory =
            std::filesystem::temp_directory_path() /
            ("agentari-streamed-adamw-failure-" + suffix);
        std::error_code cleanup_error;
        std::filesystem::remove_all(state_directory, cleanup_error);

        Tensor first({1U}, std::vector<float>{1.0F}, true);
        Tensor second({1U}, std::vector<float>{-1.0F}, true);
        AdamW optimizer({&first, &second}, 1.0e-3F, 0.9F, 0.999F,
                        1.0e-8F, 0.01F, AdamW::StateStorage::streamed_fp32,
                        state_directory);
        first.internal()->grad[0U] = 0.25F;
        second.internal()->grad[0U] = -0.5F;
        optimizer.set_failure_injection_for_tests(injection);
        bool failed = false;
        try {
            optimizer.step();
        } catch (const std::runtime_error&) {
            failed = true;
        }
        require(failed, "streamed AdamW failure injection did not fail");
        require(optimizer.requires_reload() == expect_reload,
                "streamed AdamW reload guard did not match mutation state");
        if (expect_reload) {
            bool blocked = false;
            try {
                optimizer.step();
            } catch (const std::logic_error&) {
                blocked = true;
            }
            require(blocked,
                    "poisoned streamed AdamW accepted another training update");
        }
        std::filesystem::remove_all(state_directory, cleanup_error);
        require(!cleanup_error, "could not clean streamed AdamW failure state");
    };

    // The first update-state read has not modified any parameters/moments.
    // Mid-update reads and every update-state write occur after mutation
    // begins and must fail-stop until a checkpoint reload.
    run_case({AdamW::FailureInjectionPoint::streamed_update_read, 1U}, false,
             "update-read-first");
    run_case({AdamW::FailureInjectionPoint::streamed_update_read, 3U}, true,
             "update-read-middle");
    run_case({AdamW::FailureInjectionPoint::streamed_update_write, 1U}, true,
             "update-write-first");
    run_case({AdamW::FailureInjectionPoint::streamed_update_write, 3U}, true,
             "update-write-middle");
    run_case({AdamW::FailureInjectionPoint::streamed_update_write, 4U}, true,
             "update-write-final");
}

void fused_gradient_clipping_matches_explicit_clipping() {
    using namespace agentari::nn;
    Tensor explicit_parameter({3U}, std::vector<float>{1.0F, -2.0F, 3.0F}, true);
    Tensor fused_parameter({3U}, std::vector<float>{1.0F, -2.0F, 3.0F}, true);
    AdamW explicit_optimizer({&explicit_parameter}, 1.0e-3F);
    AdamW fused_optimizer({&fused_parameter}, 1.0e-3F);
    const std::vector<float> gradients{3.0F, -4.0F, 12.0F};
    for (std::size_t index = 0U; index < gradients.size(); ++index) {
        explicit_parameter.internal()->grad[index] = gradients[index];
        fused_parameter.internal()->grad[index] = gradients[index];
    }
    constexpr float maximum_norm = 2.0F;
    const float norm = l2_norm({&fused_parameter});
    clip_grad_norm({&explicit_parameter}, maximum_norm);
    explicit_optimizer.step();
    fused_optimizer.step(maximum_norm / norm);
    for (std::size_t index = 0U; index < gradients.size(); ++index) {
        require_near(fused_parameter.values()[index], explicit_parameter.values()[index],
                     1.0e-7F, "fused gradient clipping changed AdamW values");
    }
}

void optional_vulkan_tensor_backend() {
    using namespace agentari::nn;
    agentari::gpu::VulkanComputeBackend gpu_backend;
    set_tensor_backend(TensorBackend::vulkan, &gpu_backend);
    Tensor left({16U, 16U}, 1.0F);
    Tensor right({16U, 16U}, 2.0F);
    const Tensor product = matmul(left, right);
    require_near(product.at({0U, 0U}), 32.0F, 1.0e-4F,
                 "optional Vulkan tensor matmul mismatch");
    require_near(product.at({15U, 15U}), 32.0F, 1.0e-4F,
                 "optional Vulkan tensor tail mismatch");
    if (gpu_backend.available()) {
        require(!gpu_backend.device_name().empty(),
                "available Vulkan backend did not report a device");
        const float gpu_left[4] = {1.0F, -2.0F, 3.0F, 4.0F};
        const float gpu_right[4] = {2.0F, 5.0F, -1.0F, 2.0F};
        float gpu_output[4]{};
        require(gpu_backend.elementwise(agentari::gpu::ElementwiseOperation::add,
                                        gpu_left, gpu_right, 4U, gpu_output),
                "Vulkan elementwise dispatch failed");
        require_near(gpu_output[0U], 3.0F, 1.0e-4F,
                     "Vulkan elementwise result mismatch");
        require_near(gpu_output[2U], 2.0F, 1.0e-4F,
                     "Vulkan elementwise tail mismatch");
    }
    set_tensor_backend(TensorBackend::cpu, nullptr);
    require(tensor_backend() == TensorBackend::cpu,
            "tensor backend did not restore CPU selection");
}

void optional_cuda_tensor_backend() {
    using namespace agentari::nn;
    agentari::gpu::CudaComputeBackend cuda_backend;
    set_tensor_backend(TensorBackend::cuda, nullptr, &cuda_backend);
    Tensor left({4U, 4U}, 1.0F);
    Tensor right({4U, 4U}, 2.0F);
    const Tensor product = matmul(left, right);
    // Unavailable CUDA must fall back to the portable CPU implementation;
    // available CUDA must produce the same exact small-matrix result.
    require_near(product.at({0U, 0U}), 8.0F, 1.0e-3F,
                 "optional CUDA tensor matmul mismatch");
    require_near(product.at({3U, 3U}), 8.0F, 1.0e-3F,
                 "optional CUDA tensor tail mismatch");
    set_tensor_backend(TensorBackend::cpu, nullptr);
    require(tensor_backend() == TensorBackend::cpu,
            "CUDA test did not restore CPU selection");
}

}  // namespace

int main() {
    try {
        tensor_math_and_autograd();
        intermediate_gradients_are_lazy_and_released();
        tiled_matmul_preserves_forward_and_backward_values();
        policy_matrix_components();
        normalization_and_attention();
        rank_generic_rms_norm_matches_flattened_reference();
        precomputed_rope_matches_formula_and_reuses_tables();
        checked_size_helpers_reject_overflow();
        profiler_is_switchable_and_records_hot_paths();
        fused_linear_and_swiglu_match_reference_graphs();
        memory_efficient_attention_is_exact();
        transformer_forward_backward_and_generation();
        rejects_non_finite_cross_entropy_input();
        rejects_invalid_generation_sampling_settings();
        rejects_invalid_tensor_and_optimizer_edges();
        streamed_adamw_matches_in_memory();
        streamed_bf16_adamw_uses_half_size_moment_banks();
        streamed_adamw_failure_requires_checkpoint_reload();
        fused_gradient_clipping_matches_explicit_clipping();
        optional_vulkan_tensor_backend();
        optional_cuda_tensor_backend();
        std::cout << "agentari tensor tests passed\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& exception) {
        std::cerr << "agentari tensor tests failed: " << exception.what() << '\n';
        return EXIT_FAILURE;
    }
}
