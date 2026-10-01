#include "agentari/BitPacking.hpp"
#include "agentari/FunctionalNeurons.hpp"
#include "agentari/Kernel.hpp"
#include "agentari/LosslessRag.hpp"
#include "agentari/HierarchicalPrediction.hpp"
#include "agentari/HybridMemory.hpp"
#include "agentari/Neuron.hpp"
#include "agentari/NeuronMix.hpp"
#include "agentari/Parallel.hpp"
#include "agentari/RunLog.hpp"
#include "agentari/System.hpp"

#include <chrono>
#include <cmath>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <span>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

class TestCustomNeuron final : public agentari::neuron::Neuron {
public:
    explicit TestCustomNeuron(const std::uint64_t seed) : seed_(seed) {}

    void reset_state() noexcept override { seed_ = 0U; }

private:
    std::uint64_t seed_{0U};
};

void bit_packing_round_trip() {
    using namespace agentari::bits;
    require(align_up(0U, 64U) == 0U, "zero alignment mismatch");
    require(align_up(65U, 64U) == 128U, "cache-line alignment mismatch");
    require(bits_required(0U) == 1U && bits_required(255U) == 8U,
            "bit-width calculation mismatch");

    BitWriter writer;
    writer.write(1U, 1U);
    writer.write(3U, 2U);
    writer.write(17U, 5U);
    writer.write(std::numeric_limits<std::uint64_t>::max(), 64U);
    BitReader reader(std::span<const std::byte>(writer.bytes()), writer.bit_count());
    require(reader.read(1U) == 1U, "one-bit round trip mismatch");
    require(reader.read(2U) == 3U, "two-bit round trip mismatch");
    require(reader.read(5U) == 17U, "five-bit round trip mismatch");
    require(reader.read(64U) == std::numeric_limits<std::uint64_t>::max(),
            "64-bit round trip mismatch");
    require(reader.remaining_bits() == 0U, "packed reader retained bits");

    PackedVector states(2U, 16U);
    for (std::size_t index = 0U; index < states.size(); ++index) {
        states.set(index, index % 4U);
    }
    require(states.bytes().size() == 4U, "two-bit state vector was not packed");
    for (std::size_t index = 0U; index < states.size(); ++index) {
        require(states.get(index) == index % 4U, "packed vector value mismatch");
    }

    AlignedPackedArray<3U> cache_states(257U);
    for (std::size_t index = 0U; index < cache_states.size(); ++index) {
        cache_states.set(index, index % 8U);
    }
    require(cache_states.block_count() >= 1U &&
                cache_states.bytes_reserved() % cache_states.alignment_bytes() == 0U,
            "aligned packed array did not reserve cache-line blocks");
    require(cache_states.get(0U) == 0U && cache_states.get(256U) == 0U,
            "aligned packed array boundary round trip mismatch");
    require(cache_states.get(127U) == 7U, "aligned packed array cross-block mismatch");
}

void topology_and_parallel_execution() {
    const agentari::system::CpuCapabilities capabilities =
        agentari::system::detect_cpu_capabilities();
    require(capabilities.topology.logical_processors >= 1U,
            "CPU detector returned no logical processors");
    require(capabilities.topology.physical_processors >= 1U,
            "CPU detector returned no physical processors");
    require(capabilities.topology.usable_processors >= 1U &&
                capabilities.topology.usable_processors <= capabilities.topology.logical_processors,
            "CPU affinity detector returned an invalid usable count");
    require(std::string(agentari::system::simd_name(capabilities.simd)).size() > 0U,
            "SIMD detector returned an empty name");
    const std::size_t automatic_workers = agentari::parallel::automatic_worker_count();
    require(automatic_workers >= 1U &&
                automatic_workers <= capabilities.topology.usable_processors,
            "automatic worker policy returned an invalid count");
    agentari::parallel::set_max_cpu_usage_percent(50U);
    require(agentari::parallel::available_worker_count() >= 1U &&
                agentari::parallel::available_worker_count() <=
                    capabilities.topology.usable_processors,
            "CPU usage budget returned an invalid worker cap");
    agentari::parallel::set_max_cpu_usage_percent(100U);
    agentari::parallel::set_default_worker_count(2U);
    require(agentari::parallel::default_worker_count() <= 2U,
            "configurable worker policy was not applied");
    require(agentari::parallel::default_blas_thread_count() == 1U,
            "worker budget unexpectedly changed default BLAS threads");
    agentari::parallel::set_default_worker_count(0U);
    require(agentari::parallel::default_blas_thread_count() == 1U,
            "automatic BLAS policy was not single-threaded");
    const agentari::system::GpuCapabilities gpu =
        agentari::system::detect_gpu_capabilities();
    require((!gpu.vulkan_candidate || gpu.device_count > 0U),
            "GPU detector returned an invalid candidate report");
    const agentari::system::HostMemoryCapabilities host =
        agentari::system::detect_host_memory_capabilities();
    require(host.total_bytes == 0U || host.available_bytes <= host.total_bytes,
            "host memory detector reported more available memory than total memory");

    std::vector<std::size_t> visits(10000U, 0U);
    agentari::parallel::Config config;
    config.worker_count = 0U;
    config.grain_size = 17U;
    config.minimum_parallel_work = 1U;
    // Exercise repeated invocations: the worker threads should remain alive
    // and reusable rather than being recreated for every kernel call.
    for (std::size_t round = 0U; round < 8U; ++round) {
        agentari::parallel::parallel_for(
            0U, visits.size(), [&visits](std::size_t index) { ++visits[index]; }, config);
    }
    for (const std::size_t visit : visits) {
        require(visit == 8U, "persistent parallel scheduler skipped or duplicated work");
    }
}

void hybrid_memory_residency_is_bounded_and_deterministic() {
    using agentari::memory::HybridResidencyConfig;
    using agentari::memory::pages_for;
    using agentari::memory::plan_hybrid_residency;
    constexpr std::size_t mib = 1024U * 1024U;
    const HybridResidencyConfig config{
        .requested_bytes = 10U * mib,
        .page_bytes = 2U * mib,
        .max_gpu_percent = 80U,
        .gpu_reserve_bytes = 1U * mib,
        .host_reserve_bytes = 2U * mib,
        .allow_cpu_fallback = true,
    };
    const auto plan = plan_hybrid_residency(config, 4U * mib, 8U * mib);
    require(plan.gpu_budget_bytes == 3U * mib && plan.gpu_bytes == 3U * mib,
            "GPU residency budget did not apply percentage and reserve caps");
    require(plan.host_budget_bytes == 6U * mib && plan.cpu_bytes == 6U * mib,
            "hybrid residency planner did not spill overflow to CPU RAM");
    require(plan.unavailable_bytes == 1U * mib && plan.gpu_pages == 2U &&
                plan.cpu_pages == 3U && plan.unavailable_pages == 1U,
            "hybrid residency page accounting was incorrect");
    require(pages_for(1U, 0U) == 0U,
            "zero-sized direct page calculation did not remain safe");

    HybridResidencyConfig zero_page_size = config;
    zero_page_size.page_bytes = 0U;
    const auto normalized_page_plan = plan_hybrid_residency(zero_page_size, 4U * mib, 8U * mib);
    require(normalized_page_plan.page_bytes == 1U && normalized_page_plan.gpu_pages == 3U * mib,
            "hybrid residency planner did not normalize a zero page size");

    HybridResidencyConfig no_fallback = config;
    no_fallback.allow_cpu_fallback = false;
    const auto device_only = plan_hybrid_residency(no_fallback, 4U * mib, 8U * mib);
    require(device_only.gpu_bytes == 3U * mib && device_only.cpu_bytes == 0U &&
                device_only.unavailable_bytes == 7U * mib,
            "hybrid residency planner ignored disabled CPU fallback");

    HybridResidencyConfig large_request = config;
    large_request.requested_bytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
    const auto large_plan = plan_hybrid_residency(large_request, 4ULL * 1024ULL * mib,
                                                  8ULL * 1024ULL * mib);
    require(large_plan.requested_bytes == 16ULL * 1024ULL * 1024ULL * 1024ULL &&
                large_plan.gpu_bytes != 0U && large_plan.cpu_bytes != 0U &&
                large_plan.unavailable_bytes != 0U,
            "large hybrid residency request overflowed or skipped fallback tiers");
}

void configurable_neurons() {
    using Basic = agentari::neuron::BasicNeuron<4U, 2U, 3U>;
    using Modern = agentari::neuron::ModernGatedNeuron<4U, 4U, 4U>;
    using Compact = agentari::neuron::CompactModernNeuron<4U, 4U, 4U>;
    using Binary = agentari::neuron::BinaryInferenceNeuron<4U, 2U, 3U>;
    using Sparse = agentari::neuron::SparseModernNeuron<4U, 4U, 2U>;
    require(Basic::input_width == 4U && Basic::state_width == 2U &&
                Basic::output_width == 3U,
            "basic neuron template dimensions were not preserved");
    require(Basic::bytes_per_instance() != Modern::bytes_per_instance(),
            "neuron feature templates did not change storage size");
    require(Compact::bytes_per_instance() < Modern::bytes_per_instance(),
            "compact neuron storage did not reduce memory footprint");

    const std::array<float, 4U> input{1.0F, -0.5F, 0.25F, 0.75F};
    const std::array<float, 4U> feedback{0.1F, 0.0F, -0.1F, 0.2F};
    std::array<float, 4U> target{0.5F, 0.0F, -0.5F, 0.25F};
    Modern modern(42U);
    const auto first = modern.forward(std::span<const float>(input),
                                      std::span<const float>(feedback));
    const auto prediction = modern.learn(std::span<const float>(input),
                                         std::span<const float>(target), 0.01F,
                                         std::span<const float>(feedback));
    require(std::isfinite(first[0U]) && std::isfinite(prediction[0U]),
            "modern neuron produced a non-finite activation");
    Binary binary(7U);
    const auto binary_output = binary.forward(std::span<const float>(input));
    require(std::isfinite(binary_output[0U]),
            "binary inference neuron produced a non-finite activation");
    Sparse sparse(99U);
    const auto sparse_output = sparse.forward(std::span<const float>(input),
                                              std::span<const float>(feedback));
    float routing_sum = 0.0F;
    for (const float weight : sparse.routing_weights()) {
        routing_sum += weight;
    }
    require(std::isfinite(sparse_output[0U]) && std::fabs(routing_sum - 1.0F) < 1.0e-5F,
            "sparse mixture neuron routing was invalid");
}

void storage_bounds_are_checked() {
    using namespace agentari::neuron;
    DenseStorage<2U> dense;
    QuantizedInt8Storage<2U> quantized;
    BinaryStorage<2U> binary;

    bool dense_rejected = false;
    try {
        (void)dense.get(2U);
    } catch (const std::out_of_range&) {
        dense_rejected = true;
    }
    require(dense_rejected, "dense neuron storage allowed an out-of-range read");

    bool quantized_rejected = false;
    try {
        quantized.set(2U, 1.0F);
    } catch (const std::out_of_range&) {
        quantized_rejected = true;
    }
    require(quantized_rejected, "quantized neuron storage allowed an out-of-range write");

    bool binary_rejected = false;
    try {
        binary.set(2U, 1.0F);
    } catch (const std::out_of_range&) {
        binary_rejected = true;
    }
    require(binary_rejected, "binary neuron storage allowed an out-of-range write");
}

void symmetric_neuron_layer_order_is_bounded_and_complete() {
    using agentari::neuron::NeuronMixConfig;
    const std::array<std::size_t, 6U> sizes{
        0U, 1U, 2U, 5U, 6U, agentari::neuron::max_neuron_mix_layers,
    };
    for (const std::size_t size : sizes) {
        const std::vector<std::size_t> order = NeuronMixConfig::symmetric_layer_order(size);
        require(order.size() == size, "symmetric layer order returned the wrong size");
        std::vector<bool> seen(size, false);
        for (const std::size_t layer : order) {
            require(layer < size, "symmetric layer order emitted an out-of-range layer");
            require(!seen[layer], "symmetric layer order emitted a duplicate layer");
            seen[layer] = true;
        }
        require(std::all_of(seen.begin(), seen.end(), [](const bool value) { return value; }),
                "symmetric layer order omitted a layer");
    }
    require(NeuronMixConfig::symmetric_layer_order(5U) ==
                std::vector<std::size_t>({2U, 3U, 1U, 4U, 0U}),
            "odd symmetric layer order changed its center-out traversal");
    require(NeuronMixConfig::symmetric_layer_order(6U) ==
                std::vector<std::size_t>({2U, 3U, 1U, 4U, 0U, 5U}),
            "even symmetric layer order changed its center-out traversal");

    bool rejected_too_many_layers = false;
    try {
        (void)NeuronMixConfig::symmetric_layer_order(
            agentari::neuron::max_neuron_mix_layers + 1U);
    } catch (const std::length_error&) {
        rejected_too_many_layers = true;
    }
    require(rejected_too_many_layers,
            "symmetric layer order accepted an unbounded layer allocation");
}

void configurable_neuron_mix() {
    using agentari::neuron::NeuronMixConfig;
    using agentari::neuron::NeuronType;

    NeuronMixConfig partial;
    partial.add(NeuronType::basic, 5.0F);
    partial.add(NeuronType::modern_gated, 4.0F);
    const auto partial_allocation = partial.allocate(1000U);
    require(partial_allocation.entry_count == 2U &&
                partial_allocation.entries[0U].neuron_count == 50U &&
                partial_allocation.entries[1U].neuron_count == 40U &&
                partial_allocation.assigned_neurons == 90U &&
                partial_allocation.unassigned_neurons == 910U,
            "partial neuron mix allocation did not preserve its remainder");

    const auto complete_allocation =
        agentari::neuron::default_neuron_mix().allocate(1000U);
    require(complete_allocation.entry_count == 15U &&
                complete_allocation.assigned_neurons == 1000U &&
                complete_allocation.unassigned_neurons == 0U,
            "complete neuron mix allocation did not consume the network budget");
    require(agentari::neuron::neuron_type_name(NeuronType::sparse_modern) ==
                "sparse_modern",
            "neuron mix type name was not stable");

    agentari::text::hierarchical::PredictionNetworkConfig network_config;
    network_config.total_neuron_count = 1000U;
    network_config.tokenizer_neuron_count = 1000U;
    network_config.neurons_per_layer = 1U;
    network_config.additional_layer_count = 0U;
    network_config.min_neurons_per_layer = 1U;
    network_config.neuron_mix = agentari::neuron::default_neuron_mix();
    agentari::text::hierarchical::HierarchicalPredictionNetwork network(network_config);
    require(network.neuron_mix_allocation().assigned_neurons == 1000U,
            "prediction network did not load its neuron mix");

    NeuronMixConfig custom;
    custom.add_custom_fixed<TestCustomNeuron>("test_custom", 2U, 0U);
    custom.add_percentage(NeuronType::basic, 100.0F);
    agentari::text::hierarchical::PredictionNetworkConfig custom_config;
    custom_config.total_neuron_count = 16U;
    custom_config.tokenizer_neuron_count = 16U;
    custom_config.neurons_per_layer = 1U;
    custom_config.additional_layer_count = 0U;
    custom_config.min_neurons_per_layer = 1U;
    custom_config.neuron_mix = custom;
    agentari::text::hierarchical::HierarchicalPredictionNetwork custom_network(custom_config);
    require(custom_network.instantiated_neuron_count() == 16U &&
                custom_network.neurons()[0U] != nullptr,
            "custom inherited neuron factory did not construct the neuron bank");
}

void immutable_functional_neurons() {
    using namespace agentari::neuron;
    CalculatorNeuron calculator(0U);
    const float first = calculator.scalar_forward(2.0F, 3.0F);
    const float learned = calculator.scalar_learn(2.0F, 999.0F, 1.0F, 3.0F);
    require(first == 5.0F && learned == first,
            "calculator capability changed through its learning hook");

    LogicGateNeuron logical_and(0U);
    require(logical_and.evaluate_gate(true, true) &&
                !logical_and.evaluate_gate(true, false),
            "logic capability returned an invalid truth table");

    ColorTransformNeuron color(0U);
    const auto transformed_color = color.transform({0.25F, 0.5F, 0.75F});
    require(std::fabs(transformed_color[0U] - 0.25F) < 1.0e-4F,
            "zero-phase color capability was not identity-like");

    GeometryTransformNeuron geometry(0U);
    const auto transformed_point = geometry.rotate_z({1.0F, 2.0F, 3.0F});
    require(std::fabs(transformed_point[0U] - 1.0F) < 1.0e-5F &&
                std::fabs(transformed_point[1U] - 2.0F) < 1.0e-5F,
            "zero-angle geometry capability was not identity");

    AudioProcessingNeuron audio(0U);
    require(std::fabs(audio.process_sample(0.5F, 0.0F)) <= 1.0F,
            "audio capability exceeded its normalized range");

    std::array<std::size_t, 20U> layer_capacities{};
    layer_capacities.fill(5000U);
    const auto allocation = default_neuron_mix().allocate(
        100000U, std::span<const std::size_t>(layer_capacities));
    std::size_t functional_count = 0U;
    for (std::size_t index = 5U; index < allocation.entry_count; ++index) {
        functional_count += allocation.entries[index].neuron_count;
    }
    require(functional_count == 250U,
            "functional capabilities did not occupy exactly 0.25 percent");
    std::array<bool, 20U> functional_layers{};
    for (const NeuronPlacement& placement : allocation.placements) {
        if (placement.number >= 6U) {
            functional_layers[placement.layer_id] = true;
        }
    }
    require(std::count(functional_layers.begin(), functional_layers.end(), true) ==
                static_cast<std::ptrdiff_t>(functional_layers.size()),
            "functional capabilities were not symmetrically scattered across layers");
}

void capability_library_contracts() {
    using namespace agentari::neuron;

    require(functional_neuron_catalog().size() == 17U &&
                functional_neuron_catalog().front().id == 1U &&
                functional_neuron_catalog().back().id == 17U,
            "functional neuron catalog has unstable ids");

    const std::array<float, 2U> arithmetic{2.0F, 3.0F};
    MathFunctionNeuron add(0U);
    require(add.invoke(arithmetic).first_or() == 5.0F,
            "math capability did not add correctly");

    CapabilityCall routed_add{};
    routed_add.id = 7U;
    routed_add.variant = 0U;
    routed_add.slot_count = 2U;
    routed_add.slots[0U] = 2.0F;
    routed_add.slots[1U] = 3.0F;
    require(CapabilityRegistry::dispatch(routed_add).first_or() == 5.0F,
            "numeric capability router did not dispatch math correctly");

    BitwiseNeuron bit_and(0U);
    const std::array<float, 2U> bit_values{6.0F, 3.0F};
    require(bit_and.invoke(bit_values).first_or() == 2.0F &&
                bit_and.invoke(bit_values).first_integer_or() == 2U,
            "bitwise capability did not AND correctly");

    BinaryEncodingNeuron byte_to_bits(0U);
    const std::array<float, 1U> byte_value{5.0F};
    const auto encoded = byte_to_bits.invoke(byte_value);
    require(encoded.count == 8U && encoded.values[5U] == 1.0F &&
                encoded.values[7U] == 1.0F && encoded.values[0U] == 0.0F &&
                BinaryEncodingNeuron::bits_to_byte(
                    std::span<const float>(encoded.values.data(), encoded.count)) == 5U &&
                BinaryEncodingNeuron::bits_to_string(5U) == "00000101" &&
                BinaryEncodingNeuron::string_to_bits("00000101") == 5U &&
                BinaryEncodingNeuron::character_to_byte('A') == 65U &&
                BinaryEncodingNeuron::byte_to_character(65U) == 'A',
            "binary encoding capability did not preserve byte bits");

    CapabilityCall routed_bits{};
    routed_bits.id = 16U;
    routed_bits.variant = 0U;
    routed_bits.slot_count = 1U;
    routed_bits.slots[0U] = 5.0F;
    require(CapabilityRegistry::dispatch(routed_bits).count == 8U,
            "numeric capability router did not dispatch binary encoding");

    const auto [count, overflow] = CounterNeuron::saturating_add(
        std::numeric_limits<std::uint64_t>::max(), 1U);
    require(overflow && count == std::numeric_limits<std::uint64_t>::max(),
            "counter capability wrapped instead of saturating");
    const auto exact_counter = CounterNeuron(0U).invoke_integers(
        std::array<std::uint64_t, 2U>{std::numeric_limits<std::uint64_t>::max(), 1U});
    require(exact_counter.status == CapabilityStatus::overflow &&
                exact_counter.first_integer_or() == std::numeric_limits<std::uint64_t>::max(),
            "counter capability did not preserve its exact integer sideband");

    require(std::fabs(SpatialTransformNeuron::triangle_area(
                        {0.0F, 0.0F, 0.0F}, {1.0F, 0.0F, 0.0F}, {0.0F, 1.0F, 0.0F}) -
                    0.5F) < 1.0e-5F,
            "spatial capability calculated an invalid triangle area");
    const auto ray_distance = RaycastNeuron::intersect_sphere(
        {{0.0F, 0.0F, -3.0F}, {0.0F, 0.0F, 1.0F}}, {0.0F, 0.0F, 0.0F}, 1.0F);
    require(ray_distance && std::fabs(*ray_distance - 2.0F) < 1.0e-5F,
            "raycast capability missed a simple sphere");

    SignalAnalysisNeuron rms(1U);
    const std::array<float, 2U> samples{3.0F, 4.0F};
    require(std::fabs(rms.invoke(samples).first_or() - std::sqrt(12.5F)) < 1.0e-5F,
            "signal capability calculated an invalid RMS");

    StaticMemoryNeuron static_memory(0U);
    require(!static_memory.search("raycast").empty() &&
                static_memory.search("raycast", 0U).empty() &&
                static_memory.invoke({}, "not-present").status == CapabilityStatus::no_match,
            "static memory capability did not honor its exact result bounds");

    const std::array<float, 3U> unsorted{3.0F, 1.0F, 2.0F};
    require(AlgorithmLibrary::stable_sort(unsorted) == std::vector<float>({1.0F, 2.0F, 3.0F}) &&
                AlgorithmLibrary::binary_search(std::array<float, 3U>{1.0F, 2.0F, 3.0F}, 2.0F) == 1U,
            "offline algorithm library did not sort/search correctly");
    const std::array<bool, 9U> open_grid{};
    const auto path = AlgorithmLibrary::grid_path(3U, 3U, open_grid, {0U, 0U}, {2U, 2U});
    require(path.size() == 5U && path.front() == std::array<std::size_t, 2U>{0U, 0U} &&
                path.back() == std::array<std::size_t, 2U>{2U, 2U},
            "offline algorithm library did not find a bounded grid path");

    // CapabilityNeuron's scalar hook deliberately remains a cheap pass-through.
    require(std::fabs(static_memory.scalar_forward(0.75F) - 0.75F) < 1.0e-6F,
            "structured capability did work during a normal network pass");
}

void capability_library_stress() {
    using namespace agentari::neuron;

    std::uint32_t random_state = 0xA17E'BEEF;
    const auto next_random = [&random_state]() noexcept {
        random_state = random_state * 1664525U + 1013904223U;
        return random_state;
    };
    const auto next_value = [&next_random]() noexcept {
        const float unit = static_cast<float>(next_random() & 0xffffU) / 65535.0F;
        return unit * 2000.0F - 1000.0F;
    };
    const auto require_safe = [](const CapabilityResult& result) {
        require(result.count <= result.values.size(),
                "capability result exceeded its fixed slot count");
        require(result.integer_count <= result.integer_values.size(),
                "capability result exceeded its fixed integer slot count");
        for (std::size_t index = 0U; index < result.count; ++index) {
            require(std::isfinite(result.values[index]),
                    "capability result returned a non-finite value");
        }
    };

    // Exercise every compiled-in numeric ID and every operation variant with
    // randomized finite inputs. Invalid-input statuses are expected; crashes,
    // undefined conversions, non-finite values, and slot overruns are not.
    for (std::uint32_t iteration = 0U; iteration < 2000U; ++iteration) {
        for (const auto& descriptor : functional_neuron_catalog()) {
            CapabilityCall call{};
            call.id = descriptor.id;
            call.variant = static_cast<std::uint8_t>(iteration % 32U);
            call.slot_count = 16U;
            for (float& value : call.slots) value = next_value();
            if (call.id == 16U && call.variant == 1U) {
                call.slot_count = 8U;
                for (std::size_t index = 0U; index < call.slot_count; ++index) {
                    call.slots[index] = (next_random() & 1U) == 0U ? 0.0F : 1.0F;
                }
            }
            const CapabilityResult result = CapabilityRegistry::dispatch(call, "raycast memory");
            require_safe(result);
        }
    }

    // Direct boundary checks cover values that randomized finite inputs rarely
    // hit: infinities, NaNs, huge geometry, and unsigned counter overflow.
    const std::array<float, 2U> nonfinite{std::numeric_limits<float>::infinity(),
                                          std::numeric_limits<float>::quiet_NaN()};
    require_safe(MathFunctionNeuron(0U).invoke(nonfinite));
    require_safe(BitwiseNeuron(0U).invoke(nonfinite));
    require_safe(BinaryEncodingNeuron(0U).invoke(nonfinite));
    require_safe(ComparisonNeuron(0U).invoke(nonfinite));
    const auto huge_rotation = SpatialTransformNeuron::rotate_z(
        {std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(),
         std::numeric_limits<float>::max()}, 1.0F);
    require(std::isfinite(huge_rotation.x) && std::isfinite(huge_rotation.y) &&
                std::isfinite(huge_rotation.z),
            "geometry capability overflowed its bounded result contract");
    require_safe(CapabilityRegistry::dispatch(CapabilityCall{13U, 0U,
                                                               {std::numeric_limits<float>::max(), 1.0F}, 2U}));
    CapabilityCall exact_bits{};
    exact_bits.id = 15U;
    exact_bits.variant = 1U;
    exact_bits.integer_count = 2U;
    exact_bits.integer_slots[0U] = 0xf0000000U;
    exact_bits.integer_slots[1U] = 0x0f0f0f0fU;
    const auto exact_bits_result = CapabilityRegistry::dispatch(exact_bits);
    require(exact_bits_result.first_integer_or() == 0xff0f0f0fU,
            "bitwise capability router lost an exact integer result");
    require_safe(CapabilityRegistry::dispatch(CapabilityCall{14U, 0U, {}, 0U}, "timer"));
}

void scalable_cpu_matrix() {
    using namespace agentari::nn::kernel;
    F32CpuMatrix left(64U, 64U, 1.0F);
    F32CpuMatrix right(64U, 64U, 2.0F);
    const F32CpuMatrix result = left.matmul(right);
    require(std::fabs(result(0U, 0U) - 128.0F) < 1.0e-5F,
            "parallel CPU matrix result mismatch");
    require(std::fabs(result(63U, 63U) - 128.0F) < 1.0e-5F,
            "parallel CPU matrix tail result mismatch");
}

void transient_run_log() {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path path =
        std::filesystem::temp_directory_path() /
        ("agentari-run-log-test-" + std::to_string(stamp) + ".log");
    {
        std::ofstream stale(path);
        stale << "stale entry\n";
    }
    {
        agentari::diagnostics::RunLog log(path);
        require(log.healthy(), "transient run log did not open");
        log.info("fresh entry");
    }
    std::ifstream first(path);
    const std::string first_contents((std::istreambuf_iterator<char>(first)),
                                     std::istreambuf_iterator<char>());
    require(first_contents.find("stale entry") == std::string::npos,
            "run log retained the previous run");
    require(first_contents.find("fresh entry") != std::string::npos,
            "run log did not record the current run");

    {
        agentari::diagnostics::RunLog log(path);
        require(log.healthy(), "transient run log could not be reopened");
        log.info("second entry");
    }
    std::ifstream second(path);
    const std::string second_contents((std::istreambuf_iterator<char>(second)),
                                      std::istreambuf_iterator<char>());
    require(second_contents.find("fresh entry") == std::string::npos,
            "run log was not cleared on the next startup");
    require(second_contents.find("second entry") != std::string::npos,
            "reopened run log did not record the new run");
    std::error_code filesystem_error;
    std::filesystem::remove(path, filesystem_error);
    require(!filesystem_error, "run log test cleanup failed");
}

void lossless_rag_round_trip() {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path path = std::filesystem::temp_directory_path() /
        ("agentari-rag-test-" + std::to_string(stamp) + ".bin");
    {
        agentari::retrieval::LosslessRagStore store(path);
        require(store.healthy(), "new RAG store was unhealthy");
        require(store.append("enwiki.xml.bz2", 4096U,
                             "Saturn is a gas giant with a prominent ring system."),
                "RAG store rejected a valid exact chunk");
        require(store.append("enwiki.xml.bz2", 8192U,
                             "Ada Lovelace wrote notes about the Analytical Engine."),
                "RAG store rejected its second exact chunk");
    }
    {
        agentari::retrieval::LosslessRagStore store(path);
        const auto hits = store.query("Which planet has the ring system?", 2U);
        require(store.healthy() && store.chunk_count() == 2U && !hits.empty() &&
                    hits.front().source_offset == 4096U &&
                    hits.front().text.find("Saturn") != std::string::npos,
                "RAG store did not reload and retrieve exact source text");
    }
    std::error_code error;
    std::filesystem::remove(path, error);
    require(!error, "RAG test cleanup failed");
}

}  // namespace

int main() {
    try {
        bit_packing_round_trip();
        topology_and_parallel_execution();
        hybrid_memory_residency_is_bounded_and_deterministic();
        scalable_cpu_matrix();
        transient_run_log();
        lossless_rag_round_trip();
        configurable_neurons();
        storage_bounds_are_checked();
        symmetric_neuron_layer_order_is_bounded_and_complete();
        configurable_neuron_mix();
        immutable_functional_neurons();
        capability_library_contracts();
        capability_library_stress();
        std::cout << "agentari system tests passed\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& exception) {
        std::cerr << "agentari system tests failed: " << exception.what() << '\n';
        return EXIT_FAILURE;
    }
}
