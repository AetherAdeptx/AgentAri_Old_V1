#include "agentari/HierarchicalPrediction.hpp"
#include "agentari/Parallel.hpp"
#include "agentari/TeacherFeedback.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace {

void require(const bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void predictive_layers_learn() {
    using namespace agentari::text::hierarchical;

    HierarchicalTokenizer tokenizer(HierarchicalTokenizerConfig{
        .parts = SemanticPartLearnerConfig{
            .capacity = 64U,
            .minimum_part_length = 2U,
            .maximum_part_length = 8U,
            .minimum_distinct_words = 2U,
            .context_radius = 2U,
        },
        .vocabulary_capacity = 128U,
        .context = ContextTokenizerConfig{.recent_word_limit = 16U},
    });
    HierarchicalPredictionNetwork network(PredictionNetworkConfig{
        .total_neuron_count = 56000U,
        .tokenizer_neuron_count = 8000U,
        .neurons_per_layer = 2000U,
        .additional_layer_count = 24U,
        .min_neurons_per_layer = 16U,
        .maximum_transition_neurons = 4096U,
    });

    for (std::size_t repeat = 0U; repeat < 4U; ++repeat) {
        network.observe(tokenizer, "abcabc");
        network.observe(tokenizer, "the quick");
        network.observe(tokenizer, "the quick");
        network.observe(tokenizer, "a b c");
    }
    const HierarchicalTokenTrace online_trace = network.train_step(tokenizer, "abcabc");
    require(!online_trace.atomic_tokens.empty(),
            "online training step did not return its token trace");
    // Establish repeated, context-bearing word families before training the
    // part-transition layer.
    network.observe(tokenizer, "unhappy happyish");
    network.observe(tokenizer, "unkind darkness");
    const auto part_trace = tokenizer.observe("unhappy");
    network.observe(part_trace);

    const auto next_letter = network.predict_next_character(static_cast<AtomicId>('a'), 1U);
    require(!next_letter.empty() && next_letter.front().id == static_cast<std::uint32_t>('b'),
            "character predictor did not learn the next letter");
    const auto first_letters = network.predict_next_character(sequence_begin_id, 64U);
    bool learned_first_letter = false;
    for (const PredictionCandidate& candidate : first_letters) {
        learned_first_letter = learned_first_letter || candidate.id == static_cast<std::uint32_t>('t');
    }
    require(learned_first_letter, "character predictor did not learn a sequence start");

    const PartId un = tokenizer.parts().lookup("un");
    const PartId happy = tokenizer.parts().lookup("happy");
    require(un != 0U && happy != 0U, "test word parts were not learned");
    const auto next_part = network.predict_next_part(un, 8U);
    bool found_happy = false;
    for (const PredictionCandidate& candidate : next_part) {
        found_happy = found_happy || (!candidate.atomic_fallback && candidate.id == happy);
    }
    require(found_happy, "part predictor did not learn the next part");

    const WordId the = tokenizer.words().lookup("the");
    const WordId quick = tokenizer.words().lookup("quick");
    require(the != WordVocabulary::unknown_id && quick != WordVocabulary::unknown_id,
            "test words were not learned");
    const auto next_word = network.predict_next_word(the, 1U);
    require(!next_word.empty() && next_word.front().id == quick,
            "word predictor did not learn the next word");
    const auto first_words = network.predict_next_word(sequence_begin_id, 64U);
    bool learned_first_word = false;
    for (const PredictionCandidate& candidate : first_words) {
        learned_first_word = learned_first_word || candidate.id == the;
    }
    require(learned_first_word, "word predictor did not learn a sequence start");
    const auto word_end = network.predict_next_word(quick, 8U);
    bool learned_word_end = false;
    for (const PredictionCandidate& candidate : word_end) {
        learned_word_end = learned_word_end || candidate.sequence_end;
    }
    require(learned_word_end, "word predictor did not learn a sequence end");

    const WordId c = tokenizer.words().lookup("c");
    const WordId b = tokenizer.words().lookup("b");
    const auto left_context = network.predict_left_context(c, 1U);
    require(!left_context.empty() && left_context.front().id == b,
            "context predictor did not learn the word on the left");

    const PredictionNetworkState state = network.state();
    require(state.step > 0U, "prediction network did not advance its state");
    require(network.layer_count() == prediction_layer_count + 24U &&
                state.layers.size() == prediction_layer_count + 24U,
            "prediction network did not create the tokenizer plus 24 additional layers");
    std::size_t total_neurons = 0U;
    std::size_t tokenizer_neurons = 0U;
    std::size_t general_neurons = 0U;
    for (std::size_t layer_index = 0U; layer_index < state.layers.size(); ++layer_index) {
        const PredictionLayerState& layer = state.layers[layer_index];
        total_neurons += layer.neuron_count;
        if (layer_index < prediction_layer_count) {
            tokenizer_neurons += layer.neuron_count;
        } else {
            general_neurons += layer.neuron_count;
        }
        require(layer.neuron_count == 2000U,
                "default additional layers did not receive 2,000 neurons");
        require(layer.local_input_neurons + layer.network_reference_neurons ==
                    layer.neuron_count,
                "prediction routing did not partition the neuron bank");
        require(layer.network_reference_neurons > layer.local_input_neurons,
                "prediction routing did not reserve the 85 percent outer bank");
        require(layer.cross_layer_input_neurons > 0U,
                "prediction routing did not activate cross-layer inputs");
    }
    require(total_neurons == state.total_neuron_count && total_neurons == 56000U,
            "layer allocations did not consume the global neuron budget");
    require(tokenizer_neurons == state.tokenizer_neuron_count && tokenizer_neurons == 8000U &&
                general_neurons == state.layer_neuron_count && general_neurons == 48000U,
            "tokenizer and general neuron pools were not allocated separately");

    const SpatialNeuronMap& spatial = network.spatial_map();
    require(spatial.size() == total_neurons, "spatial map missed allocated neurons");
    require(spatial.layers().size() == prediction_layer_count + 24U,
            "spatial map did not create one region per layer");
    for (const SpatialLayerRegion& region : spatial.layers()) {
        require(region.neuron_count == 2000U && region.width > 0U && region.height > 0U &&
                    region.depth > 0U && region.width <= spatial_grid_width &&
                    region.height <= spatial_grid_width && region.depth <= spatial_grid_width,
                "spatial layer region has invalid geometry");
        require(region.anchor.x < spatial_grid_width && region.anchor.y < spatial_grid_width &&
                    region.anchor.z < spatial_grid_width,
                "spatial layer anchor escaped the grid");
        require(region.position.coordinate() == region.anchor && region.position.color() == 0U,
                "packed layer position does not match its 3D anchor");
    }
    require(spatial.occupied_cell_count() == spatial.size(),
            "spatial map allowed overlapping neurons");
    std::vector<std::uint64_t> positions;
    positions.reserve(spatial.size());
    std::vector<std::size_t> mapped_layer_counts(spatial.layer_count(), 0U);
    for (std::size_t neuron_index = 0U; neuron_index < spatial.neurons().size();
         ++neuron_index) {
        const SpatialNeuron& neuron = spatial.neurons()[neuron_index];
        require(neuron.id == neuron_index && neuron.layer_id < spatial.layer_count() &&
                    neuron.layer_local_index < spatial.layers()[neuron.layer_id].neuron_count,
                "spatial neuron was assigned to the wrong layer or local slot");
        require(neuron.coordinate.x < spatial_grid_width &&
                    neuron.coordinate.y < spatial_grid_width &&
                    neuron.coordinate.z < spatial_grid_width,
                "spatial neuron escaped the 128 cubed grid");
        require(neuron.position.coordinate() == neuron.coordinate && neuron.position.color() == 0U,
                "packed neuron position does not match its 3D coordinate");
        positions.push_back(neuron.position.value);
        ++mapped_layer_counts[neuron.layer_id];
        require(spatial.find(neuron.id) != nullptr,
                "spatial map ID lookup failed");
        require(spatial.find(neuron.coordinate) != nullptr,
                "spatial map coordinate lookup failed");
    }
    for (const std::size_t count : mapped_layer_counts) {
        require(count == 2000U, "spatial map did not retain every neuron in its layer");
    }
    std::sort(positions.begin(), positions.end());
    require(std::adjacent_find(positions.begin(), positions.end()) == positions.end(),
            "spatial map emitted duplicate packed coordinates");

    const SpatialNeuron& first_neuron = spatial.neurons().front();
    const SpatialSearchQuery exact_query{
        .center = first_neuron.coordinate,
        .radius = 0U,
        .layer_id = first_neuron.layer_id,
        .max_results = 8U,
    };
    const std::vector<SpatialNeuron> exact_matches = spatial.smart_search(exact_query);
    require(!exact_matches.empty() && exact_matches.front().coordinate == first_neuron.coordinate,
            "smart spatial search missed the exact coordinate");

    std::size_t lazy_matches = 0U;
    const std::size_t visited = spatial.lazy_search(
        SpatialSearchQuery{
            .center = first_neuron.coordinate,
            .radius = 4U,
            .layer_id = first_neuron.layer_id,
            .max_results = 3U,
        },
        [&lazy_matches](const SpatialNeuron&) {
            ++lazy_matches;
            return true;
        });
    require(visited == lazy_matches && visited <= 3U,
            "lazy spatial search did not honor its result bound");

    HierarchicalPredictionNetwork scaled_network(PredictionNetworkConfig{
        .total_neuron_count = 10000U,
        .tokenizer_neuron_count = 10000U,
        .neurons_per_layer = 1U,
        .additional_layer_count = 0U,
        .min_neurons_per_layer = 16U,
        .maximum_transition_neurons = 4096U,
    });
    std::size_t scaled_total = 0U;
    const PredictionNetworkState scaled_state = scaled_network.state();
    for (const PredictionLayerState& layer : scaled_state.layers) {
        scaled_total += layer.neuron_count;
        require(layer.neuron_count >= 16U,
                "global minimum was not preserved during rescaling");
    }
    require(scaled_total == 10000U && scaled_network.layer_count() == prediction_layer_count,
            "global budget did not rescale correctly when extra layers were removed");
}

void separate_tokenizer_pool() {
    using namespace agentari::text::hierarchical;

    PredictionNetworkConfig config;
    config.total_neuron_count = 100U;
    config.tokenizer_neuron_count = 40U;
    config.neurons_per_layer = 1U;
    config.additional_layer_count = 2U;
    config.min_neurons_per_layer = 1U;

    HierarchicalPredictionNetwork network(config);
    const PredictionNetworkState state = network.state();
    require(state.total_neuron_count == 100U && state.tokenizer_neuron_count == 40U &&
                state.layer_neuron_count == 60U,
            "separate tokenizer pool did not preserve both configured budgets");
    require(state.layers.size() == 6U && state.layers[0U].neuron_count == 10U &&
                state.layers[1U].neuron_count == 10U && state.layers[2U].neuron_count == 10U &&
                state.layers[3U].neuron_count == 10U && state.layers[4U].neuron_count == 30U &&
                state.layers[5U].neuron_count == 30U,
            "tokenizer and general layers did not receive their independent pool sizes");
    require(network.spatial_map().size() == 100U &&
                network.spatial_map().occupied_cell_count() == 100U,
            "separate neuron pools were not fully placed in the spatial map");
}

void character_neurons_learn_persistent_state() {
    using namespace agentari::text::hierarchical;

    HierarchicalTokenizer tokenizer;
    PredictionNetworkConfig config;
    config.total_neuron_count = 64U;
    config.tokenizer_neuron_count = 64U;
    config.neurons_per_layer = 1U;
    config.additional_layer_count = 0U;
    config.min_neurons_per_layer = 1U;
    HierarchicalPredictionNetwork network(config);

    std::vector<TokenizerNeuronSnapshot> before;
    for (const SpatialNeuron& spatial_neuron : network.spatial_map().neurons()) {
        if (spatial_neuron.layer_id !=
            static_cast<std::uint32_t>(PredictionLayer::character)) {
            continue;
        }
        const auto snapshot = network.inspect_tokenizer_neuron(spatial_neuron.id);
        require(snapshot.has_value(), "character neuron was not inspectable before learning");
        before.push_back(*snapshot);
    }
    require(!before.empty(), "network did not allocate character tokenizer neurons");

    (void)network.train_step(tokenizer, "ab");

    std::size_t updated_neurons = 0U;
    bool internal_state_changed = false;
    for (const TokenizerNeuronSnapshot& initial : before) {
        const auto current = network.inspect_tokenizer_neuron(initial.id);
        require(current.has_value(), "character neuron disappeared after learning");
        require(std::isfinite(current->scalar_output) &&
                    std::isfinite(current->scalar_state),
                "character neuron produced a non-finite scalar state");
        if (current->scalar_updates > initial.scalar_updates) {
            ++updated_neurons;
            internal_state_changed =
                internal_state_changed ||
                std::fabs(current->scalar_output - initial.scalar_output) > 1.0e-7F ||
                std::fabs(current->scalar_state - initial.scalar_state) > 1.0e-7F;
        }
    }
    require(updated_neurons > 0U,
            "character learning did not route any transition into a tokenizer neuron");
    require(internal_state_changed,
            "character learning changed counters but not neuron runtime state");
}

void tokenizer_neurons_learn_all_layers_and_generate() {
    using namespace agentari::text::hierarchical;

    HierarchicalTokenizer tokenizer(HierarchicalTokenizerConfig{
        .parts = SemanticPartLearnerConfig{
            .capacity = 64U,
            .minimum_part_length = 2U,
            .maximum_part_length = 8U,
            .minimum_distinct_words = 2U,
        },
        .vocabulary_capacity = 128U,
        .context = ContextTokenizerConfig{.recent_word_limit = 16U},
    });
    PredictionNetworkConfig config;
    config.total_neuron_count = 128U;
    config.tokenizer_neuron_count = 128U;
    config.neurons_per_layer = 1U;
    config.additional_layer_count = 0U;
    config.min_neurons_per_layer = 1U;
    config.maximum_transition_neurons = 512U;
    HierarchicalPredictionNetwork network(config);

    std::array<std::vector<TokenizerNeuronSnapshot>, prediction_layer_count> before;
    for (const SpatialNeuron& spatial_neuron : network.spatial_map().neurons()) {
        if (spatial_neuron.layer_id >= prediction_layer_count) {
            continue;
        }
        const auto snapshot = network.inspect_tokenizer_neuron(spatial_neuron.id);
        require(snapshot.has_value(), "tokenizer neuron was not inspectable before learning");
        before[spatial_neuron.layer_id].push_back(*snapshot);
    }
    for (const auto& layer : before) {
        require(!layer.empty(), "one tokenizer layer received no concrete neurons");
    }

    constexpr std::string_view training_text = "unhappy unkind";
    for (std::size_t repeat = 0U; repeat < 4U; ++repeat) {
        (void)network.train_step(tokenizer, training_text);
    }

    for (std::size_t layer_index = 0U; layer_index < prediction_layer_count; ++layer_index) {
        std::size_t updated = 0U;
        for (const TokenizerNeuronSnapshot& initial : before[layer_index]) {
            const auto current = network.inspect_tokenizer_neuron(initial.id);
            require(current.has_value(), "tokenizer neuron disappeared after learning");
            require(std::isfinite(current->scalar_output) &&
                        std::isfinite(current->scalar_state),
                    "tokenizer neuron produced non-finite runtime state");
            updated += current->scalar_updates > initial.scalar_updates ? 1U : 0U;
        }
        require(updated > 0U,
                "one tokenizer layer did not route a transition into a real neuron");
    }

    // Use an unambiguous one-path fixture for the decoder. The larger
    // two-word fixture above intentionally contains branching n-transitions,
    // so a one-character Markov decoder is expected to choose its deterministic
    // tie-break rather than reconstruct the entire source line.
    HierarchicalTokenizer generation_tokenizer;
    HierarchicalPredictionNetwork generation_network(config);
    constexpr std::string_view generation_text = "abc";
    (void)generation_network.train_step(generation_tokenizer, generation_text);
    const HierarchicalGenerationResult generated =
        generation_network.generate_characters(sequence_begin_id, generation_text.size() + 4U);
    require(generated.text == generation_text && generated.stopped_on_sequence_end,
            "deterministic character generation did not follow the learned sequence: got=\"" +
                generated.text + "\" steps=" + std::to_string(generated.steps) +
                " stopped=" + (generated.stopped_on_sequence_end ? "true" : "false"));
    require(generated.steps == generation_text.size() + 1U,
            "character generation did not count the terminal step");
}

std::array<std::uint64_t, agentari::text::hierarchical::prediction_layer_count>
tokenizer_update_totals(
    const agentari::text::hierarchical::HierarchicalPredictionNetwork& network) {
    using namespace agentari::text::hierarchical;
    constexpr std::size_t layer_count = agentari::text::hierarchical::prediction_layer_count;
    std::array<std::uint64_t, layer_count> totals{};
    for (const SpatialNeuron& spatial_neuron : network.spatial_map().neurons()) {
        if (spatial_neuron.layer_id >= layer_count) {
            continue;
        }
        const auto snapshot = network.inspect_tokenizer_neuron(spatial_neuron.id);
        require(snapshot.has_value(), "tokenizer update total encountered an invalid neuron");
        const std::uint64_t current = totals[spatial_neuron.layer_id];
        const std::uint64_t available = std::numeric_limits<std::uint64_t>::max() - current;
        totals[spatial_neuron.layer_id] = current +
                                           std::min(snapshot->scalar_updates, available);
    }
    return totals;
}

void phase1_replay_and_boundary_contract() {
    using namespace agentari::text::hierarchical;

    PredictionNetworkConfig config;
    config.total_neuron_count = 64U;
    config.tokenizer_neuron_count = 64U;
    config.neurons_per_layer = 1U;
    config.additional_layer_count = 0U;
    config.min_neurons_per_layer = 1U;
    config.maximum_transition_neurons = 512U;

    HierarchicalTokenizer left_tokenizer;
    HierarchicalTokenizer replay_tokenizer;
    HierarchicalPredictionNetwork left_network(config);
    HierarchicalPredictionNetwork replay_network(config);
    const std::array<std::string_view, 4U> records{
        "abc", "alpha beta", "x! y?", "abc"};
    for (const std::string_view record : records) {
        const HierarchicalTokenTrace left_trace =
            left_network.train_step(left_tokenizer, record);
        const HierarchicalTokenTrace replay_trace =
            replay_network.train_step(replay_tokenizer, record);
        require(left_trace.source == replay_trace.source &&
                    left_trace.atomic_tokens.size() == replay_trace.atomic_tokens.size() &&
                    left_trace.words.size() == replay_trace.words.size(),
                "identical replay records produced different token traces");
    }

    const PredictionNetworkState left_state = left_network.state();
    const PredictionNetworkState replay_state = replay_network.state();
    require(left_state.step == replay_state.step &&
                left_state.layers.size() == replay_state.layers.size(),
            "identical replay records produced different network steps");
    for (std::size_t layer = 0U; layer < left_state.layers.size(); ++layer) {
        require(left_state.layers[layer].observations == replay_state.layers[layer].observations &&
                    left_state.layers[layer].transition_neurons ==
                        replay_state.layers[layer].transition_neurons,
                "identical replay records changed lossless layer evidence");
    }
    require(tokenizer_update_totals(left_network) == tokenizer_update_totals(replay_network),
            "identical replay records changed tokenizer neuron update totals");
    for (std::size_t index = 0U; index < left_network.spatial_map().neurons().size(); ++index) {
        const SpatialNeuronId id = left_network.spatial_map().neurons()[index].id;
        const auto left = left_network.inspect_tokenizer_neuron(id);
        const auto replay = replay_network.inspect_tokenizer_neuron(id);
        require(left.has_value() && replay.has_value() &&
                    left->scalar_updates == replay->scalar_updates &&
                    std::fabs(left->scalar_output - replay->scalar_output) < 1.0e-6F &&
                    std::fabs(left->scalar_state - replay->scalar_state) < 1.0e-6F,
                "identical replay records changed tokenizer neuron state");
    }

    std::string binary_record;
    binary_record.push_back('\0');
    binary_record.push_back(static_cast<char>(0xFFU));
    binary_record += "!? 42";
    const HierarchicalTokenTrace binary_trace =
        left_network.train_step(left_tokenizer, binary_record);
    require(binary_trace.source == binary_record &&
                binary_trace.atomic_tokens.size() == binary_record.size(),
            "binary and punctuation input was not retained losslessly");
    require(left_tokenizer.atomic().decode(
                std::span<const AtomicToken>(binary_trace.atomic_tokens.data(),
                                              binary_trace.atomic_tokens.size())) == binary_record,
            "atomic tokenizer failed to round-trip binary input");
    require(left_network.predict_next_character('a', 0U).empty(),
            "zero-width character prediction did not return empty");
    const HierarchicalGenerationResult empty_generation =
        left_network.generate_characters(sequence_begin_id, 0U);
    require(empty_generation.text.empty() && empty_generation.steps == 0U &&
                !empty_generation.stopped_on_sequence_end,
            "zero-length character generation changed state");
}

void batched_learning_preserves_transition_evidence() {
    using namespace agentari::text::hierarchical;

    HierarchicalTokenizer tokenizer;
    std::array<HierarchicalTokenTrace, 3U> traces{
        tokenizer.observe("alpha beta"),
        tokenizer.observe("alpha gamma"),
        tokenizer.observe("alpha beta"),
    };
    PredictionNetworkConfig config;
    config.total_neuron_count = 64U;
    config.tokenizer_neuron_count = 64U;
    config.neurons_per_layer = 1U;
    config.additional_layer_count = 0U;
    config.min_neurons_per_layer = 1U;
    config.maximum_transition_neurons = 512U;
    HierarchicalPredictionNetwork batch_network(config);
    HierarchicalPredictionNetwork sequential_network(config);
    batch_network.observe_batch(std::span<const HierarchicalTokenTrace>(traces));
    for (const HierarchicalTokenTrace& trace : traces) {
        sequential_network.observe(trace);
    }

    const WordId alpha = tokenizer.words().lookup("alpha");
    const WordId beta = tokenizer.words().lookup("beta");
    const WordId gamma = tokenizer.words().lookup("gamma");
    const std::array<std::tuple<PredictionLayer, std::uint32_t, std::uint32_t>, 5U>
        transitions{
            std::tuple{PredictionLayer::word, sequence_begin_id, alpha},
            std::tuple{PredictionLayer::word, alpha, beta},
            std::tuple{PredictionLayer::word, alpha, gamma},
            std::tuple{PredictionLayer::context, beta, alpha},
            std::tuple{PredictionLayer::context, gamma, alpha},
        };
    for (const auto& [layer, source, target] : transitions) {
        const auto batch = batch_network.inspect_association(layer, source, target);
        const auto sequential = sequential_network.inspect_association(layer, source, target);
        require(batch.has_value() && sequential.has_value() &&
                    batch->count == sequential->count,
                "batched and sequential learning disagree on transition counts");
    }
    require(tokenizer_update_totals(batch_network) ==
                tokenizer_update_totals(sequential_network),
            "batched and sequential learning disagree on tokenizer update totals");
}

void context_conditioned_generation_contract() {
    using namespace agentari::text::hierarchical;

    HierarchicalTokenizer tokenizer(HierarchicalTokenizerConfig{
        .parts = SemanticPartLearnerConfig{
            .capacity = 32U,
            .minimum_part_length = 2U,
            .maximum_part_length = 8U,
            .minimum_distinct_words = 2U,
        },
        .vocabulary_capacity = 64U,
        .context = ContextTokenizerConfig{.recent_word_limit = 8U},
    });
    PredictionNetworkConfig config;
    config.total_neuron_count = 64U;
    config.tokenizer_neuron_count = 64U;
    config.neurons_per_layer = 1U;
    config.additional_layer_count = 0U;
    config.min_neurons_per_layer = 1U;
    config.maximum_transition_neurons = 512U;
    config.context_history_limit = 8U;
    config.context_decay = 0.5F;
    HierarchicalPredictionNetwork network(config);
    for (std::size_t repeat = 0U; repeat < 3U; ++repeat) {
        (void)network.train_step(tokenizer, "alpha beta");
    }

    const WordId alpha = tokenizer.words().lookup("alpha");
    const WordId beta = tokenizer.words().lookup("beta");
    require(alpha != WordVocabulary::unknown_id && beta != WordVocabulary::unknown_id,
            "context generation fixture did not learn its words");
    const std::array<WordId, 2U> context_with_unknown{alpha, 999999U};
    const auto context_predictions = network.predict_next_word_context(
        std::span<const WordId>(context_with_unknown), 4U);
    require(!context_predictions.empty() && context_predictions.front().id == beta,
            "context predictor did not fall back to an older usable word");

    const auto generated = network.generate_words(tokenizer, "alpha", 2U, 1U);
    require(generated.word_ids.size() == 1U && generated.word_ids.front() == beta &&
                generated.text == "beta" && generated.steps == 2U &&
                generated.stopped_on_sequence_end,
            "context-conditioned word generation did not stop at the learned end token");
}

void scalar_prediction_benchmark() {
    using namespace agentari::text::hierarchical;

    HierarchicalTokenizer tokenizer;
    PredictionNetworkConfig config;
    config.total_neuron_count = 64U;
    config.tokenizer_neuron_count = 64U;
    config.neurons_per_layer = 1U;
    config.additional_layer_count = 0U;
    config.min_neurons_per_layer = 1U;
    config.maximum_transition_neurons = 512U;
    HierarchicalPredictionNetwork network(config);
    (void)network.train_step(tokenizer, "benchmark");

    constexpr std::size_t iterations = 512U;
    std::size_t candidate_count = 0U;
    const auto started = std::chrono::steady_clock::now();
    for (std::size_t iteration = 0U; iteration < iterations; ++iteration) {
        candidate_count += network.predict_next_character('e', 8U).size();
    }
    const auto elapsed = std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - started);
    require(candidate_count > 0U, "scalar prediction benchmark had no learned candidates");
    std::cout << "phase1 scalar prediction benchmark: iterations=" << iterations
              << " total_us=" << elapsed.count()
              << " per_prediction_us=" << elapsed.count() / static_cast<double>(iterations)
              << '\n';
}

void typed_allocation_order_and_determinism() {
    using namespace agentari::text::hierarchical;
    using agentari::neuron::NeuronType;

    agentari::neuron::NeuronMixConfig mix;
    mix.add_fixed(NeuronType::basic, 3U, 2U);
    mix.add_fixed(NeuronType::modern_gated, 4U);
    mix.add_percentage(NeuronType::compact_modern, 50.0F);
    mix.add_percentage(NeuronType::binary_inference, 50.0F);

    PredictionNetworkConfig config;
    config.total_neuron_count = 100U;
    config.tokenizer_neuron_count = 100U;
    config.neurons_per_layer = 1U;
    config.additional_layer_count = 0U;
    config.min_neurons_per_layer = 1U;
    config.neuron_mix = mix;

    HierarchicalPredictionNetwork first(config);
    const auto& allocation = first.neuron_mix_allocation();
    require(allocation.assigned_neurons == 100U && allocation.unassigned_neurons == 0U &&
                allocation.placements.size() == 100U,
            "typed neuron allocation did not consume the configured budget");
    require(first.instantiated_neuron_count() == 100U && first.neurons().size() == 100U,
            "typed allocation did not construct one polymorphic neuron per typed cell");
    for (const auto& neuron : first.neurons()) {
        require(neuron != nullptr,
                "complete typed allocation left a missing polymorphic neuron");
    }
    require(allocation.entries[0U].neuron_count == 3U &&
                allocation.entries[1U].neuron_count == 4U &&
                allocation.entries[2U].neuron_count == 47U &&
                allocation.entries[3U].neuron_count == 46U,
            "fixed and percentage allocation order was not deterministic");
    require(first.spatial_map().neurons().size() >= 3U &&
                first.spatial_map().neurons()[0U].type_number == 1U &&
                first.spatial_map().neurons()[1U].type_number == 1U &&
                first.spatial_map().neurons()[2U].type_number == 1U,
            "fixed typed neurons were not physically inserted first");

    std::unordered_map<std::uint32_t, std::size_t> type_counts;
    for (const SpatialNeuron& neuron : first.spatial_map().neurons()) {
        ++type_counts[neuron.type_number];
        require(neuron.type_number != 0U,
                "complete typed allocation left an unassigned spatial neuron");
        if (neuron.type_number == 1U) {
            require(neuron.layer_id == 2U,
                    "layer-biased fixed neurons were assigned to the wrong layer");
        }
    }
    require(type_counts[1U] == 3U && type_counts[2U] == 4U &&
                type_counts[3U] == 47U && type_counts[4U] == 46U,
            "spatial map lost typed neuron assignments");

    const SpatialDistributionMetrics metrics = first.spatial_map().distribution_metrics();
    require(metrics.ideal_isometric_spacing > 0.0 &&
                metrics.average_nearest_neighbor_distance > 0.0,
            "spatial distribution metrics were not calculated");

    HierarchicalPredictionNetwork second(config);
    require(first.spatial_map().neurons().size() == second.spatial_map().neurons().size(),
            "deterministic spatial maps changed size");
    for (std::size_t index = 0U; index < first.spatial_map().neurons().size(); ++index) {
        const auto& left = first.spatial_map().neurons()[index];
        const auto& right = second.spatial_map().neurons()[index];
        require(left.coordinate == right.coordinate &&
                    left.type_number == right.type_number &&
                    left.layer_id == right.layer_id,
                "identical network configurations produced different spatial maps");
    }
}

void batched_observation_contract() {
    using namespace agentari::text::hierarchical;

    HierarchicalTokenizer tokenizer(HierarchicalTokenizerConfig{
        .parts = SemanticPartLearnerConfig{
            .capacity = 32U,
            .minimum_part_length = 2U,
            .maximum_part_length = 8U,
            .minimum_distinct_words = 2U,
        },
        .vocabulary_capacity = 64U,
    });
    HierarchicalPredictionNetwork network(PredictionNetworkConfig{
        .total_neuron_count = 4000U,
        .tokenizer_neuron_count = 4000U,
        .neurons_per_layer = 1000U,
        .additional_layer_count = 0U,
        .min_neurons_per_layer = 16U,
        .maximum_transition_neurons = 512U,
    });

    std::array<HierarchicalTokenTrace, 2U> traces{
        tokenizer.observe("alpha beta"),
        tokenizer.observe("alpha gamma"),
    };
    network.observe_batch(std::span<const HierarchicalTokenTrace>(traces));

    const WordId alpha = tokenizer.words().lookup("alpha");
    const WordId beta = tokenizer.words().lookup("beta");
    const WordId gamma = tokenizer.words().lookup("gamma");
    const auto predictions = network.predict_next_word(alpha, 4U);
    bool found_beta = false;
    bool found_gamma = false;
    for (const PredictionCandidate& candidate : predictions) {
        found_beta = found_beta || candidate.id == beta;
        found_gamma = found_gamma || candidate.id == gamma;
    }
    require(found_beta && found_gamma, "batched observation lost a word transition");
    require(network.state().step == 1U, "batched observation performed multiple route passes");
}

void worker_local_delta_contract() {
    using namespace agentari::text::hierarchical;

    HierarchicalTokenizer tokenizer(HierarchicalTokenizerConfig{
        .parts = SemanticPartLearnerConfig{
            .capacity = 32U,
            .minimum_part_length = 2U,
            .maximum_part_length = 8U,
            .minimum_distinct_words = 2U,
        },
        .vocabulary_capacity = 64U,
    });
    HierarchicalPredictionNetwork network(PredictionNetworkConfig{
        .total_neuron_count = 4000U,
        .tokenizer_neuron_count = 4000U,
        .neurons_per_layer = 1000U,
        .additional_layer_count = 0U,
        .min_neurons_per_layer = 16U,
        .maximum_transition_neurons = 512U,
    });

    agentari::parallel::set_default_worker_count(2U);
    std::vector<HierarchicalTokenTrace> traces;
    traces.reserve(64U);
    for (std::size_t index = 0U; index < 64U; ++index) {
        traces.push_back(tokenizer.observe("alpha beta"));
    }
    require(traces.front().words.size() == 2U && traces.front().words[0U].word == 1U &&
                traces.front().words[1U].word == 2U,
            "delta test did not retain the expected two known words");
    PredictionLearningDelta direct_delta;
    network.collect_learning_delta(traces.front(), direct_delta);
    std::size_t direct_word_transitions = 0U;
    for (const PredictionTransitionDelta& transition : direct_delta.transitions) {
        direct_word_transitions += transition.layer == PredictionLayer::word &&
                                           transition.source == 1U &&
                                           transition.target == 2U
                                       ? 1U
                                       : 0U;
    }
    require(direct_word_transitions == 1U,
            "delta collector did not retain the expected word transition");
    network.observe_batch(std::span<const HierarchicalTokenTrace>(traces));
    agentari::parallel::set_default_worker_count(0U);

    const WordId alpha = tokenizer.words().lookup("alpha");
    const WordId beta = tokenizer.words().lookup("beta");
    const auto association = network.inspect_association(PredictionLayer::word, alpha, beta);
    require(association.has_value() && association->count == 64U,
            "worker-local learning deltas were not merged exactly once: count=" +
                std::to_string(association.has_value() ? association->count : 0U) +
                " alpha=" + std::to_string(alpha) + " beta=" + std::to_string(beta));
    require(association->weight > 0.99F && association->activation > 0.99F,
            "coalesced transition update did not preserve bounded learning");

    HierarchicalPredictionNetwork sequential_network(PredictionNetworkConfig{
        .total_neuron_count = 4000U,
        .tokenizer_neuron_count = 4000U,
        .neurons_per_layer = 1000U,
        .additional_layer_count = 0U,
        .min_neurons_per_layer = 16U,
        .maximum_transition_neurons = 512U,
    });
    for (const HierarchicalTokenTrace& trace : traces) {
        sequential_network.observe(trace);
    }
    const auto sequential_association =
        sequential_network.inspect_association(PredictionLayer::word, alpha, beta);
    require(sequential_association.has_value() &&
                std::fabs(sequential_association->weight - association->weight) < 1.0e-5F &&
                std::fabs(sequential_association->activation - association->activation) <
                    1.0e-5F,
            "coalesced learning diverged from ordered online recurrence");
    require(network.state().step == 1U,
            "worker-local learning delta batch performed multiple route passes");
}

void teacher_feedback_contract() {
    using namespace agentari::text::hierarchical;

    HierarchicalTokenizer tokenizer(HierarchicalTokenizerConfig{
        .parts = SemanticPartLearnerConfig{
            .capacity = 64U,
            .minimum_part_length = 2U,
            .maximum_part_length = 8U,
            .minimum_distinct_words = 2U,
        },
        .vocabulary_capacity = 128U,
    });
    HierarchicalPredictionNetwork network(PredictionNetworkConfig{
        .total_neuron_count = 4000U,
        .tokenizer_neuron_count = 4000U,
        .neurons_per_layer = 1000U,
        .additional_layer_count = 0U,
        .min_neurons_per_layer = 16U,
        .maximum_transition_neurons = 512U,
    });
    TeacherFeedbackTrainer trainer(tokenizer, network);

    (void)trainer.observe("unhappy unkind");
    const PartId un = tokenizer.parts().lookup("un");
    require(un != 0U, "teacher test did not learn the shared word part");
    const HierarchicalTokenTrace input_trace = trainer.observe("unhappy unkind");
    const TeacherFeedback positive{
        .segmentation_quality = 1.0F,
        .semantic_quality = 1.0F,
        .grammar_quality = 1.0F,
        .context_relevance = 1.0F,
        .confidence = 1.0F,
        .corrected_text = "unhappy unkind",
    };
    const TeacherFeedbackApplication application =
        trainer.apply(input_trace, "unhappy unkind", positive);
    require(application.applied && application.learned_candidate &&
                application.learned_correction &&
                application.candidate_tokens > 0U,
            "teacher feedback was not applied or trusted correction was not learned");
    const LearnedPart* supported = tokenizer.parts().part(un);
    require(supported != nullptr && supported->teacher_support > 0.5F,
            "positive teacher feedback did not support the learned part");

    TeacherFeedback negative = positive;
    negative.segmentation_quality = 0.0F;
    negative.semantic_quality = 0.0F;
    negative.grammar_quality = 0.0F;
    negative.context_relevance = 0.0F;
    negative.confidence = 1.0F;
    negative.corrected_text.clear();
    (void)trainer.apply(input_trace, "unhappy unkind", negative);
    supported = tokenizer.parts().part(un);
    require(supported != nullptr && supported->teacher_support < 0.76F,
            "negative teacher feedback did not remain bounded and visible");
    require(trainer.state().presented == 2U && trainer.state().applied == 2U &&
                trainer.state().learned_candidates == 1U &&
                trainer.state().learned_corrections == 1U,
            "teacher feedback accounting is inconsistent");
}

void spatial_allocator_rejects_impossible_populations() {
    using namespace agentari::text::hierarchical;
    SpatialNeuronMap spatial;

    const std::vector<std::size_t> empty_layers{0U, 0U};
    spatial.allocate(empty_layers);
    require(spatial.size() == 0U && spatial.occupied_cell_count() == 0U,
            "empty spatial layers did not produce an empty map");

    bool rejected_overfull_grid = false;
    try {
        const std::vector<std::size_t> overfull_layers{spatial_grid_cell_count + 1U};
        spatial.allocate(overfull_layers);
    } catch (const std::length_error&) {
        rejected_overfull_grid = true;
    }
    require(rejected_overfull_grid, "spatial allocator accepted more neurons than grid cells");

    require(spatial.find(SpatialCoordinate{spatial_grid_width, 0U, 0U}) == nullptr,
            "spatial lookup indexed outside the grid");
}

void immutable_capability_budget_and_isometric_scatter() {
    using namespace agentari::text::hierarchical;

    PredictionNetworkConfig config;
    config.total_neuron_count = 20000U;
    config.tokenizer_neuron_count = 4000U;
    config.neurons_per_layer = 2000U;
    config.additional_layer_count = 24U;
    config.min_neurons_per_layer = 1U;
    config.neuron_mix = agentari::neuron::default_neuron_mix();

    HierarchicalPredictionNetwork first(config);
    const auto& allocation = first.neuron_mix_allocation();
    std::size_t configured_specialists = 0U;
    for (std::size_t index = 0U; index < allocation.entry_count; ++index) {
        if (allocation.entries[index].isometric_scatter) {
            configured_specialists += allocation.entries[index].neuron_count;
        }
    }
    require(configured_specialists == 50U,
            "immutable capabilities did not use exactly 0.25 percent of the total budget");

    std::size_t placed_specialists = 0U;
    std::vector<bool> specialist_layers(first.spatial_map().layer_count(), false);
    for (const SpatialNeuron& neuron : first.spatial_map().neurons()) {
        if (!neuron.isometric_scatter) {
            continue;
        }
        ++placed_specialists;
        specialist_layers[neuron.layer_id] = true;
    }
    const auto occupied_specialist_layers =
        std::count(specialist_layers.begin(), specialist_layers.end(), true);
    require(placed_specialists == configured_specialists && occupied_specialist_layers >= 20,
            "immutable capability cells were not broadly scattered through the 3D layer map: " +
                std::to_string(placed_specialists) + " cells across " +
                std::to_string(occupied_specialist_layers) + " layers");

    HierarchicalPredictionNetwork second(config);
    for (std::size_t index = 0U; index < first.spatial_map().neurons().size(); ++index) {
        const SpatialNeuron& left = first.spatial_map().neurons()[index];
        const SpatialNeuron& right = second.spatial_map().neurons()[index];
        require(left.isometric_scatter == right.isometric_scatter &&
                    left.coordinate == right.coordinate,
                "isometric specialist placement was not deterministic");
    }
}

}  // namespace

int main() {
    try {
        predictive_layers_learn();
        separate_tokenizer_pool();
        character_neurons_learn_persistent_state();
        tokenizer_neurons_learn_all_layers_and_generate();
        phase1_replay_and_boundary_contract();
        batched_learning_preserves_transition_evidence();
        context_conditioned_generation_contract();
        scalar_prediction_benchmark();
        typed_allocation_order_and_determinism();
        batched_observation_contract();
        worker_local_delta_contract();
        teacher_feedback_contract();
        spatial_allocator_rejects_impossible_populations();
        immutable_capability_budget_and_isometric_scatter();
        std::cout << "hierarchical prediction tests passed\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& exception) {
        std::cerr << "hierarchical prediction tests failed: " << exception.what() << '\n';
        return EXIT_FAILURE;
    }
}
