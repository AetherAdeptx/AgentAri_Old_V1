# Future adaptive-network ideas

This note records research directions proposed for AgentAri. The first bounded
foundations now exist: a small immutable capability-neuron bank occupies 0.25%
of the default spatial mix, and sampled Wikipedia blocks can enter a lossless
provenance-preserving RAG store. Heat/residency, structural plasticity, and
learned routing remain future experiments and require measured baselines.

## 1. Immutable capability neurons

Add a family of fixed, versioned, non-trainable components for exact or trusted
operations. Examples include arithmetic, comparisons, parsing, graph
algorithms, spatial transforms, local corpus retrieval, database queries, and
safety/resource monitors.

The learned network should learn when to request a capability and how to use
its result. It must not rewrite an immutable capability's logic, permission
rules, or safety limits.

```text
learned state -> router -> immutable capability -> typed result -> learned state
```

Every capability should declare:

- a typed input/output schema;
- deterministic/versioned behavior where practical;
- latency, memory, and permission cost;
- cacheability and source/provenance information;
- explicit failure and cancellation behavior.

Safety capabilities are supervisors: they can observe and deny an unsafe action
but are not controlled by the learned network.

## 2. Typed maps as queryable memory regions

A map is not merely an array of neurons. It is a typed memory region with data,
an index, access policy, and a bounded query/result schema.

Candidate map families:

- semantic map: concepts, words, relations, and token traces;
- knowledge map: local Wikipedia/book passages with source metadata;
- code map: files, symbols, call graphs, tests, and build results;
- spatial map: coordinates, transforms, objects, and distance queries;
- episodic map: chat events, actions, outcomes, and feedback;
- internal-state map: activation, loss, memory use, heat, and tool history.

The router chooses a map and makes a structured request. Results return as
bounded observations rather than unrestricted direct access to every memory
cell.

## 3. Heat, plasticity, and residency

Do not overload one "temperature" value with several unrelated decisions.
Maintain separate signals:

```text
heat       = probability the component is useful now
plasticity = amount a learned component may change
residency  = priority for fast memory / preloading
```

Illustrative future signals:

```text
heat(i) = recency + frequency + task_relevance + routing_confidence - cost

plasticity(i) = base_rate * novelty * prediction_error
                * (1 - hardness) * phase_gate(depth)
```

Immutable capabilities always have zero plasticity. They can still become hot
or remain resident while a task repeatedly uses them.

Residency tiers should be explicit:

- pinned/hot: active core, current context, common tools;
- warm: likely next use and ready to activate;
- cold: compact or lazily loaded specialist components;
- archived: indexed persistent data kept outside normal working memory.

## 4. Structural plasticity and expressed connector primitives

Define a catalog of reusable connector primitives, such as comparison, copy,
sum, gate, normalization, context retrieval, map query, association storage,
and tool request.

Each learned neuron has a small fixed number of active connector slots (an
initial experiment can use eight) and a decaying marker score for inactive
primitives. Local repeated demand raises a marker; at a safe structural-update
boundary the neuron may express a new primitive.

```text
expression_score = demand_marker + task_utility + novelty
                 + neighbor_compatibility - memory_cost - redundancy
```

Expression selection may use seeded weighted randomness for exploration, but
must be reproducible from saved model/configuration state. Add hysteresis and
cooldowns so topology does not churn every training step.

Use three resource-bounded learned types:

| Type | Intended properties |
| --- | --- |
| Small | Few connectors, no/low local memory, cheap fast activation |
| Medium | More connectors, bounded state, limited adaptation |
| Large | Several primitives, longer local memory, richer transforms, slow structural updates |

Large neurons should execute a small declarative microprogram vocabulary rather
than arbitrary self-written native code. This preserves bounds, inspection,
serialization, and testability.

Do not globally copy the most popular primitive everywhere. Add diversity and
overcrowding penalties, and only promote a pattern into a default neuron
template after controlled offline evidence.

## 5. Three-dimensional topology as synthetic communication cost

The purpose of the 3D coordinate system is to impose a logical cost on
communication. It is not required to match physical RAM placement.

```text
distance(i, j) = geometric_distance(position(i), position(j))
communication_cost(i, j) = base_cost + distance_weight * distance(i, j)

route_score(i, j) = usefulness + learned_affinity - communication_cost(i, j)
```

Distance can influence:

- connection-formation budget;
- latency measured in processing cycles;
- bandwidth or resolution of transmitted summaries;
- probability/rate of connection strengthening;
- heat generated by repeated long-range communication.

Frequent expensive remote communication can eventually justify a learned relay,
cached summary, bridge, or local specialized copy. This produces local clusters
and a small number of high-value long-range tracts.

Keep logical topology and physical storage separate: pack hot co-used data
contiguously for cache performance, even if its logical coordinates are distant.
Never compute all pairwise distances. Use the existing 3D grid for nearby
candidate search and maintain a bounded long-range bridge directory.

## 6. Training depth and phase gating

Activation-flow depth is the logical distance from tokenizer/input processing to
output/action processing. Learning focus can shift by failure type:

- unfamiliar symbols, spelling, or new words: emphasize input/tokenizer depth;
- weak relation, memory, or plan: emphasize middle/context depth;
- malformed answer, tool misuse, or grammar issue: emphasize output depth.

Use a configurable multi-peak phase gate instead of permanently privileging one
end of the network:

```text
phase_gate(depth) = input_weight * input_peak(depth)
                  + middle_weight * middle_peak(depth)
                  + output_weight * output_peak(depth)
```

## 7. Required evidence before expansion

Collect and compare, at minimum:

- activation, routing, marker, and expression histories;
- heat/residency and cache/memory cost;
- connector/primitive utilization and diversity;
- local versus long-range communication cost;
- latency, loss, held-out accuracy, repetition, and stability;
- checkpoint-resume equality and deterministic replay.

Suggested implementation order:

1. add data structures and logging only;
2. add static capability nodes and typed map interfaces;
3. add heat/residency accounting without adaptation;
4. add structural markers, then safe epoch-boundary expression changes;
5. compare fixed versus adaptive topology on tiny controlled tasks;
6. add bridges, relays, and promotion rules only after measured benefit.

## 8. Randomized full-corpus training epochs

The trainer should eventually provide random order **with coverage**, rather
than repeatedly choosing independent random source windows forever.

The intended design is a shuffled block manifest:

```text
discover source files
    -> split each source into fixed-size logical blocks
    -> build a manifest containing source, offset, length, and content identity
    -> shuffle the manifest with a saved random seed
    -> train each block in that randomized order exactly once per epoch
    -> save the cursor and manifest/configuration fingerprint in the checkpoint
    -> reshuffle only after the complete manifest has been traversed
```

This preserves randomization while guaranteeing that every indexed block is
visited before ordinary repetition. A block can still receive multiple optimizer
updates during its one visit; that repeat count must be explicit in the training
configuration and reporting.

The manifest should support weighted mixing across corpus classes without
silently starving large files or rare categories. Report per-source and
per-category coverage, completed epoch fraction, unique bytes visited, repeated
bytes, and held-out evaluation separately.

Compressed archives require a preparation stage. For a large `.bz2` Wikipedia
dump, create deterministic text shards or a seekable indexed representation
before including it in the block manifest. The current bounded decompressed
random offset path is useful for smoke tests but cannot guarantee whole-dump
coverage.
