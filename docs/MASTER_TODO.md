# AgentAri master TODO

This is the active consolidated roadmap for AgentAri. It combines the useful
unfinished work from `PROJECT_PLAN.md`, `AgentAri_DevNotes_v1.txt`, the
tokenizer/Transformer architecture notes, and
`FUTURE_ADAPTIVE_NETWORK_IDEAS.md`.

Historical documents remain valuable design context. This file is the place to
mark current priorities and completed work. Do not turn an idea into an
implementation until it has a small baseline, a measurable success condition,
and a regression test plan.

## Status key

- `[x]` implemented and covered by a relevant test or smoke check.
- `[-]` partially implemented or present as a limited experiment.
- `[ ]` planned work.
- `[!]` decision, risk, or prerequisite that must be resolved before expansion.

## Current baseline: already present

- [x] C++20/CMake project with CPU-first reference execution and optional
  Vulkan build boundary; CUDA is not required.
- [x] Tensor/autograd core, decoder-only Transformer, RMSNorm, RoPE,
  grouped-query attention, SwiGLU, tied embeddings, AdamW, clipping, and
  KV-cache generation.
- [x] Byte-level language-model path, interactive console, resumable automated
  corpus trainer, atomic checkpoints, and trainer status/log commands.
- [x] Nine registered CTest targets covering tensor, Transformer training,
  byte model, tokenizer, hierarchical tokenizer/prediction, system, and worker
  behavior.
- [x] Hierarchical tokenizer experiment: atomic bytes, learned contiguous
  parts, complete words, context state, sparse transition prediction, and
  lossless byte fallback.
- [x] Configurable neuron templates, mix allocation by fixed count/percentage,
  SIMD-aware CPU scheduling, bit-packing utilities, and 3D spatial map.
- [x] Console workspaces, persistence/isolation boundaries, clean TTY output,
  cancellation, logs, palettes, and operational diagnostics.
- [-] Vulkan supports selected matrix/elementwise work; it is not yet a full
  Transformer training backend.
- [-] Teacher-feedback tools and a bounded external-judge demo exist; this is
  not yet a dependable training/evaluation pipeline.
- [-] Custom-neuron guidance can influence the Transformer through a detached
  residual; arbitrary custom state is not checkpointable.
- [-] The 3D map supports allocation and lookup, but currently does not affect
  routing, latency, learned weights, or physical memory placement.

## P0 — finish the current training experiment correctly

- [ ] Let the active corpus run end at a safe checkpoint; do not alter its
  process, checkpoint, or corpus while it is running.
- [ ] Archive a short run report: start/end update count, elapsed time, rolling
  training-loss windows, CPU/memory use, source-category mix, and any errors.
- [ ] Produce a fixed prompt suite and save before/after console generations
  from the same checkpoint/configuration.
- [ ] Run a checkpoint-resume comparison: stop safely, resume, and confirm the
  optimizer/model update count continues as expected.
- [ ] Create a tiny known-text overfit test with a pass/fail threshold for loss
  decrease and deterministic continuation. Use this before trusting larger
  corpus behavior.
- [!] Treat the current mixed-corpus loss only as training loss. It is not a
  generalization or capability score.

## P0 — data coverage, corpus hygiene, and evaluation

- [ ] Build a corpus inventory/manifest: source path, type, size, hash or
  identity, license/provenance, category, and inclusion status.
- [ ] Add a shuffled block-manifest sampler: random order without replacement,
  saved epoch seed/cursor, and guaranteed visit of every indexed block before
  reshuffling.
- [ ] Store sampler state and corpus/configuration fingerprint in checkpoints.
- [ ] Report epoch fraction, unique bytes visited, repeated bytes, source and
  category coverage, skipped/bad files, and effective sample rate.
- [ ] Prepare compressed Wikipedia as deterministic text shards or a seekable
  index before claiming whole-dump coverage.
- [ ] Separate training, validation, and held-out test corpora. Do not train on
  files intended for model evaluation, including code shards named `test` or
  `validation` when those are used as benchmarks.
- [ ] Add fixed, versioned evaluation suites: byte loss, continuation quality,
  code syntax/compile checks, tokenizer decomposition checks, retrieval
  accuracy, repetition, latency, and memory use.
- [ ] Add data-quality checks: duplicate detection, malformed/empty-file
  handling, language/type tagging, source weighting, and license records.

## P0 — checkpoint and reproducibility contract

- [-] Checkpoint V3 now records the model fingerprint, optimizer/schedule
  fingerprint, FP32 moment state, update count, and lifetime training-token
  count. RNG/sampler state and tokenizer fingerprints remain unfinished.
- [ ] Add explicit compatibility errors and migrations for changed model or
  tokenizer shapes.
- [ ] Add deterministic replay tests for a fixed corpus slice, seed, worker
  count, and checkpoint-resume boundary.
- [ ] Decide and document persistence for hierarchical tokenizer associations,
  grammar statistics, part vocabulary, context state, and spatial allocations.
- [ ] Define a serialization contract for any custom neuron state before
  allowing it in a resumable training run.

## P1 — make the dense byte Transformer a trustworthy baseline

- [ ] Add a model/configuration registry so small experiments do not overwrite
  or silently reuse incompatible models.
- [ ] Implement a streaming/sharded data loader and true batched tensor path.
- [-] Trainer status now reports training/validation loss, learning rate,
  gradient norm, lineage/process token totals, and optimizer I/O per token when
  profiling is enabled. Early-stop criteria and clipping-count telemetry remain
  unfinished.
- [ ] Increase context length gradually only after baseline tests pass; measure
  memory, latency, and quality at each length.
- [ ] Add a reproducible decoding suite for temperature, top-k, top-p, and
  repetition-penalty behavior.
- [ ] Add model inspection tools: parameter count, shape report, checkpoint
  metadata, KV-cache memory, and token/byte coverage.
- [!] Do not equate lower training loss with useful conversation. Require
  held-out tests and saved prompt comparisons.

## P1 — tokenizer and semantic-part research

- [ ] Establish tokenizer benchmarks before changing algorithms: reconstruction
  exactness, unknown-word handling, part reuse, meaningful-decomposition rate,
  accidental-substring rate, and prediction accuracy.
- [ ] Add background-frequency correction and carrier-word context comparison
  to semantic-part promotion.
- [ ] Replace or augment heuristic part promotion with a trainable,
  inspectable compositionality objective.
- [ ] Add exception handling and persistent grammar statistics without losing
  raw byte/word evidence.
- [ ] Decide how hierarchical token IDs interface with dense-model vocabulary;
  preserve byte fallback and stable IDs.
- [ ] Evaluate tokenizer-neuron steering against a tokenizer-only baseline.
- [ ] Keep the hierarchical prediction scaffold separate from claims about the
  trained Transformer until a tested coupling is implemented.

## P1 — heterogeneous neuron framework

- [ ] Create a minimal public custom-neuron example and test harness.
- [ ] Measure each neuron storage policy and preset: FP32, int8, binary,
  recurrent/gated, sparse mixture, speed, memory, and output stability.
- [ ] Add a safe configuration format for neuron mixes and layer-biased fixed
  allocations; validate counts, percentage totals, and resource budgets.
- [ ] Add regression tests for one-neuron-per-cell allocation, deterministic
  placement, and no overlapping IDs when the network is resized.
- [ ] Decide whether custom-neuron outputs remain detached guidance or gain a
  differentiable Tensor implementation. Do not claim exact gradients for an
  arbitrary scalar C++ class.

## P2 — adaptive capability, map, and topology research

These ideas are intentionally later than a measured dense baseline. Detailed
design notes are in `FUTURE_ADAPTIVE_NETWORK_IDEAS.md`.

- [ ] Define a read-only typed capability interface: calculator, comparator,
  parser, graph/algorithm helper, local retrieval, spatial math, and monitor.
- [ ] Add permission, timeout, cancellation, provenance, cost, and structured
  error contracts for every capability.
- [ ] Build the first typed maps: corpus/retrieval map, code map, episodic map,
  spatial map, and internal-state map.
- [ ] Add logging-only heat, plasticity, and residency metrics before any
  automatic loading, eviction, or rewiring policy.
- [ ] Prototype static local/long-range routing cost using the existing 3D map.
  Compare it against an equal-budget topology with no distance cost.
- [ ] Add a bounded long-range bridge directory and measure whether bridges
  improve accuracy per communication cost.
- [ ] Implement connector-primitive markers with no automatic expression;
  collect demand, diversity, redundancy, and cost statistics first.
- [ ] Add safe epoch-boundary connector expression with saved seed, hysteresis,
  cooldowns, and hard resource limits.
- [ ] Explore small/medium/large learned neuron pools and immutable capability
  nodes only through fixed-topology baselines and ablations.
- [!] Keep safety/resource monitors outside learned-model control. They may
  deny or require confirmation; the model must not modify them.

## P2 — agent behavior and tool use

- [ ] Define a typed action protocol: observation, goal, plan, proposed action,
  approval requirement, result, and outcome score.
- [ ] Keep external actions allow-listed and sandboxed; add dry-run and
  explicit-user-approval modes before any broad shell/network capability.
- [ ] Add a deterministic local-tool test suite for calculator, file search,
  corpus retrieval, and code/build inspection.
- [ ] Record tool calls, inputs, outputs, costs, failures, and user approval in
  an append-only, inspectable journal.
- [ ] Add retrieval-grounded answer formatting with source/provenance IDs.
- [ ] Add task success evaluators before training a policy to choose tools.
- [ ] Evaluate the frozen-teacher path as an optional judge, never as an
  unverified owner of AgentAri's learned state.

## P2 — performance and portable acceleration

- [ ] Benchmark the CPU reference by operation, model size, context length,
  worker count, and CPU feature level.
- [ ] Add correct GPU-versus-CPU parity tests before enabling any Vulkan kernel
  by default.
- [ ] Expand Vulkan only in measured stages: matmul -> normalization/elementwise
  -> attention pieces -> full inference -> carefully validated training.
- [ ] Add a DType/storage abstraction; retain FP32 reference behavior while
  adding optional BF16/FP16 training and int8/4-bit inference.
- [x] Add blockwise activation checkpointing for the Transformer path.
- [ ] Add fused attention/MLP kernels and KV-cache memory strategies after
  profiler evidence justifies them.
- [ ] Route the tiled/AVX2 CPU kernels through a benchmarked operation registry
  so backend and worker choices are visible in run reports.
- [ ] Add ARM/Android portability behind backend-neutral interfaces, selecting
  NEON where available and retaining scalar fallbacks.
- [ ] Consider distributed, tensor, pipeline, context, or expert parallelism
  only after one-machine data, model, and GPU paths are measured.

## P3 — advanced model research, after the baseline is credible

- [ ] Compare a small dense Transformer against a small MoE feed-forward
  variant under equal active-compute and data budgets.
- [ ] Experiment with multi-token prediction and speculative decoding only with
  a measured baseline.
- [ ] Investigate long-context hybrids such as sliding-window attention,
  recurrent memory, or state-space layers after evaluating simpler context
  extensions.
- [ ] Add instruction tuning and preference/reward learning only after an
  evaluation dataset and verifiable task rewards exist.
- [ ] Explore vision, audio, and multimodal adapters only after text training,
  retrieval, and tool boundaries are stable.

## Engineering quality and documentation

- [ ] Maintain bounds checks, overflow-safe size calculations, finite-value
  checks, error propagation, and cancellation points in new hot paths.
- [ ] Add fuzz/property tests for tokenization, parsing, checkpoint loading,
  config parsing, and corrupted corpus inputs.
- [ ] Run sanitizers and static analysis regularly; keep their findings in an
  issue/log rather than silently suppressing them.
- [ ] Keep build artifacts, downloaded models, corpora, and generated training
  runs outside Git. Commit only source, small fixtures, configurations, and
  documentation.
- [ ] Reconcile historical documentation whenever a feature becomes real or is
  intentionally retired; this file should retain only active work.
- [ ] Update the Desktop guides after user-visible console, trainer, or
  programming-workspace changes.

## Explicit non-goals for the current stage

- [!] Do not claim ChatGPT-3/5-level capability from the current tiny model.
- [!] Do not launch unrestricted autonomous shell or network actions.
- [!] Do not make CUDA a required dependency.
- [!] Do not replace raw source data with lossy summaries; preserve reversible
  byte/text fallbacks and label derived summaries as auxiliary state.
- [!] Do not add a frontier feature without a baseline, test, measurement, and
  a clear rollback path.
