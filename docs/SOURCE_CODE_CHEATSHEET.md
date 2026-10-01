# AgentAri source-code cheatsheet

This is the shortest map of the repository for modifying the system without
guessing which experiment a file belongs to. The default dense byte model and
the hierarchical tokenizer are related research paths, but they are not one
combined tokenizer yet.

## Build and test

```bash
cmake -S . -B build-agentari -G Ninja \
  -DAGENTARI_BUILD_APP=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-agentari --parallel
ctest --test-dir build-agentari --output-on-failure
```

The CPU FP32 path is the correctness reference. `git diff --check` is a useful
final whitespace check. Keep checkpoints, corpora, logs, and build trees out of
Git.

## Where the main pieces live

| Area | Files | Responsibility |
| --- | --- | --- |
| Tensors/autograd | `include/agentari/Tensor.hpp`, `src/Tensor.cpp`, `CheckedMath.hpp` | Shapes, checked storage sizes, reverse-mode gradients, matmul, attention helpers, normalization, RoPE, CPU kernels |
| Neural modules | `include/agentari/NeuralNetwork.hpp`, `src/NeuralNetwork.cpp` | Linear/embedding layers, RMSNorm, GQA, SwiGLU, Transformer blocks, KV cache, AdamW |
| Training | `include/agentari/TransformerTraining.hpp`, `src/TransformerTraining.cpp` | Token windows, mini-batch accumulation, clipping, schedules, evaluation, checkpoints |
| Byte model | `include/agentari/ByteLanguageModel.hpp`, `src/ByteLanguageModel.cpp` | Byte vocabulary, profiles, corpus sampling, train/generate/chat wrapper |
| Hierarchical tokenizer | `include/agentari/Tokenizer*.hpp`, `src/Tokenizer*.cpp`, `src/SemanticPartLearner.cpp`, `src/WordVocabulary.cpp` | Atomic bytes, learned parts, words, context steering, grammar and lossless fallback |
| Hierarchical prediction | `include/agentari/HierarchicalPrediction.hpp`, `src/HierarchicalPrediction.cpp` | Sparse transition tables and transparent character/word/context prediction |
| Custom neurons | `include/agentari/Neuron.hpp`, `NeuronMix.hpp`, `FunctionalNeurons.hpp`, `MemoryNeurons.hpp` | Inheritable scalar neuron types, mix allocation, immutable capability catalog |
| Spatial/network layout | `include/agentari/SpatialNeuronMap.hpp`, `src/SpatialNeuronMap.cpp`, `NeuralNetwork.*` | Deterministic 3D placement and one-neuron-per-cell allocation |
| Memory and retrieval | `include/agentari/MemoryDatabase.hpp`, `HybridMemory.hpp`, `LosslessRag.hpp`; matching `src/` files | Opt-in memory records, program chunks, lossless local retrieval and provenance |
| Runtime/platform | `Parallel.hpp`, `System.hpp`, `Hardware.hpp`, `Kernel.hpp`, `VulkanBackend.hpp`, `Profiler.hpp` | Worker policy, feature detection, bounded CPU budgets, process-local profiling, portable kernel policies, optional Vulkan |
| User interfaces | `tools/AgentAriConsole.cpp`, `src/main.cpp`, `src/SdlWindow.cpp` | SSH console, commands, status UI, SDL shell |
| Automation | `tools/agentari-train-*`, `tools/agentari`, `tools/agentari-doctor`, `tools/agentari-benchmark`, `tools/agentari-monitor` | Release-first launch selection, start/stop/status, profile selection, corpus discovery, diagnostics, live hardware/training dashboard, and microbenchmarks |
| Fixtures/tests | `tests/` | Regression coverage for tensors, training, model, tokenizer, memory and worker behavior |

## Two data flows

The dense byte-model path is:

```text
file/window -> byte IDs -> Transformer -> cross-entropy -> autograd
          -> fused clip + AdamW -> periodic checkpoint
```

The hierarchical experiment is separate:

```text
text -> bytes/parts/words/context -> transition tables + neuron state
     -> candidate predictions -> optional grammar repair
```

`/chat` uses the byte-model path. `/learn`, `/predict`, and
`/generate-words` primarily exercise the hierarchical path. `/rag` and
`/program-memory` are external retrieval systems; they do not silently edit
model weights.

## Common extension recipes

### Add a custom neuron

1. Derive from `agentari::neuron::Neuron` and keep the scalar interface small.
2. Define bounds, finite-value behavior, reset/clone behavior, and whether its
   state is immutable or learnable.
3. Register it through the neuron-mix/catalog path and add a focused test.
4. If it participates in a resumable run, define a lossless serialization
   contract first. Arbitrary custom neuron state is currently rejected by the
   generic checkpoint path.

### Add a tensor operation

1. Declare the operation in `Tensor.hpp` and validate shapes/overflow.
2. Implement a scalar CPU forward and backward path first.
3. Use the shared worker policy only for independent ranges; use private
   partials for reductions and never race on shared parameter gradients.
4. Add a numerical reference test, finite-value checks, and a backward test.
5. Add a Vulkan kernel only after CPU/GPU parity tests exist; keep a CPU
   fallback.

### Add a model profile

Add matching model and trainer configuration branches in
`src/ByteLanguageModel.cpp`, then update the profile help in
`tools/AgentAriConsole.cpp`, the launcher profile rules, and the training
cheatsheet. A different shape needs a different checkpoint directory; never
silently load a checkpoint from another profile.

### Add a console command

Update help text, command dispatch, argument validation, cancellation behavior,
and the clean output viewport in `tools/AgentAriConsole.cpp`. Add a scripted
stdin smoke test if the command changes state. Ctrl-X is cooperative task
cancellation; Ctrl-C saves and exits.

## Invariants worth preserving

- Byte fallback and raw corpus data stay lossless and recoverable.
- Tensor shapes and allocation sizes are checked before multiplication.
- Successful optimizer updates own the gradient-clear boundary.
- One spatial neuron occupies one grid cell; placement is deterministic.
- Custom scalar-neuron guidance is detached from exact tensor gradients.
- The default trainer is CPU-first; optional GPU kernels must prove parity.
- A checkpoint is only compatible with the same model shape and profile.
- `--no-checkpoint` smoke runs must use a separate run directory so no active
  checkpoint, status file, or provenance log is overwritten.
- Path commands select `build-agentari` Release by default; debug and sanitizer
  builds are test artifacts unless explicitly selected with
  `AGENTARI_BUILD_DIRECTORY`.
- `tools/agentari-monitor` sources `agentari-train-common`, follows the resolved
  run directory, and invokes absolute start/stop launchers for `S`/`X`.
- Benchmark run folders belong on mechanical storage and are capped at two;
  append-only result logs preserve measurements after folder pruning.
