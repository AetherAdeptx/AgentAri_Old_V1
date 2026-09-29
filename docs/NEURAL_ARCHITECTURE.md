# Neural architecture

This document describes the first serious neural core of AgentAri. It is
intentionally small enough to inspect, but its boundaries are chosen so a
larger model and accelerated backends can be added without rewriting the
agent runtime.

## Data flow

```text
token ids
   │
   ▼
token embedding ───────────────────────────────┐
   │                                            │
   ▼                                            │ tied output projection
Transformer block × N                           │
   ├─ RMSNorm                                    │
   ├─ Q/K/V projections                          │
   ├─ RoPE                                       │
   ├─ causal grouped-query attention             │
   ├─ residual connection                         │
   ├─ RMSNorm                                    │
   ├─ SwiGLU feed-forward                         │
   └─ residual connection                         │
   │                                            │
   ▼                                            │
final RMSNorm ──────────────────────────────────┘
   │
   ▼
logits over vocabulary
```

## Tensor layer

`Tensor` owns a contiguous `float` buffer and a shape. Copies share the same
implementation, which means a parameter can be passed through many operations
and still receive one accumulated gradient buffer.

The first implementation uses row-major layout. It supports scalar
broadcasting and final-dimension broadcasting, which is enough for biases and
normalization weights in the current model. Operations reject incompatible
shapes rather than silently resizing data.

Independent tensor rows, elementwise ranges, attention query ranges, layout
transforms, optimizer parameter ranges, and safe gradient ranges use the shared
affinity-aware scheduler. Its automatic worker count is the usable logical CPU
count minus two, clamped to at least one; callers can override it globally or
with the application `--workers N` option. Reductions use private partials so
parallel accumulation does not create data races. Backward paths that would
collide on shared parameters, such as repeated-token embedding updates, remain
serialized until they gain a reduction buffer.

## Configurable neuron layer

`Neuron.hpp` is a separate header-only component for combining different
neuron families in a future heterogeneous network. `AdaptiveNeuron` takes
compile-time input, recurrent-state, and output widths plus activation,
storage, and feature policies. Feature switches can compile out recurrent
weights, message-feedback weights, gates, residual mixing, normalization, and
eligibility traces. Storage policies provide:

- aligned FP32 arrays for learning and maximum CPU throughput;
- int8 weights for compact inference-oriented banks;
- one-bit sign weights for extremely compact binary inference paths.

The built-in presets range from `BasicNeuron` to `ModernGatedNeuron`, with
SiLU/GELU, gated residual state, message feedback, normalization, and traces.
`SparseModernNeuron` adds compile-time top-k mixture-of-experts routing. The
class reports compile-time dimensions and object size so a network can mix
small fast neurons with larger recurrent, sparse, or compact specialist neurons
without making the whole network use one storage policy.

Autograd records a small operation node containing parent storage and a
backward function. Calling `loss.backward()` walks the graph in reverse
topological order and accumulates gradients into leaf tensors. `NoGradGuard`
disables graph construction during generation and other inference work.

## Transformer choices

The model is a decoder-only language model suitable for causal next-token
prediction:

- RMSNorm keeps normalization simple and avoids a learned bias.
- RoPE encodes relative token position by rotating feature pairs.
- Grouped-query attention uses more query heads than key/value heads, reducing
  key/value cache size while retaining multiple query projections.
- Causal scaled dot-product attention prevents a position from reading future
  positions.
- SwiGLU gives the feed-forward block a learned value path and a learned gate.
- Residual connections preserve the existing representation while each block
  learns an update.
- The output projection is tied to the input embedding matrix, reducing
  parameters and coupling input/output token representations.
- Full-sequence projections are explicitly rearranged from row-major token
  layout into head-major attention layout; tests compare those logits with the
  incremental path.
- Incremental generation stores rotated keys and values per layer in a KV
  cache, so each new token attends to the existing history without recomputing
  all previous projections.

## Training boundary

`TransformerModel::loss` accepts an input sequence and an equally sized target
sequence. It returns mean cross-entropy over the vocabulary. `AdamW` owns first
and second moments for the model parameters, and gradient clipping is exposed
as a separate operation so an agent policy can choose its training rules later.

`TransformerTraining.hpp` now supplies the first controlled training loop:

- `TokenDataset` retains integer token records and deterministically creates
  shifted next-token windows, including a final tail window;
- `TransformerTrainer` performs mini-batch gradient accumulation, finite-value
  checks, gradient clipping, warmup, cosine decay, evaluation, and accounting;
- a portable little-endian checkpoint stores model tensors, AdamW moments, and
  update count, and installs atomically after validation;
- the trainer is a library API only at this stage. No corpus training job is
  launched by the build or tests.

The heterogeneous neuron experiment is connected through `NeuronGuidance`.
It instantiates the configured `NeuronMixConfig` (including user-defined C++
neuron subclasses), projects hidden states through that bank, and adds a small
detached residual after each Transformer block. The detached boundary is
intentional: arbitrary scalar C++ neurons cannot claim to provide exact tensor
gradients. `observe()` is an explicit online-learning hook for later work.
Checkpointing is rejected while this bridge is enabled until its arbitrary
custom state has a lossless serialization contract.

This is still a portable research kernel, not a production LLM. The dense
reference path remains FP32 and CPU-first. CPU matmul uses tiled access and a
runtime AVX2/FMA specialization when available; autograd allocates gradients
lazily, and the trainer fuses gradient clipping into the optimizer update.
Vulkan currently accelerates selected standalone tensor kernels, not the full
Transformer trainer. Mixed precision, fused attention, full Transformer GPU
execution, distributed training, quantized inference, and a production
streaming data loader remain future work. Blockwise activation checkpointing is
already available and trades recomputation for lower training activation
memory. New backends should be compared against this CPU reference rather than
replacing it prematurely.

## Planned extension points

1. Run a deliberately tiny overfit experiment through `TransformerTrainer`,
   inspect loss and generated tokens, then review the result before any large
   corpus pass.
2. Add a `DType` and storage/backend abstraction while retaining FP32 as the
   reference implementation; make BF16/FP16 and quantized inference optional.
3. Add true batched tensor operations and a streaming data-loader interface so
   training does not copy every window into one large vector.
4. Add tokenizer vocabulary and dataset fingerprints to the checkpoint.
5. Route the existing Vulkan matrix backend into matrix multiplication, then
   add normalization and attention, comparing every kernel against the CPU
   implementation.
6. Add fused attention, activation checkpointing, validation/evaluation sets,
   and resumable mixed-precision training.
7. Add a backend-neutral ARM/Android build target. Keep the core free of
   x86-only intrinsics; select AVX/FMA or NEON kernels behind the backend
   boundary. CUDA can remain an optional backend rather than a dependency.
