# AgentAri project plan

## Design principles

- Keep the first executable understandable enough to inspect line by line.
- Separate memory, decisions, and tools so each can evolve independently.
- Treat external actions as dangerous by default and use an explicit allow-list.
- Record outcomes so future learning can be evaluated instead of guessed.
- Keep model integration optional until the core agent protocol is stable.
- Keep tensor operations behind a backend-neutral interface.
- Prefer open, portable compute standards; do not make CUDA a project
  dependency.

## First chunk scope

The first chunk establishes a runnable Linux executable with:

- a command-line interaction loop;
- a monotonic real-time scheduler with an 8 ms AI tick;
- a replaceable terminal window/rendering layer;
- append-only, escaped TSV experience storage;
- recall by recency or text search;
- a small registry of deterministic tools;
- a clean boundary between the agent and tool implementations.

## Not in scope yet

- autonomous unrestricted shell commands;
- network access;
- unbounded or unmeasured model training;
- pretending stored text is understanding;
- hidden background activity.

## Planned compute foundation

The first learning implementation runs on the CPU so its behavior can be
tested independently of hardware. When acceleration is justified, Vulkan and
OpenCL are the preferred portable compute paths. CUDA/cuBLAS is a separately
optional backend for machines that already have it; none of these replace the
CPU reference or become a required dependency.

## Neural core status

The first CPU reference implementation is now present. It includes:

- contiguous tensors with shared storage and reverse-mode autodiff;
- matrix operations, stable softmax and cross-entropy;
- embeddings, RMSNorm, RoPE, and causal attention;
- a decoder-only Transformer with grouped-query attention and SwiGLU;
- tied embeddings, AdamW, gradient clipping, and KV-cache generation;
- executable tests for tensor math, gradients, model shapes, optimization, and
  decoding.

The predictor has a versioned binary checkpoint containing model weights,
AdamW moments, and tokenizer learning-node state. The standalone
`TransformerTrainer` now adds deterministic token-window generation,
mini-batch updates, warmup/cosine scheduling, evaluation, and a separate
lossless model/optimizer checkpoint. The custom neuron experiment is available
as an opt-in detached guidance bridge, so heterogeneous scalar neuron classes
can be evaluated without contaminating the exact tensor gradient path.

The next safe milestone is one deliberately tiny overfit run, reviewed by
loss curves, generated tokens, and checkpoint-resume equality. It must happen
before a large corpus pass. The current trainer is not claiming GPT-3-level
capability; it is a modern, inspectable foundation that can be scaled toward
that minimum usefulness target as model size, data, and compute become
available.

## Questions for our next design pass

- What should count as a successful outcome?
- Should memories have confidence, importance, or expiration?
- What is the smallest useful goal/action/feedback cycle?
- Do we want a symbolic learner first, a neural learner first, or both?
- Which actions require Ari's approval every time?
