# AgentAri model usage and capabilities

AgentAri is a from-scratch research system, not a downloaded pretrained
assistant. It has a working byte-level causal Transformer and a separate
hierarchical tokenizer experiment. It can learn local continuation patterns
after training, but it is not currently ChatGPT-level, a general factual
oracle, or an unrestricted autonomous agent.

## Start the latest local build

```bash
agentari
```

Use `agentari-512` for the separate 750M model checkpoint trained with the
512-token window experiment.

For a direct build:

```bash
./build-agentari/agentari-console --workers 0
```

The launcher prefers the canonical `build-agentari` Release console and
defaults to the `dense-700m-12k` training/checkpoint area. Debug and sanitizer
test builds are never selected automatically. Use `agentari --help` or the binary
help output when working with a different checkout.

## Console commands

| Command | What it does |
| --- | --- |
| plain text | Same as `/chat TEXT` |
| `/chat TEXT` | Generate a bounded continuation from the byte model |
| `/chat-branches TEXT` | Compare four independently sampled continuations |
| `/train [UPDATES] [BYTES]` | Train and checkpoint the byte model |
| `/train-timed SECONDS [BYTES]` | Train until a graceful time limit |
| `/train-resume [UPDATES] [BYTES]` | Require and resume an existing checkpoint |
| `/train-status` | Show model/checkpoint/training status |
| `/learn TEXT` | Update hierarchical tokenizer state |
| `/inspect TEXT` | Show the lossless decomposition and learned parts |
| `/predict TEXT` | Show character, part, word, and context candidates |
| `/generate TEXT` | Use the deterministic character transition path |
| `/generate-words TEXT` | Use hierarchical word/context transitions |
| `/rag [QUERY]` | Search the local offline Wikipedia index |
| `/ingest-file PATH` | Add a source file to program-memory retrieval |
| `/program-memory [QUERY]` | Inspect source-memory retrieval |
| `/agent GOAL` | Run the bounded local agent workflow |
| `/agent-reflect NOTE` | Attach outcome feedback to the latest task |
| `/agent-status` | Show bounded agent-task state |
| `/state` | Show network, tokenizer, and layer state |
| `/context` | Show recent-word context |
| `/memory-db` | Show opt-in memory database status |
| `/neurons` | List compiled immutable capability types |
| `/save` | Flush the readable journal |
| `/quit` | Save and exit |

`Ctrl-X` cancels the active task at a safe point and stays in the console.
`Ctrl-C` requests a normal save and exits. In a live terminal, Ctrl-P cycles
palettes, Ctrl-R cycles reasoning levels, and `a`/`z` or Up/Down scrolls the
output viewport. Reasoning and verbose switches currently control operational
diagnostics and benchmarks; they do not expose hidden chain-of-thought.

## What is real today

- The byte model has a 256-value byte vocabulary, causal masking, RMSNorm,
  RoPE, grouped-query attention, SwiGLU, tied embeddings, AdamW, KV-cached
  generation, and profile-specific checkpoints.
- Training is resumable and samples bounded windows from the configured corpus.
- The CPU implementation has bounds/finite checks, configurable workers,
  tiled matmul, AVX2/FMA dispatch where available, lazy autograd gradients,
  activation checkpointing for enabled profiles, and fused gradient clipping.
- The hierarchical path keeps atomic bytes, learned contiguous parts, words,
  context summaries, transition statistics, and grammar repair separate from
  the dense byte model.
- Local retrieval is inspectable and provenance-bearing. RAG or program memory
  can supply text to the console without rewriting model parameters.
- Immutable capability neurons provide small typed operations and guidance
  experiments. They are not a replacement for learned Transformer capacity.
- Agent trajectories have a preparation/schema path, but action execution is
  bounded and allow-listed; unrestricted shell or network autonomy is not
  enabled by default.

## What is not finished

- The byte model needs substantial, clean, licensed training data and measured
  held-out evaluation before its answers can be trusted.
- The semantic-part/word tokenizer is not yet the dense model's production
  vocabulary. Byte fallback remains authoritative and lossless.
- Vulkan currently provides selected standalone kernels, not full GPU-resident
  Transformer training or inference.
- Generic checkpoints do not yet serialize every tokenizer/configuration
  fingerprint or arbitrary custom-neuron state.
- There is no verified broad tool policy, self-directed long-horizon planner,
  preference-learning loop, or production Android/ARM backend.

## A useful first session

```text
/state
/train 20 65536
/train-status
/chat Write a short explanation of a C++ loop.
/chat-branches Explain a C++ loop in one paragraph.
/rag transformer attention
/save
```

For a serious comparison, repeat the same prompts at the same checkpoint and
record loss, validation loss, latency, memory, repetition, and factual/tool
accuracy. A fluent continuation is not by itself evidence of reasoning.
