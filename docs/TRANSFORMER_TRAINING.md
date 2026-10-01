# Transformer training handoff

This is the reviewable training boundary for AgentAri. It is a library API; it
does not start a corpus job during configuration, build, or test execution.

```cpp
agentari::nn::TransformerConfig model_config;
model_config.vocabulary_size = 8192;
model_config.maximum_sequence_length = 256;
model_config.model_dimension = 512;
model_config.layer_count = 8;
model_config.attention_head_count = 8;
model_config.key_value_head_count = 2;
model_config.feed_forward_dimension = 2048;

agentari::nn::TransformerModel model(model_config);

agentari::nn::TokenDataset dataset;
dataset.add_record(token_ids_for_one_document);

agentari::nn::TrainerConfig training_config;
training_config.batch_size = 4;
training_config.maximum_sequence_length = 256;
training_config.window_stride = 128;
training_config.learning_rate = 3.0e-4F;
training_config.minimum_learning_rate = 3.0e-5F;
training_config.warmup_updates = 100;
training_config.decay_updates = 10000;
training_config.gradient_clip_norm = 1.0F;

agentari::nn::TransformerTrainer trainer(model, training_config);
const float initial_loss = trainer.evaluate_dataset(dataset);
const auto summary = trainer.train_dataset(dataset, 1);
trainer.save_checkpoint("data/checkpoints/agentari-trainer.bin");
```

The first real run should be intentionally small: a few hundred or thousand
tokens, a tiny model, and enough repeated passes to overfit a known sample.
Review the loss curve, generated text, token coverage, memory use, and a
checkpoint-resume equality check before selecting a larger corpus. The unit
test performs one bounded update only; it is not a training result.

The model path is modern by default for this scale: pre-norm RMSNorm, RoPE,
grouped-query attention, SwiGLU, tied input/output embeddings, causal masking,
and KV-cache generation. The CPU FP32 implementation is the correctness
reference. Vulkan, OpenCL, and CUDA remain optional kernel replacements, not
required dependencies; accelerator paths must be measured and validated
against the CPU result before a training run relies on them.

The byte-model chat path uses temperature, top-k, nucleus (top-p) sampling,
and a repetition penalty. These improve decoding behavior without changing the
checkpoint tensor layout. Training also samples a seeded byte offset from large
files by default, so repeated passes do not learn only each file's prefix. Set
`ByteTrainingConfig::randomize_source_offsets = false` for a deterministic
prefix-oriented test, or set `random_seed` for reproducible randomized windows.

The console and background trainer both construct a fresh default model when
their checkpoint path does not exist. When a valid checkpoint is present, the
normal `/train`, `/train-timed`, and background `agentari-train-start` paths
load its weights and AdamW state before continuing. `/train-resume` remains an
explicit command that reports an error when its checkpoint is missing.

Custom neuron classes can be listed through `NeuronMixConfig` and enabled with
`TrainerConfig::neuron_guidance`. Their output is a small detached residual
after each Transformer block, preserving exact dense backpropagation. The
bridge has an explicit `observe()` method for online scalar learning. It is
not checkpointable yet because arbitrary user-defined neuron state has no
universal serialization contract; the trainer rejects such a checkpoint
instead of silently discarding that state.

## What is deliberately still missing

- true batched tensor kernels and a streaming/sharded data loader;
- BF16/FP16 mixed precision and quantized inference;
- fused attention and full Transformer GPU execution. Vulkan currently covers
  selected standalone kernels; the CPU path remains the trainer reference;
- tokenizer vocabulary/configuration fingerprints in the generic checkpoint;
- distributed training and a backend-neutral Android/ARM build target.

Those are scaling steps after the tiny overfit test, not reasons to obscure the
CPU reference implementation now.

Blockwise activation checkpointing is implemented for Transformer blocks when
enabled by the model profile. It trades recomputation for lower activation
memory; it does not make the entire training path GPU-resident.

Trainer checkpoints bind the AdamW/schedule hyperparameters to their saved
moment state and persist the lifetime training-token count. A streamed AdamW
I/O failure after mutation begins is fail-stop: reload a known-good checkpoint
before attempting another training step or checkpoint save.

## Console workflow

The SSH-friendly console now exposes the byte-level model without replacing
the existing hierarchical tokenizer commands:

```text
/train 100 65536
/chat hello
/train-status
```

`/train` reads `.txt`, `.text`, and `.md` files from the configured
`transformer_data_directory`. On this machine the default resolves to the
prepared book-mix sources on the mechanical drive. The second argument limits
bytes read from each file, which keeps early experiments bounded. The default
model checkpoint is workspace-scoped, so a new chat can resume the same model.

Press Ctrl-X during `/train` to stop at an update boundary. The latest model
and AdamW state are checkpointed automatically. A later console session can
continue with:

```text
/train-resume 100 65536
```

For a bounded wall-clock pass, use the timer command:

```text
/train-timed 600 65536
```

This keeps training inside the console, checkpoints periodically, and finishes
at the next safe update boundary after the requested number of seconds. Ctrl-X
stops the current task without leaving the console. Ctrl-C cancels any active
task at a safe boundary, flushes the state journal, and closes AgentAri back to
the shell.

The normal screen is intentionally compact. Hardware paths, worker counts,
benchmarks, and other diagnostics appear only at logging or reasoning level 2
or higher (or with verbose thinking enabled). `/state` and `/train-status`
remain available for explicit detail.

The checkpoint resumes optimizer/model state; the source windows are rebuilt
deterministically from the configured files. This is intentionally a safe
restart boundary before we add a full dataset cursor and sharded loader.

Within each byte-training call, windows are shuffled before every epoch by
default so batches do not repeatedly see the corpus in file order. Set
`shuffle_training_windows = false` for a strict ordered experiment; pairing it
with `randomize_source_offsets = false` and an explicit `random_seed` gives a
repeatable prefix-oriented baseline.

The console persists up to eight recent user/assistant turns in the workspace
chat journal when persistence is enabled. On the next start those turns are
prepended to `/chat` as context, while the raw model checkpoint remains the
authoritative learned state. This is bounded working memory, not long-term
knowledge acquisition.
