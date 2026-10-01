# AgentAri

AgentAri is Ari Stone’s from-scratch C++ experiment in self-learning,
hierarchical tokenization, and agentic computation. It is an early research
prototype created with Codex AI—not a pretrained LLM or production system.

## What exists

- C++20 neural and tensor foundations with automatic differentiation.
- Hierarchical tokenizer layers for characters, semantic parts, words, and
  context.
- Online learning for character, part, word, and reverse-context transitions.
- A configurable neuron network with recurrent state, feedback, SIMD, and
  multithreaded CPU execution.
- Immutable calculator, logic, color, geometry, and audio capability neurons;
  together they occupy 0.25% of the default deterministic spatial mix.
- Decoder-style Transformer components, AdamW, RMSNorm, RoPE, grouped-query
  attention, optional per-head QK normalization, and KV-cache experimentation.
- Ranked multibranch generation, corpus prefetch, bounded context compaction,
  and a lossless provenance-preserving offline Wikipedia retrieval store.
- Exact blockwise activation checkpointing and online-softmax attention trade
  additional computation for bounded training memory without lossy gradients.
- Optional Vulkan compute backend; CUDA is intentionally not required.
- SDL3 application shell and an SSH-friendly interactive console.
- Hardware-aware worker selection, OpenBLAS-accelerated CPU matmul with a
  portable SIMD fallback, lazy autograd gradients, and fused optimizer clipping.
- Shared precomputed RoPE tables, rank-generic RMSNorm, SIMD attention, direct
  in-memory corpus samples, and switchable per-kernel profiling.
- Checked allocation/index arithmetic and bounded parsing for tensor, memory,
  RAG, and worker-scheduling paths; malformed local data fails safely instead
  of being treated as model input.
- MIT licensed.

The current word predictor is intentionally simple. It learns from observed
text and transition evidence, but it does not yet have the contextual depth or
general language ability of modern open-source language models.

The default byte model is the approximately 750M `dense-750m-16k` experiment.
Its 16K value is model capacity, not a promise that full-window FP32 training
fits in RAM. The launcher intentionally trains short micro-sequences by
default and accumulates them before an optimizer update; use a smaller profile
for development and measure larger profiles on the target machine.
The byte-level Transformer training path avoids two common small-corpus
failure modes: large files are sampled from seeded random offsets instead of
only their prefixes, and training windows are shuffled between epochs. The
default 16K-capacity model trains bounded 512-token windows so training RAM
stays bounded. Chat
decoding uses top-k plus nucleus sampling and a repetition penalty, while the
console can feed a bounded eight-turn persisted conversation back into the
model. These improve use of the available data and reduce decoding loops; they
do not turn a newly initialized 750M-parameter model into a modern
general-purpose LLM without enough high-quality training data and compute.

The first tokenizer-neuron path now covers all four levels: character, semantic
part, word, and reverse-context transitions route to deterministic neuron
slots, update persistent scalar state through the polymorphic interface, and
contribute only bounded steering during prediction. The transition tables stay
lossless and authoritative. A deterministic character decoder is available for
small end-to-end experiments, and Phase 2 adds a decayed multi-word context
decoder. Neither is yet a modern language-model decoder.

## Quick start

From the project directory:

```bash
./tools/install_and_run.sh
```

The script installs dependencies in the `agentari-dev` Toolbox when available,
configures and builds the project, runs all tests, and launches the console.

Useful options:

```bash
./tools/install_and_run.sh --no-run       # install, build, and test only
./tools/install_and_run.sh --offline --no-run  # build and test without network/package access
./tools/install_and_run.sh --app          # build and launch the SDL app
./tools/install_and_run.sh --console --workers 0
```

Before disconnecting, run `./tools/agentari-doctor`. It checks the local
compiler, build artifacts, and corpus without contacting a network. If the
mechanical-drive corpus is unavailable, the runtime falls back to the
checked-in `examples/` files for a small offline smoke run.

After a build, the latest local console can also be opened from any Bash
terminal with:

```bash
agentari
```

The launcher prefers `build-agentari` Release executables and falls back only
to another CMake Release build; it never auto-selects a debug or sanitizer
test build merely because it is newer. It automatically attaches the current
`dense-750m-16k` checkpoint and matching training-run directory for chat state.
Override discovery with `AGENTARI_PROJECT_ROOT`,
`AGENTARI_BUILD_DIRECTORY`, `AGENTARI_TRAINING_ROOT`, `AGENTARI_CHECKPOINT`,
`AGENTARI_SOURCE_DIRECTORY`, or `AGENTARI_DATA_DIRECTORY`. Explicit command
line options override these defaults.

Manual CMake builds are also supported:

```bash
cmake -S . -B build-agentari -G Ninja \
  -DAGENTARI_BUILD_APP=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-agentari --parallel
ctest --test-dir build-agentari --output-on-failure
```

Code::Blocks users can open [`AgentAri.cbp`](AgentAri.cbp). Its targets
configure and build the project through CMake, including the console, tests,
and SDL app.

## Console use

Start the console with:

```bash
./build-agentari/agentari-console --workers 0
```

Interactive TTY sessions use a bright ASCII Lite-Brite-style header and ANSI
colors; color is disabled automatically when output is piped. Use `--no-color`
to force plain output. The screen is redrawn with status and modes at the top
and a bounded output history below it. In a terminal, `a`/Up and `z`/Down
followed by Enter scroll older/newer output, `/search TEXT` filters the viewport, and
`/clear-search` restores the full history. `Ctrl-X` requests cooperative
cancellation of the current console task. Ctrl-P cycles the eight palettes and
Ctrl-R cycles reasoning levels 0–3. `Ctrl-C` saves, stops a current task at a
safe boundary, and exits back to the shell. `/save` performs the state flush
without exiting.

Then enter:

```text
/learn The system learns one text record.
/predict The system
/generate The system
/generate-words The system
/inspect semantic parts and atomic tokens
/state
/context
/save
/quit
```

## Automated training

The resumable trainer samples random files and random byte windows from the
mechanical-drive corpus. Start, inspect, and stop it with:

```bash
agentari-train-start
agentari-train-status
agentari-train-stop
```

Watch the live training dashboard with `agentari-monitor`. It refreshes every
second with vertically stacked, color-coded sections for training, a rolling
past-hour view, resources/bandwidth, and sensors. When the trainer supplies
them, it also shows validation loss, gradient norm, learning rate, and streamed
optimizer I/O per token. The sensor table puts the maximum temperature first
and lists each available sensor. The rolling view
uses the actual observed time when the monitor has been running for less than
an hour, so its average token, cycle, and pass rates are not diluted by an
unobserved hour. In an interactive terminal, press `S` to call
`agentari-train-start`, `X` to call `agentari-train-stop`, and `Q` or Ctrl-C
to exit only the dashboard.

For the measured 750M experiment with a practical 512-token training window,
use the paired aliases:

```bash
agentari-train-512
agentari-train-status
agentari-train-stop
agentari-512
```

`agentari-train-512` keeps all runtime files, the checkpoint, and streamed
optimizer moments on the internal SSD while reading the corpus from the T7.
`agentari-512` opens the matching internal checkpoint when it exists.

For an isolated performance or memory smoke test, use `--no-checkpoint` with a
separate run directory. The trainer keeps AdamW moments in RAM by default and
will not read or alter the normal resumable checkpoint in that mode. See
[`docs/OPTIMIZATION.md`](docs/OPTIMIZATION.md) for the measured reference
smoke result and its comparison caveats.

Add supported text files anywhere under
`/var/mnt/T7-AI/GGUF/AgentAri-Data/TrainingData`; the next cycle discovers them
automatically. Books, conversations, dictionaries, and the compressed English
Wikipedia dump are separated there without copying the original data. If the
T7 is unavailable, `AGENTARI_TRAIN_CORPUS_ROOT` can point to another corpus.
See
[`docs/AUTOMATED_TRAINING.md`](docs/AUTOMATED_TRAINING.md) for sampling and
resume options. Common C/C++, Python, Rust, Go, JavaScript/TypeScript, shell,
and other source files are supported. Add extra suffixes to
`agentari-training-formats.txt` in the program folder.

The staged multilingual code corpus is described in
[`docs/CODE_CORPUS.md`](docs/CODE_CORPUS.md). Use
`agentari-code-corpus-status` and `agentari-code-corpus-prepare` to inspect or
rebuild its readable text view; the raw files and license metadata remain on
the mechanical drive.

For an offline start/stop/chat workflow, see
[`docs/OFFLINE_RUNBOOK.md`](docs/OFFLINE_RUNBOOK.md).

For reversible local corpus cleanup and optional frozen sub-1B labeling, see
[`docs/CORPUS_CURATION.md`](docs/CORPUS_CURATION.md). The normalizer preserves
the raw corpus and writes provenance-tracked copies; it never downloads a
model automatically.

For Hermes-compatible tool-use trajectory preparation, see
[`docs/AGENTIC_TRAINING.md`](docs/AGENTIC_TRAINING.md). Tool trajectories are
kept separate from ordinary chat and prose data.

For a source map and extension recipes, see
[`docs/SOURCE_CODE_CHEATSHEET.md`](docs/SOURCE_CODE_CHEATSHEET.md). For the
short operational command sheet, see
[`docs/TRAINING_CHEATSHEET.md`](docs/TRAINING_CHEATSHEET.md). For an honest
capability boundary and console usage guide, see
[`docs/MODEL_USAGE_GUIDE.md`](docs/MODEL_USAGE_GUIDE.md).

The active consolidated roadmap is
[`docs/MASTER_TODO.md`](docs/MASTER_TODO.md). Historical design notes remain
available, but new work should be prioritized and checked off there.

Plain text is treated as `/chat` and uses the newest discovered byte-model
checkpoint. Training creates the default model when no checkpoint exists and
automatically reloads the existing checkpoint for `/train` and `/train-timed`.
Use `/learn TEXT` for explicit hierarchical-tokenizer learning.
`/predict` displays up to 64 candidate words; use Up/Down and Enter to select
one in a real terminal. `/generate`
follows the learned character transitions for a bounded deterministic
continuation. `/generate-words` uses the newest known words first and backs off
through the configured context history.

`agentari.conf` is the checked-in configuration file. Command-line values
override it. The main runtime switches are:

```bash
./build-agentari/agentari-console \
  --workspace tokenizer --chat experiment-1 --persistence --isolation \
  --data-directory /path/to/AgentAri/data \
  --reasoning-level 2 --logging-level 2 --learning-level 1 \
  --memory-compression-level 1 --color-scheme 3 --dump-output
```

Chat journals, transient run logs, optional output dumps, and one workspace
metadata file are stored below `Data_Directory/workspaces/<workspace>/`. Each
chat gets its own `chats/<chat>/state.journal`; `--persistence` resumes the
named chat, while the default creates a timestamped chat and clears its exact
journal on the next startup. `--program-directory`, `--config`,
`--data-directory`, `--workspace`, `--chat`, `--output-file`, and the switches
shown in `agentari-console --help` are available for separate installations or
projects. The state journal and output dump retain plain data; memory
compression only bounds the interactive viewport history and does not replace
learned associations.

Learned records can also persist between runs in an explicitly selected state
journal:

```bash
./build-agentari/agentari-console \
  --resume-state --state /absolute/path/agentari-state.txt
```

Without `--resume-state` (or `--persistence`), the exact state path is cleared
on startup so an experiment begins fresh. `--resume-state` remains a
compatibility alias for `--persistence` when a custom `--state` path is used.

Logging levels are intentionally operational: level 1 keeps the normal output,
level 2 adds elapsed-time reasoning benchmarks, and level 3 adds state and
worker diagnostics. `--verbose-thinking` enables the level-3 operational
diagnostics; it does not expose hidden chain-of-thought.

The network can load a mix of the available compile-time neuron presets at
runtime. Each entry stores a neuron type and percentage fill:

```cpp
config.neuron_mix.add(agentari::neuron::NeuronType::basic, 5.0F);
config.neuron_mix.add(agentari::neuron::NeuronType::modern_gated, 4.0F);
```

Partial mixes leave the remainder explicitly unassigned. A complete mix uses
largest-remainder rounding so its type counts add up exactly to the network
budget; `/state` prints the resulting counts. Fixed entries and layer bias are
also supported:

```cpp
mix.add_fixed(agentari::neuron::NeuronType::basic, 2000U, 15U);
mix.add_fixed(agentari::neuron::NeuronType::modern_gated, 1000U, 16U);
mix.add_percentage(agentari::neuron::NeuronType::compact_modern, 50.0F);
```

The allocator reserves layer-biased fixed entries first, then unbound fixed
entries, then percentage entries from the remaining global budget. Spatial
placement evaluates each free candidate against the occupied cells, preserves
one-neuron-per-cell, and uses deterministic tie-breaking. The console reports
ideal isometric spacing and measured nearest-neighbor spacing.

Custom experiments can inherit from `agentari::neuron::Neuron` and register a
factory-backed type with `add_custom_fixed<T>()` or
`add_custom_percentage<T>()`.

The SDL executable accepts `--total-neurons N`, `--max-cpu-usage PCT`,
`--max-gpu-usage PCT`, and `--no-gui`. CPU limits cap worker-thread selection;
the GPU value is recorded as a scheduler budget until GPU throttling is added.

The hierarchical network has two separate neuron pools. `tokenizer_neuron_count`
is a fixed aggregate budget for the four tokenizer layers; the remaining
`total_neuron_count - tokenizer_neuron_count` neurons are allocated only across
the additional/general layers. The defaults are 8,000 tokenizer neurons and
48,000 general-layer neurons. Override the tokenizer pool with
`--tokenizer-neurons N` when using a smaller total network, for example:

```bash
./build-agentari/agentari-console --total-neurons 1000 \
  --tokenizer-neurons 100 --no-prompt
```

## Feeding a text file

Each non-empty line becomes one training record. This example preserves lines
that begin with punctuation or a slash:

```bash
while IFS= read -r line || [[ -n "$line" ]]; do
  [[ -z "$line" ]] || printf '/learn %s\n' "$line"
done < corpus.txt |
  ./build-agentari/agentari-console --no-prompt \
    --state /absolute/path/agentari-training-state.txt
```

Add `--resume-state` to continue an existing journal. Keep downloaded corpora,
model weights, logs, and build directories outside Git.

## Project layout

`include/agentari/` contains public headers. `src/` contains implementation.
`tools/` contains the console, demos, data preparation, teacher-feedback, and
setup scripts. `tests/` contains the current regression suite. `data/` contains
small tokenizer maps and rules.

## Provenance

Created by Ari Stone with Codex AI (ChatGPT Luna). This project has limited
testing and changing interfaces; expect incomplete features and bugs.

The `agentari-creator` console manages model manifests, model-only backups,
storage roots, and the shared `persistence.cfg` runtime settings file. See
`docs/CREATOR_GUIDE.md`, `docs/OFFLINE_BUILD.md`, and
`docs/OPERATIONS_AND_BENCHMARKS.md` for the offline, monitoring, and benchmark
workflow.

License: [MIT](LICENSE)
