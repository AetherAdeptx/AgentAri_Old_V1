# Offline runbook

The shortest local workflow is:

```bash
./tools/agentari-doctor
agentari-train-start --updates-per-cycle 25 --workers 0 --max-cpu-usage 85
agentari-train-status
agentari
```

For the long-running 750M experiment with a 512-token training window, use
`agentari-train-512`; its corpus and prepared training data stay on external
storage, transient runtime state stays in tmpfs, and only periodic checkpoints
are durable. Use `agentari-512` to open that durable checkpoint.

The current 750M/512-token layout is:

- T7: `TrainingData/`, `CuratedData/`, and `AgenticData/`
- tmpfs: live logs, status, manifests, samples, cursors, profiler output, and
  the bounded temporary Wikipedia RAG sidecar
- External durable storage: `TrainingRuns/dense-750m-16k-512/` checkpoints
- Periodic checkpoints: every three hours; a graceful stop also saves a final
  resumable checkpoint

`agentari-doctor` is read-only and does not use a package manager or network.
For a fresh disconnected checkout, build the console and tests with:

```bash
./tools/install_and_run.sh --offline --no-run
```

If the mechanical-drive corpus is not mounted, the trainer and console use
`data/training` when present, then the checked-in `examples/` corpus. Set
`AGENTARI_TRAIN_CORPUS_ROOT` and `AGENTARI_TRAIN_RUN_ROOT` to relocate those
paths without editing the source.

The doctor follows corpus symlinks and reports the compressed Wikipedia dump
separately. The trainer discovers that dump under `TrainingData/wikipedia/` and
samples bounded decompressed windows from it; it does not need an expanded copy.

`agentari-train-start` runs in the background, samples random files and byte
windows from the mechanical-drive corpus, resumes the newest checkpoint, and
writes an atomic checkpoint every three hours, plus on graceful stop. The
default worker setting (`0`)
uses usable logical CPUs minus two. Lower `--max-cpu-usage` if you want more
headroom while chatting. It also uses a 75 C sensor-aware thermal governor;
`--max-temperature 70` selects a cooler cap and `--no-thermal-control`
disables this process-local pacing. Add `--cycle-delay-ms 500` for a cooler,
quieter background pass.

Open another terminal for interaction:

```text
agentari
hello, what have you learned?
/chat Explain a small C++ loop
/train-status
/state
/save
```

Plain text is chat. `/learn TEXT` updates the hierarchical tokenizer directly;
`/chat TEXT` uses the newest byte-model checkpoint. `Ctrl-X` cancels the active
task and stays in the application. `Ctrl-C` saves and exits. The console keeps
its status header and output viewport clean by default; `--debug` or
`--logging-level 2/3` enables extra operational diagnostics.

Stop background training safely before shutting down:

```bash
agentari-train-stop
agentari-train-status
```

The durable checkpoint is under the external AgentAri storage root:

```text
/var/mnt/Storage/AI-Data/AgentAri/TrainingRuns/
```

The large corpus remains on mechanical storage at
`/var/mnt/Storage/AI-Data/AgentAri/TrainingData/`. Benchmark results are
separate and rotate under
`/var/mnt/Storage/AI-Data/AgentAri/Benchmarks/`; only two run folders are kept.

Training is resumable. Do not delete the newest `.checkpoint` while a trainer
is running. The transient sampled window, status, and log files live in
`/dev/shm` and disappear after reboot or cleanup.

This build is deliberately honest about capability. The active launcher
profile is the approximately 750M `dense-750m-16k` byte Transformer, while
smaller profiles remain available for development and smoke tests. Its
architecture includes GQA, RoPE, RMSNorm, SwiGLU, AdamW, activation
checkpointing, and a KV cache; the trainer still uses short bounded
micro-sequences by default. The 56,000-neuron hierarchical network remains a
separate tokenizer/context experiment. Neither path is a GPT-3/5-scale model
yet, so expect learning, continuation, and code-pattern experiments rather
than reliable general conversation or autonomous reasoning.
