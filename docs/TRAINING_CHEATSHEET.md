# AgentAri training cheatsheet

This sheet is for the normal resumable trainer. It assumes the corpus is on
the T7 when available, but the launcher can fall back to local data and the
checked-in examples for a small offline run.

## Preflight

```bash
agentari-doctor
agentari-train-status
```

The doctor is read-only. Confirm the corpus root and free RAM before starting a
large profile. The default profile is approximately 700M parameters with a
12K model context, but the default trainer uses 256-token micro-sequences and
four sequential micro-sequences per optimizer update.

Path commands always prefer the canonical `build-agentari` Release binaries.
They never auto-select a debug or sanitizer tree just because it was built
more recently. Set `AGENTARI_BUILD_DIRECTORY` only to intentionally choose a
different Release build.

## Start, inspect, stop, resume

```bash
# Background, conservative default
agentari-train-start

# Explicit resource budget and a small inspectable cycle
agentari-train-start --workers 0 --max-cpu-usage 50 \
  --updates-per-cycle 25 --checkpoint-every-cycles 100

agentari-train-status
agentari-train-stop
agentari-monitor
```

Training defaults to a 75 C sensor-aware pacing cap. The trainer slows its
optimizer-update rate from 70 C upward and pauses at 75 C until it cools below
70 C. Change it for one run with `agentari-train-start --max-temperature 70`,
or disable it explicitly with `--no-thermal-control` when another controller
owns thermal policy. The status file reports the current sensor temperature,
thermal state, and throttle-event count.

The monitor refreshes once per second. Its color-coded vertical sections show
training state, a rolling past-hour view, CPU/RAM and process disk bandwidth,
and a sensor table with `MAX SENSOR TEMP` at the top. The rolling averages use
the actual observed duration when less than an hour has elapsed. Its `S` and
`X` keys call the normal start/stop path commands; `Q` and Ctrl-C close only
the monitor. It reads the trainer status/log files and does not change model
state by itself.

Stopping is cooperative and waits for a safe optimizer-update boundary. Run
`agentari-train-start` again to resume the newest compatible checkpoint. To
choose a profile explicitly:

```bash
AGENTARI_TRAIN_PROFILE=dense-750m-16k agentari-train-start
```

The 750M/512-token experiment has a dedicated path command so it cannot be
confused with a 12K-capacity run:

```bash
agentari-train-512
agentari-train-status
agentari-train-stop
agentari-512
```

That alias uses the `dense-750m-16k` model shape with a 512-token training
window. Runtime files, the checkpoint, and streamed optimizer moments use the
internal SSD; the T7 retains the corpus and prepared training data.

Useful environment controls include `AGENTARI_TRAIN_CORPUS_ROOT`,
`AGENTARI_TRAIN_RUN_ROOT`, `AGENTARI_TRAIN_CHECKPOINT`,
`AGENTARI_TRAIN_PROFILE`, `AGENTARI_TRAIN_INCLUDE_CURATED`,
`AGENTARI_TRAIN_INCLUDE_AGENTIC`, `AGENTARI_TRAIN_NICE`, and
`AGENTARI_TRAIN_IONICE_CLASS`. Pass `--help` to the launcher for the complete
current option list.

If `data/persistence.cfg` was written by `agentari-creator`, the launcher also
passes its selected profile, context window, attention heads, layers, width,
feed-forward width, custom-neuron ratio, preferred drive, and CPU cap to the
trainer. One-off trainer arguments are appended last and therefore override the
saved model settings. The creator's parameter count is recorded in the run
manifest as requested metadata; the trainer records the actual constructed
parameter count separately.

## Isolated in-memory smoke test

The normal trainer keeps exact FP32 AdamW moments in memory. To prove a build
can train without changing the resumable checkpoint, use a separate temporary
run directory and `--no-checkpoint`:

```bash
smoke_dir=$(mktemp -d /var/tmp/agentari-memory-smoke.XXXXXX)
timeout --signal=INT --kill-after=5s 40s \
  ./build-agentari/agentari-trainer \
  --corpus /var/mnt/T7-AI/GGUF/AgentAri-Data/TrainingData \
  --run-directory "$smoke_dir" --no-checkpoint --profile \
  --model-profile context-512 --sample-bytes 65536 \
  --windows-per-sample 64 --updates-per-cycle 2 \
  --evaluation-every-cycles 0 --max-cpu-usage 90
cat "$smoke_dir/trainer.status"
cat "$smoke_dir/profile.status"
```

`--no-checkpoint` means there is deliberately no resume state; this is for
verification only. A normal stop writes `state=stopped` and reports no
checkpoint path. Do not point a smoke test at the active training run
directory.

## Profiles

| Profile | Purpose |
| --- | --- |
| `context-512` | Fast development and smoke tests |
| `long-context` | Small 1K-context experiment |
| `ambitious` | Small multi-layer development model |
| `dense-500m-12k` | Older 0.5B/12K experiment; keep its checkpoint separate |
| `dense-500m-16k` | Older long-context experiment |
| `dense-700m-12k` | Prior 0.7B/12K experiment |
| `dense-700m-24k` | Large-context experiment; measure memory first |
| `dense-750m-16k` | Current launcher default; 750M with bounded 512-token training windows |
| `dense-1b-24k` | Experimental; not a safe default on constrained RAM |

The profile name controls model shape. It is not enough to change a context
argument around an existing checkpoint: shape mismatches must be treated as a
new run.

## Run files

Each run directory normally contains a checkpoint, `trainer.status`, log and
stdout files, source manifests, and validation-source information. The
Wikipedia retrieval sidecar is `wikipedia-rag.bin` when the sampler encounters
Wikipedia blocks. Checkpoint saves are periodic and also happen after a clean
stop; they are not written after every sample.

The current checkpoint includes model and AdamW state. The corpus sampler is
still not a complete epoch-without-replacement manifest: a resumed run can
visit data again. Treat `unique bytes visited`, source mix, and held-out loss as
the measurements to improve next.

## Reading status and loss

- `state=running` means the process is alive; inspect `pid`, cycle, update and
  source fields together.
- `total_updates` is the number of completed optimizer updates, not files.
- A zero or missing loss during an in-progress sample is not evidence of a good
  or bad model. Use completed-update loss and validation loss.
- Training loss decreasing only on the mixed corpus does not prove useful chat;
  hold out source identities and keep fixed prompts for comparison.
- Watch resident RAM, swap, update time, and checkpoint time. Lower worker or
  CPU budgets before the machine begins swapping.
- `tokens_per_second`, `updates_per_hour`, `mean_update_milliseconds`, and
  `peak_rss_bytes` are cumulative process measurements when `--profile` is
  enabled. They measure throughput, not intelligence or loss quality.

## Safe progression

1. Run a tiny profile on a known repeated sample and verify loss falls.
2. Verify generation and checkpoint-resume behavior.
3. Run a short mixed-corpus pass with validation sources excluded.
4. Record update rate, memory, loss, prompt outputs, and source coverage.
5. Only then increase model shape, sequence length, or training duration.

Raw files remain the source of truth. Curated text, RAG indexes, notes, and
summaries are derived artifacts and must retain provenance.
