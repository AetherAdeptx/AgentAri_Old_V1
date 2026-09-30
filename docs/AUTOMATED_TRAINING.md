# Automated corpus training

AgentAri has a resumable corpus trainer that samples a new source file and a
new byte window on every training cycle. The corpus root on this machine is:

```text
/var/mnt/Storage/AI-Data/AgentAri/TrainingData
```

When the T7 is mounted and verified, the launcher uses this copy instead:

```text
/var/mnt/T7-AI/GGUF/AgentAri-Data/TrainingData
```

The internal copy remains as a rollback. The T7's top level is root-owned, so
this user-owned subdirectory avoids a broad ownership change. Set
`AGENTARI_STORAGE_ROOT`, `AGENTARI_T7_STORAGE_ROOT`, or
`AGENTARI_TRAIN_CORPUS_ROOT` to choose a different location explicitly.

Source selection is weighted toward `.cha` conversation data so the model sees
turn-like language most often. The current mix is conversation 60%, Wikipedia
and other compressed sources 20%, code 10%, and prose 10%. This is an input
mix, not an instruction-tuning substitute.

It is organized without duplicating the large source files:

```text
TrainingData/
  books/fiction/
  books/science/
  books/computing/
  other/conversations/
  other/dictionaries/
  code/the-vault/
  wikipedia/
```

Add new `.txt`, `.text`, `.md`, `.markdown`, `.html`, `.htm`, `.xml`, `.json`,
`.jsonl`, `.csv`, `.tsv`, `.log`, `.cha`, `.yaml`, `.yml`, `.c`, `.h`, `.cpp`,
`.hpp`, `.cc`, `.py`, `.rs`, `.go`, `.java`, `.js`, `.ts`, `.sh`, `.lua`, `.rb`,
`.sql`, `.asm`, `.cmake`, `.toml`, and other common source files anywhere under
`TrainingData`. They are discovered after a trainer restart; no manifest edit
is required. `.bz2`, `.gz`, and `.xz` sources are also supported. Wikipedia is
kept compressed and streamed through one persistent decompressor so the full
dump is not copied or expanded on disk. Its byte cursor is saved in the run
directory and resumes after a safe trainer restart; it advances sequentially
through the complete decompressed dump before wrapping to the beginning.

Run `agentari-doctor` before a long pass. It follows the Wikipedia file link
and reports the number of compressed Wikipedia sources separately from the
general corpus count, which makes it easy to catch an unmounted data drive.

For an extension not built in, add it to the project-level
`agentari-training-formats.txt`, one extension per line. The automated start
command passes this file to the trainer. Sources are snapshotted at startup,
so restart the trainer after adding corpus files or extensions.

The downloaded multilingual code slice is documented in
[`CODE_CORPUS.md`](CODE_CORPUS.md). Its raw parquet files stay under the
mechanical-drive corpus archive; `agentari-code-corpus-prepare` creates the
plain text view used by the sampler and preserves per-record license metadata
in each record header.

## Control commands

```bash
agentari-train-start
agentari-train-status
agentari-train-stop
agentari-t7-sync --inventory
agentari-t7-sync --sync
```

`agentari-t7-sync --sync` is resumable and follows the source symlinks so the
T7 copy is self-contained. It keeps the internal source, uses low CPU/I/O
priority, writes an inventory, and only creates the T7 ready marker after the
training file count matches. If the T7 reports filesystem errors, repair it
while unmounted before rerunning the sync command.

The start command defaults to the approximately 700M `dense-700m-12k` profile, resumes the
checkpoint in that profile's own run directory (or an explicit
`AGENTARI_TRAIN_CHECKPOINT`), samples continuously, and writes
status/log files under the active storage root:

```text
/var/mnt/T7-AI/GGUF/AgentAri-Data/TrainingRuns/dense-700m-12k/
```

Stopping waits for a safe optimizer-update boundary. The checkpoint is kept,
so running `agentari-train-start` again resumes training rather than resetting
the model. For unattended background operation the launcher also defaults to
`nice 19`, idle I/O priority (`ionice -c 3`), automatic workers (logical CPUs
minus two), a 50% worker budget, four sequential 256-token micro-sequences per
optimizer update, asynchronous one-sample prefetch, a checkpoint every 100
cycles, and a one-second cycle
pause. These reduce contention but
are not a hard temperature or wattage limiter. Override them with explicit
trainer arguments, or configure `AGENTARI_TRAIN_NICE`,
`AGENTARI_TRAIN_IONICE_CLASS`, and the `AGENTARI_TRAIN_DEFAULT_*` variables.
When present, the launcher also includes the clean `CuratedData/chat` view and
prepared `AgenticData/**/agentic-train.txt` trajectories. The scheduler gives
agentic examples their own bucket instead of letting two prepared files vanish
among thousands of ordinary conversation files. Set
`AGENTARI_TRAIN_INCLUDE_CURATED=0` or `AGENTARI_TRAIN_INCLUDE_AGENTIC=0` for a
controlled ablation run.
The default cycle is small and inspectable; optional arguments can be passed
through the start command:

```bash
agentari-train-start --sample-bytes 256 --updates-per-cycle 1 \
  --checkpoint-every-cycles 100 \
  --workers 0 --max-cpu-usage 85
agentari-train-status
```

Each run writes `run-manifest.txt`, `training-sources.txt`, and
`validation-sources.txt`. Paths containing `/validation/`, `/valid/`, `/test/`,
`/eval/`, or `/evaluation/` are excluded from training and used only for a
periodic held-out loss measurement. The current `validation_loss` appears in
`agentari-train-status`; `-1` means no evaluation was performed that cycle.
For repeatable experiments, pass a seed and keep a profile/run directory pair
together:

```bash
AGENTARI_TRAIN_PROFILE=long-context \
AGENTARI_TRAIN_RUN_ROOT=/var/mnt/Storage/AI-Data/AgentAri/TrainingRuns/long-context \
agentari-train-start --seed 424242 --evaluation-every-cycles 100
```

The `agentari-train-512` and `agentari-512` aliases select the dedicated
750M model shape with a 512-token training window. Training data is read from
the T7 while model and runtime state are kept on the internal SSD.

Useful environment overrides are `AGENTARI_TRAIN_CORPUS_ROOT`,
`AGENTARI_TRAIN_RUN_ROOT`, `AGENTARI_TRAIN_CHECKPOINT`,
`AGENTARI_TRAIN_PROFILE`, `AGENTARI_STORAGE_ROOT`, and
`AGENTARI_PROJECT_ROOT`. The launcher prefers a mounted T7, but does not
require its marker file. If the T7 is unavailable it falls back to internal
AgentAri storage and then the checked-in examples. Set
`AGENTARI_TRAIN_REQUIRE_T7=1` only when you deliberately want strict T7-only
behavior.

Checkpoint V2 stores FP32 values as four-byte little-endian data and streams
model/optimizer tensors during save and load. V1 checkpoints remain readable.
For the dense profiles, checkpointing is intentionally periodic and always
occurs again after a graceful stop rather than after every sample. A checkpoint
stores model and optimizer state; it does not yet store a complete
without-replacement corpus cursor.

Each sampled Wikipedia block is also appended losslessly to
`wikipedia-rag.bin` with its original archive path and decompressed byte offset.
The console's `/rag QUERY` command searches this local index, and relevant
excerpts are automatically added to chat prompts. The RAG index grows as the
sequential Wikipedia sampler reaches new blocks; it does not pretend the whole
25 GB archive is indexed immediately.

The sampled bytes remain in memory through window construction; normal runs
no longer write and reread `sample.bin`. Pass `--persist-samples` only when an
exact latest-sample artifact is useful for debugging or reproduction. Pass
`--profile` for cumulative hot-path counters and throughput fields in
`trainer.status` plus the detailed `profile.status` report. See
[`OPTIMIZATION.md`](OPTIMIZATION.md).
