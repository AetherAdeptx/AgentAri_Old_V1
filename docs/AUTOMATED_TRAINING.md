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

The start command defaults to the approximately 750M `dense-750m-16k` profile, resumes the
checkpoint in that profile's own run directory (or an explicit
`AGENTARI_TRAIN_CHECKPOINT`), samples continuously, and writes
volatile status/log files under the tmpfs run root, with the durable checkpoint
under external AgentAri storage:

```text
/dev/shm/agentari-$UID/dense-750m-16k-512/
```

Stopping waits for a safe optimizer-update boundary. The checkpoint is kept,
so running `agentari-train-start` again resumes training rather than resetting
the model. For unattended background operation the launcher also defaults to
`nice 19`, idle I/O priority (`ionice -c 3`), automatic workers (logical CPUs
minus two), a 90% worker budget, bounded 512-token windows for the 750M
profile, asynchronous one-sample prefetch, a checkpoint every three hours, and a one-second cycle
pause. These reduce contention but
use a sensor-aware 75 C thermal pacing policy by default; this is not a hardware
power or fan-control limit. Override it with explicit
trainer arguments, or configure `AGENTARI_TRAIN_NICE`,
`AGENTARI_TRAIN_IONICE_CLASS`, and the `AGENTARI_TRAIN_DEFAULT_*` variables.
The governor polls Linux thermal and hwmon sensors between optimizer updates.
It adds a bounded duty-cycle delay in the 70--75 C warm band and pauses at
75 C until the maximum sensor falls below 70 C. Use
`--max-temperature 70` to choose a cooler cap, or
`--no-thermal-control` only when an external thermal controller is already in
charge. If no readable sensor is exposed, the run records
`thermal_state=sensor-unavailable` and continues without pretending that the
limit is enforced.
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
  --checkpoint-interval-seconds 10800 \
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
external storage while transient model-run files use tmpfs and only periodic
checkpoints are kept durably.

Useful environment overrides are `AGENTARI_TRAIN_CORPUS_ROOT`,
`AGENTARI_TRAIN_RUN_ROOT`, `AGENTARI_TRAIN_CHECKPOINT`,
`AGENTARI_TRAIN_PROFILE`, `AGENTARI_STORAGE_ROOT`, and
`AGENTARI_PROJECT_ROOT`. The launcher prefers a mounted T7, but does not
require its marker file. If the T7 is unavailable it falls back to internal
AgentAri storage and then the checked-in examples. Set
`AGENTARI_TRAIN_REQUIRE_T7=1` only when you deliberately want strict T7-only
behavior.

Checkpoint V3 stores FP32 values as four-byte little-endian data and streams
model/optimizer tensors during save and load. It also binds AdamW and
update-based schedule hyperparameters to the moment state and persists the
lifetime training-token count for the checkpoint lineage. V1 and V2
checkpoints remain readable; their lifetime-token count begins at zero when
they are upgraded by a new save. For the dense profiles, checkpointing is
intentionally periodic and always occurs again after a graceful stop rather
than after every sample. A checkpoint stores model and optimizer state; it
does not yet store a complete without-replacement corpus cursor.

If streamed AdamW I/O fails after it has begun changing a parameter or moment,
the live optimizer becomes fail-stop: training and checkpoint saves are blocked
until a known-good checkpoint is loaded. This avoids silently continuing from
a partially applied update.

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
### Performance storage layout

Keep the corpus and durable checkpoints on the T7 or bulk drive, but keep the
exact streamed AdamW moment files on the local NVMe drive.  The launcher now
does this automatically when its local state filesystem has at least 12 GiB
free.  Override it only when necessary:

```bash
AGENTARI_TRAIN_OPTIMIZER_STATE_DIRECTORY=/path/on/fast-storage agentari-train-start
```

The moment files are a recoverable cache: a normal checkpoint reload rebuilds
them exactly.  They are not part of the source corpus and should not be copied
into project archives.

When an existing compatible checkpoint is found under
`/var/mnt/Storage/AI-Data/AgentAri/TrainingRuns/`, the launcher preserves that
run directory even if the T7 is currently mounted. This prevents an accidental
fresh model; the T7 remains the preferred corpus source.
