# Automated corpus training

AgentAri has a resumable corpus trainer that samples a new source file and a
new byte window on every training cycle. The corpus root on this machine is:

```text
/var/mnt/Storage/AI-Data/AgentAri/TrainingData
```

Source selection is weighted so the thousands of conversation files do not
drown out the code shards: code receives the largest share, followed by prose,
conversation, and a smaller share for compressed dumps because decompression is
more expensive.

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
`TrainingData`. They are discovered on the next cycle; no manifest edit is
required. `.bz2`, `.gz`, and `.xz` sources are also supported. Wikipedia is
kept compressed and sampled through its decompressor so the full dump is not
copied or expanded on disk. Compressed sampling uses a bounded decompressed
skip window by default; increase it with `--compressed-skip-bytes` if broader
Wikipedia coverage is worth the extra decompression time.

For an extension not built in, add it to the project-level
`agentari-training-formats.txt`, one extension per line. The automated start
command passes this file to the trainer, and it is reread whenever the corpus
is rescanned.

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
```

The start command resumes the newest available checkpoint, samples continuously,
and writes status/log files under:

```text
/var/mnt/Storage/AI-Data/AgentAri/TrainingRuns/automated/
```

Stopping waits for a safe optimizer-update boundary. The checkpoint is kept,
so running `agentari-train-start` again resumes training rather than resetting
the model. The default cycle is small and inspectable; optional arguments can
be passed through the start command:

```bash
agentari-train-start --sample-bytes 65536 --updates-per-cycle 25 \
  --workers 0 --max-cpu-usage 85
agentari-train-status
```

Useful environment overrides are `AGENTARI_TRAIN_CORPUS_ROOT`,
`AGENTARI_TRAIN_RUN_ROOT`, `AGENTARI_TRAIN_CHECKPOINT`,
`AGENTARI_STORAGE_ROOT`, and `AGENTARI_PROJECT_ROOT`.
