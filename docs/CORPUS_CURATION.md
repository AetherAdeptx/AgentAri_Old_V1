# Local corpus curation

AgentAri now has a reversible curation pass for turning raw sources into
trainer-friendly copies. It never edits or deletes the originals.

The first complete deterministic chat pass is already available on the
mechanical drive:

```text
/var/mnt/Storage/AI-Data/AgentAri/CuratedData/chat/
```

It contains 1,861 normalized CABNC transcripts and 234,199 speaker records.
Each record uses a stable marker such as `<speaker:GIL>`, removes transcript
timecodes and empty annotations, and keeps the source path and optional
SHA-256 hash in `manifest.jsonl`.

Run the local command again when new data is attached:

```bash
agentari-curate-corpus --category chat --hash \
  --output-root /var/mnt/Storage/AI-Data/AgentAri/CuratedData/chat
```

The deterministic categories are `chat`, `prose`, `code`, and `reference`:

```bash
agentari-curate-corpus --category all --hash \
  --output-root /var/mnt/Storage/AI-Data/AgentAri/CuratedData/all
```

The optional frozen sub-1B labeling stage is deliberately opt-in. Nothing is
downloaded automatically. After the model drive is mounted and its local
runtime is available, supply an already-registered model:

```bash
agentari-curate-corpus --category all --ollama-model MODEL_NAME \
  --max-llm-files 200 \
  --output-root /var/mnt/Storage/AI-Data/AgentAri/CuratedData/labeled
```

Use `--resume` with the same output directory to append progress safely after
an interruption. Completed labels are skipped and failed labels are retried:

```bash
agentari-curate-corpus --category chat --resume \
  --ollama-model qwen3:0.6b-q8 --max-llm-files 100000 \
  --ollama-host http://127.0.0.1:11438 \
  --output-root /var/mnt/Storage/AI-Data/AgentAri/CuratedData/qwen06-chat
```

For a model served by another machine, add `--ollama-host`; the script still
verifies that the reported parameter count is below one billion. The model
only labels category, language, quality, and keep/reject status. It does not
rewrite source text, checkpoints, or AgentAri weights. Label failures leave
the deterministic category in place and are recorded in the manifest.

To test the curated chat copy with a separate training run, do not replace the
current mixed-corpus checkpoint. Point a new run directory at it explicitly:

```bash
AGENTARI_TRAIN_CORPUS_ROOT=/var/mnt/Storage/AI-Data/AgentAri/CuratedData/chat \
AGENTARI_TRAIN_RUN_ROOT=/var/mnt/Storage/AI-Data/AgentAri/TrainingRuns/chat-curated-512 \
AGENTARI_TRAIN_PROFILE=context-512 agentari-train-start
```

The trainer ignores curation metadata files and recognizes the curated
`chat/` path as conversational data for source weighting.
