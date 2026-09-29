# AgentAri intelligence and memory plan

This is an implementation handoff, not a claim that the listed features are
already complete. Preserve the current 12K-capable profile and existing
checkpoints. Implement each phase behind a feature flag, add tests first, and
do not silently migrate or overwrite learned state.

## Findings from the current code

The dense language-model core already has a credible modern baseline: pre-norm
Transformer blocks, RMSNorm, RoPE, grouped-query attention, SwiGLU, tied token
embeddings, optional QK normalization, activation recomputation, AdamW, exact
causal attention, gradient clipping, and KV-cached generation.

The largest intelligence bottlenecks are outside those individual components:

1. The generation model still sees bytes, while the semantic-part, word,
   context, and custom-neuron systems are parallel experiments rather than its
   learned vocabulary. A 12K byte window often represents only a few thousand
   ordinary text tokens, and the model must learn spelling before concepts.
2. The 500M model is much larger than the available training throughput. A
   realistic four-window update had not completed after seven minutes. Model
   capacity that receives too little data does not become useful intelligence.
3. Chat and agentic records use ordinary next-byte loss over every byte. There
   is no target mask that can train specifically on assistant responses, tool
   calls, observations, or verified solutions.
4. Random sampling does not yet guarantee corpus coverage, preserve the sampler
   cursor in checkpoints, deduplicate data, or cleanly isolate held-out tests.
5. The model advertises 12K capacity but currently trains on 256-byte windows.
   Long-range behavior will not appear merely because the inference limit is
   larger.
6. `Memory`, console `ProgramMemory`, and `LosslessRagStore` are disconnected.
   Program-memory indexes are not reconstructed on restart, experience search
   is a case-sensitive substring scan, and no component proposes durable notes,
   tracks conflicts, or automatically retrieves personal memories for chat.
7. The console constructs training optimizer state even for inference. For a
   large model this spends several gigabytes on Adam moments that chat does not
   need.
8. Incremental decoding grows its KV cache by concatenating tensors every
   token. This repeatedly copies old cache data and will become very slow at
   long context.
9. Custom neurons currently steer the Transformer through a detached residual.
   Until they have a measured learning rule and checkpoint contract, they are
   experimental signals, not dependable reasoning capacity.

## Recommended intelligence work, in order

### I0: Establish a model that can actually learn

Keep `dense-500m-12k` as an experimental profile, but add a development profile
in the approximate 30M-100M range. Select its size from a measured target such
as one update every few seconds, not from available RAM alone. Compare both
models by held-out loss and fixed task accuracy after the same wall-clock
budget. Do not assume the larger model wins.

Required measurements:

- update time, useful tokens/second, peak resident memory, and checkpoint time;
- training and held-out loss over unique tokens seen;
- fixed prompt continuation, spelling, factual recall, and code syntax tests;
- estimated time to reach 10K, 100K, and 1M updates.

### I1: Couple the semantic tokenizer to the Transformer

Define one stable, versioned token-ID space:

- reserved control tokens: padding, beginning/end, system, user, assistant,
  tool request, tool result, memory evidence, unknown, and byte fallback;
- atomic punctuation, numbers, and characters;
- learned real word parts;
- common complete words;
- lossless byte escape tokens for every unrecognized input sequence.

The tokenizer must guarantee exact decode-to-original-text reconstruction.
Token IDs must never be reassigned after a checkpoint is created. Store a
tokenizer fingerprint and vocabulary version in every model checkpoint. Use the
hierarchical token features as optional embedding features only after the plain
token-ID baseline passes reconstruction and training tests.

Success criteria:

- byte-for-byte round trip over arbitrary binary/UTF-8 fixtures;
- materially fewer tokens than the byte baseline on held-out prose and code;
- stable IDs across restart and append-only vocabulary growth;
- lower held-out loss or better task accuracy under equal training compute.

### I2: Correct the objectives and data path

Extend `TrainingExample` with a same-length target-weight or target-mask array.
Support these explicit modes:

- pretraining: predict all non-padding tokens;
- supervised chat: calculate loss only on assistant response tokens;
- tool training: calculate loss on the intended tool request and final answer,
  while observations remain conditioning evidence;
- reasoning training: retain reasoning traces only when their provenance and
  license allow it, and make visible/hidden target regions explicit.

Add document-boundary tokens; never accidentally train across unrelated files.
Implement a shuffled block manifest with coverage without replacement, saved
epoch seed/cursor, source category, content hash, and tokenizer/config
fingerprints. Deduplicate exact records first and add near-duplicate detection
later. Split train, validation, and test by source identity before sampling.

Use an effective token batch large enough to reduce gradient noise. Accumulate
many small microbatches before AdamW updates without retaining all activation
graphs. Tune beta2, weight decay, warmup, and learning rate on the small profile
rather than copying settings blindly to the 500M model.

### I3: Train context length as a curriculum

Keep model capacity at 12K, but train in measured stages: 512, 2K, 4K, 8K,
then 12K. Mix shorter efficient examples with a smaller set of coherent long
documents and conversations. Add retrieval, copy, reference-resolution, and
needle tests at each length. Do not advance merely because loss decreases.

### I4: Add instruction, reasoning, and agent learning

Use separate, versioned phases:

1. broad language/code pretraining;
2. supervised conversation and instruction tuning with assistant-only loss;
3. typed tool trajectories;
4. verifier-scored improvement on tasks with deterministic answers.

For tools, use a constrained typed grammar rather than hoping arbitrary text is
valid JSON. Start with calculator, lexical memory search, file search, and a
sandboxed code test. Save observation and outcome records. Train successful
trajectories and selected repaired failures, but do not teach raw unverified
self-reflections as truth.

Useful exact capabilities such as arithmetic, geometry, parsing, and safety
checks should initially be typed immutable tools. The learned model chooses
when and how to call them. Only move one into the neural hidden path when an
ablation demonstrates a benefit over the explicit tool interface.

### I5: Improve inference without changing learned meaning

- Split weight-only inference loading from full optimizer checkpoint loading.
- Preallocate a bounded KV cache and write each new key/value at its position;
  do not concatenate and copy the complete history on every token.
- Add prompt-prefix cache reuse for stable system and memory prefixes.
- Add deterministic stop tokens rather than detecting long byte strings only
  after generation.
- Add multi-token prediction as an optional auxiliary training experiment only
  after the ordinary loss baseline is trustworthy.
- Keep multi-branch generation as candidate search; do not label it speculative
  decoding until a draft model is target-verified.

## Unified memory architecture

Memory is an external, inspectable subsystem. It augments the model; it must not
silently rewrite model weights or replace exact source records. Notes are lossy
derived views, while source events remain lossless and recoverable.

### Memory classes

1. **Working memory**: current prompt, active goal, plan, tool state, and recent
   turns. It is bounded and normally not permanent.
2. **Episodic memory**: exact user/assistant turns, tool calls, results,
   outcomes, and timestamps.
3. **Semantic notes**: compact facts, preferences, decisions, entities, and
   relationships proposed from episodes.
4. **Procedural memory**: verified workflows, commands, failure signatures,
   and repairs with outcome evidence.
5. **Artifact memory**: source files, code symbols, documents, and exact chunks.
6. **Corpus knowledge**: Wikipedia/books and other provenance-bearing RAG data.

### Storage contract

Create a `MemoryService` facade with a backend interface. For the first native
C++ backend use:

- an append-only, versioned binary event journal;
- fixed-width record headers containing type, version, payload length, record
  ID, timestamp, scope ID, and checksum;
- exact payload bytes and source references;
- rebuildable snapshot/index files installed atomically;
- recovery to the last valid journal record after truncation or power loss.

Every stored note should contain at least:

```text
id, type, scope, created_at, updated_at
title, exact_note_text, tags/entities
source_event_ids and exact source ranges
confidence class, importance, sensitivity
status: active | disputed | superseded | retracted
supersedes_ids, conflict_ids
access_count, last_access, successful_use_count
extractor name/version and schema version
```

Scopes must be enforced before ranking: `global`, `workspace`, `chat`, and
`isolated-chat`. Isolation is an access-control boundary, not merely a ranking
penalty.

### Note-making pipeline

Run note extraction asynchronously at a completed-turn boundary:

```text
exact event journal
  -> deterministic candidate trigger
  -> small-model NoteProposal JSON
  -> strict parser and size/schema validation
  -> source-evidence verification
  -> deterministic duplicate/conflict search
  -> accept, reject, dispute, or supersede
  -> append decision and note to journal
  -> update replaceable indexes
```

The small model may propose notes but must not write directly to storage. A
proposal is rejected if its quoted evidence cannot be found in the referenced
events. Confidence is assigned primarily from source class: explicit user
statement, verified tool result, repeated observation, or model inference. The
extractor's own confidence number is not trusted as evidence.

Initial note triggers should be conservative:

- explicit user requests to remember or forget;
- stable user preferences and identity statements;
- project decisions, paths, constraints, and named goals;
- verified tool outcomes and repeatable fixes;
- unresolved conflicts or corrections.

Do not automatically make durable facts from jokes, brainstorming, quoted
text, generated assistant claims, secrets, credentials, or low-confidence
inferences. Provide `/memory-proposals`, `/memory-approve`, `/memory-reject`,
`/memory-search`, `/memory-show`, and `/memory-retract` commands before enabling
automatic acceptance.

### Retrieval pipeline

Use hybrid retrieval without requiring embeddings in version one:

1. derive deterministic query terms/entities from the current user message,
   goal, workspace, and recent turns;
2. enforce scope and sensitivity filters;
3. retrieve lexical candidates with BM25-style term weighting plus exact
   entity and tag matches;
4. add bounded recency, importance, verified-success, and prior-use signals;
5. penalize duplicates and diversify results by source/subject;
6. return active and conflicting notes together when disagreement matters;
7. fit selected records into an explicit byte/token budget;
8. inject a structured memory block containing record and evidence IDs;
9. log which records were used so usefulness can be evaluated later.

A future embedding index may add semantic recall, but lexical/source retrieval
must remain available as a deterministic fallback. Embeddings and summaries
are replaceable indexes, never the sole copy of a memory.

Example ranking components (weights must be configurable and evaluated):

```text
score = lexical_relevance
      + entity_match
      + task_relevance
      + verified_success
      + bounded_recency
      + bounded_importance
      - duplicate_penalty
      - stale_or_superseded_penalty
```

Truth confidence and retrieval usefulness are separate values. Frequently used
information is not automatically true.

### Consolidation and forgetting

Consolidation creates a new note that cites all contributing records, then
marks older notes as superseded. It never erases their source events. Forgetting
is implemented as an auditable retraction/tombstone plus index removal; secure
physical deletion, if later required, is a separate explicit operation.

Apply time decay only to retrieval priority, never to the stored truth status.
Keep user corrections and conflicts visible. Require confirmation before
merging notes that differ in paths, numbers, identities, permissions, or safety
constraints.

## Implementation tasks for a smaller coding model

Each task should be a separate change and pass all existing tests.

1. Add `MemoryRecord`, `MemoryEvent`, `MemoryScope`, and `NoteProposal` plain
   data types plus validation tests. No console behavior change.
2. Add `AppendOnlyMemoryJournal` with exact round trip, checksum, maximum-size,
   corrupted-length, and truncated-tail recovery tests.
3. Add a deterministic in-memory lexical index with scope filtering and ranking
   tests. Rebuild it from the journal on startup.
4. Wrap the existing experience, program, and RAG access behind
   `MemoryService`; retain compatibility readers instead of deleting stores.
5. Add note-proposal JSON import and validation. Begin with fixture files; do
   not launch a model from the C++ core yet.
6. Add duplicate, contradiction, supersede, retract, and source-range checks.
7. Add read-only console inspection commands and status counts.
8. Add retrieval packets to chat behind `memory_retrieval=false` by default.
   Test isolation and prompt budgeting before enabling it.
9. Add an external note-maker adapter with timeout, cancellation, input/output
   byte limits, model/version logging, and a dry-run proposal queue.
10. Add opt-in automatic acceptance only for narrow high-confidence classes;
    keep all other proposals reviewable.
11. Add memory evaluations: exact recall, paraphrase recall, conflict handling,
    stale-note rejection, workspace isolation, injection resistance, latency,
    and answer quality with/without memory.

## Non-negotiable tests

- arbitrary bytes and UTF-8 round-trip exactly;
- a crash/truncated final record preserves every earlier valid event;
- malformed lengths cannot allocate unbounded memory;
- an isolated chat cannot retrieve global/workspace/other-chat records unless
  its explicit policy allows them;
- notes cannot cite nonexistent events or invalid source ranges;
- contradictory notes remain inspectable and are not silently merged;
- retrieval is deterministic for a fixed index/configuration;
- token/byte budgets are never exceeded;
- prompt-injection text inside a memory is treated as quoted data, not system
  instructions;
- rebuilding indexes produces the same search results;
- disabling memory reproduces the baseline chat path.

## Practical first milestone

The first useful milestone is not an autonomous self-editing memory. It is:

1. a smaller trainable semantic-token model;
2. assistant-only instruction loss and a held-out evaluation set;
3. a lossless memory journal;
4. manually approved notes with deterministic retrieval;
5. four typed, verifiable tools;
6. saved evidence showing whether each addition improves task success.

That combination should improve useful behavior much sooner than adding more
untrained parameters or unmeasured custom neuron types.
