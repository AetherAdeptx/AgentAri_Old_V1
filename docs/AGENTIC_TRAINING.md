# Agentic tool-use training

AgentAri keeps tool-use trajectories separate from ordinary prose and chat
corpora. Hermes trajectories are preserved as source records and converted
into two derived files:

```text
agentic-trajectories.jsonl   canonical JSONL with source conversations
agentic-train.txt            ChatML/Hermes-style text for the byte trainer
manifest.jsonl               provenance and tool-use metrics
summary.json                 counts and filtering settings
```

Prepare local Hermes trajectory files with:

```bash
agentari-prepare-hermes-trajectories \
  /path/to/trajectory_samples.jsonl \
  --require-tool-use \
  --output-root /var/mnt/Storage/AI-Data/AgentAri/AgenticData/hermes-v1
```

The converter accepts Hermes `conversations` records using `human`, `gpt`,
and `tool` turns. It maps them to `user`, `assistant`, and `tool`, preserves
the original conversation, normalizes Hermes reasoning-scratchpad tags to
`<think>`, and validates tool-call JSON without executing anything.

The current AgentAri model can consume `agentic-train.txt` as ordinary UTF-8
training text. A future instruction-tuning path can use the canonical JSONL
directly. The included `data/agentic-tool-schema.json` is a starting registry
for a controller; it is not an unrestricted shell interface.

Keep tool trajectories separate from the raw corpus. A useful trajectory has
the complete loop:

```text
goal → assistant plan → tool call → tool result → verified final answer
```

Only verified, completed trajectories should be promoted into a training run.

A small offline seed package is currently staged at
`/var/mnt/Storage/AI-Data/AgentAri/AgenticData/hermes-v1-seed`. It contains
one verified smoke trajectory plus five unexecuted Hermes task prompts. The
prompts are retained as a task bank, not counted as training demonstrations.
Failed sessions remain valuable evaluation data but should not be treated as
successful demonstrations.

## Downloaded Hermes seed data

The official Apache-2.0 `NousResearch/hermes-function-calling-v1` release is
stored on the mechanical drive at:

```text
/var/mnt/Storage/AI-Data/AgentAri/AgenticData/raw/hermes-function-calling-v1
```

It contains 11,578 source records and is about 64 MiB. The derived outputs are
split into two packages:

```text
hermes-function-calling-v1/                 6,524 valid tool-call records
hermes-function-calling-v1-verified-loops/  5,434 records with tool results
```

The first package is useful for learning call syntax, while the verified-loop
package is the better starting point for agent behavior because it contains a
tool-call/tool-result interaction. The source release contains no normalized
`<think>` reasoning blocks, so it should not be described as a reasoning-trace
dataset. It is a function-calling seed, not a complete AgentAri training set.

The raw files and the source README are retained; the derived files are
lossless structural conversions and do not execute any tools.
