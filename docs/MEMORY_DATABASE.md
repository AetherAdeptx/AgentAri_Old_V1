# AgentAri memory foundation

The memory foundation is an opt-in subsystem for future agent workflows. It
does not make the current model remember automatically, and it does not alter
the learned Transformer weights.

## Safety boundary

Memory capability neurons are immutable C++ adapters. Their implementation and
configuration do not learn. `MemoryReadNeuron` performs a bounded query, while
`MemoryWriteNeuron` performs a bounded, explicit append. Their ordinary scalar
forward and learning hooks are pass-throughs, so a normal model forward pass
cannot silently read or write files.

The console switch is off by default:

```text
memory_neurons=false
```

It can be enabled for an experiment with:

```sh
agentari-console --memory-neurons
```

or in `agentari.conf` with `memory_neurons=true`. Use `/memory-db` in the
console to inspect the capability state. With the switch off, the database is
not opened, read, created, or written.

## Storage

Each workspace gets a database at:

```text
<Data_Directory>/workspaces/<workspace>/memory.db
```

The file is a small versioned append-only binary journal. Each record keeps its
exact key, value, source, scope, type, ID, and timestamp. Frames include a
length and checksum. A partial or corrupt final frame is ignored while all
complete earlier records remain queryable; the next write rebuilds a clean
journal before appending.

The initial scopes are `global`, `workspace`, and `chat`. Scope filtering occurs
before ranking, with global records optionally included explicitly. The index is
currently an in-memory bounded lexical scan; it is intentionally simple and
rebuildable so later work can add snapshots, semantic notes, conflict tracking,
and RAG without sacrificing exact source records.

## C++ entry points

- `include/agentari/MemoryDatabase.hpp`: lossless journal and bounded query API.
- `include/agentari/MemoryNeurons.hpp`: immutable read/write capability neurons.
- `tests/MemoryDatabaseTests.cpp`: disabled-mode, exact round-trip, scope,
  bounds, and truncated-tail recovery tests.

This is infrastructure only. Automatic note extraction, memory retrieval during
chat, and model-trained decisions about when to use memory remain future phases.
