# AgentAri operations and benchmark policy

This document describes the tested local workflow in the V6 source snapshot.

## Launching the applications

The PATH commands select the `build-agentari` Release binaries first:

```bash
agentari
agentari-monitor
agentari-train-start
agentari-train-stop
agentari-train-status
```

`agentari` opens the interactive console. The monitor is a separate SSH-safe
dashboard. Its controls are:

- `S`: invoke the resolved AgentAri training start launcher;
- `X`: request a cooperative training stop;
- `Q` or `Ctrl-C`: exit the monitor without stopping training.

The monitor launcher sources the same path resolver as the training commands.
It passes absolute start/stop command paths and the resolved run directory, so
it does not depend on the caller's current `PATH`. Stale `active-run.env`
records are ignored and removed. A dead trainer PID is displayed as
`stopped (stale status)` rather than as a live process.

## Storage policy

The active model checkpoint, streamed FP32 AdamW moments, status, and training
logs remain on the internal SSD under:

```text
data/local-state/AgentAri/
```

The corpus and large source datasets remain on the mechanical storage tree:

```text
/var/mnt/Storage/AI-Data/AgentAri/
```

Do not put a second copy of the active optimizer state on the mechanical drive;
it is read and rewritten many times per update.

## Benchmark retention

`agentari-benchmark` writes small run JSON and an append-only log to:

```text
/var/mnt/Storage/AI-Data/AgentAri/Benchmarks/
```

Only the newest two microbenchmark run folders are retained. The result log is
not pruned. Full model checkpoints, optimizer banks, and temporary training
clones are not benchmark artifacts and must not be left in this directory.

Training throughput results are recorded in `training-performance.jsonl`; the
record includes profile, sequence length, worker settings, token rate, update
time, memory, optimizer I/O, and thermal state.

## Current measured baseline

The restored BLAS-backed output projection was verified by the release test
suite. One isolated `dense-750m-16k` update with a 512-token window, batch 4,
one OpenBLAS thread, nine AgentAri workers, and a 90% CPU cap measured:

```text
5.465 tokens/second
374.719 seconds/update
6.24 GiB peak RSS
55.85 C maximum temperature
```

The archived V4 source does not link OpenBLAS and could not read the newer
checkpoint format. A fresh V4 run with the same nominal shape did not finish
one update in eight minutes, so it is recorded as incomplete rather than
claimed as a direct rate comparison.

These are throughput observations, not intelligence or quality measurements.
Compare future runs with the same profile, corpus, sequence length, batch,
worker counts, power mode, and optimizer storage policy.

## Offline packaging

`tools/agentari-offline-bundle` creates the source-only archive. The V6
no-libraries archive excludes vendor trees and runtime artifacts. The full
archive includes checked-in offline vendor material and available Release
artifacts, but host libc, OpenBLAS, and Vulkan loader compatibility still
depends on the target Linux installation. `tools/agentari-offline-build`
performs a disconnected CPU-only Release rebuild and test run.
