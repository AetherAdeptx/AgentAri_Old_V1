# AgentAri Performance History

This file records comparable configuration and runtime facts before destructive
training-state cleanup or major performance changes. It is intentionally a
human-readable companion to the detailed per-run status and profiler files.

## 2026-09-30 — V6 baseline before performance work

| Field | Value |
|---|---|
| Profile | `dense-750m-16k` |
| Model parameters | 747,201,920 |
| Model capacity | 16,384 tokens |
| Training window | 512 tokens |
| Micro-batch | 4 |
| Optimizer | AdamW, streamed FP32 moments |
| CPU backend | OpenBLAS, 1 thread |
| AgentAri workers | 9 |
| CPU cap | 90% |
| Thermal cap | 75 C |
| Completed updates | 118 |
| Lifetime training tokens | 52,712 |
| Last loss | 3.4615073 |
| Last token rate | 9.008 tokens/sec |
| Mean update time | 227.348 sec |
| Peak RSS | 6,300,147,712 bytes (~5.87 GiB) |
| Optimizer I/O | 6,810,434 bytes/token |
| Source count | 3,760 training / 20 validation |

The run was stopped cleanly and its logs/manifests remain in the local state
directory. The model checkpoint and optimizer banks below were removed from
the active state before the next optimization pass; their metadata is retained
here so later runs can be compared against this baseline.

## Cleanup record — 2026-09-30

Removed from the active local state and moved to the desktop Trash:

- `data/local-state/AgentAri/TrainingRuns/dense-750m-16k-512/byte-transformer-automated.checkpoint` — 8,966,434,819 bytes
- `data/local-state/AgentAri/optimizer-state/dense-750m-16k/first-moments.fp32` — 2,988,807,680 bytes
- `data/local-state/AgentAri/optimizer-state/dense-750m-16k/second-moments.fp32` — 2,988,807,680 bytes
- `data/local-state/AgentAri/optimizer-state/dense-750m-16k/first-moments.bf16` — 1,494,403,840 bytes
- `data/local-state/AgentAri/optimizer-state/dense-750m-16k/second-moments.bf16` — 1,494,403,840 bytes

Total removed from active state: 17,932,857,859 bytes (approximately 16.7 GiB).
The source corpus, run logs, manifests, profiler data, and Wikipedia RAG store
were preserved. The baseline profile remains `dense-750m-16k` with a 512-token
training window.

## Measurement rules

- Compare sustained rolling throughput, not a single fast update.
- Record model profile, training window, batch, optimizer storage, CPU/GPU
  backend, worker counts, power/thermal limits, peak RSS, VRAM, and I/O.
- Keep the portable CPU reference implementation as the correctness oracle.
- Treat loss comparisons as valid only when data mixture and token counts are
  also recorded.

## Pending accelerator implementation — 2026-10-01

The next source revision adds optional CUDA weight residency, pinned staging,
custom forward kernels, and an OpenCL fallback. No performance or correctness
result is recorded here yet: accelerator builds and tests are intentionally
deferred until the implementation pass is complete. The V6 baseline above is
the comparison point for the first controlled measurement.
