# Optimization and profiling

The portable C++/FP32 implementation remains AgentAri's reference path. The
current optimization pass preserves model dimensions, context policy, AdamW
state, checkpoint format, and training arithmetic apart from bounded FP32
SIMD reassociation.

Implemented hot-path changes:

- RoPE inverse frequencies and FP32 sine/cosine coefficients are precomputed
  once and shared across every compatible transformer layer. Forward,
  backward, and incremental decoding use the same immutable table.
- RMSNorm operates on the final dimension of any contiguous tensor rank. Q/K
  normalization therefore no longer copies rank-4 tensors into rank 2 and
  back.
- Attention uses AVX2/FMA dot/scale/add helpers when the CPU supports them.
  Backward reuses the forward maximum and inverse denominator and uses
  `dO dot O`, avoiding repeated score traversals without storing an
  `O(sequence^2)` probability matrix.
- The corpus trainer passes its prepared byte span directly to the language
  model. `sample.bin` is written only with `--persist-samples`.
- Checked size arithmetic is performed at tensor/kernel boundaries; inner
  loops continue to use already-validated offsets.
- When installed, OpenBLAS handles CPU FP32 matrix products and their two
  backward products. The prior AVX2 tiled implementation remains the fallback
  for builds without OpenBLAS.
- Streamed FP32 AdamW state uses two contiguous moment files. The update path
  validates each loaded shard and fail-stops on post-mutation failures, which
  removes the former redundant full state preflight while preserving safe
  checkpoint recovery.

Profiling is off by default. Enable it on a bounded trainer run with:

```bash
./build-agentari/agentari-trainer --profile --no-checkpoint \
  --corpus examples --run-directory /tmp/agentari-profile \
  --model-profile legacy --sample-bytes 512 --windows-per-sample 1 \
  --updates-per-cycle 1 --cycle-delay-ms 0
```

Stop the run normally after one or more updates. `trainer.status` reports total
training tokens, tokens/second, updates/hour, mean update time, and peak RSS.
`profile.status` contains calls, nanoseconds, and byte counts for each
instrumented operation. These counters are process-local and cumulative from
startup.

Portable release builds remain the default. A local host-tuned release can be
built without `-ffast-math` using:

```bash
cmake -S . -B build-native -DCMAKE_BUILD_TYPE=Release \
  -DAGENTARI_NATIVE_OPTIMIZED=ON -DAGENTARI_ENABLE_IPO=ON
cmake --build build-native --parallel
ctest --test-dir build-native --output-on-failure
```

Do not distribute a native binary as a portable build: it may contain
instructions unavailable on another CPU. The source and default build remain
cross-machine portable.

OpenBLAS is enabled by default and auto-detected. It is used in the local
Release build when `/usr/lib64/libopenblaso.so.0` is present; no CUDA
dependency is required. The offline CPU build explicitly disables it. The
trainer records `cpu_blas=openblas` in its next run manifest.
Automatic startup keeps OpenBLAS at one thread to avoid oversubscription;
explicit `--openblas-workers N` selects the BLAS thread count for a controlled
tuning run. This is independent of the AgentAri worker-pool `--workers N`
setting.

## Optimizer residency and accumulation

The trainer exposes three AdamW residency policies through the launcher:

- `AGENTARI_TRAIN_OPTIMIZER_MODE=ram` keeps both exact FP32 moment banks in
  system memory and avoids optimizer-state disk traffic.
- `AGENTARI_TRAIN_OPTIMIZER_MODE=streamed` keeps exact FP32 moments in the
  run's optimizer-state directory. This is the low-RAM fallback and remains
  lossless.
- `AGENTARI_TRAIN_OPTIMIZER_MODE=bf16` streams quantized moments. It is an
  explicit lossy experiment and is not selected by the default `auto` policy.

The launcher now defaults to `ram` so normal long runs do not rewrite optimizer
state to an SSD. `auto` remains available when a host-specific safety threshold
is desired; otherwise large profiles use streamed FP32 state. Override the
threshold with `AGENTARI_TRAIN_RAM_OPTIMIZER_MIN_GIB`.
The old `AGENTARI_TRAIN_STREAM_OPTIMIZER_STATE=1` switch remains supported.

`--batch-size N` and its clearer alias `--gradient-accumulation N` process N
windows before one AdamW update. Gradients are averaged in FP32, then clipped
and applied once, so the effective learned sample grows while optimizer work
and streamed moment sweeps occur less often. The baseline remains unchanged at
the existing profile batch size; this is an explicit experiment rather than a
silent behavior change. Run manifests record both fields.

The normal launcher disables cycle-count checkpoints and saves a checkpoint
every 10,800 seconds (three hours), plus one on a graceful stop. It places
live status, logs, profiling output, sample snapshots, cursors, and temporary
RAG data in `/dev/shm`, while the corpus remains read-only external storage
and only the durable checkpoint is written persistently. Override with
`AGENTARI_TRAIN_DEFAULT_CHECKPOINT_SECONDS`, `--checkpoint-interval-seconds`,
or `--checkpoint-every-cycles`.

The trainer log is a tail-preserving 1 MiB ring-style file. Background stdout
capture defaults to `/dev/null`; enable temporary diagnostic capture with
`AGENTARI_TRAIN_CAPTURE_STDOUT=1` when investigating a startup failure.
Temporary Wikipedia RAG is capped at 64 MiB and is discarded with the tmpfs
run directory.

## Optional accelerator backends

When the CUDA toolkit and cuBLAS are available at configure time, the Release
build includes `agentari-kernels-cuda`. Select it explicitly with
`--tensor-backend cuda`, or set `AGENTARI_TRAIN_TENSOR_BACKEND=cuda`. The
backend maps FP32 forward GEMM plus the two autograd backward GEMMs to cuBLAS
and keeps reusable device scratch allocations between calls. Frequently reused
right-hand parameter matrices may stay in a bounded least-recently-used VRAM
cache. AdamW and checkpoint loading explicitly invalidate a cached host
parameter after mutation, so its next operation refreshes the device copy.

CUDA transfers use a non-blocking stream and two pinned host staging slots.
The tensor graph still synchronizes before a host-visible result, so this is
safe reusable/double-buffer-ready plumbing rather than a claim of overlap
across the entire graph. CUDA custom kernels cover equal-shape elementwise
operations, RMSNorm, SwiGLU, RoPE, and inference-only attention; training
attention keeps the exact CPU backward path until a separately validated GPU
backward kernel exists. Unsupported or failed device work falls back to CPU.

The model graph is not entirely GPU-resident: host-owned tensor storage,
activations, and autograd gradients remain the source of truth. Reusable CUDA
workspace and parameter caching reduce repeated allocation and weight copies,
but do not change model precision, optimizer behavior, or checkpoint format.
CPU/OpenBLAS remains the default for the 750M baseline until a measured run
proves an accelerator helps. `--tensor-backend auto` tries CUDA, then Vulkan,
then OpenCL; use `cpu` for a strict portable/reference run. Disable CUDA
discovery with `-DAGENTARI_ENABLE_CUDA=OFF`.

`agentari-kernels-opencl` is an optional OpenCL 1.2 fallback. It exposes
portable FP32 matmul and elementwise kernels on compatible devices. It does
not share CUDA's residency cache and is selected only after CUDA and Vulkan
fail to initialize. Disable it with `-DAGENTARI_ENABLE_OPENCL=OFF` when
building an intentionally CPU-only bundle.

The pure C++ CPU GEMM and OpenBLAS implementation remain the correctness
reference. A future GPU-resident autograd graph, attention backward, and
cross-operation event scheduling should be added behind this boundary, one
measured operation at a time.

`agentari-benchmark --iterations 3` emits machine-readable JSON for compact
GEMM, attention, RMSNorm, and RoPE kernels. Keep the JSON when comparing code
changes; a microbenchmark improvement is not sufficient unless the profiled
end-to-end trainer also improves.

`agentari-benchmark` is a path command once
`tools/install_and_run.sh --install-path-commands` has been run. It chooses
the canonical `build-agentari` Release executable (or another Release fallback)
without changing checkpoints or training state. Debug/sanitizer test builds
must be selected explicitly with `AGENTARI_BUILD_DIRECTORY`.

Benchmark storage is separate from model storage. The launcher writes compact
JSON results and an append-only log under
`/var/mnt/Storage/AI-Data/AgentAri/Benchmarks/`, retaining only the newest two
run directories. Do not use a benchmark clone as a training checkpoint or
leave streamed optimizer banks in the benchmark directory.

The monitor and PATH launchers also use the Release build by default. The
monitor's `S` and `X` controls invoke the resolved absolute training launchers,
and stale trainer-control records are treated as stopped rather than live.

## Reference in-memory smoke run

The current source was smoke-tested with the `context-512` profile, direct
in-memory corpus samples, `--no-checkpoint`, and the default in-memory AdamW
moments. It completed 45 optimizer updates / 22,876 training tokens in 40.18
seconds: 569 tokens/second, 1.12 updates/second, 893 ms/update, and a 55 MiB
peak resident set. No checkpoint or streamed optimizer file was opened.

This establishes that the in-memory training path performs real
forward/backward/AdamW updates and exits cleanly on a cooperative stop. It is
not a quality result and it is not a controlled hardware benchmark: the older
long background run used a 50% CPU cap, a resumed learned model, different
source windows, and a different power state. Its recent log cadence was about
0.28 updates/second, so the new 90%-cap smoke run is an encouraging rough
3–4× throughput indication, not a guaranteed speedup claim. Compare future
changes only with identical profile, corpus seed/window settings, CPU budget,
and hardware power mode.
