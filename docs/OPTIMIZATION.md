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

`agentari-benchmark --iterations 3` emits machine-readable JSON for compact
GEMM, attention, RMSNorm, and RoPE kernels. Keep the JSON when comparing code
changes; a microbenchmark improvement is not sufficient unless the profiled
end-to-end trainer also improves.

`agentari-benchmark` is a path command once
`tools/install_and_run.sh --install-path-commands` has been run. It chooses
the canonical `build-agentari` Release executable (or another Release fallback)
without changing checkpoints or training state. Debug/sanitizer test builds
must be selected explicitly with `AGENTARI_BUILD_DIRECTORY`.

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
