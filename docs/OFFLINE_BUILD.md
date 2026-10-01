# Offline source build

The checkout already carries the vendor material used by the project:

- `third_party/llama.cpp/` - source and license files for optional model/tool
  integration work. Its upstream build directory is not required by AgentAri.
- `third_party/vulkan-sdk/` - Vulkan headers, shader compiler, static shader
  libraries, package metadata, and licenses.
- `third_party/aria2/` - the locally staged open-source downloader and license.

Use the bundled CPU fallback build when internet and system development packages
are unavailable:

```sh
tools/agentari-offline-build
```

That build disables Vulkan and OpenBLAS, uses the project's portable CPU kernels,
and runs the complete test suite. It still uses the host C++ runtime and libc;
those are operating-system components and are not safely portable as a single
static binary across different Linux distributions. A truly fully static build
also requires compatible static libc, libstdc++, and compiler-runtime archives.

CUDA/cuBLAS and OpenCL are optional and are disabled by the offline helper.
The same fallback can be selected manually when accelerator toolkits are
installed but should not be linked into a portable bundle:

```sh
cmake -S . -B build-offline-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DAGENTARI_ENABLE_VULKAN=OFF -DAGENTARI_ENABLE_CUDA=OFF \
  -DAGENTARI_ENABLE_OPENCL=OFF \
  -DAGENTARI_ENABLE_OPENBLAS=OFF
cmake --build build-offline-cpu --parallel
```

Offline source bundles also include the current Release AgentAri executables and
the project static archives under `offline-runtime/release/` when those artifacts
exist at bundle time. They are convenient for same-family Linux systems, but
their host loader, libc, libstdc++, OpenBLAS, and Vulkan dependencies are not
claimed to be universal. Rebuild with `tools/agentari-offline-build` when moving
to another distribution or architecture.

The normal Release build can use the staged Vulkan SDK and the host OpenBLAS when
available. Those are optional accelerators, not required for the offline CPU
fallback. Do not put model checkpoints, optimizer state, or training corpora in
the source archive. Use `agentari-creator model backup` for model-only backups.

The repository's `third_party/` directory is intentionally ignored by Git in this
private working copy because it contains large vendor trees. Include it when
creating a standalone offline archive. Exclude `third_party/llama.cpp/.git` and
`third_party/llama.cpp/build-vulkan` to avoid carrying upstream history and a
large generated build directory.
