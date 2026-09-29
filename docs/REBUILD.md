# Rebuild AgentAri

This repository is the rebuildable source snapshot for AgentAri. It contains
the C++20 sources, headers, tests, shaders, example data, configuration, and
the Bash/Python launchers used by the `agentari` and `agentari-train-*` path
commands. Generated build trees, model checkpoints, logs, and the large
external training corpus are intentionally kept outside Git.

## Requirements

- Linux with a C++20 compiler and CMake 3.20 or newer.
- Ninja is recommended, but Makefiles also work.
- Vulkan and SDL3 are optional; the default console build does not require a
  desktop window.

## Configure, build, and test

From the repository root:

```bash
cmake -S . -B build-agentari -G Ninja \
  -DAGENTARI_BUILD_APP=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-agentari --parallel
ctest --test-dir build-agentari --output-on-failure
```

To build the SDL application when SDL3 is available, configure with
`-DAGENTARI_BUILD_APP=ON`.

## Use the local launchers

The scripts in `tools/` are the path-command implementations. Add them to a
user-local path directory, or invoke them directly from the repository:

```bash
mkdir -p "$HOME/.local/bin"
ln -sf "$PWD/tools/agentari" "$HOME/.local/bin/agentari"
ln -sf "$PWD/tools/agentari-train-start" "$HOME/.local/bin/agentari-train-start"
ln -sf "$PWD/tools/agentari-train-status" "$HOME/.local/bin/agentari-train-status"
ln -sf "$PWD/tools/agentari-train-stop" "$HOME/.local/bin/agentari-train-stop"
```

Set `AGENTARI_PROJECT_ROOT` if the checkout is not in the default location.
Set `AGENTARI_TRAINING_ROOT` to the external corpus when training data is
available. The launcher falls back to the checked-in `examples/` directory for
small offline smoke tests.

## Data and models

The repository does not contain the large Wikipedia/books/code corpus or model
checkpoints. Keep those in a separate data directory and point the runtime at
them with `--data-directory`, `AGENTARI_DATA_DIRECTORY`, or the corresponding
training environment variables. This keeps the source archive portable and
prevents a rebuild package from silently embedding many gigabytes of data.
