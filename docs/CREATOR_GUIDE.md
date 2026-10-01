# AgentAri Creator

`agentari-creator` is the local management console for model manifests, model-only
backups, storage roots, and runtime switches. It does not allocate a large model
when a new model is created. It writes a small manifest; the trainer creates the
checkpoint on the first training run.

Build and launch it with:

```sh
cmake --build build-agentari --target agentari-creator --parallel
tools/agentari-creator --root /path/to/AgentAriData
```

Without `--root`, the path launcher uses the checkout's `data/` directory, so
the creator and `agentari` share one model registry. Older installations that
created `~/data/persistence.cfg` remain discoverable by the launcher.

When attached to a terminal, the creator opens a bright ANSI dashboard with a
compact status header. Shortcut commands are available as single-key hotkeys:
`h` help, `m` models, `p` profiles, `n` new model, `b NAME` backup, `u` use model,
`x` delete model, `d` directories, `s` save, and `q` quit. Use `--no-color` for
plain SSH logs or redirected output.

Useful commands:

```text
profiles
dirs
model new night-run dense-750m-16k
model new manual dense-750m-16k --context 4096 --parameters 123456789 \
  --heads 16 --layers 12 --width 1024 --feed-forward 2048 \
  --custom-neuron-ratio 0.5 --preferred-drive /var/mnt/T7-AI \
  --cpu-cap 80 --gpu-cap 70 --temp-cap 75 \
  --total-neurons 60000 --tokenizer-neurons 9000
model list
model use night-run
model backup night-run /path/to/backup
model delete night-run
set max_cpu_usage 90
set max_temperature 75
set persistence true
save
quit
```

`model new` accepts explicit settings for the model manifest: parameters,
context, heads, layers, width, feed-forward width, custom-neuron ratio
(percent), preferred drive, CPU/GPU/temperature caps, total neurons, and
tokenizer neurons. Omitting a field keeps the selected profile's default.
Running `new` or `model new` without a name opens a guided editor that asks for
each setting and shows its default. In the guided editor, parameter count is
entered in thousands: `750000` means `750000000`, and the saved manifest keeps
the full value. `model use NAME` copies the complete model manifest into
`persistence.cfg`.

The AgentAri console also lists these manifests with numeric indexes. Use
`/models`, then `/model-use INDEX`, to select one from the console. It saves the
selection and exits so the next `agentari` launch can construct the selected
model shape safely.

During guided creation, enter `b` to return to the previous field without
losing the values already entered. Press Esc at any prompt to abandon the
guided editor and return to the main menu. Invalid numeric values stay on the
current field instead of silently creating a partial manifest. Reusing an
existing model name requires an explicit `OVERWRITE NAME` confirmation.

Each `model.cfg` also carries durable metadata: model id/type and description,
creation time, last use, last modification, last checkpoint, training passes,
optimizer updates, training tokens, checkpoint count, status, and the selected
architecture/storage paths. The trainer updates the counters when it saves a
checkpoint, and the console updates `last_used_at` when it opens the selected
model.

The creator manages these directories under its root: `models`, `training`,
`backups`, `logs`, `corpus`, and `workspaces`. `persistence.cfg` is a simple
key/value file. It records AgentAri console switches, model profile, model
shape, custom-neuron ratio, resource caps, preferred drive, checkpoint, and
data paths. The console and `agentari-train-start` load it before command-line
arguments, so explicit CLI switches always win. The preferred drive is a
storage preference; it does not migrate an existing live run.

The byte Transformer uses context, heads, layers, width, and feed-forward
values directly. The parameter count is retained as creator metadata and the
actual allocated count is reported by the executable. The custom-neuron ratio
is applied to the separate hierarchical capability network; the current byte
Transformer remains byte-token based.

To launch a selected root:

```sh
agentari --data-directory /path/to/AgentAriData
```

`model backup` copies only model manifests and model/checkpoint-shaped files. It
does not copy corpus, logs, chat journals, or streamed optimizer state. Existing
backup destinations require an overwrite confirmation. Model deletion requires
typing the exact phrase `DELETE NAME`; an incorrect response cancels safely.
