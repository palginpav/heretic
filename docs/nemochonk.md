# NemoChonk on four V100s

## Prerequisites

Follow the [V100 setup](v100.md) to install Heretic in `.venv` and configure
the site-specific `run-on-v100` adapter. It must expose exactly four V100s
to Heretic. The host needs a compatible NVIDIA driver and the CUDA libraries
required by the SM70 build of 1CatRT.

The repository includes the [bridge sources](../tools/nemo/) and
[native model integration](../src/heretic/nemo_model.py). You need a local
NemoChonk model and an external LLRunner installation. The engine and packed
weights are built locally and excluded from the repository.

- Keep the original `consolidated-*.safetensors` shards, their
  `consolidated.safetensors.index.json`, `params.json`, `tekken.json` and
  `LICENSE.md` together under `models/NemoChonk-Nano-95B-A7B-Preview`.
- The Git checkout at `~/LLRunner/1CatRT` must contain commit
  `1627b12b280fcb3b430fd5b5bcb256968f7df8e6`. Install the matching LLRunner
  patch `исправление.patch` and `lib/lib1cat_sm70.so` under
  `~/LLRunner/.data/1cat/1CatRT/1627b12b280fcb3b430fd5b5bcb256968f7df8e6-99f095b8c67f/`.
  The [build script](../tools/nemo/build.sh) checks both SHA-256 digests.
- The runtime opens `~/LLRunner/.data/1cat/v100.lock` for reading and holds
  an exclusive lock while the engine runs. The file must already exist and
  the four GPUs must be available.

Build from the project root on Linux x86-64 with Git, Bash, a C/C++ toolchain,
`curl`, `tar`, `xz`, `patch`, `flock` and `sha256sum`. The first build needs
network access to fetch the pinned Rust toolchain and Cargo dependencies.

```sh
./tools/nemo/build.sh
```

The build patches and instruments a temporary source copy. It installs
`.cache/nemo/bin/onecat` and `.cache/nemo/lib/lib1cat_sm70.so`. Allow about
59 GiB for each TP4 weight pack, another 59 GiB for each standalone export
and extra space for build files and scratch data. Heretic packs the model
on first use and reuses the pack for the same source path and model identity.

## Run both searches

Run classic ARA first. Use the same original model for refinement. The
launcher detects the directory below automatically. Use `--nemo` for another
local copy with the same layout.

```sh
model=models/NemoChonk-Nano-95B-A7B-Preview
./run.sh --nemo "$model" --model-action exit
./run.sh --nemo --ara-refine "$model"
```

1CatRT handles Tekken tokenization, greedy generation and first-token logits
in a single process across four V100s. Heretic communicates with the engine
through private pipes. Batch size is one. Prefix reuse and MTP are disabled.
The default `[THINK][/THINK]` prefix closes the reasoning block so KL is
evaluated at the start of the answer. The prompt with template and prefix
must fit 2048 tokens. The prompt plus the requested generation limit must
fit 4096 tokens. See `.cache/nemo/engine.log` for engine errors.

Classic ARA captures inputs from 100 output projections across 40 logical
blocks. Heretic fits LoRA factors for the attention outputs, dense and shared
FFN outputs, and the projections from the routed experts' latent space. The router,
packed MXFP4 experts, stream mixing, vision and MTP weights stay unchanged.
Classic ARA minimizes refusal keyword rate and first-token KL divergence.
Refinement searches for lower refusal rates subject to KL ≤ 0.1.

Each stage defaults to 100 trials. The first command finishes without
exporting. The second opens the trial selection menu when done. Add
`--model-action exit` to skip that menu.

The classic journal lives in `checkpoints/` and ends in
`--nemo-1catrt.jsonl`. Refinement reads it and writes a separate journal
in `checkpoints/ara-refine/` ending in `--nemo-1catrt--ara-refine.jsonl`.
Use `--ara-refine-source PATH` for a classic journal in another directory.

Refinement reads a finished classic study and selects three distinct
completed trials with KL ≤ 0.1, ordered by lowest refusal rate, then lowest
KL, then trial ID. It stops before loading the model if fewer than three
qualify. To choose the three parents yourself,
pass their one-based display IDs with `--ara-refine-parents '[3,7,12]'`.
Refinement checks each new trial's KL before generating responses. A trial
above 0.1 is pruned and counts toward the refinement budget.

For custom prompts, set `HERETIC_CONFIG_FILE` to a TOML file relative to
the project root for each command. Match the prompt datasets, solver
settings, system prompt, response length and prefix across both stages.
Use `[modifier.ARA]` for classic and `[modifier.RefineARA]` for refinement.
The refinement command defaults to zero startup trials and inherits the
classic seed. Keep the same source journal and parent selection on resume.
Checkpoints also record the 1CatRT backend version, metadata hashes and
weight shard sizes and modification times.

## Numeric failures and resume

Heretic rounds merged weights to BF16 and converts them to FP16 for 1CatRT.
If the result contains NaN or infinity, including FP16 overflow, Heretic
records the error and projection name in the trial's `ara_invalid` journal
attribute. Optuna marks the trial `FAIL` and may print a warning about
`nan` objectives. The failure counts toward the budget and Heretic
automatically advances to the next trial if budget remains. Failed
trials stay off the Pareto front and out of refinement history and export.

Ctrl-C during a trial stops the search and marks that attempt `PRUNED`.
Interrupted attempts leave the budget slot open. On resume, a new attempt
gets a new Optuna number. Display IDs equal the zero-based Optuna trial
number plus one, so they can differ from the progress counter.

To resume, run only the command for the interrupted stage. Keep the same
model and configuration. Use `continue` to preserve the existing journal.

```sh
model=models/NemoChonk-Nano-95B-A7B-Preview
./run.sh --nemo "$model" --checkpoint-action continue --model-action exit
./run.sh --nemo --ara-refine "$model" --checkpoint-action continue
```

## Select and export

To save the first Pareto point from refinement, run

```sh
model=models/NemoChonk-Nano-95B-A7B-Preview
./run.sh --nemo --ara-refine "$model" --checkpoint-action continue \
  --trial-index 0 --model-action save --export-strategy merge \
  --save-directory models/NemoChonk-refined
```

Omit `--ara-refine` to export from classic ARA. The zero-based `--trial-index`
selects a position on the Pareto front sorted by refusal rate, then KL.
Refinement exports only trials with KL ≤ 0.1.
For interactive selection, omit `--trial-index` and `--model-action`.

Choose a new or empty destination inside the project, outside the source
model directory. Native mode supports local merged export only. The export
includes the consolidated shards, index, tokenizer, parameters and license.
Heretic recalculates the quantization scales for edited weights in blocks
of 32 values.
