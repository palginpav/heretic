# Sparbliteration

Heretic's opt-in Sparbliteration modifier ports the sparse column editing
method and six candidate recipes from Microsoft Research's
[Sparbliterate repository](https://github.com/microsoft/Sparbliterate/tree/81dd96d0f040096d5ed1a9d7cf5324f8d8f127a3)
and [paper](https://arxiv.org/abs/2612.10050). The upstream implementation is
MIT-licensed. Its license is available in
[docs/third-party/Sparbliterate-LICENSE.txt](third-party/Sparbliterate-LICENSE.txt).

## Running the modifier

From the project directory, on the V100 stand with local Quokka installed:

```sh
./run.sh --spar --fast models/Matilda-Quokka-1-40B --batch-size 32
```

Choose a smaller batch size if memory is insufficient. The launcher accepts
`--target MODEL` as well. `--fast` selects the local Quokka Volta decode kernels
where supported, and defaults to batch size 8 if no size is provided. It retains
the existing V100 guard and model trust checks. The benchmark profiles are
incompatible with `--spar`. Use `--dry-run` to inspect the command without
executing it.

`--spar` passes the absolute path to [`config.spar.toml`](../config.spar.toml)
through the adapter and uses `checkpoints/sparbliteration/`. Existing Heretic
invocations use ARA by default. For direct use on supported architectures, select
the preset with `HERETIC_CONFIG_FILE=/path/to/heretic/config.spar.toml` or set the
`modifiers` entry in a custom configuration to
`heretic.modifiers.sparbliteration.Sparbliteration`. Heretic adds a
`--sparbliteration` suffix to the journal filename, even when a custom
configuration uses the ordinary checkpoints directory. The checkpoint's saved
model and modifier configuration must match the requested model and modifier.

Resume using the same invocation and choose **Continue the previous run**.
To inspect completed results, choose **Show the results from the previous run**.
The saved settings are reused. Keep one running process per model journal.
Use a separate checkpoint directory for a new independent experiment.

The journal records the identity of every active candidate in its logical slot,
including candidates beyond the current trial limit. Each identity includes
the recipe, selected column count and a versioned SHA-256 digest of selected
column indices, projected FP32 coefficients and scaled FP32 directions by
writer. On resume, Heretic recaptures these factors and checks the full ordered
candidate list and recorded trial identities before updating the journal.
This keeps previous scores and subsequent exports associated with the same
edits. Different captures can select the same columns but produce different
edits. If capture values or candidate order have changed, or an older nonempty
journal lacks these identities, Heretic refuses the resume. Use a fresh
`--study-checkpoint-dir` to evaluate the new capture while retaining the
previous journal.

## Candidate comparison

The preset measures up to six unique nonempty edits in this fixed order.

| Support | Decoder depth | Nominal fraction of stored weights | Strength (alpha) |
| --- | --- | --- | --- |
| Benign-aware | 25–75% | 0.1% | 1.5 |
| Benign-aware | 25–75% | 0.1% | 2.3 |
| Benign-aware | 1/3–90% | 0.1% | 1.0 |
| Benign-aware | 1/3–90% | 1% | 3.2 |
| Benign-aware | 1/3–90% | 1% | 4.0 |
| RMS-normalized | 25–75% | 0.1% | 2.7 |

Smaller budgets reuse ordered prefixes where the support policy and window
permit. Each trial resets to the base model and applies one candidate. Empty
supports and duplicate edits are omitted. `n_trials = 6` limits the default
evaluation to the candidate pool. `n_startup_trials = 1` is an Optuna setting,
but there is no random hyperparameter sampling in this modifier. On resume,
pruned and stale running attempts can be retried under the same logical slot.
Completed candidates and failed candidates with invalid scores consume their
slots. Additional trials are available only while fixed candidates remain.

The preset uses Heretic's default keyword refusal rate on `test[:100]` from
`mlabonne/harmful_behaviors` and first-token KL divergence on `test[:100]` from
`mlabonne/harmless_alpaca`, the same held-out sets as default ARA. Both objectives
are minimized. Trial logs and Pareto selection identify the recipe and selected
column count. Heretic presents the Pareto front for interactive selection,
comparison and optional benchmarking. Select a trial to export an adapter or
merge and save the full model. The preset leaves export and trial selection
interactive.

The port uses Heretic's evaluation and Pareto selection. It omits the original
toolkit's StrongREJECT evaluation, Automatic arm-specific KL and capability
gates, and automatic champion export. The reported scores measure behavior on
the configured evaluation sets. Neither sparse edit size nor those scores
guarantee generalization or preservation of model quality.

## Capture, support and edit

Capture uses 96 target and 96 control prompts by default, drawn from the
`train[:96]` splits of the same harmful and harmless datasets. The two sets
must be equal in size, with a count at least three and divisible by three.
During baseline forward passes, hooks collect writer inputs at the last
prompt token and residual states at up to 16 fractional-depth anchors. The
last anchor uses the final text normalization. Writers share the next anchor's
unit target-minus-control residual direction.

For writer weight `W`, the coefficient for input column `j` along direction
`r` is `q_j = r^T W[:, j]`. Three ordered groups of prompts estimate target
contrasts. Columns must have consistently positive contrast with a mean above
the configured threshold. The benign-aware policy ranks by target contrast
relative to benign RMS, then greedily selects columns under a cumulative
control-effect bound. The RMS-normalized recipe reranks eligible columns using
the square root of benign RMS while preserving each writer's reference column
count. It inherits the reference allocation without rechecking the substituted
support against that bound.

The global column budget is based on the nominal fraction of the source's
stored values divided by residual width. Local safetensors headers supply the
stored-value count when available, otherwise the loaded parameter count is
used. Support sizes may fall below their nominal budgets. Each selected
column receives `-alpha * r * q_j`, encoded as a rank-one LoRA with a sparse
input factor. PEFT applies the rank-one update during model evaluation. Merging
an adapter materializes the update in the exported weights. Candidate
transitions reset and reuse the unmodified base model.

## Configuration and resources

Under `[modifier.Sparbliteration]`:

| Setting | Default | Effect |
| --- | --- | --- |
| `min_contrast` | `0.002` | Minimum mean target contrast for an eligible column |
| `control_bound` | `4.0` | Bound on cumulative directional attribution over retained benign rows, before alpha scaling |
| `chunk_size` | `2048` | Maximum input columns projected into FP32 at once per writer |
| `relay_aware` | `true` | Add Quokka's pre-relay anchor to keep writer directions on the correct side of the relay |
| `good_prompts`, `bad_prompts` | 96 rows each | Dataset specifications for the control and target captures |

Quokka includes Gated DeltaNet layers and a relay that can change the residual
basis. The default relay-aware mode anchors writers before that boundary to a
direction measured before the relay. Disabling it uses the standard
fractional-depth anchors. This is a Quokka-specific adaptation of the upstream
method.

The port targets dense identity-boundary writers, including Quokka, dense
Qwen3.5, Qwen2 and Llama layouts. It validates writer shapes and rejects
unsupported post-writer normalization, quantization and mixture-of-experts
layouts. It uses Heretic's device map to project weight columns on their own
devices in bounded FP32 chunks. Captured prompt-token rows and support
selection live on CPU. Compact direction vectors, projected column factors and
indices are reused across candidates; this avoids storing a dense delta for
each recipe. Capture still needs CPU memory, and attention, model weights,
generation and transient projections still consume accelerator memory. Batch
size, prompt length, model layout, device mapping and `chunk_size` affect peak
memory. A rank-one adapter also requires memory on each writer's device.

Multi-GPU and Quokka performance depend on the actual device placement and
workload. The fixed pool and shared capture reduce the work required to compare
these candidates. Throughput and peak memory for full Quokka runs have not
been measured for this port.
