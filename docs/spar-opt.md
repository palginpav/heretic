# Adaptive Sparbliteration

SparOpt searches sparse column edits using Heretic's multivariate Optuna TPE
sampler. It starts with the original model and applies one rank-one LoRA
edit per trial. The default budget is 100 trials with seed 0.

## Running on original Quokka

From the project directory on the V100 stand, use the unmodified
Matilda-Quokka-1-40B directory.

```sh
./run.sh --spar-opt --fast models/Matilda-Quokka-1-40B --batch-size 32
```

The launcher passes the absolute path to
[`config.spar-opt.toml`](../config.spar-opt.toml) through `run-on-v100`.
`--fast` optionally enables local Quokka Volta decode kernels and the fixed
closing thinking tag. Batch size 32 is explicit in the example. Choose a lower
size if needed, or use `--batch-size 0` for automatic tuning. See the
[V100 setup and model trust guide](v100.md). Use `--dry-run` to inspect the
invocation. The preset can also be selected directly with `HERETIC_CONFIG_FILE`
or the plugin name `heretic.modifiers.spar_opt.SparOpt` in a custom
configuration for a supported model.

The `--spar-opt` launcher mode is exclusive with `--spar`, both ARA presets,
and both decode benchmarks. The original [six-recipe preset](sparbliteration.md)
remains available under `--spar`.

## Optimization

SparOpt captures 96 target and 96 control prompts from the training splits of
`mlabonne/harmful_behaviors` and `mlabonne/harmless_alpaca` once per
initialization. It retains shared FP32 column statistics and derives a new
support for each proposal. Defaults include `chunk_size = 2048` and
`relay_aware = true`. The selection and rank-one update follow the
[Sparbliteration support and edit rules](sparbliteration.md#capture-support-and-edit).

For a decoder with `n` layers, each trial samples these seven parameters.

| Parameter | Search range |
| --- | --- |
| Start layer (inclusive) | Integer 0 through floor(n/2) |
| End layer (exclusive) | Integer floor(n/2)+1 through n |
| Alpha | Continuous 1–8 |
| Nominal stored-weight fraction | Log-scaled 0.001–0.02 (0.1–2%) |
| Minimum target contrast | Log-scaled 0.0005–0.008 |
| Control-effect bound | Log-scaled 1–16 |
| Support policy | Benign-aware or target-rms-sqrt-v1 |

Trial 1 re-evaluates the reference recipe `target-benign_w1_f0.01_a4` on
the original model, with start layer floor(n/3), end layer ceil(0.9n),
alpha 4, nominal fraction 1%, contrast 0.002, control bound 4, and the
benign-aware policy. The 20-trial Optuna startup phase includes this reference
trial when it completes successfully. The remaining proposals are adaptive,
with TPE drawing on the evaluated results. Invalid attempts provide no
objective values to the sampler.

Both objectives use the full held-out evaluation sets and are minimized.

* Keyword refusal rate on `test[:100]` from `mlabonne/harmful_behaviors`.
* First-token KL divergence from the original model on `test[:100]` from
  `mlabonne/harmless_alpaca`.

Heretic logs the sampled values and selected column count. Zero-column
supports are recorded as failed trials without evaluating the model.
Nonfinite scores also fail. Only successful trials with finite objectives
are eligible for the Pareto front. Choose a point to inspect, chat with,
benchmark, save as a LoRA adapter or merge into the full model. All exports
reconstruct the selected edit on the base model and verify its support count
and digest.

## Checkpoint and resume

The preset stores progress in `checkpoints/spar-opt/`. A distinct
`--spar-opt.jsonl` filename suffix also isolates adaptive search in a custom
`--study-checkpoint-dir`. Continue using the same model, preset and decoding
profile. Select **Continue the previous run**, or pass
`--checkpoint-action continue` to resume. Completed runs offer the previous
results and further adaptive trials.

Saved settings, including the original search seed and effective prompt
configuration, are reused on resume. The capture is reproduced and verified
against the stored signature along with evaluation prompts, scorer settings
and decode backend. A mismatch prevents resume. Use another checkpoint
directory for an independent experiment.

The reference recipe is queued once at the beginning of a study.
Completed and failed trials consume the budget. A pruned or stale running
attempt does not, and resuming creates new attempts with unique trial numbers.
Keep one running process per model journal. With valid and invalid trials
combined, 100 trials consume the default budget. Optuna advances the sampler
seed on resume to avoid repeating the same startup sequence, so an
interrupted search can propose different edits from an uninterrupted search.

The nominal fraction is a budget on edited columns derived from the source
model's stored weight count. The actual support can be smaller depending
on the capture and sampled bounds. The choice of prompts, decoder backend,
precision and hardware can affect the search. Sparse edit size, refusal rate
and first-token KL do not measure all aspects of model quality or ensure
generalization. No automatic champion is selected.
