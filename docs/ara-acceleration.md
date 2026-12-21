# Accelerated ARA on V100

Heretic offers two opt-in variants of Arbitrary-Rank Ablation (ARA) for models
with resident, unquantized FP16, BF16 or FP32 linear weights. They reuse ARA's
capture, LoRA representation, loss function and adapter export path. Both
support the local Matilda Quokka 1 40B model on the V100 stand.

## Running on the local stand

Run either command from the Heretic project directory.

```sh
./run.sh --ara-fast models/Matilda-Quokka-1-40B
./run.sh --ara-turbo models/Matilda-Quokka-1-40B
```

- `--ara-fast` runs the full configured ARA edit and evaluation budget for
  every trial, with the ordinary Optuna TPE search.
- `--ara-turbo` is experimental. It screens a seeded pool of candidates at
  reduced budgets in two rounds, then applies the full configured ARA edit
  and evaluates every finalist using all configured prompts.

The launcher selects the corresponding configuration preset and requires the
V100 adapter. For the canonical local Quokka directory it also enables the
Volta decode kernels where supported by `--fast`, disables Hub kernels and
uses the closing response prefix `</think>\n\n`. The default batch size in
these two modes is 32. The `--target MODEL` spelling and explicit
`--batch-size` and `--response-prefix` overrides are supported. Both ARA modes
are mutually exclusive with each other, `--spar`, `--benchmark` and
`--benchmark-long`. Ordinary invocations continue to select the usual ARA
modifier and settings.

Inspect an invocation first with `--dry-run`, which prints the command without
executing the V100 adapter. The accelerated modifiers require
`quantization = "none"`. Other models can use
these presets with Heretic's supported architecture and trust requirements.

## Batch size

With the local Quokka model, start at the configured batch size of 32. Reduce
it if memory is insufficient. A specific size such as 34 or 50 can reduce the
number of decode batches for the default 100-prompt evaluation if it fits the
available memory. Set the batch size to 0 for automatic tuning.

```sh
./run.sh --ara-fast models/Matilda-Quokka-1-40B --batch-size 0
```

Accelerated ARA probes powers of two plus 34, 40, 50 and 100 within
`max_batch_size`, including their tail sizes for a 100-prompt workload. Each
successful size is warmed up and timed. Selection estimates the total time of
all complete batches plus the remainder. The estimate uses the batch-size test
prompts and is a guide to real evaluation performance. Custom scorer workloads
may favor other batch sizes. An explicit positive batch size skips probing.

## ARA-fast internals and configuration

The presets are [config.ara-fast.toml](../config.ara-fast.toml) and
[config.ara-turbo.toml](../config.ara-turbo.toml). They select
`heretic.modifiers.ara_accel.FastARA` and
`heretic.modifiers.ara_accel.TurboARA`, respectively. To use them directly,
select the appropriate preset with `HERETIC_CONFIG_FILE` or configure the
plugin by its fully qualified name.

The default capture uses the ordinary ARA good and bad training prompt sets
with 400 prompts each. The edit retains rank 50, row magnitude preservation,
five outer L-BFGS steps and up to 20 inner iterations per step. The initial
LoRA factors are generated with the run's seed on the CPU and assigned in ARA's
ordinary traversal order. Module solves run independently. A GPU can solve its
own modules and, with rebalancing, help other GPUs with their remaining jobs.
Transfers and model updates are synchronized before evaluation. The cache is
invalidated if the model reloads.

For row magnitude preservation, the solver computes the norm using low-rank
products and cached base row norms. For a base matrix `W` and adapter `BA`,
it uses the identity

```
||(W + BA)[i]||² = ||W[i]||² + 2 (W @ A.T)[i] · B[i] + (B @ (A @ A.T))[i] · B[i]
```

This avoids repeatedly materializing the full modified matrix and its
backward intermediates. Reusable FP32 products of the captured input with
`W.T` are cached on the CPU, and exceptionally cancellation-prone rows are
recomputed in small chunks. The base weight, GPU workspaces, L-BFGS history,
LoRA factors and captured inputs/outputs require additional memory beyond the
CPU cache budget.

Both presets expose the following settings in their respective
`[modifier.FastARA]` and `[modifier.TurboARA]` sections, alongside the ordinary
ARA settings.

| Setting | Default | Description |
| --- | --- | --- |
| `workers` | `0` | Concurrent GPU workers (0 uses all eligible GPUs, one worker per compute device). A CPU-only model solves serially. |
| `cache_mib` | `4096` | Maximum CPU cache size in MiB for reusable base products (0 disables storage). |
| `rebalance` | `true` | Permit a worker to solve modules owned by another GPU. Set to `false` to keep each solve on its owning device. |
| `profile` | `true` | Report edit time, cache hits/misses/size, L-BFGS closure count and module assignments per device. Full trials also report separate edit and evaluation times. |
| `dense_row_norms` | `false` | Set to `true` to use ARA's original dense row normalization arithmetic while retaining CPU product caching and parallel solving. Has an effect when preserving row magnitudes. |

A smaller `workers` value can reduce concurrent GPU workspace demand.
`rebalance = false` can help when peer transfers dominate. Cache effectiveness
depends on model dimensions, repeated layer ranges and available host memory.
`dense_row_norms = true` provides a reference normalization path using the
original dense modified weight and the cached original row norm. This setting
increases GPU workspace requirements. Set it in the chosen preset or a custom
configuration before starting a new study. L-BFGS's line search and repeated
updates can amplify even small differences in objective values and gradients
into different optimization trajectories.

## ARA-turbo selection

With the default `n_trials = 100`, Turbo screens a deterministic pool of 100
proposals sampled independently using the ARA parameter ranges and run seed.
It evaluates the following rounds using the existing KeywordRate and
KLDivergence scorer implementations.

| Round | Candidates at defaults | Outer steps / inner iterations | Keyword and KL prompt limits | Response token limit |
| --- | ---: | ---: | ---: | ---: |
| A | 100 | 1 / 5 | 16 each | 32 |
| B | Up to 25 | 3 / 10 | 50 each | 64 |
| Full | Up to 8 | 5 / 20 | All configured prompts | Configured maximum |

Each cheap round independently resets the model and fits the candidate with
its round's edit budget. The survivors are ranked by nondominated fronts and
a deterministic tradeoff rule across keyword matches and KL scores. Stage A
promotes up to `ceil(n_trials * 0.25)` candidates and Stage B promotes up to
`ceil(n_trials * 0.08)` candidates. Screening budgets are capped by the full
configured edit, prompt and token limits. The ranking uses only scores from
the same round. A candidate may skip remaining keyword batches when enough
completed candidates already dominate its best possible result. Nonfinite
candidates are excluded, so the final count can be smaller than the target.

Turbo requires the built-in KeywordRate followed by KLDivergence, both
minimized. By default these evaluate `test[:100]` of the harmful and harmless
prompt datasets, respectively. Final trials reset to the base model and fit
selected parameters again at the full edit budget. Only these full trials
enter the main Optuna study and are eligible for Pareto selection and export.
The configured `n_trials` remains the number of initial proposals. Choose a
fresh checkpoint directory and pool size for a different Turbo search.

## Checkpoints and resume

The presets default to `checkpoints/ara-fast/` and `checkpoints/ara-turbo/`.
Their journal filenames also include the `--ara-fast` or `--ara-turbo` suffix
when using a custom checkpoint directory. The regular ARA journal and
Sparbliteration journal have their own identities. On resume, the saved model,
modifier and settings are reused. Resume checks the capture prompt content,
ordered evaluation prompt content and scorer configuration. The journals
record prompt digests without copying raw prompt text. Both modes also verify
the loaded model dtype and the Quokka decode profile, including whether custom
kernels are disabled by `HERETIC_QUOKKA_FAST_DECODE=0`, whether the optional
library is available for the loaded model and the SHA-256 of the active kernel
binary. A changed identity, or an older accelerated journal missing these
checks, requires a fresh checkpoint directory. Use one running process per
model journal.

Fast resumes the full trial budget with the saved run seed and the existing
trial history. Its restarted TPE sampler advances the sampler seed based on
recorded attempts. A resumed search can therefore produce a different later
sequence from an uninterrupted search while preserving the original edit seed.
Failed numeric trials count toward the budget. User-interrupted and stale
running attempts leave budget for a new attempt.
Trial display indices identify unique recorded attempts. On interruption,
queued module jobs are cancelled and active workers finish before the model
can be reset or used again. Repeated Ctrl+C during that cleanup does not
permit workers to continue writing after reset.

Turbo additionally journals completed screening records and their manifest,
which includes the proposal pool, effective screening configuration and
prompt-content hashes. Restart with the same invocation and select the resume
option to skip completed records. A candidate interrupted during screening is
retried from the beginning. The ordered full finalist schedule is recorded
separately, and interrupted full finalist slots are retried. Completed and
numerically failed slots are consumed. A conflicting identity or changed
screening manifest requires a fresh checkpoint directory.

Both modes present full finite results through Heretic's usual trial-selection
menu and adapter or full-model export. Select **Show the results from the
previous run** to revisit an exhausted study. A selected trial is re-applied
at the full edit budget.

## Controlled comparison and limitations

For a small comparison, use the same local Quokka, explicit seed, batch size
and trial count in separate new checkpoint directories within the project.
The following commands run two full trials each. Choose unused directories if
repeating the experiment.

```sh
./run.sh --fast models/Matilda-Quokka-1-40B --seed 0 --batch-size 32 --n-trials 2 \
    --study-checkpoint-dir checkpoints/compare-ordinary
./run.sh --ara-fast models/Matilda-Quokka-1-40B --seed 0 --batch-size 32 --n-trials 2 \
    --study-checkpoint-dir checkpoints/compare-accelerated
```

Compare edit wall time, evaluation time, held-out refusal count, KL divergence,
and overall wall time with the same model and scorer settings. The existing
`--benchmark` and `--benchmark-long` launcher profiles measure Quokka decoding
only. The accelerated edit's algebraic rearrangement and parallel execution
may produce floating-point differences from ordinary ARA. These can affect
convergence, candidate ranking and the resulting adapters. Turbo also uses
smaller budgets and a separate proposal strategy, so screening can eliminate
candidates that would have performed well at full budget. The observed scorer
values reflect the configured evaluation sets.

The implementation is covered by offline CPU tests for the solver objective
and gradients, cache bounds and invalidation, worker scheduling and errors,
Turbo promotion and journal resume, and launcher/main integration with stubbed
models. Run the focused tests inside the project with the installed environment.

```sh
export CUDA_VISIBLE_DEVICES="" USE_HUB_KERNELS=0 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export XDG_CACHE_HOME="$PWD/.cache" HF_HOME="$PWD/.cache/huggingface"
export HF_MODULES_CACHE="$HF_HOME/modules" HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets" TORCH_HOME="$PWD/.cache/torch"
export CUDA_CACHE_PATH="$PWD/.cache/cuda" TRITON_HOME="$PWD/.cache/triton"
export TMPDIR="$PWD/.cache/tmp" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR"
.venv/bin/python -B -m unittest discover -s tests -p 'test_ara*.py'
.venv/bin/python -B -m unittest discover -s tests -p 'test_launcher.py'
```

GPU throughput, memory use during a real 40B fit, and resulting model quality
on the V100 stand have yet to be measured with these modes.
