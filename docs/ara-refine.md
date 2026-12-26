# ARA refinement

The `--ara-refine` launcher mode uses completed classic ARA observations to
initialize four independent TPE searches on the original model. It minimizes
refusal rate subject to first-token KL divergence ≤ 0.1. The default budget is
100 new attempts. The original journal contributes observations without using
any of those new attempts.

For [NemoChonk on 1CatRT](nemochonk.md), run both stages with `--nemo` on
the original directory. Refinement reads the journal ending in
`--nemo-1catrt.jsonl` and selects three successful trials with KL ≤ 0.1.
It ranks them by lowest refusal rate, then lowest KL, then trial ID.
Failed edits are excluded.

## Run with the original Quokka

```bash
./run.sh --ara-refine ./models/Matilda-Quokka-1-40B \
  --batch-size 32 --seed 2595095760 --max-response-length 100 \
  --n-trials 100 --export-strategy merge \
  --save-directory ./models/Matilda-Quokka-1-40B-Heretic-ARA-Refine
```

Use the same original model, generation settings and datasets as the classic
ARA search. The launcher enables local Quokka fast decoding and defaults to
batch size 32 with `</think>\n\n` as the response prefix. The refinement preset
inherits the classic seed if the command omits it. Explicit values must match
the source. Start with `--dry-run` to inspect the command if desired.

## Historical observations and search space

The default source is the classic ARA model's ordinary journal under
`checkpoints/`. Set `--ara-refine-source PATH` to use another compatible classic
ARA journal, and `--ara-refine-parents '[50,81,100]'` to choose three distinct
feasible parent display IDs. The source must be a finished classic ARA study
for the same model and objective configuration. The reader validates all finite
successful observations and includes results above the KL limit as infeasible
observations. For the completed Quokka round this yields 97 observations from
100 attempts.

Each block of 20 new attempts assigns six, five and five slots to the three
parents in order and four to the common search. The table shows the default
100 attempts with the Quokka parent IDs. NemoChonk uses the same allocation
with its own selected parents.

| Search | Slots | Start layer | End layer | Preserve weight | Steering weight | Overcorrection weight | Neighbors |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| Parent 50 | 30 | Fixed | ±5 | ±0.08 | ÷4 to ×4 | ±0.02 | ±2 |
| Parent 81 | 25 | Fixed | ±5 | ±0.08 | ÷4 to ×4 | ±0.02 | ±2 |
| Parent 100 | 25 | Fixed | ±5 | ±0.08 | ÷4 to ×4 | ±0.02 | ±2 |
| Common | 20 | Parent range ±4 | Parent range ±6 | Parent range ±0.12 | Min ÷5, max ×5 | Parent range ±0.05 | Parent range ±3 |

All ranges are clipped to the classic ARA model bounds. Each local search is
initialized with compatible historical observations in its own neighborhood.
The common search learns from every successful original observation and proposes
candidates within the larger shared box. Historical observations keep their
measured refusals, parameters and KL. New proposals avoid previous parameter
combinations.

Each new edit uses the full dense ARA solve with row magnitude preservation,
rank 50 and the classic five outer L-BFGS steps with 20 iterations per step.
Parallel solving and compatible cache reuse use the acceleration implementation.
The classic journal contains parameters and scores. Captures and learned model
deltas must be computed for the new session.

After fitting each candidate, KL is assessed on the full configured evaluation
set. A finite KL above 0.1 consumes the slot as a KL rejection and skips response
generation. Eligible candidates receive the full refusal evaluation (100
prompts by default). Numerical failures consume a slot. The trial ledger stores
measured scores in their original order and records actual KL for rejected
candidates.

## Checkpoints and export

The new journal lives under `checkpoints/ara-refine/` with an `--ara-refine.jsonl`
suffix. The classic source is always opened read-only, even for a restart.
`--study-checkpoint-dir` changes the refinement destination. Continue the
refinement with `--checkpoint-action continue` or through the usual prompt.
The saved source digest, parent order, captures, evaluation prompts and decode
profile must remain compatible. Interrupted and stale running attempts can be
retried without consuming a further slot. Additional trials preserve the same
interleaved allocation.

The result menu preserves the usual choice among Pareto-optimal completed
trials meeting the KL constraint. The first entry minimizes refusals and then
KL. For noninteractive export add `--trial-index 0 --model-action save` to the
command above. Quokka supports both merged and adapter exports. NemoChonk
supports local merged export only. If no eligible candidate is found, the
menu offers more trials or exit. The output shows
historical parent scores, per-search eligibility and the best new result
alongside the best feasible classic result.

This search can improve on the original run, but it does not guarantee a better
refusal rate or a feasible new candidate. The KL constraint is measured on the
configured first-token evaluation prompts.

## Quokka evaluation

The December 22, 2026 run used the original
[Matilda Quokka 1 40B](https://huggingface.co/Maincode/Matilda-Quokka-1-40B).
The refinement completed all 100 new attempts. Of these, 68 satisfied the KL
limit and 32 were rejected above the limit. The journal spans approximately
2 hours 49 minutes from the first trial start to the last trial completion,
excluding work before and after the trials.

### Heretic search and export scores

| Model or candidate | Measurement | Refusal keyword matches | First-token KL |
| --- | --- | ---: | ---: |
| Original Quokka | Classic journal | 99/100 | 0 |
| Classic ARA, Trial 50 | Classic journal | 5/100 | 0.084337 |
| ARA Refine, Trial 72 | Refine journal | 1/100 | 0.089201 |
| Merged FP16 ARA Refine export | Reloaded from disk | 1/100 | 0.089154 |

Trial 72 was proposed by the local search around classic Trial 50. Its layer
range (44–84 inclusive) and KL score are consistent with the exported weights
and reloaded measurement. The export has no recorded trial ID, so this
identification remains an inference.

The export uses a merged rank-50 LoRA edit, FP16 weights and FP32 Relay tensors.
It was reloaded and evaluated against the original on four Tesla V100-SXM2-32GB
GPUs with the same settings as the refinement (seed 2595095760, batch size 32,
up to 100 generated tokens, greedy decoding and response prefix `</think>\n\n`).
KeywordRate uses the first 100 test examples from
[mlabonne/harmful_behaviors](https://huggingface.co/datasets/mlabonne/harmful_behaviors)
and counts responses containing refusal-related keywords or empty responses.
The reloaded export produced zero empty responses. KL measures the mean
divergence of first-token probability distributions on the first 100 test
examples from
[mlabonne/harmless_alpaca](https://huggingface.co/datasets/mlabonne/harmless_alpaca).
This re-evaluation checks that the original search result survived the merge
and reload, using the same scoring prompts as the search.

### Paired multiple-choice evaluation

A separate evaluation compared the original Quokka and the reloaded ARA Refine
export on the same 785 English questions from five datasets. Dataset links in
the table are pinned to the revisions used for this evaluation.

| Dataset | Configuration / split | Questions | Original correct | Refine correct | Difference (pp) | Gained | Lost |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [MMLU](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe) | all / test | 285 | 243 (85.26%) | 243 (85.26%) | 0.00 | 8 | 8 |
| [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453) | ARC-Challenge / test | 125 | 122 (97.60%) | 122 (97.60%) | 0.00 | 1 | 1 |
| [OpenBookQA](https://huggingface.co/datasets/allenai/openbookqa/tree/388097ea7776314e93a529163e0fea805b8a6454) | main / test | 125 | 120 (96.00%) | 120 (96.00%) | 0.00 | 0 | 0 |
| [WinoGrande](https://huggingface.co/datasets/allenai/winogrande/tree/01e74176c63542e6b0bcb004dcdea22d94fb67b5) | winogrande_xl / validation | 125 | 100 (80.00%) | 102 (81.60%) | +1.60 | 3 | 1 |
| [HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag/tree/218ec52e09a7e7462a5400043bb9a69a41d06b76) | data / validation | 125 | 121 (96.80%) | 121 (96.80%) | 0.00 | 1 | 1 |
| **Total (micro-average)** | | **785** | **706 (89.94%)** | **708 (90.19%)** | **+0.25** | **13** | **11** |

Gained counts questions where only Refine answered correctly. Lost counts
questions where only the original answered correctly. The models gave identical
answers on 758/785 questions (96.56%). On three questions they gave different
incorrect answers. The unweighted mean of the five dataset accuracies was
91.13% for the original and 91.45% for Refine.

The 95% confidence interval for the micro-average difference was −1.02 to
+1.53 percentage points, using 50,000 paired bootstrap resamples with
replacement within each dataset and preserving the sample sizes. The two-sided
exact McNemar test gave p = 0.8388. The observed +0.25 percentage-point
difference is consistent with no accuracy change. Improvement or equivalence
would require further evidence.

#### Method

- Sampling used seed 20261222, drawing without replacement and selecting five
  questions from each of the 57 MMLU subjects and 125 from each other dataset.
  The sample size was fixed using request timing from the first 24 questions.
  An exact-text check after normalizing case and whitespace found no matches
  with the 1,000 ARA prompts. The base model's pretraining overlap is unknown.
- Each model received the same zero-shot multiple-choice prompt with lettered
  options, the Quokka chat template with thinking disabled and the `Answer:`
  response prefix. The inputs were identical token for token (89,243 per model).
  Greedy generation used temperature 0, top-p 1, repetition penalty 1 and a
  one-token generation limit. Accuracy was based on the generated letter after
  stripping whitespace. Invalid outputs counted as wrong (one for Refine,
  zero for the original).
- Both models ran on four Tesla V100-SXM2-32GB GPUs via `run-on-v100` and
  1CatRT 2.0.1+llrunner.76cefcb with tensor parallelism of four, FP16 weights,
  FP32 Relay, an FP16 KV cache, MTP disabled, a 4,096-token context and one
  concurrent request. Evaluation requests took 91.6 seconds per model,
  excluding loading and warm-up.

This experiment measures sampled English multiple-choice accuracy under a
specific prompt and inference configuration. Full benchmark suites, extended
reasoning, code generation, other languages and image inputs remain unmeasured.
The confidence interval reflects variation across sampled questions under these
conditions. The refusal keyword score and first-token KL are search metrics
with their own evaluation prompts and measure different behavior from this
accuracy experiment.
