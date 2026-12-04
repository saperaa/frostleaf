# Phase 3 model results: reference runs (#17) and Model C ablations (#18, #19, #20)

All runs: seed 42, 160 px, at most **8 epochs** (the #11 Colab budget for one Model C
run), EarlyStopping on val_loss, Adam, batch 32, class weights and flip+rotate
augmentation as in `configs/base.yaml`. Trained on a Colab L4 with
`notebooks/06_model_runs.ipynb`. **Validation set only**; the test set and PlantDoc
were not touched.

Every number below is from `experiments/log.csv` and the run folders in
`experiments/runs/`. The tables and figures were built with `src/freeze_summary.py` and
`src/compare_runs.py` into `experiments/figures/ablations/`. Freeze rate is the share
of the weights the optimizer tried to change that rounding left unchanged. Update ratio
is applied |Δw| / intended |Δw|. Both are averaged over epochs.

## Reference runs (#17)

| Model | Run | val macro-F1 | val accuracy | train time |
|---|---|---:|---:|---:|
| Logistic regression baseline | `20261126-1320` | 0.617 | – | – |
| A: CNN from scratch, lr 1e-3 | `20261204-1537-modelA-ref-s42` | 0.811 | 0.843 | 302 s |
| B: ResNet-50 frozen + head, lr 1e-3 | `20261204-1645-modelB-ref-s42` | 0.942 | 0.953 | 273 s |
| **C: B + conv5 fine-tuned, lr 1e-5** | `20261204-1640-modelC-ref-s42` | **0.957** | 0.967 | 345 s |

All three beat the 0.617 baseline. Fine-tuning conv5 adds +0.015 macro-F1 over the frozen
backbone. Model C starts from ImageNet weights with a random head (no `model.init_from`,
see "Limitations").

## #19: precision mode (H1, H2)

`experiments/figures/ablations/precision_modelC/` and `precision_modelA/`:

| Model | Mode | val macro-F1 | freeze, all | freeze, backbone | freeze, head | update ratio, backbone | update ratio, head |
|---|---|---:|---:|---:|---:|---:|---:|
| C (fine-tune, lr 1e-5) | fp32 | 0.957 | 0.0% | 0.0% | 0.0% | 1.000 | 1.000 |
| | mixed | 0.955 | 0.0% | 0.0% | 0.0% | 1.000 | 1.000 |
| | **bf16_rtn** | **0.835** | **96.9%** | **96.9%** | **99.3%** | **0.076** | **0.020** |
| | bf16_sr | 0.959 | 92.9% | 92.9% | 98.1% | 1.000 | 1.000 |
| B (frozen) | fp32 | 0.942 | – | – | – | – | – |
| A (scratch, lr 1e-3) | fp32 | 0.811 | 0.0% | 0.0% | 0.0% | 1.000 | 1.000 |
| | mixed | 0.743 | 0.0% | 0.0% | 0.0% | 1.000 | 1.000 |
| | **bf16_rtn** | **0.756** | **51.5%** | 50.9% | 75.8% | **0.801** | 0.521 |
| | bf16_sr | 0.807 | 47.6% | 47.1% | 66.4% | 1.000 | 1.000 |

**H1, supported.** In pure-bf16 storage with round-to-nearest:
- **Model C:** fine-tuning loses **96.9%** of its weight updates, and the backbone keeps only
  **7.6%** of the intended change (update ratio 0.076). Macro-F1 falls from 0.957 to
  **0.835** (−0.122). That is below the frozen-backbone Model B (0.942), not just close to
  it.
- **Model A:** training from scratch at lr 1e-3 loses about half its updates (51.5%) but
  still applies **80%** of the intended change. It drops only −0.055 (0.811 → 0.756).

The mechanism is the one in `report/model_b_c_design.md`. An Adam step of about 1e-5 is
below half a bf16 step for a typical pretrained weight of about 0.01 (≈3e-5). Model A's
steps of about 1e-3 are mostly above it. Model C even ends below Model B because its head
starts random and freezes too (99.3%, update ratio 0.020). Starting C from a trained Model
B would isolate the backbone effect; see "Limitations".

**H2, supported.** Stochastic rounding restores fp32 quality at the same 16-bit storage
cost:
- **Model C:** 0.959 vs 0.957 in fp32.
- **Model A:** 0.807 vs 0.811.

In any single step SR still leaves most weights unchanged (92.9% for C). But each weight
moves up with probability equal to the discarded fraction, so the update is kept in
expectation: the update ratio is 1.000, against 0.076 for RTN.

**Mixed control.** `mixed_bfloat16` keeps fp32 master weights, so nothing freezes, and
Model C matches fp32 (0.955 vs 0.957). This confirms that the RTN loss comes from weight
*storage*, not from bf16 *compute*. For Model A, mixed is lower (0.743 vs 0.811). With one
seed and 8 epochs we cannot tell whether bf16 compute noise matters for from-scratch
training or this is seed variance.

## #18: regularisation and unfrozen depth (Model C, fp32)

`experiments/figures/ablations/dropout_0.0/`, `dropout_0.5/`, `unfreeze_depth/`:

| Change vs reference (dropout 0.3, conv5 unfrozen) | val macro-F1 | Δ | lowest class recall | train − val accuracy gap | trainable params | time |
|---|---:|---:|---:|---:|---:|---:|
| reference | 0.957 | – | 0.792 | 1.3% | 15.0M | 345 s |
| dropout 0.0 | 0.963 | +0.006 | 0.800 | 1.5% | 15.0M | 345 s |
| dropout 0.5 | 0.958 | +0.000 | 0.795 | 0.4% | 15.0M | 347 s |
| **conv4 + conv5 unfrozen** | **0.972** | **+0.014** | **0.856** | 0.8% | 22.1M | 450 s |

- **Dropout barely matters here.** The three settings are within 0.006 macro-F1, which is
  less than we would expect from changing the seed alone. Dropout 0.5 shrinks the
  train–val accuracy gap (1.3% → 0.4%), but with 8 epochs there is little overfitting
  for it to remove. We keep 0.3.
- **Unfreezing one more stage is the largest gain** in this set: +0.014 macro-F1, and
  the weakest class improves from 0.792 to 0.856 recall. The cost is 7.1M more trainable
  parameters and about 30% more time per run. It is the strongest candidate for the
  final model (#26), and three seeds would confirm it.

## #20: weight-decay placement in bf16_rtn (H4)

`experiments/figures/ablations/decay_placement/` and `decay_placement_freeze/`
(Model C, bf16_rtn, weight decay 1e-4):

| Decay | val macro-F1 | freeze, all | update ratio, backbone | update ratio, head |
|---|---:|---:|---:|---:|
| none (`abl_precision_bf16_rtn`) | 0.835 | 96.9% | 0.0759 | 0.0200 |
| fused | 0.837 | 96.9% | 0.0759 | 0.0200 |
| separate | 0.839 | 96.9% | 0.0761 | 0.0202 |

**H4, not supported at this setting: no measurable effect of decay at all.** The three
runs agree within 0.004 macro-F1 and in their update ratios to three decimals. The
decoupled decay step is lr · wd · w ≈ 1e-5 · 1e-4 · 0.01 = 1e-11 per weight. That is six
orders of magnitude below half a bf16 step and far below the gradient step, so:
- with the "separate" placement it is rounded away entirely, as H4 predicts;
- with the "fused" placement it cannot survive by dithering either, because it can only
  ride along on optimizer steps that cross a rounding boundary, and 97% of those steps are
  frozen themselves.

The mechanism H4 describes does exist: `tests/test_precision.py::test_separate_decay_is_swallowed_but_fused_is_not`
shows it at lr 1e-3, wd 1e-2. But at the project's fine-tuning lr it is too small to
affect training. Testing H4 properly would need a weight decay about 100–1000× larger, or
the Model A learning rate.

## Bug found and fixed during these runs

The first `bf16_rtn` runs on the GPU logged **freeze_rate = 0.0000 in every epoch**, while
`bf16_sr` logged 40–70%. The cause was in `src/precision.py`: `round_to_bf16` was written
as `tf.cast(tf.cast(x, tf.bfloat16), tf.float32)`. On GPU, Keras compiles the train step
with XLA, and XLA's simplifier removes that f32 → bf16 → f32 pair as a no-op. So
round-to-nearest silently never happened. SR was unaffected because it works on the raw
bits.

`round_to_bf16` now rounds on the raw bits (add 0x7FFF plus the lowest kept bit, then
clear the low 16 bits). For finite values it is bit-identical to the cast pair: a new
test checks about 24,000 values, including exact ties. The two runs made before the fix
(`20261204-1547-modelA-precision_a_bf16_rtn-s42` and
`20261204-1623-modelC-decay_separate-s42`) were invalid. They were re-run after the fix
and left out of `experiments/log.csv`. All `bf16_rtn` numbers above come from the fixed
code.

## Limitations

- **One seed, 8 epochs.** Differences below about 0.01 macro-F1 (dropout, decay placement,
  mixed vs fp32 for C) should not be read as real effects. The final model (#26) uses
  seeds 42–44.
- **Random head in Model C.** `base.yaml` does not set `model.init_from`, so every Model C
  run starts from ImageNet weights with a random head at lr 1e-5. This affects all Model C
  runs equally, so the ablations stay comparable. It does exaggerate the bf16_rtn loss,
  because the head freezes too. A rerun with `init_from` pointing to the Model B weights
  would isolate the backbone.
- **Two Model A fp32 runs exist.** `20261204-1605-modelA-ref-s42` (Tech Lead, #16, up to
  30 epochs, stopped at 10, macro-F1 0.833) and `20261204-1537-modelA-ref-s42` (this
  study, capped at 8 epochs, 0.811). The precision comparison for Model A uses the
  8-epoch run, so all four modes share the same epoch budget.
