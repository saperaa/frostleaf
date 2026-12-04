# Phase 3 experimentation plan: learning rate, batch size and optimizer (#23, #24)

Owner: Experimentation Engineer. Model: C (ResNet-50, last block fine-tuned) at 160 px.
Every number reported here is **validation** macro-F1 first, accuracy second; the test
set and PlantDoc stay untouched until Phase 4 (#28).

## 1. What the two issues ask

| Issue | Question | Runs (one factor each) |
|---|---|---|
| #23 | Which learning rate fine-tunes Model C best? | lr 1e-4, 1e-5, 1e-6 at batch 32 |
| #23 | At that learning rate, does batch size matter? | batch 16, 32, 64 |
| #24 (H3) | Is the bf16 freeze worst for SGD and least for Adam? | {SGD, SGD+momentum, Adam} x {fp32, bf16_rtn} |

## 2. Runs, and which ones are reused

Three cells are not trained again, because they share every setting with a run another
member already makes (Phase 3 plan, "Experiment matrix"):

| Cell | Same settings as | Comes from |
|---|---|---|
| lr 1e-5, batch 32, Adam, fp32 | `base.yaml` | #17 Model C reference run |
| Adam, bf16_rtn | `abl_precision_bf16_rtn.yaml` | #19 precision ablation |

New runs (8), in this order:

| # | Config | Changes from base | Needed before it |
|---|---|---|---|
| 1 | `abl_lr_1e-4.yaml` | lr 1e-4 | #17 merged |
| 2 | `abl_lr_1e-6.yaml` | lr 1e-6 | #17 merged |
| 3 | `abl_batch_16.yaml` | batch 16 | best lr chosen from runs 1, 2 and the reference |
| 4 | `abl_batch_64.yaml` | batch 64 | as run 3 |
| 5 | `abl_optimizer_sgd.yaml` | SGD | #17 merged |
| 6 | `abl_optimizer_sgd_bf16_rtn.yaml` | SGD, bf16_rtn | run 5 (its fp32 partner) |
| 7 | `abl_optimizer_sgd_momentum.yaml` | SGD + momentum 0.9 | #17 merged |
| 8 | `abl_optimizer_sgd_momentum_bf16_rtn.yaml` | SGD + momentum, bf16_rtn | run 7 |

**Choosing the best lr.** The highest validation macro-F1 among lr 1e-4, 1e-5 (reference)
and 1e-6. If it is not 1e-5, the two batch configs change `inherit:` to that
`abl_lr_*.yaml`, so they still change one factor (batch size) from the chosen point.
`tests/test_lr_batch_optimizer_configs.py` checks that each config changes exactly what
it claims.

## 3. Why these choices (what the books say)

* **The learning rate is the factor to tune first.** Goodfellow et al., *Deep Learning*,
  ch. 11.4.1 (PDF p. 446, Fig. 11.1): training error against learning rate is U-shaped,
  and it rises sharply above the best value. Géron, *Hands-On ML* 2nd ed., ch. 10
  (PDF p. 355): "arguably the most important hyperparameter". So #23 starts with lr.
* **Values on a log scale.** 1e-4, 1e-5, 1e-6 are a factor of 10 apart, the spacing
  Goodfellow recommends for grid search (ch. 11.4.3, PDF p. 450: a learning rate
  "taken within the set {.1, .01, 10^-3, 10^-4, 10^-5}").
* **One factor at a time, then the next one at the best value.** This is cheaper than the
  3 x 3 grid Goodfellow describes for up to three hyperparameters (ch. 11.4.3, PDF
  p. 448): 6 runs instead of 9. The price: it can miss an interaction, because the
  best batch size might depend on the lr. The report must say so.
* **Batch size changes the gradient noise, not only the speed.** Goodfellow ch. 8.1.3
  (PDF p. 295): larger batches give a more accurate gradient "with less than linear
  returns", and small batches can act as a regularizer. With the lr held fixed, batch 64
  takes half as many steps per epoch as batch 32 (542 vs 1,083), so the report should
  compare curves by epoch *and* note the step count.
* **Momentum multiplies the step by up to 10.** Géron ch. 11 (PDF pp. 381-383): with
  beta = 0.9 the terminal velocity is 10 x the gradient x the lr. Adam divides the
  momentum by the root of the squared-gradient average (Goodfellow ch. 8.5.3, PDF
  p. 325), so its step is about the lr itself, whatever the gradient size. That is why H3
  predicts SGD freezes most and Adam least (worked numbers in section 4).
* **Log everything, fix the seed.** Huyen, *Designing ML Systems*, ch. 6 (PDF pp.
  206-213): experiment tracking and versioning, and a fixed random seed so others can
  reproduce a result; Chen et al., *Reliable ML* (PDF p. 84): deep learning is highly
  sensitive to hyperparameters. Every run goes through `src/train.py`, seed 42, and adds
  one row to `experiments/log.csv`.
* **Protect long runs from disconnects.** Lakshmanan et al., *ML Design Patterns*,
  pattern 12 "Checkpoints" (PDF p. 165): store the training state periodically. A free
  Colab session can drop; the runner notebook copies `experiments/` to Drive after every
  run. (A `BackupAndRestore` callback in `train.py` would let a dropped run resume; that
  is a suggestion for the Tech Lead, who owns `train.py`.)

## 4. What we expect before running (so the result can surprise us)

A bf16 weight only changes when the step is larger than half the gap to the next bf16
number (half a ULP). For a weight near |w| = 0.01, the bf16 ULP is 2^-14 = 6.1e-5, so
the step must exceed about 3.05e-5.

| Optimizer, lr 1e-5 | Step size per weight | Above 3.05e-5? |
|---|---|---|
| SGD | lr x abs(g) = 1e-5 x 1e-3 = 1e-8 (if abs(g) is about 1e-3) | no: almost all steps lost |
| SGD + momentum | up to 10 x that = 1e-7 | no |
| Adam | about lr = 1e-5 | no, but 1,000 x closer than SGD |

The gradient size 1e-3 is an assumption; the runs measure the real effect through
`mean_freeze_rate` and `mean_update_ratio`. The prediction, then: in bf16_rtn all three
freeze heavily at lr 1e-5, with the order SGD >= SGD + momentum >= Adam. The Phase 1
sanity table (5,699-parameter MLP) already shows that order: update ratio 0.020 (SGD),
0.023 (momentum) and 0.039 (Adam).

**A trap to avoid.** Plain SGD at lr 1e-5 also learns slowly in **fp32**, so its macro-F1
will be low for a reason that has nothing to do with bf16. H3 is therefore answered by
the **gap** inside each optimizer (fp32 vs bf16_rtn, same optimizer), not by comparing
SGD's F1 with Adam's.

## 5. Compute budget

From the T4 timing (#11) at 160 px: about 216 s per epoch with bf16_sr (fp32 is a little
faster), before the image cache (#13) made later epochs quicker. A run may last up to 30
epochs (early stopping with patience 5 usually ends it sooner), so a run can take
over an hour. Plan one run per Colab session, start each session with a 1-epoch smoke run
on 5% of the data, and save `experiments/` to Drive after each run. The 8 runs take
several sessions; two Google accounts can run two configs at once.

## 6. What gets reported

For each issue, the PR that adds the runs gives:
* the log rows (`experiments/log.csv`) and curves (`experiments/curves/<run_id>.png`);
* a table: config, val macro-F1, val accuracy, epochs run, mean freeze rate, mean
  update ratio, train time;
* for #24, one paragraph: is H3 supported or not, with the numbers.
