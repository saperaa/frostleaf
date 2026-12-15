# H1/H2 with 3 seeds and a trained head (#48, Phase 4)

#19 tested H1/H2 with one seed, and Model C started with a **random** head. In bf16_rtn
that head froze along with the backbone, so the drop it measured (0.957 → 0.835) mixed
two effects. This re-run removes that confound and adds error bars:

- **Start:** Model C starts from Model B's trained weights, head included
  (`model.init_from`: the seed-42 Model B run `20261204-1645-modelB-ref-s42`, val
  macro-F1 0.942).
- **Modes:** fp32, bf16_rtn and bf16_sr. Configs: `configs/abl_fromB_{fp32,bf16_rtn,bf16_sr}.yaml`.
- **Seeds:** 42, 43 and 44. Every run starts from the same Model B, so the seed changes
  only Model C's training (data order, dropout, stochastic rounding).
- **Budget:** at most 8 epochs (the #19 budget) with `--deterministic`, as Phase 4 rule 3
  requires, plus everything else from `configs/base.yaml`. Validation set only.

Command for every run: `python -m src.train --config <cfg> --seed <s> --author homd11 --epochs 8 --deterministic`.

## Results (mean ± sample std over 3 seeds)

Built from the 9 `abl_fromB_*` rows in `experiments/log.csv` and their run folders with
`python -m src.freeze_summary --name h1h2_seeds_fromB --run fp32=<run> ...` (one `--run`
per seed). Outputs are in `experiments/figures/ablations/h1h2_seeds_fromB/`:
`freeze_seeds.md`/`.csv` (this table), `freeze_per_run.csv` (every run with its ID) and
`freeze_per_epoch_seeds.png`.

| Model C, from Model B | val macro-F1 | val accuracy | updates lost, backbone | updates lost, head | update ratio, backbone | update ratio, head |
|---|---|---|---|---|---|---|
| fp32 | **0.9688 ± 0.0009** | 0.9762 ± 0.0007 | 0.0% | 0.0% | 1.000 | 1.000 |
| bf16_rtn | **0.9594 ± 0.0014** | 0.9664 ± 0.0011 | **97.0%** (± <0.1) | **99.7%** | **0.092** ± 0.000 | **0.016** |
| bf16_sr | **0.9685 ± 0.0032** | 0.9754 ± 0.0024 | 93.5% | 99.2% | 1.000 | 1.000 |

Per seed (val macro-F1):

| | seed 42 | seed 43 | seed 44 |
|---|---|---|---|
| fp32 | 0.9679 | 0.9689 | 0.9697 |
| bf16_rtn | 0.9578 | 0.9605 | 0.9599 |
| bf16_sr | 0.9705 | 0.9701 | 0.9648 |

For reference (single seed, from #17/#19): Model B (frozen backbone) 0.942; Model C with a
random head: fp32 0.957, bf16_rtn 0.835, bf16_sr 0.959.

## H1: does fine-tuning freeze in pure-bf16 storage?

**The freeze itself is confirmed, and it is very stable.**
- In bf16_rtn, **97.0%** of the backbone updates the optimizer makes are rounded away
  in every seed (the spread across seeds is under 0.1 percentage points). Only **9.2%**
  of the intended change is applied (update ratio 0.092).
- The head, now trained, freezes even more: 99.7% of its updates are lost and 1.6% of
  the intended change is applied.
- The rate is flat from the first epoch to the last (96.6–97.1% per epoch), so it is a
  property of the learning rate and the weight scale, not of a training phase.

**The cost in accuracy is real but much smaller than #19 suggested.**
- bf16_rtn ends **0.009** below fp32 (0.9594 vs 0.9688). That gap is 7–10 times the
  seed-to-seed spread, so it is not noise.
- But it is a far cry from #19's −0.122. Most of that loss came from the random head
  being unable to learn.
- Starting from Model B (0.942), fp32 fine-tuning gains +0.027 in 8 epochs, and
  bf16_rtn gains +0.017. So round-to-nearest keeps about **two thirds of the
  fine-tuning gain while applying under a tenth of the intended update.** The few
  updates that survive are the largest relative to their weights, and they carry most
  of the useful change.
- Validation loss in bf16_rtn is still falling at epoch 8 (0.127 → 0.110 for seed 42,
  against 0.079 in fp32). So fine-tuning is **throttled, not stopped**.

**Verdict:**
- **Mechanism: supported.** Pure-bf16 storage silently discards almost all fine-tuning
  updates.
- **Outcome: not supported as stated.** With a trained head, the "ends up close to
  Model B" part of H1 does not hold: bf16_rtn ends much closer to fp32 Model C than to
  Model B within this budget. The #19 result below Model B was an artefact of the
  random head.

## H2: does stochastic rounding restore fp32 fine-tuning?

**Supported.** bf16_sr reaches **0.9685 ± 0.0032**, which is indistinguishable from
fp32 (0.9688 ± 0.0009), at the same 16-bit storage cost.
- Within any single step SR still leaves 93.5% of backbone updates unchanged.
- But each weight moves to the next bf16 value with probability equal to the discarded
  fraction, so the update survives *in expectation*: the update ratio is 1.000, against
  0.092 for round-to-nearest.
- SR's seed spread is the largest of the three modes (seed 44: 0.9648). That fits the
  extra randomness it injects, but with n = 3 we do not claim a difference in variance.

## Notes and limitations

- **n = 3 seeds, one Model B.** All seeds share the seed-42 Model B as their start, so
  the error bars cover Model C's training only, not Model B's.
- **8-epoch budget, as in #19.** fp32 was still improving slightly at epoch 8, and so
  was bf16_rtn, more slowly. The final model (#26) uses up to 30 epochs. A longer budget
  might narrow the RTN gap or widen it; we did not test that.
- **Two GPUs.** No L4 or A100 was free on Colab during these runs, so to finish in time
  they were split:
  - Colab T4: seed 42 (all three modes) and seed 44 bf16_sr.
  - RTX 3060 (WSL): seeds 43 and 44 (fp32, bf16_rtn).

  `--deterministic` makes each run repeatable on its own GPU type, but the two GPUs can
  differ in the last bits. Within each mode the seed spread is small and shows no split
  by machine (for example bf16_rtn: 0.9578 T4, 0.9605 and 0.9599 3060).
- **Run IDs.** They carry the clock of the machine that trained them (the Colab VM or
  the PC), so their times are not comparable across machines.
- **Weights.** Model B's weights come from Drive through their share link
  (`notebooks/08_h1_h2_seeds.ipynb`). The 9 Model C weight files are not committed
  (Phase 4 rule 3).

## For `report/final_report.md`, section 4.2 (replaces **[Homd11 H1/H2 seeds]**)

> 3-seed confirmation with a trained head (Model C started from Model B; 8 epochs; mean ±
> std over seeds 42–44; `experiments/figures/ablations/h1h2_seeds_fromB/`): fp32 0.9688 ±
> 0.0009, bf16_rtn 0.9594 ± 0.0014, bf16_sr 0.9685 ± 0.0032. bf16_rtn still loses 97.0% of
> backbone updates (update ratio 0.092) in every seed, so the freeze is confirmed, but the
> accuracy cost shrinks from −0.122 (random head, #19) to −0.009: round-to-nearest keeps
> about two thirds of fine-tuning's gain over Model B while applying under a tenth of the
> intended update. H1's mechanism holds; "ends up close to Model B" does not once the head
> is trained. H2 holds: stochastic rounding matches fp32 with the same storage.
