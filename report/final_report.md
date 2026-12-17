# FrostLeaf: When Fine-Tuning Silently Stops

**Weight-update underflow in pure-bf16 transfer learning for plant disease classification**

AIE231 Neural Networks, Alamein International University. Team: Mohamed Alaa (Tech Lead),
Ahmed Yasser (Model Architect), Mohamed Mostafa (Data Engineer), Muhammed Adel (Experimentation
Engineer), Marawan Khaled (Evaluation & Deployment).

> Every number in this report comes from `experiments/log.csv`, a run folder or a file under
> `experiments/figures/` (test and PlantDoc: `experiments/figures/final/`); none is typed by
> hand. Figures and tables are rebuilt by `notebooks/12_results.ipynb` into `report/figures/`.

---

## Abstract

A farmer who photographs a diseased leaf needs the right disease name to choose a
treatment. We classify 38 PlantVillage crop/disease classes with three models: a custom CNN
trained from scratch (A), a frozen ImageNet ResNet-50 with a new head (B), and the same
network with its last stages fine-tuned (C). On a leaf-grouped, leak-free validation split,
all three beat a logistic-regression baseline (macro-F1 0.617): A reaches 0.833, B 0.942 and
C 0.957 (0.972 with conv4 + conv5 unfrozen). We then store the weights in pure bfloat16
while keeping fp32 optimizer state. With round-to-nearest, fine-tuning Model C loses 96.9%
of its weight updates and drops to 0.835, below the frozen Model B; training from scratch
loses about half and drops far less. Stochastic rounding restores fp32 quality (0.959) at
the same 16-bit storage; a 3-seed re-run from Model B's trained weights confirms the freeze
(97.0% of updates lost) but shrinks its accuracy cost to 0.009. The final model (conv4 +
conv5 at lr 1e-4) reaches 0.984 ± 0.003 validation macro-F1 over 3 seeds and **0.983 ± 0.004
on the untouched test set**. On PlantDoc field photos the same model falls to **0.17 ± 0.01**
(leaf crops) and **0.13 ± 0.01** (whole photos): a lab-to-field gap of about 0.81–0.86 that no
amount of in-lab accuracy predicts.

## 1. Problem and data

**Task.** Input: an RGB leaf photo resized to 160 × 160 × 3, pixels in [0, 1]. Output: a
38-way softmax. Loss: sparse categorical cross-entropy with balanced class weights.
**Primary metric: macro-F1**, because a rare disease missed costs as much as a common one;
accuracy, per-class recall and one-vs-rest ROC-AUC are secondary.

**Data.** PlantVillage colour images (Hughes & Salathé 2015; Mohanty et al. 2016), and
PlantDoc field photos (Singh et al. 2019) as an external test of the lab-to-field gap. The
EDA (`notebooks/01_eda.ipynb`, `notebooks/figures/findings.md`) drove five decisions:

| Finding | Decision |
|---|---|
| 36.2× class imbalance (152 to 5,507 images) | Macro-F1, balanced class weights, per-class recall |
| 78.2% of images share a leaf with another photo; 227 leaves cross the official splits | Split by `leaf_id` (StratifiedGroupKFold) and assert no leaf is in two splits |
| 21 groups of byte-identical images, 5 across splits | Keep one copy per group; hash check in `check_no_leakage` |
| Diseases of the same crop look alike | Error analysis by crop; flip + rotation augmentation |
| Background brightness differs by up to 0.51 between classes | Possible shortcut; checked with Grad-CAM and on PlantDoc |

Final split: 34,633 train / 8,659 validation / 10,709 test images (train imbalance 37.7×).
PlantDoc: 2,186 usable photos over 27 shared classes (2,184 decode in the final scoring; see §6). The test split and PlantDoc are used
**once**, after the final model is frozen.

## 2. Research question and related work

bfloat16 keeps 8 significant bits, so an update smaller than half a bf16 step (about 0.4% of
the weight) rounds away. Fine-tuning uses small learning rates, so:

- **H1:** with pure-bf16 weight storage, fine-tuning (C, lr ≈ 1e-5) silently freezes most
  updates and ends near the frozen model (B); training from scratch (A, lr ≈ 1e-3) is far
  less affected.
- **H2:** stochastic rounding restores fp32-level fine-tuning at the same storage cost.
- **H3:** optimizers resist the freeze differently: SGD least, SGD + momentum more, Adam most.
- **H4:** weight decay applied as its own rounded step is swallowed; decay fused with the
  optimizer step partly survives.

**Prior work.** Gupta et al. (2015) showed that stochastic rounding makes 16-bit
fixed-point training work. Micikevicius et al. (2018) keep an fp32 master copy of the
weights because small updates vanish in fp16; Kalamkar et al. (2019) show bf16 mixed
precision matches fp32. **Zamirai et al. (2020) is the closest prior work:** in pure bf16
training, nearest rounding cancels small updates, and stochastic rounding or Kahan summation
recovers them. We do not claim to discover this effect.

**What is new here** (`report/related_work.md`): (1) *where* on the transfer-learning ladder
the loss happens, measured per step and per parameter group (backbone vs head) with
`freeze_rate` and `update_ratio`; (2) an isolated setting, bf16 weight storage with fp32
optimizer state, so the effect is weight-update underflow alone; (3) the optimizer and
weight-decay interactions (H3, H4); (4) whether the freeze matters on field photos.

## 3. Methods

**Models** (`src/models.py`; design notes `report/model_a_design.md`,
`report/model_b_c_design.md`):

| Model | Architecture | Trainable / total params | lr |
|---|---|---|---|
| A | Custom CNN from scratch (4 conv blocks, BatchNorm, global pooling, dropout) | 399,142 / 400,102 | 1e-3 |
| B | ImageNet ResNet-50, frozen, BatchNorm in inference mode, new dense head | 77,862 / 23,665,574 | 1e-3 |
| C | B with the last stage (conv5) fine-tuned; conv4 + conv5 in the #18 ablation | 15.0M (22.1M) / 23,665,574 | 1e-5 |

**Training** (`src/train.py`): Adam, batch 32, early stopping on validation loss (patience 5,
best weights restored), balanced class weights, flip + rotation on training images only,
fixed seeds, every run logged as one row of `experiments/log.csv` with curves and a run
folder.

**Precision modes** (`src/precision.py`): `fp32`; `mixed` (Keras `mixed_bfloat16`: bf16
compute, fp32 weights); `bf16_rtn` (weights stored in bf16 with round-to-nearest after every
step, fp32 optimizer state); `bf16_sr` (stochastic rounding). A custom `GradientTape` step
measures, per step and per group, the **freeze rate** (share of weights the optimizer tried
to change that rounding left unchanged) and the **update ratio** (applied |Δw| / intended
|Δw|).

**A bug that would have hidden H1.** On GPU, XLA removed the fp32 → bf16 → fp32 cast pair as
a no-op, so round-to-nearest silently never happened (freeze rate 0.0000). Rounding now
works on the raw bits and is bit-identical to the cast on about 24,000 test values; the two
affected runs were discarded and re-run.

## 4. Results (validation)

### 4.1 Models vs baselines

| Model | Val macro-F1 | Val accuracy |
|---|---|---|
| Majority class | 0.005 | 10.5% |
| Logistic regression (32 × 32 pixels) | 0.617 | 69.0% |
| A: CNN from scratch | 0.833 | 85.6% |
| B: ResNet-50 frozen | 0.942 | 95.3% |
| C: conv5 fine-tuned | 0.957 | 96.7% |
| C: conv4 + conv5 fine-tuned (#18) | 0.972 | 98.0% |

![Baselines vs models](figures/baselines_vs_models.png)

### 4.2 bf16 weight storage (H1, H2)

| Model | fp32 | mixed | bf16 RTN | bf16 SR | Updates lost, RTN (backbone) |
|---|---|---|---|---|---|
| C (lr 1e-5) | 0.957 | 0.955 | **0.835** | 0.959 | **96.9%** (update ratio 0.076) |
| A (lr 1e-3) | 0.811 | 0.743 | 0.756 | 0.807 | 50.9% (update ratio 0.80) |

**H1 supported.** Fine-tuning keeps only 7.6% of its intended change and falls below the
frozen Model B; training from scratch keeps 80%. **H2 supported:** stochastic rounding
still leaves most single steps unchanged, but each weight moves with probability equal to
the discarded fraction, so the update is kept in expectation (update ratio 1.000). The
mixed control matches fp32 for C, so the loss comes from weight *storage*, not bf16
*compute*.

**3-seed confirmation with a trained head** (Model C started from Model B's weights, 8
epochs, mean ± std over seeds 42–44, `experiments/figures/ablations/h1h2_seeds_fromB/`):

| Model C from Model B | Val macro-F1 | Updates lost, backbone / head | Update ratio (backbone) |
|---|---|---|---|
| fp32 | 0.9688 ± 0.0009 | 0% / 0% | 1.000 |
| bf16 RTN | 0.9594 ± 0.0014 | 97.0% / 99.7% | 0.092 |
| bf16 SR | 0.9685 ± 0.0032 | 93.5% / 99.2% | 1.000 |

Round-to-nearest still loses 97.0% of backbone updates in every seed, so the freeze is
confirmed. But with a trained head the accuracy cost shrinks from −0.122 (random head) to
−0.009, still 7–10× the seed spread: round-to-nearest keeps about two thirds of
fine-tuning's gain over Model B while applying under a tenth of the intended update.
**H1's mechanism holds; "ends up close to Model B" does not once the head is trained.**
**H2 holds:** stochastic rounding matches fp32 at the same 16-bit storage.

![H1/H2 update ratio and validation loss, 3 seeds](figures/h1_h2_freeze.png)

### 4.3 Optimizer and weight decay (H3, H4)

| Optimizer | fp32 | bf16 RTN | Freeze rate (RTN) |
|---|---|---|---|
| SGD | 0.210 | 0.017 | 99.93% |
| SGD + momentum | 0.878 | 0.023 | 99.93% |
| Adam | 0.957 | 0.835 | 96.9% |

**H3 partly supported.** Adam resists the freeze far better than both SGD variants, but SGD
and SGD + momentum freeze identically, so the predicted SGD < momentum ordering does not
hold; plain SGD also barely trains at lr 1e-5 even in fp32. **H4 not supported at this
setting:** decay of 1e-4 at lr 1e-5 is about 1e-11 per weight, far below half a bf16 step,
so neither placement changes anything (0.835 / 0.837 / 0.839). The mechanism exists at
larger decay (`tests/test_precision.py`).

### 4.4 Data and tuning ablations (#21–#23)

- **Class weights:** off raises overall macro-F1 (0.963 vs 0.957) but lowers mean recall on
  the 5 smallest classes (0.935 vs 0.947); kept on.
- **Augmentation:** none reaches 0.971 at 8 epochs on lab photos, but flip + rotation nearly
  halves the train–validation loss gap (0.075 → 0.042); kept for field photos.
- **Learning rate:** 1e-4 (0.967) > 1e-5 (0.957) > 1e-6 (0.877). **Batch size** at lr 1e-4:
  32 (0.967) > 16 (0.961) > 64 (0.956).

![All Phase 3 ablations](figures/ablations.png)

### 4.5 Error analysis (#25)

| Model | Validation errors | Same-crop share | Corn Common rust background ratio |
|---|---|---|---|
| A | 1,251 | 58% | 1.98 |
| B | 407 | 74% | 1.24 |
| C | 286 | 72% | 1.45 |

Pretrained features cut errors by 77% from A to C, and what remains is mostly diseases of
the same crop (e.g. tomato target spot vs spider mites, corn grey leaf spot vs northern leaf
blight). Grad-CAM shows Model A leaning hardest on the black lab background for Corn Common
rust, the shortcut the EDA flagged.

## 5. Final model and test results

Final configuration chosen on validation (`configs/final.yaml`): Model C, conv4 + conv5
unfrozen, lr **1e-4**, batch 32, Adam, fp32, balanced class weights, flip + rotation, up to
30 epochs with early stopping (patience 5). The learning rate was picked on validation with
seed 42: lr 1e-4 reached 0.9862 val macro-F1 against 0.9778 for lr 1e-5. The configuration
was then frozen and trained with seeds 42, 43 and 44 (#26):

| Seed | Epochs (best) | Val macro-F1 | Val accuracy |
|---|---|---|---|
| 42 | 15 (10) | 0.9849 | 98.79% |
| 43 | 24 (19) | 0.9862 | 98.83% |
| 44 | 18 (13) | 0.9805 | 98.56% |

| Metric (mean ± std, seeds 42–44) | Validation | PlantVillage test | PlantDoc (field) |
|---|---|---|---|
| Macro-F1 | 0.9839 ± 0.0030 | 0.9831 ± 0.0037 | 0.1722 ± 0.0121 (crops) / 0.1264 ± 0.0123 (photos) |
| Accuracy | 0.9873 ± 0.0015 | 0.9866 ± 0.0020 | 0.1647 ± 0.0251 (crops) / 0.1352 ± 0.0118 (photos) |

![Final model learning curves](figures/final_learning_curves.png)

Fine-tuning two ResNet-50 stages at the higher learning rate, with a longer budget, adds
about 0.012 over the best Phase 3 setting (0.972) and 0.027 over Model C (0.957).

**Test set** (10,709 images, scored once by `python -m src.final_eval`, `scored.json` guards
against a second scoring). Test macro-F1 is within 0.001 of validation, so the leaf-grouped
split did its job: no leakage inflated the validation number. Recall is above 0.92 for every
class; the weakest are the two corn leaf blights (0.925 and 0.936), the pair the Phase 3 error
analysis already flagged.

**PlantDoc** (27 shared classes):

![Lab vs field](figures/lab_to_field.png)


| Set | Images | Macro-F1 | Accuracy | Gap to PlantVillage test, same classes |
|---|---|---|---|---|
| PlantVillage test, PlantDoc classes only | 7,564 | 0.9816 ± 0.0041 | 0.9828 ± 0.0018 | – |
| PlantDoc leaf crops (one box per leaf) | 7,371 | 0.1722 ± 0.0121 | 0.1647 ± 0.0251 | 0.8094 ± 0.0149 |
| PlantDoc full photos | 2,184 | 0.1264 ± 0.0123 | 0.1352 ± 0.0118 | 0.8552 ± 0.0083 |

The model does not transfer to field photos. Cropping to the leaf helps a little (0.17 vs
0.13), so clutter around the leaf is part of the problem, but not most of it. Only one class
(corn grey leaf spot) is recalled above 0.5 on PlantDoc crops; tomato mosaic virus and healthy
tomato leaves are never recognised. Combined with the Grad-CAM finding that Model A leans on
the black lab background, this is the expected failure of a model trained on one photographic
setting: it learned PlantVillage's lighting and backgrounds along with the disease. The
fix is data, not architecture: train or fine-tune on field photos (or heavy background and
lighting augmentation) and re-measure on PlantDoc.

**Error analysis** (`python -m src.final_errors` on the saved predictions, no rescoring; a
*consistent* error is one all three seeds make the same way). On the test set only 27 of
10,709 images are consistent errors: 19 are a look-alike disease of the same crop, 7 the wrong
crop and 1 healthy vs diseased. On PlantDoc leaf crops the seeds make 6,157 ± 185 errors out
of 7,371, and the type changes: 2,807 ± 427 per seed name the wrong crop and 2,301 ± 801
predict a class PlantDoc does not even contain (most often *Corn: healthy*: 586 of the 844
leaves all three seeds get wrong this way), so
the model is not confusing similar diseases, it is failing to recognise the plant. The most
confident errors and their Grad-CAM images are in `experiments/figures/final/errors/`.

## 6. Limitations

- Phase 3 comparisons are **one seed and 8 epochs**; differences under about 0.01 macro-F1
  should not be read as effects. Final claims use 3 seeds.
- In #19, Model C started with a **random head**, which also freezes in bf16 RTN and
  exaggerates the drop; the 3-seed re-run from Model B's weights isolates the backbone.
- The #21–#24 runs ran on a Mac CPU and the #17–#20 references on a Colab GPU; small numeric
  differences across hardware are possible. The final model's step 1 ran on a Colab T4 and
  its 3 seeds on a Kaggle T4 (Colab's free GPU quota ran out). `--deterministic` makes a run
  repeatable on the same hardware and software, but a rerun of the same configuration on
  another machine matched for 3 epochs and then drifted, so the 3-seed spread is the honest
  error bar.
- The bf16 setting is simulated (bf16 storage, fp32 optimizer state) in a custom train step,
  not native bf16 hardware training.
- PlantVillage photos are taken on uniform backgrounds; PlantDoc has few images in some
  classes, so its per-class results are indicative.
- The final scoring ran on CPU. Its PlantVillage images came from the dataset's original
  GitHub repository rather than the Hugging Face copy; every one of the 54,001 files matches the
  MD5 in `data/splits/`, and re-scoring seed 42 on validation reproduced its recorded accuracy
  and macro-F1 exactly before the test set was opened. Two of the 2,186 PlantDoc photos could
  not be decoded and are skipped (2,184 scored).

## 7. Reproduction

One command reproduces the final test numbers from a fresh clone (`README.md`, #30):

```
pip install -r requirements.txt && python data/download.py
python -m src.reproduce          # downloads the 3 final weights, re-scores the test split
```

It re-scores the test split with the 3 final weights (from the `final-model-weights` release)
into `experiments/reproduce/` and compares every run with the committed #28 results. Run in a
separate checkout, it matched all 12 numbers (macro-F1 and accuracy, test and its PlantDoc-class
subset, 3 seeds) within 0.001; every difference was 0.0000. `--retrain` trains
`configs/final.yaml` from scratch (about 3 GPU-hours) and checks the mean within 0.01, since
training is not bit-exact across machines. Every table and figure in this report is rebuilt by
`notebooks/12_results.ipynb` from saved files, with no GPU or dataset.

## 8. Contributions

Who did what, by GitHub history (issues and merged PRs):

| Member | Code | Runs and analysis |
|---|---|---|
| Mohamed Alaa | Repo, `src/config.py`, `src/train.py`, `src/baselines.py`, `src/reproduce.py`, EDA notebook, `notebooks/12_results.ipynb`, cache fix, project website | Baselines, Model A (#16), #21–#24 runs, final model (#26), the one-time #28 scoring run, #30 check, report |
| Ahmed Yasser | `src/precision.py` (incl. the XLA fix), `src/models.py` (A/B/C) | #17 reference runs, #18–#20 ablations, H1/H2 seeds |
| Mohamed Mostafa | `src/data.py`, splits, PlantDoc mapping, `src/compare_runs.py` | #21/#22 setup, PlantDoc loader |
| Muhammed Adel | `src/experiment_log.py`, timing notebook, #23/#24 configs and plan | Colab timing runs |
| Marawan Khaled | `src/evaluate.py`, `src/error_analysis.py`, `src/final_eval.py`, `src/final_errors.py`, `src/predict.py`, Gradio app | #25 analysis tooling, #28 scoring and error-analysis code, #29 demo |

## 9. AI-use statement

Each member writes their own statement below: which tools they used, for what, and how they
checked the output.

- **Mohamed Alaa:** [to write]
- **Ahmed Yasser:** [to write]
- **Mohamed Mostafa:** [to write]
- **Muhammed Adel:** [to write]
- **Marawan Khaled:** [to write]

## References

- Gupta, Agrawal, Gopalakrishnan, Narayanan. Deep Learning with Limited Numerical Precision. ICML 2015. arXiv:1502.02551.
- Micikevicius et al. Mixed Precision Training. ICLR 2018. arXiv:1710.03740.
- Kalamkar et al. A Study of BFLOAT16 for Deep Learning Training. 2019. arXiv:1905.12322.
- Zamirai, Zhang, Aberger, De Sa. Revisiting BFloat16 Training. 2020. arXiv:2010.06192.
- Hughes & Salathé. An open access repository of images on plant health. 2015. arXiv:1511.08060.
- Mohanty, Hughes & Salathé. Using Deep Learning for Image-Based Plant Disease Detection. Frontiers in Plant Science, 2016.
- Singh et al. PlantDoc: A Dataset for Visual Plant Disease Detection. 2019. arXiv:1911.10317.
- Ahmad, El Gamal, Saraswat. Toward Generalization of Deep Learning-Based Plant Disease Identification Under Controlled and Field Conditions. IEEE Access, 2023.
