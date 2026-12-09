# Phase 3 remaining results: data ablations (#21, #22), tuning (#23), optimizer study (#24, H3) and error analysis (#25)

All 10 new runs: **Model C** (ResNet-50, `conv5` unfrozen, random head, ImageNet base in `training=False`), seed 42, 160 px, capped at **8 epochs** (matching the #17 reference budget), EarlyStopping on `val_loss` (patience 5, `restore_best_weights=True`), **validation set only** (`8,659` images; the PlantVillage test split and PlantDoc remain untouched until Phase 4).

Trained locally on Apple M1 CPU (TensorFlow 2.21.0, Keras 3.15.1) so every run uses the exact pinned environment and completes without Colab disconnects. Note that these 10 runs ran on the Mac CPU while the #17–#20 reference runs ran on a Colab GPU, so small numeric differences across hardware are possible. Every number below comes from `experiments/log.csv`, `experiments/runs/<run_id>/`, `experiments/figures/ablations/` (`src.compare_runs`) and `experiments/figures/<run_id>/` (`src.error_analysis`).

Reference run reused from #17 (`report/phase3_model_results.md`):
- **Model C reference (`base.yaml`):** `20261204-1640-modelC-ref-s42` — Adam, lr `1e-5`, batch `32`, `fp32`, balanced class weights, `flip + rotate` augmentation → **val macro-F1 `0.9573`**, val accuracy `0.9669`, best `val_loss` epoch 8.
- **Adam `bf16_rtn` (`abl_precision_bf16_rtn.yaml`, #19):** `20261204-1653-modelC-precision_bf16_rtn-s42` → val macro-F1 `0.8346`, freeze rate `96.91%`, update ratio `0.0756`.

---

## 1. #21: Class-imbalance ablation (balanced class weights on vs. off)

Outputs: `experiments/figures/ablations/classweights/` (`summary.md`, `per_class_recall.csv`, `per_class_recall.png`, `curves.png`).

| Metric | Class weights on (`REF`) | Class weights off (`20261207-2357`) | Off − On |
|---|---:|---:|---:|
| **val macro-F1** | 0.9573 | **0.9634** | +0.0061 |
| val accuracy | 0.9669 | **0.9732** | +0.0064 |
| val macro ROC-AUC | – | 0.9997 | – |
| **mean recall, 5 smallest classes** | **0.9472** | 0.9345 | **−0.0128** |
| **lowest per-class recall** | **0.7917** | 0.7792 | **−0.0124** |
| best epoch (`val_loss`) | 8 | 8 | 0 |
| loss gap at best epoch (`val − train`) | **0.0419** | 0.0518 | +0.0099 |
| accuracy gap at best epoch (`train − val`) | **0.0126** | 0.0140 | +0.0014 |

Per-class recall on the 5 smallest training classes:

| Class | Train images | Val images | Recall (on) | Recall (off) | Off − On |
|---|---:|---:|---:|---:|---:|
| Potato: healthy | 96 | 24 | 0.792 | 0.833 | +0.042 |
| Raspberry: healthy | 171 | 38 | 1.000 | 1.000 | 0.000 |
| Apple: Cedar apple rust | 179 | 44 | 0.977 | 0.955 | −0.023 |
| Peach: healthy | 231 | 58 | 1.000 | 0.983 | −0.017 |
| Tomato: Tomato mosaic virus | 246 | 61 | **0.967** | 0.902 | **−0.066** |

**Takeaway.** Turning class weights off raises headline macro-F1 slightly (+0.0061, within typical single-seed noise), because unweighted cross-entropy concentrates gradient steps on frequent classes in an 8-epoch budget. However, it hurts rare-class protection: mean recall on the 5 smallest classes drops by **−1.28 percentage points**, lowest single-class recall falls from `0.792` to `0.779` (*Corn Gray leaf spot*), and *Tomato mosaic virus* drops from `0.967` to `0.902` (−6.6 pp). Because missing a rare crop disease is the primary error cost defined in Section 1, we **keep balanced class weights** in the final pipeline.

---

## 2. #22: Augmentation ablation (`flip + rotate` vs. none)

Outputs: `experiments/figures/ablations/augmentation/` (`summary.md`, `per_class_recall.csv`, `per_class_recall.png`, `curves.png`). Augmentation is applied to the training split only (`tests/test_data_ablations.py`).

| Metric | No augmentation (`20261208-0206`) | `flip + rotate` (`REF`) | Aug − None |
|---|---:|---:|---:|
| **val macro-F1** | **0.9709** | 0.9573 | −0.0136 |
| val accuracy | **0.9797** | 0.9669 | −0.0128 |
| mean recall, 5 smallest classes | **0.9615** | 0.9472 | −0.0143 |
| lowest per-class recall | **0.8283** (*Apple scab*) | 0.7917 (*Potato healthy*) | −0.0366 |
| best epoch (`val_loss`) | 8 | 8 | 0 |
| **loss gap at best epoch (`val − train`)** | **0.0750** | **0.0419** | **−0.0331** |
| **accuracy gap at best epoch (`train − val`)** | **0.0161** | **0.0126** | **−0.0034** |

**Takeaway.** Within a short 8-epoch budget on PlantVillage's uniform lab photography, disabling augmentation reaches higher in-distribution validation macro-F1 (`0.9709` vs. `0.9573`), because every epoch sees clean, upright lab leaves rather than rotated variants. Crucially, however, `flip + rotate` **nearly halves the overfitting loss gap** (`0.0750 → 0.0419`, −44%) and reduces the accuracy gap (`1.61% → 1.26%`). On field photos (PlantDoc in Phase 4), where leaf orientation and framing vary widely, keeping augmentation is the safer regularisation choice — and training for more than 8 epochs in Phase 4 removes the short-budget convergence penalty.

---

## 3. #23: Systematic hyperparameter tuning (learning rate, then batch size)

Following `report/experimentation_plan_phase3.md`, we tuned one factor at a time: first learning rate (3 values on a log scale at batch 32), then batch size (3 values at the winning learning rate).

### 3.1 Learning rate study (Model C, Adam, batch 32, fp32)

| Learning rate | Run | Config | Val macro-F1 | Val accuracy | Macro ROC-AUC | Best epoch | Train loss (last) | Val loss (last) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `1e-4` | `20261208-0419-modelC-lr_1e-4-s42` | `abl_lr_1e-4.yaml` | **0.9666** | **0.9767** | **0.9998** | 8 | 0.0630 | **0.0788** |
| `1e-5` (ref) | `20261204-1640-modelC-ref-s42` | `base.yaml` | 0.9573 | 0.9669 | – | 8 | 0.0620 | 0.1039 |
| `1e-6` | `20261208-0621-modelC-lr_1e-6-s42` | `abl_lr_1e-6.yaml` | 0.8772 | 0.8988 | 0.9975 | 8 | 0.4050 | 0.3123 |

- **`lr = 1e-4` wins** by `+0.0093` macro-F1 over `1e-5` (`0.9666` vs. `0.9573`) and achieves the lowest validation loss (`0.0788`).
- **`lr = 1e-6` clearly underfits** within 8 epochs (`0.8772` macro-F1, `val_loss = 0.3123`), with errors concentrated on fine-grained tomato blights (*Tomato Early blight* recall `0.531`).
- Note on the bf16 study: `1e-5` remains the deliberate reference LR for the precision ablations (H1–H4) because it sits below half a bf16 ULP for pretrained ResNet-50 weights, whereas `1e-4` is the stronger LR for fp32 fine-tuning.

### 3.2 Batch size study at the best learning rate (`lr = 1e-4`, Adam, fp32)

Because `1e-4` beat `1e-5`, two one-factor configs were generated inheriting from `abl_lr_1e-4.yaml` (`configs/abl_batch_16_lr1e-4.yaml`, `configs/abl_batch_64_lr1e-4.yaml`):

| Batch size | Steps / epoch | Run | Config | Val macro-F1 | Val accuracy | Best epoch | Val loss (last) |
|---:|---:|---|---|---:|---:|---:|---:|
| 16 | 2,165 | `20261208-0831-modelC-batch_16_lr1e-4-s42` | `abl_batch_16_lr1e-4.yaml` | 0.9613 | 0.9724 | 5 | 0.1648 |
| **32** | **1,083** | `20261208-0419-modelC-lr_1e-4-s42` | `abl_lr_1e-4.yaml` | **0.9666** | **0.9767** | **8** | **0.0788** |
| 64 | 542 | `20261208-1032-modelC-batch_64_lr1e-4-s42` | `abl_batch_64_lr1e-4.yaml` | 0.9555 | 0.9666 | 6 | 0.1282 |

- **Batch 32 is the clear sweet spot** at `lr = 1e-4` (`0.9666` macro-F1, smooth improvement all the way to epoch 8).
- **Batch 16** takes twice as many noisy steps per epoch (`2,165`), peaks early at epoch 5, and then overfits (`val_loss` rises to `0.1648` by epoch 8; *Corn Northern Leaf Blight* recall drops to `0.603`).
- **Batch 64** takes half as many steps per epoch (`542`) and peaks at epoch 6 (`0.9555`, −0.0111 vs. batch 32).
- *Limitation (as noted in the plan):* one-factor-at-a-time search does not test batch size × learning rate interactions (e.g. linear LR scaling at batch 64).

---

## 4. #24: Optimizer × precision study (Hypothesis H3)

All six cells use Model C, `lr = 1e-5`, batch `32`, 8 epochs, seed `42`. Per `report/experimentation_plan_phase3.md`, H3 is evaluated by the **within-optimizer drop (`fp32 → bf16_rtn`)** and the measured freeze metrics — not by comparing raw SGD F1 to Adam F1.

| Optimizer | `fp32` val macro-F1 (`run_id`) | `bf16_rtn` val macro-F1 (`run_id`) | Drop (`fp32 → bf16_rtn`) | Freeze rate (all / backbone / head) | Update ratio (all / backbone / head) |
|---|---:|---:|---:|---|---|
| **SGD** | 0.2095 (`1231-optimizer_sgd`) | **0.0165** (`1431-optimizer_sgd_bf16_rtn`) | **−0.1930** (−92% rel.) | **99.93%** / 99.93% / 99.92% | **0.0042** / 0.0040 / 0.0098 |
| **SGD + momentum (0.9)** | **0.8779** (`1631-optimizer_sgd_momentum`) | **0.0231** (`1832-optimizer_sgd_momentum_bf16_rtn`) | **−0.8548** (−97% rel.) | **99.93%** / 99.93% / 99.90% | **0.0033** / 0.0031 / 0.0074 |
| **Adam** (#17, #19) | 0.9573 (`1640-modelC-ref`) | **0.8346** (`1653-precision_bf16_rtn`) | −0.1227 (−13% rel.) | 96.91% / 96.91% / 99.30% | **0.0756** / 0.0759 / 0.0200 |

**H3 verdict: partly supported.**
1. **Only "Adam resists better than both" holds — SGD and SGD+momentum freeze identically:** H3 predicted `SGD < SGD+momentum < Adam` in resisting the bf16 freeze. In practice, at `lr = 1e-5`, plain SGD (`99.93%` freeze, `0.0042` update ratio) and SGD+momentum (`99.93%` freeze, `0.0033` update ratio) freeze at the exact same rate and both stall at near-chance macro-F1 (`0.0165` and `0.0231`, macro ROC-AUC `0.518` and `0.570`, validation accuracy `2.8%` and `3.4%` across 38 classes). In epoch 1, momentum briefly produces a slightly higher update ratio than plain SGD (`0.0126` vs. `0.0074`, head `0.0229` vs. `0.0127`) while initial gradients are large, before both stall above `99.96%` freeze by epoch 8.
2. **Plain SGD vs. SGD+momentum in `fp32`:** Plain SGD barely trains at `lr = 1e-5` even in `fp32` (`0.21` macro-F1), so its `fp32 → bf16_rtn` drop (`−0.1930`) says little on its own. By contrast, **SGD+momentum trains cleanly in `fp32` (`0.8779` macro-F1, `0.8931` accuracy, `0.9975` ROC-AUC)** yet collapses by **−0.8548 macro-F1** in `bf16_rtn`, isolating pure bf16 weight-update underflow.
3. **Why Adam resists freezing ~20× better:** Because Adam normalises each parameter's step by the RMS gradient (`≈ lr = 1e-5`), its step size is ~1,000× closer to half a bf16 ULP (`≈ 3e-5` at `|w| ≈ 0.01`) than SGD (`lr · |g| ≈ 1e-8`) or SGD+momentum (`≈ 1e-7`). Consequently, Adam retains an update ratio of **`0.0756`** (vs. `0.0033–0.0042` for SGD/momentum) and reaches `0.8346` macro-F1 even in pure-bf16 RTN.

---

## 5. #25: Validation error analysis & Grad-CAM background attention

Generated with `python -m src.error_analysis --all` across all 10 trained runs into `experiments/figures/<run_id>/` and aggregated in `experiments/figures/background_attention_by_model.md`.

### 5.1 Across-run summary (`8,659` validation images per run)

| Run | Setting | Val macro-F1 | Val accuracy | Macro ROC-AUC | Total errors | Same-crop error share | Grad-CAM bg ratio (sample) | Corn rust recall | Corn rust bg ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `20261208-0206` | No augmentation | 0.9709 | 0.9797 | 0.9996 | 176 | 80% | 1.012 | 1.000 | 1.337 |
| `20261208-0419` | `lr = 1e-4` (batch 32) | 0.9666 | 0.9767 | 0.9998 | 202 | 79% | 1.012 | 1.000 | 0.814 |
| `20261207-2357` | Class weights off | 0.9634 | 0.9732 | 0.9997 | 232 | 77% | 0.979 | 1.000 | 1.419 |
| `20261208-0831` | `batch 16`, `lr = 1e-4` | 0.9613 | 0.9724 | 0.9998 | 239 | 85% | 0.920 | 0.990 | 1.701 |
| `20261208-1032` | `batch 64`, `lr = 1e-4` | 0.9555 | 0.9666 | 0.9998 | 289 | 68% | 0.907 | 1.000 | 1.199 |
| `20261208-1631` | `sgd_momentum` (`fp32`) | 0.8779 | 0.8931 | 0.9975 | 926 | 72% | 0.711 | 0.969 | 0.891 |
| `20261208-0621` | `lr = 1e-6` (`fp32`) | 0.8772 | 0.8988 | 0.9975 | 876 | 68% | 0.735 | 0.980 | 0.807 |
| `20261208-1231` | `sgd` (`fp32`) | 0.2095 | 0.2426 | 0.8379 | 6,558 | 26% | 0.731 | 0.739 | 0.619 |
| `20261208-1832` | `sgd_momentum` (`bf16_rtn`) | 0.0231 | 0.0338 | 0.5701 | 8,366 | 11% | 0.814 | 0.000 | 0.796 |
| `20261208-1431` | `sgd` (`bf16_rtn`) | 0.0165 | 0.0281 | 0.5183 | 8,416 | 10% | 0.788 | 0.000 | 0.772 |

### 5.2 Key failure patterns (consistent with EDA findings 5 and 6)

1. **Errors in well-trained models are overwhelmingly same-crop look-alikes (77%–85%):**
   - For the best tuned model (`20261208-0419-modelC-lr_1e-4-s42`, only 202 errors out of 8,659 validation images), **79%** of mistakes are between diseases of the *same crop* (confirming EDA finding 5):
     - *Tomato Target Spot → Tomato healthy* (18 cases, 8.1% of true class) and *Tomato Target Spot ↔ Tomato Spider mites* (15 cases combined)
     - *Apple scab → Apple Black rot* (11 cases, 11.1%)
     - *Corn Northern Leaf Blight ↔ Corn Gray leaf spot* (8 cases; in `batch 16` this jumps to 58 cases = 39.7%!)
     - The main cross-crop confusion is *Tomato Late blight → Potato Late blight* (7 cases) — the **exact same pathogen (*Phytophthora infestans*)** on two Solanaceae crops!
   - By contrast, the collapsed `bf16_rtn` SGD/momentum models drop to **10%–11% same-crop errors**, matching near-random class predictions across unrelated crops (*Soybean → Pepper*, *Orange → Tomato*).
2. **Background shortcut risk (EDA finding 6) shows up on Corn Common rust:**
   - Across the random validation sample, Model C's Grad-CAM background ratio sits near `0.91–1.01` (roughly neutral).
   - On *Corn Common rust* (which has predominantly black lab backgrounds), several runs (`classweights_off` `1.42`, `augmentation_none` `1.34`, `batch 16` `1.70`) show background ratios **above `1.3`**, indicating partial reliance on the dark backdrop — whereas `lr = 1e-4, batch 32` keeps it at **`0.814`** (more focused on the leaf than the background) while still achieving `1.000` recall!
3. **Reference models comparison (Model A vs. Model B vs. Model C):**
   Running `python -m src.error_analysis --runs 20261204-1605-modelA-ref-s42 20261204-1645-modelB-ref-s42 20261204-1640-modelC-ref-s42` (`experiments/figures/<run_id>/` and `experiments/figures/background_attention_by_model.md`) directly compares the three architectures on the `8,659` validation images:

| Model | Run | Val macro-F1 | Val accuracy | Macro ROC-AUC | Total errors | Same-crop error share | Grad-CAM bg ratio (sample) | Corn rust recall | Corn rust bg ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Model A (CNN from scratch) | `20261204-1605-modelA-ref-s42` | 0.8333 | 0.8555 | 0.9958 | 1,251 | 58% | 0.822 | 0.974 | **1.979** |
| Model B (frozen ResNet-50) | `20261204-1645-modelB-ref-s42` | 0.9426 | 0.9530 | 0.9993 | 407 | 74% | **0.754** | **1.000** | **1.237** |
| Model C (`conv5` fine-tuned) | `20261204-1640-modelC-ref-s42` | **0.9574** | **0.9670** | **0.9995** | **286** | 72% | 0.892 | 0.995 | 1.448 |

   - **Errors & same-crop share:** Pretrained ResNet-50 features cut total validation errors by **67%** from Model A to Model B (`1,251 → 407`), and fine-tuning `conv5` (Model C) cuts them another **30%** (`407 → 286`, **−77%** vs. Model A). At the same time, the same-crop error share rises from **58%** (Model A, which still confuses crops across 42% of its errors) to **74%** (Model B) and **72%** (Model C), showing that transfer models solve crop identity and fail mainly on visually similar diseases of the same crop (e.g. *Tomato Spider mites → Target Spot*, *Corn Gray leaf spot ↔ Northern Leaf Blight*).
   - **Corn Common rust background shortcut (EDA finding 6):** All three models focus more on the leaf than the background across the random validation sample (`0.754–0.892`), **but** on *Corn Common rust* (black lab backdrop), **Model A shows nearly 2× uniform background attention (`1.979`)** despite lower recall (`0.974`), confirming that training from scratch latches onto the dark background shortcut far more strongly than the ImageNet-pretrained backbones (Model B `1.237` at `1.000` recall; Model C `1.448` at `0.995` recall, where fine-tuning `conv5` on PlantVillage slightly re-introduces backdrop reliance).

---

## 6. Implications for Phase 4 (final model selection & 3-seed runs)

Combining `report/phase3_model_results.md` (#17–#20) and this report (#21–#25), every design factor for the final Model C configuration is now grounded in validation evidence:

| Factor | Evidence from Phase 3 | Choice for Phase 4 final model |
|---|---|---|
| Architecture | Unfreezing `conv4 + conv5` gave the single largest gain (`0.9573 → 0.9716`, #18) | Test `conv4 + conv5` (with `lr = 1e-4` or `1e-5`) on validation before locking |
| Optimizer | Adam beats SGD and SGD+momentum in both `fp32` and `bf16_rtn` (#24) | **Adam** |
| Learning rate | `1e-4` beat `1e-5` (`0.9666` vs `0.9573`, #23) and kept Corn rust bg ratio low (`0.814`) | **`1e-4`** for best-model candidate (`1e-5` retained for bf16 freeze comparison) |
| Batch size | `32` beat both `16` and `64` at `lr = 1e-4` (#23) | **32** |
| Regularisation | Dropout `0.3` stable (#18); `flip + rotate` halves loss gap (#22); class weights protect rare classes (#21) | **Dropout `0.3`, `flip + rotate`, balanced class weights** |
| Precision | `bf16_sr` matches `fp32` (`0.9590` vs `0.9573`) at 16-bit weight storage (#19) | Train final candidate with **3 seeds (42, 43, 44)** and evaluate **once** on PlantVillage test + PlantDoc |
