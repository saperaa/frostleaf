# FrostLeaf
[![CI](https://github.com/saperaa/frostleaf/actions/workflows/ci.yml/badge.svg)](https://github.com/saperaa/frostleaf/actions/workflows/ci.yml)

**When fine-tuning silently stops: weight-update underflow in pure-bf16 transfer learning for plant disease classification**
AIE231 Neural Networks course project, Alamein International University.

## Problem
A farmer photographs a sick leaf with a phone and needs the disease name to pick a treatment. The model classifies the leaf into one of 38 crop/disease classes (PlantVillage). A wrong prediction means the wrong treatment, or none, and a lost crop. Rare diseases matter as much as common ones, so the **primary metric is macro-F1**.

| Item | Choice |
|---|---|
| Input | RGB leaf photo, resized to 160 × 160 × 3, pixels scaled to [0, 1] (`src.data.preprocess`) |
| Output | 38-way softmax over crop/disease classes |
| Loss | Sparse categorical cross-entropy (integer labels; equivalent to one-hot + categorical cross-entropy), with balanced class weights |
| Primary metric | Macro-F1 on validation for model selection; on test once, at the end |
| Secondary | Accuracy, per-class recall, one-vs-rest ROC-AUC, macro-F1 on PlantDoc field photos |

## Research question
Storing weights in bfloat16 saves memory, but bf16 keeps only about 3 significant digits. Any update smaller than half a bf16 step (about 0.4% of the weight) rounds away. Fine-tuning uses very small learning rates, so:

- **H1:** In pure-bf16 weight storage, fine-tuning (Model C, lr ≈ 1e-5) silently freezes most updates and ends up close to the frozen-base model (Model B). Training from scratch (Model A, lr ≈ 1e-3) is far less affected.
- **H2:** Stochastic rounding restores fp32-level fine-tuning at the same weight storage cost.
- **H3:** Optimizers resist freezing differently: plain SGD the least, SGD+momentum more, Adam the most.
- **H4:** Weight decay applied as its own rounded step is swallowed completely, but decay fused with the optimizer step partly survives through dithering.
- **Secondary:** the effect on field images (PlantDoc), where the gap between Model B and Model C is larger.

Setting studied: **bf16 weight storage + fp32 optimizer state** (controlled isolation of weight-update underflow), simulated in a custom `tf.GradientTape` train step so it runs on any GPU. See `src/precision.py`.

## Team
| Member | GitHub | Role (spec roles; 5 members, so 1 and 3 merged) | Owns |
|---|---|---|---|
| Mohamed Alaa | [@saperaa](https://github.com/saperaa) | Tech Lead + Baseline & Analysis | repo skeleton, `src/config.py`, `src/train.py`, `src/baselines.py`, `notebooks/01_eda.ipynb` |
| Mohamed Mostafa | [@mufargella](https://github.com/mufargella) | Data Engineer | `src/data.py`, `data/` (download, splits, PlantDoc map), `src/compare_runs.py`, `notebooks/02_data_ablations.ipynb` |
| Ahmed Yasser | [@Homd11](https://github.com/Homd11) | Model Architect | `src/precision.py`, `src/models.py` (Models A–C), `report/model_a_design.md` |
| Muhammed Adel | [@MuhammedAdel68](https://github.com/MuhammedAdel68) | Experimentation Engineer | `src/experiment_log.py`, `experiments/`, `notebooks/00_colab_timing.ipynb` |
| Marawan Khaled | [@marawankhaled77](https://github.com/marawankhaled77) | Evaluation & Deployment | `src/evaluate.py`, `src/error_analysis.py`, `src/predict.py`, `data/plantdoc_exclude.csv`, `notebooks/04_error_analysis.ipynb`, `app/` |

## Status
- **Phase 1 (topic settled): done.** Problem, metric, hypotheses, roles, repository.
- **Phase 2 (baselines ready): done.** Real-data EDA (`notebooks/01_eda.ipynb`), leaf-grouped leak-free splits (`data/splits/`), both baselines measured, Colab timing (160 px), experiment logger.
- **Phase 3 (models training): done.** `src/train.py`, Models A–C, all ablations (#17–#24) and validation error analysis (#25) are complete; all three neural models beat both baselines, H1 and H2 are supported, H3 is partly supported, and H4 shows no effect at `wd = 1e-4`.
- **Phase 4 (final results): done.** Final model with 3 seeds (#26), H1/H2 with 3 seeds (#48), PlantDoc set (#50), test and PlantDoc scored once (#28), demo (#29), results notebook (#27), reproduction check (#30), report (#31) and slides (#32).

## Bonus work (rubric section 5)

| Bonus item | What we did | Evidence |
|---|---|---|
| Deployed public demo | The final ResNet-50 runs on a Vercel server: upload a leaf photo, get the top-3 classes, an occlusion heatmap, and a "not sure" flag below 90% confidence | [frostleaf-nine.vercel.app](https://frostleaf-nine.vercel.app), code on the `website` branch |
| Unit tests with continuous integration | 230 pytest tests plus lint, notebook checks and a report build on every pull request and push to `main` | [`.github/workflows/ci.yml`](.github/workflows/ci.yml), [Actions runs](https://github.com/saperaa/frostleaf/actions) |
| Second dataset to test generalization | PlantDoc field photos (27 shared classes): macro-F1 0.17 on leaf crops and 0.13 on full photos vs 0.98 on the lab test set | `src/final_eval.py`, `experiments/figures/final/summary.md`, report section VI |
| Model size and speed optimization, measured | Post-training float16 and int8 quantization to TensorFlow Lite: int8 is 4x smaller (95.1 → 24.0 MB) and 7x faster on CPU (40.9 → 5.8 ms per image), validation macro-F1 unchanged (0.9849 → 0.9856), same top-1 as Keras on 99.88% of images | `python -m src.optimize`, [`experiments/optimization/results.md`](experiments/optimization/results.md) |

## Setup and commands
```bash
pip install -r requirements.txt               # Python 3.12 (Colab)
pytest -q                                     # unit tests
python -m src.optimize                        # model size and speed: TFLite fp16 / int8 vs Keras (bonus)
python data/download.py                       # PlantVillage + PlantDoc into data/raw/ (~3 min on Colab)
python -m src.data check                      # leakage check on the committed split
python -m src.baselines --author <name>       # both baselines on validation (~8 min on Colab CPU)
python -m src.baselines --score-test          # final comparison: both baselines on the test split
python -m src.model_figures                   # every layer's shape and hand count, checked against Keras
python -m experiments.sanity_bf16_freeze      # bf16 freeze sanity check (~1 min on CPU)
python -m src.train --config model_a.yaml --author <name>               # one training run -> experiments/log.csv
python -m src.compare_runs --a <run_id> --b <run_id> --name <ablation>   # per-class recall + overfitting gap of two runs
python -m src.error_analysis --runs <run_id>  # confusion matrix, ROC, worst predictions, Grad-CAM -> experiments/figures/<run_id>/
python -m src.final_eval --runs <s42> <s43> <s44>   # Phase 4 #28: test + PlantDoc, scored ONCE -> experiments/figures/final/
python -m src.final_errors                    # Phase 4 #28: error analysis from the saved predictions (no rescoring)
python -m src.final_curves                    # test ROC curves and top confusions from saved predictions
python -m src.predict path/to/leaf.jpg        # Phase 4 #29: top-3 classes (first call downloads the 272 MB weights)
python -m app.app --share                     # Phase 4 #29: Gradio demo with Grad-CAM
python -m src.reproduce                       # Phase 4 #30: re-score the final model, compare with the committed numbers
```
Each run appends a row to `experiments/log.csv`, saves curves to `experiments/curves/` and writes `experiments/runs/<run_id>/`.

**Test set and PlantDoc (#28).** `src.final_eval` refuses to run before `configs/final.yaml` exists and refuses to score the same runs twice (`experiments/figures/final/scored.json`). It scores the PlantVillage test split, the same predictions on the PlantDoc classes only, PlantDoc leaf crops and PlantDoc full photos, and reports macro-F1, accuracy, per-class recall and the lab-to-field gap as mean ± std over the 3 seeds. Every prediction is saved, so report tables are rebuilt from files. Colab runner: `notebooks/09_final_evaluation.ipynb`.

**Demo (#29).** In a fresh copy, `src.predict` and `app.app` use the seed-42 final run and download its weights once from the `final-model-weights` release; after that they work offline. To use another model, copy a run folder (`config.json`, `val_metrics.json`, `model.weights.h5`) to `models/final/`, or pass `--model-dir experiments/runs/<run_id>`. One photo takes about 0.17 s on a desktop CPU (Intel i5-12400F, median of 50 calls, `--benchmark 50`). The network has 94.7 MB of fp32 weights; the released file is 272 MB because it also holds the optimizer state. `src.predict` uses the training preprocessing (`src.data.decode_image` + `src.data.preprocess`) and also reports inference time and model size; `--gradcam out.png` saves a Grad-CAM overlay. Colab runner with a public link: `notebooks/10_demo.ipynb`. On Hugging Face Spaces, set `FROSTLEAF_MODEL_DIR` and `FROSTLEAF_WEIGHTS_URL` (direct link to the weights) and run `app/app.py`.

**Reproduce the final results (#30).** One command, after `pip install -r requirements.txt` and `python data/download.py`:
```bash
python -m src.reproduce                  # from the final weights (about 6 minutes on a Colab T4)
python -m src.reproduce --retrain        # from scratch: trains final.yaml with seeds 42-44 (~3 GPU-hours), tol 0.01
```
It finds the 3 final runs in `experiments/log.csv`, downloads any missing weights listed in `models/final/weights.json`, scores the test split again into `experiments/reproduce/` (never over the committed results) and checks every run's macro-F1 and accuracy against the committed #28 results (`per_run.csv`, or `summary.json` when the CSV is not checked out; default tolerance 0.001). It prints a pass/fail table, writes `experiments/reproduce/reproduce.md` and exits with code 1 if a number does not match. Colab runner: `notebooks/11_reproduce.ipynb`.

## Continuous integration

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on every pull request, every push to `main`,
and by hand from the [Actions tab](https://github.com/saperaa/frostleaf/actions/workflows/ci.yml). Four jobs run in parallel:

| Job | What it checks |
|---|---|
| Lint (ruff) | syntax errors, undefined names, unused imports and variables in `src/`, `tests/`, `app/` |
| Unit tests (pytest) | the leakage check on the committed split, then 230 unit tests with line coverage of `src/` (86%) |
| Notebook checks | every notebook is valid and has no hard-coded local paths |
| Report builds (LaTeX) | `report/final_report.tex` compiles; the PDF is kept as a downloadable artifact |

Each run's summary page shows the test counts, coverage per module and the report's page count.
Every pull request shows these checks before it is reviewed, and merging into `main` needs one approving review from another member.

## Datasets
- PlantVillage: https://huggingface.co/datasets/mohanty/PlantVillage (Hughes & Salathé 2015; Mohanty et al. 2016)
- PlantDoc: https://github.com/pratikkayal/PlantDoc-Dataset (Singh et al. 2019), external test set only

## Repository layout
```
configs/      one YAML per experiment (each overrides one factor of base.yaml)
data/         download script + data README (no raw data in git)
notebooks/    00 timing, 01 EDA, 02-08 training runs, 09 final scoring, 10 demo, 11 reproduction, 12 results
src/          config, data, models, precision, train, evaluate, error analysis, final scoring, predict, reproduce
experiments/  log.csv (every run), curves/, sanity check
models/       final saved model + preprocessing objects
app/          Gradio demo (app.py)
report/       final report: final_report.pdf (IEEE, built from final_report.tex) and final_report.md; slides.pptx
tests/        pytest unit tests, run by CI on every pull request and push to main (.github/workflows/ci.yml)
```

## Baselines (validation split)
Every model is reported as an improvement over these numbers. Produced by `python -m src.baselines --author <name>` on 34,633 train / 8,659 validation images (plain images, no augmentation). The logistic regression overfits (train macro-F1 0.984 vs 0.617 validation) and stopped at its 300-iteration limit before converging; its validation one-vs-rest ROC-AUC is 0.967. Details: `experiments/baselines/`.

| Baseline | Input | Val macro-F1 | Val accuracy |
|---|---|---|---|
| Majority class | none | 0.005 | 10.5% |
| Logistic regression (balanced) | 32 x 32 x 3 pixels, standardised on train | **0.617** | 69.0% |

## Results
Phase 3, validation split (the test set and PlantDoc stay untouched until Phase 4). Full tables and ablation write-up: `report/phase3_model_results.md`.

| Model | Run | Val macro-F1 | Val accuracy | Epochs (best) | Freeze rate | Params |
|---|---|---:|---:|---|---:|---:|
| Logistic regression (baseline) | `20261126-1320-…` | 0.617 | 69.0% | – | – | 116,774 |
| Model A, CNN from scratch, Adam 1e-3, fp32 (up to 30 ep) | `20261204-1605-modelA-ref-s42` | 0.833 | 85.6% | 10 (5) | 0.0% | 400,102 |
| Model A, CNN from scratch, Adam 1e-3, fp32 (8-ep budget) | `20261204-1537-modelA-ref-s42` | 0.811 | 84.3% | 8 (5) | 0.0% | 400,102 |
| Model B, ResNet-50 frozen + head, Adam 1e-3, fp32 | `20261204-1645-modelB-ref-s42` | 0.942 | 95.3% | 8 (8) | 0.0% | 23,665,574 |
| Model C, conv5 fine-tuned, Adam 1e-5, fp32 (ref) | `20261204-1640-modelC-ref-s42` | 0.957 | 96.7% | 8 (8) | 0.0% | 23,665,574 |
| Model C, conv5 fine-tuned, `bf16_rtn` (H1) | `20261204-1653-modelC-precision_bf16_rtn-s42` | 0.835 | 86.6% | 8 (8) | **96.9%** | 23,665,574 |
| Model C, conv5 fine-tuned, `bf16_sr` (H2) | `20261204-1700-modelC-precision_bf16_sr-s42` | 0.959 | 96.9% | 8 (5) | 92.9% | 23,665,574 |
| **Model C, conv4 + conv5 fine-tuned, fp32 (#18)** | `20261204-1616-modelC-unfreeze_2blocks-s42` | **0.972** | **98.0%** | 8 (8) | 0.0% | 23,665,574 |

All three neural models beat the 0.617 baseline (Model A beats it on 34 of 38 classes). In pure-bf16 storage (`bf16_rtn`), Model C loses 96.9% of updates (update ratio 0.076) and drops to 0.835, while stochastic rounding (`bf16_sr`) restores fp32 quality (0.959, update ratio 1.000).

Additional Phase 3 ablations (`report/phase3_remaining_results.md`):
- **#21 Class weights:** turning class weights off raises overall macro-F1 slightly (`0.963` vs. `0.957`) but lowers mean recall on the 5 smallest classes (`0.935` vs. `0.947`); balanced weights kept.
- **#22 Augmentation:** no augmentation reaches `0.971` at 8 epochs on lab photos, but `flip + rotate` nearly halves the train–val loss gap (`0.042` vs. `0.075`).
- **#23 Learning rate & batch size:** `lr = 1e-4` beats `1e-5` and `1e-6` (`0.967` vs. `0.957` and `0.877`); at `lr = 1e-4`, batch `32` (`0.967`) beats batch `16` (`0.961`) and batch `64` (`0.956`).
- **#24 Optimizer × precision (H3 partly supported):** Adam resists bf16 freezing (`96.9%` freeze, `0.835` macro-F1) far better than both SGD and SGD+momentum (`99.93%` freeze, collapsing to `0.017` and `0.023`), though SGD and SGD+momentum freeze identically and plain SGD barely trains at `lr = 1e-5` even in `fp32` (`0.210`).

### Final model (Phase 4)

Model C, conv4 + conv5 unfrozen, Adam lr 1e-4, batch 32, fp32 (`configs/final.yaml`), seeds 42, 43, 44 (#26). Test set and PlantDoc scored **once** (#28, `experiments/figures/final/summary.md`); mean ± sample std over the seeds:

| Set | Images | Macro-F1 | Accuracy |
|---|---:|---:|---:|
| Validation | 8,659 | 0.9839 ± 0.0030 | 0.9873 ± 0.0015 |
| **PlantVillage test** | 10,709 | **0.9831 ± 0.0037** | **0.9866 ± 0.0020** |
| Same test set, logistic regression | 10,709 | 0.595 | 0.668 |
| Same test set, majority class | 10,709 | 0.004 | 0.092 |
| PlantDoc leaf crops (field) | 7,371 | 0.1722 ± 0.0121 | 0.1647 ± 0.0251 |
| PlantDoc full photos (field) | 2,184 | 0.1264 ± 0.0123 | 0.1352 ± 0.0118 |

Lab-to-field gap (same 27 classes): 0.81 (crops) to 0.86 (full photos) macro-F1. H1/H2 with 3 seeds (#48): fp32 0.9688 ± 0.0009, bf16 RTN 0.9594 ± 0.0014 (97.0% of backbone updates lost), bf16 SR 0.9685 ± 0.0032. `python -m src.reproduce` reproduces all 12 test numbers within 0.001. Every figure and table: `notebooks/12_results.ipynb` → `report/figures/`. Report: `report/final_report.md`.
