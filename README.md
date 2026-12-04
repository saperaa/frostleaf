# FrostLeaf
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
| [@Homd11](https://github.com/Homd11) | [@Homd11](https://github.com/Homd11) | Model Architect | `src/precision.py`, `src/models.py` (Models A–C), `report/model_a_design.md` |
| Muhammed Adel | [@MuhammedAdel68](https://github.com/MuhammedAdel68) | Experimentation Engineer | `src/experiment_log.py`, `experiments/`, `notebooks/00_colab_timing.ipynb` |
| Marawan Khaled | [@marawankhaled77](https://github.com/marawankhaled77) | Evaluation & Deployment | `src/evaluate.py`, `src/error_analysis.py`, `src/predict.py`, `data/plantdoc_exclude.csv`, `notebooks/04_error_analysis.ipynb`, `app/` |

## Status
- **Phase 1 (topic settled): done.** Problem, metric, hypotheses, roles, repository.
- **Phase 2 (baselines ready): done.** Real-data EDA (`notebooks/01_eda.ipynb`), leaf-grouped leak-free splits (`data/splits/`), both baselines measured, Colab timing (160 px), experiment logger.
- **Phase 3 (models training): in progress.** Models A, B, C trained and beat both baselines; H1 and H2 supported, H4 not at this setting (below). Remaining: data, lr/batch and optimizer studies, error analysis.

## Setup and commands
```bash
pip install -r requirements.txt               # Python 3.12 (Colab)
pytest -q                                     # unit tests
python data/download.py                       # PlantVillage + PlantDoc into data/raw/ (~3 min on Colab)
python -m src.data check                      # leakage check on the committed split
python -m src.baselines --author <name>       # both baselines on validation (~8 min on Colab CPU)
python -m experiments.sanity_bf16_freeze      # bf16 freeze sanity check (~1 min on CPU)
python -m src.train --config model_a.yaml --author <name>               # one training run -> experiments/log.csv
python -m src.compare_runs --a <run_id> --b <run_id> --name <ablation>   # per-class recall + overfitting gap of two runs
python -m src.error_analysis --runs <run_id>  # confusion matrix, ROC, worst predictions, Grad-CAM -> experiments/figures/<run_id>/
```
Each run appends a row to `experiments/log.csv`, saves curves to `experiments/curves/` and writes `experiments/runs/<run_id>/`. Evaluation on the test set and the demo come in Phase 4.

## Datasets
- PlantVillage: https://huggingface.co/datasets/mohanty/PlantVillage (Hughes & Salathé 2015; Mohanty et al. 2016)
- PlantDoc: https://github.com/pratikkayal/PlantDoc-Dataset (Singh et al. 2019), external test set only

## Repository layout
```
configs/      one YAML per experiment (each overrides one factor of base.yaml)
data/         download script + data README (no raw data in git)
notebooks/    01_eda.ipynb, 02_results.ipynb
src/          config, data, models, precision, train, evaluate, predict
experiments/  log.csv (every run), curves/, sanity check
models/       final saved model + preprocessing objects
app/          Gradio demo
report/       report PDF + slides
tests/        pytest unit tests
```

## Baselines (validation split)
Every model is reported as an improvement over these numbers. Produced by `python -m src.baselines --author <name>` on 34,633 train / 8,659 validation images (plain images, no augmentation). The logistic regression overfits (train macro-F1 0.984 vs 0.617 validation) and stopped at its 300-iteration limit before converging; its validation one-vs-rest ROC-AUC is 0.967. Details: `experiments/baselines/`.

| Baseline | Input | Val macro-F1 | Val accuracy |
|---|---|---|---|
| Majority class | none | 0.005 | 10.5% |
| Logistic regression (balanced) | 32 x 32 x 3 pixels, standardised on train | **0.617** | 69.0% |

## Results
Phase 3, validation split (8,659 images). The test set and PlantDoc stay untouched until Phase 4. One seed (42), 160 px; the Phase 3 comparison runs are capped at 8 epochs. Full write-up: `report/phase3_model_results.md`; every run is a row in `experiments/log.csv`.

### Models vs baselines
| Model | Val macro-F1 | Val accuracy | Trainable params |
|---|---|---|---|
| Majority class | 0.005 | 10.5% | 0 |
| Logistic regression (32 x 32 pixels) | 0.617 | 69.0% | 116,774 |
| Model A: CNN from scratch, Adam 1e-3 (10 epochs, best 5) | 0.833 | 85.6% | 399,142 |
| Model B: ResNet-50 frozen + new head, Adam 1e-3 | 0.942 | 95.3% | 77,862 |
| **Model C: B + conv5 fine-tuned, Adam 1e-5** | **0.957** | **96.7%** | 15.0M |
| Model C with conv4 + conv5 unfrozen (#18) | 0.972 | – | 22.1M |

### bf16 weight storage (H1, H2)
| Model | fp32 | mixed (bf16 compute) | bf16, round to nearest | bf16, stochastic rounding |
|---|---|---|---|---|
| C (fine-tune, lr 1e-5): val macro-F1 | 0.957 | 0.955 | **0.835** | 0.959 |
| C: share of updates lost (backbone) | 0% | 0% | **96.9%** | 92.9% (kept in expectation) |
| A (scratch, lr 1e-3): val macro-F1 | 0.811 | 0.743 | 0.756 | 0.807 |
| A: share of updates lost (backbone) | 0% | 0% | 50.9% | 47.1% (kept in expectation) |

- **H1 supported:** fine-tuning freezes in pure bf16 (C keeps 7.6% of its intended change and falls below the frozen Model B); training from scratch keeps 80% and drops much less.
- **H2 supported:** stochastic rounding restores fp32 quality at the same 16-bit storage.
- **H4 not supported at this setting:** weight decay 1e-4 at lr 1e-5 is far below half a bf16 step, so neither placement changes anything (0.835 / 0.837 / 0.839).
- **H3 (optimizer) and the data, learning-rate and batch-size studies:** see below.
