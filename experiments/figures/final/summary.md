# Final evaluation (#28)

Runs: `20261215-1530-modelC-ref-s42` (seed 42), `20261215-1802-modelC-ref-s43` (seed 43), `20261215-1958-modelC-ref-s44` (seed 44). Mean ± sample std over the seeds. Built by `python -m src.final_eval`; source: `experiments/figures/final/summary.json`.

| set | images | classes | macro-F1 | accuracy | macro ROC-AUC |
|---|---|---|---|---|---|
| PlantVillage test | 10,709 | 38 | 0.9831 ± 0.0037 | 0.9866 ± 0.0020 | 0.9999 ± 0.0000 |
| PlantVillage test, PlantDoc classes only | 7,564 | 28 | 0.9816 ± 0.0041 | 0.9828 ± 0.0018 | 0.9998 ± 0.0000 |
| PlantDoc leaf crops | 7,371 | 27 | 0.1722 ± 0.0121 | 0.1647 ± 0.0251 | 0.7261 ± 0.0140 |
| PlantDoc full photos | 2,184 | 27 | 0.1264 ± 0.0123 | 0.1352 ± 0.0118 | 0.6789 ± 0.0073 |

Lab-to-field gap (macro-F1, PlantVillage minus PlantDoc, per seed):

| comparison | gap |
|---|---|
| PlantVillage test vs PlantDoc leaf crops | 0.8110 ± 0.0137 |
| PlantVillage test vs PlantDoc full photos | 0.8567 ± 0.0093 |
| PlantVillage test, PlantDoc classes only vs PlantDoc leaf crops | 0.8094 ± 0.0149 |
| PlantVillage test, PlantDoc classes only vs PlantDoc full photos | 0.8552 ± 0.0083 |

Lowest recall, PlantVillage test:

| class | images | recall |
|---|---|---|
| Corn (maize): Cercospora leaf spot Gray leaf spot | 107 | 0.925 ± 0.043 |
| Corn (maize): Northern Leaf Blight | 220 | 0.936 ± 0.056 |
| Tomato: Early blight | 215 | 0.957 ± 0.010 |
| Tomato: Late blight | 375 | 0.962 ± 0.022 |
| Potato: healthy | 32 | 0.969 ± 0.054 |
| Raspberry: healthy | 162 | 0.971 ± 0.009 |
| Apple: Apple scab | 127 | 0.976 ± 0.028 |
| Peach: healthy | 71 | 0.977 ± 0.022 |

Lowest recall, PlantDoc leaf crops:

| class | images | recall |
|---|---|---|
| Tomato: Tomato mosaic virus | 242 | 0.000 ± 0.000 |
| Tomato: healthy | 350 | 0.000 ± 0.000 |
| Peach: healthy | 308 | 0.001 ± 0.002 |
| Tomato: Bacterial spot | 209 | 0.016 ± 0.011 |
| Apple: Cedar apple rust | 168 | 0.018 ± 0.010 |
| Tomato: Leaf Mold | 257 | 0.039 ± 0.031 |
| Potato: Late blight | 187 | 0.039 ± 0.045 |
| Cherry (including sour): healthy | 236 | 0.047 ± 0.042 |
