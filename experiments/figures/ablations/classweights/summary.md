| | class weights on | class weights off | B - A |
|---|---|---|---|
| **val macro-F1** | 0.9573 | 0.9634 | +0.0061 |
| val accuracy | 0.9669 | 0.9732 | +0.0064 |
| mean recall, 5 smallest classes | 0.9472 | 0.9345 | -0.0128 |
| lowest per-class recall | 0.7917 | 0.7792 | -0.0124 |
| best epoch (lowest val_loss) | 8 | 8 | +0 |
| epochs run | 8 | 8 | +0 |
| loss gap at best epoch (val - train) | 0.0419 | 0.0518 | +0.0099 |
| accuracy gap at best epoch (train - val) | 0.0126 | 0.0140 | +0.0014 |

Lowest-recall class: A = Potato: healthy, B = Corn (maize): Cercospora leaf spot Gray leaf spot.

Smallest training classes:

| class | train images | val images | recall A | recall B | B - A |
|---|---|---|---|---|---|
| Potato: healthy | 96 | 24 | 0.792 | 0.833 | +0.042 |
| Raspberry: healthy | 171 | 38 | 1.000 | 1.000 | +0.000 |
| Apple: Cedar apple rust | 179 | 44 | 0.977 | 0.955 | -0.023 |
| Peach: healthy | 231 | 58 | 1.000 | 0.983 | -0.017 |
| Tomato: Tomato mosaic virus | 246 | 61 | 0.967 | 0.902 | -0.066 |

A = `20261204-1640-modelC-ref-s42`, B = `20261207-2357-modelC-classweights_off-s42` (validation set only).
