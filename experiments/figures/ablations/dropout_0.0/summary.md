| | dropout 0.3 | dropout 0.0 | B - A |
|---|---|---|---|
| **val macro-F1** | 0.9573 | 0.9628 | +0.0055 |
| val accuracy | 0.9669 | 0.9703 | +0.0035 |
| mean recall, 5 smallest classes | 0.9472 | 0.9573 | +0.0101 |
| lowest per-class recall | 0.7917 | 0.8000 | +0.0083 |
| best epoch (lowest val_loss) | 8 | 7 | -1 |
| epochs run | 8 | 8 | +0 |
| loss gap at best epoch (val - train) | 0.0419 | 0.0484 | +0.0065 |
| accuracy gap at best epoch (train - val) | 0.0126 | 0.0154 | +0.0027 |

Lowest-recall class: A = Potato: healthy, B = Tomato: Early blight.

Smallest training classes:

| class | train images | val images | recall A | recall B | B - A |
|---|---|---|---|---|---|
| Potato: healthy | 96 | 24 | 0.792 | 0.875 | +0.083 |
| Raspberry: healthy | 171 | 38 | 1.000 | 1.000 | +0.000 |
| Apple: Cedar apple rust | 179 | 44 | 0.977 | 0.977 | +0.000 |
| Peach: healthy | 231 | 58 | 1.000 | 1.000 | +0.000 |
| Tomato: Tomato mosaic virus | 246 | 61 | 0.967 | 0.934 | -0.033 |

A = `20261204-1640-modelC-ref-s42`, B = `20261204-1600-modelC-dropout_0.0-s42` (validation set only).
