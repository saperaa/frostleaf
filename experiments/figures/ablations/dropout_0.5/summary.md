| | dropout 0.3 | dropout 0.5 | B - A |
|---|---|---|---|
| **val macro-F1** | 0.9573 | 0.9577 | +0.0004 |
| val accuracy | 0.9669 | 0.9675 | +0.0007 |
| mean recall, 5 smallest classes | 0.9472 | 0.9672 | +0.0199 |
| lowest per-class recall | 0.7917 | 0.7945 | +0.0029 |
| best epoch (lowest val_loss) | 8 | 7 | -1 |
| epochs run | 8 | 8 | +0 |
| loss gap at best epoch (val - train) | 0.0419 | 0.0217 | -0.0202 |
| accuracy gap at best epoch (train - val) | 0.0126 | 0.0044 | -0.0083 |

Lowest-recall class: A = Potato: healthy, B = Corn (maize): Northern Leaf Blight.

Smallest training classes:

| class | train images | val images | recall A | recall B | B - A |
|---|---|---|---|---|---|
| Potato: healthy | 96 | 24 | 0.792 | 0.875 | +0.083 |
| Raspberry: healthy | 171 | 38 | 1.000 | 1.000 | +0.000 |
| Apple: Cedar apple rust | 179 | 44 | 0.977 | 0.977 | +0.000 |
| Peach: healthy | 231 | 58 | 1.000 | 1.000 | +0.000 |
| Tomato: Tomato mosaic virus | 246 | 61 | 0.967 | 0.984 | +0.016 |

A = `20261204-1640-modelC-ref-s42`, B = `20261204-1607-modelC-dropout_0.5-s42` (validation set only).
