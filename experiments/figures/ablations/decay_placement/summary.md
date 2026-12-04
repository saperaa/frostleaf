| | decay fused | decay separate | B - A |
|---|---|---|---|
| **val macro-F1** | 0.8374 | 0.8386 | +0.0012 |
| val accuracy | 0.8670 | 0.8688 | +0.0018 |
| mean recall, 5 smallest classes | 0.9059 | 0.9097 | +0.0038 |
| lowest per-class recall | 0.4938 | 0.4750 | -0.0188 |
| best epoch (lowest val_loss) | 8 | 8 | +0 |
| epochs run | 8 | 8 | +0 |
| loss gap at best epoch (val - train) | -0.1441 | -0.1414 | +0.0027 |
| accuracy gap at best epoch (train - val) | -0.0576 | -0.0572 | +0.0005 |

Lowest-recall class: A = Tomato: Early blight, B = Tomato: Early blight.

Smallest training classes:

| class | train images | val images | recall A | recall B | B - A |
|---|---|---|---|---|---|
| Potato: healthy | 96 | 24 | 0.833 | 0.833 | +0.000 |
| Raspberry: healthy | 171 | 38 | 0.974 | 0.947 | -0.026 |
| Apple: Cedar apple rust | 179 | 44 | 0.886 | 0.932 | +0.045 |
| Peach: healthy | 231 | 58 | 1.000 | 1.000 | +0.000 |
| Tomato: Tomato mosaic virus | 246 | 61 | 0.836 | 0.836 | +0.000 |

A = `20261204-1714-modelC-decay_fused-s42`, B = `20261204-1721-modelC-decay_separate-s42` (validation set only).
