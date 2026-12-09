| | no augmentation | flip + rotate | B - A |
|---|---|---|---|
| **val macro-F1** | 0.9709 | 0.9573 | -0.0136 |
| val accuracy | 0.9797 | 0.9669 | -0.0128 |
| mean recall, 5 smallest classes | 0.9615 | 0.9472 | -0.0143 |
| lowest per-class recall | 0.8283 | 0.7917 | -0.0366 |
| best epoch (lowest val_loss) | 8 | 8 | +0 |
| epochs run | 8 | 8 | +0 |
| loss gap at best epoch (val - train) | 0.0750 | 0.0419 | -0.0331 |
| accuracy gap at best epoch (train - val) | 0.0161 | 0.0126 | -0.0034 |

Lowest-recall class: A = Apple: Apple scab, B = Potato: healthy.

Smallest training classes:

| class | train images | val images | recall A | recall B | B - A |
|---|---|---|---|---|---|
| Potato: healthy | 96 | 24 | 0.875 | 0.792 | -0.083 |
| Raspberry: healthy | 171 | 38 | 1.000 | 1.000 | +0.000 |
| Apple: Cedar apple rust | 179 | 44 | 1.000 | 0.977 | -0.023 |
| Peach: healthy | 231 | 58 | 0.966 | 1.000 | +0.034 |
| Tomato: Tomato mosaic virus | 246 | 61 | 0.967 | 0.967 | +0.000 |

A = `20261208-0206-modelC-augmentation_none-s42`, B = `20261204-1640-modelC-ref-s42` (validation set only).
