# Error analysis: `20261208-1032-modelC-batch_64_lr1e-4-s42`

Model C, fp32, 8659 validation images.

| metric | value |
|---|---|
| **val macro-F1** | 0.9555 |
| val accuracy | 0.9666 |
| macro ROC-AUC | 0.9998 |
| errors | 289 |
| errors between diseases of the same crop | 68% |
| Grad-CAM background ratio (mean, random sample) | 0.907 |
| Corn Common rust: recall | 1.0 |
| Corn Common rust: Grad-CAM background ratio | 1.1991 |

Background ratio = share of Grad-CAM mass on background pixels / share of the image that is background. 1 = no preference; above 1 = the model looks at the background more than at the leaf.

Lowest recall: Corn (maize): Northern Leaf Blight 0.781, Apple: Apple scab 0.828, Tomato: Spider mites Two-spotted spider mite 0.868, Tomato: Late blight 0.869, Potato: healthy 0.875

Largest confusions:

| true | predicted | count | share of true | same crop |
|---|---|---|---|---|
| Corn (maize): Northern Leaf Blight | Corn (maize): Cercospora leaf spot Gray leaf spot | 32 | 21.9% | yes |
| Tomato: Spider mites Two-spotted spider mite | Tomato: Target Spot | 25 | 9.2% | yes |
| Peach: Bacterial spot | Peach: healthy | 20 | 5.7% | yes |
| Tomato: Late blight | Tomato: Early blight | 17 | 5.6% | yes |
| Apple: Apple scab | Apple: healthy | 11 | 11.1% | yes |
| Tomato: Bacterial spot | Tomato: Tomato Yellow Leaf Curl Virus | 10 | 2.9% | yes |
| Tomato: Septoria leaf spot | Potato: Early blight | 10 | 3.5% | no |
| Peach: Bacterial spot | Apple: healthy | 9 | 2.6% | no |
| Pepper bell: healthy | Pepper bell: Bacterial spot | 9 | 3.8% | yes |
| Tomato: Late blight | Potato: Late blight | 8 | 2.6% | no |
