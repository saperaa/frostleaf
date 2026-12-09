# Error analysis: `20261207-2357-modelC-classweights_off-s42`

Model C, fp32, 8659 validation images.

| metric | value |
|---|---|
| **val macro-F1** | 0.9634 |
| val accuracy | 0.9732 |
| macro ROC-AUC | 0.9997 |
| errors | 232 |
| errors between diseases of the same crop | 77% |
| Grad-CAM background ratio (mean, random sample) | 0.9792 |
| Corn Common rust: recall | 1.0 |
| Corn Common rust: Grad-CAM background ratio | 1.4188 |

Background ratio = share of Grad-CAM mass on background pixels / share of the image that is background. 1 = no preference; above 1 = the model looks at the background more than at the leaf.

Lowest recall: Corn (maize): Cercospora leaf spot Gray leaf spot 0.779, Tomato: Early blight 0.825, Potato: healthy 0.833, Tomato: Target Spot 0.874, Apple: Apple scab 0.889

Largest confusions:

| true | predicted | count | share of true | same crop |
|---|---|---|---|---|
| Tomato: Target Spot | Tomato: healthy | 20 | 9.0% | yes |
| Corn (maize): Cercospora leaf spot Gray leaf spot | Corn (maize): Northern Leaf Blight | 17 | 22.1% | yes |
| Tomato: Spider mites Two-spotted spider mite | Tomato: healthy | 14 | 5.1% | yes |
| Pepper bell: Bacterial spot | Pepper bell: healthy | 12 | 7.3% | yes |
| Tomato: Early blight | Tomato: Late blight | 12 | 7.5% | yes |
| Tomato: Septoria leaf spot | Potato: Early blight | 8 | 2.8% | no |
| Tomato: Early blight | Tomato: Target Spot | 7 | 4.4% | yes |
| Tomato: Late blight | Potato: Late blight | 7 | 2.3% | no |
| Tomato: Spider mites Two-spotted spider mite | Tomato: Target Spot | 7 | 2.6% | yes |
| Tomato: Tomato Yellow Leaf Curl Virus | Tomato: Bacterial spot | 7 | 0.8% | yes |
