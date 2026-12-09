# Error analysis: `20261204-1640-modelC-ref-s42`

Model C, fp32, 8659 validation images.

| metric | value |
|---|---|
| **val macro-F1** | 0.9574 |
| val accuracy | 0.967 |
| macro ROC-AUC | 0.9995 |
| errors | 286 |
| errors between diseases of the same crop | 72% |
| Grad-CAM background ratio (mean, random sample) | 0.8922 |
| Corn Common rust: recall | 0.9949 |
| Corn Common rust: Grad-CAM background ratio | 1.4476 |

Background ratio = share of Grad-CAM mass on background pixels / share of the image that is background. 1 = no preference; above 1 = the model looks at the background more than at the leaf.

Lowest recall: Potato: healthy 0.792, Tomato: Early blight 0.825, Corn (maize): Cercospora leaf spot Gray leaf spot 0.831, Tomato: Spider mites Two-spotted spider mite 0.835, Tomato: Target Spot 0.919

Largest confusions:

| true | predicted | count | share of true | same crop |
|---|---|---|---|---|
| Tomato: Spider mites Two-spotted spider mite | Tomato: Target Spot | 33 | 12.1% | yes |
| Corn (maize): Cercospora leaf spot Gray leaf spot | Corn (maize): Northern Leaf Blight | 13 | 16.9% | yes |
| Corn (maize): Northern Leaf Blight | Corn (maize): Cercospora leaf spot Gray leaf spot | 11 | 7.5% | yes |
| Tomato: Septoria leaf spot | Potato: Early blight | 11 | 3.8% | no |
| Tomato: Target Spot | Tomato: healthy | 11 | 4.9% | yes |
| Tomato: Early blight | Tomato: Late blight | 10 | 6.2% | yes |
| Grape: Black rot | Grape: Esca (Black Measles) | 8 | 4.0% | yes |
| Pepper bell: Bacterial spot | Pepper bell: healthy | 8 | 4.8% | yes |
| Tomato: Spider mites Two-spotted spider mite | Tomato: healthy | 8 | 2.9% | yes |
| Pepper bell: healthy | Pepper bell: Bacterial spot | 7 | 2.9% | yes |
