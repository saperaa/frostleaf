# Error analysis: `20261208-1631-modelC-optimizer_sgd_momentum-s42`

Model C, fp32, 8659 validation images.

| metric | value |
|---|---|
| **val macro-F1** | 0.8779 |
| val accuracy | 0.8931 |
| macro ROC-AUC | 0.9975 |
| errors | 926 |
| errors between diseases of the same crop | 72% |
| Grad-CAM background ratio (mean, random sample) | 0.7105 |
| Corn Common rust: recall | 0.9692 |
| Corn Common rust: Grad-CAM background ratio | 0.8912 |

Background ratio = share of Grad-CAM mass on background pixels / share of the image that is background. 1 = no preference; above 1 = the model looks at the background more than at the leaf.

Lowest recall: Tomato: Early blight 0.525, Tomato: Septoria leaf spot 0.683, Tomato: Spider mites Two-spotted spider mite 0.691, Tomato: Late blight 0.692, Tomato: Target Spot 0.767

Largest confusions:

| true | predicted | count | share of true | same crop |
|---|---|---|---|---|
| Tomato: Tomato Yellow Leaf Curl Virus | Tomato: Spider mites Two-spotted spider mite | 44 | 5.2% | yes |
| Tomato: Septoria leaf spot | Tomato: Target Spot | 41 | 14.3% | yes |
| Tomato: Spider mites Two-spotted spider mite | Tomato: healthy | 40 | 14.7% | yes |
| Tomato: Spider mites Two-spotted spider mite | Tomato: Target Spot | 38 | 14.0% | yes |
| Tomato: Target Spot | Tomato: healthy | 37 | 16.6% | yes |
| Tomato: Bacterial spot | Tomato: Septoria leaf spot | 32 | 9.4% | yes |
| Tomato: Late blight | Potato: Late blight | 29 | 9.5% | no |
| Tomato: Early blight | Tomato: Target Spot | 24 | 15.0% | yes |
| Corn (maize): Northern Leaf Blight | Corn (maize): Cercospora leaf spot Gray leaf spot | 21 | 14.4% | yes |
| Tomato: Early blight | Tomato: Late blight | 21 | 13.1% | yes |
