# Error analysis: `20261208-0831-modelC-batch_16_lr1e-4-s42`

Model C, fp32, 8659 validation images.

| metric | value |
|---|---|
| **val macro-F1** | 0.9613 |
| val accuracy | 0.9724 |
| macro ROC-AUC | 0.9998 |
| errors | 239 |
| errors between diseases of the same crop | 85% |
| Grad-CAM background ratio (mean, random sample) | 0.9195 |
| Corn Common rust: recall | 0.9897 |
| Corn Common rust: Grad-CAM background ratio | 1.7005 |

Background ratio = share of Grad-CAM mass on background pixels / share of the image that is background. 1 = no preference; above 1 = the model looks at the background more than at the leaf.

Lowest recall: Corn (maize): Northern Leaf Blight 0.603, Tomato: Early blight 0.744, Peach: healthy 0.879, Potato: healthy 0.917, Tomato: Septoria leaf spot 0.927

Largest confusions:

| true | predicted | count | share of true | same crop |
|---|---|---|---|---|
| Corn (maize): Northern Leaf Blight | Corn (maize): Cercospora leaf spot Gray leaf spot | 58 | 39.7% | yes |
| Tomato: Early blight | Tomato: Bacterial spot | 22 | 13.8% | yes |
| Tomato: Tomato Yellow Leaf Curl Virus | Tomato: Bacterial spot | 13 | 1.5% | yes |
| Tomato: Septoria leaf spot | Potato: Early blight | 12 | 4.2% | no |
| Tomato: Early blight | Tomato: Late blight | 9 | 5.6% | yes |
| Grape: Black rot | Grape: Esca (Black Measles) | 8 | 4.0% | yes |
| Tomato: Target Spot | Tomato: Spider mites Two-spotted spider mite | 8 | 3.6% | yes |
| Peach: healthy | Peach: Bacterial spot | 7 | 12.1% | yes |
| Tomato: Early blight | Tomato: Target Spot | 7 | 4.4% | yes |
| Tomato: Spider mites Two-spotted spider mite | Tomato: Target Spot | 7 | 2.6% | yes |
