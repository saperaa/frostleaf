# Error analysis: `20261208-0621-modelC-lr_1e-6-s42`

Model C, fp32, 8659 validation images.

| metric | value |
|---|---|
| **val macro-F1** | 0.8772 |
| val accuracy | 0.8988 |
| macro ROC-AUC | 0.9975 |
| errors | 876 |
| errors between diseases of the same crop | 68% |
| Grad-CAM background ratio (mean, random sample) | 0.735 |
| Corn Common rust: recall | 0.9795 |
| Corn Common rust: Grad-CAM background ratio | 0.8074 |

Background ratio = share of Grad-CAM mass on background pixels / share of the image that is background. 1 = no preference; above 1 = the model looks at the background more than at the leaf.

Lowest recall: Tomato: Early blight 0.531, Corn (maize): Cercospora leaf spot Gray leaf spot 0.727, Tomato: Late blight 0.731, Tomato: Target Spot 0.744, Tomato: Septoria leaf spot 0.753

Largest confusions:

| true | predicted | count | share of true | same crop |
|---|---|---|---|---|
| Tomato: Tomato Yellow Leaf Curl Virus | Tomato: Spider mites Two-spotted spider mite | 39 | 4.6% | yes |
| Tomato: Target Spot | Tomato: healthy | 34 | 15.2% | yes |
| Tomato: Bacterial spot | Tomato: Target Spot | 26 | 7.6% | yes |
| Tomato: Late blight | Potato: Late blight | 26 | 8.5% | no |
| Tomato: Spider mites Two-spotted spider mite | Tomato: Target Spot | 24 | 8.8% | yes |
| Tomato: Tomato Yellow Leaf Curl Virus | Tomato: Bacterial spot | 21 | 2.5% | yes |
| Corn (maize): Cercospora leaf spot Gray leaf spot | Corn (maize): Northern Leaf Blight | 20 | 26.0% | yes |
| Tomato: Septoria leaf spot | Tomato: Target Spot | 20 | 7.0% | yes |
| Corn (maize): Northern Leaf Blight | Corn (maize): Cercospora leaf spot Gray leaf spot | 19 | 13.0% | yes |
| Grape: Black rot | Grape: Esca (Black Measles) | 19 | 9.5% | yes |
