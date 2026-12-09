# Error analysis: `20261204-1645-modelB-ref-s42`

Model B, fp32, 8659 validation images.

| metric | value |
|---|---|
| **val macro-F1** | 0.9426 |
| val accuracy | 0.953 |
| macro ROC-AUC | 0.9993 |
| errors | 407 |
| errors between diseases of the same crop | 74% |
| Grad-CAM background ratio (mean, random sample) | 0.7542 |
| Corn Common rust: recall | 1.0 |
| Corn Common rust: Grad-CAM background ratio | 1.237 |

Background ratio = share of Grad-CAM mass on background pixels / share of the image that is background. 1 = no preference; above 1 = the model looks at the background more than at the leaf.

Lowest recall: Corn (maize): Cercospora leaf spot Gray leaf spot 0.792, Tomato: Leaf Mold 0.814, Tomato: Early blight 0.838, Tomato: Target Spot 0.866, Potato: healthy 0.875

Largest confusions:

| true | predicted | count | share of true | same crop |
|---|---|---|---|---|
| Tomato: Tomato Yellow Leaf Curl Virus | Tomato: Spider mites Two-spotted spider mite | 25 | 2.9% | yes |
| Corn (maize): Northern Leaf Blight | Corn (maize): Cercospora leaf spot Gray leaf spot | 18 | 12.3% | yes |
| Tomato: Spider mites Two-spotted spider mite | Tomato: Target Spot | 17 | 6.2% | yes |
| Corn (maize): Cercospora leaf spot Gray leaf spot | Corn (maize): Northern Leaf Blight | 16 | 20.8% | yes |
| Tomato: Late blight | Tomato: Early blight | 16 | 5.2% | yes |
| Tomato: Target Spot | Tomato: healthy | 16 | 7.2% | yes |
| Tomato: Tomato Yellow Leaf Curl Virus | Tomato: Bacterial spot | 12 | 1.4% | yes |
| Grape: Black rot | Grape: Esca (Black Measles) | 11 | 5.5% | yes |
| Tomato: Bacterial spot | Tomato: Late blight | 9 | 2.6% | yes |
| Tomato: Leaf Mold | Tomato: Spider mites Two-spotted spider mite | 9 | 5.8% | yes |
