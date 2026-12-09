# Error analysis: `20261204-1605-modelA-ref-s42`

Model A, fp32, 8659 validation images.

| metric | value |
|---|---|
| **val macro-F1** | 0.8333 |
| val accuracy | 0.8555 |
| macro ROC-AUC | 0.9958 |
| errors | 1251 |
| errors between diseases of the same crop | 58% |
| Grad-CAM background ratio (mean, random sample) | 0.8223 |
| Corn Common rust: recall | 0.9744 |
| Corn Common rust: Grad-CAM background ratio | 1.9793 |

Background ratio = share of Grad-CAM mass on background pixels / share of the image that is background. 1 = no preference; above 1 = the model looks at the background more than at the leaf.

Lowest recall: Corn (maize): Northern Leaf Blight 0.438, Tomato: Late blight 0.449, Tomato: Spider mites Two-spotted spider mite 0.529, Potato: Late blight 0.550, Tomato: Target Spot 0.601

Largest confusions:

| true | predicted | count | share of true | same crop |
|---|---|---|---|---|
| Tomato: Tomato Yellow Leaf Curl Virus | Tomato: Spider mites Two-spotted spider mite | 147 | 17.3% | yes |
| Tomato: Spider mites Two-spotted spider mite | Tomato: healthy | 104 | 38.2% | yes |
| Corn (maize): Northern Leaf Blight | Corn (maize): Cercospora leaf spot Gray leaf spot | 82 | 56.2% | yes |
| Grape: Black rot | Grape: Esca (Black Measles) | 66 | 33.0% | yes |
| Tomato: Target Spot | Tomato: healthy | 65 | 29.1% | yes |
| Tomato: Late blight | Tomato: healthy | 31 | 10.2% | yes |
| Potato: Late blight | Potato: Early blight | 25 | 15.6% | yes |
| Tomato: Late blight | Tomato: Early blight | 23 | 7.5% | yes |
| Tomato: Late blight | Tomato: Spider mites Two-spotted spider mite | 22 | 7.2% | yes |
| Tomato: Leaf Mold | Tomato: Spider mites Two-spotted spider mite | 20 | 12.8% | yes |
