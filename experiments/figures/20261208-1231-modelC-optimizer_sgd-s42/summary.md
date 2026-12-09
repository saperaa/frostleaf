# Error analysis: `20261208-1231-modelC-optimizer_sgd-s42`

Model C, fp32, 8659 validation images.

| metric | value |
|---|---|
| **val macro-F1** | 0.2095 |
| val accuracy | 0.2426 |
| macro ROC-AUC | 0.8379 |
| errors | 6558 |
| errors between diseases of the same crop | 26% |
| Grad-CAM background ratio (mean, random sample) | 0.7309 |
| Corn Common rust: recall | 0.7385 |
| Corn Common rust: Grad-CAM background ratio | 0.6194 |

Background ratio = share of Grad-CAM mass on background pixels / share of the image that is background. 1 = no preference; above 1 = the model looks at the background more than at the leaf.

Lowest recall: Apple: Apple scab 0.000, Potato: Late blight 0.000, Tomato: Bacterial spot 0.003, Tomato: Target Spot 0.004, Tomato: Late blight 0.013

Largest confusions:

| true | predicted | count | share of true | same crop |
|---|---|---|---|---|
| Orange: Haunglongbing (Citrus greening) | Potato: healthy | 294 | 32.5% | no |
| Soybean: healthy | Potato: healthy | 190 | 23.1% | no |
| Soybean: healthy | Cherry (including sour): healthy | 163 | 19.8% | no |
| Tomato: Tomato Yellow Leaf Curl Virus | Tomato: Tomato mosaic virus | 155 | 18.2% | yes |
| Tomato: Tomato Yellow Leaf Curl Virus | Tomato: Leaf Mold | 122 | 14.3% | yes |
| Tomato: Bacterial spot | Tomato: Leaf Mold | 99 | 29.1% | yes |
| Peach: Bacterial spot | Peach: healthy | 96 | 27.3% | yes |
| Apple: healthy | Grape: healthy | 91 | 33.5% | no |
| Tomato: healthy | Grape: healthy | 78 | 31.1% | no |
| Orange: Haunglongbing (Citrus greening) | Tomato: Spider mites Two-spotted spider mite | 70 | 7.7% | no |
