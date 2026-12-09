# Error analysis: `20261208-1431-modelC-optimizer_sgd_bf16_rtn-s42`

Model C, bf16_rtn, 8659 validation images.

| metric | value |
|---|---|
| **val macro-F1** | 0.0165 |
| val accuracy | 0.0281 |
| macro ROC-AUC | 0.5183 |
| errors | 8416 |
| errors between diseases of the same crop | 10% |
| Grad-CAM background ratio (mean, random sample) | 0.7884 |
| Corn Common rust: recall | 0.0 |
| Corn Common rust: Grad-CAM background ratio | 0.7721 |

Background ratio = share of Grad-CAM mass on background pixels / share of the image that is background. 1 = no preference; above 1 = the model looks at the background more than at the leaf.

Lowest recall: Apple: Apple scab 0.000, Apple: Black rot 0.000, Apple: healthy 0.000, Blueberry: healthy 0.000, Cherry (including sour): Powdery mildew 0.000

Largest confusions:

| true | predicted | count | share of true | same crop |
|---|---|---|---|---|
| Orange: Haunglongbing (Citrus greening) | Tomato: Spider mites Two-spotted spider mite | 358 | 39.5% | no |
| Soybean: healthy | Pepper bell: healthy | 334 | 40.5% | no |
| Tomato: Tomato Yellow Leaf Curl Virus | Corn (maize): Cercospora leaf spot Gray leaf spot | 239 | 28.1% | no |
| Tomato: Bacterial spot | Apple: Cedar apple rust | 149 | 43.8% | no |
| Orange: Haunglongbing (Citrus greening) | Tomato: Bacterial spot | 147 | 16.2% | no |
| Tomato: Tomato Yellow Leaf Curl Virus | Apple: Cedar apple rust | 145 | 17.0% | no |
| Soybean: healthy | Tomato: Spider mites Two-spotted spider mite | 114 | 13.8% | no |
| Tomato: Late blight | Tomato: Spider mites Two-spotted spider mite | 102 | 33.4% | yes |
| Tomato: Tomato Yellow Leaf Curl Virus | Peach: Bacterial spot | 99 | 11.6% | no |
| Blueberry: healthy | Tomato: Spider mites Two-spotted spider mite | 98 | 41.9% | no |
