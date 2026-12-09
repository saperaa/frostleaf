# Error analysis: `20261208-1832-modelC-optimizer_sgd_momentum_bf16_rtn-s42`

Model C, bf16_rtn, 8659 validation images.

| metric | value |
|---|---|
| **val macro-F1** | 0.0231 |
| val accuracy | 0.0338 |
| macro ROC-AUC | 0.5701 |
| errors | 8366 |
| errors between diseases of the same crop | 11% |
| Grad-CAM background ratio (mean, random sample) | 0.8136 |
| Corn Common rust: recall | 0.0 |
| Corn Common rust: Grad-CAM background ratio | 0.796 |

Background ratio = share of Grad-CAM mass on background pixels / share of the image that is background. 1 = no preference; above 1 = the model looks at the background more than at the leaf.

Lowest recall: Apple: Apple scab 0.000, Apple: Black rot 0.000, Apple: healthy 0.000, Cherry (including sour): Powdery mildew 0.000, Cherry (including sour): healthy 0.000

Largest confusions:

| true | predicted | count | share of true | same crop |
|---|---|---|---|---|
| Soybean: healthy | Pepper bell: healthy | 373 | 45.3% | no |
| Orange: Haunglongbing (Citrus greening) | Tomato: Spider mites Two-spotted spider mite | 264 | 29.1% | no |
| Orange: Haunglongbing (Citrus greening) | Tomato: Bacterial spot | 186 | 20.5% | no |
| Orange: Haunglongbing (Citrus greening) | Potato: healthy | 176 | 19.4% | no |
| Tomato: Tomato Yellow Leaf Curl Virus | Corn (maize): Cercospora leaf spot Gray leaf spot | 145 | 17.0% | no |
| Tomato: Tomato Yellow Leaf Curl Virus | Apple: Cedar apple rust | 121 | 14.2% | no |
| Tomato: Tomato Yellow Leaf Curl Virus | Peach: Bacterial spot | 121 | 14.2% | no |
| Tomato: Bacterial spot | Apple: Cedar apple rust | 119 | 35.0% | no |
| Tomato: Bacterial spot | Peach: Bacterial spot | 114 | 33.5% | no |
| Tomato: Spider mites Two-spotted spider mite | Pepper bell: healthy | 106 | 39.0% | no |
