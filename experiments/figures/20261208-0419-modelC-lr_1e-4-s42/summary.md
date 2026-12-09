# Error analysis: `20261208-0419-modelC-lr_1e-4-s42`

Model C, fp32, 8659 validation images.

| metric | value |
|---|---|
| **val macro-F1** | 0.9666 |
| val accuracy | 0.9767 |
| macro ROC-AUC | 0.9998 |
| errors | 202 |
| errors between diseases of the same crop | 79% |
| Grad-CAM background ratio (mean, random sample) | 1.0122 |
| Corn Common rust: recall | 1.0 |
| Corn Common rust: Grad-CAM background ratio | 0.8141 |

Background ratio = share of Grad-CAM mass on background pixels / share of the image that is background. 1 = no preference; above 1 = the model looks at the background more than at the leaf.

Lowest recall: Apple: Cedar apple rust 0.841, Tomato: Target Spot 0.861, Apple: Apple scab 0.889, Potato: healthy 0.917, Tomato: Early blight 0.919

Largest confusions:

| true | predicted | count | share of true | same crop |
|---|---|---|---|---|
| Tomato: Target Spot | Tomato: healthy | 18 | 8.1% | yes |
| Apple: Apple scab | Apple: Black rot | 11 | 11.1% | yes |
| Tomato: Tomato Yellow Leaf Curl Virus | Tomato: Bacterial spot | 11 | 1.3% | yes |
| Tomato: Target Spot | Tomato: Spider mites Two-spotted spider mite | 9 | 4.0% | yes |
| Corn (maize): Northern Leaf Blight | Corn (maize): Cercospora leaf spot Gray leaf spot | 8 | 5.5% | yes |
| Tomato: Leaf Mold | Tomato: Spider mites Two-spotted spider mite | 8 | 5.1% | yes |
| Pepper bell: Bacterial spot | Pepper bell: healthy | 7 | 4.2% | yes |
| Tomato: Early blight | Tomato: Late blight | 7 | 4.4% | yes |
| Tomato: Late blight | Potato: Late blight | 7 | 2.3% | no |
| Tomato: Spider mites Two-spotted spider mite | Tomato: Target Spot | 6 | 2.2% | yes |
