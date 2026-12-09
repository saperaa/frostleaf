# Error analysis: `20261208-0206-modelC-augmentation_none-s42`

Model C, fp32, 8659 validation images.

| metric | value |
|---|---|
| **val macro-F1** | 0.9709 |
| val accuracy | 0.9797 |
| macro ROC-AUC | 0.9996 |
| errors | 176 |
| errors between diseases of the same crop | 80% |
| Grad-CAM background ratio (mean, random sample) | 1.0123 |
| Corn Common rust: recall | 1.0 |
| Corn Common rust: Grad-CAM background ratio | 1.3368 |

Background ratio = share of Grad-CAM mass on background pixels / share of the image that is background. 1 = no preference; above 1 = the model looks at the background more than at the leaf.

Lowest recall: Apple: Apple scab 0.828, Potato: healthy 0.875, Corn (maize): Cercospora leaf spot Gray leaf spot 0.883, Corn (maize): Northern Leaf Blight 0.897, Pepper bell: Bacterial spot 0.927

Largest confusions:

| true | predicted | count | share of true | same crop |
|---|---|---|---|---|
| Corn (maize): Northern Leaf Blight | Corn (maize): Cercospora leaf spot Gray leaf spot | 13 | 8.9% | yes |
| Apple: Apple scab | Apple: healthy | 10 | 10.1% | yes |
| Tomato: Late blight | Potato: Late blight | 10 | 3.3% | no |
| Tomato: Late blight | Tomato: Early blight | 10 | 3.3% | yes |
| Corn (maize): Cercospora leaf spot Gray leaf spot | Corn (maize): Northern Leaf Blight | 9 | 11.7% | yes |
| Pepper bell: Bacterial spot | Pepper bell: healthy | 8 | 4.8% | yes |
| Tomato: Septoria leaf spot | Tomato: Target Spot | 7 | 2.4% | yes |
| Tomato: Spider mites Two-spotted spider mite | Tomato: Target Spot | 7 | 2.6% | yes |
| Tomato: Target Spot | Tomato: Spider mites Two-spotted spider mite | 7 | 3.1% | yes |
| Apple: Apple scab | Apple: Black rot | 6 | 6.1% | yes |
