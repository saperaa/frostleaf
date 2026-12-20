# Most common confusions of the final model on the test set

Both directions added, summed over the 3 seeds (430 errors in total). Built by `python -m src.final_curves` from the committed confusion matrices; nothing is scored again.

| class 1 | class 2 | 1 predicted as 2 | 2 predicted as 1 | errors | share of all errors | same crop |
|---|---|---:|---:|---:|---:|---|
| Corn (maize): Cercospora leaf spot Gray leaf spot | Corn (maize): Northern Leaf Blight | 24 | 40 | 64 | 14.9% | yes |
| Tomato: Bacterial spot | Tomato: Tomato Yellow Leaf Curl Virus | 0 | 44 | 44 | 10.2% | yes |
| Tomato: Spider mites Two-spotted spider mite | Tomato: Target Spot | 21 | 4 | 25 | 5.8% | yes |
| Tomato: Spider mites Two-spotted spider mite | Tomato: Tomato Yellow Leaf Curl Virus | 0 | 19 | 19 | 4.4% | yes |
| Potato: Late blight | Tomato: Late blight | 10 | 8 | 18 | 4.2% | no |
| Tomato: Bacterial spot | Tomato: Late blight | 1 | 17 | 18 | 4.2% | yes |
| Pepper bell: Bacterial spot | Pepper bell: healthy | 1 | 14 | 15 | 3.5% | yes |
| Cherry (including sour): healthy | Raspberry: healthy | 0 | 13 | 13 | 3.0% | no |
