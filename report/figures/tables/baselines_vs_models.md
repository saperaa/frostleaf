| Model                                         | Val macro-F1    |   Params | Epochs     | run_id                                                                                   |
|:----------------------------------------------|:----------------|---------:|:-----------|:-----------------------------------------------------------------------------------------|
| Majority class                                | 0.005           |        0 |            | 20261126-1316-baseline-majority-class-ref-s42                                            |
| Logistic regression (32×32 px)                | 0.6167          |   116774 |            | 20261126-1320-baseline-logistic-regression-ref-s42                                       |
| Model A (CNN from scratch)                    | 0.8333          |   400102 | 10         | 20261204-1605-modelA-ref-s42                                                             |
| Model B (frozen ResNet-50 + head)             | 0.9421          | 23665574 | 8          | 20261204-1645-modelB-ref-s42                                                             |
| Model C (fine-tuned, conv5, lr 1e-5)          | 0.9573          | 23665574 | 8          | 20261204-1640-modelC-ref-s42                                                             |
| Final Model C (conv4+conv5, lr 1e-4), 3 seeds | 0.9839 ± 0.0030 | 23665574 | 15, 24, 18 | 20261215-1530-modelC-ref-s42, 20261215-1802-modelC-ref-s43, 20261215-1958-modelC-ref-s44 |
