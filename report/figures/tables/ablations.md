| Study                   | Setting             |   Val macro-F1 |   Train macro-F1 |   Freeze rate |   Epochs | run_id                                                   |
|:------------------------|:--------------------|---------------:|-----------------:|--------------:|---------:|:---------------------------------------------------------|
| Precision (Model C)     | fp32 (ref)          |         0.9573 |              nan |      0        |        8 | 20261204-1640-modelC-ref-s42                             |
| Precision (Model C)     | mixed               |         0.9549 |              nan |      0        |        8 | 20261204-1706-modelC-precision_mixed-s42                 |
| Precision (Model C)     | bf16 RTN            |         0.8346 |              nan |      0.969127 |        8 | 20261204-1653-modelC-precision_bf16_rtn-s42              |
| Precision (Model C)     | bf16 SR             |         0.959  |              nan |      0.928903 |        8 | 20261204-1700-modelC-precision_bf16_sr-s42               |
| Precision (Model A)     | fp32 (ref)          |         0.8108 |              nan |      0        |        8 | 20261204-1537-modelA-ref-s42                             |
| Precision (Model A)     | mixed               |         0.7428 |              nan |      0        |        8 | 20261204-1542-modelA-precision_a_mixed-s42               |
| Precision (Model A)     | bf16 RTN            |         0.7557 |              nan |      0.514721 |        8 | 20261204-1727-modelA-precision_a_bf16_rtn-s42            |
| Precision (Model A)     | bf16 SR             |         0.8067 |              nan |      0.475516 |        8 | 20261204-1553-modelA-precision_a_bf16_sr-s42             |
| Dropout                 | 0.0                 |         0.9628 |              nan |      0        |        8 | 20261204-1600-modelC-dropout_0.0-s42                     |
| Dropout                 | 0.3 (ref)           |         0.9573 |              nan |      0        |        8 | 20261204-1640-modelC-ref-s42                             |
| Dropout                 | 0.5                 |         0.9577 |              nan |      0        |        8 | 20261204-1607-modelC-dropout_0.5-s42                     |
| Unfrozen depth          | conv5 (ref)         |         0.9573 |              nan |      0        |        8 | 20261204-1640-modelC-ref-s42                             |
| Unfrozen depth          | conv4 + conv5       |         0.9716 |              nan |      0        |        8 | 20261204-1616-modelC-unfreeze_2blocks-s42                |
| Weight decay (bf16 RTN) | fused               |         0.8374 |              nan |      0.969155 |        8 | 20261204-1714-modelC-decay_fused-s42                     |
| Weight decay (bf16 RTN) | separate            |         0.8386 |              nan |      0.969092 |        8 | 20261204-1721-modelC-decay_separate-s42                  |
| Class weights           | balanced (ref)      |         0.9573 |              nan |      0        |        8 | 20261204-1640-modelC-ref-s42                             |
| Class weights           | off                 |         0.9634 |              nan |      0        |        8 | 20261207-2357-modelC-classweights_off-s42                |
| Augmentation            | flip + rotate (ref) |         0.9573 |              nan |      0        |        8 | 20261204-1640-modelC-ref-s42                             |
| Augmentation            | none                |         0.9709 |              nan |      0        |        8 | 20261208-0206-modelC-augmentation_none-s42               |
| Learning rate           | 1e-4                |         0.9666 |              nan |      0        |        8 | 20261208-0419-modelC-lr_1e-4-s42                         |
| Learning rate           | 1e-5 (ref)          |         0.9573 |              nan |      0        |        8 | 20261204-1640-modelC-ref-s42                             |
| Learning rate           | 1e-6                |         0.8772 |              nan |      0        |        8 | 20261208-0621-modelC-lr_1e-6-s42                         |
| Batch size (lr 1e-4)    | 16                  |         0.9613 |              nan |      0        |        8 | 20261208-0831-modelC-batch_16_lr1e-4-s42                 |
| Batch size (lr 1e-4)    | 32                  |         0.9666 |              nan |      0        |        8 | 20261208-0419-modelC-lr_1e-4-s42                         |
| Batch size (lr 1e-4)    | 64                  |         0.9555 |              nan |      0        |        8 | 20261208-1032-modelC-batch_64_lr1e-4-s42                 |
| Optimizer               | Adam fp32 (ref)     |         0.9573 |              nan |      0        |        8 | 20261204-1640-modelC-ref-s42                             |
| Optimizer               | SGD fp32            |         0.2095 |              nan |      0        |        8 | 20261208-1231-modelC-optimizer_sgd-s42                   |
| Optimizer               | SGD+mom. fp32       |         0.8779 |              nan |      0        |        8 | 20261208-1631-modelC-optimizer_sgd_momentum-s42          |
| Optimizer               | SGD bf16 RTN        |         0.0165 |              nan |      0.999343 |        8 | 20261208-1431-modelC-optimizer_sgd_bf16_rtn-s42          |
| Optimizer               | SGD+mom. bf16 RTN   |         0.0231 |              nan |      0.999336 |        8 | 20261208-1832-modelC-optimizer_sgd_momentum_bf16_rtn-s42 |
