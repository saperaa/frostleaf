# Models B and C: ResNet-50 transfer learning (Phase 3, #17)

Model B is the frozen-feature arm of H1. A ResNet-50 pretrained on ImageNet is
used as a fixed feature extractor and only a new classifier head trains.
Model C is the same network with the top stage (`conv5`) unfrozen and
fine-tuned at a small learning rate (1e-5). H1 predicts that in pure-bf16
weight storage most of Model C's fine-tuning updates round away, so it ends
up close to Model B.

Both are built in `src/models.py` (`build_model_b_frozen`,
`build_model_c_finetune`) and returned as `src.precision.PrecisionModel`.
Inputs are 160 × 160 × 3 images scaled to [0, 1] by `src.data.preprocess`,
and there are 38 classes.

## Architecture

```
image 160x160x3 in [0, 1]
  -> ResNetPreprocess: x255, RGB->BGR, minus ImageNet mean    (0 params, float32)
  -> ResNet-50 base, include_top=False, called with training=False
       conv1 (7x7/2 -> 80x80x64) + max-pool (3x3/2) ->  40x40x64
       conv2: 3 bottleneck blocks                 ->  40x40x256
       conv3: 4 bottleneck blocks                 ->  20x20x512
       conv4: 6 bottleneck blocks                 ->  10x10x1024
       conv5: 3 bottleneck blocks                 ->   5x5x2048    <- Model C trains this stage
  -> GlobalAveragePooling2D                       ->  2048
  -> Dropout(0.3)                                 ->  2048
  -> Dense(38, softmax, float32)                  ->  38
```

What trains:

| | ResNet-50 convolutions | ResNet-50 BatchNorm (γ, β, moving stats) | Head |
|---|---|---|---|
| Model B | frozen | frozen, inference mode | trains |
| Model C | `conv5_*` trains, the rest frozen | frozen, inference mode | trains |
| Model C, #18 ablation (`unfreeze_blocks: 2`) | `conv4_*` and `conv5_*` train | frozen, inference mode | trains |

## Parameter counts by hand

Formulas, as in `report/model_a_design.md`:
- Conv2D: k × k × C_in × C_out + C_out. Every ResNet-50 convolution in
  `keras.applications` has a bias.
- BatchNorm: 4 × C (γ, β, moving mean, moving variance).
- Dense: n_in × n_out + n_out.

A **bottleneck block** with input C_in, middle width m and output 4m has three
convolutions: 1×1 (C_in → m), 3×3 (m → m) and 1×1 (m → 4m), each followed by
BatchNorm. The first block of each stage also has a 1×1 shortcut convolution
(`_0_conv`, C_in → 4m) with its own BatchNorm, because the shortcut has to
change the channel count.

### conv1

| Layer | Hand count | Params |
|---|---|---:|
| conv1_conv 7×7, 3 → 64 | 7·7·3·64 + 64 = 9,408 + 64 | 9,472 |
| conv1_bn | 4 · 64 | 256 |
| **conv1 total** | | **9,728** |

### conv2 (3 blocks, m = 64, output 256)

| Block | Convolutions | BatchNorm | Total |
|---|---|---:|---:|
| block1 (C_in 64) | 0_conv 64·256+256 = 16,640; 1_conv 64·64+64 = 4,160; 2_conv 3·3·64·64+64 = 36,928; 3_conv 64·256+256 = 16,640 → 74,368 | 4·(256+64+64+256) = 2,560 | 76,928 |
| block2, block3 (C_in 256) | 1_conv 256·64+64 = 16,448; 2_conv 36,928; 3_conv 16,640 → 70,016 | 4·(64+64+256) = 1,536 | 71,552 each |
| **conv2 total** | | | 76,928 + 2·71,552 = **220,032** |

### conv3 (4 blocks, m = 128, output 512)

| Block | Convolutions | BatchNorm | Total |
|---|---|---:|---:|
| block1 (C_in 256) | 0_conv 256·512+512 = 131,584; 1_conv 256·128+128 = 32,896; 2_conv 3·3·128·128+128 = 147,584; 3_conv 128·512+512 = 66,048 → 378,112 | 4·(512+128+128+512) = 5,120 | 383,232 |
| block2–4 (C_in 512) | 1_conv 512·128+128 = 65,664; 2_conv 147,584; 3_conv 66,048 → 279,296 | 4·(128+128+512) = 3,072 | 282,368 each |
| **conv3 total** | | | 383,232 + 3·282,368 = **1,230,336** |

### conv4 (6 blocks, m = 256, output 1024)

| Block | Convolutions | BatchNorm | Total |
|---|---|---:|---:|
| block1 (C_in 512) | 0_conv 512·1024+1024 = 525,312; 1_conv 512·256+256 = 131,328; 2_conv 3·3·256·256+256 = 590,080; 3_conv 256·1024+1024 = 263,168 → 1,509,888 | 4·(1024+256+256+1024) = 10,240 | 1,520,128 |
| block2–6 (C_in 1024) | 1_conv 1024·256+256 = 262,400; 2_conv 590,080; 3_conv 263,168 → 1,115,648 | 4·(256+256+1024) = 6,144 | 1,121,792 each |
| **conv4 total** | convolutions 1,509,888 + 5·1,115,648 = 7,088,128 | 10,240 + 5·6,144 = 40,960 | **7,129,088** |

### conv5 (3 blocks, m = 512, output 2048)

| Block | Convolutions | BatchNorm | Total |
|---|---|---:|---:|
| block1 (C_in 1024) | 0_conv 1024·2048+2048 = 2,099,200; 1_conv 1024·512+512 = 524,800; 2_conv 3·3·512·512+512 = 2,359,808; 3_conv 512·2048+2048 = 1,050,624 → 6,034,432 | 4·(2048+512+512+2048) = 20,480 | 6,054,912 |
| block2, block3 (C_in 2048) | 1_conv 2048·512+512 = 1,049,088; 2_conv 2,359,808; 3_conv 1,050,624 → 4,459,520 | 4·(512+512+2048) = 12,288 | 4,471,808 each |
| **conv5 total** | convolutions 6,034,432 + 2·4,459,520 = 14,953,472 | 20,480 + 2·12,288 = 45,056 | **14,998,528** |

### ResNet-50 base and head

| Part | Hand count | Params |
|---|---|---:|
| ResNet-50 base | 9,728 + 220,032 + 1,230,336 + 7,129,088 + 14,998,528 | **23,587,712** |
| of which BatchNorm moving mean + variance (never trainable) | half of all BatchNorm params: (256 + 5,632 + 14,336 + 40,960 + 45,056) / 2 = 106,240 / 2 | 53,120 |
| ResNetPreprocess, GAP, Dropout | no weights | 0 |
| Head: Dense 2048 → 38 | 2048·38 + 38 = 77,824 + 38 | **77,862** |
| **Whole model (B and C)** | 23,587,712 + 77,862 | **23,665,574** |

### Trainable vs non-trainable

| Model | Trainable (hand) | Non-trainable (hand) | `model.summary()` |
|---|---:|---:|---|
| B | head only = **77,862** | whole base = **23,587,712** | 77,862 / 23,587,712 |
| C | conv5 convolutions + head = 14,953,472 + 77,862 = **15,031,334** | 23,587,712 − 14,953,472 = **8,634,240** | 15,031,334 / 8,634,240 |
| C, 2 stages (#18) | (conv4 + conv5 convolutions) + head = 7,088,128 + 14,953,472 + 77,862 = **22,119,462** | 23,587,712 − 22,041,600 = **1,546,112** | 22,119,462 / 1,546,112 |

The ImageNet weights do not change the counts. All of these numbers, plus
the per-stage totals, match Keras 3.15.1 at 160 px, and
`tests/test_models.py` checks the model totals on every `pytest -q` run.

## Why each choice

- **ResNet-50 with ImageNet weights.** The spec requires it. Its 23.6M
  parameters were trained on 1.2M images, so its features for edges,
  textures and colour patches transfer to leaves. With PlantVillage's
  ≈ 35,000 training images, the network could not learn features like these
  from scratch (that is Model A's role).
- **Preprocessing inside the model, in float32.** ImageNet weights expect
  "caffe" inputs: BGR channel order with the ImageNet mean subtracted, on a
  0–255 scale. `src.data.preprocess` gives [0, 1] RGB, the same input every
  model and `predict.py` share. So the conversion is one parameter-free layer
  at the front of B and C, and the pipeline stays identical for all three
  models. It is kept in float32 because under the `mixed` policy bf16 has
  only 8 significant bits, which would round pixel values above 128 to whole
  numbers before the mean is subtracted.
- **`base(x, training=False)`, with BatchNorm γ and β frozen.** BatchNorm
  keeps using the ImageNet moving statistics. Fine-tuning batches of 32 from
  one dataset would otherwise overwrite the statistics the pretrained weights
  depend on. Keras 3 ignores this flag inside `fit()`; `src/precision.py`
  fixes that, and two tests guard the fix (Phase 2). Freezing γ and β as well
  leaves convolutions as the only kind of backbone weight that trains. This
  matches the Colab timing notebook (#11), whose 8-epochs-per-run budget was
  measured on exactly this setup (15.0M trainable).
- **Unfreezing only conv5 (Model C).** The top stage holds the most
  task-specific features, and the lower stages hold generic edges and
  textures that transfer as they are. conv5 has 14.95M of the base's 23.59M
  parameters, which is enough capacity to adapt, while 8.6M stay fixed. #18
  tests unfreezing conv4 as well.
- **Same head as Model A (GAP → Dropout 0.3 → Dense softmax).** All three
  models then differ only in their feature extractor. GAP instead of Flatten
  keeps the head small: Flatten of the 5 × 5 × 2048 map would need
  51,200 · 38 + 38 = 1,945,638 head weights instead of 77,862. Dropout is the
  only regulariser on the new layer.
- **Head in float32 under `mixed`.** Softmax and cross-entropy are computed in
  float32, as the Keras mixed-precision guide recommends.
- **Model C starts from Model B (`model.init_from`, optional).** The spec
  starts Model C from Model B's trained weights, head included. At lr 1e-5 a
  random head would barely move, especially in bf16, where its updates round
  away. So `build_model_c_finetune` can load a Model B `model.weights.h5`. The
  two models have the same layers and differ only in what trains.

## Link to the bf16 study

With `variable_groups={"backbone": [base], "head": [classifier]}`, every run
logs `freeze_rate_backbone` and `freeze_rate_head` per epoch in
`experiments/runs/<run_id>/history.json`. Model A uses the same two group
names, so H1 can be compared group by group.

A typical pretrained conv5 weight is about 0.01. In [2⁻⁷, 2⁻⁶), one bf16 step
is 2⁻¹⁴ ≈ 6.1e-5, so any update below ≈ 3e-5 rounds away. Adam moves each
weight by roughly the learning rate per step. For Model C at lr 1e-5 that is
about a third of the threshold, so H1 predicts that most backbone updates
vanish in `bf16_rtn`. Stochastic rounding (`bf16_sr`, H2) keeps each update
in expectation instead.
