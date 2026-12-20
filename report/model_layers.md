# Every layer of Models A, B and C: output shape and parameter count

Built by `python -m src.model_figures`. The counts come from the hand formulas (Conv2D k·k·C_in·C_out + C_out, BatchNorm 4·C, Dense n_in·n_out + n_out); the script checks each one against Keras and stops on a mismatch. Why each choice was made: `report/model_a_design.md`, `report/model_b_c_design.md`.

![Architectures](figures/model_architectures.png)

| Model | Total (hand) | Trainable (hand) | Non-trainable | Matches `model.summary()` |
|---|---:|---:|---:|---|
| A: CNN from scratch | 400,102 | 399,142 | 960 | yes |
| B: ResNet-50 frozen | 23,665,574 | 77,862 | 23,587,712 | yes |
| C: conv5 fine-tuned | 23,665,574 | 15,031,334 | 8,634,240 | yes |
| Final C: conv4 + conv5 fine-tuned | 23,665,574 | 22,119,462 | 1,546,112 | yes |

## Model A (20 layers)

| # | Layer | Type | Output shape | Hand count | Params |
|---:|---|---|---|---|---:|
| 0 | `image` | InputLayer | 160 × 160 × 3 | – | 0 |
| 1 | `block1_conv` | Conv2D | 160 × 160 × 32 | 3·3·3·32 + 32 | 896 |
| 2 | `block1_bn` | BatchNormalization | 160 × 160 × 32 | 4·32 | 128 |
| 3 | `block1_relu` | Activation | 160 × 160 × 32 | – | 0 |
| 4 | `block1_pool` | MaxPooling2D | 80 × 80 × 32 | – | 0 |
| 5 | `block2_conv` | Conv2D | 80 × 80 × 64 | 3·3·32·64 + 64 | 18,496 |
| 6 | `block2_bn` | BatchNormalization | 80 × 80 × 64 | 4·64 | 256 |
| 7 | `block2_relu` | Activation | 80 × 80 × 64 | – | 0 |
| 8 | `block2_pool` | MaxPooling2D | 40 × 40 × 64 | – | 0 |
| 9 | `block3_conv` | Conv2D | 40 × 40 × 128 | 3·3·64·128 + 128 | 73,856 |
| 10 | `block3_bn` | BatchNormalization | 40 × 40 × 128 | 4·128 | 512 |
| 11 | `block3_relu` | Activation | 40 × 40 × 128 | – | 0 |
| 12 | `block3_pool` | MaxPooling2D | 20 × 20 × 128 | – | 0 |
| 13 | `block4_conv` | Conv2D | 20 × 20 × 256 | 3·3·128·256 + 256 | 295,168 |
| 14 | `block4_bn` | BatchNormalization | 20 × 20 × 256 | 4·256 | 1,024 |
| 15 | `block4_relu` | Activation | 20 × 20 × 256 | – | 0 |
| 16 | `block4_pool` | MaxPooling2D | 10 × 10 × 256 | – | 0 |
| 17 | `gap` | GlobalAveragePooling2D | 256 | – | 0 |
| 18 | `dropout` | Dropout | 256 | – | 0 |
| 19 | `classifier` | Dense | 38 | 256·38 + 38 | 9,766 |

## Models B and C (180 layers, ResNet-50 opened up)

B and C have the same layers and shapes; only what trains differs. BatchNorm stays frozen in all of them.

| # | Layer | Type | Output shape | Hand count | Params | B | C | Final C |
|---:|---|---|---|---|---:|---|---|---|
| 0 | `image` | InputLayer | 160 × 160 × 3 | – | 0 | – | – | – |
| 1 | `resnet_preprocess` | ResNetPreprocess | 160 × 160 × 3 | – | 0 | – | – | – |
| 2 | `input_layer_1` | InputLayer | 160 × 160 × 3 | – | 0 | – | – | – |
| 3 | `conv1_pad` | ZeroPadding2D | 166 × 166 × 3 | – | 0 | – | – | – |
| 4 | `conv1_conv` | Conv2D | 80 × 80 × 64 | 7·7·3·64 + 64 | 9,472 | frozen | frozen | frozen |
| 5 | `conv1_bn` | BatchNormalization | 80 × 80 × 64 | 4·64 | 256 | frozen | frozen | frozen |
| 6 | `conv1_relu` | Activation | 80 × 80 × 64 | – | 0 | – | – | – |
| 7 | `pool1_pad` | ZeroPadding2D | 82 × 82 × 64 | – | 0 | – | – | – |
| 8 | `pool1_pool` | MaxPooling2D | 40 × 40 × 64 | – | 0 | – | – | – |
| 9 | `conv2_block1_1_conv` | Conv2D | 40 × 40 × 64 | 1·1·64·64 + 64 | 4,160 | frozen | frozen | frozen |
| 10 | `conv2_block1_1_bn` | BatchNormalization | 40 × 40 × 64 | 4·64 | 256 | frozen | frozen | frozen |
| 11 | `conv2_block1_1_relu` | Activation | 40 × 40 × 64 | – | 0 | – | – | – |
| 12 | `conv2_block1_2_conv` | Conv2D | 40 × 40 × 64 | 3·3·64·64 + 64 | 36,928 | frozen | frozen | frozen |
| 13 | `conv2_block1_2_bn` | BatchNormalization | 40 × 40 × 64 | 4·64 | 256 | frozen | frozen | frozen |
| 14 | `conv2_block1_2_relu` | Activation | 40 × 40 × 64 | – | 0 | – | – | – |
| 15 | `conv2_block1_0_conv` | Conv2D | 40 × 40 × 256 | 1·1·64·256 + 256 | 16,640 | frozen | frozen | frozen |
| 16 | `conv2_block1_3_conv` | Conv2D | 40 × 40 × 256 | 1·1·64·256 + 256 | 16,640 | frozen | frozen | frozen |
| 17 | `conv2_block1_0_bn` | BatchNormalization | 40 × 40 × 256 | 4·256 | 1,024 | frozen | frozen | frozen |
| 18 | `conv2_block1_3_bn` | BatchNormalization | 40 × 40 × 256 | 4·256 | 1,024 | frozen | frozen | frozen |
| 19 | `conv2_block1_add` | Add | 40 × 40 × 256 | – | 0 | – | – | – |
| 20 | `conv2_block1_out` | Activation | 40 × 40 × 256 | – | 0 | – | – | – |
| 21 | `conv2_block2_1_conv` | Conv2D | 40 × 40 × 64 | 1·1·256·64 + 64 | 16,448 | frozen | frozen | frozen |
| 22 | `conv2_block2_1_bn` | BatchNormalization | 40 × 40 × 64 | 4·64 | 256 | frozen | frozen | frozen |
| 23 | `conv2_block2_1_relu` | Activation | 40 × 40 × 64 | – | 0 | – | – | – |
| 24 | `conv2_block2_2_conv` | Conv2D | 40 × 40 × 64 | 3·3·64·64 + 64 | 36,928 | frozen | frozen | frozen |
| 25 | `conv2_block2_2_bn` | BatchNormalization | 40 × 40 × 64 | 4·64 | 256 | frozen | frozen | frozen |
| 26 | `conv2_block2_2_relu` | Activation | 40 × 40 × 64 | – | 0 | – | – | – |
| 27 | `conv2_block2_3_conv` | Conv2D | 40 × 40 × 256 | 1·1·64·256 + 256 | 16,640 | frozen | frozen | frozen |
| 28 | `conv2_block2_3_bn` | BatchNormalization | 40 × 40 × 256 | 4·256 | 1,024 | frozen | frozen | frozen |
| 29 | `conv2_block2_add` | Add | 40 × 40 × 256 | – | 0 | – | – | – |
| 30 | `conv2_block2_out` | Activation | 40 × 40 × 256 | – | 0 | – | – | – |
| 31 | `conv2_block3_1_conv` | Conv2D | 40 × 40 × 64 | 1·1·256·64 + 64 | 16,448 | frozen | frozen | frozen |
| 32 | `conv2_block3_1_bn` | BatchNormalization | 40 × 40 × 64 | 4·64 | 256 | frozen | frozen | frozen |
| 33 | `conv2_block3_1_relu` | Activation | 40 × 40 × 64 | – | 0 | – | – | – |
| 34 | `conv2_block3_2_conv` | Conv2D | 40 × 40 × 64 | 3·3·64·64 + 64 | 36,928 | frozen | frozen | frozen |
| 35 | `conv2_block3_2_bn` | BatchNormalization | 40 × 40 × 64 | 4·64 | 256 | frozen | frozen | frozen |
| 36 | `conv2_block3_2_relu` | Activation | 40 × 40 × 64 | – | 0 | – | – | – |
| 37 | `conv2_block3_3_conv` | Conv2D | 40 × 40 × 256 | 1·1·64·256 + 256 | 16,640 | frozen | frozen | frozen |
| 38 | `conv2_block3_3_bn` | BatchNormalization | 40 × 40 × 256 | 4·256 | 1,024 | frozen | frozen | frozen |
| 39 | `conv2_block3_add` | Add | 40 × 40 × 256 | – | 0 | – | – | – |
| 40 | `conv2_block3_out` | Activation | 40 × 40 × 256 | – | 0 | – | – | – |
| 41 | `conv3_block1_1_conv` | Conv2D | 20 × 20 × 128 | 1·1·256·128 + 128 | 32,896 | frozen | frozen | frozen |
| 42 | `conv3_block1_1_bn` | BatchNormalization | 20 × 20 × 128 | 4·128 | 512 | frozen | frozen | frozen |
| 43 | `conv3_block1_1_relu` | Activation | 20 × 20 × 128 | – | 0 | – | – | – |
| 44 | `conv3_block1_2_conv` | Conv2D | 20 × 20 × 128 | 3·3·128·128 + 128 | 147,584 | frozen | frozen | frozen |
| 45 | `conv3_block1_2_bn` | BatchNormalization | 20 × 20 × 128 | 4·128 | 512 | frozen | frozen | frozen |
| 46 | `conv3_block1_2_relu` | Activation | 20 × 20 × 128 | – | 0 | – | – | – |
| 47 | `conv3_block1_0_conv` | Conv2D | 20 × 20 × 512 | 1·1·256·512 + 512 | 131,584 | frozen | frozen | frozen |
| 48 | `conv3_block1_3_conv` | Conv2D | 20 × 20 × 512 | 1·1·128·512 + 512 | 66,048 | frozen | frozen | frozen |
| 49 | `conv3_block1_0_bn` | BatchNormalization | 20 × 20 × 512 | 4·512 | 2,048 | frozen | frozen | frozen |
| 50 | `conv3_block1_3_bn` | BatchNormalization | 20 × 20 × 512 | 4·512 | 2,048 | frozen | frozen | frozen |
| 51 | `conv3_block1_add` | Add | 20 × 20 × 512 | – | 0 | – | – | – |
| 52 | `conv3_block1_out` | Activation | 20 × 20 × 512 | – | 0 | – | – | – |
| 53 | `conv3_block2_1_conv` | Conv2D | 20 × 20 × 128 | 1·1·512·128 + 128 | 65,664 | frozen | frozen | frozen |
| 54 | `conv3_block2_1_bn` | BatchNormalization | 20 × 20 × 128 | 4·128 | 512 | frozen | frozen | frozen |
| 55 | `conv3_block2_1_relu` | Activation | 20 × 20 × 128 | – | 0 | – | – | – |
| 56 | `conv3_block2_2_conv` | Conv2D | 20 × 20 × 128 | 3·3·128·128 + 128 | 147,584 | frozen | frozen | frozen |
| 57 | `conv3_block2_2_bn` | BatchNormalization | 20 × 20 × 128 | 4·128 | 512 | frozen | frozen | frozen |
| 58 | `conv3_block2_2_relu` | Activation | 20 × 20 × 128 | – | 0 | – | – | – |
| 59 | `conv3_block2_3_conv` | Conv2D | 20 × 20 × 512 | 1·1·128·512 + 512 | 66,048 | frozen | frozen | frozen |
| 60 | `conv3_block2_3_bn` | BatchNormalization | 20 × 20 × 512 | 4·512 | 2,048 | frozen | frozen | frozen |
| 61 | `conv3_block2_add` | Add | 20 × 20 × 512 | – | 0 | – | – | – |
| 62 | `conv3_block2_out` | Activation | 20 × 20 × 512 | – | 0 | – | – | – |
| 63 | `conv3_block3_1_conv` | Conv2D | 20 × 20 × 128 | 1·1·512·128 + 128 | 65,664 | frozen | frozen | frozen |
| 64 | `conv3_block3_1_bn` | BatchNormalization | 20 × 20 × 128 | 4·128 | 512 | frozen | frozen | frozen |
| 65 | `conv3_block3_1_relu` | Activation | 20 × 20 × 128 | – | 0 | – | – | – |
| 66 | `conv3_block3_2_conv` | Conv2D | 20 × 20 × 128 | 3·3·128·128 + 128 | 147,584 | frozen | frozen | frozen |
| 67 | `conv3_block3_2_bn` | BatchNormalization | 20 × 20 × 128 | 4·128 | 512 | frozen | frozen | frozen |
| 68 | `conv3_block3_2_relu` | Activation | 20 × 20 × 128 | – | 0 | – | – | – |
| 69 | `conv3_block3_3_conv` | Conv2D | 20 × 20 × 512 | 1·1·128·512 + 512 | 66,048 | frozen | frozen | frozen |
| 70 | `conv3_block3_3_bn` | BatchNormalization | 20 × 20 × 512 | 4·512 | 2,048 | frozen | frozen | frozen |
| 71 | `conv3_block3_add` | Add | 20 × 20 × 512 | – | 0 | – | – | – |
| 72 | `conv3_block3_out` | Activation | 20 × 20 × 512 | – | 0 | – | – | – |
| 73 | `conv3_block4_1_conv` | Conv2D | 20 × 20 × 128 | 1·1·512·128 + 128 | 65,664 | frozen | frozen | frozen |
| 74 | `conv3_block4_1_bn` | BatchNormalization | 20 × 20 × 128 | 4·128 | 512 | frozen | frozen | frozen |
| 75 | `conv3_block4_1_relu` | Activation | 20 × 20 × 128 | – | 0 | – | – | – |
| 76 | `conv3_block4_2_conv` | Conv2D | 20 × 20 × 128 | 3·3·128·128 + 128 | 147,584 | frozen | frozen | frozen |
| 77 | `conv3_block4_2_bn` | BatchNormalization | 20 × 20 × 128 | 4·128 | 512 | frozen | frozen | frozen |
| 78 | `conv3_block4_2_relu` | Activation | 20 × 20 × 128 | – | 0 | – | – | – |
| 79 | `conv3_block4_3_conv` | Conv2D | 20 × 20 × 512 | 1·1·128·512 + 512 | 66,048 | frozen | frozen | frozen |
| 80 | `conv3_block4_3_bn` | BatchNormalization | 20 × 20 × 512 | 4·512 | 2,048 | frozen | frozen | frozen |
| 81 | `conv3_block4_add` | Add | 20 × 20 × 512 | – | 0 | – | – | – |
| 82 | `conv3_block4_out` | Activation | 20 × 20 × 512 | – | 0 | – | – | – |
| 83 | `conv4_block1_1_conv` | Conv2D | 10 × 10 × 256 | 1·1·512·256 + 256 | 131,328 | frozen | frozen | trains |
| 84 | `conv4_block1_1_bn` | BatchNormalization | 10 × 10 × 256 | 4·256 | 1,024 | frozen | frozen | frozen |
| 85 | `conv4_block1_1_relu` | Activation | 10 × 10 × 256 | – | 0 | – | – | – |
| 86 | `conv4_block1_2_conv` | Conv2D | 10 × 10 × 256 | 3·3·256·256 + 256 | 590,080 | frozen | frozen | trains |
| 87 | `conv4_block1_2_bn` | BatchNormalization | 10 × 10 × 256 | 4·256 | 1,024 | frozen | frozen | frozen |
| 88 | `conv4_block1_2_relu` | Activation | 10 × 10 × 256 | – | 0 | – | – | – |
| 89 | `conv4_block1_0_conv` | Conv2D | 10 × 10 × 1024 | 1·1·512·1024 + 1024 | 525,312 | frozen | frozen | trains |
| 90 | `conv4_block1_3_conv` | Conv2D | 10 × 10 × 1024 | 1·1·256·1024 + 1024 | 263,168 | frozen | frozen | trains |
| 91 | `conv4_block1_0_bn` | BatchNormalization | 10 × 10 × 1024 | 4·1024 | 4,096 | frozen | frozen | frozen |
| 92 | `conv4_block1_3_bn` | BatchNormalization | 10 × 10 × 1024 | 4·1024 | 4,096 | frozen | frozen | frozen |
| 93 | `conv4_block1_add` | Add | 10 × 10 × 1024 | – | 0 | – | – | – |
| 94 | `conv4_block1_out` | Activation | 10 × 10 × 1024 | – | 0 | – | – | – |
| 95 | `conv4_block2_1_conv` | Conv2D | 10 × 10 × 256 | 1·1·1024·256 + 256 | 262,400 | frozen | frozen | trains |
| 96 | `conv4_block2_1_bn` | BatchNormalization | 10 × 10 × 256 | 4·256 | 1,024 | frozen | frozen | frozen |
| 97 | `conv4_block2_1_relu` | Activation | 10 × 10 × 256 | – | 0 | – | – | – |
| 98 | `conv4_block2_2_conv` | Conv2D | 10 × 10 × 256 | 3·3·256·256 + 256 | 590,080 | frozen | frozen | trains |
| 99 | `conv4_block2_2_bn` | BatchNormalization | 10 × 10 × 256 | 4·256 | 1,024 | frozen | frozen | frozen |
| 100 | `conv4_block2_2_relu` | Activation | 10 × 10 × 256 | – | 0 | – | – | – |
| 101 | `conv4_block2_3_conv` | Conv2D | 10 × 10 × 1024 | 1·1·256·1024 + 1024 | 263,168 | frozen | frozen | trains |
| 102 | `conv4_block2_3_bn` | BatchNormalization | 10 × 10 × 1024 | 4·1024 | 4,096 | frozen | frozen | frozen |
| 103 | `conv4_block2_add` | Add | 10 × 10 × 1024 | – | 0 | – | – | – |
| 104 | `conv4_block2_out` | Activation | 10 × 10 × 1024 | – | 0 | – | – | – |
| 105 | `conv4_block3_1_conv` | Conv2D | 10 × 10 × 256 | 1·1·1024·256 + 256 | 262,400 | frozen | frozen | trains |
| 106 | `conv4_block3_1_bn` | BatchNormalization | 10 × 10 × 256 | 4·256 | 1,024 | frozen | frozen | frozen |
| 107 | `conv4_block3_1_relu` | Activation | 10 × 10 × 256 | – | 0 | – | – | – |
| 108 | `conv4_block3_2_conv` | Conv2D | 10 × 10 × 256 | 3·3·256·256 + 256 | 590,080 | frozen | frozen | trains |
| 109 | `conv4_block3_2_bn` | BatchNormalization | 10 × 10 × 256 | 4·256 | 1,024 | frozen | frozen | frozen |
| 110 | `conv4_block3_2_relu` | Activation | 10 × 10 × 256 | – | 0 | – | – | – |
| 111 | `conv4_block3_3_conv` | Conv2D | 10 × 10 × 1024 | 1·1·256·1024 + 1024 | 263,168 | frozen | frozen | trains |
| 112 | `conv4_block3_3_bn` | BatchNormalization | 10 × 10 × 1024 | 4·1024 | 4,096 | frozen | frozen | frozen |
| 113 | `conv4_block3_add` | Add | 10 × 10 × 1024 | – | 0 | – | – | – |
| 114 | `conv4_block3_out` | Activation | 10 × 10 × 1024 | – | 0 | – | – | – |
| 115 | `conv4_block4_1_conv` | Conv2D | 10 × 10 × 256 | 1·1·1024·256 + 256 | 262,400 | frozen | frozen | trains |
| 116 | `conv4_block4_1_bn` | BatchNormalization | 10 × 10 × 256 | 4·256 | 1,024 | frozen | frozen | frozen |
| 117 | `conv4_block4_1_relu` | Activation | 10 × 10 × 256 | – | 0 | – | – | – |
| 118 | `conv4_block4_2_conv` | Conv2D | 10 × 10 × 256 | 3·3·256·256 + 256 | 590,080 | frozen | frozen | trains |
| 119 | `conv4_block4_2_bn` | BatchNormalization | 10 × 10 × 256 | 4·256 | 1,024 | frozen | frozen | frozen |
| 120 | `conv4_block4_2_relu` | Activation | 10 × 10 × 256 | – | 0 | – | – | – |
| 121 | `conv4_block4_3_conv` | Conv2D | 10 × 10 × 1024 | 1·1·256·1024 + 1024 | 263,168 | frozen | frozen | trains |
| 122 | `conv4_block4_3_bn` | BatchNormalization | 10 × 10 × 1024 | 4·1024 | 4,096 | frozen | frozen | frozen |
| 123 | `conv4_block4_add` | Add | 10 × 10 × 1024 | – | 0 | – | – | – |
| 124 | `conv4_block4_out` | Activation | 10 × 10 × 1024 | – | 0 | – | – | – |
| 125 | `conv4_block5_1_conv` | Conv2D | 10 × 10 × 256 | 1·1·1024·256 + 256 | 262,400 | frozen | frozen | trains |
| 126 | `conv4_block5_1_bn` | BatchNormalization | 10 × 10 × 256 | 4·256 | 1,024 | frozen | frozen | frozen |
| 127 | `conv4_block5_1_relu` | Activation | 10 × 10 × 256 | – | 0 | – | – | – |
| 128 | `conv4_block5_2_conv` | Conv2D | 10 × 10 × 256 | 3·3·256·256 + 256 | 590,080 | frozen | frozen | trains |
| 129 | `conv4_block5_2_bn` | BatchNormalization | 10 × 10 × 256 | 4·256 | 1,024 | frozen | frozen | frozen |
| 130 | `conv4_block5_2_relu` | Activation | 10 × 10 × 256 | – | 0 | – | – | – |
| 131 | `conv4_block5_3_conv` | Conv2D | 10 × 10 × 1024 | 1·1·256·1024 + 1024 | 263,168 | frozen | frozen | trains |
| 132 | `conv4_block5_3_bn` | BatchNormalization | 10 × 10 × 1024 | 4·1024 | 4,096 | frozen | frozen | frozen |
| 133 | `conv4_block5_add` | Add | 10 × 10 × 1024 | – | 0 | – | – | – |
| 134 | `conv4_block5_out` | Activation | 10 × 10 × 1024 | – | 0 | – | – | – |
| 135 | `conv4_block6_1_conv` | Conv2D | 10 × 10 × 256 | 1·1·1024·256 + 256 | 262,400 | frozen | frozen | trains |
| 136 | `conv4_block6_1_bn` | BatchNormalization | 10 × 10 × 256 | 4·256 | 1,024 | frozen | frozen | frozen |
| 137 | `conv4_block6_1_relu` | Activation | 10 × 10 × 256 | – | 0 | – | – | – |
| 138 | `conv4_block6_2_conv` | Conv2D | 10 × 10 × 256 | 3·3·256·256 + 256 | 590,080 | frozen | frozen | trains |
| 139 | `conv4_block6_2_bn` | BatchNormalization | 10 × 10 × 256 | 4·256 | 1,024 | frozen | frozen | frozen |
| 140 | `conv4_block6_2_relu` | Activation | 10 × 10 × 256 | – | 0 | – | – | – |
| 141 | `conv4_block6_3_conv` | Conv2D | 10 × 10 × 1024 | 1·1·256·1024 + 1024 | 263,168 | frozen | frozen | trains |
| 142 | `conv4_block6_3_bn` | BatchNormalization | 10 × 10 × 1024 | 4·1024 | 4,096 | frozen | frozen | frozen |
| 143 | `conv4_block6_add` | Add | 10 × 10 × 1024 | – | 0 | – | – | – |
| 144 | `conv4_block6_out` | Activation | 10 × 10 × 1024 | – | 0 | – | – | – |
| 145 | `conv5_block1_1_conv` | Conv2D | 5 × 5 × 512 | 1·1·1024·512 + 512 | 524,800 | frozen | trains | trains |
| 146 | `conv5_block1_1_bn` | BatchNormalization | 5 × 5 × 512 | 4·512 | 2,048 | frozen | frozen | frozen |
| 147 | `conv5_block1_1_relu` | Activation | 5 × 5 × 512 | – | 0 | – | – | – |
| 148 | `conv5_block1_2_conv` | Conv2D | 5 × 5 × 512 | 3·3·512·512 + 512 | 2,359,808 | frozen | trains | trains |
| 149 | `conv5_block1_2_bn` | BatchNormalization | 5 × 5 × 512 | 4·512 | 2,048 | frozen | frozen | frozen |
| 150 | `conv5_block1_2_relu` | Activation | 5 × 5 × 512 | – | 0 | – | – | – |
| 151 | `conv5_block1_0_conv` | Conv2D | 5 × 5 × 2048 | 1·1·1024·2048 + 2048 | 2,099,200 | frozen | trains | trains |
| 152 | `conv5_block1_3_conv` | Conv2D | 5 × 5 × 2048 | 1·1·512·2048 + 2048 | 1,050,624 | frozen | trains | trains |
| 153 | `conv5_block1_0_bn` | BatchNormalization | 5 × 5 × 2048 | 4·2048 | 8,192 | frozen | frozen | frozen |
| 154 | `conv5_block1_3_bn` | BatchNormalization | 5 × 5 × 2048 | 4·2048 | 8,192 | frozen | frozen | frozen |
| 155 | `conv5_block1_add` | Add | 5 × 5 × 2048 | – | 0 | – | – | – |
| 156 | `conv5_block1_out` | Activation | 5 × 5 × 2048 | – | 0 | – | – | – |
| 157 | `conv5_block2_1_conv` | Conv2D | 5 × 5 × 512 | 1·1·2048·512 + 512 | 1,049,088 | frozen | trains | trains |
| 158 | `conv5_block2_1_bn` | BatchNormalization | 5 × 5 × 512 | 4·512 | 2,048 | frozen | frozen | frozen |
| 159 | `conv5_block2_1_relu` | Activation | 5 × 5 × 512 | – | 0 | – | – | – |
| 160 | `conv5_block2_2_conv` | Conv2D | 5 × 5 × 512 | 3·3·512·512 + 512 | 2,359,808 | frozen | trains | trains |
| 161 | `conv5_block2_2_bn` | BatchNormalization | 5 × 5 × 512 | 4·512 | 2,048 | frozen | frozen | frozen |
| 162 | `conv5_block2_2_relu` | Activation | 5 × 5 × 512 | – | 0 | – | – | – |
| 163 | `conv5_block2_3_conv` | Conv2D | 5 × 5 × 2048 | 1·1·512·2048 + 2048 | 1,050,624 | frozen | trains | trains |
| 164 | `conv5_block2_3_bn` | BatchNormalization | 5 × 5 × 2048 | 4·2048 | 8,192 | frozen | frozen | frozen |
| 165 | `conv5_block2_add` | Add | 5 × 5 × 2048 | – | 0 | – | – | – |
| 166 | `conv5_block2_out` | Activation | 5 × 5 × 2048 | – | 0 | – | – | – |
| 167 | `conv5_block3_1_conv` | Conv2D | 5 × 5 × 512 | 1·1·2048·512 + 512 | 1,049,088 | frozen | trains | trains |
| 168 | `conv5_block3_1_bn` | BatchNormalization | 5 × 5 × 512 | 4·512 | 2,048 | frozen | frozen | frozen |
| 169 | `conv5_block3_1_relu` | Activation | 5 × 5 × 512 | – | 0 | – | – | – |
| 170 | `conv5_block3_2_conv` | Conv2D | 5 × 5 × 512 | 3·3·512·512 + 512 | 2,359,808 | frozen | trains | trains |
| 171 | `conv5_block3_2_bn` | BatchNormalization | 5 × 5 × 512 | 4·512 | 2,048 | frozen | frozen | frozen |
| 172 | `conv5_block3_2_relu` | Activation | 5 × 5 × 512 | – | 0 | – | – | – |
| 173 | `conv5_block3_3_conv` | Conv2D | 5 × 5 × 2048 | 1·1·512·2048 + 2048 | 1,050,624 | frozen | trains | trains |
| 174 | `conv5_block3_3_bn` | BatchNormalization | 5 × 5 × 2048 | 4·2048 | 8,192 | frozen | frozen | frozen |
| 175 | `conv5_block3_add` | Add | 5 × 5 × 2048 | – | 0 | – | – | – |
| 176 | `conv5_block3_out` | Activation | 5 × 5 × 2048 | – | 0 | – | – | – |
| 177 | `gap` | GlobalAveragePooling2D | 2048 | – | 0 | – | – | – |
| 178 | `dropout` | Dropout | 2048 | – | 0 | – | – | – |
| 179 | `classifier` | Dense | 38 | 2048·38 + 38 | 77,862 | trains | trains | trains |
