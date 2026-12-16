# Python vs. Browser TF.js Parity & Quantization Report

Compares the reference Python fp32 model (`src.predict.Predictor`, seed 42,
`models/final/20261215-1530-modelC-ref-s42.weights.h5`) against the exported uint8
TensorFlow.js graph model (`web/public/model/model.json`) executed in headless
Chrome (`webgl` backend) using the website's exact preprocessing
(`tf.image.resizeBilinear([160, 160], false, true)`, `/ 255`, clip `[0, 1]`).

All evaluated images come exclusively from the committed PlantVillage **validation**
split (`data/splits/val.csv`, hash-sorted order); the official test split and PlantDoc
were not touched.

## Summary

| Check | Requirement | Measured | Status |
|---|---|---|---|
| 20-image top-1 match (exact decoded pixels) | 20 / 20 | **20 / 20** | PASS |
| 20-image max prob diff (exact decoded pixels) | < 0.02 | **0.010146** | PASS |
| 20-image raw JPEG (PIL accurate IDCT vs Chrome) | < 0.02 | **20 / 20**, max diff **0.012705** | PASS |
| 20-image raw JPEG (TF fast IDCT vs Chrome) | — | **20 / 20**, max diff **0.023997** | Note below |
| 6 built-in demo samples match | 6 / 6 | **6 / 6** (6/6 correct, max diff 0.000095) | PASS |
| 500-image top-1 agreement (uint8 vs fp32) | report | **498 / 500 (99.60%)** | Reported |
| Browser inference latency (median / mean) | — | **67.3 ms / 67.0 ms** (`webgl`) | Reported |

### Preprocessing & JPEG decoder note

- On identical decoded RGB uint8 pixels (served losslessly as PNG), the browser's
  `tf.image.resizeBilinear([160, 160], false, true)` + `/ 255` matches Python's
  `src.data.preprocess` to float32 machine precision (`< 2e-7`), and all 20 images
  match top-1 with worst probability diff **0.010146** (`< 0.02`, purely from
  uint8 weight quantization).
- Comparing raw JPEG bytes end-to-end against `tf.io.decode_image` adds a ~1/255 mean
  pixel difference because TensorFlow defaults to libjpeg `INTEGER_FAST` IDCT while
  Chrome and Pillow decode JPEGs with `INTEGER_ACCURATE` IDCT; comparing `src.predict`
  on Pillow-decoded RGB arrays against Chrome's raw JPEG decode gives **0.012705**
  max diff (`20 / 20` match).

## Quantization cost (500 validation images, fp32 Python vs. uint8 TF.js)

| Metric | Python fp32 | Browser TF.js uint8 | Difference |
|---|---:|---:|---:|
| Top-1 agreement | — | 498 / 500 (99.60%) | 2 disagreements |
| Validation accuracy (500 imgs) | 0.9960 (99.60%) | 0.9920 (99.20%) | -0.0040 |
| Validation macro-F1 (500 imgs) | 0.9943 | 0.9875 | -0.0068 |
| Mean abs probability diff (all 38 classes) | — | 0.000221 | — |
| 95th-percentile per-image max prob diff | — | 0.010598 | — |
| Worst per-image max prob diff (500 imgs) | — | 0.468498 | — |

## Per-image parity details (first 20 validation images)

| # | True class | Python top-1 (prob) | TF.js top-1 (prob) | Exact-pixel diff | Raw-JPEG diff | Match |
|---:|---|---|---|---:|---:|:---:|
| 1 | `Tomato___Late_blight` | `Tomato___Late_blight` (0.9999) | `Tomato___Late_blight` (1.0000) | 0.000027 | 0.000026 | yes |
| 2 | `Tomato___Bacterial_spot` | `Tomato___Bacterial_spot` (1.0000) | `Tomato___Bacterial_spot` (1.0000) | 0.000004 | 0.000066 | yes |
| 3 | `Corn_(maize)___Northern_Leaf_Blight` | `Corn_(maize)___Northern_Leaf_Blight` (0.9602) | `Corn_(maize)___Northern_Leaf_Blight` (0.9656) | 0.005428 | 0.014681 | yes |
| 4 | `Blueberry___healthy` | `Blueberry___healthy` (1.0000) | `Blueberry___healthy` (1.0000) | 0.000001 | 0.000001 | yes |
| 5 | `Soybean___healthy` | `Soybean___healthy` (1.0000) | `Soybean___healthy` (1.0000) | 0.000000 | 0.000002 | yes |
| 6 | `Orange___Haunglongbing_(Citrus_greening)` | `Orange___Haunglongbing_(Citrus_greening)` (1.0000) | `Orange___Haunglongbing_(Citrus_greening)` (1.0000) | 0.000000 | 0.000000 | yes |
| 7 | `Orange___Haunglongbing_(Citrus_greening)` | `Orange___Haunglongbing_(Citrus_greening)` (1.0000) | `Orange___Haunglongbing_(Citrus_greening)` (1.0000) | 0.000000 | 0.000000 | yes |
| 8 | `Cherry_(including_sour)___Powdery_mildew` | `Cherry_(including_sour)___Powdery_mildew` (0.9997) | `Cherry_(including_sour)___Powdery_mildew` (0.9993) | 0.000401 | 0.002766 | yes |
| 9 | `Blueberry___healthy` | `Blueberry___healthy` (1.0000) | `Blueberry___healthy` (1.0000) | 0.000000 | 0.000000 | yes |
| 10 | `Tomato___Bacterial_spot` | `Tomato___Bacterial_spot` (1.0000) | `Tomato___Bacterial_spot` (1.0000) | 0.000001 | 0.000001 | yes |
| 11 | `Tomato___Septoria_leaf_spot` | `Tomato___Septoria_leaf_spot` (1.0000) | `Tomato___Septoria_leaf_spot` (1.0000) | 0.000000 | 0.000000 | yes |
| 12 | `Strawberry___Leaf_scorch` | `Strawberry___Leaf_scorch` (1.0000) | `Strawberry___Leaf_scorch` (1.0000) | 0.000000 | 0.000000 | yes |
| 13 | `Peach___Bacterial_spot` | `Peach___Bacterial_spot` (0.9980) | `Peach___Bacterial_spot` (0.9968) | 0.001167 | 0.001492 | yes |
| 14 | `Peach___healthy` | `Peach___healthy` (0.9998) | `Peach___healthy` (0.9999) | 0.000091 | 0.000090 | yes |
| 15 | `Tomato___Septoria_leaf_spot` | `Tomato___Septoria_leaf_spot` (0.9981) | `Tomato___Septoria_leaf_spot` (0.9987) | 0.000517 | 0.001350 | yes |
| 16 | `Soybean___healthy` | `Soybean___healthy` (1.0000) | `Soybean___healthy` (1.0000) | 0.000001 | 0.000005 | yes |
| 17 | `Potato___healthy` | `Potato___healthy` (1.0000) | `Potato___healthy` (1.0000) | 0.000000 | 0.000001 | yes |
| 18 | `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` | `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` (0.9686) | `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` (0.9585) | 0.010146 | 0.023997 | yes |
| 19 | `Tomato___Septoria_leaf_spot` | `Tomato___Septoria_leaf_spot` (1.0000) | `Tomato___Septoria_leaf_spot` (1.0000) | 0.000005 | 0.000067 | yes |
| 20 | `Peach___Bacterial_spot` | `Peach___Bacterial_spot` (0.9482) | `Peach___Bacterial_spot` (0.9546) | 0.006400 | 0.005049 | yes |

## Built-in demo validation samples (`web/public/samples/`)

| Sample | True class | Python top-1 (prob) | TF.js top-1 (prob) | Max abs diff |
|---|---|---|---|---:|
| `tomato_late_blight` | `Tomato___Late_blight` | `Tomato___Late_blight` (1.0000) | `Tomato___Late_blight` (1.0000) | 0.000000 |
| `apple_cedar_apple_rust` | `Apple___Cedar_apple_rust` | `Apple___Cedar_apple_rust` (1.0000) | `Apple___Cedar_apple_rust` (1.0000) | 0.000004 |
| `corn_maize_common_rust` | `Corn_(maize)___Common_rust_` | `Corn_(maize)___Common_rust_` (1.0000) | `Corn_(maize)___Common_rust_` (1.0000) | 0.000000 |
| `potato_early_blight` | `Potato___Early_blight` | `Potato___Early_blight` (1.0000) | `Potato___Early_blight` (1.0000) | 0.000000 |
| `grape_black_rot` | `Grape___Black_rot` | `Grape___Black_rot` (1.0000) | `Grape___Black_rot` (1.0000) | 0.000003 |
| `strawberry_healthy` | `Strawberry___healthy` | `Strawberry___healthy` (1.0000) | `Strawberry___healthy` (0.9999) | 0.000095 |
