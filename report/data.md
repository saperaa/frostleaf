# Data (report section)

Owner: Mohamed Mostafa (Data Engineer). Built from the committed files
`data/splits/*.csv`, `data/plantdoc_class_map.csv`, `data/plantdoc_exclude.csv`
and `data/plantdoc_counts.csv`; no number below is typed by hand. More detail
(download notes, leakage findings, per-class PlantVillage counts, exclusion
rules) is in `data/README.md`.

## PlantVillage (train, validation, test)

Hugging Face `mohanty/PlantVillage`, colour variant (revision `a12d9d3`,
CC BY-SA 3.0): 54,305 lab photos of single leaves on a plain background, 38
classes (14 crops, healthy and diseased). Several photos show the same leaf, so
the split is made **by leaf**: test is the official test split, never changed;
validation is carved out of the official train split with
`StratifiedGroupKFold` grouped by `leaf_id`. Train images that share a leaf or
an identical file with test, and duplicate copies inside train, are dropped
(304 images).

| Split | Images | Leaves |
|---|---:|---:|
| Train | 34,633 | 12,717 |
| Validation | 8,659 | 3,180 |
| Test (official, used once) | 10,709 | 4,118 |

`check_no_leakage` confirms no leaf and no file hash is shared between any two
splits. Classes are imbalanced (`Orange___Haunglongbing_(Citrus_greening)`
3,621 train images vs `Potato___healthy` 96, 37.7x), so training uses balanced
class weights computed from the train split only.

## PlantDoc (field test set)

PlantDoc (Singh et al. 2019, CC BY 4.0, commit `5467f60`) has 2,578 photos
taken in the field or found on the web: real backgrounds, lighting, several
leaves per photo. We **never train on it**. Because we only evaluate on it,
its train and test folders are both used.

How it is loaded: `src.data.load_plantdoc_shared_classes(class_names)` returns
a `tf.data.Dataset` of (image, label), where the label is the **PlantVillage
class index** the models predict. It

1. maps each PlantDoc class to a PlantVillage class with
   `data/plantdoc_class_map.csv` (28 PlantDoc classes, all with a PlantVillage
   match; 25 high and 3 medium confidence);
2. drops the 392 files in `data/plantdoc_exclude.csv` (watermarks, collages,
   product shots, text, slides, drawings, the same file under two classes, and one train/test duplicate);
3. drops 2 truncated JPEGs that cannot be decoded;
4. scores either whole photos (`mode="full"`) or each annotated leaf cut out
   with the PlantDoc object-detection boxes (`mode="crops"`, the main field
   set; see `report/plantdoc_image_survey.md` for why).

`src.data.count_plantdoc_images` counts every step per class, and
`python -m src.data plantdoc-counts` writes them to `data/plantdoc_counts.csv`.
`tests/test_data.py` checks that the committed counts add up (2,578 − 392 =
**2,186 photos kept**, 2,184 decodable) and that a downloaded copy gives exactly
these per-class counts.

| PlantDoc class | PlantVillage class (index) | Match | In folders | Excluded | Unreadable | Usable photos (train + test) | Leaf crops (from photos) |
|---|---|---|---:|---:|---:|---:|---:|
| Apple Scab Leaf | `Apple___Apple_scab` (0) | high | 93 | 13 | 0 | 80 (71 + 9) | 142 (80) |
| Apple leaf | `Apple___healthy` (3) | high | 91 | 47 | 0 | 44 (35 + 9) | 160 (44) |
| Apple rust leaf | `Apple___Cedar_apple_rust` (2) | high | 89 | 8 | 0 | 81 (71 + 10) | 168 (81) |
| Bell_pepper leaf | `Pepper,_bell___healthy` (19) | high | 61 | 1 | 0 | 60 (52 + 8) | 320 (60) |
| Bell_pepper leaf spot | `Pepper,_bell___Bacterial_spot` (18) | medium | 71 | 6 | 0 | 65 (58 + 7) | 249 (65) |
| Blueberry leaf | `Blueberry___healthy` (4) | high | 117 | 20 | 0 | 97 (89 + 8) | 771 (97) |
| Cherry leaf | `Cherry_(including_sour)___healthy` (6) | high | 57 | 1 | 0 | 56 (46 + 10) | 236 (56) |
| Corn Gray leaf spot | `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` (7) | high | 68 | 10 | 0 | 58 (55 + 3) | 66 (57) |
| Corn leaf blight | `Corn_(maize)___Northern_Leaf_Blight` (9) | medium | 192 | 26 | 0 | 166 (156 + 10) | 296 (166) |
| Corn rust leaf | `Corn_(maize)___Common_rust_` (8) | high | 116 | 8 | 1 | 107 (97 + 10) | 114 (105) |
| Peach leaf | `Peach___healthy` (17) | high | 112 | 62 | 0 | 50 (47 + 3) | 308 (50) |
| Potato leaf early blight | `Potato___Early_blight` (20) | high | 117 | 33 | 0 | 84 (81 + 3) | 256 (84) |
| Potato leaf late blight | `Potato___Late_blight` (21) | high | 105 | 20 | 1 | 84 (79 + 5) | 187 (84) |
| Raspberry leaf | `Raspberry___healthy` (23) | high | 119 | 20 | 0 | 99 (95 + 4) | 450 (99) |
| Soyabean leaf | `Soybean___healthy` (24) | high | 65 | 14 | 0 | 51 (46 + 5) | 206 (51) |
| Squash Powdery mildew leaf | `Squash___Powdery_mildew` (25) | high | 130 | 6 | 0 | 124 (120 + 4) | 247 (124) |
| Strawberry leaf | `Strawberry___healthy` (27) | high | 96 | 10 | 0 | 86 (78 + 8) | 429 (86) |
| Tomato Early blight leaf | `Tomato___Early_blight` (29) | high | 88 | 10 | 0 | 78 (70 + 8) | 188 (78) |
| Tomato Septoria leaf spot | `Tomato___Septoria_leaf_spot` (32) | high | 151 | 16 | 0 | 135 (126 + 9) | 396 (133) |
| Tomato leaf | `Tomato___healthy` (37) | high | 63 | 5 | 0 | 58 (50 + 8) | 350 (58) |
| Tomato leaf bacterial spot | `Tomato___Bacterial_spot` (28) | high | 110 | 14 | 0 | 96 (89 + 7) | 209 (95) |
| Tomato leaf late blight | `Tomato___Late_blight` (30) | high | 111 | 8 | 0 | 103 (93 + 10) | 202 (102) |
| Tomato leaf mosaic virus | `Tomato___Tomato_mosaic_virus` (36) | high | 54 | 4 | 0 | 50 (41 + 9) | 242 (50) |
| Tomato leaf yellow virus | `Tomato___Tomato_Yellow_Leaf_Curl_Virus` (35) | medium | 76 | 10 | 0 | 66 (62 + 4) | 593 (66) |
| Tomato mold leaf | `Tomato___Leaf_Mold` (31) | high | 91 | 6 | 0 | 85 (80 + 5) | 257 (84) |
| Tomato two spotted spider mites leaf | `Tomato___Spider_mites Two-spotted_spider_mite` (33) | high | 2 | 2 | 0 | 0 (0 + 0) | 0 (0) |
| grape leaf | `Grape___healthy` (14) | high | 69 | 3 | 0 | 66 (54 + 12) | 210 (66) |
| grape leaf black rot | `Grape___Black_rot` (11) | high | 64 | 9 | 0 | 55 (48 + 7) | 119 (55) |
| **Total (27 classes with photos)** | | | **2,578** | **392** | **2** | **2,184** (1,989 + 195) | **7,371** (2,176) |

Index = position in the model output (38 PlantVillage classes, alphabetical).
Medium-confidence matches: PlantDoc says only "leaf spot" (pepper) and "leaf
blight" (corn), and "yellow virus" is assumed to be Yellow Leaf Curl Virus.
Crops: one example per annotated leaf, boxes smaller than 5% of the photo on a
side dropped, and photos with no box or a box drawn on a rotated copy skipped,
so 2,176 of the 2,184 photos give at least one crop.

What this means for the results:

- **27 of the 38 PlantVillage classes** can be scored on PlantDoc.
  `Tomato two spotted spider mites leaf` has 0 photos left (its 2 photos are
  both excluded), and the other 10 PlantVillage classes have no PlantDoc
  counterpart. The fair lab-to-field gap therefore compares PlantDoc with the
  PlantVillage test set restricted to the same classes (#28).
- PlantDoc is small and uneven: 44 (Apple leaf) to 166 (Corn leaf blight) usable photos per class. Crops are
  more numerous, but crops from one photo are not independent (Blueberry: 771
  crops from 97 photos), so full-photo results are reported as well.
- The counts are for the complete copy (Colab/Linux). On Windows, `download.py`
  cannot store 6 files whose names differ only by letter case, which gives
  2,179 usable photos instead of 2,184; the final numbers are produced on
  Colab.
