# Error analysis of the final model (#28)

Consistent error = all 3 seeds predict the same wrong class. Per-seed counts are mean ± std over the seeds. Source: `experiments/figures/final/errors/`.

| set | error type | consistent errors | per seed |
|---|---|---|---|
| PlantVillage test | predicted a class the set does not have | 0 | 0.0 ± 0.0 |
| PlantVillage test | wrong crop | 7 | 48.3 ± 3.1 |
| PlantVillage test | right crop, healthy vs diseased | 1 | 10.0 ± 9.5 |
| PlantVillage test | right crop, look-alike disease | 19 | 85.0 ± 9.5 |
| PlantVillage test | **all** | 27 | 143.3 ± 21.4 |
| PlantDoc leaf crops | predicted a class the set does not have | 844 | 2300.7 ± 801.2 |
| PlantDoc leaf crops | wrong crop | 587 | 2806.7 ± 427.0 |
| PlantDoc leaf crops | right crop, healthy vs diseased | 79 | 238.7 ± 72.9 |
| PlantDoc leaf crops | right crop, look-alike disease | 246 | 811.0 ± 224.1 |
| PlantDoc leaf crops | **all** | 1756 | 6157.0 ± 185.0 |
| PlantDoc full photos | predicted a class the set does not have | 234 | 664.0 ± 101.1 |
| PlantDoc full photos | wrong crop | 224 | 878.7 ± 89.7 |
| PlantDoc full photos | right crop, healthy vs diseased | 12 | 42.7 ± 6.5 |
| PlantDoc full photos | right crop, look-alike disease | 92 | 303.3 ± 57.8 |
| PlantDoc full photos | **all** | 562 | 1888.7 ± 25.7 |

Most confident errors, PlantVillage test (`worst_test.png`):

| # | file | true | predicted | conf. | type |
|---|---|---|---|---|---|
| 1 | `raw/color/Soybean___healthy/9dbb28e0-788c-4c3c-9f91-ac950b965a5a___RS_HL 5041.JPG` | Soybean: healthy | Cherry (including sour): healthy | 100% | wrong crop |
| 2 | `raw/color/Raspberry___healthy/caa9c1d8-620e-46fa-a8c8-038ee145dd20___Mary_HL 6230.JPG` | Raspberry: healthy | Cherry (including sour): healthy | 98% | wrong crop |
| 3 | `raw/color/Tomato___Tomato_Yellow_Leaf_Curl_Virus/5c36927d-8195-4c2b-aa97-22da5e2e7647___UF.GRC_YLCV_Lab 08508.JPG` | Tomato: Tomato Yellow Leaf Curl Virus | Tomato: Bacterial spot | 97% | right crop, look-alike disease |
| 4 | `raw/color/Tomato___Tomato_Yellow_Leaf_Curl_Virus/cc181059-c0b6-49f7-a670-e237c8074e4f___UF.GRC_YLCV_Lab 08584.JPG` | Tomato: Tomato Yellow Leaf Curl Virus | Tomato: Bacterial spot | 97% | right crop, look-alike disease |
| 5 | `raw/color/Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot/629273b6-9eaa-4084-b72b-ac856a9ef899___RS_GLSp 4636.JPG` | Corn (maize): Cercospora leaf spot Gray leaf spot | Corn (maize): Northern Leaf Blight | 97% | right crop, look-alike disease |
| 6 | `raw/color/Tomato___Tomato_Yellow_Leaf_Curl_Virus/8f673fbe-f75c-44b3-aa36-2bdfe5992350___UF.GRC_YLCV_Lab 08573.JPG` | Tomato: Tomato Yellow Leaf Curl Virus | Tomato: Bacterial spot | 96% | right crop, look-alike disease |
| 7 | `raw/color/Corn_(maize)___Northern_Leaf_Blight/15803dee-8071-49f1-81b6-fd3dedbc1c58___RS_NLB 4020 copy.jpg` | Corn (maize): Northern Leaf Blight | Corn (maize): Cercospora leaf spot Gray leaf spot | 94% | right crop, look-alike disease |
| 8 | `raw/color/Tomato___Tomato_Yellow_Leaf_Curl_Virus/f19b732b-44ec-49c7-9cac-2278a8f5fce3___UF.GRC_YLCV_Lab 08569.JPG` | Tomato: Tomato Yellow Leaf Curl Virus | Tomato: Bacterial spot | 94% | right crop, look-alike disease |
| 9 | `raw/color/Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot/d007f0d4-30a4-4d9c-b193-09cef70b547b___RS_GLSp 4617 copy.jpg` | Corn (maize): Cercospora leaf spot Gray leaf spot | Corn (maize): Northern Leaf Blight | 94% | right crop, look-alike disease |
| 10 | `raw/color/Soybean___healthy/88252fa1-d7cf-444b-964f-89af068a35ef___RS_HL 5042.JPG` | Soybean: healthy | Cherry (including sour): healthy | 92% | wrong crop |
| 11 | `raw/color/Grape___Esca_(Black_Measles)/4bb7b4c2-5ce8-484c-9983-4a4f296a85f9___FAM_B.Msls 4100.JPG` | Grape: Esca (Black Measles) | Grape: Black rot | 92% | right crop, look-alike disease |
| 12 | `raw/color/Tomato___Tomato_Yellow_Leaf_Curl_Virus/26308383-47d1-4bff-b79a-adebe7aeddc3___UF.GRC_YLCV_Lab 08535.JPG` | Tomato: Tomato Yellow Leaf Curl Virus | Tomato: Bacterial spot | 91% | right crop, look-alike disease |
| 13 | `raw/color/Tomato___Late_blight/89996998-a74f-46f5-8e5f-790a66dbd652___GHLB2 Leaf 8826.JPG` | Tomato: Late blight | Tomato: Septoria leaf spot | 90% | right crop, look-alike disease |
| 14 | `raw/color/Tomato___Tomato_Yellow_Leaf_Curl_Virus/71c057a9-9b84-4424-96a4-3c307eb1dad6___YLCV_NREC 2534.JPG` | Tomato: Tomato Yellow Leaf Curl Virus | Tomato: Spider mites Two-spotted spider mite | 89% | right crop, look-alike disease |
| 15 | `raw/color/Tomato___Bacterial_spot/927b90a6-6318-47b0-93fd-a1c33d2d36c5___GCREC_Bact.Sp 3641.JPG` | Tomato: Bacterial spot | Tomato: Target Spot | 87% | right crop, look-alike disease |
| 16 | `raw/color/Corn_(maize)___Northern_Leaf_Blight/78d28bb5-2b07-42eb-aff8-d205eaf38fc9___RS_NLB 3967.JPG` | Corn (maize): Northern Leaf Blight | Corn (maize): Cercospora leaf spot Gray leaf spot | 85% | right crop, look-alike disease |
| 17 | `raw/color/Soybean___healthy/efb7c5d3-9c9b-4628-a88f-08b0925c706e___RS_HL 5040.JPG` | Soybean: healthy | Cherry (including sour): healthy | 84% | wrong crop |
| 18 | `raw/color/Tomato___Early_blight/4fd3f0e7-cdd9-4151-8734-5f0ad1f52614___RS_Erly.B 9564.JPG` | Tomato: Early blight | Tomato: Late blight | 82% | right crop, look-alike disease |
| 19 | `raw/color/Peach___Bacterial_spot/7b23b182-b353-457d-94db-c4ddd6fdcdd8___Rut._Bact.S 0975.JPG` | Peach: Bacterial spot | Peach: healthy | 81% | right crop, healthy vs diseased |
| 20 | `raw/color/Tomato___Tomato_Yellow_Leaf_Curl_Virus/9ceb850c-df3c-42aa-86d1-9614d372becf___UF.GRC_YLCV_Lab 08487.JPG` | Tomato: Tomato Yellow Leaf Curl Virus | Tomato: Bacterial spot | 80% | right crop, look-alike disease |

Most confident errors, PlantDoc leaf crops (`worst_plantdoc_crops.png`):

| # | file | true | predicted | conf. | type |
|---|---|---|---|---|---|
| 1 | `train/Apple leaf/apples_silver-leaf_04_zoom.jpg` | Apple: healthy | Corn (maize): healthy | 100% | predicted a class the set does not have |
| 2 | `train/Bell_pepper leaf/dscf1776.jpg` | Pepper bell: healthy | Corn (maize): healthy | 100% | predicted a class the set does not have |
| 3 | `train/Blueberry leaf/2198823523_4b8fdb3f03_b_d.jpg` | Blueberry: healthy | Strawberry: Leaf scorch | 100% | predicted a class the set does not have |
| 4 | `train/Blueberry leaf/7-blueberry-leaves.jpg` | Blueberry: healthy | Strawberry: Leaf scorch | 100% | predicted a class the set does not have |
| 5 | `train/Blueberry leaf/leaf_arangement.jpg` | Blueberry: healthy | Corn (maize): healthy | 100% | predicted a class the set does not have |
| 6 | `train/Potato leaf early blight/potato_alternaria_03_zoom.jpg` | Potato: Early blight | Strawberry: Leaf scorch | 100% | predicted a class the set does not have |
| 7 | `train/Potato leaf early blight/potato_alternaria_03_zoom.jpg` | Potato: Early blight | Strawberry: Leaf scorch | 100% | predicted a class the set does not have |
| 8 | `train/Soyabean leaf/asoybeanleafcloseup.JPG.jpg` | Soybean: healthy | Corn (maize): healthy | 100% | predicted a class the set does not have |
| 9 | `train/Strawberry leaf/344d1150577229-strange-strawberry-leaves-unhealthy-maxim.jpg` | Strawberry: healthy | Corn (maize): healthy | 100% | predicted a class the set does not have |
| 10 | `train/Strawberry leaf/344d1150577229-strange-strawberry-leaves-unhealthy-maxim.jpg` | Strawberry: healthy | Corn (maize): healthy | 100% | predicted a class the set does not have |
| 11 | `train/Tomato leaf bacterial spot/pddl-highlights-fig-1-bact-spot.jpg` | Tomato: Bacterial spot | Pepper bell: Bacterial spot | 100% | wrong crop |
| 12 | `train/Tomato leaf bacterial spot/pddl-highlights-fig-1-bact-spot.jpg` | Tomato: Bacterial spot | Pepper bell: Bacterial spot | 100% | wrong crop |
| 13 | `train/Tomato leaf mosaic virus/TMV-3.jpg` | Tomato: Tomato mosaic virus | Corn (maize): healthy | 100% | predicted a class the set does not have |
| 14 | `train/Tomato leaf mosaic virus/TMV-3.jpg` | Tomato: Tomato mosaic virus | Corn (maize): healthy | 100% | predicted a class the set does not have |
| 15 | `train/Tomato leaf mosaic virus/TMV-3.jpg` | Tomato: Tomato mosaic virus | Corn (maize): healthy | 100% | predicted a class the set does not have |
| 16 | `train/Tomato leaf mosaic virus/image022.jpg` | Tomato: Tomato mosaic virus | Corn (maize): healthy | 100% | predicted a class the set does not have |
| 17 | `train/Tomato leaf mosaic virus/image024.jpg` | Tomato: Tomato mosaic virus | Corn (maize): healthy | 100% | predicted a class the set does not have |
| 18 | `train/Tomato leaf mosaic virus/image024.jpg` | Tomato: Tomato mosaic virus | Corn (maize): healthy | 100% | predicted a class the set does not have |
| 19 | `train/Tomato leaf mosaic virus/thumb-500.jpg` | Tomato: Tomato mosaic virus | Corn (maize): healthy | 100% | predicted a class the set does not have |
| 20 | `train/Tomato leaf mosaic virus/thumb-500.jpg` | Tomato: Tomato mosaic virus | Corn (maize): healthy | 100% | predicted a class the set does not have |

Most confident errors, PlantDoc full photos (`worst_plantdoc_full.png`):

| # | file | true | predicted | conf. | type |
|---|---|---|---|---|---|
| 1 | `train/Blueberry leaf/20171005_Lowbush_blueberry_leaves.jpg` | Blueberry: healthy | Strawberry: Leaf scorch | 100% | predicted a class the set does not have |
| 2 | `train/Blueberry leaf/2198823523_4b8fdb3f03_b_d.jpg` | Blueberry: healthy | Strawberry: Leaf scorch | 100% | predicted a class the set does not have |
| 3 | `train/Blueberry leaf/7-blueberry-leaves.jpg` | Blueberry: healthy | Strawberry: Leaf scorch | 100% | predicted a class the set does not have |
| 4 | `train/Blueberry leaf/vaccinium-angustifolium-634789-1.jpg` | Blueberry: healthy | Strawberry: Leaf scorch | 100% | predicted a class the set does not have |
| 5 | `train/Potato leaf early blight/potato_alternaria_03_zoom.jpg` | Potato: Early blight | Strawberry: Leaf scorch | 100% | predicted a class the set does not have |
| 6 | `train/Raspberry leaf/red-raspberry.jpg` | Raspberry: healthy | Strawberry: Leaf scorch | 100% | predicted a class the set does not have |
| 7 | `train/Raspberry leaf/ripe-raspberry-leaf-white-background-30978897.jpg` | Raspberry: healthy | Strawberry: Leaf scorch | 100% | predicted a class the set does not have |
| 8 | `train/Peach leaf/depositphotos_4009139-stock-photo-ripe-peach-with-leaves.jpg` | Peach: healthy | Strawberry: Leaf scorch | 100% | predicted a class the set does not have |
| 9 | `test/Apple rust leaf/9343310-small.jpg` | Apple: Cedar apple rust | Pepper bell: Bacterial spot | 100% | wrong crop |
| 10 | `train/Tomato leaf bacterial spot/bacterial-canker4x640-1nz1vm7.jpg` | Tomato: Bacterial spot | Pepper bell: Bacterial spot | 100% | wrong crop |
| 11 | `train/Cherry leaf/tree-branch-blossom-plant-fruit-berry-leaf-flower-ripe-food-red-produce-botany-flora-leaves-shrub-fruits-bing-cherry-cherries-flowering-plant-rose-family-fruity-cherry-harvest-sweet-cherry-land-plant-913933.jpg` | Cherry (including sour): healthy | Pepper bell: Bacterial spot | 100% | wrong crop |
| 12 | `train/Strawberry leaf/4719232-strawberry-with-green-leaves-and-flower-isolated-on-white-background.jpg` | Strawberry: healthy | Strawberry: Leaf scorch | 100% | predicted a class the set does not have |
| 13 | `train/Blueberry leaf/Blueberries+autumn+leaves7.jpg` | Blueberry: healthy | Strawberry: Leaf scorch | 100% | predicted a class the set does not have |
| 14 | `train/Peach leaf/peaches-growing-in-tree.jpg` | Peach: healthy | Pepper bell: Bacterial spot | 100% | wrong crop |
| 15 | `train/Strawberry leaf/strawberry-leaves-15674632.jpg` | Strawberry: healthy | Strawberry: Leaf scorch | 100% | predicted a class the set does not have |
| 16 | `test/Strawberry leaf/strawberry-leaves-isolated-white-34722259.jpg` | Strawberry: healthy | Strawberry: Leaf scorch | 100% | predicted a class the set does not have |
| 17 | `train/grape leaf black rot/6-14-11%20ANNEMIEK%20blkRotSp.jpg` | Grape: Black rot | Grape: Esca (Black Measles) | 100% | predicted a class the set does not have |
| 18 | `train/Tomato Septoria leaf spot/3893.jpg` | Tomato: Septoria leaf spot | Pepper bell: Bacterial spot | 100% | wrong crop |
| 19 | `test/Cherry leaf/red-cherry-tree-leaf-isolated-crisp-white-background-35742030.jpg` | Cherry (including sour): healthy | Strawberry: Leaf scorch | 100% | predicted a class the set does not have |
| 20 | `train/Tomato leaf/tomato-vine-ripe-leaves-isolated-against-white-34863029.jpg` | Tomato: healthy | Strawberry: Leaf scorch | 100% | predicted a class the set does not have |
