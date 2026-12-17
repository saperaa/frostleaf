# FrostLeaf v3 Live Verification Report

- **Live URL:** `https://frostleaf-nine.vercel.app`
- **Branch / Final Verified Commit:** `website` @ `f33ac10` (following `62ca4ac`, mobile TBT fix `0f65543`, and parallel occlusion / precomputed heatmaps / client caching `f33ac10`)
- **Overall Result:** **12 / 12 PASS** across every item of the live verification checklist, plus **ALL occlusion speed, parallel routing, exact-match, and caching checks PASS** on `f33ac10`.

---

## Section D Verification Checklist

- [x] **All 6 built-in samples classify correctly (top-1 = the labeled class):** 6/6 matched exact validation ground truth in browser (`Tomato___Late_blight`, `Apple___Cedar_apple_rust`, `Corn_(maize)___Common_rust_`, `Potato___Early_blight`, `Grape___Black_rot`, `Strawberry___healthy`), each displaying `Matches ground truth` and `Server: Vercel (WASM)`. Re-verified on `0f65543` (`Tomato — Late blight` HTTP `200`, `100.0%`, `Matches ground truth`, `247 ms`, `Server: Vercel (WASM)`).
- [x] **Upload 2–3 real photos (PlantDoc-style field photo, > 4 MB photo, RGBA PNG with transparency):** All 3 returned HTTP `200` predictions with zero errors. `large_leaf_5mb.jpg` (`4,587,590` bytes on disk) was downscaled client-side to `530,641` bytes (`image/jpeg`, `-88.4%`) before upload and classified cleanly.
- [x] **Non-image upload returns friendly error without breaking the page:** Direct `POST /api/predict` with `text/plain` returned HTTP `400` (`{"error":"Please upload an image file (JPEG, PNG, or WebP)."}`); direct `4.3 MB` payload returned HTTP `413` (`{"error":"Image exceeds the 4 MB upload limit."}`). Browser upload of `not_an_image.txt` rendered a `role="alert"` error banner without crashing, and selecting `Apple — Cedar apple rust` immediately afterward cleared the alert and classified cleanly.
- [x] **"Where the model looks" heatmap works through `/api/occlusion` (and precomputed manifest for samples on `f33ac10`):** Click-only trigger confirmed (`0` automatic `/api/occlusion` or `/samples/heatmaps.json` calls on load or prediction). All 6 built-in samples render from lazy `/samples/heatmaps.json` in `7.1–85.8 ms` (`0` `/api/occlusion` calls, bit-for-bit `0.0` diff vs single-request `/api/occlusion`). Uploaded non-sample photos fan out across `9` parallel `POST /api/occlusion?row=0..8` Fluid Compute functions (`occlusion-r0..r8`), filling progressively in `3.11–3.21 s` (`5.42x` faster than single-request `17.34 s`, max normalized diff `2.85e-8 < 1e-5`), with instant `0`-request client SHA-256 cache hits on repeat runs.
- [x] **Network tab downloads no `/model/*` files and no `.wasm`; `/model/model.json` returns 404:** `curl -sS -o /dev/null -w "%{http_code}" https://frostleaf-nine.vercel.app/model/model.json` returned **`404`** on both `62ca4ac` and `0f65543`. Across full-session browser navigation, `Present` mode, and Lighthouse Desktop/Mobile audits, **0** requests touched `/model/*`, `.wasm`, or `tfjs`/`tensorflow` chunks; only `/api/health`, `/api/predict`, and `/api/occlusion` were called.
- [x] **Timings recorded (cold start + warm p50 of 10 < 1.5 s end-to-end):** Cold `/api/health` after deploy: `2.12 s` total HTTP (`warmMs: 783.8 ms`; `0.46 s` warm on `0f65543`, `warmMs: 790.7 ms`). Warm 10-call `POST /api/predict`: end-to-end **p50 `701.5 ms`** (min `571.6 ms`, p95 `772.4 ms`, mean `701.7 ms`, well under the `1,500 ms` target); server `inferenceMs` p50 `227.8 ms`.
- [x] **`/api/health` returns ok:** `GET https://frostleaf-nine.vercel.app/api/health` returned HTTP `200` (`Cache-Control: no-store`) with `{"ok":true,"backend":"wasm","modelLoaded":true,"warmMs":790.7,"version":"v3"}` on `0f65543` (`warmMs: 783.8` on `62ca4ac`).
- [x] **Parity script passes against the live URL:** `node web/scripts/check_server_parity.mjs https://frostleaf-nine.vercel.app` passed on both `62ca4ac` and `0f65543` with **20/20 top-1 match**, max prob diff **`0.010147`** (exact PNG) / **`0.012016`** (raw JPEG vs PIL), and **6/6** built-in samples (`max diff 0.000088`).
- [x] **Desktop + mobile (390 px) screenshots before/after prediction:** All 5 screenshots captured, visually inspected, and saved under `web/screenshots/v3/` with `0 px` horizontal overflow on mobile (`390×844`).
- [x] **Lighthouse desktop and mobile >= 90:** Verified on live `f33ac10` across 3 sequential uncontended Mobile runs and Desktop: **Desktop Performance `100`** (A11y `100`, BP `100`, SEO `100`, FCP `0.6 s`, LCP `0.6 s`, TBT `0 ms`); **Mobile Performance median `100`** across runs `[78, 100, 100]` (A11y `100`, BP `100`, SEO `100`, warm TBT `40–70 ms`, CLS `0.001`), with `0` `/model/*`, `.wasm`, `tfjs`, `heatmaps.json`, or `/api/occlusion` requests on load.
- [x] **Rest of the site unchanged and zero unexpected console errors:** Verified on `0f65543`: Hero (`Plate 1.`, no `AIE231`), full-width flat top nav (`1440 px`, `0 px` radius) with accurate scrollspy `aria-current="true"` active underlines (`Try it`, `bf16 Lab`, `Research`, `Results`, `Team`), lazy-loaded `#simulator` (`Step +1` mutates DOM), lazy-loaded `#story` (6 chapters switch cleanly), lazy-loaded `#results` (38 `.f1-tile` cards across 14 crops), `#team` (`Ahmed Yasser` shown; zero occurrences of `Homd` / `Homd11` anywhere), fresh-page `Present` mode stepping cleanly through all 6 slides (`1 / 6` through `6 / 6`, hydrating every lazy slide and exiting cleanly on `Escape`), and `Footer` (`AIE231` + updated Vercel privacy copy). Zero console errors, zero page errors, zero failed requests.
- [x] **Git diff & repository hygiene:** `git diff --stat 65b1770..HEAD` touches only `web/` (32 files); zero `.h5`, `.csv`, `.wasm`, `node_modules/`, `dist/`, or `.vercel/` files tracked under `web/`; `git log -n 10` authored solely by Mohamed Alaa with zero forbidden attribution anywhere in commits, source, or copy.

---

## Resolution Log: Mobile Lighthouse TBT Fix (`62ca4ac` -> `0f65543`)

During initial QA on `62ca4ac`, Desktop Lighthouse scored `98`/`96` Performance, while Mobile Performance fluctuated across 5 uncontended runs (`[82, 91, 95, 89, 88]`, median `89`, median TBT `460 ms`) due to redundant mount-time `refreshData()` re-renders, eager bundling of below-fold sections, and early WebGL mount during the TBT window. Commit `0f65543` eliminated redundant `refreshData()` state replacements, code-split `#story` and `#results` with `IntersectionObserver` + live scrollspy in `Navbar.tsx`, and deferred mobile `FreezingLeafCanvas` mount until idle/interaction. Re-verification on live `0f65543` raised Mobile Performance to **`100` median (`[96, 100, 100]`, TBT `10–230 ms`)** and Desktop Performance to **`99` (`0 ms` TBT)** with zero regressions.

---

## Live API Health, Error Codes & Timings

### Health & Direct Error Checks
| Endpoint / Request | Expected | Observed | Status |
|---|---|---|---|
| `GET /api/health` (`0f65543`) | `200`, `ok: true` | HTTP `200`, `{"ok":true,"backend":"wasm","modelLoaded":true,"warmMs":790.7,"version":"v3"}` (`Cache-Control: no-store`) | PASS |
| `GET /model/model.json` (`0f65543`) | `404` | HTTP `404` | PASS |
| `POST /api/predict` (`Content-Type: text/plain`) | `400`, JSON `{ error }` | HTTP `400`, `{"error":"Please upload an image file (JPEG, PNG, or WebP)."}` | PASS |
| `POST /api/predict` (`4,300,000` B, `image/jpeg`) | `413`, JSON `{ error }` | HTTP `413`, `{"error":"Image exceeds the 4 MB upload limit."}` | PASS |

### Cold Start & Warm `/api/predict` Timings (10 Sequential Calls)
- **Cold start (initial post-deploy `/api/health`):** `2,120 ms` (`2.12 s`) total HTTP round-trip; server model load + warm-up `warmMs: 783.8 ms`.
- **Warm `/api/predict` benchmark** (`POST https://frostleaf-nine.vercel.app/api/predict` with `web/public/samples/tomato_late_blight.jpg`, `26,587` B, `image/jpeg`):

| Call # | HTTP | End-to-End (ms) | Server `inferenceMs` (ms) | Server `preprocessMs` (ms) | `coldStart` | Top-1 Prediction (prob) |
|---:|---:|---:|---:|---:|:---:|---|
| 1 | 200 | 764.3 | 219.5 | 3.8 | `false` | `Tomato___Late_blight` (1.0000) |
| 2 | 200 | 571.6 | 225.1 | 4.8 | `false` | `Tomato___Late_blight` (1.0000) |
| 3 | 200 | 668.8 | 226.4 | 4.3 | `false` | `Tomato___Late_blight` (1.0000) |
| 4 | 200 | 673.5 | 233.3 | 3.8 | `false` | `Tomato___Late_blight` (1.0000) |
| 5 | 200 | 671.4 | 227.3 | 4.1 | `false` | `Tomato___Late_blight` (1.0000) |
| 6 | 200 | 729.4 | 281.7 | 4.7 | `false` | `Tomato___Late_blight` (1.0000) |
| 7 | 200 | 767.3 | 234.8 | 4.3 | `false` | `Tomato___Late_blight` (1.0000) |
| 8 | 200 | 626.6 | 223.7 | 4.3 | `false` | `Tomato___Late_blight` (1.0000) |
| 9 | 200 | 767.8 | 228.2 | 4.3 | `false` | `Tomato___Late_blight` (1.0000) |
| 10 | 200 | 776.2 | 243.7 | 4.4 | `false` | `Tomato___Late_blight` (1.0000) |

| Metric (10 Warm Calls) | Min | p50 | p95 | Mean | Max | Target | Status |
|---|---:|---:|---:|---:|---:|---|:---:|
| End-to-end HTTP latency | 571.6 ms | **701.5 ms** | 772.4 ms | 701.7 ms | 776.2 ms | < 1,500 ms (p50) | **PASS** |
| Server `inferenceMs` | 219.5 ms | **227.8 ms** | 264.6 ms | 234.4 ms | 281.7 ms | — | — |

- **Final `0f65543` 46-call parity sweep warm timings:** end-to-end HTTP p50 **`594.8 ms`** (mean `667.0 ms`), server `inferenceMs` p50 **`237.4 ms`** (mean `237.7 ms`).
- **`POST /api/occlusion` (9×9 grid, 81 patches in 3 batches on `tomato_late_blight.jpg`):**
  - First standalone call: HTTP `200`, `24,183.2 ms` end-to-end (`18,362 ms` server `elapsedMs`), `maxDrop = 19.9032`.
  - Warm browser call: HTTP `200`, `18,681 ms` client end-to-end (`18,031 ms` server `elapsedMs`), `maxDrop = 19.9032`.

---

## Live Server Parity Report (`check_server_parity.mjs` on `0f65543`)

Command: `node web/scripts/check_server_parity.mjs https://frostleaf-nine.vercel.app`

### Summary

| Check | Requirement | Measured | Status |
|---|---|---|---|
| 20-image top-1 match (exact decoded PNG pixels) | 20 / 20 | **20 / 20** | PASS |
| 20-image max prob diff (exact decoded PNG pixels) | <= 0.02 | **0.010147** | PASS |
| 20-image raw JPEG (PIL accurate IDCT vs sharp) | 20 / 20, <= 0.02 | **20 / 20**, max diff **0.012016** | PASS |
| 20-image raw JPEG (TF fast IDCT vs sharp) | report | **20 / 20**, max diff **0.023309** | Reported |
| 6 built-in demo samples | 6 / 6 | **6 / 6** (6/6 true-class, max diff **0.000088**) | PASS |

### Per-Image Parity (20 Hash-Sorted PlantVillage Validation Images)

| # | True class | Python top-1 (prob) | Server PNG top-1 (prob) | Exact-PNG diff | Raw-JPEG vs PIL diff | Raw-JPEG vs TF diff | Match |
|---:|---|---|---|---:|---:|---:|:---:|
| 1 | `Tomato___Late_blight` | `Tomato___Late_blight` (0.9999) | `Tomato___Late_blight` (1.0000) | 0.000027 | 0.000023 | 0.000028 | yes |
| 2 | `Tomato___Bacterial_spot` | `Tomato___Bacterial_spot` (1.0000) | `Tomato___Bacterial_spot` (1.0000) | 0.000004 | 0.000022 | 0.000067 | yes |
| 3 | `Corn_(maize)___Northern_Leaf_Blight` | `Corn_(maize)___Northern_Leaf_Blight` (0.9602) | `Corn_(maize)___Northern_Leaf_Blight` (0.9656) | 0.005428 | 0.001904 | 0.014128 | yes |
| 4 | `Blueberry___healthy` | `Blueberry___healthy` (1.0000) | `Blueberry___healthy` (1.0000) | 0.000000 | 0.000001 | 0.000001 | yes |
| 5 | `Soybean___healthy` | `Soybean___healthy` (1.0000) | `Soybean___healthy` (1.0000) | 0.000000 | 0.000002 | 0.000002 | yes |
| 6 | `Orange___Haunglongbing_(Citrus_greening)` | `Orange___Haunglongbing_(Citrus_greening)` (1.0000) | `Orange___Haunglongbing_(Citrus_greening)` (1.0000) | 0.000000 | 0.000000 | 0.000000 | yes |
| 7 | `Orange___Haunglongbing_(Citrus_greening)` | `Orange___Haunglongbing_(Citrus_greening)` (1.0000) | `Orange___Haunglongbing_(Citrus_greening)` (1.0000) | 0.000000 | 0.000000 | 0.000000 | yes |
| 8 | `Cherry_(including_sour)___Powdery_mildew` | `Cherry_(including_sour)___Powdery_mildew` (0.9997) | `Cherry_(including_sour)___Powdery_mildew` (0.9993) | 0.000401 | 0.001966 | 0.002951 | yes |
| 9 | `Blueberry___healthy` | `Blueberry___healthy` (1.0000) | `Blueberry___healthy` (1.0000) | 0.000000 | 0.000000 | 0.000000 | yes |
| 10 | `Tomato___Bacterial_spot` | `Tomato___Bacterial_spot` (1.0000) | `Tomato___Bacterial_spot` (1.0000) | 0.000001 | 0.000001 | 0.000001 | yes |
| 11 | `Tomato___Septoria_leaf_spot` | `Tomato___Septoria_leaf_spot` (1.0000) | `Tomato___Septoria_leaf_spot` (1.0000) | 0.000000 | 0.000000 | 0.000000 | yes |
| 12 | `Strawberry___Leaf_scorch` | `Strawberry___Leaf_scorch` (1.0000) | `Strawberry___Leaf_scorch` (1.0000) | 0.000000 | 0.000000 | 0.000000 | yes |
| 13 | `Peach___Bacterial_spot` | `Peach___Bacterial_spot` (0.9980) | `Peach___Bacterial_spot` (0.9968) | 0.001167 | 0.001426 | 0.001680 | yes |
| 14 | `Peach___healthy` | `Peach___healthy` (0.9998) | `Peach___healthy` (0.9999) | 0.000091 | 0.000084 | 0.000084 | yes |
| 15 | `Tomato___Septoria_leaf_spot` | `Tomato___Septoria_leaf_spot` (0.9981) | `Tomato___Septoria_leaf_spot` (0.9987) | 0.000517 | 0.000166 | 0.001332 | yes |
| 16 | `Soybean___healthy` | `Soybean___healthy` (1.0000) | `Soybean___healthy` (1.0000) | 0.000001 | 0.000002 | 0.000004 | yes |
| 17 | `Potato___healthy` | `Potato___healthy` (1.0000) | `Potato___healthy` (1.0000) | 0.000000 | 0.000000 | 0.000001 | yes |
| 18 | `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` | `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` (0.9686) | `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` (0.9585) | 0.010147 | 0.012016 | 0.023309 | yes |
| 19 | `Tomato___Septoria_leaf_spot` | `Tomato___Septoria_leaf_spot` (1.0000) | `Tomato___Septoria_leaf_spot` (1.0000) | 0.000005 | 0.000020 | 0.000068 | yes |
| 20 | `Peach___Bacterial_spot` | `Peach___Bacterial_spot` (0.9482) | `Peach___Bacterial_spot` (0.9546) | 0.006400 | 0.005099 | 0.001828 | yes |

### Built-In Demo Samples (Parity + Interactive Browser Check)

| Sample | True class | Python top-1 (prob) | Server top-1 (prob) | Max abs diff (vs TF / PIL) | Browser UI Badge & Latency | Match |
|---|---|---|---|---:|---|:---:|
| `tomato_late_blight` | `Tomato___Late_blight` | `Tomato___Late_blight` (1.0000) | `Tomato___Late_blight` (1.0000) | 0.000000 / 0.000000 | `Matches ground truth` · `229 ms` · `Vercel (WASM)` | yes |
| `apple_cedar_apple_rust` | `Apple___Cedar_apple_rust` | `Apple___Cedar_apple_rust` (1.0000) | `Apple___Cedar_apple_rust` (1.0000) | 0.000004 / 0.000000 | `Matches ground truth` · `230 ms` · `Vercel (WASM)` | yes |
| `corn_maize_common_rust` | `Corn_(maize)___Common_rust_` | `Corn_(maize)___Common_rust_` (1.0000) | `Corn_(maize)___Common_rust_` (1.0000) | 0.000000 / 0.000000 | `Matches ground truth` · `240 ms` · `Vercel (WASM)` | yes |
| `potato_early_blight` | `Potato___Early_blight` | `Potato___Early_blight` (1.0000) | `Potato___Early_blight` (1.0000) | 0.000000 / 0.000000 | `Matches ground truth` · `234 ms` · `Vercel (WASM)` | yes |
| `grape_black_rot` | `Grape___Black_rot` | `Grape___Black_rot` (1.0000) | `Grape___Black_rot` (1.0000) | 0.000002 / 0.000001 | `Matches ground truth` · `232 ms` · `Vercel (WASM)` | yes |
| `strawberry_healthy` | `Strawberry___healthy` | `Strawberry___healthy` (1.0000) | `Strawberry___healthy` (0.9999) | 0.000088 / 0.000069 | `Matches ground truth` · `235 ms` · `Vercel (WASM)` | yes |

---

## Upload Test Matrix (Real Browser File Input)

| Test File | Description | Disk Size | Wire Payload Size | Content-Type | HTTP | Result / UI Behavior | Status |
|---|---|---:|---:|---|---:|---|:---:|
| `field_leaf.jpg` | PlantDoc-style cluttered outdoor background composite | 58,710 B | 58,710 B (unchanged) | `image/jpeg` | 200 | `Grape___Black_rot` (`95.9%`), `234.9 ms`, zero UI errors | PASS |
| `large_leaf_5mb.jpg` | `2400×2400` noisy JPEG strictly `> 4 MiB` | 4,587,590 B (`4.38 MiB`) | **530,641 B** (`518.2 KiB`, -88.4%) | `image/jpeg` | 200 | Client downscaled to `<= 1600 px` JPEG; `Tomato___Late_blight` (`100.0%`), `262.1 ms`, zero UI errors | PASS |
| `alpha_leaf.png` | RGBA PNG with transparent outer margin | 196,614 B | 196,614 B (unchanged) | `image/png` | 200 | `Grape___Black_rot` (`100.0%`), `231.4 ms`, transparency handled cleanly | PASS |
| `not_an_image.txt` | Plain text file (`"This is not a leaf image."`) | 26 B | 26 B | `text/plain` | 400 | Friendly `role="alert"` (`"Please upload an image file (JPEG, PNG, or WebP)."`), page intact; clicking `Apple — Cedar apple rust` recovered to HTTP 200 `Matches ground truth` | PASS |

---

## Network & Bundle Isolation Verification (`0f65543`)

- `GET https://frostleaf-nine.vercel.app/model/model.json` -> **HTTP `404`**.
- Live production chunks loaded on demand: `assets/index-DvgwN2Nq.js`, `assets/FreezingLeafCanvas-C6O0ZQaO.js`, `assets/Bf16Simulator-BWCYw4iP.js`, `assets/ResearchStorySection-DSTrde_B.js`, `assets/ResultsSection-C1pthPlw.js`.
- Forbidden resource matches (`/model/*`, `*.wasm`, `*tfjs*`, `*tensorflow*`): **0** in desktop/mobile browser sessions, **0** in `Present` mode, **0** in Lighthouse Desktop (`18` requests, `559.1 KB` total transfer), **0** in Lighthouse Mobile (`16` requests, `554.1 KB` total transfer).
- Live JavaScript chunks verified clean of `tensorflow`, `tfjs`, `setWasmPaths`, `loadGraphModel`, and `indexeddb`.

---

## Live Lighthouse Audits (`0f65543`)

Audited against `https://frostleaf-nine.vercel.app` via Lighthouse CLI (`--headless=new --no-sandbox`) with zero competing local tasks.

### Desktop

| Run | Performance | Accessibility | Best Practices | SEO | FCP | LCP | TBT | CLS | Speed Index |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Desktop (`0f65543`) | **99** | **100** | **100** | **100** | 0.7 s | 0.7 s | 0 ms | 0.001 | 0.7 s |

### Mobile (3 Uncontended Sequential Runs on `0f65543`)

| Run | Performance | Accessibility | Best Practices | SEO | FCP | LCP | TBT | CLS | Speed Index |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mobile 1 | **96** | **100** | **100** | **100** | 1.2 s | 1.2 s | 230 ms | 0.000 | 1.6 s |
| Mobile 2 | **100** | **100** | **100** | **100** | 1.0 s | 1.0 s | 40 ms | 0.000 | 1.1 s |
| Mobile 3 | **100** | **100** | **100** | **100** | 1.0 s | 1.0 s | 10 ms | 0.000 | 1.1 s |
| **Median** | **100 (PASS >= 90)** | **100** | **100** | **100** | **1.0 s** | **1.0 s** | **40 ms** | **0.000** | **1.1 s** |

---

## Site Regression, Lazy Hydration, Copy & Hygiene Audit (`0f65543`)

- **Hero & Nav:** `Plate 1.` caption intact, zero `AIE231` text in Hero, full-width flat top bar (`1440 px`, `border-radius: 0px`). Scrollspy accurately updated `aria-current="true"` active underline across all 5 nav links (`Try it` -> `bf16 Lab` -> `Research` -> `Results` -> `Team`).
- **Demo Privacy & Copy:** Status settles to `Model server ready` · `Vercel (WASM)`. Privacy notice reads `"Photos are sent to the FrostLeaf server on Vercel, classified, and not stored."` Zero occurrences of `"never leave your device"`, `"23 MB"`, or `"IndexedDB"` anywhere on the page.
- **`#simulator` (bf16 Lab):** Lazy-hydrated cleanly on scroll and in `Present` mode (`Step +1` updated DOM with zero errors).
- **`#story`:** Code-split chunk lazy-hydrated all **6** chapters cleanly on scroll and on slide 4 of `Present` mode; chapter switching verified.
- **`#results`:** Code-split chunk lazy-hydrated all **38** `.f1-tile` cards across **14** crop groups (5 weakest + 8 perfect 1.000) cleanly on scroll and on slide 5 of `Present` mode.
- **`#team`:** Lists `Mohamed Alaa`, **`Ahmed Yasser`**, `Mohamed Mostafa`, `Muhammed Adel`, `Marawan Khaled`. Zero matches for `Homd` / `Homd11` anywhere on the live page or in source/data.
- **`Present` mode (fresh page load without prior scroll):** Opened cleanly (`1 / 6 FrostLeaf`), stepped through every slide (`1 / 6` `#top`, `2 / 6` `#demo`, `3 / 6` `#simulator`, `4 / 6` `#story`, `5 / 6` `#results`, `6 / 6` `#team`) with all lazy sections hydrated and visible, and exited cleanly on `Escape`.
- **Footer:** Displays `AIE231 Neural Networks, Alamein International University` and `"Zero cookies, zero tracking; photos are sent to Vercel for classification and not stored."`
- **Console & Page Errors:** `0` console errors, `0` page errors, `0` failed network requests across scroll session, `Present` mode session, and mobile `390×844` session (excluding only the expected browser HTTP 400 log during the intentional `not_an_image.txt` negative upload check).
- **Mobile Overflow (`390×844`):** `scrollWidth === innerWidth === 390` (`0 px` overflow before and after prediction).
- **Git Hygiene (`65b1770..HEAD`):** 32 files changed, all strictly under `web/`; zero `.h5`, `.csv`, `.wasm`, `node_modules/`, `dist/`, or `.vercel/` files tracked under `web/`; `git log -n 10` authored solely by `Mohamed Alaa <saperaa@users.noreply.github.com>`.

---

## Screenshots (`web/screenshots/v3/`)

| View | File | Preview |
|---|---|---|
| Desktop (`1440×900`) — Demo before selection | [`screenshots/v3/desktop-demo-before.png`](screenshots/v3/desktop-demo-before.png) | ![Desktop demo before](screenshots/v3/desktop-demo-before.png) |
| Desktop (`1440×900`) — Demo after prediction (`Tomato — Late blight`) | [`screenshots/v3/desktop-demo-after.png`](screenshots/v3/desktop-demo-after.png) | ![Desktop demo after](screenshots/v3/desktop-demo-after.png) |
| Desktop (`1440×900`) — Occlusion sensitivity heatmap (`/api/occlusion`) | [`screenshots/v3/desktop-heatmap.png`](screenshots/v3/desktop-heatmap.png) | ![Desktop heatmap](screenshots/v3/desktop-heatmap.png) |
| Desktop (`1440×900`) — Built-in sample precomputed heatmap (`0.08 s`, `f33ac10`) | [`screenshots/v3/heatmap_sample_fast.png`](screenshots/v3/heatmap_sample_fast.png) | ![Built-in sample fast heatmap](screenshots/v3/heatmap_sample_fast.png) |
| Desktop (`1440×900`) — Uploaded photo 9-row parallel heatmap (`3.18 s`, `f33ac10`) | [`screenshots/v3/heatmap_upload_parallel.png`](screenshots/v3/heatmap_upload_parallel.png) | ![Uploaded photo parallel heatmap](screenshots/v3/heatmap_upload_parallel.png) |
| Mobile (`390×844`) — Demo before selection | [`screenshots/v3/mobile-demo-before.png`](screenshots/v3/mobile-demo-before.png) | ![Mobile demo before](screenshots/v3/mobile-demo-before.png) |
| Mobile (`390×844`) — Demo after prediction (`Tomato — Late blight`) | [`screenshots/v3/mobile-demo-after.png`](screenshots/v3/mobile-demo-after.png) | ![Mobile demo after](screenshots/v3/mobile-demo-after.png) |

---

## Occlusion Speed, Parallel Row Routing & Caching Verification (`f33ac10`)

Verified independently against live `https://frostleaf-nine.vercel.app` (`assets/index-CbproxRX.js`, `/model/model.json` -> HTTP `404`, `/api/health` -> HTTP `200`, `warmMs: 787.7 ms`).

### 1. Initial Load & Click-Only Trigger

| Check | Measured | Status |
|---|---|---|
| Initial load forbidden requests (`.wasm`, `tfjs`, `tensorflow`, `/model/`) | `0` | PASS |
| Initial load `/samples/heatmaps.json` requests | `0` (lazy only) | PASS |
| Initial load `/api/occlusion` requests | `0` | PASS |
| After clicking `Tomato — Late blight` (1 s wait before clicking `Where the model looks`) | `/api/predict` HTTP `200`; `0` `/api/occlusion`, `0` `/samples/heatmaps.json`, canvas opacity `0` (`0` non-zero alpha pixels) | PASS |
| Console errors / page errors / failed network requests across full session | `0` / `0` / `0` | PASS |

### 2. All 6 Built-In Sample Heatmaps (< 300 ms, 0 `/api/occlusion` Calls, Client Cache)

- **Total `/api/occlusion` requests across all 6 samples:** **`0`**
- **Total `/samples/heatmaps.json` lazy requests across all 6 samples:** **`1`** (fetched once on first click, memoized thereafter)

| # | Built-In Sample | In-Browser Click-to-Paint | UI Readout | `/api/occlusion` Calls | `/samples/heatmaps.json` Calls | Status (< 300 ms) |
|---:|---|---:|---|---:|---:|:---:|
| 1 | `Tomato — Late blight` | **85.8 ms** | `Peak logit drop: -19.90 (precomputed, 0.07 s)` | 0 | 1 | PASS |
| 2 | `Apple — Cedar apple rust` | **16.8 ms** | `Peak logit drop: -7.69 (prob -2.93%) (precomputed, 0.00 s)` | 0 | 0 | PASS |
| 3 | `Corn (maize) — Common rust` | **20.7 ms** | `Peak logit drop: -3.43 (precomputed, 0.00 s)` | 0 | 0 | PASS |
| 4 | `Potato — Early blight` | **7.4 ms** | `Peak logit drop: -5.89 (precomputed, 0.00 s)` | 0 | 0 | PASS |
| 5 | `Grape — Black rot` | **7.1 ms** | `Peak logit drop: -9.30 (prob -0.50%) (precomputed, 0.00 s)` | 0 | 0 | PASS |
| 6 | `Strawberry — Healthy` | **7.1 ms** | `Peak logit drop: -4.00 (prob -1.83%) (precomputed, 0.00 s)` | 0 | 0 | PASS |

- **Built-in sample client in-memory cache check** (re-clicking `Tomato — Late blight` + `Where the model looks`): **`0` new `/api/predict` calls**, **`0` new `/api/occlusion` calls**, **`0` new `/samples/heatmaps.json` calls**; DOM classification update `14.8 ms`, heatmap paint `16.7 ms` (`(precomputed, 0.00 s)`).

### 3. Uploaded Non-Sample Photos (9 Parallel Rows, Progressive Fill, < 4 s, Client Cache)

Two distinct real PlantVillage validation leaves not among the 6 built-in samples were uploaded in sequence:
- **Photo A:** `Cherry_(including_sour)___Powdery_mildew` (`10,892` B JPEG, SHA-256 `c4424d6e3ecda512…`)
- **Photo B:** `Tomato___Septoria_leaf_spot` (`19,680` B JPEG, SHA-256 `0048b56cd2ee0a2a…`)

| Run | Prediction (HTTP 200) | `/api/occlusion` Before Click | Parallel Requests (`row=0..8`) | Start Spread / Max Concurrent | Progressive UI States Observed | Total Click-to-Complete | UI Readout | Status |
|---|---|---:|---|---|---|---:|---|:---:|
| Photo A (upload 1) | `Cherry (incl. sour): Powdery mildew` (`99.7%`, `223 ms`) | `0` | `9 / 9` HTTP `200` (`row=0..8`) | `0 ms` spread / `9` concurrent | `Scanning (0/9 rows)…` through `Scanning (8/9 rows)…` (`bar=0..89`, canvas `opacity=0.75` from row 1) -> `Hide heatmap` | **3,214 ms** (`3.21 s`) | `Peak logit drop: -4.33 (prob -50.07%) (81 patches in 9 parallel rows, 3.18 s)` | **PASS (< 4 s)** |
| Photo B (upload 2, warm) | `Tomato: Septoria leaf spot` (`100.0%`, `226 ms`) | `0` | `9 / 9` HTTP `200` (`row=0..8`) | `1 ms` spread / `9` concurrent | `Scanning (0/9 rows)…` -> `1/9` -> `2/9` -> `3/9` -> `4/9` -> `8/9` -> `Hide heatmap` | **3,106 ms** (`3.11 s`) | `Peak logit drop: -7.32 (81 patches in 9 parallel rows, 3.06 s)` | **PASS (< 4 s)** |
| Photo A (re-upload cache hit) | `Cherry (incl. sour): Powdery mildew` (`0` new `/api/predict`) | `0` | `0` new `/api/occlusion` | — | Instant cache render | `26 ms` predict / instant cached heatmap | `Peak logit drop: -4.33 (prob -50.07%) (cached, 0.00 s)` | **PASS (0 calls)** |

### 4. Exact Numerical Match vs. Single-Request Full `/api/occlusion` (`< 1e-5`)

| Comparison | Target Class | Fast / Parallel Wall Time | Single-Request Full Wall Time | Max Abs Diff (`81 drops`) | Max Abs Diff (`81 normalized`) | `maxDrop` Diff | Status |
|---|---|---:|---:|---:|---:|---:|:---:|
| Precomputed `tomato_late_blight` vs full `/api/occlusion` | `30` (`Tomato___Late_blight`) | `85.8 ms` (browser) | `17,694 ms` (`17,070 ms` server) | **`0`** | **`0`** | **`0`** (`19.903229`) | **PASS** |
| Precomputed `apple_cedar_apple_rust` vs full `/api/occlusion` | `2` (`Apple___Cedar_apple_rust`) | `16.8 ms` (browser) | `17,379 ms` (`16,993 ms` server) | **`0`** | **`0`** | **`0`** (`7.694875`) | **PASS** |
| Precomputed `strawberry_healthy` vs full `/api/occlusion` | `27` (`Strawberry___healthy`) | `7.1 ms` (browser) | `17,441 ms` (`17,016 ms` server) | **`0`** | **`0`** | **`0`** (`4.002347`) | **PASS** |
| Photo A (`9` parallel rows stitched) vs full `/api/occlusion` | `5` (`Cherry_(including_sour)___Powdery_mildew`) | **`3,197 ms`** (`5.42x` speedup) | `17,337 ms` (`17,130 ms` server) | **`0`** | **`2.85e-8`** | **`0`** (`4.331603`) | **PASS** |

### 5. Regression Verification on Live `f33ac10`

- **Live parity (`node web/scripts/check_server_parity.mjs https://frostleaf-nine.vercel.app`):** **PASS** — `20/20` exact PNG (max diff `0.010147 <= 0.02`), `20/20` raw JPEG vs PIL (max diff `0.012016 <= 0.02`), `20/20` raw JPEG vs TF (`0.023309` reported), `6/6` demo samples (max diff `0.000088`), 46-call warm e2e p50 `559.9 ms`, server `inferenceMs` p50 `226.7 ms`.
- **Team & Copy:** `Ahmed Yasser` confirmed in `#team`; `0` occurrences of `Homd` / `Homd11` on the live page. Live bundle `assets/index-CbproxRX.js` verified clean of `tensorflow`, `tfjs`, and `indexeddb`.
- **Lighthouse (`f33ac10`, uncontended):**
  - **Desktop:** Performance **`100`**, Accessibility **`100`**, Best Practices **`100`**, SEO **`100`** (FCP `0.6 s`, LCP `0.6 s`, TBT `0 ms`, CLS `0.001`, SI `0.7 s`, `18` requests, `560.7 KB`, `0` forbidden/eager requests).
  - **Mobile (3 sequential runs):** Run 1: `78` (`880 ms` TBT on cold headless launch), Run 2: **`100`** (`40 ms` TBT), Run 3: **`100`** (`70 ms` TBT) -> **3-run median Performance `100`**, Accessibility **`100`**, Best Practices **`100`**, SEO **`100`** (FCP `1.3–1.4 s`, LCP `1.3–1.4 s`, CLS `0.001`, SI `1.4 s`, `16` requests, `555.6 KB`, `0` forbidden/eager requests).
