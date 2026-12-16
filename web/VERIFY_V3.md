# FrostLeaf v3 Live Verification Report

- **Live URL:** `https://frostleaf-nine.vercel.app`
- **Branch / Final Verified Commit:** `website` @ `0f65543` (following initial deployment `62ca4ac` and mobile TBT fix `0f65543`)
- **Overall Result:** **12 / 12 PASS** across every item in `web/PLAN_V3.md` Section D.

---

## Section D Verification Checklist

- [x] **All 6 built-in samples classify correctly (top-1 = the labeled class):** 6/6 matched exact validation ground truth in browser (`Tomato___Late_blight`, `Apple___Cedar_apple_rust`, `Corn_(maize)___Common_rust_`, `Potato___Early_blight`, `Grape___Black_rot`, `Strawberry___healthy`), each displaying `Matches ground truth` and `Server: Vercel (WASM)`. Re-verified on `0f65543` (`Tomato — Late blight` HTTP `200`, `100.0%`, `Matches ground truth`, `247 ms`, `Server: Vercel (WASM)`).
- [x] **Upload 2–3 real photos (PlantDoc-style field photo, > 4 MB photo, RGBA PNG with transparency):** All 3 returned HTTP `200` predictions with zero errors. `large_leaf_5mb.jpg` (`4,587,590` bytes on disk) was downscaled client-side to `530,641` bytes (`image/jpeg`, `-88.4%`) before upload and classified cleanly.
- [x] **Non-image upload returns friendly error without breaking the page:** Direct `POST /api/predict` with `text/plain` returned HTTP `400` (`{"error":"Please upload an image file (JPEG, PNG, or WebP)."}`); direct `4.3 MB` payload returned HTTP `413` (`{"error":"Image exceeds the 4 MB upload limit."}`). Browser upload of `not_an_image.txt` rendered a `role="alert"` error banner without crashing, and selecting `Apple — Cedar apple rust` immediately afterward cleared the alert and classified cleanly.
- [x] **"Where the model looks" heatmap works through `/api/occlusion`:** On `Tomato — Late blight`, `POST /api/occlusion` returned HTTP `200`, `gridSize: 9`, peak logit drop `-19.90` (`19.9032`), server elapsed `18.03 s` (`18.68 s` client end-to-end), rendering a visible smooth overlay (`86,047` non-zero alpha pixels at `75%` opacity) directly over the blight lesion.
- [x] **Network tab downloads no `/model/*` files and no `.wasm`; `/model/model.json` returns 404:** `curl -sS -o /dev/null -w "%{http_code}" https://frostleaf-nine.vercel.app/model/model.json` returned **`404`** on both `62ca4ac` and `0f65543`. Across full-session browser navigation, `Present` mode, and Lighthouse Desktop/Mobile audits, **0** requests touched `/model/*`, `.wasm`, or `tfjs`/`tensorflow` chunks; only `/api/health`, `/api/predict`, and `/api/occlusion` were called.
- [x] **Timings recorded (cold start + warm p50 of 10 < 1.5 s end-to-end):** Cold `/api/health` after deploy: `2.12 s` total HTTP (`warmMs: 783.8 ms`; `0.46 s` warm on `0f65543`, `warmMs: 790.7 ms`). Warm 10-call `POST /api/predict`: end-to-end **p50 `701.5 ms`** (min `571.6 ms`, p95 `772.4 ms`, mean `701.7 ms`, well under the `1,500 ms` target); server `inferenceMs` p50 `227.8 ms`.
- [x] **`/api/health` returns ok:** `GET https://frostleaf-nine.vercel.app/api/health` returned HTTP `200` (`Cache-Control: no-store`) with `{"ok":true,"backend":"wasm","modelLoaded":true,"warmMs":790.7,"version":"v3"}` on `0f65543` (`warmMs: 783.8` on `62ca4ac`).
- [x] **Parity script passes against the live URL:** `node web/scripts/check_server_parity.mjs https://frostleaf-nine.vercel.app` passed on both `62ca4ac` and `0f65543` with **20/20 top-1 match**, max prob diff **`0.010147`** (exact PNG) / **`0.012016`** (raw JPEG vs PIL), and **6/6** built-in samples (`max diff 0.000088`).
- [x] **Desktop + mobile (390 px) screenshots before/after prediction:** All 5 screenshots captured, visually inspected, and saved under `web/screenshots/v3/` with `0 px` horizontal overflow on mobile (`390×844`).
- [x] **Lighthouse desktop and mobile >= 90:** Verified on live `0f65543` across 3 sequential uncontended Mobile runs and Desktop: **Desktop Performance `99`** (A11y `100`, BP `100`, SEO `100`, TBT `0 ms`); **Mobile Performance median `100`** across runs `[96, 100, 100]` (A11y `100`, BP `100`, SEO `100`, median TBT `40 ms`, CLS `0`).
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
| Mobile (`390×844`) — Demo before selection | [`screenshots/v3/mobile-demo-before.png`](screenshots/v3/mobile-demo-before.png) | ![Mobile demo before](screenshots/v3/mobile-demo-before.png) |
| Mobile (`390×844`) — Demo after prediction (`Tomato — Late blight`) | [`screenshots/v3/mobile-demo-after.png`](screenshots/v3/mobile-demo-after.png) | ![Mobile demo after](screenshots/v3/mobile-demo-after.png) |
