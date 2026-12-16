# FrostLeaf website: build plan

Bonus deliverable for AIE231. Goal: a polished, professional one-page website that impresses
the instructor. It runs the final FrostLeaf model **in the visitor's browser** (no server)
and tells the project's story with real numbers. Hosted on Vercel.

Branch: `website`. Everything lives in `web/`. Do not change anything outside `web/`.

---

## 0. Before writing any code: use the frontend-design skill

Use the **frontend-design** skill from Anthropic's public Claude skills repository:
<https://github.com/anthropics/skills/tree/main/skills/frontend-design> (read its `SKILL.md`
in full; if it is installable in your environment, install it). Follow it for every visual
decision: commit to one clear, intentional aesthetic direction before coding, choose
distinctive typography and a deliberate color palette, use real layout and motion craft,
and avoid generic "AI template" looks (no default purple gradients, no stock Inter-on-white
hero, no random emoji, no cluttered cards).

Suggested direction (adapt it, but pick ONE and execute it fully): **"a modern botanical
field guide / research lab notebook"**: deep forest green or ink-dark background with a
warm paper-cream surface for content, one sharp accent (leaf green or amber), an editorial
serif for headlines paired with a clean grotesque/mono for data, fine rules, figure
captions like a journal paper, numbers set in tabular figures. Subtle, purposeful motion
only (section reveals, the prediction bars filling, the bf16 "freeze" animation).

Write a short `web/DESIGN.md` (10-15 lines) with the chosen direction, fonts, colors and
spacing scale before building, and stick to it.

## 1. Stack

- **Vite + React + TypeScript** (static build, no backend), Tailwind CSS or hand-written CSS
  modules, whichever gives the cleaner result with the chosen design.
- **@tensorflow/tfjs** (WebGL backend, fall back to CPU/WASM) for inference.
- A small chart library only if needed (e.g. Recharts or plain SVG). Prefer hand-made SVG
  charts that match the design.
- No tracking, no analytics, no cookies.

## 2. Assets already in the branch (do not regenerate)

| Path | What |
|---|---|
| `web/public/model/model.json` + `group1-shard*.bin` | Final model (seed 42), TensorFlow.js **graph model**, uint8-quantized weights, 23 MB |
| `web/public/data/classes.json` | The 38 class names, in output-index order |
| `web/public/data/results.json` | Every number the site shows (validation only), team, links |

Never type a number by hand into the UI: read it from `results.json`.

### Model contract (must match Python exactly)

- Load with `tf.loadGraphModel('/model/model.json')`. Input tensor name `image`,
  shape `[N, 160, 160, 3]`, **float32 RGB in [0, 1]**. Output: `[N, 38]` softmax.
- Preprocessing, identical to `src/data.py::preprocess`: decode the photo to RGB, then
  `tf.image.resizeBilinear(img, [160, 160], false, true)` (alignCorners=false,
  halfPixelCenters=true), cast to float32, divide by 255, clip to [0, 1]. Do NOT normalize
  further: ResNet preprocessing (BGR flip, mean subtraction) is already inside the model.
- Squash, do not crop: resize the whole photo to 160 x 160 like training did.
- Class names look like `Tomato___Late_blight`: display as crop "Tomato" + condition
  "Late blight", and "Healthy" for `___healthy`.

## 3. Page structure (one page, sections with anchor nav)

1. **Hero.** Name "FrostLeaf", one-line promise ("Identify 38 crop diseases from one leaf
   photo, right in your browser"), the headline number (val macro-F1 0.984 ± 0.003 over
   3 seeds), buttons "Try it" and "Read the research". Course line: AIE231 Neural
   Networks, Alamein International University.
2. **Try it (the demo).**
   - Drag-and-drop or click to upload, plus "Use camera" on phones
     (`<input type="file" accept="image/*" capture="environment">`).
   - 6 built-in sample leaves to click (take them from the PlantVillage **validation**
     images on this Mac, never from the test split; resize to ~320 px JPEG, put them in
     `web/public/samples/` with their true label in a small JSON).
   - Show the photo, the top-3 predictions with animated confidence bars, and inference time.
   - If top-1 confidence < 0.60, show a clear "Not sure: try a closer, well-lit photo of a
     single leaf" state instead of a confident answer.
   - Note under the demo: trained on lab photos with plain backgrounds; field photos are
     harder (the PlantDoc gap is measured in the report).
   - Model loads lazily when the section comes into view, with a real progress bar
     (23 MB), then one warm-up prediction. All processing stays on the device: say so.
3. **How it works.** Pipeline diagram (photo -> resize 160 px -> ResNet-50 -> 38-way
   softmax), the three models A/B/C in one sentence each, and the leak-free split.
4. **Results.** Bar chart "models vs baselines" from `models_vs_baselines`; the final
   model's 3-seed table with mean ± std; a per-class F1 view (38 classes, sortable or a
   compact heatmap, highlight the weakest classes).
5. **The research finding: "when fine-tuning silently stops".** The project's core
   result, explained visually:
   - Animated explainer: a weight stored in bf16, a tiny update that rounds away
     (round-to-nearest) vs. one that survives on average (stochastic rounding).
   - Chart from `bf16_single_seed` (fp32 / mixed / bf16 RTN / bf16 SR for Models C and A)
     and the 3-seed confirmation from `bf16_three_seeds_from_B`, with the honest
     conclusion: the freeze is real (97% of updates lost) but costs 0.009 macro-F1 once the
     head is trained; stochastic rounding matches fp32.
   - Optimizer table from `optimizers_bf16` (H3 partly supported).
6. **Team.** Five members with roles (from `results.json`), no photos.
7. **Footer.** Links: GitHub repo, model weights release, report. Small note: "All results
   are on the validation split; test-set results are in the report."

## 4. Quality bar (check all before calling it done)

- **Same predictions as Python:** write `web/scripts/check_parity.py` that runs the real
  model in Python (`src.predict`) and the page's preprocessing + TF.js model (Node or a
  headless browser) on 20 PlantVillage validation images; top-1 must match on all 20 and
  max probability difference must be < 0.02. Put the result in `web/PARITY.md`.
- **Quantization cost:** in the same script, report top-1 agreement between the uint8
  TF.js model and the fp32 Python model on 500 validation images.
- Responsive from 360 px to 1440 px; works on iPhone Safari and Android Chrome.
- Lighthouse: Performance, Accessibility, Best Practices, SEO all >= 90 (model is lazy).
- Keyboard accessible, visible focus, alt text, color contrast AA, `prefers-reduced-motion`.
- No console errors or warnings. `npm run build` passes with zero TypeScript errors.
- Page title, meta description, Open Graph image (1200 x 630) and a favicon.

## 5. Vercel

- `web/vercel.json` if needed; Vite build, output `dist`. Cache `/model/*` for a year
  (immutable).
- The Vercel project uses **Root Directory = `web`**. Mohamed connects the repo and
  logs in to Vercel himself; do not log in or create accounts on his behalf. If the
  Vercel CLI is already logged in on this Mac, deploy a **preview** from the `website`
  branch and report the URL; otherwise stop at a working `npm run build` + `npm run
  preview` and say what is left.

## 6. Git rules (strict)

- Work on branch `website` only. Commits authored as **Mohamed Alaa** (the repo's git
  user). Commit messages: plain, short, no "Co-Authored-By", no tool or AI attribution
  anywhere: not in commits, not in code comments, not in the site ("built with ..."
  credits for AI tools are not allowed).
- Never commit `node_modules`, `dist`, `.vercel`, or any `.h5`. Do not add CSV files.
- Do not change anything outside `web/`. Do not touch the test split or PlantDoc.
- When done, push and open a **draft** PR `website -> main` titled
  "Project website (bonus)": what it is, screenshots (desktop + phone), the parity
  result, Lighthouse scores, and the preview URL if there is one.
