# FrostLeaf website v2: redesign for "wow"

v1 (PR #54) is correct and clean but looks like a careful template. v2 must make an
instructor stop scrolling. Keep everything v1 got right: the model contract, the parity
checks, `results.json` as the only source of numbers, and every git rule in
`web/PLAN.md` section 6. Same branch `website`, same folder `web/`.

## 0. Skills (do this first)

1. **UI UX Pro Max** (<https://github.com/nextlevelbuilder/ui-ux-pro-max-skill>, MIT).
   Install it for Antigravity in this repo, e.g. `npm install -g uipro-cli` then
   `uipro init --ai antigravity` (or copy its Antigravity workflow into `.agent/workflows/`
   as its README says). Do not commit the skill's own files: add `.agent/` and `.shared/`
   to `web/.gitignore` or keep them outside `web/`.
   Run its design-system generator for this product, for example:
   `search.py "scientific ML research showcase, interactive data storytelling, plant disease AI" --design-system -p "FrostLeaf"`,
   and its UX/animation/accessibility and chart searches as needed. Use its rules as the
   checklist.
2. **frontend-design** (<https://github.com/anthropics/skills/tree/main/skills/frontend-design>):
   keep using it for the aesthetic direction and craft.
3. Rewrite `web/DESIGN.md` for v2 from both outputs: concept, palette, type pairing,
   motion principles, spacing and grid. Then build.

## 1. The concept: the name is the story

**FrostLeaf = a leaf, and a freeze.** The research finding is that fine-tuning silently
*freezes* when weights are stored in bf16. Make that the visual idea of the whole site:
frost crystallising over a leaf as updates are lost, and thawing back to life with
stochastic rounding. Palette idea: deep night blue-black, ice/frost cyan-white, and living
leaf green as the accent (green = learning, frost = frozen). Use it with restraint and
taste; it must feel like a premium research product (think Linear / Vercel / Stripe
launch pages, or a Distill.pub article), not a game.

## 2. Signature moments (build all four)

1. **Hero: the freezing leaf.** A full-viewport hero with a leaf rendered in WebGL or
   canvas (three.js / react-three-fiber or a fragment shader): its veins glow green, and as
   the visitor scrolls, frost crystals spread across it (procedural noise / dendrite
   growth), then thaw. Headline over it ("Fine-tuning can silently freeze. We measured
   it."), the 0.984 ± 0.003 result, buttons "Try the model" / "See the freeze". Must stay
   at 60 fps on a laptop; fall back to a static image with `prefers-reduced-motion` or no
   WebGL. Lazy-load it so Lighthouse performance stays >= 90.
2. **Live bf16 simulator (the centrepiece).** Real math in the browser, not a video:
   a strip of e.g. 2,000 weight cells (a canvas grid), each a real float. Controls:
   learning rate slider (1e-6 to 1e-2, log), rounding mode (fp32 / bf16 round-to-nearest /
   bf16 stochastic), Play / Step. Each step applies `w -= lr * g` with simulated gradients,
   stores the result through a real bf16 conversion (write the float32 into a
   `Float32Array`, mask the low 16 bits for RTN with correct round-half-to-even, or add
   random low bits before masking for SR). Cells that did not change turn frosted; cells
   that moved stay green. Live counters: "updates lost", "update ratio", and a sparkline
   of the loss. Under it, the measured numbers from `results.json` (96.9 % lost for
   Model C at lr 1e-5, 50.9 % for Model A at lr 1e-3, the 3-seed table) so visitors see
   the simulation reproduces the real result.
3. **Demo with "where the model looks".** Keep v1's demo (upload, camera, samples,
   top-3, "not sure" state) but make it feel premium: a scanning animation while it runs,
   confidence bars that spring in, and an **occlusion heatmap**: slide a grey 32 x 32 patch
   over the 160 x 160 image (stride 16, about 81 forward passes in one or two batches on
   WebGL), measure how much the top class's probability drops, and overlay the result as a
   smooth heatmap with an opacity slider. Label it honestly: "occlusion sensitivity",
   computed in your browser.
4. **Scroll-told research story.** The research section is a scroll-driven narrative
   (sticky visual on one side, text steps on the other), Distill-style:
   1. the problem and the dataset,
   2. A vs B vs C,
   3. the freeze (bf16 RTN drops Model C to 0.835),
   4. the twist (with a trained head the cost is only 0.009),
   5. the fix (stochastic rounding = fp32),
   6. the final model.
   Charts animate between states as the reader scrolls (bars morph, numbers count up).
   Every number from `results.json`.

## 3. Everything else, upgraded

- **Results explorer:** per-class F1 as an interactive grid of 38 tiles grouped by crop
  (hover shows support and F1, the weakest classes glow), plus the models-vs-baselines chart.
- **Team:** five cards with roles and what each built (one line each, from the repo history
  / issue titles), subtle hover.
- **Navigation:** a floating glass nav with a scroll-progress line; smooth scrolling (Lenis
  or native); section anchors; a "Presentation mode" button that turns the page into
  full-screen sections navigable with arrow keys, for showing it in class.
- **Micro-interactions:** magnetic buttons, cursor-aware highlights on cards, number
  count-ups, staggered reveals. Keep them subtle and consistent with the motion rules from
  the skills.
- **Light/dark:** dark by default (night frost); a light "field guide" theme toggle.
- Footer: repo, weights release, report, course line. No AI/tool credits anywhere.

## 4. Libraries allowed

React + TypeScript + Vite (keep), Tailwind or CSS modules, Framer Motion and/or GSAP
(ScrollTrigger), three.js / @react-three/fiber (hero only), Lenis. Keep the initial JS
bundle small: code-split the hero canvas, the simulator and TF.js; TF.js and the model
load only when the demo or heatmap is opened.

## 5. Quality bar (all must pass again)

- `web/PARITY.md` checks still pass (re-run if preprocessing code changed).
- Lighthouse desktop and mobile: Performance >= 90, Accessibility >= 95, Best
  Practices >= 95, SEO >= 95. 60 fps scroll on a laptop; no layout shift on load.
- `prefers-reduced-motion` turns off the WebGL hero animation, scroll scrubbing and
  magnetic effects. Fully keyboard usable; contrast AA in both themes.
- Works at 360, 390, 768, 1280 and 1440 px; test iPhone Safari and Android Chrome sizes.
- `npm run build` with zero TypeScript errors; no console errors.
- New screenshots (desktop + phone, both themes, the simulator mid-run, the heatmap) and a
  15-30 s screen recording of the hero + simulator in `web/screenshots/`.

## 6. Git

Same rules as `web/PLAN.md` section 6: branch `website`, only `web/` changes, commits as
Mohamed Alaa with plain messages, no AI or tool attribution anywhere, no node_modules /
dist / .h5 / CSV / skill files. Push, update draft PR #54's description (v2 features,
screenshots, Lighthouse, parity). Vercel: stop before any login, as before.
