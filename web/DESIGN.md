# FrostLeaf Web v2 Design System

## Concept
**FrostLeaf = a leaf, and a freeze.** The visual metaphor mirrors the research finding: living chlorophyll green signals active gradient learning, while crystalline arctic frost signals weights silently frozen by pure-`bf16` round-to-nearest underflow — thawing back to life under stochastic rounding. Designed as a flagship ML research launch page and interactive Distill-style monograph, not a template or game.

## Palette & Dual Themes (WCAG AA+ verified)
Dark (**Night Frost**, default) paired with a toggleable Light (**Field Guide**) mode:

| Token | Night Frost (dark default) | Field Guide (light) | Semantic role |
|---|---|---|---|
| `--bg` | `#060A10` | `#F4F8F7` | Primary canvas ground |
| `--surface` | `#0C131D` | `#FFFFFF` | Specimen plates & interactive panels |
| `--surface-2` | `#121C2B` | `#E8F0EE` | Recessed trays & elevated controls |
| `--border` | `#1E2E42` | `#C9D8D6` | Hairline structural dividers |
| `--ink` / `--ink-muted` | `#EDF5FA` / `#9AB1C6` | `#0B1722` / `#415667` | Primary & secondary prose (>7:1 contrast) |
| `--leaf` | `#34D399` | `#136F46` | Active learning, healthy specimens, primary CTA |
| `--frost` | `#7DD3FC` | `#0369A1` | Frozen weights (`bf16 RTN`), frost telemetry |
| `--amber` | `#FBBF24` | `#B45309` | Caution (<60% confidence), weakest per-class F1 |

## Typography
- **Display & section titles:** `Newsreader` (variable optical serif, weights 400–600, italic captions) for publication authority without decorative single-word color accents.
- **Body, UI & charts:** `IBM Plex Sans` (16px base, line-height 1.6, body prose capped at `64ch`, `font-variant-numeric: tabular-nums` on every figure and table).
- **Technical notation only:** `IBM Plex Mono` strictly for IEEE-754 bits, `bf16` values, tensor dimensions, learning rates, and config paths.

## Layout, Grid & Spacing Scale
- **Spacing scale:** 4px base (`4, 8, 12, 16, 24, 32, 48, 64, 96px`).
- **Grid:** `1180px` max-width monograph container (`24px` desktop / `16px` mobile gutters), responsive from `360px` to `1440px` with zero horizontal scroll (`min-width: 0` on all grid children, `>= 44×44px` touch targets, `min-height: 100dvh` hero).
- **Navigation:** Floating frosted-glass top bar with live scroll-progress rule, section anchors, Dark/Light toggle, and full-screen keyboard-driven **Presentation mode** (`←`/`→`, `Esc`) for classroom demos.

## Signature Moments & Motion Principles
1. **WebGL freezing-leaf hero:** Lazy-loaded GLSL fragment shader rendering a botanical leaf with luminous emerald venation as procedural dendritic frost spreads across the blade on scroll and thaws; crisp static fallback when `prefers-reduced-motion` or WebGL is absent.
2. **Live `bf16` rounding simulator:** Real 2,000-weight `Float32Array`/`Uint32Array` canvas grid comparing `fp32`, exact IEEE round-half-to-even `bf16 RTN`, and unbiased `bf16 SR`, with log-scale LR slider (`1e-6`–`1e-2`), frozen-vs-learning color map, live counters, and loss sparkline anchored to `results.json`.
3. **Browser demo + occlusion sensitivity:** Scanning sweep while classifying, spring confidence bars, and browser-computed 81-patch (`32×32`, stride `16`) batched WebGL occlusion sensitivity heatmap with opacity slider.
4. **Scroll-told research story:** 6-step Distill-style sticky narrative with morphing SVG charts and count-up metrics, paired with a crop-grouped 38-tile F1 explorer and cursor-aware team cards.
5. **Motion discipline:** GPU-composited transforms/opacity only, 60 fps scroll budget, subtle magnetic buttons and card spotlights, and complete disabling of WebGL animation, scroll scrubbing, and magnetic motion under `prefers-reduced-motion: reduce`. All metrics originate strictly from `public/data/results.json`.
