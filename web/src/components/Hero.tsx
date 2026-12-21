import { lazy, Suspense, useCallback, useEffect, useState } from 'react';
import type { ResultsData } from '../types';
import { formatPercent, formatScore } from '../lib/labels';
import { useMagnetic } from '../hooks/useMotion';

const FreezingLeafCanvas = lazy(() => import('./FreezingLeafCanvas'));

interface HeroProps {
  results: ResultsData;
  theme: 'dark' | 'light';
  reducedMotion: boolean;
  isPresenting: boolean;
  isActiveSlide: boolean;
  onJumpTo: (id: string) => void;
}

export function Hero({
  results,
  theme,
  reducedMotion,
  isPresenting,
  isActiveSlide,
  onJumpTo,
}: HeroProps) {
  const { dataset, final_model: finalModel, bf16_three_seeds_from_B: threeSeeds } = results;
  const [mountWebgl, setMountWebgl] = useState(false);
  const [webglReady, setWebglReady] = useState(false);
  const [webglFailed, setWebglFailed] = useState(false);
  // iOS drops WebGL contexts of background tabs; then the canvas is remounted with a fresh one.
  const [canvasKey, setCanvasKey] = useState(0);
  const [contextLost, setContextLost] = useState(false);
  const [manualFrost, setManualFrost] = useState<number | null>(null);
  const [scrollFrost, setScrollFrost] = useState(0.38);

  const primaryMag = useMagnetic<HTMLAnchorElement>(reducedMotion);
  const secondaryMag = useMagnetic<HTMLAnchorElement>(reducedMotion);

  // Lazy-mount WebGL after window load & idle (deferring on mobile until user intent or post-load settle)
  // so the matched SVG specimen paints immediately with zero TBT/CLS.
  useEffect(() => {
    if (reducedMotion) return;
    let cancelled = false;
    let mounted = false;
    let idleId: number | null = null;
    let timerId: number | null = null;

    const w = window as unknown as {
      requestIdleCallback?: (cb: () => void, opts?: { timeout: number }) => number;
      cancelIdleCallback?: (id: number) => void;
    };

    const cleanupIntent = () => {
      window.removeEventListener('pointerdown', onIntent);
      window.removeEventListener('touchstart', onIntent);
      window.removeEventListener('scroll', onIntent);
      window.removeEventListener('keydown', onIntent);
    };

    const enable = () => {
      idleId = null;
      timerId = null;
      if (cancelled || mounted) return;
      mounted = true;
      cleanupIntent();
      setMountWebgl(true);
    };

    const scheduleIdleEnable = (timeoutMs: number) => {
      if (cancelled || mounted) return;
      if (typeof w.requestIdleCallback === 'function') {
        idleId = w.requestIdleCallback(enable, { timeout: timeoutMs });
      } else {
        timerId = window.setTimeout(enable, 220);
      }
    };

    function onIntent() {
      if (timerId !== null) {
        window.clearTimeout(timerId);
        timerId = null;
      }
      scheduleIdleEnable(600);
    }

    const onWindowLoad = () => {
      if (cancelled || mounted) return;
      window.requestAnimationFrame(() => {
        window.requestAnimationFrame(() => {
          if (cancelled || mounted) return;
          if (window.innerWidth < 768) {
            window.addEventListener('pointerdown', onIntent, { passive: true, once: true });
            window.addEventListener('touchstart', onIntent, { passive: true, once: true });
            window.addEventListener('scroll', onIntent, { passive: true, once: true });
            window.addEventListener('keydown', onIntent, { passive: true, once: true });
            timerId = window.setTimeout(() => scheduleIdleEnable(600), 1000);
          } else {
            scheduleIdleEnable(650);
          }
        });
      });
    };

    if (document.readyState === 'complete') {
      onWindowLoad();
    } else {
      window.addEventListener('load', onWindowLoad, { once: true });
    }

    return () => {
      cancelled = true;
      cleanupIntent();
      window.removeEventListener('load', onWindowLoad);
      if (timerId !== null) window.clearTimeout(timerId);
      if (idleId !== null) w.cancelIdleCallback?.(idleId);
    };
  }, [reducedMotion]);

  // Scrub frost smoothly as the visitor scrolls through the hero plate:
  // margin crystallization (0.38) -> deep freeze (0.95) -> partial thaw (0.50).
  useEffect(() => {
    if (reducedMotion || manualFrost !== null) return;
    let rafId = 0;

    const update = () => {
      rafId = 0;
      const h = Math.max(1, window.innerHeight);
      const p = Math.max(0, Math.min(1, window.scrollY / (h * 0.9)));
      const frost = p < 0.72 ? 0.38 + (p / 0.72) * 0.57 : 0.95 - ((p - 0.72) / 0.28) * 0.45;
      // Rounded so React re-renders only when the visible frost level changes (≈1% steps),
      // not on every scroll frame; past the hero the value stays constant and nothing re-renders.
      setScrollFrost(Math.round(frost * 100) / 100);
    };

    const onScroll = () => {
      if (!rafId) rafId = window.requestAnimationFrame(update);
    };

    update();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
      window.removeEventListener('scroll', onScroll);
    };
  }, [reducedMotion, manualFrost]);

  const handleWebglFailed = useCallback(() => {
    setWebglFailed(true);
    setWebglReady(false);
  }, []);
  const handleWebglReady = useCallback(() => setWebglReady(true), []);
  const handleContextLost = useCallback(() => {
    setWebglReady(false);
    setContextLost(true);
  }, []);

  // After a lost context, start a new canvas as soon as the page is visible again (at most 5 times).
  useEffect(() => {
    if (!contextLost || canvasKey >= 5) return;
    let timer = 0;
    const retry = () => {
      if (document.hidden) return;
      timer = window.setTimeout(() => {
        setContextLost(false);
        setCanvasKey((k) => k + 1);
      }, 300);
    };
    retry();
    document.addEventListener('visibilitychange', retry);
    return () => {
      document.removeEventListener('visibilitychange', retry);
      window.clearTimeout(timer);
    };
  }, [contextLost, canvasKey]);

  const showStaticLeaf = !mountWebgl || !webglReady || webglFailed || reducedMotion;

  const frostLevel = reducedMotion ? 0.45 : manualFrost !== null ? manualFrost : scrollFrost;
  const frostPct = Math.round(frostLevel * 100);

  return (
    <section
      id="top"
      className={`hero slide-section ${isActiveSlide ? 'is-active-slide' : ''}`}
      aria-labelledby="hero-heading"
    >
      <div className="container hero-plate">
        <div className="hero-plate-field">
          <div className="hero-headline-block">
            <h1 id="hero-heading" className="hero-title">
              Fine-tuning can silently freeze. We&nbsp;measured&nbsp;it.
            </h1>
          </div>

          <div className="hero-specimen-wrap">
            <div className="hero-leaf-stage">
              {showStaticLeaf && (
                <svg
                  viewBox="0 0 480 560"
                  fill="none"
                  className="hero-static-leaf"
                  aria-hidden="true"
                >
                  {/* Matched lanceolate specimen silhouette for reduced-motion & pre-WebGL paint */}
                  <path
                    d="M286 58 C334 128, 354 226, 326 322 C300 402, 250 442, 212 452 C176 434, 146 376, 152 292 C158 202, 212 114, 286 58 Z"
                    fill="var(--leaf-soft)"
                    stroke="var(--frost)"
                    strokeWidth="1.5"
                  />
                  {/* Inner living chlorophyll core */}
                  <path
                    d="M280 94 C316 150, 328 228, 304 310 C282 372, 244 410, 216 422 C188 404, 170 360, 174 292 C178 218, 222 142, 280 94 Z"
                    fill="var(--leaf)"
                    fillOpacity="0.24"
                    stroke="var(--leaf)"
                    strokeWidth="1"
                    strokeOpacity="0.65"
                  />
                  {/* Petiole stem & central midrib */}
                  <path
                    d="M192 512 C202 478, 212 448, 218 418 C234 342, 254 232, 284 70"
                    stroke="var(--leaf)"
                    strokeWidth="2.2"
                    strokeLinecap="round"
                  />
                  {/* Symmetrical lateral veins */}
                  <path
                    d="M224 380 C198 364, 180 344, 166 320
                       M234 334 C202 314, 182 288, 168 258
                       M246 282 C216 262, 198 236, 186 204
                       M258 226 C236 208, 222 186, 214 158
                       M228 374 C260 370, 286 356, 306 334
                       M238 328 C274 322, 304 302, 324 276
                       M248 276 C284 268, 312 248, 330 220
                       M260 220 C290 210, 312 192, 326 164"
                    stroke="var(--leaf)"
                    strokeWidth="1.2"
                    strokeLinecap="round"
                    opacity="0.72"
                  />
                  {/* Frosted margin facets along upper-right and outer edge */}
                  <path
                    d="M286 58 L302 98 L322 132 L310 172 L338 206 L318 250 M322 132 L300 144 L310 172 M168 258 L152 290 L170 328"
                    stroke="var(--frost)"
                    strokeWidth="0.9"
                    strokeOpacity="0.62"
                  />
                </svg>
              )}

              {mountWebgl && !webglFailed && !contextLost && !reducedMotion && (
                <Suspense fallback={null}>
                  <FreezingLeafCanvas
                    key={canvasKey}
                    onContextLost={handleContextLost}
                    frostLevel={frostLevel}
                    theme={theme}
                    reducedMotion={reducedMotion}
                    onWebglFailed={handleWebglFailed}
                    onReady={handleWebglReady}
                  />
                </Suspense>
              )}
            </div>

            <ul className="hero-annotations" aria-label="Specimen measurements">
              <li className="hero-annotation hero-annotation--frost">
                <svg
                  className="hero-leader hero-leader--right"
                  viewBox="0 0 108 28"
                  fill="none"
                  aria-hidden="true"
                >
                  <circle cx="5" cy="22" r="4.5" stroke="var(--frost)" strokeWidth="1" opacity="0.55" />
                  <circle cx="5" cy="22" r="2" fill="var(--frost)" />
                  <path d="M8 19 L24 6 L108 6" stroke="var(--frost)" strokeWidth="1" />
                </svg>
                <div className="hero-ann-copy">
                  <span className="hero-ann-value hero-ann-value--frost mono tabular">
                    {formatPercent(threeSeeds.bf16_rtn.updates_lost_backbone, 1)} of updates frozen
                  </span>
                  <span className="hero-ann-meta mono">
                    pure-bf16 RTN backbone
                  </span>
                </div>
              </li>

              <li className="hero-annotation hero-annotation--f1">
                <svg
                  className="hero-leader hero-leader--midleft"
                  viewBox="0 0 216 20"
                  fill="none"
                  aria-hidden="true"
                >
                  <path d="M0 10 L208 10" stroke="var(--leaf)" strokeWidth="1" />
                  <circle cx="211" cy="10" r="4.5" stroke="var(--leaf)" strokeWidth="1" opacity="0.55" />
                  <circle cx="211" cy="10" r="2" fill="var(--leaf)" />
                </svg>
                <div className="hero-ann-copy">
                  <span className="hero-ann-value hero-ann-value--leaf mono tabular">
                    {formatScore(finalModel.val_macro_f1_mean, 3)} ±{' '}
                    {formatScore(finalModel.val_macro_f1_std, 3)} macro-F1
                  </span>
                  <span className="hero-ann-meta mono">
                    {finalModel.seeds.length} seeds, {dataset.val_images.toLocaleString()} val images
                  </span>
                </div>
              </li>

              <li className="hero-annotation hero-annotation--classes">
                <svg
                  className="hero-leader hero-leader--lowleft"
                  viewBox="0 0 148 28"
                  fill="none"
                  aria-hidden="true"
                >
                  <path d="M0 22 L124 22 L140 6" stroke="var(--ink-muted)" strokeWidth="1" />
                  <circle cx="143" cy="5" r="4.5" stroke="var(--ink-muted)" strokeWidth="1" opacity="0.55" />
                  <circle cx="143" cy="5" r="2" fill="var(--ink)" />
                </svg>
                <div className="hero-ann-copy">
                  <span className="hero-ann-value mono tabular">
                    {dataset.classes} classes
                  </span>
                  <span className="hero-ann-meta mono">
                    {dataset.image_size}×{dataset.image_size} RGB, ResNet-50
                  </span>
                </div>
              </li>
            </ul>
          </div>

          <div className="hero-body-block">
            <p className="hero-subtitle">
              FrostLeaf identifies {dataset.classes} crop diseases from a single leaf photo — and
              shows why pure-<span className="mono">bf16</span> weight storage
              silently discards {formatPercent(threeSeeds.bf16_rtn.updates_lost_backbone, 1)} of
              fine-tuning updates until stochastic rounding thaws them back to life.
            </p>

            <div className="hero-actions">
              <a
                ref={primaryMag.ref}
                onMouseMove={primaryMag.onMouseMove}
                onMouseLeave={primaryMag.onMouseLeave}
                href="#demo"
                className="btn btn--primary"
                onClick={(e) => {
                  if (isPresenting) {
                    e.preventDefault();
                    onJumpTo('demo');
                  }
                }}
              >
                Try the model
              </a>
              <a
                ref={secondaryMag.ref}
                onMouseMove={secondaryMag.onMouseMove}
                onMouseLeave={secondaryMag.onMouseLeave}
                href="#simulator"
                className="btn btn--frost"
                onClick={(e) => {
                  if (isPresenting) {
                    e.preventDefault();
                    onJumpTo('simulator');
                  }
                }}
              >
                See the freeze
              </a>
            </div>
          </div>
        </div>

        <div className="hero-plate-footer">
          <p className="hero-plate-caption">
            <em className="hero-plate-num">Plate 1.</em> Leaf under{' '}
            <span className="mono">bf16</span> round-to-nearest, frost = lost updates
          </p>

          <div className="hero-scrubber" aria-label="Leaf crystallization control">
            {!reducedMotion ? (
              <>
                <label htmlFor="hero-frost-slider" className="hero-scrubber-label mono">
                  Crystallize
                </label>
                <input
                  id="hero-frost-slider"
                  type="range"
                  min={0}
                  max={100}
                  value={frostPct}
                  className="hero-scrubber-input"
                  onChange={(e) => setManualFrost(Number(e.target.value) / 100)}
                />
                <span className="hero-scrubber-val mono tabular">{frostPct}%</span>
                {manualFrost !== null && (
                  <button
                    type="button"
                    className="hero-scrubber-reset mono"
                    onClick={() => setManualFrost(null)}
                  >
                    sync scroll
                  </button>
                )}
              </>
            ) : (
              <span className="hero-scrubber-val mono tabular">
                Crystallize {frostPct}% (static)
              </span>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
