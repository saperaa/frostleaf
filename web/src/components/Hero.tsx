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
  const [webglFailed, setWebglFailed] = useState(false);
  const [manualFrost, setManualFrost] = useState<number | null>(null);
  const [scrollFrost, setScrollFrost] = useState(0.24);

  const primaryMag = useMagnetic<HTMLAnchorElement>(reducedMotion);
  const secondaryMag = useMagnetic<HTMLAnchorElement>(reducedMotion);

  // Lazy-mount WebGL after initial paint so LCP and Lighthouse performance stay fast.
  useEffect(() => {
    if (reducedMotion) return;
    let cancelled = false;
    const enable = () => {
      if (!cancelled) setMountWebgl(true);
    };
    const w = window as unknown as {
      requestIdleCallback?: (cb: () => void, opts?: { timeout: number }) => number;
      cancelIdleCallback?: (id: number) => void;
    };
    if (typeof w.requestIdleCallback === 'function') {
      const id = w.requestIdleCallback(enable, { timeout: 650 });
      return () => {
        cancelled = true;
        w.cancelIdleCallback?.(id);
      };
    }
    const timer = window.setTimeout(enable, 220);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [reducedMotion]);

  // Scrub frost smoothly as the visitor scrolls through the hero:
  // alive (0.14) -> deep freeze (0.94) -> partial thaw (0.48) toward the bottom.
  useEffect(() => {
    if (reducedMotion || manualFrost !== null) return;
    let rafId = 0;

    const update = () => {
      rafId = 0;
      const h = Math.max(1, window.innerHeight);
      const p = Math.max(0, Math.min(1, window.scrollY / (h * 0.9)));
      const frost = p < 0.72 ? 0.16 + (p / 0.72) * 0.8 : 0.96 - ((p - 0.72) / 0.28) * 0.48;
      setScrollFrost(frost);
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

  const handleWebglFailed = useCallback(() => setWebglFailed(true), []);

  const frostLevel = reducedMotion ? 0.45 : manualFrost !== null ? manualFrost : scrollFrost;
  const frostPct = Math.round(frostLevel * 100);
  const phaseLabel =
    frostLevel < 0.34
      ? 'Active learning (fp32 / SR)'
      : frostLevel < 0.72
        ? 'Crystallizing (bf16 RTN)'
        : 'Weights frozen (97.0% lost)';

  return (
    <section
      id="top"
      className={`hero slide-section ${isActiveSlide ? 'is-active-slide' : ''}`}
      aria-labelledby="hero-heading"
    >
      {/* Background visual layer: static botanical fallback + lazy WebGL freezing leaf */}
      <div className="hero-canvas-layer">
        {(!mountWebgl || webglFailed || reducedMotion) && (
          <svg
            viewBox="0 0 420 520"
            fill="none"
            className="hero-static-leaf"
            aria-hidden="true"
          >
            <defs>
              <linearGradient id="static-frost-leaf" x1="0" y1="0" x2="1" y2="1">
                <stop offset="0%" stopColor="var(--leaf)" stopOpacity="0.45" />
                <stop offset="58%" stopColor="var(--frost)" stopOpacity="0.32" />
                <stop offset="100%" stopColor="var(--frost)" stopOpacity="0.65" />
              </linearGradient>
            </defs>
            <path
              d="M96 444C98 258 176 106 346 64C344 252 256 410 96 444Z"
              fill="url(#static-frost-leaf)"
              stroke="var(--frost)"
              strokeWidth="2"
            />
            <path
              d="M72 478C144 388 232 254 334 80"
              stroke="var(--leaf)"
              strokeWidth="2.8"
              strokeLinecap="round"
            />
            <path
              d="M152 372C156 298 184 242 222 192M194 316C202 250 232 198 274 150M166 354C224 342 268 310 304 268M210 294C254 278 292 246 318 204"
              stroke="var(--frost)"
              strokeWidth="1.4"
              strokeLinecap="round"
              opacity="0.78"
            />
          </svg>
        )}

        {mountWebgl && !webglFailed && !reducedMotion && (
          <Suspense fallback={null}>
            <FreezingLeafCanvas
              frostLevel={frostLevel}
              theme={theme}
              reducedMotion={reducedMotion}
              onWebglFailed={handleWebglFailed}
            />
          </Suspense>
        )}
      </div>

      <div className="hero-scrim" aria-hidden="true" />

      <div className="container hero-inner">
        <div>
          <p className="hero-course">
            AIE231 Neural Networks, Alamein International University
          </p>
          <h1 id="hero-heading" className="hero-title">
            Fine-tuning can silently freeze. We measured it.
          </h1>
          <p className="hero-subtitle">
            FrostLeaf identifies {dataset.classes} crop diseases from a single leaf photo right in
            your browser — and shows why pure-<span className="mono">bf16</span> weight storage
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

          <div className="hero-metrics" aria-label="Headline validation numbers">
            <div>
              <span className="hero-stat-value tabular">
                {formatScore(finalModel.val_macro_f1_mean, 3)} ±{' '}
                {formatScore(finalModel.val_macro_f1_std, 3)}
              </span>
              <span className="hero-stat-label">
                Val macro-F1 ({finalModel.seeds.length} seeds, {dataset.val_images.toLocaleString()}{' '}
                val images)
              </span>
            </div>
            <div>
              <span className="hero-stat-value hero-stat-value--frost tabular">
                {formatPercent(threeSeeds.bf16_rtn.updates_lost_backbone, 1)}
              </span>
              <span className="hero-stat-label">
                Backbone updates lost in pure-<span className="mono">bf16</span> RTN
              </span>
            </div>
            <div>
              <span className="hero-stat-value tabular">{dataset.classes} classes</span>
              <span className="hero-stat-label">
                {dataset.image_size}×{dataset.image_size} RGB, on-device WebGL
              </span>
            </div>
          </div>
        </div>

        <aside className="hero-frost-hud" aria-label="Freezing leaf shader control">
          <div className="hero-frost-row">
            <strong style={{ color: 'var(--ink)' }}>{phaseLabel}</strong>
            <span className="mono tabular" style={{ color: 'var(--frost)' }}>
              {frostPct}% frost
            </span>
          </div>
          <div className="hero-frost-bar" aria-hidden="true">
            <div className="hero-frost-bar-fill" style={{ width: `${frostPct}%` }} />
          </div>

          {!reducedMotion && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
              <label htmlFor="hero-frost-slider" className="sr-only">
                Scrub frost level on the leaf visualization
              </label>
              <input
                id="hero-frost-slider"
                type="range"
                min={0}
                max={100}
                value={frostPct}
                className="sim-slider"
                onChange={(e) => setManualFrost(Number(e.target.value) / 100)}
              />
              <div className="hero-frost-legend">
                <span>Green: learning</span>
                {manualFrost !== null ? (
                  <button
                    type="button"
                    style={{
                      background: 'none',
                      border: 0,
                      padding: 0,
                      color: 'var(--frost)',
                      cursor: 'pointer',
                      textDecoration: 'underline',
                      fontSize: '0.78rem',
                    }}
                    onClick={() => setManualFrost(null)}
                  >
                    Sync to scroll
                  </button>
                ) : (
                  <span>Scroll to freeze</span>
                )}
                <span>Frost: frozen</span>
              </div>
            </div>
          )}
        </aside>
      </div>
    </section>
  );
}
