import { useEffect, useMemo, useRef, useState } from 'react';
import type { ResultsData } from '../types';
import { formatPercent, formatScore } from '../lib/labels';
import { useCountUp } from '../hooks/useMotion';

interface ResearchStoryProps {
  results: ResultsData;
  reducedMotion: boolean;
  isPresenting: boolean;
  isActiveSlide: boolean;
}

interface MorphBarItem {
  label: string;
  value: number;
  maxScale: number;
  minScale: number;
  tone: 'leaf' | 'frost' | 'muted' | 'amber';
  note: string;
  std?: number;
}

interface StoryStepSpec {
  id: string;
  num: string;
  title: string;
  body: string;
  stageTitle: string;
  headlineValue: number;
  headlineFormat: 'score3' | 'score4' | 'pct1' | 'int';
  headlineSuffix: string;
  headlineTone: 'leaf' | 'frost';
  caption: string;
  bars: MorphBarItem[];
}

export function ResearchStorySection({
  results,
  reducedMotion,
  isPresenting,
  isActiveSlide,
}: ResearchStoryProps) {
  const [activeStep, setActiveStep] = useState(0);
  const stepRefs = useRef<Array<HTMLButtonElement | null>>([]);

  const steps: StoryStepSpec[] = useMemo(() => {
    const {
      dataset,
      models_vs_baselines: rows,
      bf16_single_seed: single,
      bf16_three_seeds_from_B: three,
      final_model: finalModel,
    } = results;

    const maj = rows[0];
    const logreg = rows[1];
    const mA = rows[2];
    const mB = rows[3];
    const mC1 = rows[4];
    const mC2 = rows[5];
    const rtnGap = three.fp32.val_macro_f1 - three.bf16_rtn.val_macro_f1;

    return [
      {
        id: 'problem',
        num: '01 / 06',
        title: 'The problem and a leak-free dataset',
        body: `A wrong diagnosis costs a crop, and rare diseases matter as much as common ones — so every decision uses macro-F1. Because ${dataset.name} often holds multiple photos of the same physical leaf, we split strictly by leaf ID, removed duplicate file hashes, and held out the official test set (${dataset.val_images.toLocaleString()} validation leaves across ${dataset.classes} classes, resized to ${dataset.image_size}×${dataset.image_size} RGB).`,
        stageTitle: 'Baselines vs. validation scale',
        headlineValue: dataset.val_images,
        headlineFormat: 'int',
        headlineSuffix: ' val leaves',
        headlineTone: 'leaf',
        caption: `Leaf-grouped leak-free validation (${dataset.classes} classes). Even pixel-level logistic regression reaches ${formatScore(logreg.val_macro_f1, 3)} macro-F1, setting our classical floor above majority-class guessing (${formatScore(maj.val_macro_f1, 3)}).`,
        bars: [
          {
            label: 'Majority class floor',
            value: maj.val_macro_f1,
            minScale: 0,
            maxScale: 1,
            tone: 'muted',
            note: `Acc ${formatPercent(maj.val_accuracy, 1)}`,
          },
          {
            label: 'Logistic regression (32×32)',
            value: logreg.val_macro_f1,
            minScale: 0,
            maxScale: 1,
            tone: 'muted',
            note: `Acc ${formatPercent(logreg.val_accuracy, 1)}`,
          },
          {
            label: 'Target (ResNet-50 final)',
            value: finalModel.val_macro_f1_mean,
            minScale: 0,
            maxScale: 1,
            tone: 'leaf',
            note: `3-seed mean`,
          },
          {
            label: 'Class balance floor',
            value: Math.min(...Object.values(results.per_class_val_seed42).map((c) => c.f1)),
            minScale: 0,
            maxScale: 1,
            tone: 'amber',
            note: 'Weakest of 38 classes',
          },
        ],
      },
      {
        id: 'abc',
        num: '02 / 06',
        title: 'Three architectures: A vs. B vs. C',
        body: `Model A trains a 4-block CNN from scratch at lr 1e-3 (${formatScore(mA.val_macro_f1, 3)}). Model B freezes an ImageNet ResNet-50 and trains only the 38-class head (${formatScore(mB.val_macro_f1, 3)}). Model C unfreezes the top convolutional stages (conv5: ${formatScore(mC1.val_macro_f1, 3)}; conv4 + conv5: ${formatScore(mC2.val_macro_f1, 3)}) at a small fine-tuning learning rate.`,
        stageTitle: 'Architecture ladder (val macro-F1)',
        headlineValue: mC2.val_macro_f1,
        headlineFormat: 'score3',
        headlineSuffix: ' macro-F1',
        headlineTone: 'leaf',
        caption: 'All three neural models surpass the classical baseline; unfreezing two ResNet-50 stages adds +0.030 macro-F1 over frozen features.',
        bars: [
          {
            label: 'Model A: CNN from scratch',
            value: mA.val_macro_f1,
            minScale: 0.5,
            maxScale: 1,
            tone: 'muted',
            note: 'lr 1e-3, 400k params',
          },
          {
            label: 'Model B: ResNet-50 frozen',
            value: mB.val_macro_f1,
            minScale: 0.5,
            maxScale: 1,
            tone: 'muted',
            note: 'head only trains',
          },
          {
            label: 'Model C: conv5 fine-tuned',
            value: mC1.val_macro_f1,
            minScale: 0.5,
            maxScale: 1,
            tone: 'leaf',
            note: '1 stage unfrozen',
          },
          {
            label: 'Model C: conv4 + conv5',
            value: mC2.val_macro_f1,
            minScale: 0.5,
            maxScale: 1,
            tone: 'leaf',
            note: '2 stages unfrozen',
          },
        ],
      },
      {
        id: 'freeze',
        num: '03 / 06',
        title: 'The freeze: bf16 RTN drops Model C to ' + formatScore(single.C.bf16_rtn, 3),
        body: `Storing weights in pure bfloat16 keeps only 7 mantissa bits. In our single-seed screen at lr 1e-5, Model C lost ${formatPercent(single.C.updates_lost_rtn_backbone, 1)} of backbone updates (update ratio ${formatScore(single.C.update_ratio_rtn, 3)}) and plunged from ${formatScore(single.C.fp32, 3)} to ${formatScore(single.C.bf16_rtn, 3)}. Model A (lr 1e-3) took larger steps and lost far less (${formatPercent(single.A.updates_lost_rtn_backbone, 1)} lost, ${formatScore(single.A.fp32, 3)} → ${formatScore(single.A.bf16_rtn, 3)}).`,
        stageTitle: 'Single-seed screen: Model C vs. Model A',
        headlineValue: single.C.updates_lost_rtn_backbone * 100,
        headlineFormat: 'pct1',
        headlineSuffix: ' updates lost',
        headlineTone: 'frost',
        caption: single.note + '. Pure-bf16 RTN silently discards almost every fine-tuning update with zero errors or NaNs.',
        bars: [
          {
            label: 'Model C (fp32 reference)',
            value: single.C.fp32,
            minScale: 0.65,
            maxScale: 1,
            tone: 'leaf',
            note: '0.0% lost',
          },
          {
            label: 'Model C (bf16 RTN)',
            value: single.C.bf16_rtn,
            minScale: 0.65,
            maxScale: 1,
            tone: 'frost',
            note: `${formatPercent(single.C.updates_lost_rtn_backbone, 1)} lost`,
          },
          {
            label: 'Model A (fp32 reference)',
            value: single.A.fp32,
            minScale: 0.65,
            maxScale: 1,
            tone: 'muted',
            note: 'lr 1e-3 scratch',
          },
          {
            label: 'Model A (bf16 RTN)',
            value: single.A.bf16_rtn,
            minScale: 0.65,
            maxScale: 1,
            tone: 'frost',
            note: `${formatPercent(single.A.updates_lost_rtn_backbone, 1)} lost`,
          },
        ],
      },
      {
        id: 'twist',
        num: '04 / 06',
        title: `The twist: with a trained head, the cost is ${formatScore(rtnGap, 3)}`,
        body: `Honest science requires checking confounds. In step 3, Model C began with a random classifier head that froze alongside the backbone. Re-running across 3 seeds from Model B's trained weights proves the freeze mechanism is real (${formatPercent(three.bf16_rtn.updates_lost_backbone, 1)} of backbone updates lost, ratio ${formatScore(three.bf16_rtn.update_ratio, 3)}), yet the macro-F1 drop shrinks to ${formatScore(rtnGap, 3)} (${formatScore(three.bf16_rtn.val_macro_f1, 4)} vs. ${formatScore(three.fp32.val_macro_f1, 4)}): the largest 3% of updates carry two-thirds of the gain.`,
        stageTitle: '3-seed confirmation from trained Model B',
        headlineValue: rtnGap,
        headlineFormat: 'score3',
        headlineSuffix: ' F1 gap',
        headlineTone: 'frost',
        caption: 'Zoomed axis (0.94–0.98) with ±1 std whiskers over seeds 42–44. Fine-tuning is throttled, not dead, once the head is already trained.',
        bars: [
          {
            label: 'Model B (frozen start)',
            value: mB.val_macro_f1,
            minScale: 0.935,
            maxScale: 0.98,
            tone: 'muted',
            note: 'starting point',
          },
          {
            label: 'Model C — fp32 (3 seeds)',
            value: three.fp32.val_macro_f1,
            std: three.fp32.std,
            minScale: 0.935,
            maxScale: 0.98,
            tone: 'leaf',
            note: 'ratio 1.000',
          },
          {
            label: 'Model C — bf16 RTN (3 seeds)',
            value: three.bf16_rtn.val_macro_f1,
            std: three.bf16_rtn.std,
            minScale: 0.935,
            maxScale: 0.98,
            tone: 'frost',
            note: `${formatPercent(three.bf16_rtn.updates_lost_backbone, 1)} lost`,
          },
          {
            label: 'Model C — bf16 SR (preview)',
            value: three.bf16_sr.val_macro_f1,
            std: three.bf16_sr.std,
            minScale: 0.935,
            maxScale: 0.98,
            tone: 'muted',
            note: 'next step',
          },
        ],
      },
      {
        id: 'fix',
        num: '05 / 06',
        title: 'The fix: stochastic rounding matches fp32',
        body: `Instead of always snapping small updates back to zero, stochastic rounding jumps to the next bf16 grid point with probability |Δw| / ULP. Every single step still leaves ${formatPercent(three.bf16_sr.updates_lost_backbone, 1)} of weights unchanged, yet the expected update ratio is exactly ${formatScore(three.bf16_sr.update_ratio, 3)}. Across 3 seeds, bf16 SR reaches ${formatScore(three.bf16_sr.val_macro_f1, 4)} ± ${formatScore(three.bf16_sr.std, 4)} — indistinguishable from fp32 (${formatScore(three.fp32.val_macro_f1, 4)}) at half the weight storage.`,
        stageTitle: 'Stochastic rounding thaws fine-tuning',
        headlineValue: three.bf16_sr.val_macro_f1,
        headlineFormat: 'score4',
        headlineSuffix: ' bf16 SR F1',
        headlineTone: 'leaf',
        caption: 'Exact same 16-bit weight footprint as bf16 RTN, zero accuracy penalty versus fp32.',
        bars: [
          {
            label: 'bf16 RTN (frozen)',
            value: three.bf16_rtn.val_macro_f1,
            std: three.bf16_rtn.std,
            minScale: 0.935,
            maxScale: 0.98,
            tone: 'frost',
            note: `ratio ${formatScore(three.bf16_rtn.update_ratio, 3)}`,
          },
          {
            label: 'bf16 Stochastic (thawed)',
            value: three.bf16_sr.val_macro_f1,
            std: three.bf16_sr.std,
            minScale: 0.935,
            maxScale: 0.98,
            tone: 'leaf',
            note: `ratio ${formatScore(three.bf16_sr.update_ratio, 3)}`,
          },
          {
            label: 'fp32 reference',
            value: three.fp32.val_macro_f1,
            std: three.fp32.std,
            minScale: 0.935,
            maxScale: 0.98,
            tone: 'leaf',
            note: `ratio ${formatScore(three.fp32.update_ratio, 3)}`,
          },
          {
            label: 'Single-seed C (bf16 SR)',
            value: single.C.bf16_sr,
            minScale: 0.935,
            maxScale: 0.98,
            tone: 'leaf',
            note: 'matches fp32 0.957',
          },
        ],
      },
      {
        id: 'final',
        num: '06 / 06',
        title: 'The final deployed model',
        body: `Combining our ablations — conv4 + conv5 unfrozen, Adam at lr 1e-4, batch 32, balanced class weights, flip + rotate augmentation, and fp32 precision — produces ${formatScore(finalModel.val_macro_f1_mean, 4)} ± ${formatScore(finalModel.val_macro_f1_std, 4)} validation macro-F1 (${formatPercent(finalModel.val_accuracy_mean, 2)} accuracy) across ${finalModel.seeds.length} seeds. Seed ${finalModel.seeds[0]?.seed} is exported as a 23 MB uint8 TensorFlow.js graph model running above in your browser.`,
        stageTitle: 'Final 3-seed validation runs',
        headlineValue: finalModel.val_macro_f1_mean,
        headlineFormat: 'score4',
        headlineSuffix: ` ± ${formatScore(finalModel.val_macro_f1_std, 4)}`,
        headlineTone: 'leaf',
        caption: `${finalModel.name} (${finalModel.config}). Zoomed to 0.96–1.00 across seeds 42, 43, and 44.`,
        bars: [
          ...finalModel.seeds.map((s) => ({
            label: `Seed ${s.seed} (${s.epochs} epochs)`,
            value: s.val_macro_f1,
            minScale: 0.96,
            maxScale: 1.0,
            tone: 'leaf' as const,
            note: `Acc ${formatPercent(s.val_accuracy, 2)}`,
          })),
          {
            label: '3-seed mean ± std',
            value: finalModel.val_macro_f1_mean,
            std: finalModel.val_macro_f1_std,
            minScale: 0.96,
            maxScale: 1.0,
            tone: 'leaf',
            note: `± ${formatScore(finalModel.val_macro_f1_std, 4)}`,
          },
        ],
      },
    ];
  }, [results]);

  // Scroll-driven step activation (disabled under prefers-reduced-motion or presentation mode).
  useEffect(() => {
    if (reducedMotion || isPresenting) return;
    const nodes = stepRefs.current.filter((el): el is HTMLButtonElement => el !== null);
    if (nodes.length === 0 || typeof IntersectionObserver === 'undefined') return;

    const io = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((e) => e.isIntersecting)
          .sort((a, b) => b.intersectionRatio - a.intersectionRatio);
        if (visible[0]) {
          const idx = Number(visible[0].target.getAttribute('data-step-index'));
          if (!Number.isNaN(idx)) setActiveStep(idx);
        }
      },
      { rootMargin: '-32% 0px -44% 0px', threshold: [0.15, 0.5, 0.85] },
    );

    for (const node of nodes) io.observe(node);
    return () => io.disconnect();
  }, [reducedMotion, isPresenting]);

  const current = steps[activeStep] ?? steps[0];
  const animatedHeadline = useCountUp(current.headlineValue, !reducedMotion, 420);

  const formattedHeadline =
    current.headlineFormat === 'int'
      ? Math.round(animatedHeadline).toLocaleString()
      : current.headlineFormat === 'pct1'
        ? `${animatedHeadline.toFixed(1)}%`
        : current.headlineFormat === 'score3'
          ? animatedHeadline.toFixed(3)
          : animatedHeadline.toFixed(4);

  const barColor = (tone: MorphBarItem['tone']) => {
    if (tone === 'leaf') return 'var(--leaf)';
    if (tone === 'frost') return 'var(--frost)';
    if (tone === 'amber') return 'var(--amber)';
    return 'var(--bar-muted)';
  };

  return (
    <section
      id="story"
      className={`section slide-section ${isActiveSlide ? 'is-active-slide' : ''}`}
      aria-labelledby="story-heading"
    >
      <div className="container">
        <div className="section-header">
          <p className="section-kicker">Scroll-told research narrative</p>
          <h2 id="story-heading" className="section-title">
            From leaf split to frozen weights to the final model
          </h2>
          <p className="section-lead">
            Scroll through the six chapters of the study — or click any step — to watch the
            validation metrics morph from classical baselines through the pure-
            <span className="mono">bf16</span> freeze, the trained-head twist, and stochastic
            rounding.
          </p>
        </div>

        <div className="story-grid">
          <div className="story-steps-col" role="list" aria-label="Research story chapters">
            {steps.map((step, idx) => {
              const active = idx === activeStep;
              return (
                <button
                  key={step.id}
                  ref={(el) => {
                    stepRefs.current[idx] = el;
                  }}
                  type="button"
                  role="listitem"
                  data-step-index={idx}
                  aria-current={active ? 'step' : undefined}
                  className={`story-step-card ${active ? 'is-active' : ''}`}
                  onClick={() => setActiveStep(idx)}
                >
                  <span className="story-step-num">{step.num}</span>
                  <h3 className="story-step-title">{step.title}</h3>
                  <p className="story-step-body">{step.body}</p>
                </button>
              );
            })}
          </div>

          <div className="story-sticky-col">
            <figure className="story-stage figure-block" aria-live="polite">
              <div className="story-stage-head">
                <h3 className="story-stage-title">{current.stageTitle}</h3>
                <span
                  className={`story-headline-stat tabular ${
                    current.headlineTone === 'frost' ? 'story-headline-stat--frost' : ''
                  }`}
                >
                  {formattedHeadline}
                  {current.headlineSuffix}
                </span>
              </div>

              <svg
                viewBox="0 0 540 248"
                role="img"
                aria-label={`${current.stageTitle}: ${current.bars.map((b) => `${b.label} ${b.value}`).join(', ')}`}
                style={{ width: '100%', height: 'auto' }}
              >
                {current.bars.map((bar, idx) => {
                  const y = 16 + idx * 56;
                  const frac = Math.max(
                    0.02,
                    Math.min(1, (bar.value - bar.minScale) / Math.max(1e-6, bar.maxScale - bar.minScale)),
                  );
                  const plotW = 350;
                  const barW = frac * plotW;
                  const col = barColor(bar.tone);

                  const stdPx =
                    bar.std && bar.maxScale > bar.minScale
                      ? (bar.std / (bar.maxScale - bar.minScale)) * plotW
                      : 0;

                  return (
                    <g key={idx}>
                      <text
                        x="0"
                        y={y + 12}
                        fontSize="12.5"
                        fontWeight="500"
                        fill="var(--ink)"
                        fontFamily="IBM Plex Sans, sans-serif"
                      >
                        {bar.label}
                      </text>
                      <text
                        x="538"
                        y={y + 12}
                        textAnchor="end"
                        fontSize="12"
                        fill="var(--ink-muted)"
                        fontFamily="IBM Plex Sans, sans-serif"
                        style={{ fontVariantNumeric: 'tabular-nums' }}
                      >
                        {bar.note}
                      </text>

                      {/* Background track */}
                      <rect
                        x="0"
                        y={y + 20}
                        width={plotW}
                        height="16"
                        rx="3"
                        fill="var(--bar-track)"
                      />

                      {/* Animated morphing bar */}
                      <rect
                        className="morph-bar"
                        x="0"
                        y={y + 20}
                        width={barW}
                        height="16"
                        rx="3"
                        fill={col}
                      />

                      {/* Optional ±1 std whisker */}
                      {stdPx > 1.5 && (
                        <g>
                          <line
                            x1={Math.max(0, barW - stdPx)}
                            y1={y + 28}
                            x2={Math.min(plotW, barW + stdPx)}
                            y2={y + 28}
                            stroke="var(--ink)"
                            strokeWidth="2"
                          />
                          <line
                            x1={Math.max(0, barW - stdPx)}
                            y1={y + 23}
                            x2={Math.max(0, barW - stdPx)}
                            y2={y + 33}
                            stroke="var(--ink)"
                            strokeWidth="1.8"
                          />
                          <line
                            x1={Math.min(plotW, barW + stdPx)}
                            y1={y + 23}
                            x2={Math.min(plotW, barW + stdPx)}
                            y2={y + 33}
                            stroke="var(--ink)"
                            strokeWidth="1.8"
                          />
                        </g>
                      )}

                      <text
                        x={plotW + 12}
                        y={y + 33}
                        fontSize="13.5"
                        fontWeight="600"
                        fill={col}
                        fontFamily="IBM Plex Sans, sans-serif"
                        style={{ fontVariantNumeric: 'tabular-nums' }}
                      >
                        {formatScore(bar.value, bar.std ? 4 : 3)}
                        {bar.std ? ` ± ${formatScore(bar.std, 4)}` : ''}
                      </text>
                    </g>
                  );
                })}
              </svg>

              <figcaption className="figure-caption">
                <span className="figure-label">Chapter {activeStep + 1}.</span>
                {current.caption}
              </figcaption>

              <div className="story-pill-nav" role="navigation" aria-label="Jump to research chapter">
                {steps.map((s, idx) => (
                  <button
                    key={s.id}
                    type="button"
                    className="story-pill"
                    aria-current={idx === activeStep ? 'step' : undefined}
                    onClick={() => setActiveStep(idx)}
                  >
                    {idx + 1}. {s.id}
                  </button>
                ))}
              </div>
            </figure>
          </div>
        </div>
      </div>
    </section>
  );
}
