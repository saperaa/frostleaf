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
  axisMin: number;
  axisMax: number;
  axisTicks: number[];
  axisLabel: string;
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
    const weakestF1 = Math.min(...Object.values(results.per_class_val_seed42).map((c) => c.f1));

    return [
      {
        id: 'problem',
        num: '01 / 06',
        title: 'The problem and a leak-free dataset',
        body: `Rare crop diseases matter as much as common ones, so model selection uses macro-F1. Because ${dataset.name} often holds several photos of the same physical leaf, we split strictly by leaf ID, removed duplicate file hashes, and held out the official test split (${dataset.val_images.toLocaleString()} validation images across ${dataset.classes} classes, resized to ${dataset.image_size}×${dataset.image_size} RGB).`,
        stageTitle: 'Baselines vs. final validation floor',
        headlineValue: dataset.val_images,
        headlineFormat: 'int',
        headlineSuffix: ' val images',
        headlineTone: 'leaf',
        axisMin: 0.0,
        axisMax: 1.0,
        axisTicks: [0.0, 0.25, 0.5, 0.75, 1.0],
        axisLabel: 'Validation macro-F1 (0.00–1.00)',
        caption: `Leaf-grouped, leak-free validation (${dataset.classes} classes). Pixel-level logistic regression reaches ${formatScore(logreg.val_macro_f1, 3)} macro-F1 above the ${formatScore(maj.val_macro_f1, 3)} majority-class floor.`,
        bars: [
          {
            label: 'Majority class',
            value: maj.val_macro_f1,
            tone: 'muted',
            note: `Acc ${formatPercent(maj.val_accuracy, 1)}`,
          },
          {
            label: 'Logistic regression (32×32)',
            value: logreg.val_macro_f1,
            tone: 'muted',
            note: `Acc ${formatPercent(logreg.val_accuracy, 1)}`,
          },
          {
            label: 'Weakest of 38 classes (seed 42)',
            value: weakestF1,
            tone: 'amber',
            note: 'Per-class floor',
          },
          {
            label: 'Final ResNet-50 (3-seed mean)',
            value: finalModel.val_macro_f1_mean,
            tone: 'leaf',
            note: `Acc ${formatPercent(finalModel.val_accuracy_mean, 1)}`,
          },
        ],
      },
      {
        id: 'abc',
        num: '02 / 06',
        title: 'Three architectures: A vs. B vs. C',
        body: `Model A is a four-block CNN trained from scratch at lr 1e-3 (${formatScore(mA.val_macro_f1, 3)}). Model B freezes an ImageNet ResNet-50 and trains only the ${dataset.classes}-class head (${formatScore(mB.val_macro_f1, 3)}). Model C unfreezes the top convolutional stages (conv5: ${formatScore(mC1.val_macro_f1, 3)}; conv4 + conv5: ${formatScore(mC2.val_macro_f1, 3)}) for fine-tuning.`,
        stageTitle: 'Neural model progression',
        headlineValue: mC2.val_macro_f1,
        headlineFormat: 'score3',
        headlineSuffix: ' macro-F1',
        headlineTone: 'leaf',
        axisMin: 0.6,
        axisMax: 1.0,
        axisTicks: [0.6, 0.7, 0.8, 0.9, 1.0],
        axisLabel: 'Validation macro-F1 (axis 0.60–1.00)',
        caption: `All three neural models beat the ${formatScore(logreg.val_macro_f1, 3)} logistic regression baseline; unfreezing conv4 + conv5 adds +${formatScore(mC2.val_macro_f1 - mB.val_macro_f1, 3)} macro-F1 over frozen features.`,
        bars: [
          {
            label: 'Model A: CNN from scratch',
            value: mA.val_macro_f1,
            tone: 'muted',
            note: `Acc ${formatPercent(mA.val_accuracy, 1)}`,
          },
          {
            label: 'Model B: ResNet-50 frozen',
            value: mB.val_macro_f1,
            tone: 'muted',
            note: `Acc ${formatPercent(mB.val_accuracy, 1)}`,
          },
          {
            label: 'Model C: conv5 fine-tuned',
            value: mC1.val_macro_f1,
            tone: 'leaf',
            note: `Acc ${formatPercent(mC1.val_accuracy, 1)}`,
          },
          {
            label: 'Model C: conv4 + conv5 (Phase 3)',
            value: mC2.val_macro_f1,
            tone: 'leaf',
            note: `Acc ${formatPercent(mC2.val_accuracy, 1)}`,
          },
        ],
      },
      {
        id: 'freeze',
        num: '03 / 06',
        title: `The freeze: bf16 RTN drops Model C to ${formatScore(single.C.bf16_rtn, 3)}`,
        body: `Storing weights in pure bfloat16 keeps only 7 mantissa bits. In our single-seed screen at lr 1e-5, Model C lost ${formatPercent(single.C.updates_lost_rtn_backbone, 1)} of backbone updates (update ratio ${formatScore(single.C.update_ratio_rtn, 3)}) and dropped from ${formatScore(single.C.fp32, 3)} to ${formatScore(single.C.bf16_rtn, 3)}. Model A (trained from scratch at lr 1e-3) was far less affected (${formatPercent(single.A.updates_lost_rtn_backbone, 1)} lost, ${formatScore(single.A.fp32, 3)} to ${formatScore(single.A.bf16_rtn, 3)}).`,
        stageTitle: 'Single-seed screen: Model C vs. Model A',
        headlineValue: single.C.updates_lost_rtn_backbone * 100,
        headlineFormat: 'pct1',
        headlineSuffix: ' updates lost',
        headlineTone: 'frost',
        axisMin: 0.6,
        axisMax: 1.0,
        axisTicks: [0.6, 0.7, 0.8, 0.9, 1.0],
        axisLabel: 'Validation macro-F1 (axis 0.60–1.00)',
        caption: `${single.note}. Pure-bf16 round-to-nearest silently discards almost all fine-tuning updates without raising errors or NaNs.`,
        bars: [
          {
            label: 'Model C (fp32 reference)',
            value: single.C.fp32,
            tone: 'leaf',
            note: '0.0% lost',
          },
          {
            label: 'Model C (bf16 RTN)',
            value: single.C.bf16_rtn,
            tone: 'frost',
            note: `${formatPercent(single.C.updates_lost_rtn_backbone, 1)} lost`,
          },
          {
            label: 'Model A (fp32 reference)',
            value: single.A.fp32,
            tone: 'muted',
            note: 'from scratch',
          },
          {
            label: 'Model A (bf16 RTN)',
            value: single.A.bf16_rtn,
            tone: 'frost',
            note: `${formatPercent(single.A.updates_lost_rtn_backbone, 1)} lost`,
          },
        ],
      },
      {
        id: 'twist',
        num: '04 / 06',
        title: `The twist: with a trained head, the cost is ${formatScore(rtnGap, 3)}`,
        body: `In chapter 3, Model C started with a random head that froze alongside the backbone. Re-running across 3 seeds from Model B's trained weights confirms the freeze mechanism (${formatPercent(three.bf16_rtn.updates_lost_backbone, 1)} of backbone updates lost, update ratio ${formatScore(three.bf16_rtn.update_ratio, 3)}), yet the macro-F1 cost shrinks to ${formatScore(rtnGap, 3)} (${formatScore(three.bf16_rtn.val_macro_f1, 4)} vs. ${formatScore(three.fp32.val_macro_f1, 4)}): round-to-nearest still keeps about two thirds of fine-tuning's gain over Model B while applying under a tenth of the intended update.`,
        stageTitle: '3-seed confirmation from trained Model B',
        headlineValue: rtnGap,
        headlineFormat: 'score3',
        headlineSuffix: ' F1 gap',
        headlineTone: 'frost',
        axisMin: 0.93,
        axisMax: 0.98,
        axisTicks: [0.93, 0.94, 0.95, 0.96, 0.97, 0.98],
        axisLabel: 'Validation macro-F1 (axis 0.93–0.98)',
        caption: `${three.note}. Whiskers show ±1 sample std over seeds 42–44; fine-tuning is throttled rather than stopped once the head is trained.`,
        bars: [
          {
            label: 'Model B (frozen start)',
            value: mB.val_macro_f1,
            tone: 'muted',
            note: 'starting weights',
          },
          {
            label: 'Model C — bf16 RTN (3 seeds)',
            value: three.bf16_rtn.val_macro_f1,
            std: three.bf16_rtn.std,
            tone: 'frost',
            note: `${formatPercent(three.bf16_rtn.updates_lost_backbone, 1)} lost, ratio ${formatScore(three.bf16_rtn.update_ratio, 3)}`,
          },
          {
            label: 'Model C — fp32 (3 seeds)',
            value: three.fp32.val_macro_f1,
            std: three.fp32.std,
            tone: 'leaf',
            note: `0.0% lost, ratio ${formatScore(three.fp32.update_ratio, 3)}`,
          },
        ],
      },
      {
        id: 'fix',
        num: '05 / 06',
        title: 'The fix: stochastic rounding matches fp32',
        body: `Instead of always snapping small updates back to zero, stochastic rounding jumps to the next bf16 grid value with probability equal to the discarded fraction. Each step still leaves ${formatPercent(three.bf16_sr.updates_lost_backbone, 1)} of backbone weights unchanged, yet the expected update ratio is ${formatScore(three.bf16_sr.update_ratio, 3)}. Across 3 seeds from Model B, bf16 SR reaches ${formatScore(three.bf16_sr.val_macro_f1, 4)} ± ${formatScore(three.bf16_sr.std, 4)} — matching fp32 (${formatScore(three.fp32.val_macro_f1, 4)} ± ${formatScore(three.fp32.std, 4)}) at the same 16-bit weight storage cost.`,
        stageTitle: '3-seed precision comparison (from Model B)',
        headlineValue: three.bf16_sr.val_macro_f1,
        headlineFormat: 'score4',
        headlineSuffix: ' bf16 SR F1',
        headlineTone: 'leaf',
        axisMin: 0.93,
        axisMax: 0.98,
        axisTicks: [0.93, 0.94, 0.95, 0.96, 0.97, 0.98],
        axisLabel: 'Validation macro-F1 (axis 0.93–0.98)',
        caption: `All four bars share the 0.93–0.98 axis and start from Model B. Stochastic rounding also matched fp32 in the earlier random-head single-seed screen (${formatScore(single.C.bf16_sr, 3)} vs. ${formatScore(single.C.fp32, 3)}).`,
        bars: [
          {
            label: 'Model B (frozen start)',
            value: mB.val_macro_f1,
            tone: 'muted',
            note: 'starting weights',
          },
          {
            label: 'Model C — bf16 RTN (3 seeds)',
            value: three.bf16_rtn.val_macro_f1,
            std: three.bf16_rtn.std,
            tone: 'frost',
            note: `ratio ${formatScore(three.bf16_rtn.update_ratio, 3)}`,
          },
          {
            label: 'Model C — bf16 SR (3 seeds)',
            value: three.bf16_sr.val_macro_f1,
            std: three.bf16_sr.std,
            tone: 'leaf',
            note: `ratio ${formatScore(three.bf16_sr.update_ratio, 3)}`,
          },
          {
            label: 'Model C — fp32 (3 seeds)',
            value: three.fp32.val_macro_f1,
            std: three.fp32.std,
            tone: 'leaf',
            note: `ratio ${formatScore(three.fp32.update_ratio, 3)}`,
          },
        ],
      },
      {
        id: 'final',
        num: '06 / 06',
        title: 'The final deployed model',
        body: `Our final recipe (${finalModel.name}, ${finalModel.config}) reaches ${formatScore(finalModel.val_macro_f1_mean, 4)} ± ${formatScore(finalModel.val_macro_f1_std, 4)} validation macro-F1 (${formatPercent(finalModel.val_accuracy_mean, 2)} ± ${(finalModel.val_accuracy_std * 100).toFixed(2)}% accuracy) across ${finalModel.seeds.length} seeds. The live demo runs ${finalModel.website_model}.`,
        stageTitle: 'Final 3-seed validation runs',
        headlineValue: finalModel.val_macro_f1_mean,
        headlineFormat: 'score4',
        headlineSuffix: ` ± ${formatScore(finalModel.val_macro_f1_std, 4)}`,
        headlineTone: 'leaf',
        axisMin: 0.96,
        axisMax: 1.0,
        axisTicks: [0.96, 0.97, 0.98, 0.99, 1.0],
        axisLabel: 'Validation macro-F1 (axis 0.96–1.00)',
        caption: `${finalModel.name} (${finalModel.config}). All four bars share the 0.96–1.00 axis.`,
        bars: [
          ...finalModel.seeds.map((s) => ({
            label: `Seed ${s.seed} (${s.epochs} epochs)`,
            value: s.val_macro_f1,
            tone: 'leaf' as const,
            note: `Acc ${formatPercent(s.val_accuracy, 2)}`,
          })),
          {
            label: '3-seed mean ± std',
            value: finalModel.val_macro_f1_mean,
            std: finalModel.val_macro_f1_std,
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
  // Count up only between headlines of the same quantity (same format and label). Across
  // quantities (e.g. 8,659 images -> 0.972 macro-F1, or an F1 score -> an F1 gap) the
  // in-between values are meaningless, so the headline jumps to the new number.
  const unitOf = (step: { headlineFormat: string; headlineSuffix: string }) =>
    `${step.headlineFormat}|${step.headlineSuffix}`;
  const prevUnitRef = useRef(unitOf(current));
  const sameUnit = prevUnitRef.current === unitOf(current);
  useEffect(() => {
    prevUnitRef.current = unitOf(current);
  });
  const animatedHeadline = useCountUp(current.headlineValue, !reducedMotion && sameUnit, 420);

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

  // Shared horizontal coordinate system for ALL bars inside the active chapter
  const plotLeft = 6;
  const plotW = 354;
  const rowPitch = 56;
  const topY = 12;
  const barsBottomY = topY + current.bars.length * rowPitch;
  const axisY = barsBottomY + 6;
  const svgHeight = axisY + 38;
  const axisSpan = Math.max(1e-6, current.axisMax - current.axisMin);
  const valToX = (v: number) =>
    plotLeft + Math.max(0, Math.min(1, (v - current.axisMin) / axisSpan)) * plotW;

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
                viewBox={`0 0 548 ${svgHeight}`}
                role="img"
                aria-label={`${current.stageTitle} (${current.axisLabel}): ${current.bars.map((b) => `${b.label} ${b.value}`).join(', ')}`}
                style={{ width: '100%', height: 'auto' }}
              >
                {/* Shared vertical gridlines & axis ticks */}
                {current.axisTicks.map((tick, tIdx) => {
                  const x = valToX(tick);
                  const isFirst = tIdx === 0;
                  return (
                    <g key={tick}>
                      <line
                        x1={x}
                        y1={topY}
                        x2={x}
                        y2={axisY}
                        stroke={isFirst ? 'var(--border-strong)' : 'var(--border)'}
                        strokeDasharray={isFirst ? undefined : '2 3'}
                        strokeWidth="1"
                      />
                      <text
                        x={x}
                        y={axisY + 15}
                        textAnchor={isFirst ? 'start' : tIdx === current.axisTicks.length - 1 ? 'end' : 'middle'}
                        fontSize="11"
                        fill="var(--ink-muted)"
                        fontFamily="IBM Plex Sans, sans-serif"
                        style={{ fontVariantNumeric: 'tabular-nums' }}
                      >
                        {tick.toFixed(2)}
                      </text>
                    </g>
                  );
                })}
                <line
                  x1={plotLeft}
                  y1={axisY}
                  x2={plotLeft + plotW}
                  y2={axisY}
                  stroke="var(--border-strong)"
                  strokeWidth="1"
                />
                <text
                  x={plotLeft}
                  y={axisY + 32}
                  fontSize="11"
                  fill="var(--ink-muted)"
                  fontFamily="IBM Plex Sans, sans-serif"
                >
                  {current.axisLabel}
                </text>

                {current.bars.map((bar, idx) => {
                  const y = topY + idx * rowPitch;
                  const barEnd = valToX(bar.value);
                  const barW = Math.max(3, barEnd - plotLeft);
                  const col = barColor(bar.tone);

                  const loX = bar.std ? valToX(bar.value - bar.std) : 0;
                  const hiX = bar.std ? valToX(bar.value + bar.std) : 0;

                  return (
                    <g key={`${current.id}-${bar.label}`}>
                      <text
                        x={plotLeft}
                        y={y + 13}
                        fontSize="12.5"
                        fontWeight="500"
                        fill="var(--ink)"
                        fontFamily="IBM Plex Sans, sans-serif"
                      >
                        {bar.label}
                      </text>
                      <text
                        x="544"
                        y={y + 13}
                        textAnchor="end"
                        fontSize="11.5"
                        fill="var(--ink-muted)"
                        fontFamily="IBM Plex Sans, sans-serif"
                        style={{ fontVariantNumeric: 'tabular-nums' }}
                      >
                        {bar.note}
                      </text>

                      {/* Background track spanning shared axis */}
                      <rect
                        x={plotLeft}
                        y={y + 21}
                        width={plotW}
                        height="16"
                        rx="3"
                        fill="var(--bar-track)"
                      />

                      {/* Animated bar strictly on shared axis */}
                      <rect
                        className="morph-bar"
                        x={plotLeft}
                        y={y + 21}
                        width={barW}
                        height="16"
                        rx="3"
                        fill={col}
                      />

                      {/* Optional ±1 std whisker on exact same shared axis */}
                      {bar.std && hiX - loX > 1.5 && (
                        <g>
                          <line
                            x1={loX}
                            y1={y + 29}
                            x2={hiX}
                            y2={y + 29}
                            stroke="var(--ink)"
                            strokeWidth="2"
                          />
                          <line
                            x1={loX}
                            y1={y + 24}
                            x2={loX}
                            y2={y + 34}
                            stroke="var(--ink)"
                            strokeWidth="1.8"
                          />
                          <line
                            x1={hiX}
                            y1={y + 24}
                            x2={hiX}
                            y2={y + 34}
                            stroke="var(--ink)"
                            strokeWidth="1.8"
                          />
                        </g>
                      )}

                      <text
                        x={plotLeft + plotW + 12}
                        y={y + 34}
                        fontSize="13"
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
