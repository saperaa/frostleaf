import { useEffect, useState } from 'react';
import type { ResultsData } from '../types';
import { formatPercent, formatScore } from '../lib/labels';

interface ResearchFindingProps {
  results: ResultsData;
}

type Regime = 'finetune' | 'scratch';

interface StepSimState {
  step: number;
  fp32Pos: number; // in ULP units starting at 0
  rtnPos: number;
  srPos: number;
  srAverageSum: number;
  rtnFrozenSteps: number;
  lastSrJumped: boolean;
  lastRtnSnapped: boolean;
}

// Deterministic low-discrepancy thresholds in (0, 1) so the SR demonstration is smooth and exact in expectation.
const SR_THRESHOLDS = [
  0.71, 0.24, 0.89, 0.11, 0.56, 0.42, 0.93, 0.08, 0.65, 0.31,
  0.78, 0.14, 0.49, 0.84, 0.19, 0.61, 0.05, 0.74, 0.37, 0.91,
  0.16, 0.53, 0.82, 0.09,
];

const MAX_STEPS = 20;

function simulateUpTo(steps: number, regime: Regime): StepSimState {
  // Fine-tuning: update is 0.18 of a bf16 ULP (< 0.5 ULP dead zone -> RTN freezes completely).
  // From scratch: update is 0.72 of a bf16 ULP (> 0.5 ULP -> RTN rounds up to +1 ULP every step).
  const deltaUlp = regime === 'finetune' ? 0.18 : 0.72;
  let fp32Pos = 0;
  let rtnPos = 0;
  let srPos = 0;
  let srAverageSum = 0;
  let rtnFrozenSteps = 0;
  let lastSrJumped = false;
  let lastRtnSnapped = false;

  for (let i = 0; i < steps; i++) {
    fp32Pos += deltaUlp;

    const rtnCandidate = rtnPos + deltaUlp;
    const rtnRounded = Math.round(rtnCandidate);
    if (rtnRounded === rtnPos) {
      rtnFrozenSteps += 1;
      lastRtnSnapped = true;
    } else {
      rtnPos = rtnRounded;
      lastRtnSnapped = false;
    }

    const srCandidate = srPos + deltaUlp;
    const floorVal = Math.floor(srCandidate);
    const frac = srCandidate - floorVal;
    const u = SR_THRESHOLDS[i % SR_THRESHOLDS.length];
    if (u < frac) {
      srPos = floorVal + 1;
      lastSrJumped = true;
    } else {
      srPos = floorVal;
      lastSrJumped = false;
    }
    srAverageSum += srPos;
  }

  return {
    step: steps,
    fp32Pos,
    rtnPos,
    srPos,
    srAverageSum,
    rtnFrozenSteps,
    lastSrJumped,
    lastRtnSnapped,
  };
}

function Bf16Explainer() {
  const [regime, setRegime] = useState<Regime>('finetune');
  const [reducedMotion, setReducedMotion] = useState(false);
  const [isPlaying, setIsPlaying] = useState(false);
  const [step, setStep] = useState(10);

  useEffect(() => {
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    const sync = () => {
      setReducedMotion(mq.matches);
      setIsPlaying(!mq.matches);
    };
    sync();
    mq.addEventListener('change', sync);
    return () => mq.removeEventListener('change', sync);
  }, []);

  useEffect(() => {
    if (!isPlaying || reducedMotion) return;
    const timer = window.setInterval(() => {
      setStep((prev) => (prev >= MAX_STEPS ? 1 : prev + 1));
    }, 950);
    return () => window.clearInterval(timer);
  }, [isPlaying, reducedMotion]);

  const sim = simulateUpTo(step, regime);
  const deltaUlp = regime === 'finetune' ? 0.18 : 0.72;
  const maxUlp = regime === 'finetune' ? 4 : 16;

  // Number-line SVG mapping
  const trackLeft = 174;
  const trackRight = 836;
  const trackSpan = trackRight - trackLeft;
  const ulpToX = (u: number) => trackLeft + (Math.min(maxUlp, u) / maxUlp) * trackSpan;

  const tickStep = regime === 'finetune' ? 1 : 2;
  const gridTicks: number[] = [];
  for (let t = 0; t <= maxUlp; t += tickStep) gridTicks.push(t);

  const rtnAttemptX = ulpToX(sim.rtnPos + deltaUlp);
  const rtnFinalX = ulpToX(sim.rtnPos);
  const fp32X = ulpToX(sim.fp32Pos);
  const srX = ulpToX(sim.srPos);
  const deadZoneHalfW = (0.5 / maxUlp) * trackSpan;

  // Representative bf16 bits for w = 0.2500 (sign 0, exp 01111101, mantissa 0000000)
  const signBits = ['0'];
  const expBits = ['0', '1', '1', '1', '1', '1', '0', '1'];
  const manBits = ['0', '0', '0', '0', '0', '0', '0'];

  return (
    <figure className="bf16-stage dark-surface figure-block">
      <div className="bf16-header-row">
        <div>
          <h3 className="bf16-stage-title">
            Interactive weight-update simulator (one scalar weight in{' '}
            <span className="mono">bf16</span>)
          </h3>
        </div>
        <div className="bf16-controls" role="group" aria-label="Simulator controls">
          <button
            type="button"
            className="bf16-btn"
            aria-pressed={regime === 'finetune'}
            onClick={() => {
              setRegime('finetune');
              setStep(1);
            }}
          >
            Fine-tuning (lr 1e-5)
          </button>
          <button
            type="button"
            className="bf16-btn"
            aria-pressed={regime === 'scratch'}
            onClick={() => {
              setRegime('scratch');
              setStep(1);
            }}
          >
            From scratch (lr 1e-3)
          </button>
          <button
            type="button"
            className="bf16-btn"
            onClick={() => setIsPlaying((p) => !p)}
          >
            {isPlaying ? 'Pause' : 'Play'}
          </button>
          <button
            type="button"
            className="bf16-btn"
            onClick={() => {
              setIsPlaying(false);
              setStep((prev) => (prev >= MAX_STEPS ? 1 : prev + 1));
            }}
          >
            Step +1
          </button>
          <button
            type="button"
            className="bf16-btn"
            onClick={() => {
              setStep(0);
              setIsPlaying(false);
            }}
          >
            Reset
          </button>
        </div>
      </div>

      <div className="bf16-bits-bar">
        <span style={{ color: 'var(--ink-on-dark-muted)' }}>
          16-bit layout (<span className="mono">w₀ = 0.2500</span>):
        </span>
        <div className="bit-cells" aria-label="1 sign bit, 8 exponent bits, 7 mantissa bits">
          {signBits.map((b, i) => (
            <span key={`s${i}`} className="bit-cell bit-cell--sign" title="Sign bit">
              {b}
            </span>
          ))}
          {expBits.map((b, i) => (
            <span key={`e${i}`} className="bit-cell bit-cell--exp" title="Exponent bit">
              {b}
            </span>
          ))}
          {manBits.map((b, i) => (
            <span key={`m${i}`} className="bit-cell bit-cell--man" title="Mantissa bit">
              {b}
            </span>
          ))}
        </div>
        <span style={{ color: 'var(--ink-on-dark-muted)' }}>
          Only <strong style={{ color: 'var(--ochre-300)' }}>7 mantissa bits</strong> → next grid
          point is <span className="mono">+0.00195</span> (half-ULP dead zone{' '}
          <span className="mono">±0.00098</span>)
        </span>
      </div>

      <div className="pipeline-svg-wrap">
        <svg
          viewBox="0 0 880 232"
          role="img"
          aria-label={`bfloat16 rounding step ${sim.step}: fp32 target reached ${sim.fp32Pos.toFixed(2)} ULP, bf16 round-to-nearest is at ${sim.rtnPos} ULP, and bf16 stochastic rounding is at ${sim.srPos} ULP.`}
          style={{ width: '100%', minWidth: 580, height: 'auto' }}
        >
          {/* Representable bf16 grid lines */}
          {gridTicks.map((tick) => {
            const x = ulpToX(tick);
            return (
              <g key={tick}>
                <line
                  x1={x}
                  y1={24}
                  x2={x}
                  y2={198}
                  stroke="#284B3A"
                  strokeDasharray={tick === 0 ? undefined : '3 4'}
                  strokeWidth="1"
                />
                <text
                  x={x}
                  y={218}
                  textAnchor="middle"
                  fontSize="11.5"
                  fill="#B4C8BC"
                  fontFamily="IBM Plex Mono, monospace"
                >
                  {tick === 0 ? 'w₀' : `+${tick} ULP`}
                </text>
              </g>
            );
          })}

          {/* Half-ULP rounding dead zone around current RTN grid position */}
          <rect
            x={Math.max(trackLeft, rtnFinalX - deadZoneHalfW)}
            y={82}
            width={
              rtnFinalX === trackLeft
                ? deadZoneHalfW
                : Math.min(trackRight, rtnFinalX + deadZoneHalfW) -
                  Math.max(trackLeft, rtnFinalX - deadZoneHalfW)
            }
            height={44}
            fill="rgba(232, 168, 73, 0.16)"
            stroke="rgba(232, 168, 73, 0.45)"
            strokeDasharray="3 3"
          />

          {/* Track 1: fp32 continuous target */}
          <g>
            <text
              x="16"
              y="52"
              fontSize="13"
              fontWeight="600"
              fill="#F4F6F1"
              fontFamily="IBM Plex Sans, sans-serif"
            >
              fp32 reference
            </text>
            <text
              x="16"
              y="68"
              fontSize="11.5"
              fill="#B4C8BC"
              fontFamily="IBM Plex Sans, sans-serif"
            >
              23 mantissa bits
            </text>
            <line x1={trackLeft} y1={52} x2={trackRight} y2={52} stroke="#284B3A" strokeWidth="2" />
            <line
              x1={trackLeft}
              y1={52}
              x2={fp32X}
              y2={52}
              stroke="#DCE6DF"
              strokeWidth="4"
              strokeLinecap="round"
              style={{ transition: 'all 260ms cubic-bezier(0.22, 1, 0.36, 1)' }}
            />
            <circle
              cx={fp32X}
              cy={52}
              r={7}
              fill="#F4F6F1"
              style={{ transition: 'cx 260ms cubic-bezier(0.22, 1, 0.36, 1)' }}
            />
          </g>

          {/* Track 2: bf16 RTN */}
          <g>
            <text
              x="16"
              y="104"
              fontSize="13"
              fontWeight="600"
              fill="#E8A849"
              fontFamily="IBM Plex Sans, sans-serif"
            >
              bf16 RTN
            </text>
            <text
              x="16"
              y="120"
              fontSize="11.5"
              fill="#B4C8BC"
              fontFamily="IBM Plex Sans, sans-serif"
            >
              {regime === 'finetune' ? 'Snaps back inside ½ ULP' : 'Crosses ½ ULP threshold'}
            </text>
            <line x1={trackLeft} y1={104} x2={trackRight} y2={104} stroke="#284B3A" strokeWidth="2" />
            <line
              x1={trackLeft}
              y1={104}
              x2={rtnFinalX}
              y2={104}
              stroke="#E8A849"
              strokeWidth="4"
              strokeLinecap="round"
            />
            {/* Proposed tiny nudge before rounding */}
            {sim.step > 0 && sim.lastRtnSnapped && (
              <g>
                <line
                  x1={rtnFinalX}
                  y1={104}
                  x2={rtnAttemptX}
                  y2={104}
                  stroke="#E8A849"
                  strokeWidth="2"
                  strokeDasharray="2 2"
                />
                <circle cx={rtnAttemptX} cy={104} r={3.5} fill="none" stroke="#E8A849" strokeWidth="1.5" />
                <text
                  x={rtnAttemptX + 10}
                  y={96}
                  fontSize="11"
                  fill="#E8A849"
                  fontFamily="IBM Plex Sans, sans-serif"
                >
                  update rounded to 0
                </text>
              </g>
            )}
            <circle
              cx={rtnFinalX}
              cy={104}
              r={7.5}
              fill="#E8A849"
              style={{ transition: 'cx 260ms cubic-bezier(0.22, 1, 0.36, 1)' }}
            />
          </g>

          {/* Track 3: bf16 SR */}
          <g>
            <text
              x="16"
              y="162"
              fontSize="13"
              fontWeight="600"
              fill="#7AD6A2"
              fontFamily="IBM Plex Sans, sans-serif"
            >
              bf16 SR
            </text>
            <text
              x="16"
              y="178"
              fontSize="11.5"
              fill="#B4C8BC"
              fontFamily="IBM Plex Sans, sans-serif"
            >
              Hops with prob |Δw|/ULP
            </text>
            <line x1={trackLeft} y1={162} x2={trackRight} y2={162} stroke="#284B3A" strokeWidth="2" />
            <line
              x1={trackLeft}
              y1={162}
              x2={srX}
              y2={162}
              stroke="#7AD6A2"
              strokeWidth="4"
              strokeLinecap="round"
              style={{ transition: 'all 260ms cubic-bezier(0.22, 1, 0.36, 1)' }}
            />
            {/* Vertical alignment reference showing fp32 target on SR track */}
            <line
              x1={fp32X}
              y1={59}
              x2={fp32X}
              y2={174}
              stroke="rgba(244, 246, 241, 0.25)"
              strokeDasharray="2 3"
              strokeWidth="1"
            />
            <circle
              cx={srX}
              cy={162}
              r={7.5}
              fill="#7AD6A2"
              style={{ transition: 'cx 260ms cubic-bezier(0.22, 1, 0.36, 1)' }}
            />
            {sim.step > 0 && sim.lastSrJumped && (
              <text
                x={Math.min(trackRight - 90, srX + 12)}
                y={154}
                fontSize="11"
                fill="#7AD6A2"
                fontFamily="IBM Plex Sans, sans-serif"
              >
                +1 ULP hop
              </text>
            )}
          </g>
        </svg>
      </div>

      <div className="bf16-telemetry tabular">
        <div>
          <span className="telemetry-val">{sim.step} / {MAX_STEPS}</span>
          <span className="telemetry-label">Optimizer steps</span>
        </div>
        <div>
          <span className="telemetry-val">{sim.fp32Pos.toFixed(2)} ULP</span>
          <span className="telemetry-label">fp32 cumulative change</span>
        </div>
        <div>
          <span className="telemetry-val telemetry-val--amber">
            {sim.rtnPos.toFixed(0)} ULP ({sim.step === 0 ? '0%' : `${Math.round((sim.rtnFrozenSteps / sim.step) * 100)}% frozen`})
          </span>
          <span className="telemetry-label">bf16 RTN position</span>
        </div>
        <div>
          <span className="telemetry-val telemetry-val--green">
            {sim.srPos.toFixed(0)} ULP
          </span>
          <span className="telemetry-label">bf16 SR position (tracks fp32)</span>
        </div>
      </div>

      <figcaption className="figure-caption" style={{ color: 'var(--ink-on-dark-muted)' }}>
        <span className="figure-label" style={{ color: 'var(--ink-on-dark)' }}>
          Figure 4.
        </span>
        Why fine-tuning freezes in pure <span className="mono">bf16</span> storage while training
        from scratch largely survives. Toggle between fine-tuning (<span className="mono">lr 1e-5</span>,
        step inside the shaded half-ULP dead zone) and training from scratch (
        <span className="mono">lr 1e-3</span>) to compare round-to-nearest against stochastic
        rounding.
      </figcaption>
    </figure>
  );
}

export function ResearchFindingSection({ results }: ResearchFindingProps) {
  const {
    bf16_single_seed: single,
    bf16_three_seeds_from_B: threeSeeds,
    optimizers_bf16: optimizers,
  } = results;

  const rtnGap = threeSeeds.fp32.val_macro_f1 - threeSeeds.bf16_rtn.val_macro_f1;

  // Single-seed grouped chart data
  const singleModes: Array<{
    key: 'fp32' | 'mixed' | 'bf16_rtn' | 'bf16_sr';
    label: string;
    color: string;
  }> = [
    { key: 'fp32', label: 'fp32', color: '#3B5E4C' },
    { key: 'mixed', label: 'mixed', color: '#7D9688' },
    { key: 'bf16_rtn', label: 'bf16 RTN', color: '#9E3C16' },
    { key: 'bf16_sr', label: 'bf16 SR', color: '#1B6540' },
  ];

  const singleArms: Array<{ key: 'C' | 'A'; label: string; sub: string }> = [
    { key: 'C', label: 'Model C (fine-tuned)', sub: 'random head, lr 1e-5' },
    { key: 'A', label: 'Model A (from scratch)', sub: '4-block CNN, lr 1e-3' },
  ];

  // Three-seed confirmation chart data
  const threeRows: Array<{
    key: 'fp32' | 'bf16_rtn' | 'bf16_sr';
    label: string;
    color: string;
  }> = [
    { key: 'fp32', label: 'fp32', color: '#3B5E4C' },
    { key: 'bf16_rtn', label: 'bf16 RTN', color: '#9E3C16' },
    { key: 'bf16_sr', label: 'bf16 SR', color: '#1B6540' },
  ];

  // Geometry for 3-seed zoomed range [0.94, 0.98]
  const minZoom = 0.94;
  const maxZoom = 0.98;
  const zoomLeft = 86;
  const zoomWidth = 278;
  const zoomValToX = (v: number) =>
    zoomLeft + ((Math.max(minZoom, Math.min(maxZoom, v)) - minZoom) / (maxZoom - minZoom)) * zoomWidth;

  return (
    <section id="finding" className="section section--tint" aria-labelledby="finding-heading">
      <div className="container">
        <div className="section-header">
          <h2 id="finding-heading" className="section-title">
            When fine-tuning silently stops
          </h2>
          <p className="section-lead">
            Storing model weights in <span className="mono">bfloat16</span> cuts memory in half,
            but keeps only about three significant digits. During transfer-learning fine-tuning,
            tiny weight updates fall below half a <span className="mono">bf16</span> step and
            round straight back to zero—quietly stalling the optimizer with no error or NaN.
          </p>
        </div>

        <Bf16Explainer />

        <div className="finding-charts-grid">
          {/* Figure 5a: Single-seed C vs A */}
          <figure className="plate figure-block">
            <h3 className="plate-heading" style={{ marginBottom: 'var(--space-3)' }}>
              Single-seed screen: Model C vs. Model A
            </h3>

            <svg
              viewBox="0 0 470 258"
              role="img"
              aria-label="Grouped bar chart comparing fp32, mixed, bf16 RTN, and bf16 SR validation macro-F1 for Model C and Model A."
              style={{ width: '100%', height: 'auto' }}
            >
              {/* Y gridlines from 0.60 to 1.00 */}
              {[0.6, 0.7, 0.8, 0.9, 1.0].map((v) => {
                const y = 200 - ((v - 0.6) / 0.4) * 168;
                return (
                  <g key={v}>
                    <line x1="48" y1={y} x2="454" y2={y} stroke="#E1E8E2" strokeWidth="1" />
                    <text
                      x="40"
                      y={y + 4}
                      textAnchor="end"
                      fontSize="11"
                      fill="#46584E"
                      fontFamily="IBM Plex Sans, sans-serif"
                    >
                      {v.toFixed(1)}
                    </text>
                  </g>
                );
              })}

              {singleArms.map((arm, armIdx) => {
                const groupX = armIdx === 0 ? 74 : 278;
                const data = single[arm.key];
                return (
                  <g key={arm.key}>
                    {singleModes.map((mode, mIdx) => {
                      const val = data[mode.key];
                      const barH = Math.max(4, ((val - 0.6) / 0.4) * 168);
                      const x = groupX + mIdx * 40;
                      const y = 200 - barH;
                      return (
                        <g key={mode.key}>
                          <rect
                            x={x}
                            y={y}
                            width={30}
                            height={barH}
                            rx={2}
                            fill={mode.color}
                          />
                          <text
                            x={x + 15}
                            y={y - 6}
                            textAnchor="middle"
                            fontSize="10.5"
                            fontWeight={mode.key === 'bf16_rtn' || mode.key === 'bf16_sr' ? '600' : '400'}
                            fill={mode.key === 'bf16_rtn' ? '#9E3C16' : '#13221B'}
                            fontFamily="IBM Plex Sans, sans-serif"
                            style={{ fontVariantNumeric: 'tabular-nums' }}
                          >
                            {formatScore(val, 3)}
                          </text>
                        </g>
                      );
                    })}
                    <text
                      x={groupX + 75}
                      y={222}
                      textAnchor="middle"
                      fontSize="12.5"
                      fontWeight="600"
                      fill="#13221B"
                      fontFamily="IBM Plex Sans, sans-serif"
                    >
                      {arm.label}
                    </text>
                    <text
                      x={groupX + 75}
                      y={238}
                      textAnchor="middle"
                      fontSize="11"
                      fill="#46584E"
                      fontFamily="IBM Plex Sans, sans-serif"
                    >
                      {arm.sub}
                    </text>
                  </g>
                );
              })}

              {/* Legend */}
              {singleModes.map((mode, idx) => (
                <g key={mode.key} transform={`translate(${62 + idx * 96}, 8)`}>
                  <rect width="10" height="10" rx="2" fill={mode.color} />
                  <text
                    x="15"
                    y="9.5"
                    fontSize="11"
                    fill="#33453C"
                    fontFamily="IBM Plex Sans, sans-serif"
                  >
                    {mode.label}
                  </text>
                </g>
              ))}
            </svg>

            <figcaption className="figure-caption">
              <span className="figure-label">Figure 5a.</span>
              {single.note}. In <span className="mono">bf16 RTN</span>, Model C loses{' '}
              {formatPercent(single.C.updates_lost_rtn_backbone, 1)} of backbone updates (update
              ratio {formatScore(single.C.update_ratio_rtn, 3)}) vs.{' '}
              {formatPercent(single.A.updates_lost_rtn_backbone, 1)} for Model A (update ratio{' '}
              {formatScore(single.A.update_ratio_rtn, 2)}).
            </figcaption>
          </figure>

          {/* Figure 5b: 3-seed confirmation from trained Model B */}
          <figure className="plate figure-block">
            <h3 className="plate-heading" style={{ marginBottom: 'var(--space-3)' }}>
              3-seed confirmation (starting from trained Model B)
            </h3>

            <svg
              viewBox="0 0 548 218"
              role="img"
              aria-label="Three-seed validation macro-F1 with standard deviation error bars for fp32, bf16 RTN, and bf16 SR starting from Model B."
              style={{ width: '100%', height: 'auto' }}
            >
              {[0.94, 0.95, 0.96, 0.97, 0.98].map((tick) => {
                const x = zoomValToX(tick);
                return (
                  <g key={tick}>
                    <line x1={x} y1={16} x2={x} y2={176} stroke="#E1E8E2" strokeWidth="1" />
                    <text
                      x={x}
                      y={196}
                      textAnchor="middle"
                      fontSize="11"
                      fill="#46584E"
                      fontFamily="IBM Plex Sans, sans-serif"
                    >
                      {tick.toFixed(2)}
                    </text>
                  </g>
                );
              })}

              {threeRows.map((row, idx) => {
                const d = threeSeeds[row.key];
                const cy = 44 + idx * 54;
                const meanX = zoomValToX(d.val_macro_f1);
                const loX = zoomValToX(d.val_macro_f1 - d.std);
                const hiX = zoomValToX(d.val_macro_f1 + d.std);
                return (
                  <g key={row.key}>
                    <text
                      x={zoomLeft - 12}
                      y={cy + 4}
                      textAnchor="end"
                      fontSize="12.5"
                      fontWeight="600"
                      fill={row.key === 'bf16_rtn' ? '#9E3C16' : '#13221B'}
                      fontFamily="IBM Plex Sans, sans-serif"
                    >
                      {row.label}
                    </text>
                    {/* Bar from 0.94 floor */}
                    <rect
                      x={zoomLeft}
                      y={cy - 10}
                      width={Math.max(4, meanX - zoomLeft)}
                      height={20}
                      rx={2}
                      fill={row.color}
                      opacity={0.22}
                    />
                    {/* Whisker error bar ± std */}
                    <line x1={loX} y1={cy} x2={hiX} y2={cy} stroke={row.color} strokeWidth="2.5" />
                    <line x1={loX} y1={cy - 7} x2={loX} y2={cy + 7} stroke={row.color} strokeWidth="2" />
                    <line x1={hiX} y1={cy - 7} x2={hiX} y2={cy + 7} stroke={row.color} strokeWidth="2" />
                    <circle cx={meanX} cy={cy} r={5} fill={row.color} />

                    <text
                      x={zoomLeft + zoomWidth + 10}
                      y={cy - 1}
                      fontSize="12"
                      fontWeight="600"
                      fill={row.key === 'bf16_rtn' ? '#9E3C16' : '#13221B'}
                      fontFamily="IBM Plex Sans, sans-serif"
                      style={{ fontVariantNumeric: 'tabular-nums' }}
                    >
                      {formatScore(d.val_macro_f1, 4)} ± {formatScore(d.std, 4)}
                    </text>
                    <text
                      x={zoomLeft + zoomWidth + 10}
                      y={cy + 15}
                      fontSize="10.5"
                      fill="#46584E"
                      fontFamily="IBM Plex Sans, sans-serif"
                      style={{ fontVariantNumeric: 'tabular-nums' }}
                    >
                      lost {formatPercent(d.updates_lost_backbone, 1)}, ratio{' '}
                      {formatScore(d.update_ratio, 3)}
                    </text>
                  </g>
                );
              })}
            </svg>

            <figcaption className="figure-caption">
              <span className="figure-label">Figure 5b.</span>
              {threeSeeds.note}. Axis zoomed to 0.94–0.98 with ±1 std whiskers. Stochastic rounding
              applies the full expected update (ratio {formatScore(threeSeeds.bf16_sr.update_ratio, 3)})
              and matches <span className="mono">fp32</span>.
            </figcaption>
          </figure>
        </div>

        {/* Honest conclusion */}
        <div className="conclusion-banner">
          <h3 className="conclusion-title">Honest conclusion: real freeze, smaller accuracy cost</h3>
          <p className="conclusion-text">
            In the single-seed screen, Model C started with a random classification head that froze
            alongside the backbone, exaggerating the drop (from {formatScore(single.C.fp32, 3)} to{' '}
            {formatScore(single.C.bf16_rtn, 3)}). Once we initialize from Model B&apos;s trained
            head across three seeds, the underflow mechanism is confirmed without doubt—
            <strong className="tabular">
              {formatPercent(threeSeeds.bf16_rtn.updates_lost_backbone, 1)} of backbone updates are
              lost
            </strong>{' '}
            and only{' '}
            <strong className="tabular">
              {formatPercent(threeSeeds.bf16_rtn.update_ratio, 1)}
            </strong>{' '}
            of intended change lands—yet the validation macro-F1 cost shrinks to{' '}
            <strong className="tabular">{formatScore(rtnGap, 3)}</strong> (
            {formatScore(threeSeeds.bf16_rtn.val_macro_f1, 4)} vs.{' '}
            {formatScore(threeSeeds.fp32.val_macro_f1, 4)}). The few updates large enough to clear
            the half-ULP threshold carry most of the useful gain. Stochastic rounding (
            <strong className="tabular">
              {formatScore(threeSeeds.bf16_sr.val_macro_f1, 4)} ±{' '}
              {formatScore(threeSeeds.bf16_sr.std, 4)}
            </strong>
            ) matches <span className="mono">fp32</span> at the exact same 16-bit storage cost.
          </p>
        </div>

        {/* Table 2: Optimizer sensitivity in bf16 */}
        <figure className="plate figure-block" style={{ marginTop: 'var(--space-6)' }}>
          <h3 className="plate-heading" style={{ marginBottom: 'var(--space-4)' }}>
            Optimizer resistance to bf16 freezing (H3 partly supported)
          </h3>
          <div className="table-wrap">
            <table className="journal-table">
              <thead>
                <tr>
                  <th scope="col">Optimizer</th>
                  <th scope="col" className="num">
                    fp32 macro-F1
                  </th>
                  <th scope="col" className="num">
                    bf16 RTN macro-F1
                  </th>
                  <th scope="col" className="num">
                    Backbone freeze rate (RTN)
                  </th>
                </tr>
              </thead>
              <tbody>
                {optimizers.map((row) => (
                  <tr key={row.optimizer}>
                    <td>{row.optimizer}</td>
                    <td className="num">{formatScore(row.fp32, 3)}</td>
                    <td
                      className="num"
                      style={{
                        color: row.bf16_rtn < 0.1 ? 'var(--ochre-700)' : 'var(--ink-900)',
                        fontWeight: row.bf16_rtn < 0.1 ? 600 : 400,
                      }}
                    >
                      {formatScore(row.bf16_rtn, 3)}
                    </td>
                    <td className="num">{formatPercent(row.freeze_rate_rtn, 2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <figcaption className="figure-caption">
            <span className="figure-label">Table 2.</span>
            Model C at <span className="mono">lr 1e-5</span> across optimizers. Adam normalizes
            step magnitudes by adaptive variance estimates and retains far more accuracy (
            {formatScore(optimizers[2].bf16_rtn, 3)}) than SGD or SGD + momentum (both collapse at{' '}
            {formatPercent(optimizers[0].freeze_rate_rtn, 2)} freeze). H3 is only partly supported
            because SGD and SGD + momentum freeze at the same rate, and plain SGD already struggles
            at <span className="mono">lr 1e-5</span> even in <span className="mono">fp32</span> (
            {formatScore(optimizers[0].fp32, 3)}).
          </figcaption>
        </figure>
      </div>
    </section>
  );
}
