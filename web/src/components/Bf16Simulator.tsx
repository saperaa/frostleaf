import { useCallback, useEffect, useRef, useState, type MouseEvent } from 'react';
import type { ResultsData } from '../types';
import {
  createSimEngine,
  formatBf16Bits,
  SIM_COLS,
  SIM_ROWS,
  SIM_WEIGHTS,
  stepSimEngine,
  type RoundingMode,
  type SimEngine,
} from '../lib/bf16Math';
import { formatPercent, formatScore } from '../lib/labels';

interface Bf16SimulatorProps {
  results: ResultsData;
  reducedMotion: boolean;
  theme: 'dark' | 'light';
  isActiveSlide: boolean;
}

const LOG_MIN = -6; // 1e-6
const LOG_MAX = -2; // 1e-2

function formatLr(lr: number): string {
  const exp = Math.floor(Math.log10(lr));
  const mant = lr / Math.pow(10, exp);
  if (Math.abs(mant - 1) < 0.08) return `1e${exp}`;
  return `${mant.toFixed(1)}e${exp}`;
}

export default function Bf16Simulator({
  results,
  reducedMotion,
  theme,
  isActiveSlide,
}: Bf16SimulatorProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const engineRef = useRef<SimEngine>(createSimEngine(42));
  const isVisibleRef = useRef(false);

  const [logLr, setLogLr] = useState<number>(-5); // Model C fine-tuning lr = 1e-5
  const [mode, setMode] = useState<RoundingMode>('bf16_rtn');
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [inspectedIdx, setInspectedIdx] = useState<number>(412);

  const [hud, setHud] = useState(() => ({
    stepCount: 0,
    updatesLostPct: 0,
    updateRatio: 1,
    lossHistory: engineRef.current.lossHistory.slice(),
  }));

  const lr = Math.pow(10, logLr);

  const paintGrid = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const eng = engineRef.current;
    const cellW = 12;
    const cellH = 8;
    const gap = 2;
    const totalW = SIM_COLS * (cellW + gap) + gap;
    const totalH = SIM_ROWS * (cellH + gap) + gap;
    if (canvas.width !== totalW || canvas.height !== totalH) {
      canvas.width = totalW;
      canvas.height = totalH;
    }

    ctx.fillStyle = theme === 'light' ? '#DCE8E8' : '#050910';
    ctx.fillRect(0, 0, totalW, totalH);

    for (let r = 0; r < SIM_ROWS; r++) {
      for (let c = 0; c < SIM_COLS; c++) {
        const idx = r * SIM_COLS + c;
        const st = eng.cellState[idx];
        const x = gap + c * (cellW + gap);
        const y = gap + r * (cellH + gap);

        if (st > 0.05) {
          // Living chlorophyll emerald (moved weight)
          ctx.fillStyle = theme === 'light' ? '#136F46' : '#34D399';
        } else if (st < -0.05) {
          // Frosted ice cyan-white deepening with consecutive frozen steps
          const frostDepth = Math.min(1, -st);
          if (theme === 'light') {
            ctx.fillStyle = frostDepth > 0.65 ? '#0369A1' : '#38BDF8';
          } else {
            ctx.fillStyle =
              frostDepth > 0.72
                ? 'rgba(186, 230, 253, 0.84)'
                : 'rgba(125, 211, 252, 0.44)';
          }
        } else {
          ctx.fillStyle = theme === 'light' ? '#B9CECE' : '#162436';
        }

        ctx.fillRect(x, y, cellW, cellH);

        if (idx === inspectedIdx) {
          ctx.strokeStyle = theme === 'light' ? '#0B1722' : '#FFFFFF';
          ctx.lineWidth = 1.6;
          ctx.strokeRect(x - 0.5, y - 0.5, cellW + 1, cellH + 1);
        }
      }
    }
  }, [theme, inspectedIdx]);

  const runOneStep = useCallback(
    (activeLr: number, activeMode: RoundingMode) => {
      const eng = engineRef.current;
      stepSimEngine(eng, activeLr, activeMode);
      setHud({
        stepCount: eng.stepCount,
        updatesLostPct: eng.updatesLostPct,
        updateRatio: eng.updateRatio,
        lossHistory: eng.lossHistory.slice(),
      });
      paintGrid();
    },
    [paintGrid],
  );

  // Seed initial visual state (6 steps of bf16 RTN at lr 1e-5 so the freeze is immediately visible).
  useEffect(() => {
    const eng = createSimEngine(42);
    for (let i = 0; i < 6; i++) {
      stepSimEngine(eng, 1e-5, 'bf16_rtn');
    }
    engineRef.current = eng;
    setHud({
      stepCount: eng.stepCount,
      updatesLostPct: eng.updatesLostPct,
      updateRatio: eng.updateRatio,
      lossHistory: eng.lossHistory.slice(),
    });
    paintGrid();
  }, [paintGrid]);

  // Start stepping automatically only once #simulator scrolls into view, and pause offscreen.
  useEffect(() => {
    const el = canvasRef.current;
    if (!el || typeof IntersectionObserver === 'undefined') return;
    let autoStarted = false;
    const io = new IntersectionObserver(
      (entries) => {
        const visible = entries.some((e) => e.isIntersecting);
        isVisibleRef.current = visible;
        if (visible && !autoStarted && !reducedMotion) {
          autoStarted = true;
          setIsPlaying(true);
        }
      },
      { threshold: 0.12 },
    );
    io.observe(el);
    return () => io.disconnect();
  }, [reducedMotion]);

  useEffect(() => {
    if (reducedMotion) {
      setIsPlaying(false);
    }
  }, [reducedMotion]);

  useEffect(() => {
    if (!isPlaying || reducedMotion) return;
    const timer = window.setInterval(() => {
      if (!document.hidden && isVisibleRef.current) {
        runOneStep(lr, mode);
      }
    }, 280);
    return () => window.clearInterval(timer);
  }, [isPlaying, reducedMotion, lr, mode, runOneStep]);

  const handleReset = useCallback(() => {
    const eng = createSimEngine(42);
    engineRef.current = eng;
    setHud({
      stepCount: 0,
      updatesLostPct: 0,
      updateRatio: 1,
      lossHistory: eng.lossHistory.slice(),
    });
    paintGrid();
  }, [paintGrid]);

  const handleCanvasHover = (e: MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const cx = Math.floor(((e.clientX - rect.left) / rect.width) * SIM_COLS);
    const cy = Math.floor(((e.clientY - rect.top) / rect.height) * SIM_ROWS);
    const col = Math.max(0, Math.min(SIM_COLS - 1, cx));
    const row = Math.max(0, Math.min(SIM_ROWS - 1, cy));
    setInspectedIdx(row * SIM_COLS + col);
  };

  // Loss sparkline SVG path
  const lossHist = hud.lossHistory;
  const maxLoss = Math.max(0.01, ...lossHist);
  const minLoss = Math.min(...lossHist, maxLoss * 0.15);
  const spanLoss = Math.max(1e-6, maxLoss - minLoss);
  const sparkW = 300;
  const sparkH = 74;
  const sparkPoints = lossHist
    .map((val, i) => {
      const x = lossHist.length <= 1 ? 0 : (i / (lossHist.length - 1)) * sparkW;
      const y = sparkH - 6 - ((val - minLoss) / spanLoss) * (sparkH - 14);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');

  const inspectedWeight = engineRef.current.weights[inspectedIdx] ?? 0;
  const inspectedDelta = engineRef.current.lastDelta[inspectedIdx] ?? 0;
  const inspectedFrozen = (engineRef.current.cellState[inspectedIdx] ?? 0) < 0;

  const { bf16_single_seed: single, bf16_three_seeds_from_B: threeSeeds, optimizers_bf16 } = results;
  const rtnGap = threeSeeds.fp32.val_macro_f1 - threeSeeds.bf16_rtn.val_macro_f1;

  return (
    <section
      id="simulator"
      className={`section section--alt slide-section ${isActiveSlide ? 'is-active-slide' : ''}`}
      aria-labelledby="simulator-heading"
    >
      <div className="container">
        <div className="section-header">
          <p className="section-kicker">Real IEEE-754 bit-level arithmetic in your browser</p>
          <h2 id="simulator-heading" className="section-title">
            Live <span className="mono">bf16</span> rounding simulator
          </h2>
          <p className="section-lead">
            Watch {SIM_WEIGHTS.toLocaleString()} real <span className="mono">Float32Array</span>{' '}
            weights take gradient steps <span className="mono">w -= lr * g</span> and pass through
            actual 16-bit <span className="mono">bfloat16</span> masking. At fine-tuning learning
            rates, round-to-nearest turns the grid to frost; switch to stochastic rounding to see
            learning thaw immediately.
          </p>
        </div>

        <div className="plate">
          <div className="sim-controls-row">
            <div>
              <div className="sim-control-label">
                <label htmlFor="sim-lr-slider">Learning rate (log scale)</label>
                <span className="mono tabular" style={{ color: 'var(--leaf)' }}>
                  lr = {formatLr(lr)}
                </span>
              </div>
              <input
                id="sim-lr-slider"
                type="range"
                min={LOG_MIN}
                max={LOG_MAX}
                step={0.05}
                value={logLr}
                className="sim-slider"
                onChange={(e) => setLogLr(Number(e.target.value))}
              />
              <div className="sim-presets">
                <button
                  type="button"
                  className="btn btn--outline btn--sm"
                  aria-pressed={Math.abs(logLr - -5) < 0.06}
                  onClick={() => setLogLr(-5)}
                >
                  Model C preset (1e-5)
                </button>
                <button
                  type="button"
                  className="btn btn--outline btn--sm"
                  aria-pressed={Math.abs(logLr - -3) < 0.06}
                  onClick={() => setLogLr(-3)}
                >
                  Model A preset (1e-3)
                </button>
              </div>
            </div>

            <div>
              <div className="sim-control-label">
                <span>Weight storage &amp; rounding</span>
              </div>
              <div className="segmented" role="group" aria-label="Rounding mode">
                <button
                  type="button"
                  className="segmented-btn"
                  aria-pressed={mode === 'fp32'}
                  onClick={() => setMode('fp32')}
                >
                  fp32
                </button>
                <button
                  type="button"
                  className="segmented-btn segmented-btn--frost"
                  aria-pressed={mode === 'bf16_rtn'}
                  onClick={() => setMode('bf16_rtn')}
                >
                  bf16 RTN
                </button>
                <button
                  type="button"
                  className="segmented-btn"
                  aria-pressed={mode === 'bf16_sr'}
                  onClick={() => setMode('bf16_sr')}
                >
                  bf16 stochastic
                </button>
              </div>

              <div className="sim-presets">
                <button
                  type="button"
                  className="btn btn--primary btn--sm"
                  onClick={() => setIsPlaying((p) => !p)}
                >
                  {isPlaying ? 'Pause' : 'Play'}
                </button>
                <button
                  type="button"
                  className="btn btn--outline btn--sm"
                  onClick={() => {
                    setIsPlaying(false);
                    runOneStep(lr, mode);
                  }}
                >
                  Step +1
                </button>
                <button type="button" className="btn btn--outline btn--sm" onClick={handleReset}>
                  Reset weights
                </button>
              </div>
            </div>
          </div>

          <div className="sim-layout">
            <div>
              <div className="sim-canvas-frame">
                <canvas
                  ref={canvasRef}
                  className="sim-canvas"
                  onMouseMove={handleCanvasHover}
                  aria-label={`Grid of ${SIM_WEIGHTS} weights showing ${formatPercent(hud.updatesLostPct, 1)} frozen in frost and the rest updating in green.`}
                  role="img"
                />
              </div>

              <div className="sim-legend-bar">
                <div className="legend-swatches">
                  <span className="legend-swatch">
                    <span className="swatch-dot" style={{ background: 'var(--leaf)' }} />
                    Weight updated
                  </span>
                  <span className="legend-swatch">
                    <span className="swatch-dot" style={{ background: 'var(--frost)' }} />
                    Update rounded to 0 (frozen)
                  </span>
                </div>
                <span className="sim-inspect-pill tabular">
                  w[{inspectedIdx}] = {inspectedWeight.toFixed(5)} | Δw{' '}
                  {inspectedDelta.toExponential(1)} | bf16 {formatBf16Bits(inspectedWeight)}{' '}
                  {inspectedFrozen ? '(frozen)' : '(moved)'}
                </span>
              </div>
            </div>

            <div>
              <div className="sim-metrics-grid tabular">
                <div className="sim-kpi">
                  <span
                    className={`sim-kpi-val ${
                      hud.updatesLostPct > 0.4 ? 'sim-kpi-val--frost' : 'sim-kpi-val--leaf'
                    }`}
                  >
                    {formatPercent(hud.updatesLostPct, 1)}
                  </span>
                  <span className="sim-kpi-label">Updates lost (last step)</span>
                </div>
                <div className="sim-kpi">
                  <span
                    className={`sim-kpi-val ${
                      hud.updateRatio < 0.5 ? 'sim-kpi-val--frost' : 'sim-kpi-val--leaf'
                    }`}
                  >
                    {hud.updateRatio.toFixed(3)}
                  </span>
                  <span className="sim-kpi-label">Effective update ratio</span>
                </div>
                <div className="sim-kpi">
                  <span className="sim-kpi-val">{hud.stepCount}</span>
                  <span className="sim-kpi-label">Optimizer steps</span>
                </div>
                <div className="sim-kpi">
                  <span className="sim-kpi-val">
                    {lossHist[lossHist.length - 1]?.toFixed(3) ?? '—'}
                  </span>
                  <span className="sim-kpi-label">Objective loss (×10³)</span>
                </div>
              </div>

              <div className="sparkline-box">
                <div className="sparkline-head">
                  <span>Simulated objective loss</span>
                  <span className="mono" style={{ color: mode === 'bf16_rtn' ? 'var(--frost)' : 'var(--leaf)' }}>
                    {mode}
                  </span>
                </div>
                <svg
                  viewBox={`0 0 ${sparkW} ${sparkH}`}
                  role="img"
                  aria-label="Live sparkline of simulated loss across steps"
                  style={{ width: '100%', height: 'auto' }}
                >
                  <line x1="0" y1={sparkH - 6} x2={sparkW} y2={sparkH - 6} stroke="var(--border)" strokeWidth="1" />
                  {lossHist.length > 1 && (
                    <polyline
                      fill="none"
                      stroke={mode === 'bf16_rtn' ? 'var(--frost)' : 'var(--leaf)'}
                      strokeWidth="2.2"
                      strokeLinejoin="round"
                      strokeLinecap="round"
                      points={sparkPoints}
                    />
                  )}
                </svg>
              </div>
            </div>
          </div>
        </div>

        {/* Anchored measured numbers from results.json */}
        <div className="sim-measured-strip" aria-label="Measured PlantVillage freeze metrics">
          <article className="measured-card">
            <h3 className="measured-card-title">Measured: Model C fine-tuning (lr 1e-5)</h3>
            <div className="measured-card-val tabular">
              {formatPercent(single.C.updates_lost_rtn_backbone, 1)} lost
            </div>
            <p className="measured-card-sub tabular">
              Update ratio {formatScore(single.C.update_ratio_rtn, 3)} in{' '}
              <span className="mono">bf16 RTN</span>; random-head macro-F1 dropped{' '}
              {formatScore(single.C.fp32, 3)} to {formatScore(single.C.bf16_rtn, 3)}.
            </p>
          </article>

          <article className="measured-card">
            <h3 className="measured-card-title">Measured: Model A from scratch (lr 1e-3)</h3>
            <div className="measured-card-val tabular">
              {formatPercent(single.A.updates_lost_rtn_backbone, 1)} lost
            </div>
            <p className="measured-card-sub tabular">
              Larger steps clear half a ULP: update ratio {formatScore(single.A.update_ratio_rtn, 2)}
              ; macro-F1 {formatScore(single.A.fp32, 3)} vs. {formatScore(single.A.bf16_rtn, 3)}.
            </p>
          </article>

          <article className="measured-card">
            <h3 className="measured-card-title">Measured: 3-seed trained-head confirmation</h3>
            <div className="measured-card-val measured-card-val--leaf tabular">
              SR {formatScore(threeSeeds.bf16_sr.val_macro_f1, 4)} ≈ fp32{' '}
              {formatScore(threeSeeds.fp32.val_macro_f1, 4)}
            </div>
            <p className="measured-card-sub tabular">
              <span className="mono">bf16 RTN</span> still loses{' '}
              {formatPercent(threeSeeds.bf16_rtn.updates_lost_backbone, 1)} of updates (ratio{' '}
              {formatScore(threeSeeds.bf16_rtn.update_ratio, 3)}), costing{' '}
              {formatScore(rtnGap, 3)} macro-F1; SR restores ratio{' '}
              {formatScore(threeSeeds.bf16_sr.update_ratio, 3)}.
            </p>
          </article>
        </div>

        <div className="plate" style={{ marginTop: 'var(--s6)' }}>
          <div className="plate-toolbar">
            <h3 className="plate-heading">
              3-seed precision comparison &amp; optimizer sensitivity
            </h3>
            <span style={{ fontSize: '0.84rem', color: 'var(--ink-muted)' }}>
              All values from <span className="mono">results.json</span> (validation split)
            </span>
          </div>

          <div className="results-top-grid">
            <div className="table-wrap">
              <table className="journal-table">
                <thead>
                  <tr>
                    <th scope="col">Model C (from trained B)</th>
                    <th scope="col" className="num">
                      Val macro-F1 (3 seeds)
                    </th>
                    <th scope="col" className="num">
                      Backbone lost
                    </th>
                    <th scope="col" className="num">
                      Update ratio
                    </th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td className="mono">fp32</td>
                    <td className="num">
                      {formatScore(threeSeeds.fp32.val_macro_f1, 4)} ±{' '}
                      {formatScore(threeSeeds.fp32.std, 4)}
                    </td>
                    <td className="num">{formatPercent(threeSeeds.fp32.updates_lost_backbone, 1)}</td>
                    <td className="num">{formatScore(threeSeeds.fp32.update_ratio, 3)}</td>
                  </tr>
                  <tr>
                    <td className="mono" style={{ color: 'var(--frost)' }}>
                      bf16_rtn
                    </td>
                    <td className="num" style={{ color: 'var(--frost)', fontWeight: 600 }}>
                      {formatScore(threeSeeds.bf16_rtn.val_macro_f1, 4)} ±{' '}
                      {formatScore(threeSeeds.bf16_rtn.std, 4)}
                    </td>
                    <td className="num" style={{ color: 'var(--frost)', fontWeight: 600 }}>
                      {formatPercent(threeSeeds.bf16_rtn.updates_lost_backbone, 1)}
                    </td>
                    <td className="num">{formatScore(threeSeeds.bf16_rtn.update_ratio, 3)}</td>
                  </tr>
                  <tr>
                    <td className="mono" style={{ color: 'var(--leaf)' }}>
                      bf16_sr
                    </td>
                    <td className="num" style={{ color: 'var(--leaf)', fontWeight: 600 }}>
                      {formatScore(threeSeeds.bf16_sr.val_macro_f1, 4)} ±{' '}
                      {formatScore(threeSeeds.bf16_sr.std, 4)}
                    </td>
                    <td className="num">
                      {formatPercent(threeSeeds.bf16_sr.updates_lost_backbone, 1)}
                    </td>
                    <td className="num" style={{ color: 'var(--leaf)', fontWeight: 600 }}>
                      {formatScore(threeSeeds.bf16_sr.update_ratio, 3)}
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>

            <div className="table-wrap">
              <table className="journal-table">
                <thead>
                  <tr>
                    <th scope="col">Optimizer (H3)</th>
                    <th scope="col" className="num">
                      fp32
                    </th>
                    <th scope="col" className="num">
                      bf16 RTN
                    </th>
                    <th scope="col" className="num">
                      Freeze rate
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {optimizers_bf16.map((row) => (
                    <tr key={row.optimizer}>
                      <td>{row.optimizer}</td>
                      <td className="num">{formatScore(row.fp32, 3)}</td>
                      <td
                        className="num"
                        style={{
                          color: row.bf16_rtn < 0.1 ? 'var(--amber)' : 'var(--ink)',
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
          </div>
        </div>
      </div>
    </section>
  );
}
