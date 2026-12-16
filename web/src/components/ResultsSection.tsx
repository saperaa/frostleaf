import { useMemo, useState } from 'react';
import type { ResultsData } from '../types';
import { formatPercent, formatScore, parseClassName } from '../lib/labels';

interface ResultsSectionProps {
  results: ResultsData;
  isActiveSlide: boolean;
}

type ComparisonMetric = 'val_macro_f1' | 'val_accuracy';
type TileFilter = 'all' | 'weakest' | 'perfect';

export function ResultsSection({ results, isActiveSlide }: ResultsSectionProps) {
  const [barMetric, setBarMetric] = useState<ComparisonMetric>('val_macro_f1');
  const [tileFilter, setTileFilter] = useState<TileFilter>('all');

  const { models_vs_baselines: models, final_model: finalModel, per_class_val_seed42 } = results;

  const perClassEntries = useMemo(() => {
    return Object.entries(per_class_val_seed42).map(([raw, stats]) => ({
      raw,
      parsed: parseClassName(raw),
      f1: stats.f1,
      support: stats.support,
    }));
  }, [per_class_val_seed42]);

  const weakestFiveSet = useMemo(() => {
    const sorted = [...perClassEntries].sort((a, b) => a.f1 - b.f1 || a.raw.localeCompare(b.raw));
    return new Set(sorted.slice(0, 5).map((item) => item.raw));
  }, [perClassEntries]);

  const defaultSelected = useMemo(() => {
    const sorted = [...perClassEntries].sort((a, b) => a.f1 - b.f1);
    return sorted[0]?.raw ?? '';
  }, [perClassEntries]);

  const [inspectedRaw, setInspectedRaw] = useState<string>(defaultSelected);
  const inspected = perClassEntries.find((e) => e.raw === inspectedRaw) ?? perClassEntries[0];

  const groupedByCrop = useMemo(() => {
    const map = new Map<string, typeof perClassEntries>();
    for (const entry of perClassEntries) {
      if (tileFilter === 'weakest' && !weakestFiveSet.has(entry.raw)) continue;
      if (tileFilter === 'perfect' && entry.f1 < 0.9999) continue;
      const list = map.get(entry.parsed.crop) ?? [];
      list.push(entry);
      map.set(entry.parsed.crop, list);
    }
    return Array.from(map.entries())
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([crop, items]) => ({
        crop,
        items: items.sort((a, b) => a.f1 - b.f1),
      }));
  }, [perClassEntries, tileFilter, weakestFiveSet]);

  const perfectCount = useMemo(
    () => perClassEntries.filter((e) => e.f1 >= 0.9999).length,
    [perClassEntries],
  );

  // Horizontal SVG bar chart geometry
  const labelWidth = 232;
  const chartPlotWidth = 334;
  const valueWidth = 64;
  const svgWidth = labelWidth + chartPlotWidth + valueWidth;
  const rowHeight = 42;
  const topPad = 14;
  const bottomPad = 32;
  const svgHeight = topPad + models.length * rowHeight + bottomPad;
  const ticks = [0, 0.25, 0.5, 0.75, 1.0];

  return (
    <section
      id="results"
      className={`section section--alt slide-section ${isActiveSlide ? 'is-active-slide' : ''}`}
      aria-labelledby="results-heading"
    >
      <div className="container">
        <div className="section-header">
          <p className="section-kicker">Interactive validation results explorer</p>
          <h2 id="results-heading" className="section-title">
            Every baseline, seed, and crop class
          </h2>
          <p className="section-lead">
            Inspect how each architecture climbs above classical baselines, compare all three
            final seeds, and hover or focus any of the {perClassEntries.length} crop-disease tiles
            below to see its validation support and F1 score.
          </p>
        </div>

        <div className="results-top-grid">
          {/* Models vs Baselines Chart */}
          <figure className="plate figure-block">
            <div className="plate-toolbar">
              <h3 className="plate-heading">Models vs. baselines</h3>
              <div className="segmented" role="group" aria-label="Comparison metric">
                <button
                  type="button"
                  className="segmented-btn"
                  aria-pressed={barMetric === 'val_macro_f1'}
                  onClick={() => setBarMetric('val_macro_f1')}
                >
                  Macro-F1
                </button>
                <button
                  type="button"
                  className="segmented-btn"
                  aria-pressed={barMetric === 'val_accuracy'}
                  onClick={() => setBarMetric('val_accuracy')}
                >
                  Accuracy
                </button>
              </div>
            </div>

            <svg
              viewBox={`0 0 ${svgWidth} ${svgHeight}`}
              role="img"
              aria-label={`Horizontal bar chart comparing ${models.length} baselines and neural models on validation ${barMetric === 'val_macro_f1' ? 'macro-F1' : 'accuracy'}.`}
              style={{ width: '100%', height: 'auto' }}
            >
              {ticks.map((tick) => {
                const x = labelWidth + tick * chartPlotWidth;
                return (
                  <g key={tick}>
                    <line
                      x1={x}
                      y1={topPad - 4}
                      x2={x}
                      y2={svgHeight - bottomPad + 4}
                      stroke={tick === 0 ? 'var(--border-strong)' : 'var(--border)'}
                      strokeWidth="1"
                    />
                    <text
                      x={x}
                      y={svgHeight - 8}
                      textAnchor="middle"
                      fontSize="11.5"
                      fill="var(--ink-muted)"
                      fontFamily="IBM Plex Sans, sans-serif"
                    >
                      {barMetric === 'val_accuracy' ? `${Math.round(tick * 100)}%` : tick.toFixed(2)}
                    </text>
                  </g>
                );
              })}

              {models.map((row, idx) => {
                const value = row[barMetric];
                const y = topPad + idx * rowHeight;
                const isFinal = row.model.startsWith('Final');
                const isBaseline = idx < 2;
                const barW = Math.max(3, value * chartPlotWidth);
                const fill = isFinal ? 'var(--leaf)' : isBaseline ? 'var(--bar-muted)' : 'var(--bar-mid)';

                return (
                  <g key={row.model}>
                    <text
                      x={labelWidth - 12}
                      y={y + 22}
                      textAnchor="end"
                      fontSize="12.5"
                      fontWeight={isFinal ? '600' : '400'}
                      fill={isFinal ? 'var(--ink)' : 'var(--ink-secondary)'}
                      fontFamily="IBM Plex Sans, sans-serif"
                    >
                      {row.model}
                    </text>
                    <rect
                      className="morph-bar"
                      x={labelWidth}
                      y={y + 7}
                      width={barW}
                      height={22}
                      rx={3}
                      fill={fill}
                    />
                    <text
                      x={labelWidth + barW + 8}
                      y={y + 22}
                      fontSize="12.5"
                      fontWeight={isFinal ? '600' : '500'}
                      fill={isFinal ? 'var(--leaf)' : 'var(--ink)'}
                      fontFamily="IBM Plex Sans, sans-serif"
                      style={{ fontVariantNumeric: 'tabular-nums' }}
                    >
                      {barMetric === 'val_accuracy'
                        ? formatPercent(value, 1)
                        : formatScore(value, isFinal ? 4 : 3)}
                    </text>
                  </g>
                );
              })}
            </svg>

            <figcaption className="figure-caption">
              <span className="figure-label">Figure 1.</span>
              Validation {barMetric === 'val_macro_f1' ? 'macro-F1' : 'accuracy'} from majority
              class ({formatScore(models[0].val_macro_f1, 3)}) and logistic regression (
              {formatScore(models[1].val_macro_f1, 3)}) through our final {finalModel.seeds.length}
              -seed ResNet-50 ({formatScore(finalModel.val_macro_f1_mean, 4)}).
            </figcaption>
          </figure>

          {/* Final 3-Seed Table */}
          <figure className="plate figure-block">
            <h3 className="plate-heading" style={{ marginBottom: 'var(--s4)' }}>
              Final model ({finalModel.seeds.length} seeds)
            </h3>
            <div className="table-wrap">
              <table className="journal-table">
                <thead>
                  <tr>
                    <th scope="col">Seed</th>
                    <th scope="col" className="num">
                      Epochs
                    </th>
                    <th scope="col" className="num">
                      Macro-F1
                    </th>
                    <th scope="col" className="num">
                      Accuracy
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {finalModel.seeds.map((run) => (
                    <tr key={run.seed}>
                      <td className="tabular">{run.seed}</td>
                      <td className="num">{run.epochs}</td>
                      <td className="num">{formatScore(run.val_macro_f1, 4)}</td>
                      <td className="num">{formatPercent(run.val_accuracy, 2)}</td>
                    </tr>
                  ))}
                </tbody>
                <tfoot>
                  <tr>
                    <td colSpan={2}>Mean ± std</td>
                    <td className="num">
                      {formatScore(finalModel.val_macro_f1_mean, 4)} ±{' '}
                      {formatScore(finalModel.val_macro_f1_std, 4)}
                    </td>
                    <td className="num">
                      {formatPercent(finalModel.val_accuracy_mean, 2)} ±{' '}
                      {(finalModel.val_accuracy_std * 100).toFixed(2)}%
                    </td>
                  </tr>
                </tfoot>
              </table>
            </div>
            <figcaption className="figure-caption">
              <span className="figure-label">Table 1.</span>
              {finalModel.name} (<span className="mono">{finalModel.config}</span>). Browser
              classifier runs {finalModel.website_model}.
            </figcaption>
          </figure>
        </div>

        {/* 38-Tile Crop-Grouped Per-Class Matrix */}
        <figure className="plate figure-block" style={{ marginTop: 'var(--s6)' }}>
          <div className="plate-toolbar">
            <h3 className="plate-heading">
              Per-class F1 by crop ({perClassEntries.length} tiles, seed {finalModel.seeds[0]?.seed})
            </h3>
            <div className="segmented" role="group" aria-label="Filter class tiles">
              <button
                type="button"
                className="segmented-btn"
                aria-pressed={tileFilter === 'all'}
                onClick={() => setTileFilter('all')}
              >
                All ({perClassEntries.length})
              </button>
              <button
                type="button"
                className="segmented-btn"
                aria-pressed={tileFilter === 'weakest'}
                onClick={() => setTileFilter('weakest')}
              >
                5 weakest
              </button>
              <button
                type="button"
                className="segmented-btn"
                aria-pressed={tileFilter === 'perfect'}
                onClick={() => setTileFilter('perfect')}
              >
                Perfect 1.000 ({perfectCount})
              </button>
            </div>
          </div>

          {/* Live Hover / Keyboard Inspector Readout */}
          {inspected && (
            <div className="tile-inspector tabular" aria-live="polite">
              <div>
                <strong style={{ color: 'var(--ink)' }}>{inspected.parsed.crop}</strong>
                <span style={{ color: 'var(--ink-secondary)', marginLeft: 8 }}>
                  {inspected.parsed.condition}
                </span>
              </div>
              <div style={{ display: 'flex', gap: 'var(--s4)', flexWrap: 'wrap' }}>
                <span>
                  Val F1:{' '}
                  <strong
                    style={{
                      color: weakestFiveSet.has(inspected.raw) ? 'var(--amber)' : 'var(--leaf)',
                    }}
                  >
                    {formatScore(inspected.f1, 4)}
                  </strong>
                </span>
                <span>
                  Support: <strong>{inspected.support} validation images</strong>
                </span>
                {weakestFiveSet.has(inspected.raw) && (
                  <span style={{ color: 'var(--amber)', fontWeight: 600 }}>Lowest 5 class</span>
                )}
              </div>
            </div>
          )}

          <div className="crop-groups-grid">
            {groupedByCrop.map((group) => (
              <div key={group.crop} className="crop-group-box">
                <h4 className="crop-group-name">
                  <span>{group.crop}</span>
                  <span className="tabular" style={{ color: 'var(--ink-muted)', fontWeight: 400 }}>
                    {group.items.length}
                  </span>
                </h4>
                <div className="crop-tiles-list">
                  {group.items.map((item) => {
                    const isWeak = weakestFiveSet.has(item.raw);
                    const isPerfect = item.f1 >= 0.9999;
                    const selected = inspected?.raw === item.raw;
                    return (
                      <button
                        key={item.raw}
                        type="button"
                        className={`f1-tile ${isWeak ? 'f1-tile--weak' : ''} ${
                          isPerfect ? 'f1-tile--perfect' : ''
                        } ${selected ? 'is-selected' : ''}`}
                        onMouseEnter={() => setInspectedRaw(item.raw)}
                        onFocus={() => setInspectedRaw(item.raw)}
                        onClick={() => setInspectedRaw(item.raw)}
                        title={`${item.parsed.fullLabel}: F1 ${formatScore(item.f1, 4)}, ${item.support} validation images`}
                      >
                        <span className="f1-tile-cond">{item.parsed.condition}</span>
                        <span className="f1-tile-score tabular">{formatScore(item.f1, 3)}</span>
                        <span className="sr-only">
                          {` (${item.parsed.crop}, exact F1 ${formatScore(item.f1, 4)}, ${item.support} validation images)`}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>

          <figcaption className="figure-caption">
            <span className="figure-label">Figure 2.</span>
            All {perClassEntries.length} validation classes grouped across 14 crops (seed{' '}
            {finalModel.seeds[0]?.seed}). Glowing amber tiles mark the five lowest-F1 classes;
            green left borders mark classes achieving 1.000 F1. Hover or focus any tile to inspect
            its exact validation support.
          </figcaption>
        </figure>
      </div>
    </section>
  );
}
