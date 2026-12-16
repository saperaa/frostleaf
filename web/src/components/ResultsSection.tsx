import { useMemo, useState } from 'react';
import type { ResultsData } from '../types';
import { formatPercent, formatScore, parseClassName } from '../lib/labels';

interface ResultsSectionProps {
  results: ResultsData;
}

type ComparisonMetric = 'val_macro_f1' | 'val_accuracy';
type ClassSort = 'weakest' | 'strongest' | 'crop' | 'support';

export function ResultsSection({ results }: ResultsSectionProps) {
  const [barMetric, setBarMetric] = useState<ComparisonMetric>('val_macro_f1');
  const [sortBy, setSortBy] = useState<ClassSort>('weakest');
  const [cropFilter, setCropFilter] = useState<string>('all');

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

  const crops = useMemo(() => {
    return Array.from(new Set(perClassEntries.map((item) => item.parsed.crop))).sort();
  }, [perClassEntries]);

  const classSummary = useMemo(() => {
    const sortedByF1 = [...perClassEntries].sort((a, b) => a.f1 - b.f1);
    const minItem = sortedByF1[0];
    const medianItem = sortedByF1[Math.floor(sortedByF1.length / 2)];
    const perfectCount = sortedByF1.filter((item) => item.f1 >= 0.9999).length;
    return { minItem, medianItem, perfectCount };
  }, [perClassEntries]);

  const visibleClasses = useMemo(() => {
    const filtered =
      cropFilter === 'all'
        ? perClassEntries
        : perClassEntries.filter((item) => item.parsed.crop === cropFilter);

    return [...filtered].sort((a, b) => {
      if (sortBy === 'weakest') return a.f1 - b.f1 || a.raw.localeCompare(b.raw);
      if (sortBy === 'strongest') return b.f1 - a.f1 || a.raw.localeCompare(b.raw);
      if (sortBy === 'support') return b.support - a.support || a.raw.localeCompare(b.raw);
      return a.parsed.fullLabel.localeCompare(b.parsed.fullLabel);
    });
  }, [perClassEntries, cropFilter, sortBy]);

  // SVG bar chart geometry
  const labelWidth = 232;
  const chartPlotWidth = 340;
  const valueWidth = 62;
  const svgWidth = labelWidth + chartPlotWidth + valueWidth;
  const rowHeight = 42;
  const topPad = 14;
  const bottomPad = 32;
  const svgHeight = topPad + models.length * rowHeight + bottomPad;
  const ticks = [0, 0.25, 0.5, 0.75, 1.0];

  return (
    <section id="results" className="section section--paper" aria-labelledby="results-heading">
      <div className="container">
        <div className="section-header">
          <h2 id="results-heading" className="section-title">
            Validation results
          </h2>
          <p className="section-lead">
            Because rare crop diseases matter as much as common ones, every model decision is
            judged by macro-F1 on the {results.dataset.val_images.toLocaleString()}-image
            leaf-grouped validation split.
          </p>
        </div>

        <div className="results-top-grid">
          {/* Figure 2: Models vs Baselines */}
          <figure className="plate figure-block">
            <div className="plate-toolbar">
              <h3 className="plate-heading">Models vs. baselines</h3>
              <div className="segmented-control" role="group" aria-label="Chart metric">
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
                      stroke={tick === 0 ? '#9EB0A3' : '#E1E8E2'}
                      strokeWidth="1"
                    />
                    <text
                      x={x}
                      y={svgHeight - 8}
                      textAnchor="middle"
                      fontSize="11.5"
                      fill="#46584E"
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
                const barW = Math.max(2, value * chartPlotWidth);
                const fill = isFinal ? '#1B6540' : isBaseline ? '#9BA9A0' : '#4E7B63';

                return (
                  <g key={row.model}>
                    <text
                      x={labelWidth - 12}
                      y={y + 22}
                      textAnchor="end"
                      fontSize="12.5"
                      fontWeight={isFinal ? '600' : '400'}
                      fill={isFinal ? '#13221B' : '#33453C'}
                      fontFamily="IBM Plex Sans, sans-serif"
                    >
                      {row.model}
                    </text>
                    <rect
                      x={labelWidth}
                      y={y + 7}
                      width={barW}
                      height={22}
                      rx={2}
                      fill={fill}
                    />
                    <text
                      x={labelWidth + barW + 8}
                      y={y + 22}
                      fontSize="12.5"
                      fontWeight={isFinal ? '600' : '500'}
                      fill={isFinal ? '#1B6540' : '#13221B'}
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
              <span className="figure-label">Figure 2.</span>
              Validation {barMetric === 'val_macro_f1' ? 'macro-F1' : 'accuracy'} from the
              majority-class floor ({formatScore(models[0].val_macro_f1, 3)}) and pixel-level
              logistic regression ({formatScore(models[1].val_macro_f1, 3)}) through our three
              neural architectures to the final {finalModel.seeds.length}-seed recipe (
              {formatScore(finalModel.val_macro_f1_mean, 4)}).
            </figcaption>
          </figure>

          {/* Table 1: Final Model 3-Seed Table */}
          <figure className="plate figure-block">
            <h3 className="plate-heading" style={{ marginBottom: 'var(--space-4)' }}>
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
              {finalModel.name} (<span className="mono">{finalModel.config}</span>). Browser demo
              runs {finalModel.website_model}.
            </figcaption>
          </figure>
        </div>

        {/* Figure 3: Per-class F1 (38 classes) */}
        <figure className="plate figure-block" style={{ marginTop: 'var(--space-6)' }}>
          <div className="plate-toolbar">
            <div>
              <h3 className="plate-heading">
                Per-class validation F1 ({perClassEntries.length} classes, seed{' '}
                {finalModel.seeds[0]?.seed})
              </h3>
            </div>
            <div className="per-class-controls">
              <label htmlFor="class-sort-select" className="sr-only">
                Sort classes
              </label>
              <select
                id="class-sort-select"
                className="control-select"
                value={sortBy}
                onChange={(e) => setSortBy(e.target.value as ClassSort)}
              >
                <option value="weakest">Sort: weakest F1 first</option>
                <option value="strongest">Sort: strongest F1 first</option>
                <option value="crop">Sort: crop name (A–Z)</option>
                <option value="support">Sort: validation count</option>
              </select>

              <label htmlFor="crop-filter-select" className="sr-only">
                Filter by crop
              </label>
              <select
                id="crop-filter-select"
                className="control-select"
                value={cropFilter}
                onChange={(e) => setCropFilter(e.target.value)}
              >
                <option value="all">All {crops.length} crops</option>
                {crops.map((crop) => (
                  <option key={crop} value={crop}>
                    {crop}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="per-class-summary tabular">
            <span>
              Weakest class:{' '}
              <strong style={{ color: 'var(--ochre-700)' }}>
                {classSummary.minItem.parsed.fullLabel} ({formatScore(classSummary.minItem.f1, 4)})
              </strong>
            </span>
            <span>
              Median F1: <strong>{formatScore(classSummary.medianItem.f1, 4)}</strong>
            </span>
            <span>
              Perfect 1.000 F1: <strong>{classSummary.perfectCount} classes</strong>
            </span>
          </div>

          <div className="per-class-grid" role="list" aria-label="Per-class validation F1 scores">
            {visibleClasses.map((entry) => {
              const isWeak = weakestFiveSet.has(entry.raw);
              // Zoom bar scale cleanly to [0.90, 1.00] so differences across 0.923-1.000 read clearly.
              const barPct = Math.max(4, Math.min(100, ((entry.f1 - 0.9) / 0.1) * 100));
              return (
                <div
                  key={entry.raw}
                  role="listitem"
                  className={`class-row ${isWeak ? 'class-row--weak' : ''}`}
                >
                  <div className="class-name-wrap">
                    <span className="class-crop">{entry.parsed.crop}</span>
                    <span className="class-cond">{entry.parsed.condition}</span>
                    <span className="class-support tabular">
                      n = {entry.support} validation leaves
                      {isWeak ? ' (lowest 5)' : ''}
                    </span>
                  </div>
                  <div className="class-bar-track" aria-hidden="true">
                    <div className="class-bar-fill" style={{ width: `${barPct}%` }} />
                  </div>
                  <span className="class-f1-val tabular">{formatScore(entry.f1, 4)}</span>
                </div>
              );
            })}
          </div>

          <figcaption className="figure-caption">
            <span className="figure-label">Figure 3.</span>
            Per-class validation F1 for the deployed seed-{finalModel.seeds[0]?.seed} model across
            all {perClassEntries.length} classes (bar scale spans 0.90 to 1.00). The five weakest
            classes are highlighted in ochre: visually similar blight and leaf-spot pairs on corn,
            apple, and tomato account for most remaining confusions.
          </figcaption>
        </figure>
      </div>
    </section>
  );
}
