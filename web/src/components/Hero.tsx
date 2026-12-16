import type { ResultsData, SampleSpecimen } from '../types';
import { formatPercent, formatScore, parseClassName } from '../lib/labels';

interface HeroProps {
  results: ResultsData;
  featuredSample: SampleSpecimen;
}

export function Hero({ results, featuredSample }: HeroProps) {
  const { dataset, final_model: finalModel } = results;
  const seedCount = finalModel.seeds.length;
  const featuredLabel = parseClassName(featuredSample.label);

  return (
    <section id="top" className="hero dark-surface" aria-labelledby="hero-heading">
      <div className="container hero-grid">
        <div>
          <p className="hero-course">
            AIE231 Neural Networks, Alamein International University
          </p>
          <h1 id="hero-heading" className="hero-title">
            FrostLeaf
          </h1>
          <p className="hero-promise">
            Identify {dataset.classes} crop diseases from one leaf photo, right in your
            browser.
          </p>

          <div className="hero-actions">
            <a href="#demo" className="btn btn--hero-primary">
              Try it
            </a>
            <a href="#finding" className="btn btn--hero-secondary">
              Read the research
            </a>
          </div>

          <div className="hero-ledger" aria-label="Final model validation summary">
            <div>
              <span className="hero-metric-value tabular">
                {formatScore(finalModel.val_macro_f1_mean, 3)} ±{' '}
                {formatScore(finalModel.val_macro_f1_std, 3)}
              </span>
              <span className="hero-metric-label">
                Val macro-F1 across {seedCount} seeds
              </span>
            </div>
            <div>
              <span className="hero-metric-value tabular">
                {formatPercent(finalModel.val_accuracy_mean, 1)}
              </span>
              <span className="hero-metric-label">
                Mean validation accuracy ({dataset.val_images.toLocaleString()} leaves)
              </span>
            </div>
            <div>
              <span className="hero-metric-value tabular">{dataset.classes} classes</span>
              <span className="hero-metric-label">
                {dataset.image_size}×{dataset.image_size} RGB, runs on device
              </span>
            </div>
          </div>
        </div>

        <aside className="hero-specimen-frame" aria-label="PlantVillage validation specimen plate">
          <div className="hero-plate-inner">
            <div className="hero-plate-top">
              <span>Herbarium reference plate</span>
              <span className="mono">
                {dataset.image_size}×{dataset.image_size} RGB
              </span>
            </div>

            <div className="hero-plate-figure">
              <img
                src={featuredSample.file}
                alt={`PlantVillage validation leaf specimen showing ${featuredLabel.fullLabel}`}
                width={featuredSample.width}
                height={featuredSample.height}
                fetchPriority="high"
                className="hero-plate-photo"
              />
              <div className="hero-venation-panel">
                <svg
                  viewBox="0 0 180 150"
                  fill="none"
                  className="hero-venation-svg"
                  aria-hidden="true"
                >
                  <path
                    d="M34 134C38 74 72 26 146 18C136 88 94 128 34 134Z"
                    stroke="currentColor"
                    strokeWidth="1.4"
                    fill="#E3F1E8"
                  />
                  <path
                    d="M26 140C54 114 96 72 142 22"
                    stroke="currentColor"
                    strokeWidth="1.5"
                    strokeLinecap="round"
                  />
                  <path
                    d="M58 110C57 86 64 68 74 52M82 88C84 68 92 52 104 38M104 65C108 50 116 38 126 30"
                    stroke="currentColor"
                    strokeWidth="1"
                    strokeLinecap="round"
                    opacity="0.7"
                  />
                  <path
                    d="M66 102C84 102 100 96 114 86M88 80C104 78 118 70 128 58"
                    stroke="currentColor"
                    strokeWidth="1"
                    strokeLinecap="round"
                    opacity="0.7"
                  />
                  <circle cx="92" cy="70" r="4" fill="#9E3C16" opacity="0.85" />
                  <circle cx="74" cy="92" r="3" fill="#9E3C16" opacity="0.75" />
                  <circle cx="110" cy="52" r="2.5" fill="#9E3C16" opacity="0.7" />
                </svg>

                <div style={{ fontSize: '0.8rem', color: 'var(--ink-600)', lineHeight: 1.45 }}>
                  <div style={{ fontWeight: 600, color: 'var(--ink-900)', marginBottom: 2 }}>
                    ResNet-50 (conv4 + conv5)
                  </div>
                  <div>Seed {finalModel.seeds[0]?.seed}, uint8 TensorFlow.js graph model</div>
                </div>
              </div>
            </div>

            <div className="hero-plate-meta">
              <span className="hero-plate-caption">{featuredLabel.fullLabel}</span>
              <span className="hero-plate-spec">Validation split</span>
            </div>
          </div>
        </aside>
      </div>
    </section>
  );
}
