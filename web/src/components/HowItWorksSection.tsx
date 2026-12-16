import type { ResultsData } from '../types';
import { formatScore } from '../lib/labels';

interface HowItWorksProps {
  results: ResultsData;
}

export function HowItWorksSection({ results }: HowItWorksProps) {
  const { dataset, models_vs_baselines: rows } = results;
  const modelA = rows.find((r) => r.model.startsWith('A:'));
  const modelB = rows.find((r) => r.model.startsWith('B:'));
  const modelC = rows.find((r) => r.model.startsWith('Final'));

  return (
    <section id="how-it-works" className="section section--tint" aria-labelledby="how-heading">
      <div className="container">
        <div className="section-header">
          <h2 id="how-heading" className="section-title">
            How it works
          </h2>
          <p className="section-lead">
            Every training run, Python evaluation, and browser prediction shares the exact same
            four-stage inference pipeline, ensuring no mismatch between offline validation and
            on-device classification.
          </p>
        </div>

        <figure className="plate figure-block">
          <div className="pipeline-svg-wrap">
            <svg
              viewBox="0 0 980 180"
              role="img"
              aria-label={`Inference pipeline: Leaf photo to bilinear resize ${dataset.image_size} by ${dataset.image_size} pixels scaled to zero-one RGB, into ResNet-50 with internal BGR and ImageNet mean preprocessing, out to a ${dataset.classes}-way softmax over crop and disease classes.`}
              style={{ width: '100%', minWidth: 640, height: 'auto' }}
            >
              <defs>
                <marker
                  id="pipe-arrow"
                  viewBox="0 0 10 10"
                  refX="8.5"
                  refY="5"
                  markerWidth="7"
                  markerHeight="7"
                  orient="auto-start-reverse"
                >
                  <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#46584E" />
                </marker>
              </defs>

              {/* Step 1 */}
              <g transform="translate(8, 22)">
                <rect
                  width="196"
                  height="128"
                  rx="6"
                  fill="#F4F6F1"
                  stroke="#CFD9D1"
                  strokeWidth="1.25"
                />
                <text x="16" y="34" fontSize="13" fill="#46584E" fontFamily="IBM Plex Sans, sans-serif">
                  Input
                </text>
                <text
                  x="16"
                  y="62"
                  fontSize="18"
                  fontWeight="500"
                  fill="#13221B"
                  fontFamily="Newsreader, Georgia, serif"
                >
                  Leaf photo
                </text>
                <text x="16" y="88" fontSize="12.5" fill="#33453C" fontFamily="IBM Plex Sans, sans-serif">
                  Decoded to RGB pixels
                </text>
                <text x="16" y="108" fontSize="12" fill="#46584E" fontFamily="IBM Plex Mono, monospace">
                  [H, W, 3] uint8
                </text>
              </g>

              <line
                x1="204"
                y1="86"
                x2="246"
                y2="86"
                stroke="#46584E"
                strokeWidth="1.5"
                markerEnd="url(#pipe-arrow)"
              />

              {/* Step 2 */}
              <g transform="translate(254, 22)">
                <rect
                  width="216"
                  height="128"
                  rx="6"
                  fill="#F4F6F1"
                  stroke="#CFD9D1"
                  strokeWidth="1.25"
                />
                <text x="16" y="34" fontSize="13" fill="#46584E" fontFamily="IBM Plex Sans, sans-serif">
                  Preprocess
                </text>
                <text
                  x="16"
                  y="62"
                  fontSize="18"
                  fontWeight="500"
                  fill="#13221B"
                  fontFamily="Newsreader, Georgia, serif"
                >
                  Resize {dataset.image_size}×{dataset.image_size}
                </text>
                <text x="16" y="88" fontSize="12.5" fill="#33453C" fontFamily="IBM Plex Sans, sans-serif">
                  Bilinear squash, ÷ 255
                </text>
                <text x="16" y="108" fontSize="12" fill="#46584E" fontFamily="IBM Plex Mono, monospace">
                  [1, {dataset.image_size}, {dataset.image_size}, 3] in [0, 1]
                </text>
              </g>

              <line
                x1="470"
                y1="86"
                x2="512"
                y2="86"
                stroke="#46584E"
                strokeWidth="1.5"
                markerEnd="url(#pipe-arrow)"
              />

              {/* Step 3 */}
              <g transform="translate(520, 22)">
                <rect
                  width="224"
                  height="128"
                  rx="6"
                  fill="#0F231A"
                  stroke="#284B3A"
                  strokeWidth="1.25"
                />
                <text x="16" y="34" fontSize="13" fill="#B4C8BC" fontFamily="IBM Plex Sans, sans-serif">
                  Backbone (TF.js uint8)
                </text>
                <text
                  x="16"
                  y="62"
                  fontSize="18"
                  fontWeight="500"
                  fill="#F4F6F1"
                  fontFamily="Newsreader, Georgia, serif"
                >
                  ResNet-50
                </text>
                <text x="16" y="88" fontSize="12.5" fill="#DCE6DF" fontFamily="IBM Plex Sans, sans-serif">
                  conv4 + conv5 fine-tuned
                </text>
                <text x="16" y="108" fontSize="11.5" fill="#7AD6A2" fontFamily="IBM Plex Mono, monospace">
                  BGR + mean inside graph
                </text>
              </g>

              <line
                x1="744"
                y1="86"
                x2="786"
                y2="86"
                stroke="#46584E"
                strokeWidth="1.5"
                markerEnd="url(#pipe-arrow)"
              />

              {/* Step 4 */}
              <g transform="translate(794, 22)">
                <rect
                  width="178"
                  height="128"
                  rx="6"
                  fill="#E3F1E8"
                  stroke="#1B6540"
                  strokeWidth="1.25"
                />
                <text x="16" y="34" fontSize="13" fill="#1B6540" fontFamily="IBM Plex Sans, sans-serif">
                  Classifier head
                </text>
                <text
                  x="16"
                  y="62"
                  fontSize="18"
                  fontWeight="500"
                  fill="#13221B"
                  fontFamily="Newsreader, Georgia, serif"
                >
                  {dataset.classes}-way softmax
                </text>
                <text x="16" y="88" fontSize="12.5" fill="#33453C" fontFamily="IBM Plex Sans, sans-serif">
                  GAP → Dropout → Dense
                </text>
                <text x="16" y="108" fontSize="12" fill="#1B6540" fontFamily="IBM Plex Mono, monospace">
                  [1, {dataset.classes}] probs
                </text>
              </g>
            </svg>
          </div>
          <figcaption className="figure-caption">
            <span className="figure-label">Figure 1.</span>
            End-to-end browser inference graph. Photos are squashed to{' '}
            <span className="mono">
              {dataset.image_size}×{dataset.image_size}
            </span>{' '}
            and scaled to <span className="mono">[0, 1]</span> to match{' '}
            <span className="mono">src.data.preprocess</span>; ResNet channel flipping and
            ImageNet mean subtraction execute inside the exported model graph.
          </figcaption>
        </figure>

        <div className="models-three-grid" aria-label="Three neural model architectures compared">
          <article className="model-column">
            <div className="model-col-head">
              <h3 className="model-col-title">Model A</h3>
              {modelA && (
                <span className="model-col-score tabular">
                  F1 {formatScore(modelA.val_macro_f1, 3)}
                </span>
              )}
            </div>
            <p className="model-col-desc">
              A four-block convolutional network trained from scratch at a larger learning rate,
              serving as the non-pretrained control arm for our precision experiments.
            </p>
          </article>

          <article className="model-column">
            <div className="model-col-head">
              <h3 className="model-col-title">Model B</h3>
              {modelB && (
                <span className="model-col-score tabular">
                  F1 {formatScore(modelB.val_macro_f1, 3)}
                </span>
              )}
            </div>
            <p className="model-col-desc">
              An ImageNet-pretrained ResNet-50 used as a completely frozen feature extractor,
              training only the {dataset.classes}-class linear classification head.
            </p>
          </article>

          <article className="model-column model-column--accent">
            <div className="model-col-head">
              <h3 className="model-col-title">Model C (deployed)</h3>
              {modelC && (
                <span className="model-col-score tabular">
                  F1 {formatScore(modelC.val_macro_f1, 3)}
                </span>
              )}
            </div>
            <p className="model-col-desc">
              The same ImageNet ResNet-50 with its top convolutional stages unfrozen (
              <span className="mono">conv4</span> and <span className="mono">conv5</span> in the
              final recipe) and fine-tuned end-to-end with Adam and balanced class weights.
            </p>
          </article>
        </div>

        <div className="split-note-grid">
          <div>
            <h3 className="split-note-title">Leak-free, leaf-grouped validation split</h3>
            <p className="split-note-body">
              PlantVillage often contains multiple photos of the same physical leaf. Splitting
              randomly by image leaks near-identical leaves across train and validation. We group
              strictly by leaf identifier, drop duplicate file hashes across splits, fit balanced
              class weights on training only, and keep the official test split held out until
              final evaluation ({dataset.split}).
            </p>
          </div>
          <div className="split-stats">
            <div>
              <span className="split-stat-num tabular">
                {dataset.val_images.toLocaleString()}
              </span>
              <span className="split-stat-label">Validation leaf images</span>
            </div>
            <div>
              <span className="split-stat-num tabular">{dataset.classes}</span>
              <span className="split-stat-label">Crop &amp; disease classes</span>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
