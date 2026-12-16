import { useCallback, useEffect, useRef, useState, type ChangeEvent, type DragEvent } from 'react';
import type { InferenceResult, ModelStatus, ResultsData, SampleSpecimen } from '../types';
import {
  classifyImageElement,
  ensureModelLoaded,
  loadImageFromUrl,
  LOW_CONFIDENCE_THRESHOLD,
  MODEL_SIZE_MB,
} from '../lib/inference';
import { formatPercent, parseClassName } from '../lib/labels';

interface DemoSectionProps {
  results: ResultsData;
  classes: string[];
  samples: SampleSpecimen[];
}

interface ActivePhoto {
  url: string;
  alt: string;
  sourceName: string;
  groundTruthRaw?: string;
  isObjectUrl: boolean;
}

export function DemoSection({ results, classes, samples }: DemoSectionProps) {
  const sectionRef = useRef<HTMLElement | null>(null);
  const uploadInputRef = useRef<HTMLInputElement | null>(null);
  const cameraInputRef = useRef<HTMLInputElement | null>(null);
  const activeUrlRef = useRef<string | null>(null);
  const runIdRef = useRef(0);

  const [modelStatus, setModelStatus] = useState<ModelStatus>('idle');
  const [loadProgress, setLoadProgress] = useState(0);
  const [backend, setBackend] = useState<string>('');
  const [loadError, setLoadError] = useState<string | null>(null);

  const [activePhoto, setActivePhoto] = useState<ActivePhoto | null>(null);
  const [selectedSampleId, setSelectedSampleId] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isPredicting, setIsPredicting] = useState(false);
  const [predictionError, setPredictionError] = useState<string | null>(null);
  const [result, setResult] = useState<InferenceResult | null>(null);

  const triggerModelLoad = useCallback(async () => {
    setLoadError(null);
    setModelStatus((prev) => (prev === 'idle' || prev === 'error' ? 'loading' : prev));
    try {
      const engine = await ensureModelLoaded({
        onProgress: (fraction) => {
          setLoadProgress(fraction);
        },
        onWarmupStart: () => {
          setModelStatus('warming');
        },
      });
      setBackend(engine.backend);
      setLoadProgress(1);
      setModelStatus('ready');
      return engine;
    } catch (err) {
      const message =
        err instanceof Error
          ? err.message
          : 'Could not load the browser model. Reload the page to try again.';
      setLoadError(message);
      setModelStatus('error');
      throw err;
    }
  }, []);

  // Lazy-load the 23 MB TF.js model once the visitor scrolls into #demo (or clicks #demo / interacts).
  useEffect(() => {
    const node = sectionRef.current;
    if (!node || typeof IntersectionObserver === 'undefined') return;

    let started = false;
    let observer: IntersectionObserver | null = null;

    const startIfVisible = () => {
      if (started) return;
      const rect = node.getBoundingClientRect();
      if (rect.top < window.innerHeight * 0.85 && rect.bottom > 0) {
        started = true;
        observer?.disconnect();
        void triggerModelLoad().catch(() => {
          // Error state is handled inside triggerModelLoad.
        });
      }
    };

    const attachObserver = () => {
      if (started || observer) return;
      observer = new IntersectionObserver(
        (entries) => {
          if (entries.some((entry) => entry.isIntersecting)) {
            started = true;
            observer?.disconnect();
            void triggerModelLoad().catch(() => {
              // Error state is handled inside triggerModelLoad.
            });
          }
        },
        { threshold: 0.25 },
      );
      observer.observe(node);
      startIfVisible();
    };

    const onScrollOrHash = () => {
      if (window.scrollY > 120 || window.location.hash === '#demo') {
        window.removeEventListener('scroll', onScrollOrHash);
        window.removeEventListener('hashchange', onScrollOrHash);
        attachObserver();
      }
    };

    if (window.scrollY > 120 || window.location.hash === '#demo') {
      attachObserver();
    } else {
      window.addEventListener('scroll', onScrollOrHash, { passive: true });
      window.addEventListener('hashchange', onScrollOrHash);
    }

    return () => {
      window.removeEventListener('scroll', onScrollOrHash);
      window.removeEventListener('hashchange', onScrollOrHash);
      observer?.disconnect();
    };
  }, [triggerModelLoad]);

  // Revoke object URL on unmount.
  useEffect(() => {
    return () => {
      if (activeUrlRef.current) {
        URL.revokeObjectURL(activeUrlRef.current);
      }
    };
  }, []);

  const classifyUrl = useCallback(
    async (photo: ActivePhoto) => {
      const currentRun = ++runIdRef.current;
      setPredictionError(null);
      setIsPredicting(true);

      try {
        await triggerModelLoad();
        const img = await loadImageFromUrl(photo.url);
        const inference = await classifyImageElement(img, classes, 3);
        if (currentRun !== runIdRef.current) return;
        setResult(inference);
      } catch (err) {
        if (currentRun !== runIdRef.current) return;
        const message =
          err instanceof Error
            ? err.message
            : 'Could not classify this image. Try another leaf photo.';
        setPredictionError(message);
        setResult(null);
      } finally {
        if (currentRun === runIdRef.current) {
          setIsPredicting(false);
        }
      }
    },
    [classes, triggerModelLoad],
  );

  const handleSampleClick = useCallback(
    (sample: SampleSpecimen) => {
      if (activeUrlRef.current) {
        URL.revokeObjectURL(activeUrlRef.current);
        activeUrlRef.current = null;
      }
      const parsed = parseClassName(sample.label);
      const nextPhoto: ActivePhoto = {
        url: sample.file,
        alt: `Validation leaf sample: ${parsed.fullLabel}`,
        sourceName: `Validation specimen (${parsed.fullLabel})`,
        groundTruthRaw: sample.label,
        isObjectUrl: false,
      };
      setSelectedSampleId(sample.id);
      setActivePhoto(nextPhoto);
      void classifyUrl(nextPhoto);
    },
    [classifyUrl],
  );

  const handleFile = useCallback(
    (file: File | undefined | null) => {
      if (!file) return;
      if (!file.type.startsWith('image/')) {
        setPredictionError('Select an image file (JPEG, PNG, or WebP) of a single leaf.');
        return;
      }
      if (activeUrlRef.current) {
        URL.revokeObjectURL(activeUrlRef.current);
      }
      const objectUrl = URL.createObjectURL(file);
      activeUrlRef.current = objectUrl;

      const nextPhoto: ActivePhoto = {
        url: objectUrl,
        alt: `Uploaded leaf photo: ${file.name}`,
        sourceName: file.name,
        isObjectUrl: true,
      };
      setSelectedSampleId(null);
      setActivePhoto(nextPhoto);
      void classifyUrl(nextPhoto);
    },
    [classifyUrl],
  );

  const onFileInputChange = (e: ChangeEvent<HTMLInputElement>) => {
    handleFile(e.target.files?.[0]);
    e.target.value = '';
  };

  const onDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    handleFile(e.dataTransfer.files?.[0]);
  };

  const downloadedMb = (loadProgress * MODEL_SIZE_MB).toFixed(1);
  const groundTruth = activePhoto?.groundTruthRaw
    ? parseClassName(activePhoto.groundTruthRaw)
    : null;
  const topPrediction = result?.top[0];
  const matchesGroundTruth =
    groundTruth && topPrediction ? topPrediction.label.raw === groundTruth.raw : null;

  return (
    <section
      id="demo"
      ref={sectionRef}
      className="section section--paper"
      aria-labelledby="demo-heading"
    >
      <div className="container">
        <div className="section-header">
          <h2 id="demo-heading" className="section-title">
            Try it in your browser
          </h2>
          <p className="section-lead">
            Drop a single leaf photo, capture one with your phone camera, or click any of the
            six PlantVillage validation specimens below. The {MODEL_SIZE_MB} MB model downloads
            once and runs directly on your device.
          </p>
        </div>

        <div className="demo-grid">
          {/* Left Specimen Tray */}
          <div className="plate">
            <div
              className={`demo-dropzone ${isDragging ? 'is-dragging' : ''}`}
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={onDrop}
            >
              <div className="demo-preview-box">
                {activePhoto ? (
                  <img
                    src={activePhoto.url}
                    alt={activePhoto.alt}
                    className="demo-preview-img"
                  />
                ) : (
                  <div className="demo-empty-stage">
                    <svg
                      width="40"
                      height="40"
                      viewBox="0 0 48 48"
                      fill="none"
                      aria-hidden="true"
                    >
                      <path
                        d="M11 37C12 22 22 11 38 10C37 26 26 36 11 37Z"
                        stroke="currentColor"
                        strokeWidth="2"
                        strokeLinejoin="round"
                      />
                      <path
                        d="M10 38L34 14"
                        stroke="currentColor"
                        strokeWidth="1.8"
                        strokeLinecap="round"
                      />
                    </svg>
                    <p className="demo-empty-title">Drop a leaf photo here</p>
                    <p className="demo-empty-sub">
                      JPEG, PNG, or WebP. Resized to {results.dataset.image_size}×
                      {results.dataset.image_size} RGB without cropping.
                    </p>
                  </div>
                )}
              </div>

              <div className="demo-upload-controls">
                <button
                  type="button"
                  className="btn btn--primary"
                  onClick={() => uploadInputRef.current?.click()}
                >
                  Choose leaf photo
                </button>
                <button
                  type="button"
                  className="btn btn--outline"
                  onClick={() => cameraInputRef.current?.click()}
                >
                  Use camera
                </button>
              </div>

              <input
                ref={uploadInputRef}
                type="file"
                accept="image/*"
                className="sr-only"
                aria-label="Upload a leaf photo"
                onChange={onFileInputChange}
              />
              <input
                ref={cameraInputRef}
                type="file"
                accept="image/*"
                capture="environment"
                className="sr-only"
                aria-label="Take a leaf photo with your camera"
                onChange={onFileInputChange}
              />
            </div>

            <h3 className="samples-heading">
              Six PlantVillage validation specimens (held out from training)
            </h3>
            <div className="samples-grid" role="group" aria-label="Built-in validation leaf samples">
              {samples.map((sample) => {
                const parsed = parseClassName(sample.label);
                const selected = selectedSampleId === sample.id;
                return (
                  <button
                    key={sample.id}
                    type="button"
                    className="sample-tile"
                    aria-pressed={selected}
                    onClick={() => handleSampleClick(sample)}
                  >
                    <img
                      src={sample.file}
                      alt={parsed.fullLabel}
                      width={sample.width}
                      height={sample.height}
                      loading="lazy"
                      className="sample-thumb"
                    />
                    <span className="sample-crop">{parsed.crop}</span>
                    <span className="sample-cond">{parsed.condition}</span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Right Diagnostic Readout */}
          <div className="plate" aria-live="polite">
            <div className="model-status-bar">
              <div className="model-status-row">
                <span className="status-indicator">
                  <span
                    className={`status-dot ${
                      modelStatus === 'ready'
                        ? 'status-dot--ready'
                        : modelStatus === 'loading' || modelStatus === 'warming'
                          ? 'status-dot--loading'
                          : ''
                    }`}
                    aria-hidden="true"
                  />
                  {modelStatus === 'idle' && 'Model loads automatically on demand'}
                  {modelStatus === 'loading' && 'Downloading browser model'}
                  {modelStatus === 'warming' && 'Running warm-up pass'}
                  {modelStatus === 'ready' && `Model ready (${backend})`}
                  {modelStatus === 'error' && 'Model failed to load'}
                </span>
                <span className="tabular" style={{ color: 'var(--ink-600)' }}>
                  {modelStatus === 'loading'
                    ? `${downloadedMb} / ${MODEL_SIZE_MB}.0 MB (${Math.round(loadProgress * 100)}%)`
                    : modelStatus === 'ready'
                      ? `${MODEL_SIZE_MB} MB uint8`
                      : modelStatus === 'warming'
                        ? '100%'
                        : `${MODEL_SIZE_MB} MB`}
                </span>
              </div>

              {(modelStatus === 'loading' || modelStatus === 'warming') && (
                <div
                  className="progress-track"
                  role="progressbar"
                  aria-label="Model download progress"
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={Math.round(loadProgress * 100)}
                >
                  <div
                    className="progress-fill"
                    style={{ width: `${Math.max(4, Math.round(loadProgress * 100))}%` }}
                  />
                </div>
              )}

              {modelStatus === 'idle' && (
                <div style={{ marginTop: 'var(--space-2)' }}>
                  <button
                    type="button"
                    className="btn btn--outline btn--sm"
                    onClick={() => void triggerModelLoad()}
                  >
                    Load model now ({MODEL_SIZE_MB} MB)
                  </button>
                </div>
              )}

              {loadError && (
                <div className="demo-error" role="alert" style={{ marginTop: 'var(--space-3)' }}>
                  {loadError}{' '}
                  <button
                    type="button"
                    className="btn btn--outline btn--sm"
                    style={{ marginLeft: 'var(--space-2)' }}
                    onClick={() => void triggerModelLoad()}
                  >
                    Retry
                  </button>
                </div>
              )}
            </div>

            {predictionError && (
              <div className="demo-error" role="alert">
                {predictionError}
              </div>
            )}

            {!activePhoto && !predictionError && (
              <div style={{ paddingBlock: 'var(--space-8)', color: 'var(--ink-600)' }}>
                <p style={{ margin: '0 0 var(--space-2)', fontWeight: 500, color: 'var(--ink-900)' }}>
                  No leaf selected yet
                </p>
                <p style={{ margin: 0, fontSize: '0.9375rem', maxWidth: '46ch' }}>
                  Click one of the six validation leaves on the left or upload your own leaf
                  photo to inspect the top-3 predicted classes and confidence scores.
                </p>
              </div>
            )}

            {activePhoto && isPredicting && (
              <div style={{ paddingBlock: 'var(--space-8)', color: 'var(--ink-700)' }}>
                <p style={{ margin: 0, fontWeight: 500 }}>
                  {modelStatus === 'ready'
                    ? 'Classifying leaf photo…'
                    : 'Waiting for model download and warm-up to finish…'}
                </p>
              </div>
            )}

            {result && !isPredicting && topPrediction && (
              <div>
                {result.isLowConfidence ? (
                  <div className="diagnosis-card diagnosis-card--uncertain" role="status">
                    <h3 className="diagnosis-uncertain-heading">
                      Not sure: try a closer, well-lit photo of a single leaf
                    </h3>
                    <p className="diagnosis-uncertain-body">
                      Top prediction confidence is{' '}
                      <strong className="tabular">
                        {formatPercent(topPrediction.probability, 1)}
                      </strong>{' '}
                      (below the {Math.round(LOW_CONFIDENCE_THRESHOLD * 100)}% threshold).
                      Place one leaf against a plain surface in even light and photograph it
                      squarely.
                    </p>
                  </div>
                ) : (
                  <div className="diagnosis-card">
                    <p className="diagnosis-crop">{topPrediction.label.crop}</p>
                    <div className="diagnosis-title-row">
                      <h3 className="diagnosis-condition">{topPrediction.label.condition}</h3>
                      <span className="diagnosis-prob tabular">
                        {formatPercent(topPrediction.probability, 1)}
                      </span>
                    </div>

                    {groundTruth && (
                      <div className="ground-truth-note">
                        <span>
                          Validation label: <strong>{groundTruth.fullLabel}</strong>
                        </span>
                        <span className={matchesGroundTruth ? 'truth-match' : 'truth-mismatch'}>
                          {matchesGroundTruth ? 'Matches ground truth' : 'Differs from label'}
                        </span>
                      </div>
                    )}
                  </div>
                )}

                <h4
                  style={{
                    margin: '0 0 var(--space-3)',
                    fontSize: '0.875rem',
                    fontWeight: 600,
                    color: 'var(--ink-700)',
                  }}
                >
                  {result.isLowConfidence ? 'Closest candidates (low confidence)' : 'Top-3 predictions'}
                </h4>

                <ol className="prediction-list">
                  {result.top.map((item, idx) => (
                    <li key={item.label.raw}>
                      <div className="prediction-item-head">
                        <span className="prediction-label-group">
                          <span className="prediction-crop-name">{item.label.crop}</span>
                          <span className="prediction-cond-name">{item.label.condition}</span>
                        </span>
                        <span className="prediction-pct tabular">
                          {formatPercent(item.probability, 1)}
                        </span>
                      </div>
                      <div className="prediction-bar-track">
                        <div
                          className={`prediction-bar-fill ${
                            result.isLowConfidence
                              ? 'prediction-bar-fill--uncertain'
                              : idx > 0
                                ? 'prediction-bar-fill--secondary'
                                : ''
                          }`}
                          style={{
                            width: `${Math.max(1.5, Math.min(100, item.probability * 100))}%`,
                          }}
                        />
                      </div>
                    </li>
                  ))}
                </ol>

                <div className="inference-meta tabular">
                  <span>
                    Inference: <strong>{result.inferenceMs.toFixed(1)} ms</strong>
                  </span>
                  <span>
                    Backend: <strong>{result.backend}</strong>
                  </span>
                  <span>
                    Input: <span className="mono">{results.dataset.image_size}×{results.dataset.image_size}</span>
                  </span>
                </div>
              </div>
            )}

            <p className="privacy-line">
              <svg
                width="16"
                height="16"
                viewBox="0 0 20 20"
                fill="none"
                style={{ flexShrink: 0, marginTop: 3, color: 'var(--leaf-700)' }}
                aria-hidden="true"
              >
                <path
                  d="M10 2L4 4.5V9.5C4 13.6 6.6 17.2 10 18.5C13.4 17.2 16 13.6 16 9.5V4.5L10 2Z"
                  stroke="currentColor"
                  strokeWidth="1.6"
                  strokeLinejoin="round"
                />
                <path
                  d="M7.5 10L9.2 11.7L12.8 8.1"
                  stroke="currentColor"
                  strokeWidth="1.6"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
              <span>
                All processing stays on your device. Photos are decoded and scored in your
                browser and are never sent to a server.
              </span>
            </p>
          </div>
        </div>

        <p className="demo-footnote">
          <strong>Domain note:</strong> This model was trained on {results.dataset.name} lab
          photos of single leaves on plain backgrounds. Real field photos with cluttered
          foliage, shadows, and varied lighting are significantly harder; the lab-to-field
          PlantDoc gap is measured in the full report.
        </p>
      </div>
    </section>
  );
}
