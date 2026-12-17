import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent,
} from 'react';
import type { InferenceResult, ResultsData, SampleSpecimen } from '../types';
import {
  ApiRequestError,
  classifyImageBlob,
  computeOcclusionHeatmap,
  fetchSampleBlob,
  getServerState,
  LOW_CONFIDENCE_THRESHOLD,
  prepareImagePayload,
  subscribeServerState,
  warmModelServer,
  type OcclusionHeatmapResult,
  type ServerStatusSnapshot,
} from '../lib/inference';
import { formatPercent, parseClassName } from '../lib/labels';
import { useMagnetic } from '../hooks/useMotion';

interface DemoSectionProps {
  results: ResultsData;
  classes: string[];
  samples: SampleSpecimen[];
  reducedMotion: boolean;
  isActiveSlide: boolean;
}

interface ActivePhoto {
  url: string;
  alt: string;
  sourceName: string;
  groundTruthRaw?: string;
  isObjectUrl: boolean;
}

const IMAGE_FILE_EXT_RE = /\.(jpe?g|png|webp|gif|bmp|avif)$/i;

function heatRgba(v: number): [number, number, number, number] {
  const t = Math.max(0, Math.min(1, v));
  if (t < 0.1) return [0, 0, 0, 0];
  // Scientific perceptual ramp: frost cyan -> emerald -> bright amber -> vivid crimson
  if (t < 0.36) {
    const u = (t - 0.1) / 0.26;
    return [
      Math.round(56 * (1 - u) + 52 * u),
      Math.round(189 * (1 - u) + 211 * u),
      Math.round(248 * (1 - u) + 153 * u),
      Math.round(55 + 115 * u),
    ];
  }
  if (t < 0.68) {
    const u = (t - 0.36) / 0.32;
    return [
      Math.round(52 * (1 - u) + 251 * u),
      Math.round(211 * (1 - u) + 191 * u),
      Math.round(153 * (1 - u) + 36 * u),
      Math.round(170 + 48 * u),
    ];
  }
  const u = (t - 0.68) / 0.32;
  return [
    Math.round(251 * (1 - u) + 239 * u),
    Math.round(191 * (1 - u) + 68 * u),
    Math.round(36 * (1 - u) + 68 * u),
    Math.round(218 + 37 * u),
  ];
}

function formatInferenceMs(ms: number): string {
  return ms < 10 ? ms.toFixed(1) : String(Math.round(ms));
}

export function DemoSection({
  results,
  classes,
  samples,
  reducedMotion,
  isActiveSlide,
}: DemoSectionProps) {
  const sectionRef = useRef<HTMLElement | null>(null);
  const uploadInputRef = useRef<HTMLInputElement | null>(null);
  const cameraInputRef = useRef<HTMLInputElement | null>(null);
  const heatmapCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const stageImgRef = useRef<HTMLImageElement | null>(null);
  const stageImgFailedRef = useRef(false);
  const activeUrlRef = useRef<string | null>(null);
  const activeBlobRef = useRef<Blob | null>(null);
  const lastSampleRef = useRef<SampleSpecimen | null>(null);
  const lastFailedActionRef = useRef<'classify' | 'heatmap' | null>(null);
  const runIdRef = useRef(0);

  const [serverSnapshot, setServerSnapshot] = useState<ServerStatusSnapshot>(() => getServerState());
  const {
    status: serverStatus,
    backend: serverBackend,
    error: serverError,
  } = serverSnapshot;

  useEffect(() => {
    return subscribeServerState(setServerSnapshot);
  }, []);

  const [activePhoto, setActivePhoto] = useState<ActivePhoto | null>(null);
  const [selectedSampleId, setSelectedSampleId] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isPredicting, setIsPredicting] = useState(false);
  const [predictionError, setPredictionError] = useState<string | null>(null);
  const [canRetryPrediction, setCanRetryPrediction] = useState(false);
  const [result, setResult] = useState<InferenceResult | null>(null);
  const [stageImgTick, setStageImgTick] = useState(0);

  // Occlusion sensitivity state
  const [heatmap, setHeatmap] = useState<OcclusionHeatmapResult | null>(null);
  const [isComputingHeat, setIsComputingHeat] = useState(false);
  const [heatProgress, setHeatProgress] = useState(0);
  const [completedHeatRows, setCompletedHeatRows] = useState(0);
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [heatOpacity, setHeatOpacity] = useState(0.75);

  const uploadMag = useMagnetic<HTMLButtonElement>(reducedMotion);

  // Ensure the model server starts waking if the visitor lands directly on or scrolls to #demo.
  useEffect(() => {
    const node = sectionRef.current;
    if (!node || typeof IntersectionObserver === 'undefined') return;
    if (getServerState().status !== 'idle') return;

    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) {
          observer.disconnect();
          if (getServerState().status === 'idle') {
            void warmModelServer().catch(() => {});
          }
        }
      },
      { threshold: 0.15 },
    );
    observer.observe(node);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    return () => {
      if (activeUrlRef.current) {
        URL.revokeObjectURL(activeUrlRef.current);
      }
    };
  }, []);

  // Paint smooth upscaled occlusion sensitivity map onto overlay canvas.
  useEffect(() => {
    const canvas = heatmapCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    canvas.width = 320;
    canvas.height = 320;
    ctx.clearRect(0, 0, 320, 320);

    if (!heatmap || !showHeatmap) return;

    const g = heatmap.gridSize;
    const small = document.createElement('canvas');
    small.width = g;
    small.height = g;
    const sctx = small.getContext('2d');
    if (!sctx) return;

    const imgData = sctx.createImageData(g, g);
    for (let i = 0; i < g * g; i++) {
      const [r, gr, b, a] = heatRgba(heatmap.normalized[i] ?? 0);
      imgData.data[i * 4] = r;
      imgData.data[i * 4 + 1] = gr;
      imgData.data[i * 4 + 2] = b;
      imgData.data[i * 4 + 3] = a;
    }
    sctx.putImageData(imgData, 0, 0);

    // Match aspect-contained image bounding box inside the square stage
    const img = stageImgRef.current;
    let dx = 0;
    let dy = 0;
    let dw = 320;
    let dh = 320;
    if (img && img.naturalWidth > 0 && img.naturalHeight > 0) {
      const ratio = img.naturalWidth / img.naturalHeight;
      if (ratio > 1) {
        dh = 320 / ratio;
        dy = (320 - dh) / 2;
      } else if (ratio < 1) {
        dw = 320 * ratio;
        dx = (320 - dw) / 2;
      }
    }

    ctx.save();
    ctx.beginPath();
    ctx.rect(dx, dy, dw, dh);
    ctx.clip();
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    if ('filter' in ctx) {
      ctx.filter = 'blur(6px)';
    }
    ctx.drawImage(small, dx, dy, dw, dh);
    ctx.restore();
  }, [heatmap, showHeatmap, stageImgTick]);

  const runClassification = useCallback(
    async (blobOrPromise: Blob | Promise<Blob>, photo: ActivePhoto | null) => {
      const currentRun = ++runIdRef.current;
      setPredictionError(null);
      setCanRetryPrediction(false);
      setHeatmap(null);
      setIsComputingHeat(false);
      setHeatProgress(0);
      setCompletedHeatRows(0);
      setIsPredicting(true);
      lastFailedActionRef.current = null;

      try {
        const rawBlob = await blobOrPromise;
        const prepared = await prepareImagePayload(rawBlob);
        if (currentRun !== runIdRef.current) return;

        activeBlobRef.current = prepared;
        const inference = await classifyImageBlob(prepared, 3, classes);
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

        const isClientInputError =
          err instanceof ApiRequestError && (err.status === 400 || err.status === 413);
        const imgEl = stageImgRef.current;
        const previewBroken =
          !photo ||
          stageImgFailedRef.current ||
          isClientInputError ||
          (photo.isObjectUrl && Boolean(imgEl && imgEl.complete && imgEl.naturalWidth === 0));

        if (previewBroken) {
          activeBlobRef.current = null;
          if (activeUrlRef.current) {
            URL.revokeObjectURL(activeUrlRef.current);
            activeUrlRef.current = null;
          }
          setActivePhoto(null);
          lastFailedActionRef.current = null;
          setCanRetryPrediction(false);
        } else {
          lastFailedActionRef.current = 'classify';
          setCanRetryPrediction(true);
        }
      } finally {
        if (currentRun === runIdRef.current) {
          setIsPredicting(false);
        }
      }
    },
    [classes],
  );

  const handleComputeHeatmap = useCallback(async () => {
    const blob = activeBlobRef.current;
    const top = result?.top[0];
    if (!blob || !top) return;

    const currentRun = runIdRef.current;
    setPredictionError(null);
    setCanRetryPrediction(false);
    setIsComputingHeat(true);
    setHeatProgress(0);
    setCompletedHeatRows(0);
    setShowHeatmap(true);
    lastFailedActionRef.current = null;

    try {
      const heat = await computeOcclusionHeatmap(blob, top.index, {
        sampleId: selectedSampleId,
        baseLogit: result.targetLogit,
        baseProb: top.probability,
        onProgress: (fraction, partial) => {
          if (currentRun !== runIdRef.current) return;
          setHeatProgress(fraction);
          setCompletedHeatRows(
            partial.completedRows ?? Math.round(fraction * partial.gridSize),
          );
          setHeatmap(partial);
        },
      });
      if (currentRun !== runIdRef.current) return;
      setHeatProgress(1);
      setCompletedHeatRows(heat.gridSize);
      setHeatmap(heat);
    } catch (err) {
      if (currentRun !== runIdRef.current) return;
      setHeatmap(null);
      setHeatProgress(0);
      setCompletedHeatRows(0);
      setPredictionError(
        err instanceof Error ? err.message : 'Could not compute occlusion heatmap.',
      );
      lastFailedActionRef.current = 'heatmap';
      setCanRetryPrediction(true);
    } finally {
      if (currentRun === runIdRef.current) {
        setIsComputingHeat(false);
      }
    }
  }, [result, selectedSampleId]);

  const handleSampleClick = useCallback(
    (sample: SampleSpecimen) => {
      if (activeUrlRef.current) {
        URL.revokeObjectURL(activeUrlRef.current);
        activeUrlRef.current = null;
      }
      stageImgFailedRef.current = false;
      const parsed = parseClassName(sample.label);
      const nextPhoto: ActivePhoto = {
        url: sample.file,
        alt: `Validation leaf sample: ${parsed.fullLabel}`,
        sourceName: `Validation specimen (${parsed.fullLabel})`,
        groundTruthRaw: sample.label,
        isObjectUrl: false,
      };
      lastSampleRef.current = sample;
      setSelectedSampleId(sample.id);
      setActivePhoto(nextPhoto);
      void runClassification(fetchSampleBlob(sample.file), nextPhoto);
    },
    [runClassification],
  );

  const handleFile = useCallback(
    (file: File | undefined | null) => {
      if (!file) return;
      if (activeUrlRef.current) {
        URL.revokeObjectURL(activeUrlRef.current);
        activeUrlRef.current = null;
      }
      stageImgFailedRef.current = false;
      lastSampleRef.current = null;
      setSelectedSampleId(null);

      const looksLikeImage =
        file.type.startsWith('image/') || (!file.type && IMAGE_FILE_EXT_RE.test(file.name));

      if (!looksLikeImage) {
        activeBlobRef.current = null;
        setActivePhoto(null);
        setResult(null);
        setHeatmap(null);
        void runClassification(file, null);
        return;
      }

      const objectUrl = URL.createObjectURL(file);
      activeUrlRef.current = objectUrl;

      const nextPhoto: ActivePhoto = {
        url: objectUrl,
        alt: `Uploaded leaf photo: ${file.name}`,
        sourceName: file.name,
        isObjectUrl: true,
      };
      setActivePhoto(nextPhoto);
      void runClassification(file, nextPhoto);
    },
    [runClassification],
  );

  const handleRetry = useCallback(async () => {
    if (lastFailedActionRef.current === 'heatmap' && result && activeBlobRef.current) {
      await handleComputeHeatmap();
      return;
    }
    if (lastFailedActionRef.current === 'classify') {
      if (activeBlobRef.current && activePhoto) {
        await runClassification(activeBlobRef.current, activePhoto);
        return;
      }
      if (lastSampleRef.current) {
        handleSampleClick(lastSampleRef.current);
        return;
      }
    }
    await warmModelServer(true).catch(() => {});
  }, [activePhoto, handleComputeHeatmap, handleSampleClick, result, runClassification]);

  const onFileInputChange = (e: ChangeEvent<HTMLInputElement>) => {
    handleFile(e.target.files?.[0]);
    e.target.value = '';
  };

  const onDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    handleFile(e.dataTransfer.files?.[0]);
  };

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
      className={`section slide-section ${isActiveSlide ? 'is-active-slide' : ''}`}
      aria-labelledby="demo-heading"
    >
      <div className="container">
        <div className="section-header">
          <p className="section-kicker">Server-side ResNet-50 inference &amp; explainability</p>
          <h2 id="demo-heading" className="section-title">
            Try the model and see where it looks
          </h2>
          <p className="section-lead">
            Drop a single leaf photo, open your phone camera, or click any of six PlantVillage
            validation specimens. After classifying, run{' '}
            <strong>occlusion sensitivity</strong> to inspect which leaf regions drive the
            prediction.
          </p>
          <p className="section-lead" style={{ fontSize: '0.9375rem' }}>
            <strong>Works for 14 crops only:</strong> apple, blueberry, cherry, corn, grape,
            orange, peach, bell pepper, potato, raspberry, soybean, squash, strawberry and tomato
            (38 classes). Any other plant still gets one of these 38 answers. Best results: one
            leaf, plain background, even light.
          </p>
        </div>

        <div className="demo-grid">
          {/* Left Specimen Bench */}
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
              <div className="demo-stage-wrap">
                {activePhoto ? (
                  <>
                    <img
                      ref={stageImgRef}
                      src={activePhoto.url}
                      alt={activePhoto.alt}
                      className="demo-stage-img"
                      onLoad={() => setStageImgTick((n) => n + 1)}
                      onError={() => {
                        stageImgFailedRef.current = true;
                      }}
                    />
                    <canvas
                      ref={heatmapCanvasRef}
                      className="demo-heatmap-canvas"
                      style={{ opacity: showHeatmap && heatmap ? heatOpacity : 0 }}
                      aria-hidden="true"
                    />
                    {(isPredicting || isComputingHeat) && !reducedMotion && (
                      <div className="demo-scan-beam" aria-hidden="true" />
                    )}
                  </>
                ) : (
                  <div className="demo-empty-stage">
                    <svg width="42" height="42" viewBox="0 0 48 48" fill="none" aria-hidden="true">
                      <path
                        d="M11 37C12 22 22 11 38 10C37 26 26 36 11 37Z"
                        stroke="currentColor"
                        strokeWidth="2"
                        strokeLinejoin="round"
                      />
                      <path
                        d="M10 38L34 14"
                        stroke="var(--frost)"
                        strokeWidth="1.8"
                        strokeLinecap="round"
                      />
                    </svg>
                    <p style={{ margin: '0 0 4px', fontWeight: 500, color: 'var(--ink)' }}>
                      Drop a leaf photo here
                    </p>
                    <p style={{ margin: 0, fontSize: '0.85rem' }}>
                      JPEG, PNG, or WebP. Squashed to {results.dataset.image_size}×
                      {results.dataset.image_size} RGB.
                    </p>
                  </div>
                )}
              </div>

              <div className="demo-upload-controls">
                <button
                  ref={uploadMag.ref}
                  onMouseMove={uploadMag.onMouseMove}
                  onMouseLeave={uploadMag.onMouseLeave}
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
              Six PlantVillage validation leaves (held out from training)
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

          {/* Right Diagnostic Readout + Occlusion Heatmap */}
          <div className="plate" aria-live="polite">
            <div className="model-status-bar">
              <div className="model-status-row">
                <span className="status-indicator">
                  <span
                    className={`status-dot ${
                      serverStatus === 'ready'
                        ? 'status-dot--ready'
                        : serverStatus === 'waking'
                          ? 'status-dot--loading'
                          : ''
                    }`}
                    aria-hidden="true"
                  />
                  {serverStatus === 'idle' && 'Waking up the model server…'}
                  {serverStatus === 'waking' && 'Waking up the model server…'}
                  {serverStatus === 'ready' && 'Model server ready'}
                  {serverStatus === 'error' && 'Model server unavailable'}
                </span>
                <span className="tabular" style={{ color: 'var(--ink-muted)' }}>
                  {serverBackend || 'Vercel (WASM)'}
                </span>
              </div>

              {serverError && !predictionError && (
                <div
                  className="demo-error"
                  role="alert"
                  style={{ marginTop: 'var(--s3)', marginBottom: 0 }}
                >
                  <span>{serverError}</span>
                  <button
                    type="button"
                    className="btn btn--outline btn--sm"
                    style={{ marginLeft: 'var(--s2)' }}
                    onClick={() => void handleRetry()}
                  >
                    Retry
                  </button>
                </div>
              )}
            </div>

            {predictionError && !isPredicting && (
              <div className="demo-error" role="alert">
                <span>{predictionError}</span>
                {canRetryPrediction && (
                  <button
                    type="button"
                    className="btn btn--outline btn--sm"
                    style={{ marginLeft: 'var(--s2)' }}
                    onClick={() => void handleRetry()}
                  >
                    Retry
                  </button>
                )}
              </div>
            )}

            {!activePhoto && !isPredicting && !predictionError && (
              <div style={{ paddingBlock: 'var(--s8)', color: 'var(--ink-muted)' }}>
                <p style={{ margin: '0 0 var(--s2)', fontWeight: 500, color: 'var(--ink)' }}>
                  Select a leaf to inspect
                </p>
                <p style={{ margin: 0, fontSize: '0.9375rem', maxWidth: '46ch' }}>
                  Click one of the six validation leaves or upload your own leaf photo to see
                  top-3 confidence bars and compute an occlusion sensitivity map.
                </p>
              </div>
            )}

            {isPredicting && (
              <div style={{ paddingBlock: 'var(--s8)', color: 'var(--ink-secondary)' }}>
                <p style={{ margin: 0, fontWeight: 500 }}>
                  {serverStatus === 'ready' ? 'Classifying…' : 'Waking up the model server…'}
                </p>
              </div>
            )}

            {result && !isPredicting && topPrediction && (
              <div>
                {result.isLowConfidence ? (
                  <div className="diagnosis-card diagnosis-card--uncertain" role="status">
                    <h3 className="diagnosis-uncertain-heading">
                      Not sure: this may be a plant the model was not trained on
                    </h3>
                    <p className="diagnosis-uncertain-body">
                      Top confidence is{' '}
                      <strong className="tabular">
                        {formatPercent(topPrediction.probability, 1)}
                      </strong>{' '}
                      (below {Math.round(LOW_CONFIDENCE_THRESHOLD * 100)}%). Check that the leaf is one
                      of the 14 supported crops, then photograph one leaf flat against a plain
                      surface in even light. The top guesses are below.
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

                    {!groundTruth && (
                      <p className="ground-truth-note" style={{ display: 'block' }}>
                        Reliable only for the 38 trained classes on lab-style photos. On real field
                        photos (PlantDoc) the model is right less than one time in five, even when
                        it shows a high percentage.
                      </p>
                    )}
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
                    margin: '0 0 var(--s3)',
                    fontSize: '0.85rem',
                    fontWeight: 600,
                    color: 'var(--ink-secondary)',
                  }}
                >
                  {result.isLowConfidence ? 'Closest candidates (low confidence)' : 'Top-3 predictions'}
                </h4>

                <ol className="prediction-list">
                  {result.top.map((item, idx) => (
                    <li key={item.label.raw}>
                      <div className="prediction-item-head">
                        <span>
                          <strong style={{ color: 'var(--ink)' }}>{item.label.crop}</strong>{' '}
                          <span style={{ color: 'var(--ink-secondary)' }}>
                            {item.label.condition}
                          </span>
                        </span>
                        <span className="tabular" style={{ fontWeight: 500 }}>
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

                {/* Server Occlusion Sensitivity Heatmap Control */}
                <div className="occlusion-box">
                  <div className="occlusion-head">
                    <div>
                      <h4 className="occlusion-title">Occlusion sensitivity</h4>
                      <p className="occlusion-sub">
                        Slides a 32×32 grey patch at stride 16 (9×9 grid) and measures the drop in
                        the top class&apos;s pre-softmax logit, normalized to the peak drop.
                      </p>
                    </div>
                    <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                      {!heatmap || isComputingHeat ? (
                        <button
                          type="button"
                          className="btn btn--frost btn--sm"
                          disabled={isComputingHeat}
                          onClick={() => void handleComputeHeatmap()}
                        >
                          {isComputingHeat
                            ? `Scanning (${completedHeatRows}/9 rows)…`
                            : 'Where the model looks'}
                        </button>
                      ) : (
                        <button
                          type="button"
                          className="btn btn--outline btn--sm"
                          aria-pressed={showHeatmap}
                          onClick={() => setShowHeatmap((s) => !s)}
                        >
                          {showHeatmap ? 'Hide heatmap' : 'Show heatmap'}
                        </button>
                      )}
                    </div>
                  </div>

                  {isComputingHeat && (
                    <div
                      className="progress-track"
                      role="progressbar"
                      aria-label="Occlusion sensitivity progress"
                      aria-valuemin={0}
                      aria-valuemax={100}
                      aria-valuenow={Math.round(heatProgress * 100)}
                    >
                      <div
                        className="progress-fill"
                        style={{ width: `${Math.max(8, Math.round(heatProgress * 100))}%` }}
                      />
                    </div>
                  )}

                  {heatmap && !isComputingHeat && (
                    <>
                      <div className="occlusion-slider-row">
                        <label htmlFor="occlusion-opacity">Overlay opacity</label>
                        <input
                          id="occlusion-opacity"
                          type="range"
                          min={0}
                          max={100}
                          value={Math.round(heatOpacity * 100)}
                          className="sim-slider"
                          style={{ flex: 1 }}
                          onChange={(e) => {
                            setHeatOpacity(Number(e.target.value) / 100);
                            if (!showHeatmap) setShowHeatmap(true);
                          }}
                        />
                        <span className="mono tabular">{Math.round(heatOpacity * 100)}%</span>
                      </div>
                      <div className="occlusion-scale-bar" aria-hidden="true" />
                      <div className="occlusion-scale-labels tabular">
                        <span>No drop (0.0)</span>
                        <span>
                          Peak {heatmap.metric === 'logit' ? 'logit' : 'log-prob'} drop:{' '}
                          <strong>-{heatmap.maxDrop.toFixed(2)}</strong>
                          {heatmap.maxProbDrop >= 0.0005
                            ? ` (prob -${formatPercent(heatmap.maxProbDrop, 2)})`
                            : ''}{' '}
                          {heatmap.source === 'precomputed'
                            ? `(precomputed, ${(heatmap.elapsedMs / 1000).toFixed(2)} s)`
                            : heatmap.source === 'cache'
                              ? `(cached, ${(heatmap.elapsedMs / 1000).toFixed(2)} s)`
                              : `(${heatmap.passes} patches in ${heatmap.batches} parallel rows, ${(heatmap.elapsedMs / 1000).toFixed(2)} s)`}
                        </span>
                      </div>
                    </>
                  )}
                </div>

                <div className="inference-meta tabular">
                  <span>
                    Inference: <strong>{formatInferenceMs(result.inferenceMs)} ms</strong>
                  </span>
                  <span>
                    Server: <strong>{result.backend}</strong>
                  </span>
                  <span>
                    Input:{' '}
                    <span className="mono">
                      {results.dataset.image_size}×{results.dataset.image_size}
                    </span>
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
                style={{ flexShrink: 0, marginTop: 3, color: 'var(--leaf)' }}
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
                Photos are sent to the FrostLeaf server on Vercel, classified, and not stored.
              </span>
            </p>
          </div>
        </div>

        <p className="demo-footnote">
          <strong>Domain note:</strong> Trained on {results.dataset.name} lab photos of single
          leaves on plain backgrounds. Real field photos with complex foliage and mixed lighting
          are harder; the PlantDoc lab-to-field gap is measured in the report.
        </p>
      </div>
    </section>
  );
}
