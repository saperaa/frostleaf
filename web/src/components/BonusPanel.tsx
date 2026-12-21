import { useEffect, useRef } from 'react';

interface BonusItem {
  title: string;
  result: string;
  detail: string;
  link: { href: string; label: string };
}

const REPO = 'https://github.com/saperaa/frostleaf';

const BONUS_ITEMS: BonusItem[] = [
  {
    title: 'Deployed public demo',
    result: 'This website',
    detail:
      'The final ResNet-50 runs on a Vercel server: upload a leaf photo, get the top-3 classes, an occlusion heatmap, and a "not sure" flag below 90% confidence.',
    link: { href: '#demo', label: 'Try it' },
  },
  {
    title: 'Unit tests with continuous integration',
    result: '230 tests on every pull request',
    detail:
      'GitHub Actions runs lint, the split leakage check, the pytest suite with coverage, notebook checks and a build of the report on every pull request and push to main.',
    link: { href: `${REPO}/actions`, label: 'CI runs' },
  },
  {
    title: 'Second dataset for generalization',
    result: 'PlantDoc: 0.17 vs 0.98 macro-F1',
    detail:
      '2,186 real field photos in 27 shared classes. The same model scores 0.983 on the lab test set but 0.17 on leaf crops and 0.13 on full photos: the lab-to-field gap.',
    link: { href: `${REPO}/blob/main/experiments/figures/final/summary.md`, label: 'Field results' },
  },
  {
    title: 'Model size and speed optimization',
    result: 'int8: 4× smaller, 7× faster',
    detail:
      'Post-training int8 quantization (TensorFlow Lite): 95.1 → 24.0 MB and 40.9 → 5.8 ms per image on CPU, validation macro-F1 0.9849 → 0.9856, same answer as the original on 99.88% of images.',
    link: { href: `${REPO}/blob/main/experiments/optimization/results.md`, label: 'Measurements' },
  },
];

interface BonusPanelProps {
  open: boolean;
  onClose: () => void;
}

export function BonusPanel({ open, onClose }: BonusPanelProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) dialog.showModal();
    if (!open && dialog.open) dialog.close();
  }, [open]);

  return (
    <dialog
      ref={dialogRef}
      className="bonus-dialog"
      aria-labelledby="bonus-title"
      onClose={onClose}
      onClick={(e) => {
        // A click on the backdrop (outside the panel) closes it.
        if (e.target === dialogRef.current) onClose();
      }}
    >
      <div className="bonus-panel">
        <header className="bonus-head">
          <div>
            <p className="bonus-kicker">Beyond the requirements</p>
            <h2 id="bonus-title" className="bonus-title">
              Bonus work: 4 of 4
            </h2>
          </div>
          <button type="button" className="bonus-close" onClick={onClose} aria-label="Close bonus panel">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <path d="M6 6L18 18M18 6L6 18" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
            </svg>
          </button>
        </header>

        <ol className="bonus-list">
          {BONUS_ITEMS.map((item) => (
            <li key={item.title} className="bonus-item">
              <span className="bonus-check" aria-hidden="true">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none">
                  <path d="M5 12.5L10 17.5L19 7" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
              </span>
              <div className="bonus-body">
                <h3 className="bonus-item-title">{item.title}</h3>
                <p className="bonus-result tabular">{item.result}</p>
                <p className="bonus-detail">{item.detail}</p>
                <a
                  className="bonus-link"
                  href={item.link.href}
                  {...(item.link.href.startsWith('#')
                    ? { onClick: onClose }
                    : { target: '_blank', rel: 'noreferrer' })}
                >
                  {item.link.label} →
                </a>
              </div>
            </li>
          ))}
        </ol>

        <p className="bonus-foot">
          Every number comes from files in the repository. Run <code className="mono">python -m src.optimize</code> to
          measure the compressed models again.
        </p>
      </div>
    </dialog>
  );
}
