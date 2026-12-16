import { lazy, Suspense, useCallback, useEffect, useRef, useState } from 'react';
import { initialClasses, initialResults, initialSamples } from 'virtual:frostleaf-data';
import type { ResultsData, SampleSpecimen } from './types';
import { Navbar, SLIDE_SECTIONS } from './components/Navbar';
import { Hero } from './components/Hero';
import { DemoSection } from './components/DemoSection';
import { ResearchStorySection } from './components/ResearchStorySection';
import { ResultsSection } from './components/ResultsSection';
import { TeamSection } from './components/TeamSection';
import { Footer } from './components/Footer';
import { useReducedMotion } from './hooks/useMotion';
import { warmModelServer } from './lib/inference';

const Bf16Simulator = lazy(() => import('./components/Bf16Simulator'));

function getInitialTheme(): 'dark' | 'light' {
  if (typeof document !== 'undefined') {
    const attr = document.documentElement.getAttribute('data-theme');
    if (attr === 'light' || attr === 'dark') return attr;
  }
  return 'dark';
}

export function App() {
  const [results, setResults] = useState<ResultsData>(initialResults);
  const [classes, setClasses] = useState<string[]>(initialClasses);
  const [samples, setSamples] = useState<SampleSpecimen[]>(initialSamples);
  const [theme, setTheme] = useState<'dark' | 'light'>(getInitialTheme);
  const [isPresenting, setIsPresenting] = useState(false);
  const [activeSlide, setActiveSlide] = useState(0);
  const [mountSimulator, setMountSimulator] = useState(false);
  const simAnchorRef = useRef<HTMLDivElement | null>(null);

  const reducedMotion = useReducedMotion();

  // Quietly wake the Vercel model server after hero paint without hurting initial load metrics.
  useEffect(() => {
    let cancelled = false;
    let idleId: number | null = null;
    let timerId: number | null = null;

    const w = window as unknown as {
      requestIdleCallback?: (cb: () => void, opts?: { timeout: number }) => number;
      cancelIdleCallback?: (id: number) => void;
    };

    const wake = () => {
      idleId = null;
      timerId = null;
      if (!cancelled) {
        void warmModelServer().catch(() => {});
      }
    };

    const enqueue = () => {
      if (cancelled) return;
      window.requestAnimationFrame(() => {
        window.requestAnimationFrame(() => {
          if (cancelled) return;
          if (typeof w.requestIdleCallback === 'function') {
            idleId = w.requestIdleCallback(wake, { timeout: 2000 });
          } else {
            timerId = window.setTimeout(wake, 350);
          }
        });
      });
    };

    if (document.readyState === 'complete') {
      enqueue();
    } else {
      window.addEventListener('load', enqueue, { once: true });
    }

    return () => {
      cancelled = true;
      window.removeEventListener('load', enqueue);
      if (timerId !== null) window.clearTimeout(timerId);
      if (idleId !== null) w.cancelIdleCallback?.(idleId);
    };
  }, []);

  // Mount the 2,000-weight simulator chunk lazily once scrolled near #simulator or in presentation mode.
  useEffect(() => {
    if (mountSimulator) return;
    if (isPresenting || window.location.hash === '#simulator') {
      setMountSimulator(true);
      return;
    }
    const el = simAnchorRef.current;
    if (!el || typeof IntersectionObserver === 'undefined') {
      setMountSimulator(true);
      return;
    }
    const io = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting)) {
          setMountSimulator(true);
          io.disconnect();
        }
      },
      { rootMargin: '360px 0px' },
    );
    io.observe(el);
    return () => io.disconnect();
  }, [mountSimulator, isPresenting]);

  // Sync theme attribute, persistence, and browser theme-color meta tag.
  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    try {
      localStorage.setItem('frostleaf-theme', theme);
    } catch {
      // Ignore storage errors in private browsing.
    }
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) {
      meta.setAttribute('content', theme === 'light' ? '#F4F8F7' : '#060A10');
    }
  }, [theme]);

  // Toggle presentation-mode class & arrow-key slide navigation.
  useEffect(() => {
    const root = document.documentElement;
    if (!isPresenting) {
      root.classList.remove('is-presenting');
      return;
    }
    root.classList.add('is-presenting');

    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;

      if (e.key === 'Escape') {
        setIsPresenting(false);
      } else if (e.key === 'ArrowRight' || e.key === 'ArrowDown' || e.key === 'PageDown') {
        e.preventDefault();
        setActiveSlide((idx) => Math.min(SLIDE_SECTIONS.length - 1, idx + 1));
      } else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp' || e.key === 'PageUp') {
        e.preventDefault();
        setActiveSlide((idx) => Math.max(0, idx - 1));
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => {
      root.classList.remove('is-presenting');
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [isPresenting]);

  // Hydrate public JSON endpoints cleanly after mount.
  useEffect(() => {
    let cancelled = false;
    async function refreshData() {
      try {
        const [resResp, clsResp, smpResp] = await Promise.all([
          fetch('/data/results.json'),
          fetch('/data/classes.json'),
          fetch('/samples/samples.json'),
        ]);
        if (cancelled) return;
        if (resResp.ok) {
          const parsedResults = (await resResp.json()) as ResultsData;
          if (!cancelled) setResults(parsedResults);
        }
        if (clsResp.ok) {
          const parsedClasses = (await clsResp.json()) as string[];
          if (!cancelled) setClasses(parsedClasses);
        }
        if (smpResp.ok) {
          const parsedSamples = (await smpResp.json()) as SampleSpecimen[];
          if (!cancelled) setSamples(parsedSamples);
        }
      } catch {
        // Keep build-time data if offline.
      }
    }
    void refreshData();
    return () => {
      cancelled = true;
    };
  }, []);

  const handleTogglePresent = useCallback(() => {
    setIsPresenting((prev) => {
      if (!prev) setActiveSlide(0);
      return !prev;
    });
  }, []);

  const handleJumpTo = useCallback((id: string) => {
    const idx = SLIDE_SECTIONS.findIndex((s) => s.id === id);
    if (idx >= 0) setActiveSlide(idx);
  }, []);

  const slideId = SLIDE_SECTIONS[activeSlide]?.id;

  return (
    <>
      <Navbar
        theme={theme}
        onToggleTheme={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
        isPresenting={isPresenting}
        activeSlideIndex={activeSlide}
        onTogglePresent={handleTogglePresent}
        onGoToSlide={setActiveSlide}
      />

      <main id="main-content">
        <Hero
          results={results}
          theme={theme}
          reducedMotion={reducedMotion}
          isPresenting={isPresenting}
          isActiveSlide={slideId === 'top'}
          onJumpTo={handleJumpTo}
        />

        <DemoSection
          results={results}
          classes={classes}
          samples={samples}
          reducedMotion={reducedMotion}
          isActiveSlide={slideId === 'demo'}
        />

        <div ref={simAnchorRef}>
          {mountSimulator ? (
            <Suspense
              fallback={
                <section
                  id="simulator"
                  className={`section section--alt slide-section ${slideId === 'simulator' ? 'is-active-slide' : ''}`}
                  style={{ minHeight: 620 }}
                >
                  <div className="container">
                    <p style={{ color: 'var(--ink-muted)' }}>Loading live bf16 simulator…</p>
                  </div>
                </section>
              }
            >
              <Bf16Simulator
                results={results}
                reducedMotion={reducedMotion}
                theme={theme}
                isActiveSlide={slideId === 'simulator'}
              />
            </Suspense>
          ) : (
            <section
              id="simulator"
              className={`section section--alt slide-section ${slideId === 'simulator' ? 'is-active-slide' : ''}`}
              style={{ minHeight: 620 }}
              aria-label="Live bf16 rounding simulator"
            >
              <div className="container">
                <p className="section-kicker">Real IEEE-754 bit-level arithmetic in your browser</p>
                <h2 className="section-title">
                  Live <span className="mono">bf16</span> rounding simulator
                </h2>
              </div>
            </section>
          )}
        </div>

        <ResearchStorySection
          results={results}
          reducedMotion={reducedMotion}
          isPresenting={isPresenting}
          isActiveSlide={slideId === 'story'}
        />

        <ResultsSection results={results} isActiveSlide={slideId === 'results'} />

        <TeamSection
          results={results}
          reducedMotion={reducedMotion}
          isActiveSlide={slideId === 'team'}
        />
      </main>

      {!isPresenting && <Footer results={results} />}

      {isPresenting && (
        <div className="present-hud" role="navigation" aria-label="Presentation slide controls">
          <button
            type="button"
            className="present-hud-btn"
            disabled={activeSlide === 0}
            onClick={() => setActiveSlide((i) => Math.max(0, i - 1))}
            aria-label="Previous slide"
          >
            Prev
          </button>
          <span className="tabular" style={{ fontWeight: 600 }}>
            {activeSlide + 1} / {SLIDE_SECTIONS.length}
          </span>
          <span className="present-hud-title">{SLIDE_SECTIONS[activeSlide]?.label}</span>
          <button
            type="button"
            className="present-hud-btn"
            disabled={activeSlide === SLIDE_SECTIONS.length - 1}
            onClick={() => setActiveSlide((i) => Math.min(SLIDE_SECTIONS.length - 1, i + 1))}
            aria-label="Next slide"
          >
            Next
          </button>
          <button
            type="button"
            className="present-hud-btn"
            onClick={() => setIsPresenting(false)}
          >
            Exit
          </button>
        </div>
      )}
    </>
  );
}

export default App;
