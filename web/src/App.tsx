import { lazy, Suspense, useCallback, useEffect, useRef, useState } from 'react';
import { initialClasses, initialResults, initialSamples } from 'virtual:frostleaf-data';
import type { ResultsData, SampleSpecimen } from './types';
import { Navbar, SLIDE_SECTIONS } from './components/Navbar';
import { Hero } from './components/Hero';
import { DemoSection } from './components/DemoSection';
import { TeamSection } from './components/TeamSection';
import { Footer } from './components/Footer';
import { useReducedMotion } from './hooks/useMotion';
import { warmModelServer } from './lib/inference';

const Bf16Simulator = lazy(() => import('./components/Bf16Simulator'));
const ResearchStorySection = lazy(() =>
  import('./components/ResearchStorySection').then((m) => ({
    default: m.ResearchStorySection,
  })),
);
const ResultsSection = lazy(() =>
  import('./components/ResultsSection').then((m) => ({
    default: m.ResultsSection,
  })),
);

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
  const [mountStory, setMountStory] = useState(false);
  const [mountResults, setMountResults] = useState(false);
  const simAnchorRef = useRef<HTMLDivElement | null>(null);
  const storyAnchorRef = useRef<HTMLDivElement | null>(null);
  const resultsAnchorRef = useRef<HTMLDivElement | null>(null);

  const reducedMotion = useReducedMotion();

  // Quietly wake the Vercel model server after hero paint / idle without competing with initial mobile boot.
  useEffect(() => {
    let cancelled = false;
    let triggered = false;
    let idleId: number | null = null;
    let timerId: number | null = null;

    const w = window as unknown as {
      requestIdleCallback?: (cb: () => void, opts?: { timeout: number }) => number;
      cancelIdleCallback?: (id: number) => void;
    };

    const cleanupIntent = () => {
      window.removeEventListener('pointerdown', onIntent);
      window.removeEventListener('touchstart', onIntent);
      window.removeEventListener('scroll', onIntent);
      window.removeEventListener('keydown', onIntent);
    };

    const wake = () => {
      idleId = null;
      timerId = null;
      if (cancelled || triggered) return;
      triggered = true;
      cleanupIntent();
      void warmModelServer().catch(() => {});
    };

    const scheduleIdleWake = () => {
      if (cancelled || triggered) return;
      if (typeof w.requestIdleCallback === 'function') {
        idleId = w.requestIdleCallback(wake, { timeout: 2000 });
      } else {
        timerId = window.setTimeout(wake, 250);
      }
    };

    function onIntent() {
      if (timerId !== null) {
        window.clearTimeout(timerId);
        timerId = null;
      }
      scheduleIdleWake();
    }

    const enqueue = () => {
      if (cancelled || triggered) return;
      window.requestAnimationFrame(() => {
        window.requestAnimationFrame(() => {
          if (cancelled || triggered) return;
          const isMobile = window.innerWidth < 768;
          if (isMobile) {
            window.addEventListener('pointerdown', onIntent, { passive: true, once: true });
            window.addEventListener('touchstart', onIntent, { passive: true, once: true });
            window.addEventListener('scroll', onIntent, { passive: true, once: true });
            window.addEventListener('keydown', onIntent, { passive: true, once: true });
            timerId = window.setTimeout(scheduleIdleWake, 2500);
          } else {
            scheduleIdleWake();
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
      cleanupIntent();
      window.removeEventListener('load', enqueue);
      if (timerId !== null) window.clearTimeout(timerId);
      if (idleId !== null) w.cancelIdleCallback?.(idleId);
    };
  }, []);

  // Mount below-the-fold heavy sections lazily once scrolled near them, jumped to via hash, or in presentation mode.
  useEffect(() => {
    const syncFromHash = () => {
      const hash = window.location.hash;
      if (hash === '#simulator') setMountSimulator(true);
      if (hash === '#story') setMountStory(true);
      if (hash === '#results') setMountResults(true);
    };

    if (isPresenting) {
      setMountSimulator(true);
      setMountStory(true);
      setMountResults(true);
      return;
    }

    syncFromHash();
    window.addEventListener('hashchange', syncFromHash);

    const observers: IntersectionObserver[] = [];
    const observeTarget = (
      alreadyMounted: boolean,
      el: HTMLDivElement | null,
      rootMargin: string,
      mount: () => void,
    ) => {
      if (alreadyMounted) return;
      if (!el || typeof IntersectionObserver === 'undefined') {
        mount();
        return;
      }
      const io = new IntersectionObserver(
        (entries) => {
          if (entries.some((e) => e.isIntersecting)) {
            mount();
            io.disconnect();
          }
        },
        { rootMargin },
      );
      io.observe(el);
      observers.push(io);
    };

    observeTarget(mountSimulator, simAnchorRef.current, '1200px 0px', () => setMountSimulator(true));
    observeTarget(mountStory, storyAnchorRef.current, '1200px 0px', () => setMountStory(true));
    observeTarget(mountResults, resultsAnchorRef.current, '1200px 0px', () => setMountResults(true));

    // Also mount every section soon after the first paint, one at a time while the browser is idle,
    // so the page reaches its full height before the visitor scrolls there. Mounting only on approach
    // made the page grow under the scroll (5.4k -> 9.3k px), which felt like the scroll stalling.
    const w = window as Window & {
      requestIdleCallback?: (cb: () => void, opts?: { timeout: number }) => number;
      cancelIdleCallback?: (id: number) => void;
    };
    const steps = [
      () => setMountSimulator(true),
      () => setMountStory(true),
      () => setMountResults(true),
    ];
    let stepIndex = 0;
    let idleHandle: number | null = null;
    let timerHandle: number | null = null;
    const runNext = () => {
      idleHandle = null;
      const step = steps[stepIndex++];
      if (!step) return;
      step();
      timerHandle = window.setTimeout(scheduleNext, 120);
    };
    const scheduleNext = () => {
      timerHandle = null;
      if (w.requestIdleCallback) idleHandle = w.requestIdleCallback(runNext, { timeout: 700 });
      else timerHandle = window.setTimeout(runNext, 50);
    };
    if (!(mountSimulator && mountStory && mountResults)) {
      timerHandle = window.setTimeout(scheduleNext, 500);
    }

    return () => {
      window.removeEventListener('hashchange', syncFromHash);
      for (const io of observers) io.disconnect();
      if (timerHandle !== null) window.clearTimeout(timerHandle);
      if (idleHandle !== null) w.cancelIdleCallback?.(idleHandle);
    };
  }, [mountSimulator, mountStory, mountResults, isPresenting]);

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

  // Check public JSON endpoints quietly after load + idle; skip state updates when build-time data already matches.
  useEffect(() => {
    let cancelled = false;
    let idleId: number | null = null;
    let timerId: number | null = null;

    const w = window as unknown as {
      requestIdleCallback?: (cb: () => void, opts?: { timeout: number }) => number;
      cancelIdleCallback?: (id: number) => void;
    };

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
          if (!cancelled && JSON.stringify(parsedResults) !== JSON.stringify(initialResults)) {
            setResults(parsedResults);
          }
        }
        if (clsResp.ok) {
          const parsedClasses = (await clsResp.json()) as string[];
          if (!cancelled && JSON.stringify(parsedClasses) !== JSON.stringify(initialClasses)) {
            setClasses(parsedClasses);
          }
        }
        if (smpResp.ok) {
          const parsedSamples = (await smpResp.json()) as SampleSpecimen[];
          if (!cancelled && JSON.stringify(parsedSamples) !== JSON.stringify(initialSamples)) {
            setSamples(parsedSamples);
          }
        }
      } catch {
        // Keep build-time data if offline.
      }
    }

    const scheduleRefresh = () => {
      if (cancelled) return;
      const run = () => {
        idleId = null;
        timerId = null;
        if (!cancelled) void refreshData();
      };
      if (typeof w.requestIdleCallback === 'function') {
        idleId = w.requestIdleCallback(run, { timeout: 3000 });
      } else {
        timerId = window.setTimeout(run, 1500);
      }
    };

    const onWindowLoad = () => {
      timerId = window.setTimeout(scheduleRefresh, 2000);
    };

    if (document.readyState === 'complete') {
      onWindowLoad();
    } else {
      window.addEventListener('load', onWindowLoad, { once: true });
    }

    return () => {
      cancelled = true;
      window.removeEventListener('load', onWindowLoad);
      if (timerId !== null) window.clearTimeout(timerId);
      if (idleId !== null) w.cancelIdleCallback?.(idleId);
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

        <div ref={storyAnchorRef}>
          {mountStory ? (
            <Suspense
              fallback={
                <section
                  id="story"
                  className={`section slide-section ${slideId === 'story' ? 'is-active-slide' : ''}`}
                  style={{ minHeight: 720 }}
                  aria-labelledby="story-heading"
                >
                  <div className="container">
                    <div className="section-header">
                      <p className="section-kicker">Scroll-told research narrative</p>
                      <h2 id="story-heading" className="section-title">
                        From leaf split to frozen weights to the final model
                      </h2>
                    </div>
                  </div>
                </section>
              }
            >
              <ResearchStorySection
                results={results}
                reducedMotion={reducedMotion}
                isPresenting={isPresenting}
                isActiveSlide={slideId === 'story'}
              />
            </Suspense>
          ) : (
            <section
              id="story"
              className={`section slide-section ${slideId === 'story' ? 'is-active-slide' : ''}`}
              style={{ minHeight: 720 }}
              aria-labelledby="story-heading"
            >
              <div className="container">
                <div className="section-header">
                  <p className="section-kicker">Scroll-told research narrative</p>
                  <h2 id="story-heading" className="section-title">
                    From leaf split to frozen weights to the final model
                  </h2>
                </div>
              </div>
            </section>
          )}
        </div>

        <div ref={resultsAnchorRef}>
          {mountResults ? (
            <Suspense
              fallback={
                <section
                  id="results"
                  className={`section section--alt slide-section ${slideId === 'results' ? 'is-active-slide' : ''}`}
                  style={{ minHeight: 760 }}
                  aria-labelledby="results-heading"
                >
                  <div className="container">
                    <div className="section-header">
                      <p className="section-kicker">Interactive validation results explorer</p>
                      <h2 id="results-heading" className="section-title">
                        Every baseline, seed, and crop class
                      </h2>
                    </div>
                  </div>
                </section>
              }
            >
              <ResultsSection results={results} isActiveSlide={slideId === 'results'} />
            </Suspense>
          ) : (
            <section
              id="results"
              className={`section section--alt slide-section ${slideId === 'results' ? 'is-active-slide' : ''}`}
              style={{ minHeight: 760 }}
              aria-labelledby="results-heading"
            >
              <div className="container">
                <div className="section-header">
                  <p className="section-kicker">Interactive validation results explorer</p>
                  <h2 id="results-heading" className="section-title">
                    Every baseline, seed, and crop class
                  </h2>
                </div>
              </div>
            </section>
          )}
        </div>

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
