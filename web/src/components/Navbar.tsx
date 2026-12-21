import { useEffect, useRef, useState } from 'react';
import { BonusPanel } from './BonusPanel';

export interface NavItem {
  id: string;
  label: string;
}

export const NAV_ITEMS: NavItem[] = [
  { id: 'demo', label: 'Try it' },
  { id: 'simulator', label: 'bf16 Lab' },
  { id: 'story', label: 'Research' },
  { id: 'results', label: 'Results' },
  { id: 'team', label: 'Team' },
];

export const SLIDE_SECTIONS: NavItem[] = [
  { id: 'top', label: 'FrostLeaf' },
  { id: 'demo', label: 'Live model & occlusion' },
  { id: 'simulator', label: 'Live bf16 simulator' },
  { id: 'story', label: 'Research story' },
  { id: 'results', label: 'Validation results' },
  { id: 'team', label: 'Team & resources' },
];

interface NavbarProps {
  theme: 'dark' | 'light';
  onToggleTheme: () => void;
  isPresenting: boolean;
  activeSlideIndex: number;
  onTogglePresent: () => void;
  onGoToSlide: (idx: number) => void;
}

export function Navbar({
  theme,
  onToggleTheme,
  isPresenting,
  activeSlideIndex,
  onTogglePresent,
  onGoToSlide,
}: NavbarProps) {
  const [menuOpen, setMenuOpen] = useState(false);
  const [bonusOpen, setBonusOpen] = useState(false);
  const [activeId, setActiveId] = useState<string>('');
  const progressRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let rafId = 0;
    const updateScroll = () => {
      rafId = 0;
      const maxScroll = Math.max(
        1,
        document.documentElement.scrollHeight - window.innerHeight,
      );
      const frac = Math.max(0, Math.min(1, window.scrollY / maxScroll));
      if (progressRef.current) {
        progressRef.current.style.transform = `scaleX(${frac.toFixed(4)})`;
      }

      const offset = 130;
      if (window.scrollY < 180) {
        setActiveId('');
        return;
      }
      let current = '';
      for (const item of NAV_ITEMS) {
        const sec = document.getElementById(item.id);
        if (!sec) continue;
        const rect = sec.getBoundingClientRect();
        if (rect.height > 0 && rect.top <= offset) {
          current = sec.id;
        }
      }
      setActiveId(current);
    };

    const onScroll = () => {
      if (!rafId) rafId = window.requestAnimationFrame(updateScroll);
    };

    updateScroll();
    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('resize', onScroll, { passive: true });
    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('resize', onScroll);
    };
  }, []);

  const handleAnchorClick = (id: string) => {
    setMenuOpen(false);
    if (isPresenting) {
      const idx = SLIDE_SECTIONS.findIndex((s) => s.id === id);
      if (idx >= 0) onGoToSlide(idx);
    }
  };

  return (
    <header className="site-header">
      <a className="skip-link" href="#main-content">
        Skip to main content
      </a>

      <div className="container site-header-inner">
        <a
          className="nav-brand"
          href="#top"
          aria-label="FrostLeaf home"
          onClick={() => handleAnchorClick('top')}
        >
          <svg width="22" height="22" viewBox="0 0 64 64" fill="none" aria-hidden="true">
            <path
              d="M15 49C15 29.5 27.5 15 49 14C48 35.5 34.5 49 15 49Z"
              fill="currentColor"
              fillOpacity="0.14"
              stroke="var(--leaf)"
              strokeWidth="3.2"
              strokeLinejoin="round"
            />
            <path
              d="M15 49C23 41 33 31 45 19"
              stroke="var(--frost)"
              strokeWidth="2.8"
              strokeLinecap="round"
            />
          </svg>
          <span>FrostLeaf</span>
        </a>

        <div className="nav-right">
          <nav aria-label="Primary navigation">
            <ul className="nav-links">
              {NAV_ITEMS.map((item) => {
                const isCurrent = isPresenting
                  ? SLIDE_SECTIONS[activeSlideIndex]?.id === item.id
                  : activeId === item.id;
                return (
                  <li key={item.id}>
                    <a
                      className="nav-link"
                      href={`#${item.id}`}
                      aria-current={isCurrent ? 'true' : undefined}
                      onClick={(e) => {
                        if (isPresenting) {
                          e.preventDefault();
                          handleAnchorClick(item.id);
                        }
                      }}
                    >
                      {item.label}
                    </a>
                  </li>
                );
              })}
            </ul>
          </nav>

          <span className="nav-divider" aria-hidden="true" />

          <div className="nav-actions">
            <button
              type="button"
              className="nav-tool-btn"
              aria-label={
                theme === 'dark' ? 'Field guide light theme' : 'Night frost dark theme'
              }
              title={
                theme === 'dark'
                  ? 'Switch to light field guide theme'
                  : 'Switch to dark night frost theme'
              }
              onClick={onToggleTheme}
            >
              {theme === 'dark' ? (
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                  <circle cx="12" cy="12" r="4" stroke="currentColor" strokeWidth="1.9" />
                  <path
                    d="M12 2V4M12 20V22M4.93 4.93L6.34 6.34M17.66 17.66L19.07 19.07M2 12H4M20 12H22M4.93 19.07L6.34 17.66M17.66 6.34L19.07 4.93"
                    stroke="currentColor"
                    strokeWidth="1.9"
                    strokeLinecap="round"
                  />
                </svg>
              ) : (
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                  <path
                    d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"
                    stroke="currentColor"
                    strokeWidth="1.9"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
              )}
              <span className="nav-btn-label">
                {theme === 'dark' ? 'Field guide' : 'Night frost'}
              </span>
            </button>

            <button
              type="button"
              className="nav-tool-btn nav-bonus-btn"
              aria-haspopup="dialog"
              aria-expanded={bonusOpen}
              title="Bonus work beyond the requirements (4 of 4)"
              onClick={() => setBonusOpen(true)}
            >
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <path
                  d="M12 3L14.6 8.6L20.5 9.3L16.1 13.4L17.3 19.3L12 16.3L6.7 19.3L7.9 13.4L3.5 9.3L9.4 8.6Z"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinejoin="round"
                />
              </svg>
              <span className="nav-btn-label">Bonus</span>
              <span className="nav-bonus-count tabular" aria-label="4 of 4 done">4/4</span>
            </button>

            <button
              type="button"
              className="nav-tool-btn"
              aria-pressed={isPresenting}
              aria-label={
                isPresenting ? 'Exit slides presentation mode' : 'Present full-screen slides'
              }
              title="Full-screen classroom slides (arrow keys to navigate)"
              onClick={onTogglePresent}
            >
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <rect
                  x="3"
                  y="4"
                  width="18"
                  height="12"
                  rx="2"
                  stroke="currentColor"
                  strokeWidth="1.9"
                />
                <path
                  d="M12 16V20M8 20H16"
                  stroke="currentColor"
                  strokeWidth="1.9"
                  strokeLinecap="round"
                />
              </svg>
              <span className="nav-btn-label">{isPresenting ? 'Exit slides' : 'Present'}</span>
            </button>

            <button
              type="button"
              className="nav-tool-btn nav-menu-btn"
              aria-expanded={menuOpen}
              aria-controls="mobile-nav-drawer"
              aria-label={menuOpen ? 'Close menu' : 'Open menu'}
              onClick={() => setMenuOpen((prev) => !prev)}
            >
              {menuOpen ? (
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                  <path
                    d="M6 6L18 18M18 6L6 18"
                    stroke="currentColor"
                    strokeWidth="2"
                    strokeLinecap="round"
                  />
                </svg>
              ) : (
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                  <path
                    d="M4 7H20M4 12H20M4 17H20"
                    stroke="currentColor"
                    strokeWidth="2"
                    strokeLinecap="round"
                  />
                </svg>
              )}
            </button>
          </div>
        </div>
      </div>

      <BonusPanel open={bonusOpen} onClose={() => setBonusOpen(false)} />

      <div className="nav-progress-track" aria-hidden="true">
        <div ref={progressRef} className="nav-progress-fill" />
      </div>

      <div
        id="mobile-nav-drawer"
        className={`nav-mobile-drawer ${menuOpen ? 'is-open' : ''}`}
      >
        <nav className="container" aria-label="Mobile navigation">
          <ul className="nav-mobile-list">
            {NAV_ITEMS.map((item) => {
              const isCurrent = isPresenting
                ? SLIDE_SECTIONS[activeSlideIndex]?.id === item.id
                : activeId === item.id;
              return (
                <li key={item.id}>
                  <a
                    className="nav-mobile-link"
                    href={`#${item.id}`}
                    aria-current={isCurrent ? 'true' : undefined}
                    onClick={(e) => {
                      if (isPresenting) e.preventDefault();
                      handleAnchorClick(item.id);
                    }}
                  >
                    {item.label}
                  </a>
                </li>
              );
            })}
          </ul>
        </nav>
      </div>
    </header>
  );
}
